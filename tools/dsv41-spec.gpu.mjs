// DSpark speculation on real DeepSeek-V4.1 weights, one GPU, under Dawn (the
// CLI's WebGPU): what one box can measure of S5 (HANDOFF-dsv41-mtp.md). The
// head peer's slice, the target blocks 37–39 plus the head and the drafter,
// loaded straight from the release and converted on the way in (web/hf/),
// the converted files kept in the CLI's disk cache (cli/hf-cache.js).
//
//   node tools/dsv41-spec.gpu.mjs --fetch                       convert and cache, no GPU
//   node tools/dsv41-spec.gpu.mjs --tests bits,draft,frame --dspark --offload 38,39
//   node tools/dsv41-spec.gpu.mjs --tests verify --offload 39 --pool 134
//
// What runs:
//   blocks    --layers (37,38,39), the measured ones. --upstream (20,36)
//             run first, in the same pass (bits) or a submit of their own
//             (the timings), so the measured blocks read a real-scale owner
//             store (layer 20's, ratio 1: one row per position) and index
//             top-k (source 36: k = 512 of the context's rows), as the head
//             peer of a mesh receives them in the side payload. Only the
//             upstream blocks' dense weights load; their routed experts are
//             borrowed from the first measured block (same geometry): the
//             stream into block 37 is not the model's (blocks 0–19 and 21–35
//             are skipped), but every shape, kernel and selection size is.
//   --offload these blocks' routed experts live in the RAM tier (experts.js
//             mode 'ram', parked in upload buffers) with --pool P slots each
//             on the GPU (no region); every other block's are resident. A
//             pass cuts at each offloaded block as stage.js #dsCut does.
//   --dspark  the drafter (mtp.*, its experts resident), fed main_hidden
//             from the target blocks.
//   --ctx N   context prefilled first (random ids), the drafter's rings
//             advanced over it.
//
// Tests (--tests, comma-separated, in this order):
//   bits      a T-row pass (T = 2..9, --bits-T) against T one-row passes at
//             the same positions, through upstream + measured blocks + head:
//             logits, the stream after the last block, the index top-k and
//             main_hidden compared bit for bit, row by row. Each check
//             rewinds to the same start (every block here is ratio 1 or
//             window-only; dsSeek covers ratio-2 owners anyway).
//   verify    a pass of T rows (--T, default 1,2,4,6,8,9) through each
//             measured block, one submit per block (an offloaded block: the
//             routing submit, the selection readback, the pool fills and the
//             experts submit), wall ms submit → done, best and median of
//             --steps, fresh ids at advancing positions; offloaded blocks'
//             pool misses per step.
//   draft     dsDraft GPU ms per block size (--blocks, default 5,8;
//             timestamp queries) and a kernel split, and dsDraftAdvance per
//             committed row.
//   frame     the head peer's one-row pipelined frame: the measured blocks
//             (cuts included), dsDraftAdvance of the row, the head, argmax on
//             the GPU and a draft of each --blocks size after it, in one
//             submit (as stage.js #dsPass with plan.pipe.inPass), the logits
//             row and the draft read back: wall ms submit → both mapped.
//             Also without the draft (head + sample only).
//   sanity    a short real prompt through the slice, the drafter advanced
//             over it, one block drafted after the head's token, decoded.
//             The stream is not the model's (skipped blocks), so this only
//             shows the drafter's output is in range and well formed.
//
// Keep-warm is on (web/model/keepwarm.js), held off over each timed step
// (the queued rounds drained first, so a step's time is its own); --cold
// turns it off. --gap MS is
// the idle time between timed steps.

import { openGpu } from '../cli/gpu.js';
import { diskCache } from '../cli/hf-cache.js';
import { setCache } from '../web/hf/source.js';
import { F32, readF32, makeReadback, argmaxRows } from '../web/model/kernels.js';
import { makeGpuProf } from '../web/model/gpuprof.js';
import { makeWarmKernel, warmLanes } from '../web/model/keepwarm.js';
import { mapRead } from '../web/model/mapkick.js';
import { setWgslLanguageFeatures } from '../web/model/kernels-dsv41.js';
import { openSource } from '../web/model/sources.js';
import { makeExpertStore, recordGeom } from '../web/model/experts.js';
import { dimsFromManifest, checkManifest, loadBlock, loadEmbed, loadHead, loadDspark,
         loadFileInto, expertsDesc } from '../web/model/loader.js';
import { makeDsCache, makeDsScratch, dsAllocLayer, dsEmbed, dsLayer, dsLayerRoute, dsLayerExperts, dsHead,
         dsSeek, dsAttachMainHidden, makeDsDrafter, makeDsDraftCache, dsDraftAdvance, dsDraft, dsDraftCopy,
         dsDraftTake } from '../web/model/dsv41.js';

const argv = process.argv.slice(2);
const arg = (f, d) => { const i = argv.indexOf(f); return i >= 0 ? argv[i + 1] : d; };
const list = (s) => (s ? String(s).split(',').filter(Boolean).map(Number) : []);
const MODEL = arg('--model', 'hf:deepseek-ai/DeepSeek-V4.1-Flash-1214:q8');
const LAYERS = list(arg('--layers', '37,38,39'));
const UPSTREAM = list(arg('--upstream', '20,36'));
const OFFLOAD = list(arg('--offload', ''));
const POOL = Number(arg('--pool', '134'));
const DSPARK = argv.includes('--dspark');
const CTX = Number(arg('--ctx', '2048'));
const TESTS = arg('--tests', 'bits,verify,draft,frame').split(',');
const TS = list(arg('--T', '1,2,4,6,8,9'));
const BITS_T = list(arg('--bits-T', '2,3,4,5,6,7,8,9'));
const BLOCKS = list(arg('--blocks', '5,8'));
const STEPS = Number(arg('--steps', '20'));
const GAP = Number(arg('--gap', '30'));
const COLD = argv.includes('--cold');
// --evict: every offloaded block's pool emptied before each timed step, so
// every expert the step routes misses (the worst case; the stream into these
// blocks is not the model's, so the steady-state hit rate is not either).
const EVICT = argv.includes('--evict');
const FETCH = argv.includes('--fetch');
const PROMPT = arg('--prompt', 'The quick brown fox jumps over the lazy dog. The capital of France is Paris, and the capital of Germany is');
// --cache DIR: the converted files' cache root (default: the CLI's).
// --cache-alt DIR:REGEX: files whose name matches REGEX are kept under DIR
// instead (a box whose disk is too small for all of them: /dev/shm).
const CACHE = arg('--cache', null);
const ALT = arg('--cache-alt', null);
const WARM = 3;

// --- the converted-file cache ---
{
    const budget = 1e13;          // one model: nothing to evict
    const main = CACHE ? diskCache(`${CACHE}/hf`, { budget }) : diskCache(undefined, { budget });
    let cache = main;
    if (ALT) {
        const i = ALT.indexOf(':');
        const alt = diskCache(`${ALT.slice(0, i)}/hf`, { budget });
        const re = new RegExp(ALT.slice(i + 1));
        const pick = (name) => (re.test(name) ? alt : main);
        cache = { root: main.root, open: (k, n, s) => pick(n).open(k, n, s), create: (k, n) => pick(n).create(k, n) };
    }
    setCache(cache);
}

const source = await openSource(MODEL);
const manifest = await source.manifest();
const d = dimsFromManifest(manifest);
checkManifest(manifest, d);
const base = source.ref;
const blockFile = (L) => `block_${String(L).padStart(2, '0')}.bin`;
const mib = (b) => (b / 2 ** 20).toFixed(0);
const fmt = (x, n = 2) => (x == null ? '-' : x.toFixed(n));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const med = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];
const best = (a) => Math.min(...a);

if (FETCH) {
    // Convert every file the run needs into the cache, a few at a time.
    const names = ['client.bin', 'lm_head.bin', ...UPSTREAM.map(blockFile), ...LAYERS.map(blockFile),
                   ...LAYERS.map((L) => expertsDesc(manifest, L).file)];
    if (DSPARK) names.push(d.mtp.file, ...d.mtp.dspark.experts.map((k) => manifest.experts[k].file));
    const t0 = performance.now();
    let next = 0;
    const worker = async () => {
        while (next < names.length) {
            const name = names[next++];
            const t = performance.now();
            let n = 0;
            for await (const chunk of source.file(name)) n += chunk.byteLength;
            console.log(`${name}: ${mib(n)} MiB in ${((performance.now() - t) / 1000).toFixed(0)} s`);
        }
    };
    await Promise.all(Array.from({ length: Number(arg('--jobs', '3')) }, worker));
    console.log(`fetched in ${((performance.now() - t0) / 1000).toFixed(0)} s`);
    process.exit(0);
}

for (const L of OFFLOAD) if (!LAYERS.includes(L)) throw new Error(`--offload ${L} is not in --layers`);
if (LAYERS.some((L, i) => L !== LAYERS[0] + i)) throw new Error('--layers must be consecutive');
const ALL = [...UPSTREAM, ...LAYERS];
if (!d.ds.sources.includes(ALL[0])) throw new Error(`block ${ALL[0]} is not an index source`);
if (d.ds.engram?.layers.some((L) => ALL.includes(L))) throw new Error('an Engram block needs n-gram rows');

// --- the device, as the engine asks for it (web/engine.js) ---
const gpu = await openGpu();
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
const want = 4 * 2 ** 30;
setWgslLanguageFeatures(gpu.wgslLanguageFeatures);
const device = await adapter.requestDevice({
    requiredFeatures: ['shader-f16', 'subgroups', 'timestamp-query'].filter((f) => adapter.features.has(f)),
    requiredLimits: {
        maxBufferSize: Math.min(want, adapter.limits.maxBufferSize),
        maxStorageBufferBindingSize: Math.min(want, adapter.limits.maxStorageBufferBindingSize),
        maxStorageBuffersPerShaderStage: Math.min(16, adapter.limits.maxStorageBuffersPerShaderStage),
        maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
    },
});
device.addEventListener('uncapturederror', (ev) => { console.error('WebGPU error:', ev.error.message); });
console.log(`device: features ${[...device.features].join(' ')}`);

// --- the weights ---
const K = d.moe.K;
const t0 = performance.now();
const w = { ...(await loadEmbed(device, { baseUrl: base, manifest, d })) };
Object.assign(w, await loadHead(device, { baseUrl: base, manifest, d, have: w }));
console.log(`embed + head: ${((performance.now() - t0) / 1000).toFixed(0)} s`);
const blocks = new Map();       // L -> weights
for (const L of ALL) {
    const tl = performance.now();
    const resident = LAYERS.includes(L) && !OFFLOAD.includes(L);
    blocks.set(L, await loadBlock(device, { baseUrl: base, manifest, d, index: L, ...(!resident && { experts: false }) }));
    console.log(`block ${L}: ${mib(blocks.get(L).bytes)} MiB${resident ? '' : ' (no routed experts)'} `
        + `in ${((performance.now() - tl) / 1000).toFixed(0)} s`);
}
// The upstream blocks borrow the first measured block's experts.
const LEND = LAYERS[0];
const expertKey = (L) => (UPSTREAM.includes(L) ? LEND : L);

let store = null;
if (OFFLOAD.length) {
    const descs = new Map(OFFLOAD.map((L) => [L, expertsDesc(manifest, L)]));
    const g = recordGeom(descs.get(OFFLOAD[0]));
    const tMaxSel = 64;
    store = makeExpertStore(device, d, {
        layers: OFFLOAD, descs, mode: 'ram', region: false, rows: tMaxSel,
        vramBytes: POOL * g.perExpert * OFFLOAD.length + tMaxSel * K * 4, ramBytes: 1e13,
    }).build({ K });
    await store.checkAlloc();
    for (const L of OFFLOAD) {
        const tl = performance.now();
        const desc = descs.get(L);
        const wr = store.parkWriter(L);
        await loadFileInto(base, desc.file, (at, bytes) => wr.write(at, bytes), { bytes: desc.size });
        wr.finish();
        console.log(`block ${L} experts: ${mib(desc.size)} MiB parked in RAM in `
            + `${((performance.now() - tl) / 1000).toFixed(0)} s (pool ${store.P} slots on the GPU)`);
    }
}

let dr = null, dc = null;
const CHUNK = store ? Math.min(64, Math.floor(store.P / K)) : 64;
const tMax = Math.max(CHUNK, ...BITS_T, ...TS);
const nMax = CTX + 4096;
if (DSPARK) {
    const tl = performance.now();
    const m = await loadDspark(device, { baseUrl: base, manifest, d });
    dr = makeDsDrafter(device, d, m, { wte: w.wte, head: w.lm_head ?? w.wte, blockMax: Math.max(...BLOCKS, 9), tMax });
    console.log(`drafter: ${mib(m.bytes)} MiB in ${((performance.now() - tl) / 1000).toFixed(0)} s`);
}
console.log(`loaded in ${((performance.now() - t0) / 1000).toFixed(0)} s`);

const cache = makeDsCache(device, d, nMax, tMax, { lo: ALL[0], hi: ALL[0] + 1, spec: 16 });
for (const L of ALL.slice(1)) dsAllocLayer(device, d, cache, L);
const owners = Object.keys(cache.comp).map(Number);
const s = makeDsScratch(device, d, tMax, nMax);
if (DSPARK) { dsAttachMainHidden(device, d, s); dc = makeDsDraftCache(device, dr); }
const S4 = 4 * d.hidden, V = d.vocab;
const selRb = makeReadback(device, tMax * K * 4);
const idsAt = (from, n, salt = 0) => Array.from({ length: n }, (_, i) => (1000 + (from + i) * 7919 + salt * 104729) % (V - 1000));

// Keep-warm as a serving Runner runs it, held off while a pass waits at a cut.
let warming = !COLD, held = null;
const warmed = warming ? warmLanes(device, makeWarmKernel(device), {
    active: () => warming, paused: () => held?.p ?? null }) : null;
const hold = () => { if (!held) { let r; held = { p: new Promise((x) => { r = x; }) }; held.r = r; } };
const release = () => { const h = held; held = null; h?.r(); };
// Before a timed step: hold the rounds off and let the queued ones finish, so
// the step's time is its own (a serving Runner's job may wait behind up to
// WARM_DEPTH rounds, ~2 ms at most: not counted here). The clocks stay up
// over a hold of a few ms.
const drain = async () => { hold(); await device.queue.onSubmittedWorkDone(); };

// Blocks `Ls` over T rows at `past` on the open encoder `ctx.enc` (a pass
// open in ctx.pass), cutting at offloaded ones (stage.js #dsCut): the routing
// half is submitted, the selection read back, the pool filled, and a new
// encoder carries on. `stats` collects the pool misses. Returns prev.
async function blocksPass(ctx, Ls, T, past, prev, stats = null) {
    for (const L of Ls) {
        const wL = blocks.get(L), key = expertKey(L);
        if (!store?.held(key)) {
            if (UPSTREAM.includes(L)) {
                dsLayerRoute(device, ctx.pass, d, wL, L, cache, s, T, past, prev);
                prev = dsLayerExperts(device, ctx.pass, d, wL, s, T, blocks.get(key).experts);
            } else {
                prev = dsLayer(device, ctx.pass, d, wL, L, cache, s, T, past, prev);
            }
            continue;
        }
        dsLayerRoute(device, ctx.pass, d, wL, L, cache, s, T, past, prev);
        ctx.pass.end();
        ctx.enc.copyBufferToBuffer(s.sel, 0, selRb, 0, T * K * 4);
        hold();
        device.queue.submit([ctx.enc.finish()]);
        await mapRead(device, selRb, 0, T * K * 4, false);
        const sel = new Uint32Array(selRb.getMappedRange(0, T * K * 4).slice(0));
        selRb.unmap();
        const m0 = store.counts.poolMisses;
        ctx.enc = device.createCommandEncoder();
        const r = store.plan(ctx.enc, key, sel, T, K);
        device.queue.writeBuffer(store.selSlots, 0, r.remap);
        if (stats) stats.misses = (stats.misses ?? 0) + store.counts.poolMisses - m0;
        ctx.pass = ctx.enc.beginComputePass();
        prev = dsLayerExperts(device, ctx.pass, d, wL, s, T, store.pools(key), store.selSlots);
    }
    return prev;
}
function evictPools() {
    if (!EVICT || !store) return;
    for (const L of OFFLOAD) {
        const p = store.pool.get(L);
        p.slotOf.fill(-1);
        p.expOf.fill(-1);
        p.used.fill(0);
    }
}
const open = () => { const enc = device.createCommandEncoder(); return { enc, pass: enc.beginComputePass() }; };
async function done(ctx) {
    ctx.pass.end();
    device.queue.submit([ctx.enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    release();
}

// Embed `ids` at `past` and run `Ls`; the drafter's rings advance over the
// rows when `advance`. One submit (plus cuts); waits for it.
async function plain(ids, past, Ls, { advance = false, seek = false } = {}) {
    device.queue.writeBuffer(s.ids, 0, Float32Array.from(ids));
    const ctx = open();
    if (seek) dsSeek(device, ctx.pass, d, cache, past, owners);
    dsEmbed(device, ctx.pass, d, w, s, ids.length);
    const prev = await blocksPass(ctx, Ls, ids.length, past, s.mixInit);
    if (advance && dr) dsDraftAdvance(device, ctx.pass, dr, dc, s.mainHidden, ids.length, past);
    await done(ctx);
    return prev;
}

// --- the context ---
{
    const tc = performance.now();
    for (let past = 0; past < CTX; past += CHUNK) {
        const n = Math.min(CHUNK, CTX - past);
        await plain(idsAt(past, n), past, ALL, { advance: true });
    }
    console.log(`context: ${CTX} positions in ${((performance.now() - tc) / 1000).toFixed(1)} s (chunks of ${CHUNK})`
        + (store ? `; pool hits ${store.counts.poolHits}, misses ${store.counts.poolMisses}` : ''));
}
let P = CTX;              // the committed frontier (dc.fed when drafting)
if (!COLD) await sleep(8000);
const u32 = (a) => new Uint32Array(a.buffer, a.byteOffset, a.length);
const diffWords = (a, b) => { const x = u32(a), y = u32(b); let n = 0; for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) n++; return n; };
const maxAbs = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
const argmax = (a) => { let j = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[j]) j = i; return j; };

// --- bits: a T-row pass against T one-row passes ---
if (TESTS.includes('bits')) {
    const ix = d.ds.index.topk, MH = DSPARK ? 3 * d.hidden : 0;
    // One pass of `ids` at `past` through every block and the head (all rows).
    async function full(ids, past) {
        const T = ids.length;
        device.queue.writeBuffer(s.ids, 0, Float32Array.from(ids));
        const ctx = open();
        dsSeek(device, ctx.pass, d, cache, past, owners);
        dsEmbed(device, ctx.pass, d, w, s, T);
        const prev = await blocksPass(ctx, ALL, T, past, s.mixInit);
        dsHead(device, ctx.pass, d, w, s, T, prev);
        await done(ctx);
        return {
            logits: await readF32(device, s.logits, T * V * F32),
            x: await readF32(device, s.x, T * S4 * F32),
            topk: await readF32(device, s.topk, T * ix * F32),
            mh: MH ? await readF32(device, s.mainHidden, T * MH * F32) : null,
        };
    }
    console.log(`\n## bits: T-row pass vs one-row passes at position ${P} (index top-k ${ix}, `
        + `${cache.f16 ? 'f16' : 'f32'} stores, context ${P} rows)\n`);
    console.log('| T | logits words differing | max abs diff | argmax equal | stream words differing | top-k rows equal | main_hidden words differing |');
    console.log('|--:|--:|--:|:--:|--:|:--:|--:|');
    let allEqual = true;
    for (const T of BITS_T) {
        const ids = idsAt(P, T, T);
        const multi = await full(ids, P);
        let lw = 0, xw = 0, mw = 0, mx = 0, am = true, tk = 0;
        for (let i = 0; i < T; i++) {
            const one = await full([ids[i]], P + i);
            const lm = multi.logits.subarray(i * V, (i + 1) * V);
            lw += diffWords(lm, one.logits);
            mx = Math.max(mx, maxAbs(lm, one.logits));
            am &&= argmax(lm) === argmax(one.logits);
            xw += diffWords(multi.x.subarray(i * S4, (i + 1) * S4), one.x);
            if (diffWords(multi.topk.subarray(i * ix, (i + 1) * ix), one.topk) === 0) tk++;
            if (MH) mw += diffWords(multi.mh.subarray(i * MH, (i + 1) * MH), one.mh);
        }
        allEqual &&= lw === 0 && xw === 0 && tk === T && mw === 0;
        console.log(`| ${T} | ${lw} | ${mx.toExponential(2)} | ${am ? 'yes' : 'NO'} | ${xw} | ${tk}/${T} | ${MH ? mw : '-'} |`);
    }
    console.log(`\nbits verdict: ${allEqual ? 'BIT-EQUAL at every T' : 'NOT bit-equal'}`);
    // Every check wrote rows past P; the next tests start over at P (a rewind).
}

// --- verify: T rows through each measured block ---
if (TESTS.includes('verify')) {
    console.log(`\n## verify: a pass of T rows through each measured block, wall ms submit → done `
        + `(best / median of ${STEPS}; ${COLD ? 'cold' : 'keep-warm'}; ${store ? `pool ${store.P} slots per offloaded block${EVICT ? ', emptied before each step' : ''}` : 'all resident'})\n`);
    const head = ['T', ...LAYERS.map((L) => `block ${L}${OFFLOAD.includes(L) ? ' (offloaded)' : ''}`)];
    if (OFFLOAD.length) head.push('misses / step (offloaded)');
    console.log(`| ${head.join(' | ')} |\n|${head.map(() => '--:').join('|')}|`);
    const out = {};
    for (const T of TS) {
        const per = new Map(LAYERS.map((L) => [L, []]));
        const gpuMs = new Map(LAYERS.map((L) => [L, []]));
        let misses = 0, steps = 0, p = P;
        for (let i = 0; i < WARM + STEPS; i++) {
            const ids = idsAt(p, T, 7 + i);
            // Upstream, untimed: the stream and the top-k the blocks read.
            let prev = await plain(ids, p, UPSTREAM, { seek: true });
            await drain();
            evictPools();
            for (const L of LAYERS) {
                const stats = {};
                const prof = !OFFLOAD.includes(L) ? makeGpuProf(device, 1) : null;
                const ctx = { enc: device.createCommandEncoder() };
                ctx.pass = prof ? prof.pass(ctx.enc, `block ${L}`) : ctx.enc.beginComputePass();
                const t = performance.now();
                prev = await blocksPass(ctx, [L], T, p, prev, stats);
                ctx.pass.end();
                prof?.finish(ctx.enc);
                device.queue.submit([ctx.enc.finish()]);
                await device.queue.onSubmittedWorkDone();
                const ms = performance.now() - t;
                if (prof) { await prof.map(); gpuMs.get(L).push(prof.collect().gpuMs); }
                if (i >= WARM) { per.get(L).push(ms); if (OFFLOAD.includes(L)) misses += stats.misses ?? 0; }
            }
            release();
            if (i >= WARM) steps++;
            p += T;
            await sleep(GAP);
        }
        out[T] = { per, gpuMs };
        const cells = LAYERS.map((L) => {
            const a = per.get(L), g = gpuMs.get(L).slice(WARM);
            return `${fmt(best(a))} / ${fmt(med(a))}${g.length ? ` (GPU ${fmt(med(g))})` : ''}`;
        });
        if (OFFLOAD.length) cells.push(fmt(misses / steps / OFFLOAD.length, 1));
        console.log(`| ${T} | ${cells.join(' | ')} |`);
    }
}

// --- draft: dsDraft per block size, dsDraftAdvance per row ---
if (TESTS.includes('draft') && dr) {
    // The rings hold [0, CTX) from the context; tests above wrote nothing there.
    dc.fed = P;
    console.log(`\n## draft: dsDraft GPU ms on real weights (timestamp queries, best / median of ${STEPS}), at position ${P}\n`);
    async function timed(level, record) {
        const prof = makeGpuProf(device, level);
        const enc = device.createCommandEncoder();
        const pass = prof.pass(enc, 'draft');
        try { record(pass); } finally { pass.end(); }
        prof.finish(enc);
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        await prof.map();
        return prof.collect();
    }
    for (const B of BLOCKS) {
        const g = [];
        for (let i = 0; i < STEPS + WARM; i++) {
            const r = await timed(1, (pass) => dsDraft(device, pass, dr, dc, 1234 + i, P, { blockSize: B }));
            if (i >= WARM) g.push(r.gpuMs);
            await sleep(GAP);
        }
        console.log(`block ${B}: dsDraft ${fmt(best(g), 3)} / ${fmt(med(g), 3)} ms GPU`);
        const k = await timed(2, (pass) => dsDraft(device, pass, dr, dc, 1234, P, { blockSize: B }));
        const by = {};
        for (const [n, r] of Object.entries(k.kernels)) {
            const key = n.replace(/^[^/]*\//, '').split(' ')[0];
            (by[key] ??= { n: 0, ms: 0 }).n += r.n;
            by[key].ms += r.gpuMs;
        }
        console.log(`  ${k.dispatches} dispatches, ${k.kernelMs} ms summed one pass each: `
            + Object.entries(by).sort((a, b) => b[1].ms - a[1].ms).slice(0, 8)
                .map(([n, r]) => `${n} ${r.ms.toFixed(2)} (${r.n})`).join(', '));
        const mm = {};
        for (const [n, r] of Object.entries(k.kernels)) {
            const key = n.replace(/^[^/]*\//, '');
            if (!key.startsWith('matmul')) continue;
            (mm[key] ??= { n: 0, ms: 0 }).n += r.n;
            mm[key].ms += r.gpuMs;
        }
        console.log('  matmuls: ' + Object.entries(mm).sort((a, b) => b[1].ms - a[1].ms).slice(0, 8)
            .map(([n, r]) => `${n} ${r.ms.toFixed(2)} (${r.n})`).join(', '));
    }
    const g = [];
    for (let i = 0; i < STEPS; i++) {
        dc.fed = P;
        const r = await timed(1, (pass) => dsDraftAdvance(device, pass, dr, dc, s.mainHidden, 1, P));
        g.push(r.gpuMs);
    }
    dc.fed = P;
    console.log(`dsDraftAdvance, one committed row: ${fmt(best(g), 3)} / ${fmt(med(g), 3)} ms GPU`);
}

// --- frame: the head peer's one-row pipelined frame ---
if (TESTS.includes('frame')) {
    const lgRb = makeReadback(device, V * F32);
    console.log(`\n## frame: one-row frame on the head peer, blocks ${LAYERS.join(',')} + head + argmax`
        + `${dr ? ' + advance + draft' : ''}, one submit${store ? ' (plus the cuts)' : ''}, wall ms submit → readbacks mapped `
        + `(best / median of ${STEPS}; ${COLD ? 'cold' : 'keep-warm'}, gap ${GAP} ms)\n`);
    const variants = [0, ...(dr ? BLOCKS : [])];
    console.log('| draft block | wall best | wall median | pool misses / frame |\n|--:|--:|--:|--:|');
    for (const B of variants) {
        const times = [];
        let misses = 0;
        if (dr) dc.fed = P;
        let p = P;
        for (let i = 0; i < WARM + STEPS; i++) {
            const ids = idsAt(p, 1, 11 + i);
            const prev0 = await plain(ids, p, UPSTREAM, { seek: true });
            const stats = {};
            await drain();
            evictPools();
            const t = performance.now();
            const ctx = open();
            const prev = await blocksPass(ctx, LAYERS, 1, p, prev0, stats);
            if (dr) dsDraftAdvance(device, ctx.pass, dr, dc, s.mainHidden, 1, p);
            dsHead(device, ctx.pass, d, w, s, 1, prev);
            if (B) {
                argmaxRows(device, ctx.pass, s.logits, dr.tok, 1, V);
                dsDraft(device, ctx.pass, dr, dc, { buf: dr.tok, off: 0 }, p + 1, { blockSize: B });
            }
            ctx.pass.end();
            ctx.enc.copyBufferToBuffer(s.logits, 0, lgRb, 0, V * F32);
            if (B) dsDraftCopy(ctx.enc, dr, B);
            device.queue.submit([ctx.enc.finish()]);
            await Promise.all([lgRb.mapAsync(GPUMapMode.READ, 0, V * F32),
                               B ? dr.readback.mapAsync(GPUMapMode.READ, 0, (1 + 2 * B) * F32) : null]);
            const lg = new Float32Array(lgRb.getMappedRange(0, V * F32).slice(0));
            lgRb.unmap();
            const ms = performance.now() - t;
            release();
            if (B) {
                const blk = dsDraftTake(dr, B);
                if (blk.token !== argmax(lg)) console.log(`  ! frame ${i}: draft after ${blk.token}, argmax ${argmax(lg)}`);
            }
            if (i >= WARM) { times.push(ms); misses += stats.misses ?? 0; }
            p++;
            await sleep(GAP);
        }
        console.log(`| ${B || 'none'} | ${fmt(best(times))} | ${fmt(med(times))} | ${store ? fmt(misses / STEPS, 1) : '-'} |`);
    }
    if (dr) dc.fed = P;
}

// --- sanity: the drafter's output on a real prompt ---
if (TESTS.includes('sanity') && dr) {
    const tok = await import('../web/model/tokenizer.js');
    tok.source(base);
    const ids = await tok.encode(PROMPT);
    // Over the context: the prompt's rows follow it, as a turn would.
    let p = P;
    dc.fed = p;
    for (let a = 0; a < ids.length; a += CHUNK) {
        const chunk = ids.slice(a, a + CHUNK);
        const prev = await plain(chunk, p, ALL, { advance: true, seek: a === 0 });
        if (a + CHUNK >= ids.length) {
            const ctx = open();
            const T = chunk.length;
            dsHead(device, ctx.pass, d, w, s, T, prev);
            await done(ctx);
            const lg = await readF32(device, s.logits, T * V * F32);
            const next = argmax(lg.subarray((T - 1) * V));
            const enc = device.createCommandEncoder();
            const pass = enc.beginComputePass();
            dsDraft(device, pass, dr, dc, next, p + T, { blockSize: Math.max(...BLOCKS) });
            pass.end();
            dsDraftCopy(enc, dr, Math.max(...BLOCKS));
            device.queue.submit([enc.finish()]);
            await dr.readback.mapAsync(GPUMapMode.READ, 0, (1 + 2 * Math.max(...BLOCKS)) * F32);
            const blk = dsDraftTake(dr, Math.max(...BLOCKS));
            console.log(`\n## sanity\n\nprompt (${ids.length} tokens): ${JSON.stringify(PROMPT)}`);
            console.log(`head's next token (from the partial stack): ${next} ${JSON.stringify(await tok.decode([next]))}`);
            console.log(`draft ids: ${blk.ids.join(' ')}\ndecoded: ${JSON.stringify(await tok.decode(blk.ids))}`);
            console.log(`confidence: ${blk.confidence.map((c) => c.toFixed(3)).join(' ')}`);
        }
        p += chunk.length;
    }
}

warming = false;
release();
await warmed;
device.destroy();
process.exit(0);
