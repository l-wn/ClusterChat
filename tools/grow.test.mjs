// Tests that background growth pauses at the VRAM limit instead of ending, and
// that raising or clearing the limit resumes it from the holding already in
// VRAM.
//
//   node tools/grow.test.mjs
//
// Runs everywhere: web/engine.js imports cleanly under Node, and nothing here
// needs a tokenizer, so this file never skips.
// The Runner is the real one from web/model/stage.js on tools/stub-gpu.mjs.

import { Runner } from '../web/model/stage.js';
import { makeGpu, D, L, N, weightsFor, pieceFor, marker } from './stub-gpu.mjs';
import { Mesh } from '../web/net.js';
import { DEFAULT_CTX as N_MAX, SLOTS, positions } from '../web/split.js';
import { expertKey, EXPERT_DISK_VERSION } from '../web/model/expert-disk.js';

globalThis.location = { origin: 'http://localhost:8000' };
globalThis.WebSocket = class { addEventListener() {} send() {} close() {} readyState = 1; };
// A growth step that gets past the limit goes on to download its position. No
// weights are served here, and a 404 is permanent, so the attempt fails at once
// instead of retrying with backoff. That failure is the proof the loop resumed.
globalThis.fetch = async () => ({
    ok: false, status: 404, body: null, headers: { get: () => null }, json: async () => ({}),
});

const { Engine } = await import('../web/engine.js');

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};

// Long enough for a parked loop to wake, take its step and fail the download.
const settle = () => new Promise((resolve) => setTimeout(resolve, 50));

// One worker holding positions 2-3 of the toy model's 8, so growth has room on
// both sides and neither neighbour is covered.
//
// `lastJobAt` is pushed well into the past so the runner counts as idle and the
// first growth step is taken with no GROWTH_QUIET_MS wait, which makes the pause
// below land synchronously inside forTest(). A real peer is idle like this by
// the time it has downloaded a claim; in a fresh Node process performance.now()
// is only a few hundred ms, so the default 0 would not be idle enough.
function grower({ vramLimit, grow = true, load = null, growRetryMs }) {
    const net = new Mesh({});
    net.ready.catch(() => {});
    Object.assign(net, {
        id: 0, blocks: L, positions: N, minBlocks: 1, range: [2, 4],
        peers: [{ id: 0, lo: 2, hi: 4, have: 4, ready: true }],
    });
    net.send = () => false;

    const { device } = makeGpu();
    const runner = new Runner(device, D, weightsFor(2, 4),
        { lo: 2, hi: 4, have: 4, nMax: N_MAX, tMax: 8, slots: SLOTS, idleMs: 0 });
    runner.lastJobAt = -60000;

    const events = [];
    const engine = Engine.forTest({
        net, router: null, runner, dims: D, device, vramLimit, grow, load, growRetryMs,
        onEvent: (type, detail) => events.push({ type, detail }),
    });
    const notes = () => events.filter((e) => e.type === 'status').map((e) => e.detail.text);
    return { engine, runner, events, notes };
}

console.log('the toy model and the holding this file grows from');
{
    ok('positions(L) matches the stub model', N === positions(L) && N === 8, `N=${N}`);
}

console.log('\ngrowth pauses at the VRAM limit instead of ending');
{
    const { engine, runner, notes } = grower({ vramLimit: 1 });

    const paused = notes();
    ok('one note, and it says growth paused', paused.length === 1 && /^Paused growing at /.test(paused[0]),
        JSON.stringify(paused));
    ok('the note names what the next position would cost and the limit in force',
        /would take this tab to [\d.]+ GiB, past its [\d.]+ GiB VRAM limit/.test(paused[0] ?? ''),
        paused[0]);
    ok('the note promises nothing is re-downloaded', /nothing already held is/.test(paused[0] ?? ''));
    ok('and it no longer claims growth has stopped for good',
        !/Stopped growing/.test(paused[0] ?? ''), paused[0]);
    ok('nothing was grown', runner.lo === 2 && runner.hi === 4,
        `holds ${runner.lo}-${runner.hi}`);
    ok('the limit is readable back', engine.vramLimit === 1, `got ${engine.vramLimit}`);
}

console.log('\nre-setting the same limit neither grows nor repeats the note');
{
    const { engine, runner, notes } = grower({ vramLimit: 1 });
    engine.setVramLimit(1);
    engine.setVramLimit(1);
    await settle();
    ok('no second note for an unchanged limit', notes().length === 1, JSON.stringify(notes()));
    ok('and still nothing grown', runner.lo === 2 && runner.hi === 4,
        `holds ${runner.lo}-${runner.hi}`);
}

console.log('\na raise that is still too small pauses again, naming the new limit');
{
    const { engine, runner, notes } = grower({ vramLimit: 1 });
    // Above the limit set above but below what the next position needs, which
    // is this peer's own VRAM plus a block on top.
    const raised = engine.vramBytes;
    ok('the raise really is a raise, and really is still too small', raised > 1);
    engine.setVramLimit(raised);
    await settle();

    const all = notes();
    ok('exactly one further note', all.length === 2, JSON.stringify(all));
    ok('and it names the new limit, not the old one',
        all[1]?.includes(`${(raised / 2 ** 30).toFixed(2)} GiB VRAM limit`), all[1]);
    ok('still nothing grown', runner.lo === 2 && runner.hi === 4,
        `holds ${runner.lo}-${runner.hi}`);
}

console.log('\nclearing the limit wakes the parked loop, which takes a step');
{
    const { engine, notes, events } = grower({ vramLimit: 1 });
    engine.setVramLimit(Infinity);
    await settle();

    const all = notes();
    ok('the resume is announced', all.some((t) => /^The VRAM limit has room again/.test(t)),
        JSON.stringify(all));
    ok('the resume comes after the pause', all.findIndex((t) => /room again/.test(t)) === 1,
        JSON.stringify(all));
    // The step got past the limit and went on to download, which fails here
    // because no weights are served. That failure is what distinguishes a
    // resumed loop from one that only re-checked the limit.
    ok('and the loop went on to a real growth step', all.some((t) => /^Stopped growing at /.test(t)),
        JSON.stringify(all));
    ok('no grow was announced, since the download failed',
        !events.some((e) => e.type === 'grow'), JSON.stringify(events.map((e) => e.type)));

    // The download failure is terminal: a raised limit must not retry a GPU
    // OOM or a dead weights host.
    const after = all.length;
    engine.setVramLimit(Infinity);
    engine.setVramLimit(2 ** 40);
    await settle();
    ok('a later raise does not restart a loop that failed', notes().length === after,
        JSON.stringify(notes().slice(after)));
}

console.log('\na download that stalls is retried, and growth carries on');
{
    // The first two attempts at each position stall, as block_43.bin did on a
    // rented peer; the third succeeds.
    const tries = new Map();
    const load = async (p) => {
        const n = (tries.get(p) ?? 0) + 1;
        tries.set(p, n);
        if (n <= 2) throw new Error(`block_${p - 1}.bin: no data for 20000ms`);
        return pieceFor(p);
    };
    const { runner, notes, events } = grower({ vramLimit: Infinity, load, growRetryMs: [10, 20] });
    await new Promise((resolve) => setTimeout(resolve, 400));
    ok('the stall is reported as a retry, not a stop',
        notes().some((t) => /^Downloading .* failed .*Trying again in/.test(t))
        && !notes().some((t) => /^Stopped growing/.test(t)), JSON.stringify(notes()));
    ok('and growth went on past it', events.some((e) => e.type === 'grow'),
        JSON.stringify(events.map((e) => e.type)));
    ok('to positions it had to retry', runner.lo < 2 || runner.hi > 4,
        `holds ${runner.lo}-${runner.hi}`);
}

console.log('\na GPU out of memory still ends growth');
{
    const load = async () => { throw new Error('w.bin: GPU ran out of memory uploading its tensors'); };
    const { notes, events } = grower({ vramLimit: Infinity, load, growRetryMs: [10, 20] });
    await new Promise((resolve) => setTimeout(resolve, 100));
    ok('it stops, once', notes().filter((t) => /^Stopped growing/.test(t)).length === 1, JSON.stringify(notes()));
    ok('without a retry', !notes().some((t) => /Trying again/.test(t)), JSON.stringify(notes()));
    ok('and nothing grown', !events.some((e) => e.type === 'grow'));
}

// A GPU that allocates without complaint but loses its device when one pass
// runs more than `fits` positions, as D3D12 does on a shared-memory GPU. Each
// device it opens behaves the same way. `lose()` loses the current device.
function lossy({ fits, vramLimit = Infinity, minBlocks = 1, gpuLabel = 'NVIDIA · Ampere', ceilingHeadroom }) {
    const net = new Mesh({});
    net.ready.catch(() => {});
    Object.assign(net, {
        id: 0, blocks: L, positions: N, minBlocks, range: [2, 4],
        peers: [{ id: 0, lo: 2, hi: 4, have: 4, ready: true }],
    });
    net.send = () => false;
    const claims = [];
    net.claim = async (cap, at) => { claims.push(at); net.range = at; return at; };
    const released = [];
    const release = net.release.bind(net);
    net.release = () => { released.push(true); release(); };

    let engine = null, lose = null, opened = 0, devicesDestroyed = 0;
    const open = () => {
        opened++;
        const { device } = makeGpu();
        device.lost = new Promise((resolve) => { lose = resolve; });
        const origDestroy = device.destroy?.bind(device);
        device.destroy = () => { devicesDestroyed++; origDestroy?.(); };
        const submit = device.queue.submit;
        device.queue.submit = (cmds) => {
            const r = engine?.runner;
            if (r && r.have - r.lo > fits) lose({ reason: 'unknown', message: 'MakeResident failed' });
            return submit(cmds);
        };
        return device;
    };

    const device = open();
    const runner = new Runner(device, D, weightsFor(2, 4),
        { lo: 2, hi: 4, have: 4, nMax: N_MAX, tMax: 8, slots: SLOTS, idleMs: 0 });
    runner.lastJobAt = -60000;

    const events = [];
    engine = Engine.forTest({
        net, router: null, runner, dims: D, device, vramLimit, grow: true,
        gpuLabel, ...(ceilingHeadroom !== undefined && { ceilingHeadroom }),
        load: async (p) => pieceFor(p), openDevice: async () => open(),
        serveArgs: { sessions: undefined, slots: SLOTS, ctx: N_MAX, autoGrow: true },
        onEvent: (type, detail) => events.push({ type, detail }),
    });
    const codes = () => events.filter((e) => e.type === 'status').map((e) => e.detail.code);
    const grown = () => events.filter((e) => e.type === 'grow').map((e) => [e.detail.lo, e.detail.hi]);
    return { engine, events, codes, grown, claims, released, lose: (i) => lose(i),
             opened: () => opened, devicesDestroyed: () => devicesDestroyed };
}

console.log('\na GPU that loses its device past what one pass can run rolls back with headroom and stops');
{
    const { engine, events, codes, grown, claims, released, opened, devicesDestroyed } = lossy({ fits: 4 });
    await new Promise((resolve) => setTimeout(resolve, 300));
    const r = engine.runner;
    ok('it reloads with 15% headroom below the 4-position cliff (3 positions)', r && r.have - r.lo === 3,
        r ? `holds ${r.lo}-${r.have}` : 'no runner');
    ok('the step that failed was never announced', grown().every(([lo, hi]) => hi - lo <= 4),
        JSON.stringify(grown()));
    ok('it gave the holding back, destroyed the old device, and claimed the trimmed range on a new device',
        released.length === 1 && devicesDestroyed() === 1 && claims.length === 1 && claims[0][1] - claims[0][0] === 3
        && opened() === 2,
        `released ${released.length}, destroyed ${devicesDestroyed()}, claims ${JSON.stringify(claims)}, opened ${opened()}`);
    ok('emits ceiling-learned once with safeBytes < lastGoodBytes',
        events.filter((e) => e.type === 'ceiling-learned').length === 1
        && events.find((e) => e.type === 'ceiling-learned').detail.safeBytes
           < events.find((e) => e.type === 'ceiling-learned').detail.lastGoodBytes);
    ok('the reload is reported, then lending again, then the ceiling',
        JSON.stringify(codes().filter((c) => /gpu|ceiling/.test(c)))
        === JSON.stringify(['gpu-recovering', 'gpu-recovered', 'ceiling']), JSON.stringify(codes()));
    ok('and no growth failure or GPU-lost error', !codes().some((c) => c === 'grow-stopped' || c === 'gpu-lost'),
        JSON.stringify(codes()));
    ok('the tab is a worker again', engine.role === 'worker', engine.role);
}

console.log('\na loss outside a check drops one position');
{
    // Parked at the limit, so the loss comes from "a real job", not a check.
    const { engine, codes, claims, lose } = lossy({ fits: 99, vramLimit: 1 });
    await settle();
    lose({ reason: 'unknown', message: 'MakeResident failed' });
    await new Promise((resolve) => setTimeout(resolve, 200));
    ok('it reloads one position fewer', JSON.stringify(claims) === JSON.stringify([[2, 3]]),
        JSON.stringify(claims));
    const r = engine.runner;
    ok('and holds it', r && r.lo === 2 && r.have === 3, r ? `holds ${r.lo}-${r.have}` : 'no runner');
    ok('growth stays at that size', codes().includes('ceiling'), JSON.stringify(codes()));
}

console.log('\na loss with nothing smaller to hold stops lending');
{
    const { engine, codes, claims, lose } = lossy({ fits: 99, vramLimit: 1, minBlocks: 2 });
    await settle();
    lose({ reason: 'unknown', message: 'MakeResident failed' });
    await settle();
    ok('no reload below the minimum', claims.length === 0, JSON.stringify(claims));
    ok('the GPU-lost error is shown', codes().includes('gpu-lost'), JSON.stringify(codes()));
    ok('and the tab is a spectator', engine.role === 'spectator' && !engine.runner, engine.role);
}

console.log('\na destroyed device is not a loss');
{
    const { codes, claims, lose } = lossy({ fits: 99, vramLimit: 1 });
    await settle();
    lose({ reason: 'destroyed', message: '' });
    await settle();
    ok('nothing happens', claims.length === 0 && !codes().some((c) => /gpu/.test(c)), JSON.stringify(codes()));
}

console.log('\na tab pinned by ?at=/?blocks=/?gb= has no loop to wake');
{
    const { engine, runner, notes } = grower({ vramLimit: 1, grow: false });
    ok('no note while growth was never started', notes().length === 0, JSON.stringify(notes()));
    engine.setVramLimit(Infinity);
    await settle();
    ok('raising the limit stays silent', notes().length === 0, JSON.stringify(notes()));
    ok('and the holding is unchanged', runner.lo === 2 && runner.hi === 4,
        `holds ${runner.lo}-${runner.hi}`);
}

console.log('\ngrowth failures roll back reserved buffers and local state (Issue #36)');
{
    // Helper: create a grower with optional extra peers (to force left or right growth),
    // custom GPU hooks, and custom load function.
    function makeGrowCase({ extraPeers = [], load = null, onGpu = () => {} } = {}) {
        const net = new Mesh({});
        net.ready.catch(() => {});
        Object.assign(net, {
            id: 0, blocks: L, positions: N, minBlocks: 1, range: [2, 4],
            peers: [{ id: 0, lo: 2, hi: 4, have: 4, ready: true }, ...extraPeers],
        });
        net.send = () => false;
        const gpu = makeGpu();
        const runner = new Runner(gpu.device, D, weightsFor(2, 4),
            { lo: 2, hi: 4, have: 4, nMax: N_MAX, tMax: 8, slots: SLOTS, idleMs: 0 });
        runner.lastJobAt = -60000;
        const baseAlloc = gpu.allocated();
        const baseVram = runner.vramBytes;
        onGpu(gpu, runner);
        const events = [];
        const engine = Engine.forTest({
            net, router: null, runner, dims: D, device: gpu.device,
            vramLimit: Infinity, grow: true, load, growRetryMs: [10, 20],
            onEvent: (type, detail) => events.push({ type, detail }),
        });
        return { engine, runner, gpu, events, baseAlloc, baseVram };
    }

    // 1. OOM on growLeft and growRight leaks zero buffers and preserves state.
    for (const dir of ['left', 'right']) {
        const extraPeers = dir === 'right' ? [{ id: 1, lo: 0, hi: 2, have: 2, ready: true }] : [];
        const { runner, gpu, events, baseAlloc, baseVram } = makeGrowCase({
            extraPeers,
            onGpu: (g) => {
                let pops = 0;
                g.device.popErrorScope = async () => (++pops === 2 ? { message: 'oom' } : null);
            },
        });
        await settle();
        ok(`OOM on grow${dir} stops cleanly without leaking GPU buffers`,
            gpu.allocated() === baseAlloc && runner.vramBytes === baseVram,
            `alloc=${gpu.allocated()} vs ${baseAlloc}, vram=${runner.vramBytes} vs ${baseVram}`);
        ok(`OOM on grow${dir} preserves lo/hi/have/blocks`,
            runner.lo === 2 && runner.hi === 4 && runner.have === 4 && runner.blocks === 2,
            `lo=${runner.lo} hi=${runner.hi} have=${runner.have} blocks=${runner.blocks}`);
        ok(`OOM on grow${dir} never announces grow`, !events.some((e) => e.type === 'grow'));
    }

    // 2. Permanent 4xx download failure on growLeft and growRight rolls back cleanly.
    for (const dir of ['left', 'right']) {
        const extraPeers = dir === 'right' ? [{ id: 1, lo: 0, hi: 2, have: 2, ready: true }] : [];
        const { runner, gpu, events, baseAlloc, baseVram } = makeGrowCase({
            extraPeers,
            load: async () => { throw Object.assign(new Error('404 not found'), { permanent: true }); },
        });
        await settle();
        ok(`4xx on grow${dir} frees reserved GPU buffers`,
            gpu.allocated() === baseAlloc && runner.vramBytes === baseVram,
            `alloc=${gpu.allocated()} vs ${baseAlloc}, vram=${runner.vramBytes} vs ${baseVram}`);
        ok(`4xx on grow${dir} leaves hi === have and blocks === layers.length`,
            runner.lo === 2 && runner.hi === 4 && runner.have === 4
            && runner.blocks === 2 && runner.w.layers.length === 2,
            `lo=${runner.lo} hi=${runner.hi} have=${runner.have} blocks=${runner.blocks} layers=${runner.w.layers.length}`);
        ok(`4xx on grow${dir} emits grow-stopped and no grow`,
            events.some((e) => e.type === 'status' && e.detail.code === 'grow-stopped')
            && !events.some((e) => e.type === 'grow'));
    }

    // 3. Non-device-loss #check(r) failure (NaN output) after prepend / append rolls back
    //    local range, buffers, and uploaded weights so local holds() matches the mesh.
    for (const dir of ['left', 'right']) {
        const extraPeers = dir === 'right' ? [{ id: 1, lo: 0, hi: 2, have: 2, ready: true }] : [];
        const created = [], destroyed = new Set();
        const { runner, gpu, events, baseVram } = makeGrowCase({
            extraPeers,
            onGpu: (g) => {
                // Record buffers allocated after initial runner setup (before warmup uniforms).
                let track = true;
                const origCreate = g.device.createBuffer;
                g.device.createBuffer = (desc) => {
                    const b = origCreate(desc);
                    if (track) created.push(b);
                    const origDestroy = b.destroy;
                    b.destroy = () => { destroyed.add(b); origDestroy(); };
                    return b;
                };
                g.stopTracking = () => { track = false; };
            },
            load: async (p) => {
                // Allocate one real tracked buffer inside the returned piece to verify weight cleanup,
                // then stop tracking before warmup() caches kernel uniforms.
                const piece = pieceFor(p);
                piece.q_proj = gpu.device.createBuffer({ size: 256 });
                piece.bytes = 256;
                gpu.stopTracking();
                gpu.setFill((bytes) => new Float32Array(bytes / 4).fill(NaN));
                return piece;
            },
        });
        await settle();
        ok(`non-device-loss #check failure on grow${dir} rolls back lo/hi/have/blocks`,
            runner.lo === 2 && runner.hi === 4 && runner.have === 4
            && runner.blocks === 2 && runner.w.layers.length === 2,
            `lo=${runner.lo} hi=${runner.hi} have=${runner.have} blocks=${runner.blocks} layers=${runner.w.layers.length}`);
        ok(`non-device-loss #check failure on grow${dir} frees reserved + weight GPU buffers`,
            created.length > 0 && created.every((b) => destroyed.has(b)) && runner.vramBytes === baseVram,
            `created=${created.length} destroyed=${created.filter((b) => destroyed.has(b)).length} vram=${runner.vramBytes} vs ${baseVram}`);
        ok(`non-device-loss #check failure on grow${dir} never announces grow`,
            !events.some((e) => e.type === 'grow'));
    }

    // 4. Synchronous throw inside growLeft()/growRight() still pops both error scopes.
    {
        let scopeDepth = 0;
        const { events } = makeGrowCase({
            onGpu: (g, r) => {
                g.device.pushErrorScope = () => { scopeDepth++; };
                g.device.popErrorScope = async () => { scopeDepth--; return null; };
                r.growLeft = () => { throw new Error('sync alloc failure'); };
            },
        });
        await settle();
        ok('synchronous throw in growLeft pops both error scopes', scopeDepth === 0,
            `scopeDepth=${scopeDepth}`);
        ok('synchronous throw in growLeft emits grow-stopped',
            events.some((e) => e.type === 'status' && e.detail.code === 'grow-stopped'));
    }
}

console.log('\ndisk expert-offload GPU-loss reload attaches store.disk.reader and closes OPFS workers (Issue #22)');
{
    // 1. drop() closes #reader.
    let dropClosed = 0;
    const fakeReader1 = { close() { dropClosed++; } };
    const net1 = new Mesh({});
    net1.ready.catch(() => {});
    const e1 = Engine.forTest({ net: net1, router: null, reader: fakeReader1 });
    e1.drop();
    ok('drop() closes #reader', dropClosed === 1, `closed=${dropClosed}`);

    // 2. Permanent GPU loss closes #reader.
    let lostClosed = 0;
    const fakeReader2 = { close() { lostClosed++; } };
    const net2 = new Mesh({});
    net2.ready.catch(() => {});
    Object.assign(net2, { id: 0, blocks: L, positions: N, minBlocks: 2, range: [2, 4] });
    net2.send = () => false;
    const gpu2 = makeGpu();
    let lose2 = null;
    gpu2.device.lost = new Promise((resolve) => { lose2 = resolve; });
    const runner2 = new Runner(gpu2.device, D, weightsFor(2, 4),
        { lo: 2, hi: 4, have: 4, nMax: N_MAX, tMax: 8, slots: SLOTS, idleMs: 0 });
    Engine.forTest({ net: net2, router: null, runner: runner2, dims: D, device: gpu2.device, reader: fakeReader2 });
    lose2({ reason: 'unknown', message: 'fatal' });
    await settle();
    ok('permanent GPU loss closes #reader', lostClosed === 1, `closed=${lostClosed}`);

    // 3. GPU-loss #reload() in disk offload mode closes old reader, opens a fresh reader,
    //    sets store.disk.reader on the new ExpertStore, and drop() terminates all workers.
    const DMOE = {
        ...D,
        moe: { nExp: 4, K: 2, inter: 8, sharedInter: 0, sharedGate: false,
               normTopk: true, nExpS: 4, layers: new Set([0, 1, 2, 3, 4, 5]) },
    };
    const recBytes = 4096;
    const expertsDescMap = {};
    for (let b = 0; b < L; b++) {
        expertsDescMap[`block_${String(b).padStart(2, '0')}`] = {
            file: `block_${String(b).padStart(2, '0')}.experts.bin`,
            experts: 4, record_bytes: recBytes, align: 4096, size: 4 * recBytes,
            slices: [
                { name: 'gate', offset: 0, size: 1024 },
                { name: 'up', offset: 1024, size: 1024 },
                { name: 'down', offset: 2048, size: 1024 },
            ],
        };
    }
    const manifest = {
        model: 'tiny-moe', dtype: 'f32', n_layer: L, hidden: D.hidden,
        n_head: D.n_heads, n_kv_head: D.n_kv_heads, head_dim: D.head_dim,
        ffn: D.ffn, vocab: D.vocab, tied_lm_head: false,
        moe_num_experts: 4, moe_top_k: 2, moe_intermediate_size: 8,
        experts: expertsDescMap,
    };
    const key = expertKey(manifest);
    const doneLayers = Object.fromEntries(Array.from({ length: L }, (_, b) => [b, { done: 4 * recBytes }]));
    const opfsManifest = JSON.stringify({ version: EXPERT_DISK_VERSION, key, layers: doneLayers });

    let liveWorkers = 0, spawnedWorkers = 0;
    const prevWorker = globalThis.Worker;
    const prevNavDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    globalThis.Worker = class StubWorker {
        constructor() { liveWorkers++; spawnedWorkers++; this.terminated = false; }
        postMessage(msg) {
            queueMicrotask(() => {
                if (this.terminated) return;
                const extra = msg.op === 'read'
                    ? { bufs: msg.reqs.map(([, , len]) => new ArrayBuffer(len)) }
                    : {};
                this.onmessage?.({ data: { id: msg.id, ok: true, ...extra } });
            });
        }
        terminate() { if (!this.terminated) { this.terminated = true; liveWorkers--; } }
    };
    const dirHandle = {
        getDirectoryHandle: async () => dirHandle,
        getFileHandle: async () => ({
            getFile: async () => ({ text: async () => opfsManifest }),
            createWritable: async () => ({ write: async () => {}, close: async () => {} }),
        }),
    };
    Object.defineProperty(globalThis, 'navigator', {
        configurable: true,
        value: { storage: { persist: async () => true, getDirectory: async () => dirHandle } },
    });

    try {
        const net3 = new Mesh({});
        net3.ready.catch(() => {});
        Object.assign(net3, {
            id: 0, blocks: L, positions: N, minBlocks: 1, range: [2, 4],
            peers: [{ id: 0, lo: 2, hi: 4, have: 4, ready: true }],
        });
        net3.send = () => false;
        net3.claim = async (_cap, at) => { net3.range = at; return at; };

        let lose3 = null;
        const openDev = () => {
            const { device } = makeGpu();
            device.lost = new Promise((resolve) => { lose3 = resolve; });
            return device;
        };
        const dev3 = openDev();
        const runner3 = new Runner(dev3, DMOE, weightsFor(2, 4),
            { lo: 2, hi: 4, have: 4, nMax: N_MAX, tMax: 32, slots: SLOTS, idleMs: 0 });
        let oldReaderClosed = 0;
        const oldReader = { close() { oldReaderClosed++; } };

        const events3 = [];
        const e3 = Engine.forTest({
            net: net3, router: null, runner: runner3, dims: DMOE, device: dev3,
            manifest, offload: { mode: 'disk', readers: 2, vramBytes: 64 * 1024, ramBytes: 4 * 1024 * 1024 },
            reader: oldReader,
            load: async (p) => ({ ...pieceFor(p), router: marker(`R${p - 1}`) }),
            openDevice: async () => openDev(),
            serveArgs: { sessions: 2, slots: 1, ctx: 64, autoGrow: false },
            onEvent: (type, detail) => events3.push({ type, detail }),
        });

        lose3({ reason: 'unknown', message: 'device lost during disk offload' });
        await new Promise((resolve) => setTimeout(resolve, 150));

        ok('reload closed the old OPFS reader', oldReaderClosed === 1, `oldReaderClosed=${oldReaderClosed}`);
        ok('reload recovered with a new runner and expert store',
            !!e3.runner && !!e3.runner.experts,
            JSON.stringify(events3.filter((e) => e.type === 'status').map((e) => [e.detail.code, e.detail.text])));
        ok('reloaded ExpertStore has disk.reader attached (not undefined)',
            !!e3.runner?.experts?.disk?.reader && e3.runner.experts.disk.reader !== oldReader);
        ok('reloaded ExpertStore attached its offloaded layer',
            e3.runner?.experts?.attached?.has(0) === true);
        ok('reloaded reader opened its workers', spawnedWorkers >= 2 && liveWorkers === 2,
            `spawned=${spawnedWorkers}, live=${liveWorkers}`);

        e3.drop();
        ok('drop() after reload closes all OPFS reader workers', liveWorkers === 0, `live=${liveWorkers}`);
    } finally {
        if (prevWorker === undefined) delete globalThis.Worker;
        else globalThis.Worker = prevWorker;
        if (prevNavDesc) Object.defineProperty(globalThis, 'navigator', prevNavDesc);
        else delete globalThis.navigator;
    }
}

console.log('\nfailed reclaim after reconnect transitions Engine to spectator and frees GPU');
{
    let destroyed = false;
    const { device } = makeGpu();
    const origDestroy = device.destroy?.bind(device);
    device.destroy = () => { destroyed = true; origDestroy?.(); };
    const runner = new Runner(device, D, weightsFor(2, 4),
        { lo: 2, hi: 4, have: 4, nMax: N_MAX, tMax: 8, slots: SLOTS, idleMs: 0 });
    runner.lastJobAt = -60000;
    const events = [];
    const net = {
        positions: N, minBlocks: 1,
        coverage: { depths: Array(N).fill(1) },
        onRelease: null,
        grow() {},
        release() {},
        stop() {},
    };
    const engine = Engine.forTest({
        net, router: null, runner, dims: D, device, vramLimit: 1, grow: true,
        onEvent: (type, detail) => events.push({ type, detail }),
    });
    ok('engine starts as worker holding VRAM', engine.role === 'worker' && engine.runner === runner && engine.vramBytes > 0);
    net.onRelease?.([2, 4], [0, 2]);
    await settle();
    ok('failed reclaim transitions role to spectator', engine.role === 'spectator', engine.role);
    ok('clears runner and frees VRAM count', engine.runner === null && engine.vramBytes === 0);
    ok('destroys GPU device', destroyed === true);
    ok('emits reclaim-lost status event', events.some((e) => e.type === 'status' && e.detail.code === 'reclaim-lost'));
    engine.drop();
}

console.log('\ngrowth parks at coverage (r >= 1) and wakes when a peer leaves');
{
    const net = new Mesh({});
    net.ready.catch(() => {});
    Object.assign(net, {
        id: 0, blocks: L, positions: N, minBlocks: 1, range: [2, 4],
        peers: [
            { id: 0, lo: 2, hi: 4, have: 4, ready: true },
            { id: 1, lo: 0, hi: 2, have: 2, ready: true },
            { id: 2, lo: 4, hi: N, have: N, ready: true },
        ],
    });
    net.send = () => false;
    net.grow = (lo, hi) => {
        net.range = [lo, hi];
        net.peers[0].lo = lo;
        net.peers[0].hi = hi;
        net.peers[0].have = hi;
    };

    const { device } = makeGpu();
    const runner = new Runner(device, D, weightsFor(2, 4),
        { lo: 2, hi: 4, have: 4, nMax: N_MAX, tMax: 8, slots: SLOTS, idleMs: 0 });
    runner.lastJobAt = -60000;

    const events = [];
    const engine = Engine.forTest({
        net, router: null, runner, dims: D, device, vramLimit: Infinity, grow: true,
        load: async (p) => pieceFor(p),
        onEvent: (type, detail) => events.push({ type, detail }),
    });
    await settle();
    const statusCodes = () => events.filter((e) => e.type === 'status').map((e) => e.detail.code);
    ok('parks with code=covered when mesh is already covered (r=1)',
        statusCodes().includes('covered') && runner.lo === 2 && runner.hi === 4,
        JSON.stringify({ codes: statusCodes(), range: [runner.lo, runner.hi] }));

    // Peer 2 leaves -> hole at [4, N) opens -> net.onChange wakes #growClaim.
    net.peers = net.peers.filter((p) => p.id !== 2);
    net.onChange();
    await new Promise((resolve) => setTimeout(resolve, 250));
    ok('emits covered-open and grows to fill the hole once a peer leaves',
        statusCodes().includes('covered-open') && runner.hi === N,
        JSON.stringify({ codes: statusCodes(), range: [runner.lo, runner.hi] }));
    ok('parks again once the hole is covered',
        statusCodes().filter((c) => c === 'covered').length === 2, JSON.stringify(statusCodes()));
    engine.drop();
}

console.log('\nbyte ceiling stops growth and second degraded loss does not poison learned ceiling');
{
    // 1. Pre-seeded ceilingBytes stops growth even with vramLimit = Infinity.
    const net = new Mesh({});
    net.ready.catch(() => {});
    Object.assign(net, {
        id: 0, blocks: L, positions: N, minBlocks: 1, range: [2, 4],
        peers: [{ id: 0, lo: 2, hi: 4, have: 4, ready: true }],
    });
    net.send = () => false;
    const { device } = makeGpu();
    const runner = new Runner(device, D, weightsFor(2, 4),
        { lo: 2, hi: 4, have: 4, nMax: N_MAX, tMax: 8, slots: SLOTS, idleMs: 0 });
    runner.lastJobAt = -60000;
    const ev1 = [];
    const e1 = Engine.forTest({
        net, router: null, runner, dims: D, device, vramLimit: Infinity,
        ceilingBytes: runner.vramBytes, grow: true,
        load: async (p) => pieceFor(p),
        onEvent: (type, detail) => ev1.push({ type, detail }),
    });
    await settle();
    ok('persisted ceilingBytes stops growth with code=ceiling',
        ev1.some((e) => e.type === 'status' && e.detail.code === 'ceiling')
        && runner.lo === 2 && runner.hi === 4, JSON.stringify(ev1));
    e1.drop();

    // 2. Second degraded loss stops lending (MAX_LOSSES = 2 -> 1 reload max) and
    //    does not emit a second ceiling-learned.
    const c2 = lossy({ fits: 99, vramLimit: 1 });
    await settle();
    c2.lose({ reason: 'unknown', message: 'MakeResident failed' });
    await new Promise((resolve) => setTimeout(resolve, 150));
    const learnedAfterFirst = c2.events.filter((e) => e.type === 'ceiling-learned').length;
    c2.lose({ reason: 'unknown', message: 'MakeResident failed again' });
    await new Promise((resolve) => setTimeout(resolve, 100));
    const learnedAfterSecond = c2.events.filter((e) => e.type === 'ceiling-learned').length;
    ok('only first clean-device loss emits ceiling-learned and second loss stops lending (MAX_LOSSES=2)',
        learnedAfterFirst === 1 && learnedAfterSecond === 1
        && c2.codes().includes('gpu-lost') && c2.engine.role === 'spectator',
        `afterFirst=${learnedAfterFirst}, afterSecond=${learnedAfterSecond}, codes=${JSON.stringify(c2.codes())}`);
    c2.engine.drop();

    // 3. Stray non-OOM loss outside #check() (e.g. sleep/resume) does NOT teach a ceiling.
    const c3 = lossy({ fits: 99, vramLimit: 1 });
    await settle();
    c3.lose({ reason: 'unknown', message: 'GPU reset after system sleep' });
    await new Promise((resolve) => setTimeout(resolve, 150));
    ok('stray sleep/driver loss outside #check does not emit ceiling-learned or cap ceilingBytes',
        c3.events.filter((e) => e.type === 'ceiling-learned').length === 0
        && c3.engine.ceilingBytes === Infinity,
        `learned=${c3.events.filter((e) => e.type === 'ceiling-learned').length}, cap=${c3.engine.ceilingBytes}`);
    c3.engine.drop();

    // 4. Parked at VRAM limit -> cluster becomes covered -> hole opens: must NOT emit covered-open
    //    (prevents stuck download bar when peer still cannot grow past vramLimit).
    {
        const net4 = new Mesh({});
        net4.ready.catch(() => {});
        Object.assign(net4, {
            id: 0, blocks: L, positions: N, minBlocks: 1, range: [2, 4],
            peers: [{ id: 0, lo: 2, hi: 4, have: 4, ready: true }],
        });
        net4.send = () => false;
        const g4 = makeGpu();
        const r4 = new Runner(g4.device, D, weightsFor(2, 4),
            { lo: 2, hi: 4, have: 4, nMax: N_MAX, tMax: 8, slots: SLOTS, idleMs: 0 });
        r4.lastJobAt = -60000;
        const ev4 = [];
        const e4 = Engine.forTest({
            net: net4, router: null, runner: r4, dims: D, device: g4.device,
            vramLimit: 1, grow: true, load: async (p) => pieceFor(p),
            onEvent: (type, detail) => ev4.push({ type, detail }),
        });
        await settle();
        // Cluster becomes covered, then hole opens while vramLimit is still 1.
        net4.peers.push({ id: 1, lo: 0, hi: 2, have: 2, ready: true },
                        { id: 2, lo: 4, hi: N, have: N, ready: true });
        net4.onChange();
        await settle();
        net4.peers = net4.peers.filter((p) => p.id !== 2);
        net4.onChange();
        await settle();
        const codes4 = ev4.filter((e) => e.type === 'status').map((e) => e.detail.code);
        ok('waking from covered while still at vramLimit does not emit covered-open (no stuck download bar)',
            !codes4.includes('covered-open'), JSON.stringify(codes4));
        e4.drop();
    }

    // 5. webglRenderer qualifies #gpuKey, and clearCeiling() wakes a #growClaim
    //    loop parked on #ceilingBytes and resumes growing live without reload.
    {
        const net5 = new Mesh({});
        net5.ready.catch(() => {});
        Object.assign(net5, {
            id: 0, blocks: L, positions: N, minBlocks: 1, range: [2, 4],
            peers: [{ id: 0, lo: 2, hi: 4, have: 4, ready: true }],
        });
        net5.send = () => false;
        const g5 = makeGpu();
        const r5 = new Runner(g5.device, D, weightsFor(2, 4),
            { lo: 2, hi: 4, have: 4, nMax: N_MAX, tMax: 8, slots: SLOTS, idleMs: 0 });
        r5.lastJobAt = -60000;
        const ev5 = [];
        const e5 = Engine.forTest({
            net: net5, router: null, runner: r5, dims: D, device: g5.device,
            vramLimit: Infinity, grow: true, load: async (p) => pieceFor(p),
            ceilingBytes: r5.vramBytes, gpuLabel: 'nvidia · ada', webglRenderer: 'NVIDIA GeForce RTX 4070',
            onEvent: (type, detail) => ev5.push({ type, detail }),
        });
        ok('webglRenderer qualifies engine.gpuKey identically to gpuFingerprint(label, webglRenderer)',
            e5.gpuKey === 'nvidia geforce rtx 4070 | nvidia · ada', e5.gpuKey);
        await settle();
        ok('growth parks at ceilingBytes without adding positions',
            ev5.some((e) => e.type === 'status' && e.detail.code === 'ceiling')
            && r5.lo === 2 && r5.hi === 4, JSON.stringify(ev5));

        e5.clearCeiling();
        await settle();
        ok('clearCeiling() resets ceilingBytes and wakes parked #growClaim to grow live',
            e5.ceilingBytes === Infinity
            && ev5.some((e) => e.type === 'status' && e.detail.code === 'ceiling-cleared')
            && (r5.hi - r5.lo) > 2,
            `range=${r5.lo}-${r5.hi}, codes=${JSON.stringify(ev5.filter((e) => e.type === 'status').map((e) => e.detail.code))}`);
        e5.drop();
    }
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
