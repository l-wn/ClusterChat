// Real DeepSeek-V4.1 blocks on one GPU, under Dawn (the CLI's WebGPU): the
// M6 spot check and the decode timing the fleet plan rests on.
//
//   node tools/dsv41-layers.gpu.mjs --layers 2 --dump /root/check
//   node tools/dsv41-layers.gpu.mjs --layers 2,3,4 --ctx 1024 --steps 20
//
// Loads the embedding and the named blocks straight from the release
// (converted on the way in, nothing cached), embeds fixed token ids, and runs
// them through the blocks as one session from position 0.
//
//   --dump <dir>   writes the first pass's input stream (after the embedding)
//                  and its output stream and pre mix, for
//                  `tools/dsv41_ref.py --layer-check <hf dir> <dir>` to compare
//                  against the CPU reference. Keep --tokens small (8): the
//                  reference dequantizes every expert the tokens route to.
//   --ctx N        prefill N tokens first (in chunks of 64), so the decode steps
//                  attend over a real context.
//   --steps N      time N decode steps (T = 1) through every named block:
//                  submit to done, the cost a peer adds per token.
//   --cold         time without keep-warm (model/keepwarm.js). A serving
//                  peer keeps the clocks up between tokens; without it the
//                  driver leaves the GPU at a low power state (half memory
//                  clock on an RTX 3090), so cold timings are pessimistic.
//   --gap MS       idle time between timed tokens (80: a peer of an 8-peer
//                  mesh waits that long for its next job).
//   --profile      after the timed steps, one more decode step timed on the
//                  GPU (timestamp queries): its whole pass, and each kernel's
//                  share (web/model/gpuprof.js level 2).
//
// The blocks must start at an index source and hold no Engram layer: their
// input is only the embedded stream, with nothing carried from upstream.

import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { openGpu } from '../cli/gpu.js';
import { F32, readF32, withPass, counters } from '../web/model/kernels.js';
import { makeGpuProf } from '../web/model/gpuprof.js';
import { makeWarmKernel, warmLanes } from '../web/model/keepwarm.js';
import { setWgslLanguageFeatures } from '../web/model/kernels-dsv41.js';
import { openSource } from '../web/model/sources.js';
import { dimsFromManifest, checkManifest, loadBlock, loadEmbed } from '../web/model/loader.js';
import { makeDsCache, makeDsScratch, dsEmbed, dsLayer } from '../web/model/dsv41.js';

const argv = process.argv.slice(2);
const arg = (f, d) => { const i = argv.indexOf(f); return i >= 0 ? argv[i + 1] : d; };
const MODEL = arg('--model', 'hf:deepseek-ai/DeepSeek-V4.1-Flash-1214:q8');
const LAYERS = arg('--layers', '2').split(',').map(Number);
const T = Number(arg('--tokens', '8'));
const CTX = Number(arg('--ctx', '0'));
const STEPS = Number(arg('--steps', '0'));
const DUMP = arg('--dump', null);
const PROFILE = argv.includes('--profile');
const COLD = argv.includes('--cold');
const GAP = Number(arg('--gap', '80'));
const CHUNK = 64;
const WARM = 3;            // untimed decode steps before the timed ones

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

// --- the model ---
const source = await openSource(MODEL);
const manifest = await source.manifest();
const d = dimsFromManifest(manifest);
checkManifest(manifest, d);
const lo = LAYERS[0], hi = LAYERS.at(-1) + 1;
if (LAYERS.some((L, i) => L !== lo + i)) throw new Error('--layers must be consecutive');
if (!d.ds.sources.includes(lo)) throw new Error(`block ${lo} is not an index source`);
if (d.ds.engram?.layers.some((L) => L >= lo && L < hi)) throw new Error('an Engram block needs n-gram rows');

const mib = (b) => (b / 2 ** 20).toFixed(0);
const t0 = performance.now();
const w = { ...(await loadEmbed(device, { baseUrl: source.ref, manifest, d })) };
const layers = [];
for (const L of LAYERS) {
    const tl = performance.now();
    layers.push(await loadBlock(device, { baseUrl: source.ref, manifest, d, index: L }));
    console.log(`block ${L}: ${mib(layers.at(-1).bytes)} MiB in ${((performance.now() - tl) / 1000).toFixed(0)} s`);
}
console.log(`loaded in ${((performance.now() - t0) / 1000).toFixed(0)} s`);

const nMax = Math.max(T + CTX + WARM + STEPS, 2 * CHUNK);
const tMax = Math.max(T, CHUNK);
const cache = makeDsCache(device, d, nMax, tMax, { lo, hi });
const s = makeDsScratch(device, d, tMax, nMax);
const S4 = 4 * d.hidden;

// One pass of `n` tokens at `past`: embed `ids`, then every block (timed by
// `prof` when given). Returns the last block's mix rows buffer.
function pass(ids, past, enc, onEmbedded, prof = null) {
    device.queue.writeBuffer(s.ids, 0, Float32Array.from(ids));
    let prev = s.mixInit;
    withPass(enc, (p) => dsEmbed(device, p, d, w, s, ids.length));
    onEmbedded?.(enc);
    prof?.at('ds');
    withPass(enc, (p) => {
        for (let i = 0; i < layers.length; i++) {
            prev = dsLayer(device, p, d, layers[i], LAYERS[i], cache, s, ids.length, past, prev);
        }
    }, 'blocks', prof);
    return prev;
}
const idsAt = (from, n) => Array.from({ length: n }, (_, i) => (1000 + (from + i) * 7919) % d.vocab);

// --- the spot-check pass ---
{
    const xIn = device.createBuffer({ size: T * S4 * F32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const enc = device.createCommandEncoder();
    const prev = pass(idsAt(0, T), 0, enc, (e) => e.copyBufferToBuffer(s.x, 0, xIn, 0, T * S4 * F32));
    device.queue.submit([enc.finish()]);
    const [x0, x1, mix] = [await readF32(device, xIn, T * S4 * F32), await readF32(device, s.x, T * S4 * F32),
                           await readF32(device, prev, T * 24 * F32)];
    const rms = (a) => Math.sqrt(a.reduce((q, v) => q + v * v, 0) / a.length);
    console.log(`pass of ${T}: stream rms in ${rms(x0).toExponential(3)}, out ${rms(x1).toExponential(3)}, `
        + `finite ${x1.every(Number.isFinite) && mix.every(Number.isFinite)}`);
    if (DUMP) {
        mkdirSync(DUMP, { recursive: true });
        const put = (name, a) => writeFileSync(join(DUMP, name), Buffer.from(a.buffer, a.byteOffset, a.byteLength));
        put('x_in.f32', x0);
        put('x_out.f32', x1);
        put('mix_out.f32', mix);
        writeFileSync(join(DUMP, 'meta.json'), JSON.stringify({ model: source.ref, layers: LAYERS, T, D: d.hidden,
            ids: idsAt(0, T), f16Stores: cache.f16 }, null, 1));
        console.log(`dumped to ${DUMP}`);
    }
    xIn.destroy();
}

// Keep-warm as a serving Runner runs it (stage.js KEEP_WARM_MS): rounds
// throughout, these blocks having no offload cut to hold them off.
let warming = !COLD;
const warmed = warming ? warmLanes(device, makeWarmKernel(device), { active: () => warming }) : null;

// --- decode timing over a real context ---
if (STEPS > 0) {
    // The spot-check pass filled [0, T); the context continues from there.
    let past = T;
    while (past < T + CTX) {
        const n = Math.min(CHUNK, T + CTX - past);
        const enc = device.createCommandEncoder();
        pass(idsAt(past, n), past, enc);
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        past += n;
    }
    // A serving peer has been warm for a while; the driver takes seconds to
    // raise the clocks.
    if (!COLD) await new Promise((r) => setTimeout(r, 10_000));
    const times = [], encodes = [];
    let built = 0;
    for (let i = 0; i < WARM + STEPS; i++) {
        const t = performance.now(), c0 = counters();
        const enc = device.createCommandEncoder();
        pass(idsAt(past, 1), past, enc);
        const cmd = enc.finish();
        const te = performance.now();
        device.queue.submit([cmd]);
        await device.queue.onSubmittedWorkDone();
        if (i >= WARM) {
            times.push(performance.now() - t);
            encodes.push(te - t);
            built += counters().bindGroupsBuilt - c0.bindGroupsBuilt;
        }
        past++;
        // The wait for the next job.
        await new Promise((r) => setTimeout(r, GAP));
    }
    times.sort((a, b) => a - b);
    const med = times[times.length >> 1];
    console.log(`decode at context ${past}: median ${med.toFixed(2)} ms per token through ${LAYERS.length} blocks `
        + `(${(med / LAYERS.length).toFixed(2)} ms per block; min ${times[0].toFixed(2)}, max ${times.at(-1).toFixed(2)}; `
        + `${COLD ? 'cold' : 'keep-warm'})`);
    encodes.sort((a, b) => a - b);
    console.log(`CPU encode: median ${encodes[encodes.length >> 1].toFixed(2)} ms per token; `
        + `${(built / STEPS).toFixed(1)} bind groups built per token`);

    if (PROFILE) {
        // Level 1: the blocks' pass as the GPU ran it. Level 2: per kernel,
        // each in a pass of its own, so read its column as shares.
        const step = async (level) => {
            const prof = makeGpuProf(device, level);
            const enc = device.createCommandEncoder();
            pass(idsAt(past, 1), past, enc, null, prof);
            prof.finish(enc);
            device.queue.submit([enc.finish()]);
            await device.queue.onSubmittedWorkDone();
            await prof.map();
            past++;
            return prof.collect();
        };
        const whole = await step(1);
        const k = await step(2);
        console.log(`GPU: ${whole.gpuMs} ms for the blocks' pass; ${k.dispatches} dispatches, `
            + `${k.kernelMs} ms summed one pass each`);
        const rows = Object.entries(k.kernels).sort((a, b) => b[1].gpuMs - a[1].gpuMs);
        console.log('| kernel | n | GPU ms | share |\n|---|--:|--:|--:|');
        for (const [name, r] of rows) {
            console.log(`| ${name.replace(/^ds\//, '')} | ${r.n} | ${r.gpuMs.toFixed(3)} | `
                + `${(100 * r.gpuMs / k.kernelMs).toFixed(1)}% |`);
        }
    }
}

warming = false;
await warmed;
device.destroy();
process.exit(0);
