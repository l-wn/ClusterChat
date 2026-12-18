// The DSpark drafter's cost at the real model's dims (dsv41.js dsDraft), on
// this GPU, with random weights in the q8 build's formats: no download, and
// the cost does not depend on the values. Under Dawn (the CLI's WebGPU).
//
//   node tools/dsv41-draft.gpu.mjs [--blocks 5,8] [--steps 20] [--experts 16] [--cold]
//
// Dims from the release's config (hidden 5120, 64 heads x 512, q_lora 1280,
// o 8 x 1024, window 128, experts of 2304 top-3, vocab 129280, Markov rank
// 256). `--experts` sets how many routed experts each stage holds (the
// release has 128): a block reads B x K expert slots whatever the count, so
// fewer only saves memory. The embedding and head share one q8 table.
// Reports each block size's draft (median GPU ms, timestamp queries) and a
// per-kernel split, and one committed row's dsDraftAdvance.

import { openGpu } from '../cli/gpu.js';
import { uploadF32, uploadQ8, makeStorage, withPass } from '../web/model/kernels.js';
import { setWgslLanguageFeatures, uploadMxfp4 } from '../web/model/kernels-dsv41.js';
import { makeGpuProf } from '../web/model/gpuprof.js';
import { makeWarmKernel, warmLanes } from '../web/model/keepwarm.js';
import { makeDsDrafter, makeDsDraftCache, dsDraftAdvance, dsDraft, dsDraftRead, dsDraftShapes } from '../web/model/dsv41.js';

const argv = process.argv.slice(2);
const arg = (f, v) => { const i = argv.indexOf(f); return i >= 0 ? argv[i + 1] : v; };
const BLOCKS = arg('--blocks', '5,8').split(',').map(Number);
const STEPS = Number(arg('--steps', '20'));
const NEXP = Number(arg('--experts', '16'));
const COLD = argv.includes('--cold');

const gpu = await openGpu();
setWgslLanguageFeatures(gpu.wgslLanguageFeatures);
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
const want = 4 * 2 ** 30;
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

const D = 5120, V = 129280, R = 256, HD = 512;
const d = {
    hidden: D, n_layer: 43, n_heads: 64, head_dim: HD, rot_dim: 64, vocab: V, rms_eps: 1e-20, rope_theta: 10000,
    ds: { qLora: 1280, oLora: 1024, oGroups: 8, window: 128, ratios: [], owners: [], sources: [], ownerOf: [], sourceOf: [],
          index: { nh: 64, dim: 128, topk: 512 }, cand: { source: -1, topk: 8, bs: 8 }, hc: { iters: 20, eps: 1e-6 },
          routeScale: 1.5, swigluLimit: 10, engram: null },
    moe: { nExp: 384, K: 6, inter: 2304, sharedInter: 2304 },
    mtp: { dspark: { stages: 3, blockSize: 5, noise: 128799, targets: [37, 38, 39], rank: R, nExp: NEXP, K: 3, window: 128 } },
};

// Random weights: q8 matrices scaled to keep unit activations, f32 vectors.
let seed = 1;
const rnd = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
const F32_NAMES = /^(hc_|attn_sink|router|.*norm$|confidence)/;
function q8(n, K) {
    const data = new Uint8Array(n * K);
    for (let i = 0; i < data.length; i += 4096) data.fill(Math.floor(rnd() * 256), i, i + 4096);
    for (let i = 0; i < data.length; i += 97) data[i] = Math.floor(rnd() * 256);
    const scales = new Float32Array(n * Math.ceil(K / 64)).fill(1 / (64 * Math.sqrt(K)));
    return uploadQ8(device, data, scales, 64);
}
const f32 = (n, v) => uploadF32(device, Float32Array.from({ length: n }, () => (v ?? (rnd() * 2 - 1) * 0.05)));
const stages = [];
let bytes = 0;
for (let s = 0; s < 3; s++) {
    const w = {};
    for (const [name, shape] of Object.entries(dsDraftShapes(d, s))) {
        const n = shape.reduce((a, b) => a * b, 1);
        if (/norm$/.test(name)) w[name] = f32(n, 1);
        else if (F32_NAMES.test(name) || shape.length === 1) w[name] = f32(n);
        else { w[name] = q8(shape[0], shape[1]); bytes += n; }
    }
    const fp4 = (rows, K) => {
        const data = new Uint8Array(NEXP * rows * K / 2);
        for (let i = 0; i < data.length; i += 4096) data.fill(Math.floor(rnd() * 256), i, i + 4096);
        bytes += data.length;
        return uploadMxfp4(device, data, new Uint8Array(NEXP * rows * K / 32).fill(120));
    };
    const m = d.moe;
    w.experts = { gate: fp4(m.inter, D), up: fp4(m.inter, D), down: fp4(D, m.inter) };
    stages.push(w);
}
const table = q8(V, D);
bytes += V * D;
console.log(`weights: ${(bytes / 2 ** 30).toFixed(2)} GiB (q8 dense, MXFP4 experts x ${NEXP} per stage, one embed/head table)`);

const tMax = 64;
const dr = makeDsDrafter(device, d, { stages }, { wte: table, head: table, blockMax: Math.max(...BLOCKS), tMax });
const dc = makeDsDraftCache(device, dr);
const src = makeStorage(device, tMax * 3 * D * 4);
device.queue.writeBuffer(src, 0, Float32Array.from({ length: tMax * 3 * D }, () => rnd() * 2 - 1));
// A context: 2 x 64 committed rows (fills the 128-row window).
for (let a = 0; a < 128; a += tMax) {
    const enc = device.createCommandEncoder();
    withPass(enc, (pass) => dsDraftAdvance(device, pass, dr, dc, src, tMax, a));
    device.queue.submit([enc.finish()]);
}
await device.queue.onSubmittedWorkDone();

let warming = !COLD;
const warmed = warming ? warmLanes(device, makeWarmKernel(device), { active: () => warming }) : null;
if (!COLD) await new Promise((r) => setTimeout(r, 8000));

const med = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];
async function timed(level, record) {
    const prof = makeGpuProf(device, level);
    const enc = device.createCommandEncoder();
    withPass(enc, record, 'draft', prof);
    prof.finish(enc);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await prof.map();
    return prof.collect();
}
let P = 128;
for (const B of BLOCKS) {
    const g = [];
    for (let i = 0; i < STEPS + 3; i++) {
        const r = await timed(1, (pass) => dsDraft(device, pass, dr, dc, 1234 + i, P, { blockSize: B }));
        if (i >= 3) g.push(r.gpuMs);
        await dsDraftRead(device, dr, B);
        await new Promise((res) => setTimeout(res, 20));
    }
    console.log(`block ${B}: draft ${med(g).toFixed(3)} ms GPU (median of ${g.length}; min ${Math.min(...g).toFixed(3)})`);
    const k = await timed(2, (pass) => dsDraft(device, pass, dr, dc, 1234, P, { blockSize: B }));
    const rows = Object.entries(k.kernels).map(([n, r]) => [n.replace(/^[^/]*\//, ''), r]);
    const by = {};
    for (const [n, r] of rows) { const key = n.split(' ')[0]; (by[key] ??= { n: 0, ms: 0 }).n += r.n; by[key].ms += r.gpuMs; }
    console.log(`  ${k.dispatches} dispatches, ${k.kernelMs} ms summed one pass each; by kernel:`);
    for (const [n, r] of Object.entries(by).sort((a, b) => b[1].ms - a[1].ms).slice(0, 12)) {
        console.log(`    ${n.padEnd(20)} ${String(r.n).padStart(4)}  ${r.ms.toFixed(3)} ms  ${(100 * r.ms / k.kernelMs).toFixed(1)}%`);
    }
    console.log('  the matmuls:');
    for (const [n, r] of rows.filter(([n]) => n.startsWith('matmul')).sort((a, b) => b[1].gpuMs - a[1].gpuMs)) {
        console.log(`    ${n.padEnd(36)} ${String(r.n).padStart(4)}  ${r.gpuMs.toFixed(3)} ms`);
    }
}
{
    const g = [];
    for (let i = 0; i < STEPS; i++) {
        dc.fed = P;
        const r = await timed(1, (pass) => dsDraftAdvance(device, pass, dr, dc, src, 1, P));
        g.push(r.gpuMs);
    }
    console.log(`advance, one committed row: ${med(g).toFixed(3)} ms GPU (median of ${g.length})`);
}
warming = false;
await warmed;
device.destroy();
process.exit(0);
