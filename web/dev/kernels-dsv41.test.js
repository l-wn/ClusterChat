// Tests for web/model/kernels-dsv41.js (DeepSeek V4.1). Each kernel runs in
// every build the device has (subgroups or workgroup memory; f32 or integer
// activations) against a CPU reference written from docs/deepseek-v41.md and
// tools/dsv41_ref.py, not from the WGSL. Dims are odd on purpose, as in
// kernels.test.js, and a batched call must give each row the bits a one-row
// call gives.
//
// testsDsv41(device, r) adds its rows to kernels.test.js's reporter.

import { uploadF32, uploadU32, uploadQ8, makeStorage, makeStorageF16, readF32, withPass } from '../model/kernels.js';
import {
    dsCaps, uploadMxfp4, quantX32, moeGusFp4, moeDncFp4, moeRouteSqsp, swigluClamp,
    hcPre, hcPost, ropePairs, ropePairsTable, compPool, engramGate, storeRows, groupedGemv,
    indexScores, blockMax, keepBits, topkRadix, sparseAttn, sparseAttnPartBytes,
    streamMean, dsparkMarkov, dsparkPartWords, dsparkConf,
} from '../model/kernels-dsv41.js';
import { quantizeQ8 } from '../hf/convert.js';
import { fromF16, toF16 } from '../f16.js';

// --- harness ---

function makeRng(seed) {
    let s = seed >>> 0;
    return () => {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        return s / 4294967296;
    };
}
const randF32 = (n, rng, scale = 1) => Float32Array.from({ length: n }, () => (rng() * 2 - 1) * scale);
function run(device, label, record) {
    const enc = device.createCommandEncoder({ label });
    withPass(enc, record, label);
    device.queue.submit([enc.finish()]);
}
const readU32 = async (device, buf, n) => new Uint32Array((await readF32(device, buf, n * 4)).buffer);
const same = (a, b) => a.length === b.length && a.every((v, i) => Object.is(v, b[i]) || v === b[i]);
// atol scaled to the reference's magnitude.
const rel = (want, tol) => tol * Math.max(1e-6, ...Array.from(want, Math.abs));

// Every build the device can run, by name.
function builds(device) {
    const c = dsCaps(device);
    const out = [{ name: 'wg', sg: false, dot4: false }];
    if (c.sg) out.push({ name: 'sg', sg: true, dot4: false });
    if (c.dot4) out.push({ name: c.sg ? 'sg+dot4' : 'wg+dot4', sg: c.sg, dot4: true });
    return out;
}

// --- MXFP4 ---

const FP4 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6];

// A random MXFP4 table of `n` rows of K: { data (u8), scales (u8), deq (f32 [n, K]) }.
function randFp4(n, K, rng) {
    const data = new Uint8Array(n * K / 2), scales = new Uint8Array(n * K / 32);
    for (let i = 0; i < data.length; i++) data[i] = Math.floor(rng() * 256);
    for (let i = 0; i < scales.length; i++) scales[i] = 122 + Math.floor(rng() * 8);
    const deq = new Float32Array(n * K);
    for (let r = 0; r < n; r++) {
        for (let k = 0; k < K; k++) {
            const byte = data[(r * K + k) >> 1];
            const nib = k & 1 ? byte >> 4 : byte & 15;
            deq[r * K + k] = FP4[nib] * 2 ** (scales[(r * K + k) >> 5] - 127);
        }
    }
    return { data, scales, deq };
}

// The integer build's activations: per 32, d = amax/127 (f32), q = rint(x/d).
const rint = (v) => {
    const f = Math.floor(v), d = v - f;
    return d > 0.5 || (d === 0.5 && f % 2 !== 0) ? f + 1 : f;
};
function quantRows(x, rows, K) {
    const q = new Int8Array(rows * K), d = new Float32Array(rows * K / 32);
    for (let b = 0; b < rows * K / 32; b++) {
        let amax = 0;
        for (let i = 0; i < 32; i++) amax = Math.max(amax, Math.abs(x[b * 32 + i]));
        const dd = Math.fround(amax / 127);
        d[b] = dd;
        const inv = dd > 0 ? Math.fround(1 / dd) : 0;
        for (let i = 0; i < 32; i++) q[b * 32 + i] = Math.max(-127, Math.min(127, rint(Math.fround(x[b * 32 + i] * inv))));
    }
    return { q, d };
}
// What a row sees through the integer build: q * d per element.
function dequantRows(x, rows, K) {
    const { q, d } = quantRows(x, rows, K);
    return Float32Array.from(q, (v, i) => v * d[i >> 5]);
}

const silu = (g) => g / (1 + Math.exp(-g));
const clampSwiglu = (g, u, lim) => (lim > 0 ? silu(Math.min(g, lim)) * Math.max(-lim, Math.min(lim, u)) : silu(g) * u);
const dotRow = (a, ao, b, bo, K) => { let s = 0; for (let k = 0; k < K; k++) s += a[ao + k] * b[bo + k]; return s; };

function moeGusCPU(x, gate, up, sel, T, K, H, inter, lim) {
    const h = new Float32Array(T * K * inter);
    for (let p = 0; p < T * K; p++) {
        const row = Math.floor(p / K), e = sel[p];
        for (let c = 0; c < inter; c++) {
            const g = dotRow(x, row * H, gate, (e * inter + c) * H, H);
            const u = dotRow(x, row * H, up, (e * inter + c) * H, H);
            h[p * inter + c] = clampSwiglu(g, u, lim);
        }
    }
    return h;
}
function moeDncCPU(h, down, sel, selw, x0, T, K, inter, H) {
    const x = Float32Array.from(x0);
    for (let row = 0; row < T; row++) {
        for (let c = 0; c < H; c++) {
            let acc = 0;
            for (let k = 0; k < K; k++) {
                const p = row * K + k;
                acc += selw[p] * dotRow(h, p * inter, down, (sel[p] * H + c) * inter, inter);
            }
            x[row * H + c] += acc;
        }
    }
    return x;
}

async function testMoeFp4(device, r) {
    const rng = makeRng(41);
    const T = 3, K = 3, nExp = 5, H = 2560, inter = 96, lim = 1.5;   // H: 80 blocks, past one stride of 64
    const gate = randFp4(nExp * inter, H, rng), up = randFp4(nExp * inter, H, rng);
    const down = randFp4(nExp * H, inter, rng);
    const x = randF32(T * H, rng, 0.05);
    const sel = new Uint32Array([4, 0, 2, 1, 1, 3, 0, 4, 2]);
    const selw = randF32(T * K, rng);
    const xRes = randF32(T * H, rng);

    const G = uploadMxfp4(device, gate.data, gate.scales), P = uploadMxfp4(device, up.data, up.scales);
    const D = uploadMxfp4(device, down.data, down.scales);
    const X = uploadF32(device, x), S = uploadU32(device, sel), SW = uploadF32(device, selw);
    for (const b of builds(device)) {
        // The reference sees what the build sees: the activations as quantized.
        const xs = b.dot4 ? dequantRows(x, T, H) : x;
        const wantH = moeGusCPU(xs, gate.deq, up.deq, sel, T, K, H, inter, lim);
        const Hb = makeStorage(device, T * K * inter * 4);
        run(device, 'moe_gus_fp4', (pass) => moeGusFp4(device, pass, X, G, P, S, Hb, T, K, H, inter, lim, b));
        const gotH = await readF32(device, Hb, T * K * inter * 4);
        r.close(`moe_gus_fp4 ${b.name}`, gotH, wantH, rel(wantH, 2e-5));
        const free = moeGusCPU(xs, gate.deq, up.deq, sel, T, K, H, inter, 0);
        r.assert(`moe_gus_fp4 ${b.name}: the clamp is exercised`, free.some((v, i) => Math.abs(v - wantH[i]) > 1e-3));

        const hs = b.dot4 ? dequantRows(gotH, T * K, inter) : gotH;
        const wantX = moeDncCPU(hs, down.deq, sel, selw, xRes, T, K, inter, H);
        const Xb = uploadF32(device, xRes);
        run(device, 'moe_dnc_fp4', (pass) => moeDncFp4(device, pass, Hb, D, S, SW, Xb, T, K, inter, H, b));
        const gotX = await readF32(device, Xb, T * H * 4);
        r.close(`moe_dnc_fp4 ${b.name}`, gotX, wantX, rel(wantX, 2e-5));

        // One row alone has the bits it has in the batch.
        const H1 = makeStorage(device, K * inter * 4);
        const X1 = uploadF32(device, x.subarray(H, 2 * H));
        const S1 = uploadU32(device, sel.subarray(K, 2 * K));
        run(device, 'moe_gus_fp4 1', (pass) => moeGusFp4(device, pass, X1, G, P, S1, H1, 1, K, H, inter, lim, b));
        const one = await readF32(device, H1, K * inter * 4);
        r.assert(`moe_gus_fp4 ${b.name}: a row alone = the row in a batch`, same(one, gotH.subarray(K * inter, 2 * K * inter)));

        // Split-range binding path (>2 GiB MXFP4 tables on Dawn/Vulkan): split
        // the 5-expert table at expert 3 (`maxBind = 3 * expBytes`) and verify
        // bitwise equality across experts below and above eSplit.
        if ((device.limits?.maxStorageBuffersPerShaderStage ?? 8) >= 10) {
            const expBytes = inter * (H / 2);
            const sb = { ...b, maxBind: 3 * expBytes };
            const Hs = makeStorage(device, T * K * inter * 4);
            run(device, 'moe_gus_fp4 split', (pass) => moeGusFp4(device, pass, X, G, P, S, Hs, T, K, H, inter, lim, sb));
            const gotHs = await readF32(device, Hs, T * K * inter * 4);
            r.assert(`moe_gus_fp4 ${b.name}: split binding bit-identical`, same(gotHs, gotH));
            const Xs = uploadF32(device, xRes);
            run(device, 'moe_dnc_fp4 split', (pass) => moeDncFp4(device, pass, Hs, D, S, SW, Xs, T, K, inter, H, sb));
            const gotXs = await readF32(device, Xs, T * H * 4);
            r.assert(`moe_dnc_fp4 ${b.name}: split binding bit-identical`, same(gotXs, gotX));
        }
    }
    if (dsCaps(device).dot4) {
        // The integer build against the exact one: q8 activations cost ~1%.
        const want = moeGusCPU(x, gate.deq, up.deq, sel, T, K, H, inter, 0);
        const Hb = makeStorage(device, T * K * inter * 4);
        run(device, 'moe_gus_fp4', (pass) => moeGusFp4(device, pass, X, G, P, S, Hb, T, K, H, inter, 0, { dot4: true }));
        const got = await readF32(device, Hb, T * K * inter * 4);
        r.close('moe_gus_fp4 dot4 vs exact activations', got, want, rel(want, 0.03));
    }
}

async function testQuantX32(device, r) {
    const rng = makeRng(7);
    const rows = 3, K = 96;
    const x = randF32(rows * K, rng);
    x[5] = 0.5 * Math.max(...Array.from(x.subarray(0, 32), Math.abs));   // a tie, maybe
    x.fill(0, 32, 64);                                                    // an all-zero block
    const { q, d } = quantRows(x, rows, K);
    const xq = makeStorage(device, rows * K), xd = makeStorage(device, rows * K / 8);
    run(device, 'quant_x32', (pass) => quantX32(device, pass, uploadF32(device, x), xq, xd, rows, K));
    const gotQ = new Int8Array((await readF32(device, xq, rows * K)).buffer);
    const gotD = await readF32(device, xd, rows * K / 8);
    // Unpack (x0,x2,x4,x6)(x1,x3,x5,x7) per 8 back to element order.
    const un = new Int8Array(rows * K);
    for (let o = 0; o < rows * K / 8; o++) {
        for (let j = 0; j < 4; j++) { un[o * 8 + 2 * j] = gotQ[o * 8 + j]; un[o * 8 + 2 * j + 1] = gotQ[o * 8 + 4 + j]; }
    }
    r.assert('quant_x32: int8 values and order', same(un, q), `${[...un.slice(0, 8)]} vs ${[...q.slice(0, 8)]}`);
    r.assert('quant_x32: scales', same(gotD, d));
}

// --- router ---

const softplus = (x) => (x > 20 ? x : Math.log1p(Math.exp(x)));
function routeCPU(logits, bias, T, nExp, K, stride, scale) {
    const sel = new Uint32Array(T * K), selw = new Float32Array(T * K);
    for (let t = 0; t < T; t++) {
        const s = Array.from({ length: nExp }, (_, i) => Math.sqrt(softplus(logits[t * stride + i])));
        const order = s.map((v, i) => [Math.fround(Math.fround(v) + bias[i]), i])
            .sort((a, b) => b[0] - a[0] || a[1] - b[1]).slice(0, K).map(([, i]) => i);
        const sum = order.reduce((a, i) => a + s[i], 0);
        order.forEach((i, k) => { sel[t * K + k] = i; selw[t * K + k] = s[i] / (sum + 1e-20) * scale; });
    }
    return { sel, selw };
}

async function testRouteSqsp(device, r) {
    const rng = makeRng(13);
    const T = 3, nExp = 384, K = 6, stride = 385, scale = 1.5;
    const logits = randF32(T * stride, rng, 6);
    logits[7] = -40; logits[8] = 30; logits[stride + 3] = -18;        // the softplus branches
    const bias = randF32(nExp, rng, 0.5);
    const want = routeCPU(logits, bias, T, nExp, K, stride, scale);
    const sel = makeStorage(device, T * K * 4), selw = makeStorage(device, T * K * 4);
    run(device, 'moe_route_sqsp', (pass) => moeRouteSqsp(device, pass, uploadF32(device, logits),
        uploadF32(device, bias), sel, selw, T, nExp, K, stride, scale));
    const gotSel = await readU32(device, sel, T * K);
    r.assert('moe_route_sqsp: the experts (bias picks)', same(gotSel, want.sel), `${[...gotSel]} vs ${[...want.sel]}`);
    r.close('moe_route_sqsp: weights (unbiased, renormalized, scaled)', await readF32(device, selw, T * K * 4), want.selw, 2e-6);
}

async function testSwigluClamp(device, r) {
    const rng = makeRng(3);
    const N = 1029, lim = 2;
    const g = randF32(N, rng, 4), u = randF32(N, rng, 4);
    const out = makeStorage(device, N * 4);
    run(device, 'swiglu_clamp', (pass) => swigluClamp(device, pass, uploadF32(device, g), uploadF32(device, u), out, N, lim));
    r.close('swiglu_clamp', await readF32(device, out, N * 4), Float32Array.from(g, (v, i) => clampSwiglu(v, u[i], lim)), 2e-6);
}

// --- hyper-connections ---

const sigmoid = (v) => 1 / (1 + Math.exp(-v));
function hcMixesCPU(x, fn, base, sc, T, D, iters, eps, hcEps) {
    const out = new Float32Array(T * 24);
    for (let t = 0; t < T; t++) {
        const flat = x.subarray(t * 4 * D, (t + 1) * 4 * D);
        let ss = 0;
        for (const v of flat) ss += v * v;
        const rs = 1 / Math.sqrt(ss / (4 * D) + eps);
        const m = Array.from({ length: 24 }, (_, j) => dotRow(flat, 0, fn, j * 4 * D, 4 * D) * rs);
        for (let i = 0; i < 4; i++) {
            out[t * 24 + i] = sigmoid(m[i] * sc[0] + base[i]) + hcEps;
            out[t * 24 + 4 + i] = 2 * sigmoid(m[4 + i] * sc[1] + base[4 + i]);
        }
        let c = Array.from({ length: 4 }, (_, rr) => {
            const row = Array.from({ length: 4 }, (_, ss2) => m[8 + rr * 4 + ss2] * sc[2] + base[8 + rr * 4 + ss2]);
            const mx = Math.max(...row), e = row.map((v) => Math.exp(v - mx)), sum = e.reduce((a, b) => a + b);
            return e.map((v) => v / sum + hcEps);
        });
        const colNorm = () => { for (let j = 0; j < 4; j++) { const sum = c.reduce((a, row) => a + row[j], 0) + hcEps; for (const row of c) row[j] /= sum; } };
        const rowNorm = () => { c = c.map((row) => { const sum = row.reduce((a, b) => a + b) + hcEps; return row.map((v) => v / sum); }); };
        colNorm();
        for (let i = 1; i < iters; i++) { rowNorm(); colNorm(); }
        c.flat().forEach((v, i) => { out[t * 24 + 8 + i] = v; });
    }
    return out;
}

async function testHc(device, r) {
    const rng = makeRng(29);
    const T = 3, D = 333, iters = 20, eps = 1e-20, hcEps = 1e-6;
    const x = randF32(T * 4 * D, rng), fn = randF32(24 * 4 * D, rng, 0.05);
    const base = randF32(24, rng), sc = Float32Array.from([0.7, 1.3, 2.1]);
    const want = hcMixesCPU(x, fn, base, sc, T, D, iters, eps, hcEps);
    const X = uploadF32(device, x), FN = uploadF32(device, fn), B = uploadF32(device, base), SC = uploadF32(device, sc);
    // The collapse uses the previous sub-block's pre: any mix rows will do.
    const prev = Float32Array.from({ length: T * 24 }, () => rng());
    const w = randF32(D, rng);
    const wantN = new Float32Array(T * D);
    for (let t = 0; t < T; t++) {
        const v = Float32Array.from({ length: D }, (_, d) => [0, 1, 2, 3].reduce((a, s2) => a + prev[t * 24 + s2] * x[(t * 4 + s2) * D + d], 0));
        const rs = 1 / Math.sqrt(v.reduce((a, b) => a + b * b, 0) / D + eps);
        for (let d = 0; d < D; d++) wantN[t * D + d] = v[d] * rs * w[d];
    }
    const PREV = uploadF32(device, prev), WN = uploadF32(device, w);
    for (const b of builds(device).filter((bb) => !bb.dot4)) {
        const mix = makeStorage(device, T * 24 * 4), h = makeStorage(device, T * D * 4), hf = makeStorage(device, T * D * 4);
        run(device, 'hc_pre', (pass) => {
            hcPre(device, pass, X, PREV, WN, h, T, D, eps, { fn: FN, base: B, scale: SC, mix, iters, hcEps }, b);
            hcPre(device, pass, X, PREV, WN, hf, T, D, eps, null, b);
        });
        r.close(`hc_pre ${b.name}: mixes (projection, RMS scale, Sinkhorn)`, await readF32(device, mix, T * 24 * 4), want, 3e-6);
        const gh = await readF32(device, h, T * D * 4);
        r.close(`hc_pre ${b.name}: collapse by the previous pre, then RMSNorm`, gh, wantN, 3e-6);
        r.assert(`hc_pre ${b.name}: the final-norm build gives the same h`, same(await readF32(device, hf, T * D * 4), gh));
        const h1 = makeStorage(device, D * 4), m1 = makeStorage(device, 24 * 4);
        run(device, 'hc_pre 1', (pass) => hcPre(device, pass, uploadF32(device, x.subarray(4 * D, 8 * D)), uploadF32(device, prev.subarray(24, 48)),
            WN, h1, 1, D, eps, { fn: FN, base: B, scale: SC, mix: m1, iters, hcEps }, b));
        r.assert(`hc_pre ${b.name}: a token alone = the token in a batch`, same(await readF32(device, h1, D * 4), gh.subarray(D, 2 * D)));
    }
    const sums = [0, 1, 2, 3].map((j) => [0, 1, 2, 3].reduce((a, i) => a + want[8 + i * 4 + j], 0));
    r.assert('hc_pre: Sinkhorn leaves the columns stochastic', sums.every((v) => Math.abs(v - 1) < 1e-4), sums.join());
    const MIX = uploadF32(device, want);

    const o = randF32(T * D, rng);
    const wantP = new Float32Array(T * 4 * D);
    for (let t = 0; t < T; t++) {
        for (let s2 = 0; s2 < 4; s2++) {
            for (let d = 0; d < D; d++) {
                let acc = 0;
                for (let rr = 0; rr < 4; rr++) acc += want[t * 24 + 8 + rr * 4 + s2] * x[(t * 4 + rr) * D + d];
                wantP[(t * 4 + s2) * D + d] = want[t * 24 + 4 + s2] * o[t * D + d] + acc;
            }
        }
    }
    const XP = uploadF32(device, x);
    run(device, 'hc_post', (pass) => hcPost(device, pass, XP, uploadF32(device, o), MIX, T, D));
    r.close('hc_post (in place)', await readF32(device, XP, T * 4 * D * 4), wantP, 3e-6);
}

// --- RoPE ---

// Angles from tools/dsv41_ref.py rope_freqs(64, ...), at positions 1, 1000,
// 70000, pairs 0, 5, 13, 20, 31 (YaRN: theta 160000, orig 65536, factor 16,
// beta 32/1) and pairs 0, 13, 31 (plain theta 10000).
const YARN_GOLDEN = {
    1: [1.0, 0.15376456081867218, 0.007688228040933609, 0.0002969777851831168, 5.680528829543618e-07],
    1000: [1000.0, 153.76455688476562, 7.688228130340576, 0.29697778820991516, 0.0005680529284290969],
    70000: [70000.0, 10763.51953125, 538.1759643554688, 20.78844451904297, 0.03976370394229889],
};
const PLAIN_GOLDEN = { 1: [1.0, 0.023713737726211548, 0.0001333521504420787],
    1000: [1000.0, 23.71373748779297, 0.1333521455526352], 70000: [70000.0, 1659.9615478515625, 9.334650039672852] };

async function testRopePairs(device, r) {
    const yarn = { factor: 16, orig: 65536, betaFast: 32, betaSlow: 1 };
    const ty = ropePairsTable(device, 64, 160000, 70001, yarn), tp = ropePairsTable(device, 64, 10000, 70001);
    const gy = await readF32(device, ty, 70001 * 64 * 4), gp = await readF32(device, tp, 70001 * 64 * 4);
    let worst = 0;
    for (const [pos, angs] of Object.entries(YARN_GOLDEN)) {
        [0, 5, 13, 20, 31].forEach((i, k) => {
            worst = Math.max(worst, Math.abs(gy[(pos * 32 + i) * 2] - Math.cos(angs[k])), Math.abs(gy[(pos * 32 + i) * 2 + 1] - Math.sin(angs[k])));
        });
    }
    for (const [pos, angs] of Object.entries(PLAIN_GOLDEN)) {
        [0, 13, 31].forEach((i, k) => {
            worst = Math.max(worst, Math.abs(gp[(pos * 32 + i) * 2] - Math.cos(angs[k])), Math.abs(gp[(pos * 32 + i) * 2 + 1] - Math.sin(angs[k])));
        });
    }
    r.assert('rope_pairs: YaRN and plain tables equal dsv41_ref angles', worst < 1e-6, `worst ${worst.toExponential(2)}`);

    // Rows of 3 heads x 40, rotating the last 16 at positions 5 + 2t, then back.
    const rng = makeRng(17);
    const T = 5, nH = 3, D = 40, rd = 16, base = 5, step = 2;
    const x = randF32(T * nH * D, rng);
    const want = Float32Array.from(x);
    for (let t = 0; t < T; t++) {
        for (let h = 0; h < nH; h++) {
            for (let i = 0; i < rd / 2; i++) {
                const at = t * nH * D + h * D + (D - rd) + 2 * i, k = ((base + step * t) * 32 + i) * 2;
                const c = gp[k], sn = gp[k + 1], a = x[at], b = x[at + 1];
                want[at] = a * c - b * sn;
                want[at + 1] = a * sn + b * c;
            }
        }
    }
    const tbl = ropePairsTable(device, rd, 10000, 64);
    const tblData = await readF32(device, tbl, 64 * rd * 4);
    for (let t = 0; t < T; t++) for (let h = 0; h < nH; h++) for (let i = 0; i < rd / 2; i++) {
        const at = t * nH * D + h * D + (D - rd) + 2 * i, k = ((base + step * t) * rd / 2 + i) * 2;
        const c = tblData[k], sn = tblData[k + 1], a = x[at], b = x[at + 1];
        want[at] = a * c - b * sn;
        want[at + 1] = a * sn + b * c;
    }
    const B = uploadF32(device, x);
    run(device, 'rope_pairs', (pass) => ropePairs(device, pass, B, T, nH, D, rd, nH * D, base, step, tbl));
    const got = await readF32(device, B, x.length * 4);
    r.close('rope_pairs: adjacent pairs of the last rd, stepped positions', got, want, 2e-6);
    run(device, 'rope_pairs inv', (pass) => ropePairs(device, pass, B, T, nH, D, rd, nH * D, base, step, tbl, true));
    r.close('rope_pairs: the inverse undoes it', await readF32(device, B, x.length * 4), x, 3e-6);
}

// --- compressor, Engram, KV rows, grouped projection ---

async function testCompPool(device, r) {
    const rng = makeRng(5);
    const n = 7, HD = 72, rr = 2;
    const kv = randF32(n * rr * HD, rng), g = randF32(n * rr * HD, rng, 4);
    const want = new Float32Array(n * HD);
    for (let j = 0; j < n; j++) for (let c = 0; c < HD; c++) {
        const gs = Array.from({ length: rr }, (_, i) => g[(j * rr + i) * HD + c]);
        const mx = Math.max(...gs), e = gs.map((v) => Math.exp(v - mx)), sum = e.reduce((a, b) => a + b);
        want[j * HD + c] = e.reduce((a, v, i) => a + kv[(j * rr + i) * HD + c] * (v / sum), 0);
    }
    const out = makeStorage(device, n * HD * 4);
    run(device, 'comp_pool', (pass) => compPool(device, pass, uploadF32(device, kv), uploadF32(device, g), out, n, HD, rr));
    r.close('comp_pool: softmax-gated pairs', await readF32(device, out, n * HD * 4), want, 2e-6);
}

async function testEngramGate(device, r) {
    const rng = makeRng(9);
    const T = 3, D = 300, eps = 1e-20;
    const x = randF32(T * 4 * D, rng), kv = randF32(T * 5 * D, rng), qw = randF32(4 * D, rng), kw = randF32(4 * D, rng);
    const want = Float32Array.from(x);
    for (let t = 0; t < T; t++) for (let s2 = 0; s2 < 4; s2++) {
        let sx = 0, sk = 0, sd = 0;
        for (let d = 0; d < D; d++) {
            const xv = x[(t * 4 + s2) * D + d], kk = kv[t * 5 * D + s2 * D + d];
            sx += xv * xv; sk += kk * kk; sd += xv * qw[s2 * D + d] * kw[s2 * D + d] * kk;
        }
        const dt = sd / Math.sqrt(sx / D + eps) / Math.sqrt(sk / D + eps) / Math.sqrt(D);
        const gate = sigmoid(Math.sign(dt) * Math.sqrt(Math.max(Math.abs(dt), 1e-6)));
        for (let d = 0; d < D; d++) want[(t * 4 + s2) * D + d] += gate * kv[t * 5 * D + 4 * D + d];
    }
    for (const b of builds(device).filter((bb) => !bb.dot4)) {
        const X = uploadF32(device, x);
        run(device, 'engram_gate', (pass) => engramGate(device, pass, X, uploadF32(device, kv), uploadF32(device, qw), uploadF32(device, kw), T, D, eps, b));
        r.close(`engram_gate ${b.name}`, await readF32(device, X, x.length * 4), want, 3e-6);
    }
}

async function testStoreRows(device, r) {
    const rng = makeRng(21);
    const n = 5, D = 24, base = 6, mod = 8;
    const src = randF32(n * D, rng);
    const want = new Float32Array(mod * D);
    for (let i = 0; i < n; i++) want.set(src.subarray(i * D, (i + 1) * D), ((base + i) % mod) * D);
    const dst = makeStorage(device, mod * D * 4);
    run(device, 'store_rows', (pass) => storeRows(device, pass, uploadF32(device, src), dst, n, D, base, mod));
    r.assert('store_rows: f32 ring wraps', same(await readF32(device, dst, mod * D * 4), want));
    if (dsCaps(device).f16) {
        const h = makeStorageF16(device, mod * D);
        run(device, 'store_rows f16', (pass) => storeRows(device, pass, uploadF32(device, src), h, n, D, base, mod));
        const got = fromF16(new Uint16Array((await readF32(device, h, mod * D * 2)).buffer));
        r.assert('store_rows: f16 rounds like toF16', same(got, fromF16(toF16(want))));
    }
}

async function testGroupedGemv(device, r) {
    const rng = makeRng(31);
    const M = 11, G = 3, Kg = 64, Rg = 40, N = G * Rg;
    const x = randF32(M * G * Kg, rng), w = randF32(N * Kg, rng);
    const ref = (wd) => {
        const y = new Float32Array(M * N);
        for (let m = 0; m < M; m++) for (let n = 0; n < N; n++) y[m * N + n] = dotRow(x, m * G * Kg + Math.floor(n / Rg) * Kg, wd, n * Kg, Kg);
        return y;
    };
    const X = uploadF32(device, x);
    const Y = makeStorage(device, M * N * 4);
    run(device, 'grouped_gemv f32', (pass) => groupedGemv(device, pass, X, uploadF32(device, w), Y, M, G, Kg, Rg));
    const want = ref(w);
    const got = await readF32(device, Y, M * N * 4);
    r.close('grouped_gemv f32 (two row chunks)', got, want, 2e-5);
    const { q, scales } = quantizeQ8(w, N, Kg);
    const wq = Float32Array.from(q, (v, i) => v * scales[Math.floor(i / 64)]);
    const Y8 = makeStorage(device, M * N * 4);
    run(device, 'grouped_gemv q8', (pass) => groupedGemv(device, pass, X, uploadQ8(device, new Uint8Array(q.buffer), scales, 64), Y8, M, G, Kg, Rg));
    const got8 = await readF32(device, Y8, M * N * 4);
    r.close('grouped_gemv q8', got8, ref(wq), 2e-5);
    const Y1 = makeStorage(device, N * 4 * 64);
    run(device, 'grouped_gemv 1', (pass) => groupedGemv(device, pass, uploadF32(device, x.subarray(9 * G * Kg, 10 * G * Kg)), uploadF32(device, w), Y1, 1, G, Kg, Rg));
    run(device, 'grouped_gemv 0', (pass) => groupedGemv(device, pass, X, uploadF32(device, w), Y1, 0, G, Kg, Rg));
    r.assert('grouped_gemv: a row alone = the row in a batch', same(await readF32(device, Y1, N * 4), got.subarray(9 * N, 10 * N)));
}

// --- indexer, top-k, attention ---

const NEG = -Infinity;
function topkCPU(vals, rows, n, stride, k) {
    const out = new Int32Array(rows * k).fill(-1);
    for (let t = 0; t < rows; t++) {
        const fin = [];
        for (let j = 0; j < n; j++) { const v = vals[t * stride + j]; if (v !== NEG && !Number.isNaN(v)) fin.push([v, j]); }
        fin.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
        fin.slice(0, k).map(([, j]) => j).sort((a, b) => a - b).forEach((j, i) => { out[t * k + i] = j; });
    }
    return out;
}

async function testTopkRadix(device, r) {
    const rng = makeRng(77);
    const cases = [
        { rows: 4, n: 1000, k: 37 },          // plain
        { rows: 2, n: 70001, k: 512 },        // a long row (radix over many buckets)
        { rows: 3, n: 300, k: 512 },          // fewer finite than k: -1 padded
    ];
    for (const { rows, n, k } of cases) {
        const stride = n + 3;
        const v = randF32(rows * stride, rng);
        for (let i = 0; i < v.length; i += 7) v[i] = NEG;                   // masked entries
        for (let i = 3; i < v.length; i += 11) v[i] = v[i - 1];             // ties
        for (let i = 5; i < v.length; i += 13) v[i] = 0.25;                 // many ties at one value
        v[stride + 9] = Infinity;                                            // a pinned entry
        const want = topkCPU(v, rows, n, stride, k);
        const idx = makeStorage(device, rows * k * 4);
        run(device, 'topk_radix', (pass) => topkRadix(device, pass, uploadF32(device, v), idx, rows, n, stride, k));
        const got = new Int32Array((await readF32(device, idx, rows * k * 4)).buffer);
        const bad = got.findIndex((x, i) => x !== want[i]);
        r.assert(`topk_radix n=${n} k=${k}`, bad < 0, bad < 0 ? '' : `at ${bad}: got ${got[bad]} want ${want[bad]}`);
    }
    // -0 and +0 tie (the lower index wins), and an empty row is all -1.
    const zs = Float32Array.from([-0, 0, 0.5, -0, 0, NEG, -1]);
    const zi = makeStorage(device, 4 * 4);
    run(device, 'topk_radix zeros', (pass) => topkRadix(device, pass, uploadF32(device, zs), zi, 1, zs.length, zs.length, 4));
    const zg = new Int32Array((await readF32(device, zi, 16)).buffer);
    r.assert('topk_radix: -0 ties +0, lowest indices first', same(zg, Int32Array.from([0, 1, 2, 3])), `${[...zg]}`);
    const ei = uploadF32(device, new Float32Array(8).fill(7));
    run(device, 'topk_radix empty', (pass) => topkRadix(device, pass, uploadF32(device, new Float32Array(4)), ei, 2, 0, 0, 4));
    const eg = new Int32Array((await readF32(device, ei, 32)).buffer);
    r.assert('topk_radix: an empty row is all -1', eg.every((v) => v === -1), `${[...eg]}`);
}

function indexScoresCPU(q, w, keys, T, nh, ID, N, T_past, ratio, keep, bs) {
    const out = new Float32Array(T * N);
    for (let t = 0; t < T; t++) {
        const len = Math.floor((T_past + t + 1) / ratio);
        for (let j = 0; j < N; j++) {
            let s = 0;
            for (let h = 0; h < nh; h++) s += Math.max(0, dotRow(q, (t * nh + h) * ID, keys, j * ID, ID)) * w[t * nh + h];
            const kept = !keep || keep[t].has(Math.floor(j / bs));
            out[t * N + j] = j < len && kept ? s : NEG;
        }
    }
    return out;
}
const finite = (a) => Float32Array.from(a, (v) => (v === NEG ? -1e30 : v));

async function testIndexer(device, r) {
    const rng = makeRng(55);
    const T = 5, nh = 6, ID = 128, N = 157, T_past = 150, ratio = 1, bs = 4;
    const q = randF32(T * nh * ID, rng), w = randF32(T * nh, rng), keys = randF32(N * ID, rng);
    const want = indexScoresCPU(q, w, keys, T, nh, ID, N, T_past, ratio, null, bs);
    const Q = uploadF32(device, q), Wb = uploadF32(device, w);
    const sc = makeStorage(device, T * N * 4);
    run(device, 'index_scores', (pass) => indexScores(device, pass, Q, Wb, uploadF32(device, keys), null, sc, T, nh, ID, N, N, T_past, ratio, bs));
    const got = await readF32(device, sc, T * N * 4);
    r.assert('index_scores: -inf exactly where invisible', got.every((v, i) => (v === NEG) === (want[i] === NEG)));
    r.close('index_scores: relu(q.k) * w over heads', finite(got), finite(want), rel(want.filter((v) => v !== NEG), 2e-6));
    const sc1 = makeStorage(device, N * 4);
    run(device, 'index_scores 1', (pass) => indexScores(device, pass, uploadF32(device, q.subarray(3 * nh * ID, 4 * nh * ID)),
        uploadF32(device, w.subarray(3 * nh, 4 * nh)), uploadF32(device, keys), null, sc1, 1, nh, ID, N, N, T_past + 3, ratio, bs));
    r.assert('index_scores: a query alone = the query in a batch', same(await readF32(device, sc1, N * 4), got.subarray(3 * N, 4 * N)));

    // Candidate blocks (block max, the newest block pinned, top 9 blocks),
    // then the scores of a later layer masked to them.
    const nB = Math.ceil(N / bs), kb = 9, words = Math.ceil(nB / 32);
    const bm = makeStorage(device, T * nB * 4), bidx = makeStorage(device, T * kb * 4), keep = makeStorage(device, T * words * 4);
    run(device, 'candidates', (pass) => {
        blockMax(device, pass, sc, bm, T, N, N, bs, T_past, ratio, nB);
        topkRadix(device, pass, bm, bidx, T, nB, nB, kb);
        keepBits(device, pass, bidx, keep, T, kb, words);
    });
    const keepSets = [];
    for (let t = 0; t < T; t++) {
        const len = Math.floor((T_past + t + 1) / ratio);
        const blocks = Array.from({ length: nB }, (_, b) => {
            let m = NEG;
            for (let j = b * bs; j < Math.min(N, (b + 1) * bs); j++) m = Math.max(m, want[t * N + j]);
            return b === Math.floor((len - 1) / bs) ? Infinity : m;
        });
        const pickd = topkCPU(Float32Array.from(blocks), 1, nB, nB, kb);
        keepSets.push(new Set([...pickd].filter((b) => b >= 0)));
    }
    const gotKeep = new Uint32Array((await readF32(device, keep, T * words * 4)).buffer);
    const keepOk = keepSets.every((set, t) => Array.from({ length: nB }, (_, b) => ((gotKeep[t * words + (b >> 5)] >> (b & 31)) & 1) === (set.has(b) ? 1 : 0)).every(Boolean));
    r.assert('block_max + topk_radix + keep_bits: the candidate blocks', keepOk);
    const q2 = randF32(T * nh * ID, rng);
    const want2 = indexScoresCPU(q2, w, keys, T, nh, ID, N, T_past, ratio, keepSets, bs);
    const sc2 = makeStorage(device, T * N * 4);
    run(device, 'index_scores masked', (pass) => indexScores(device, pass, uploadF32(device, q2), Wb, uploadF32(device, keys), keep, sc2, T, nh, ID, N, N, T_past, ratio, bs));
    const got2 = await readF32(device, sc2, T * N * 4);
    r.assert('index_scores: masked to the candidate blocks', got2.every((v, i) => (v === NEG) === (want2[i] === NEG)));
    r.close('index_scores: masked values', finite(got2), finite(want2), rel(want2.filter((v) => v !== NEG), 2e-6));

    if (dsCaps(device).f16) {
        const k16 = toF16(keys);
        const kh = makeStorageF16(device, N * ID);
        device.queue.writeBuffer(kh, 0, k16);
        const want3 = indexScoresCPU(q, w, fromF16(k16), T, nh, ID, N, T_past, 2, null, bs);
        const sc3 = makeStorage(device, T * N * 4);
        run(device, 'index_scores f16', (pass) => indexScores(device, pass, Q, Wb, kh, null, sc3, T, nh, ID, N, N, T_past, 2, bs));
        const got3 = await readF32(device, sc3, T * N * 4);
        r.assert('index_scores f16 keys, ratio 2: visibility', got3.every((v, i) => (v === NEG) === (want3[i] === NEG)));
        r.close('index_scores f16 keys', finite(got3), finite(want3), rel(want3.filter((v) => v !== NEG), 2e-6));
    }
}

// `blk`: the T rows are a DSpark block (no causal mask): each sees the W
// positions before T_past and the whole block.
function attnCPU(q, rowOf, T, H, HD, W, T_past, idx, kc, sink, scale, blk = false) {
    const out = new Float32Array(T * H * HD);
    for (let t = 0; t < T; t++) {
        const p = T_past + t, rows = [];
        const [lo, hi] = blk ? [Math.max(0, T_past - W), T_past + T - 1] : [Math.max(0, p - W + 1), p];
        for (let pos = lo; pos <= hi; pos++) rows.push(rowOf('w', pos));
        for (let i = 0; i < kc; i++) if (idx[t * kc + i] >= 0) rows.push(rowOf('c', idx[t * kc + i]));
        for (let h = 0; h < H; h++) {
            const s = rows.map((row) => dotRow(q, (t * H + h) * HD, row, 0, HD) * scale);
            const M = Math.max(...s), e = s.map((v) => Math.exp(v - M));
            const den = e.reduce((a, b) => a + b) + Math.exp(sink[h] - M);
            for (let d = 0; d < HD; d++) out[(t * H + h) * HD + d] = rows.reduce((a, row, j) => a + e[j] * row[d], 0) / den;
        }
    }
    return out;
}

async function testSparseAttn(device, r) {
    const rng = makeRng(99);
    const T = 4, H = 11, HD = 128, W = 150, ring = 160, T_past = 300, N = 90, kc = 40, scale = HD ** -0.5;
    const winRows = randF32(ring * HD, rng), comp = randF32(N * HD, rng);
    const posRow = (pos) => winRows.subarray((pos % ring) * HD, (pos % ring + 1) * HD);
    const q = randF32(T * H * HD, rng, 3), sink = randF32(H, rng, 2);
    const idx = new Int32Array(T * kc).fill(-1);
    for (let t = 0; t < T; t++) {
        const pickd = [...new Set(Array.from({ length: kc - 3 * t }, () => Math.floor(rng() * N)))].sort((a, b) => a - b);
        pickd.forEach((j, i) => { idx[t * kc + i] = j; });
    }
    const rowOf = (kind, i) => (kind === 'w' ? posRow(i) : comp.subarray(i * HD, (i + 1) * HD));
    const want = attnCPU(q, rowOf, T, H, HD, W, T_past, idx, kc, sink, scale);
    const Q = uploadF32(device, q), S = uploadF32(device, sink), I = uploadU32(device, new Uint32Array(idx.buffer));
    const stores = [{ name: 'f32', win: uploadF32(device, winRows), comp: uploadF32(device, comp), want }];
    if (dsCaps(device).f16) {
        const w16 = makeStorageF16(device, ring * HD), c16 = makeStorageF16(device, N * HD);
        device.queue.writeBuffer(w16, 0, toF16(winRows));
        device.queue.writeBuffer(c16, 0, toF16(comp));
        const wr = fromF16(toF16(winRows)), cr = fromF16(toF16(comp));
        const rowOf16 = (kind, i) => (kind === 'w' ? wr.subarray((i % ring) * HD, (i % ring + 1) * HD) : cr.subarray(i * HD, (i + 1) * HD));
        stores.push({ name: 'f16', win: w16, comp: c16, want: attnCPU(q, rowOf16, T, H, HD, W, T_past, idx, kc, sink, scale) });
    }
    const part = makeStorage(device, sparseAttnPartBytes(T, H, HD, W, kc));
    for (const st of stores) {
        for (const b of builds(device).filter((bb) => !bb.dot4)) {
            const fold = makeStorage(device, T * H * HD * 4), split = makeStorage(device, T * H * HD * 4);
            run(device, 'sparse_attn', (pass) => {
                sparseAttn(device, pass, Q, st.win, st.comp, I, S, fold, T, H, HD, ring, W, T_past, kc, scale, { sg: b.sg });
                sparseAttn(device, pass, Q, st.win, st.comp, I, S, split, T, H, HD, ring, W, T_past, kc, scale, { sg: b.sg, split: true, part });
            });
            const gf = await readF32(device, fold, T * H * HD * 4), gs = await readF32(device, split, T * H * HD * 4);
            r.close(`sparse_attn ${st.name} ${b.name}: window + selected rows + sink`, gf, st.want, 2e-6);
            r.assert(`sparse_attn ${st.name} ${b.name}: split + reduce = fold, bitwise`, same(gf, gs));
            // Query 2 alone.
            const one = makeStorage(device, H * HD * 4);
            run(device, 'sparse_attn 1', (pass) => sparseAttn(device, pass, uploadF32(device, q.subarray(2 * H * HD, 3 * H * HD)), st.win, st.comp,
                uploadU32(device, new Uint32Array(idx.slice(2 * kc, 3 * kc).buffer)), S, one, 1, H, HD, ring, W, T_past + 2, kc, scale, { sg: b.sg }));
            r.assert(`sparse_attn ${st.name} ${b.name}: a query alone = the query in a batch`, same(await readF32(device, one, H * HD * 4), gf.subarray(2 * H * HD, 3 * H * HD)));
        }
    }
    // A sink far above every score: the output is tiny but finite and
    // right (the sink joins the max, so nothing overflows).
    const bigSink = Float32Array.from({ length: H }, (_, h) => 150 + h);
    const oS = makeStorage(device, T * H * HD * 4), oS2 = makeStorage(device, T * H * HD * 4);
    run(device, 'sparse_attn sink', (pass) => {
        sparseAttn(device, pass, Q, stores[0].win, stores[0].comp, I, uploadF32(device, bigSink), oS, T, H, HD, ring, W, T_past, kc, scale);
        sparseAttn(device, pass, Q, stores[0].win, stores[0].comp, I, uploadF32(device, bigSink), oS2, T, H, HD, ring, W, T_past, kc, scale, { split: true, part });
    });
    const wantS = attnCPU(q, rowOf, T, H, HD, W, T_past, idx, kc, bigSink, scale);
    const gS = await readF32(device, oS, T * H * HD * 4);
    r.close('sparse_attn: a sink 150+ above the scores', gS, wantS, 1e-30 + rel(wantS, 2e-6));
    r.assert('sparse_attn: ... and the split build agrees bitwise', same(gS, await readF32(device, oS2, T * H * HD * 4)));

    // A window-only layer, early in the sequence (fewer rows than W).
    const o0 = makeStorage(device, T * H * HD * 4);
    run(device, 'sparse_attn window', (pass) => sparseAttn(device, pass, Q, stores[0].win, null, null, S, o0, T, H, HD, ring, W, 3, 0, scale));
    r.close('sparse_attn: window only, short history', await readF32(device, o0, T * H * HD * 4),
        attnCPU(q, rowOf, T, H, HD, W, 3, new Int32Array(0), 0, sink, scale), 2e-6);
}

// The real model's shapes: attention with head dim 512 (four vec4 per lane),
// the indexer at 32 heads x 128 (its staged query is exactly 16 KiB).
async function testRealShapes(device, r) {
    const rng = makeRng(512);
    const T = 2, H = 8, HD = 512, W = 128, ring = 136, T_past = 200, N = 60, kc = 24, scale = HD ** -0.5;
    const winRows = randF32(ring * HD, rng), comp = randF32(N * HD, rng), q = randF32(T * H * HD, rng, 2), sink = randF32(H, rng);
    const idx = new Int32Array(T * kc).fill(-1);
    for (let t = 0; t < T; t++) for (let i = 0; i < kc - 5 * t; i++) idx[t * kc + i] = 2 * i + t;
    const rowOf = (kind, i) => (kind === 'w' ? winRows.subarray((i % ring) * HD, (i % ring + 1) * HD) : comp.subarray(i * HD, (i + 1) * HD));
    const want = attnCPU(q, rowOf, T, H, HD, W, T_past, idx, kc, sink, scale);
    const part = makeStorage(device, sparseAttnPartBytes(T, H, HD, W, kc));
    for (const b of builds(device).filter((bb) => !bb.dot4)) {
        const o = makeStorage(device, T * H * HD * 4), o2 = makeStorage(device, T * H * HD * 4);
        const args = [uploadF32(device, q), uploadF32(device, winRows), uploadF32(device, comp),
            uploadU32(device, new Uint32Array(idx.buffer)), uploadF32(device, sink)];
        run(device, 'sparse_attn 512', (pass) => {
            sparseAttn(device, pass, ...args, o, T, H, HD, ring, W, T_past, kc, scale, { sg: b.sg });
            sparseAttn(device, pass, ...args, o2, T, H, HD, ring, W, T_past, kc, scale, { sg: b.sg, split: true, part });
        });
        const g = await readF32(device, o, T * H * HD * 4);
        r.close(`sparse_attn ${b.name}: head dim 512`, g, want, 2e-6);
        r.assert(`sparse_attn ${b.name}: head dim 512, split = fold`, same(g, await readF32(device, o2, T * H * HD * 4)));
    }
    {   // A small head dim (the tiny oracle's 64): 16 lanes per head.
        const H6 = 3, D6 = 64, ring6 = 20, W6 = 12;
        const wr = randF32(ring6 * D6, rng), q6 = randF32(T * H6 * D6, rng, 2), s6 = randF32(H6, rng);
        const rowOf6 = (kind, i) => wr.subarray((i % ring6) * D6, (i % ring6 + 1) * D6);
        const want6 = attnCPU(q6, rowOf6, T, H6, D6, W6, 7, new Int32Array(0), 0, s6, D6 ** -0.5);
        for (const b of builds(device).filter((bb) => !bb.dot4)) {
            const o6 = makeStorage(device, T * H6 * D6 * 4);
            run(device, 'sparse_attn 64', (pass) => sparseAttn(device, pass, uploadF32(device, q6), uploadF32(device, wr), null, null,
                uploadF32(device, s6), o6, T, H6, D6, ring6, W6, 7, 0, D6 ** -0.5, { sg: b.sg }));
            r.close(`sparse_attn ${b.name}: head dim 64`, await readF32(device, o6, T * H6 * D6 * 4), want6, 2e-6);
        }
    }
    const nh = 32, ID = 128, NK = 300;
    const qi = randF32(T * nh * ID, rng), wi = randF32(T * nh, rng), keys = randF32(NK * ID, rng);
    const wantI = indexScoresCPU(qi, wi, keys, T, nh, ID, NK, NK, 1, null, 8);
    const sc = makeStorage(device, T * NK * 4);
    run(device, 'index_scores 32x128', (pass) => indexScores(device, pass, uploadF32(device, qi), uploadF32(device, wi), uploadF32(device, keys), null, sc, T, nh, ID, NK, NK, NK, 1, 8));
    const gi = await readF32(device, sc, T * NK * 4);
    r.close('index_scores: 32 heads x 128 (16 KiB staged)', finite(gi), finite(wantI), rel(wantI.filter((v) => v !== NEG), 2e-6));
}

// The DSpark drafter's pieces (dsv41.js dsDraft): the block attention, the
// main_hidden stream mean, the on-GPU Markov chain and the confidence head.
async function testDspark(device, r) {
    const rng = makeRng(2026);
    {   // A block of 5 at 40 over a ring of W + 5: no causal mask inside it.
        const T = 5, H = 3, HD = 64, W = 12, ring = W + T, P = 40;
        const wr = randF32(ring * HD, rng), q = randF32(T * H * HD, rng, 2), sk = randF32(H, rng);
        const rowOf = (kind, i) => wr.subarray((i % ring) * HD, (i % ring + 1) * HD);
        for (const [P0, label] of [[P, 'full ring'], [4, 'short history']]) {
            const want = attnCPU(q, rowOf, T, H, HD, W, P0, new Int32Array(0), 0, sk, HD ** -0.5, true);
            for (const b of builds(device).filter((bb) => !bb.dot4)) {
                const o = makeStorage(device, T * H * HD * 4);
                run(device, 'sparse_attn blk', (pass) => sparseAttn(device, pass, uploadF32(device, q), uploadF32(device, wr), null, null,
                    uploadF32(device, sk), o, T, H, HD, ring, W, P0, 0, HD ** -0.5, { sg: b.sg, blk: true }));
                r.close(`sparse_attn ${b.name}: DSpark block, ${label}`, await readF32(device, o, T * H * HD * 4), want, 2e-6);
            }
        }
    }
    {   // main_hidden: the stream mean into a slice of a wider row.
        const T = 3, D = 70, NT = 3, ti = 1;
        const x = randF32(T * 4 * D, rng);
        const out = makeStorage(device, T * NT * D * 4);
        run(device, 'stream_mean', (pass) => streamMean(device, pass, uploadF32(device, x), out, T, D, NT * D, ti * D));
        const g = await readF32(device, out, T * NT * D * 4);
        const want = new Float32Array(T * D);
        let got = new Float32Array(T * D);
        for (let t = 0; t < T; t++) {
            for (let dd = 0; dd < D; dd++) {
                let a = x[t * 4 * D + dd];
                for (let st = 1; st < 4; st++) a = Math.fround(a + x[(t * 4 + st) * D + dd]);
                want[t * D + dd] = Math.fround(a / 4);
                got[t * D + dd] = g[t * NT * D + ti * D + dd];
            }
        }
        r.assert('stream_mean: the 4 streams summed in order, / 4, into its slice', same(got, want));
    }
    // The Markov chain: logits[i] += head . embed[tok[i]], tok[i+1] = argmax.
    for (const [V, R, fmt] of [[1001, 32, 'f32'], [1001, 32, 'q8'], [777, 256, 'q8'], [777, 256, 'f32']]) {
        const B = 4, D = 48;
        const head = randF32(V * R, rng), emb = randF32(V * R, rng);
        const upl = (a) => {
            if (fmt === 'f32') return { buf: uploadF32(device, a), deq: a };
            const { q, scales } = quantizeQ8(a, V, R, 64);
            const ng = Math.ceil(R / 64);
            return { buf: uploadQ8(device, new Uint8Array(q.buffer), scales, 64),
                     deq: Float32Array.from(q, (v, i) => v * scales[Math.floor(i / R) * ng + Math.floor((i % R) / 64)]) };
        };
        const H = upl(head), E = upl(emb);
        const lg = randF32(B * V, rng, 3);
        const tok0 = 17;
        // CPU: the chain, in f64 sums.
        const wantL = Float32Array.from(lg), ids = [tok0], me = new Float32Array(B * R);
        for (let i = 0; i < B; i++) {
            for (let k = 0; k < R; k++) me[i * R + k] = E.deq[ids[i] * R + k];
            let best = 0;
            for (let v = 0; v < V; v++) {
                wantL[i * V + v] += dotRow(H.deq, v * R, me, i * R, R);
                if (wantL[i * V + v] > wantL[i * V + best]) best = v;
            }
            ids.push(best);
        }
        const L = uploadF32(device, lg), tok = uploadF32(device, new Float32Array(1 + 2 * B).fill(0));
        device.queue.writeBuffer(tok, 0, new Float32Array([tok0]));
        const ME = makeStorage(device, B * R * 4), part = makeStorage(device, dsparkPartWords(V) * 4);
        run(device, 'dspark_markov', (pass) => dsparkMarkov(device, pass, L, tok, H.buf, E.buf, ME, part, B, V, R));
        const gIds = Array.from(await readF32(device, tok, (1 + B) * 4), Math.round);
        r.assert(`dspark_markov ${fmt} R=${R}: the chain's ids [${gIds.slice(1)}]`, gIds.join() === ids.join());
        r.close(`dspark_markov ${fmt} R=${R}: logits with the bias`, await readF32(device, L, B * V * 4), wantL, rel(wantL, 2e-6));
        r.close(`dspark_markov ${fmt} R=${R}: the embeddings kept`, await readF32(device, ME, B * R * 4), me, 1e-6);
        if (fmt === 'f32' && R === 32) {
            // Confidence: [h, me] . w per row.
            const h = randF32(B * D, rng), w = randF32(D + R, rng);
            const out = makeStorage(device, (1 + 2 * B) * 4);
            run(device, 'dspark_conf', (pass) => dsparkConf(device, pass, uploadF32(device, h), ME, uploadF32(device, w), out, B, D, R, 1 + B));
            const want = Float32Array.from({ length: B }, (_, t) => dotRow(h, t * D, w, 0, D) + dotRow(me, t * R, w, D, R));
            r.close('dspark_conf: [hidden, markov embedding] . w', (await readF32(device, out, (1 + 2 * B) * 4)).subarray(1 + B), want, rel(want, 2e-6));
        }
    }
}

export async function testsDsv41(device, r) {
    await testDspark(device, r);
    await testQuantX32(device, r);
    await testMoeFp4(device, r);
    await testRouteSqsp(device, r);
    await testSwigluClamp(device, r);
    await testHc(device, r);
    await testRopePairs(device, r);
    await testCompPool(device, r);
    await testEngramGate(device, r);
    await testStoreRows(device, r);
    await testGroupedGemv(device, r);
    await testTopkRadix(device, r);
    await testIndexer(device, r);
    await testSparseAttn(device, r);
    await testRealShapes(device, r);
}
