// Correctness tests for every kernel in kernels.js.
//
// Each test builds random inputs, runs the GPU kernel, and compares against a
// CPU reference. The references are written from the spec in docs/model.md,
// not from the WGSL, so a mistake in a shader is not copied into its
// reference.
//
// Every dim in a test is a different number, and none is a multiple of its
// kernel's workgroup size. This exposes swapped strides (T_act vs N_max vs D)
// and missing bounds checks on the partial last workgroup, which round or
// equal dims would hide.
//
// Run with runAllTests(device), which returns { ok, rows }. The rows name each
// kernel that failed. engine.js refuses to serve on a failure and reports the
// names.

import {
    F32, DIMS, uploadF32, uploadF16, uploadQ8, makeStorage, readF32,
    matmulNobias, GEMV_ROWS_MAX, topkRows, topkPairs, argmaxRows, gatherEmbedNoPos, rmsnorm, reshapeHeads, storeKV, kvRowWords, dequantKV, uploadU32, rope,
    qkScoresGQA, kBiasScores, causalSoftmax, attnAVGQA, mergeHeads, addInplace, addBias, siluMul, withPass,
    sigmoidMul, roundF16, causalConv1d, l2NormalizeHeads, gatedDeltaNetStep, updateConvHistory,
    moeRoute, moeGus, moeDnc, sigmoidScaleAdd,
    qsaPrep, qsaPool, qsaScore, qsaSelect,
    hcNorm, siluScale, hcMix, hcWrite, hcExpand, zeroF32, pleGate, copyF32,
} from '../model/kernels.js';
import { sampleFromLogitsRow, sampleFromCandidates, candidatesFor } from '../model/sampling.js';
import { toF16, fromF16 } from '../f16.js';
import { testsDsv41 } from './kernels-dsv41.test.js';

// --- Harness ---

// Deterministic LCG, so a failing test reproduces on the next run.
function makeRng(seed) {
    let s = seed >>> 0;
    return () => {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        return s / 4294967296;
    };
}

// Values in [-1, 1), rounded to f32 so the CPU reference starts from the same
// bits the GPU sees.
function randF32(n, rng) {
    const a = new Float32Array(n);
    for (let i = 0; i < n; i++) a[i] = rng() * 2 - 1;
    return a;
}

function makeReporter() {
    const rows = [];
    return {
        rows,
        // Elementwise comparison against a reference array.
        close(name, got, want, atol = 1e-5) {
            if (got.length !== want.length) {
                rows.push({ name, ok: false, detail: `length ${got.length}, want ${want.length}` });
                return false;
            }
            let maxErr = 0, at = -1;
            for (let i = 0; i < got.length; i++) {
                if (!Number.isFinite(got[i])) {
                    rows.push({ name, ok: false, detail: `non-finite ${got[i]} at index ${i}` });
                    return false;
                }
                const e = Math.abs(got[i] - want[i]);
                if (e > maxErr) { maxErr = e; at = i; }
            }
            const ok = maxErr <= atol;
            rows.push({
                name, ok,
                detail: ok
                    ? `max err ${maxErr.toExponential(2)}`
                    : `max err ${maxErr.toExponential(2)} at [${at}]: got ${got[at]}, want ${want[at]}, atol ${atol}`,
            });
            return ok;
        },
        // A named boolean check.
        assert(name, ok, detail = '') {
            rows.push({ name, ok: !!ok, detail });
            return !!ok;
        },
    };
}

// Record one kernel call and submit it. `record` receives an open compute pass.
function submit(device, label, record) {
    const enc = device.createCommandEncoder({ label });
    withPass(enc, record, label);
    device.queue.submit([enc.finish()]);
}

// --- CPU references, from the spec (docs/model.md) ---

function matmulNobiasCPU(X, W, M, K, N) {
    const Y = new Float32Array(M * N);
    for (let row = 0; row < M; row++)
        for (let col = 0; col < N; col++) {
            let acc = 0;
            for (let i = 0; i < K; i++) acc += X[row * K + i] * W[col * K + i];
            Y[row * N + col] = acc;
        }
    return Y;
}

function gatherEmbedCPU(ids, wte, T, H) {
    const out = new Float32Array(T * H);
    for (let t = 0; t < T; t++)
        for (let h = 0; h < H; h++) out[t * H + h] = wte[ids[t] * H + h];
    return out;
}

function rmsnormCPU(x, weight, T, H, eps = DIMS.rms_eps) {
    const y = new Float32Array(T * H);
    for (let t = 0; t < T; t++) {
        let ms = 0;
        for (let h = 0; h < H; h++) { const v = x[t * H + h]; ms += v * v; }
        const scale = 1 / Math.sqrt(ms / H + eps);
        for (let h = 0; h < H; h++) y[t * H + h] = x[t * H + h] * scale * weight[h];
    }
    return y;
}

function reshapeHeadsCPU(src, T, nHeads, D) {
    const dst = new Float32Array(nHeads * T * D);
    for (let h = 0; h < nHeads; h++)
        for (let t = 0; t < T; t++)
            for (let d = 0; d < D; d++)
                dst[h * T * D + t * D + d] = src[t * nHeads * D + h * D + d];
    return dst;
}

function mergeHeadsCPU(heads, T, nHeads, D) {
    const out = new Float32Array(T * nHeads * D);
    for (let h = 0; h < nHeads; h++)
        for (let t = 0; t < T; t++)
            for (let d = 0; d < D; d++)
                out[t * nHeads * D + h * D + d] = heads[h * T * D + t * D + d];
    return out;
}

// Llama 3.1's "llama3" RoPE scaling, written from HF's public spec
// (transformers/modeling_rope_utils.py::_compute_llama3_parameters), not from
// kernels.js: unchanged at short wavelengths, divided by `factor` at long
// ones, and linearly blended in between.
function llama3InvFreqCPU(f0, { factor, low_freq_factor, high_freq_factor,
                                 original_max_position_embeddings: oldLen }) {
    const wavelen = (2 * Math.PI) / f0;
    const lowWavelen = oldLen / low_freq_factor, highWavelen = oldLen / high_freq_factor;
    if (wavelen < highWavelen) return f0;
    if (wavelen > lowWavelen) return f0 / factor;
    const smooth = (oldLen / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
    return smooth * f0 + (1 - smooth) * (f0 / factor);
}

// `interleaved` produces the GPT-J pairing, not Llama's split-half. Used only
// to check that the test can tell the two apart.
function ropeCPU(buf, nHeads, T, D, T_past, timeStride, row0,
                 { interleaved = false, theta = DIMS.rope_theta, scaling = null, rotDim = D } = {}) {
    const out = Float32Array.from(buf);
    const half = rotDim / 2;
    for (let h = 0; h < nHeads; h++)
        for (let t = 0; t < T; t++) {
            const base = h * timeStride * D + (row0 + t) * D;
            const absPos = T_past + t;
            for (let i = 0; i < half; i++) {
                let invFreq = Math.pow(theta, -(2 * i) / rotDim);
                if (scaling) invFreq = llama3InvFreqCPU(invFreq, scaling);
                const ang = absPos * invFreq;
                const c = Math.cos(ang), s = Math.sin(ang);
                const ia = interleaved ? 2 * i : i;
                const ib = interleaved ? 2 * i + 1 : i + half;
                const a = buf[base + ia], b = buf[base + ib];
                out[base + ia] = a * c - b * s;
                out[base + ib] = b * c + a * s;
            }
        }
    return out;
}

function qkScoresGQACPU(Q, K, T_new, T_act, N_max, D, nHeads, group) {
    const out = new Float32Array(nHeads * T_new * T_act);
    const scale = 1 / Math.sqrt(D);
    for (let h = 0; h < nHeads; h++) {
        const kvh = Math.floor(h / group);
        for (let i = 0; i < T_new; i++)
            for (let j = 0; j < T_act; j++) {
                let acc = 0;
                for (let d = 0; d < D; d++)
                    acc += Q[h * T_new * D + i * D + d] * K[kvh * N_max * D + j * D + d];
                out[h * T_new * T_act + i * T_act + j] = acc * scale;
            }
    }
    return out;
}

function causalSoftmaxCPU(scores, T_new, T_act, T_past, nHeads) {
    const out = Float32Array.from(scores);
    for (let h = 0; h < nHeads; h++)
        for (let i = 0; i < T_new; i++) {
            const base = h * T_new * T_act + i * T_act;
            const lim = T_past + i;                 // last visible column
            let max = -Infinity;
            for (let k = 0; k < T_act && k <= lim; k++) max = Math.max(max, scores[base + k]);
            let sum = 0;
            for (let k = 0; k < T_act; k++) {
                if (k <= lim) { const e = Math.exp(scores[base + k] - max); out[base + k] = e; sum += e; }
                else out[base + k] = 0;
            }
            for (let k = 0; k < T_act && k <= lim; k++) out[base + k] /= sum;
        }
    return out;
}

function attnAVGQACPU(scores, V, T_new, T_act, N_max, D, nHeads, group) {
    const out = new Float32Array(nHeads * T_new * D);
    for (let h = 0; h < nHeads; h++) {
        const kvh = Math.floor(h / group);
        for (let i = 0; i < T_new; i++)
            for (let d = 0; d < D; d++) {
                let acc = 0;
                for (let j = 0; j < T_act; j++)
                    acc += scores[h * T_new * T_act + i * T_act + j] * V[kvh * N_max * D + j * D + d];
                out[h * T_new * D + i * D + d] = acc;
            }
    }
    return out;
}

const addInplaceCPU = (a, b) => a.map((v, i) => v + b[i]);
const siluMulCPU = (g, up) => g.map((v, i) => (v / (1 + Math.exp(-v))) * up[i]);
const sigmoidMulCPU = (gate, a) => gate.map((v, i) => (1 / (1 + Math.exp(-v))) * a[i]);

// out[t,c] = silu of a depthwise causal conv of x over the last K positions,
// ending at absolute position T_past+t. x is indexed by absolute position.
// T_past=0 means the whole sequence is in x.
function causalConv1dCPU(x, weight, T, C, K, T_past = 0) {
    const out = new Float32Array(T * C);
    for (let t = 0; t < T; t++)
        for (let c = 0; c < C; c++) {
            let acc = 0;
            for (let k = 0; k < K; k++) {
                const tt = T_past + t - (K - 1) + k;
                if (tt >= 0) acc += weight[c * K + k] * x[tt * C + c];
            }
            out[t * C + c] = acc / (1 + Math.exp(-acc));
        }
    return out;
}

// The same conv, with reads before row 0 taken from a persistent [K-1,C] ring
// and not zero-padded. This is decode across jobs, where `x` holds only the
// current job's rows (T_past is 0; see causalConv1dSrc).
function causalConv1dHistCPU(x, weight, hist, T, C, K) {
    const out = new Float32Array(T * C);
    const Kh = K - 1;
    for (let t = 0; t < T; t++)
        for (let c = 0; c < C; c++) {
            let acc = 0;
            for (let k = 0; k < K; k++) {
                const tt = t - Kh + k;
                const v = tt >= 0 ? x[tt * C + c] : hist[(tt + Kh) * C + c];
                acc += weight[c * K + k] * v;
            }
            out[t * C + c] = acc / (1 + Math.exp(-acc));
        }
    return out;
}

// new_hist[r] = row (T_new-(K-1)+r) of the logical [hist ++ newRows] sequence.
// A negative row is in the old ring, a non-negative row in this chunk.
function updateConvHistoryCPU(hist, newRows, T_new, C, K) {
    const Kh = K - 1;
    const out = new Float32Array(Kh * C);
    for (let r = 0; r < Kh; r++) {
        const logical = T_new - Kh + r;
        for (let c = 0; c < C; c++) {
            out[r * C + c] = logical < 0 ? hist[(logical + Kh) * C + c] : newRows[logical * C + c];
        }
    }
    return out;
}

// y[t, srcHead*group+g, :] = L2-normalize(x[t,srcHead,:]), duplicated `group` times
function l2NormalizeHeadsCPU(x, T, srcHeads, D, group = 1) {
    const dstHeads = srcHeads * group;
    const out = new Float32Array(T * dstHeads * D);
    for (let t = 0; t < T; t++)
        for (let sh = 0; sh < srcHeads; sh++) {
            const base = (t * srcHeads + sh) * D;
            let ss = 0;
            for (let d = 0; d < D; d++) ss += x[base + d] * x[base + d];
            const scale = 1 / Math.sqrt(ss + 1e-6);
            for (let g = 0; g < group; g++) {
                const dstBase = (t * dstHeads + sh * group + g) * D;
                for (let d = 0; d < D; d++) out[dstBase + d] = x[base + d] * scale;
            }
        }
    return out;
}

// The Gated DeltaNet recurrence as one JS loop over T tokens. Checks that
// gatedDeltaNetStep gives the same result whether it runs the chunk in one
// dispatch or one dispatch per token with persistent state. The state must
// finish decaying before any column's kv_mem is read, so the loop has two
// phases.
function gatedDeltaNetCPU(q, k, v, aRaw, bRaw, ALog, dtBias, T, heads, Dk, Dv) {
    const S = new Float64Array(heads * Dk * Dv);
    const out = new Float32Array(T * heads * Dv);
    const qScale = 1 / Math.sqrt(Dk);
    for (let t = 0; t < T; t++)
        for (let h = 0; h < heads; h++) {
            const a = aRaw[t * heads + h] + dtBias[h];
            const softplus = a > 20 ? a + Math.log(1 + Math.exp(-a)) : Math.log(1 + Math.exp(a));
            const g = Math.exp(-Math.exp(ALog[h]) * softplus);
            const beta = 1 / (1 + Math.exp(-bRaw[t * heads + h]));
            const sBase = h * Dk * Dv;
            const qBase = (t * heads + h) * Dk, kBase = qBase, vBase = (t * heads + h) * Dv;

            for (let i = 0; i < Dk * Dv; i++) S[sBase + i] *= g;

            for (let vv = 0; vv < Dv; vv++) {
                let kv = 0;
                for (let kk = 0; kk < Dk; kk++) kv += S[sBase + kk * Dv + vv] * k[kBase + kk];
                const delta = (v[vBase + vv] - kv) * beta;

                let o = 0;
                for (let kk = 0; kk < Dk; kk++) {
                    const idx = sBase + kk * Dv + vv;
                    S[idx] += k[kBase + kk] * delta;
                    o += S[idx] * q[qBase + kk];
                }
                out[vBase + vv] = o * qScale;
            }
        }
    return out;
}

// --- Reference self-check ---
//
// Every GPU test is compared against the references above, so a bug in a
// reference would go unnoticed if the GPU had the same bug. These tests check
// the references against properties that hold by construction. They need no
// GPU and run first.

export function checkReferences(r = makeReporter()) {
    const rng = makeRng(99);

    // matmul on a hand-computed case with simple W rows. Checks the [out, in]
    // weight convention.
    {
        const X = new Float32Array([1, 2, 3, 4, 5, 6]);       // [2, 3]
        const W = new Float32Array([1, 0, 0, 0, 1, 0, 1, 1, 1, 2, 0, 1]); // [4, 3]
        const want = new Float32Array([1, 2, 6, 5, 4, 5, 15, 14]);
        r.close('ref  matmul_nobias vs hand-computed', matmulNobiasCPU(X, W, 2, 3, 4), want, 0);
    }

    // reshape and merge must be exact inverses.
    {
        const T = 3, nH = 4, D = 6;
        const src = randF32(T * nH * D, rng);
        const back = mergeHeadsCPU(reshapeHeadsCPU(src, T, nH, D), T, nH, D);
        r.close('ref  merge(reshape(x)) == x', back, src, 0);
    }

    // rmsnorm with weight=1 gives a mean of squares of 1 (apart from eps).
    {
        const T = 2, H = 40;
        const x = randF32(T * H, rng);
        const y = rmsnormCPU(x, new Float32Array(H).fill(1), T, H);
        let worst = 0;
        for (let t = 0; t < T; t++) {
            let ms = 0;
            for (let h = 0; h < H; h++) ms += y[t * H + h] ** 2;
            worst = Math.max(worst, Math.abs(ms / H - 1));
        }
        r.assert('ref  rmsnorm normalises to unit mean-square', worst < 1e-4,
            `worst |ms-1| ${worst.toExponential(2)}`);
    }

    // RoPE is a rotation: pair magnitudes are preserved, and position 0 is the
    // identity. Both hold for split-half and interleaved, so the test also
    // asserts that the two pairings give different results.
    {
        const nH = 2, T = 3, D = 8, T_past = 4, half = D / 2;
        const q = randF32(nH * T * D, rng);
        const rot = ropeCPU(q, nH, T, D, T_past, T, 0);
        let worstNorm = 0;
        for (let h = 0; h < nH; h++)
            for (let t = 0; t < T; t++) {
                const base = h * T * D + t * D;
                for (let i = 0; i < half; i++)
                    worstNorm = Math.max(worstNorm, Math.abs(
                        Math.hypot(rot[base + i], rot[base + i + half]) -
                        Math.hypot(q[base + i], q[base + i + half])));
            }
        r.assert('ref  rope preserves pair magnitude', worstNorm < 1e-6,
            `worst |Δ| ${worstNorm.toExponential(2)}`);

        const atZero = ropeCPU(q, nH, T, D, 0, T, 0);
        let z = 0;
        for (let h = 0; h < nH; h++)
            for (let d = 0; d < D; d++)
                z = Math.max(z, Math.abs(atZero[h * T * D + d] - q[h * T * D + d]));
        r.assert('ref  rope is identity at position 0', z === 0, `max |Δ| ${z}`);

        const inter = ropeCPU(q, nH, T, D, T_past, T, 0, { interleaved: true });
        let diff = 0;
        for (let i = 0; i < rot.length; i++) diff = Math.max(diff, Math.abs(rot[i] - inter[i]));
        r.assert('ref  split-half != interleaved', diff > 1e-3,
            `max diff ${diff.toExponential(2)}`);
    }

    // Softmax rows sum to 1, and masked columns are exactly zero.
    {
        const T_new = 3, T_past = 2, T_act = 5, nH = 2;
        const s = randF32(nH * T_new * T_act, rng);
        const p = causalSoftmaxCPU(s, T_new, T_act, T_past, nH);
        let worstSum = 0, leaked = 0;
        for (let h = 0; h < nH; h++)
            for (let i = 0; i < T_new; i++) {
                const base = h * T_new * T_act + i * T_act;
                let sum = 0;
                for (let k = 0; k < T_act; k++) {
                    sum += p[base + k];
                    if (k > T_past + i && p[base + k] !== 0) leaked++;
                }
                worstSum = Math.max(worstSum, Math.abs(sum - 1));
            }
        r.assert('ref  causal_softmax rows sum to 1', worstSum < 1e-6,
            `worst |Σ-1| ${worstSum.toExponential(2)}`);
        r.assert('ref  causal_softmax masks the future', leaked === 0, `${leaked} leaks`);
    }

    // With a one-hot scores row, attn_av must return that V row exactly. This
    // checks the GQA head mapping and the N_max cache stride.
    {
        const T_new = 1, T_act = 4, N_max = 9, D = 3, nH = 6, group = 3, nKV = nH / group;
        const V = randF32(nKV * N_max * D, rng);
        const scores = new Float32Array(nH * T_new * T_act);
        for (let h = 0; h < nH; h++) scores[h * T_act + 2] = 1;   // select key j=2
        const out = attnAVGQACPU(scores, V, T_new, T_act, N_max, D, nH, group);
        let worst = 0;
        for (let h = 0; h < nH; h++) {
            const kvh = Math.floor(h / group);
            for (let d = 0; d < D; d++)
                worst = Math.max(worst, Math.abs(out[h * D + d] - V[kvh * N_max * D + 2 * D + d]));
        }
        r.assert('ref  attn_av with one-hot scores selects that V row', worst === 0,
            `max |Δ| ${worst}`);
    }

    return r;
}

// --- Tests ---

async function testMatmulNobias(device, r) {
    const M = 5, K = 7, N = 11;                    // none a multiple of 8
    const rng = makeRng(1);
    const X = randF32(M * K, rng), W = randF32(N * K, rng);

    const xb = uploadF32(device, X), wb = uploadF32(device, W);
    const yb = makeStorage(device, M * N * F32);
    submit(device, 'matmul_nobias', (pass) => matmulNobias(device, pass, xb, wb, yb, M, K, N));

    r.close('matmul_nobias', await readF32(device, yb, M * N * F32),
        matmulNobiasCPU(X, W, M, K, N));
}

// --- f16 weights ---
//
// The shader reads an f16 weight and must widen it to f32 before accumulating.
// The test starts from chosen f16 bit patterns, decodes them to exact f32 in
// JS for the reference, and uploads the raw bytes. No f32 -> f16 encoding is
// involved, so no rounding routine needs testing.
//
// f16ToF32 is exact for every normal f16 value.
function f16ToF32(h) {
    const sign = (h & 0x8000) ? -1 : 1;
    const exp = (h >>> 10) & 0x1f;
    const man = h & 0x3ff;
    if (exp === 0) return sign * (2 ** -14) * (man / 1024);      // subnormal
    if (exp === 31) return man ? NaN : sign * Infinity;
    return sign * (2 ** (exp - 15)) * (1 + man / 1024);
}

// Random f16 values with exponents 11..18 (about 2^-4 to 2^3), the range of
// real weights, away from subnormals and the 65504 maximum.
function randF16Bits(n, rng) {
    const bits = new Uint16Array(n);
    for (let i = 0; i < n; i++) {
        const sign = rng() < 0.5 ? 0x8000 : 0;
        const exp = 11 + Math.floor(rng() * 8);
        bits[i] = sign | (exp << 10) | (Math.floor(rng() * 1024) & 0x3ff);
    }
    return bits;
}

async function testMatmulNobiasF16(device, r) {
    // A device without shader-f16 can still serve an f32 checkpoint, so the
    // test is skipped, not failed. loader.js refuses an f16 checkpoint on such
    // a device.
    if (!device.features?.has('shader-f16')) {
        r.assert('matmul_nobias f16 (skipped: no shader-f16 on this device)', true);
        return;
    }

    const M = 5, K = 7, N = 11;                    // none a multiple of 8
    const rng = makeRng(11);
    const X = randF32(M * K, rng);
    const wBits = randF16Bits(N * K, rng);
    const W = Float32Array.from(wBits, f16ToF32);  // the values the GPU sees

    const xb = uploadF32(device, X), wb = uploadF16(device, wBits);
    const yb = makeStorage(device, M * N * F32);
    submit(device, 'matmul_nobias f16',
        (pass) => matmulNobias(device, pass, xb, wb, yb, M, K, N));

    // The same tolerance as the f32 build: the weights are exact f16 values
    // and the accumulator is f32, so widening is the only extra step and it is
    // lossless. A looser tolerance would not catch an f16 accumulator.
    r.close('matmul_nobias f16 weights, f32 accumulate',
        await readF32(device, yb, M * N * F32), matmulNobiasCPU(X, W, M, K, N));
}

// --- the decode path ---
//
// M = 1 uses a different kernel from M > 1: a cooperative GEMV, not a tile.
// Every decoded token has this shape. Both builds are checked against the
// same CPU reference.
async function testMatmulNobiasGemv(device, r) {
    const rng = makeRng(21);

    // K much larger than the 256-thread workgroup, so the strided accumulation
    // loop wraps many times. K and N have no common factors with the workgroup
    // sizes.
    for (const [K, N, label] of [[7, 11, 'tiny'], [2053, 577, 'K >> workgroup']]) {
        const X = randF32(K, rng), W = randF32(N * K, rng);
        const xb = uploadF32(device, X), wb = uploadF32(device, W);
        const yb = makeStorage(device, N * F32);
        submit(device, 'matmul gemv', (pass) => matmulNobias(device, pass, xb, wb, yb, 1, K, N));
        // The tolerance scales with K: the reduction sums K products, and the
        // GPU's tree order differs from the reference's sequential order.
        r.close(`matmul_nobias M=1 (${label}, K=${K} N=${N})`,
            await readF32(device, yb, N * F32), matmulNobiasCPU(X, W, 1, K, N),
            1e-5 * Math.max(1, K / 64));
    }

    // The same shape with f16 weights, since decode is where f16 is used.
    // Exact f16 inputs and an f32 accumulator, so the f32 tolerance applies.
    if (device.features?.has('shader-f16')) {
        const K = 1031, N = 129;
        const X = randF32(K, rng);
        const wBits = randF16Bits(N * K, rng);
        const W = Float32Array.from(wBits, f16ToF32);
        const xb = uploadF32(device, X), wb = uploadF16(device, wBits);
        const yb = makeStorage(device, N * F32);
        submit(device, 'matmul gemv f16',
            (pass) => matmulNobias(device, pass, xb, wb, yb, 1, K, N));
        r.close('matmul_nobias M=1 with f16 weights',
            await readF32(device, yb, N * F32), matmulNobiasCPU(X, W, 1, K, N),
            1e-5 * Math.max(1, K / 64));
    } else {
        r.assert('matmul_nobias M=1 f16 (skipped: no shader-f16)', true);
    }

    // The kernel is selected by M, so a 1-row call and the first row of a
    // tiled call go through different code and must give the same numbers.
    {
        const K = 300, N = 40, M = GEMV_ROWS_MAX + 9;
        const X = randF32(M * K, rng), W = randF32(N * K, rng);
        const xb = uploadF32(device, X), wb = uploadF32(device, W);
        const y1 = makeStorage(device, N * F32), y2 = makeStorage(device, M * N * F32);
        submit(device, 'gemv row', (pass) => matmulNobias(device, pass, xb, wb, y1, 1, K, N));
        submit(device, 'tiled rows', (pass) => matmulNobias(device, pass, xb, wb, y2, M, K, N));
        const a = await readF32(device, y1, N * F32);
        const b = (await readF32(device, y2, M * N * F32)).slice(0, N);
        r.close('the M=1 and tiled kernels agree on the same row', a, b, 1e-4);
    }
}

// --- a few rows (a speculative verify) ---
//
// For 2 <= M <= GEMV_ROWS_MAX every row must match a one-row call. The kernels
// are written to give the same bits, so a verified token is the one plain
// decoding samples; the detail says whether this GPU does. Bit-exactness is
// not required to serve (the output is right either way), so the check is to
// the GEMV tolerance. web/dev/spec.test.js holds it to the bit.
async function testMatmulRowsBitwise(device, r) {
    const rng = makeRng(31);
    const same = (a, b) => a.length === b.length && a.every((v, i) => Object.is(v, b[i]));
    const maxDiff = (a, b) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);

    async function check(label, K, N, upload) {
        const wb = upload(K, N);
        let bitwise = true, worst = 0, scale = 0;
        // Every count up to 8, then each size past it (gemvRows pads to a
        // multiple of 8), one short of it so a padded row is not stored.
        // Peers run these tests at startup and each M costs M readbacks.
        const counts = [2, 3, 4, 5, 6, 7, 8];
        for (let M = 16; M <= GEMV_ROWS_MAX; M += 8) counts.push(M - 1, M);
        for (const M of counts) {
            const X = randF32(M * K, rng);
            const xb = uploadF32(device, X);
            const ym = makeStorage(device, M * N * F32);
            submit(device, `rows ${M}`, (pass) => matmulNobias(device, pass, xb, wb, ym, M, K, N));
            const rows = await readF32(device, ym, M * N * F32);
            for (let i = 0; i < M; i++) {
                const x1 = uploadF32(device, X.slice(i * K, (i + 1) * K));
                const y1 = makeStorage(device, N * F32);
                submit(device, 'row 1', (pass) => matmulNobias(device, pass, x1, wb, y1, 1, K, N));
                const one = await readF32(device, y1, N * F32);
                const row = rows.slice(i * N, (i + 1) * N);
                if (!same(one, row)) bitwise = false;
                worst = Math.max(worst, maxDiff(one, row));
                scale = Math.max(scale, ...one.map(Math.abs));
            }
        }
        r.assert(`matmul rows ${label} M=2..${GEMV_ROWS_MAX} match M=1`,
            worst <= 1e-5 * Math.max(1, K / 64) * Math.max(1, scale),
            bitwise ? 'bitwise' : `not bitwise, max diff ${worst.toExponential(2)}`);
    }

    // vec4 (K % 4 == 0), the scalar build, f16, and q8 with a partial group.
    await check('f32 vec4', 516, 77, (K, N) => uploadF32(device, randF32(N * K, rng)));
    await check('f32 scalar', 301, 45, (K, N) => uploadF32(device, randF32(N * K, rng)));
    if (device.features?.has('shader-f16')) {
        await check('f16', 516, 77, (K, N) => uploadF16(device, randF16Bits(N * K, rng)));
    } else {
        r.assert('matmul rows f16 (skipped: no shader-f16)', true);
    }
    // q8 at two group sizes, each with a partial last group and N not a
    // multiple of the columns a workgroup covers. Group 32 is the shipped
    // checkpoint's; past 8 rows both use matmulRowsQ8Src.
    for (const group of [64, 32]) {
        await check(`q8 group ${group}`, 6 * group + 32, 70, (K, N) => {
            const data = new Int8Array(N * K);
            for (let i = 0; i < data.length; i++) data[i] = Math.floor(rng() * 255) - 127;
            const scales = randF32(N * Math.ceil(K / group), rng);
            return uploadQ8(device, new Uint8Array(data.buffer), scales, group);
        });
    }

    // And against the CPU reference, so the rows are right as well as alike.
    {
        const M = 5, K = 516, N = 77;
        const X = randF32(M * K, rng), W = randF32(N * K, rng);
        const xb = uploadF32(device, X), wb = uploadF32(device, W);
        const yb = makeStorage(device, M * N * F32);
        submit(device, 'rows ref', (pass) => matmulNobias(device, pass, xb, wb, yb, M, K, N));
        r.close('matmul rows M=5 vs reference', await readF32(device, yb, M * N * F32),
            matmulNobiasCPU(X, W, M, K, N), 1e-5 * Math.max(1, K / 64));
    }
}

async function testGatherEmbed(device, r) {
    const T = 3, H = 70, vocab = 13;               // H not a multiple of 64
    const rng = makeRng(2);
    const wte = randF32(vocab * H, rng);
    const ids = new Float32Array([7, 0, 12]);      // kernel casts f32 -> u32

    const idb = uploadF32(device, ids), wb = uploadF32(device, wte);
    const ob = makeStorage(device, T * H * F32);
    submit(device, 'gather_embed', (pass) => gatherEmbedNoPos(device, pass, idb, wb, ob, T, H));

    r.close('gather_embed_nopos', await readF32(device, ob, T * H * F32),
        gatherEmbedCPU(ids, wte, T, H));
}

async function testRmsnorm(device, r) {
    const T = 3, H = 70;
    const rng = makeRng(3);
    const x = randF32(T * H, rng), w = randF32(H, rng);

    const xb = uploadF32(device, x), wb = uploadF32(device, w);
    const yb = makeStorage(device, T * H * F32);
    submit(device, 'rmsnorm', (pass) => rmsnorm(device, pass, xb, wb, yb, T, H));

    const got = await readF32(device, yb, T * H * F32);
    r.close('rmsnorm', got, rmsnormCPU(x, w, T, H));

    // With weight = 1 the normalized row must have a mean of squares of 1.
    // This catches a LayerNorm-style mean subtraction.
    const ones = new Float32Array(H).fill(1);
    const ob = uploadF32(device, ones);
    const yb2 = makeStorage(device, T * H * F32);
    submit(device, 'rmsnorm unit', (pass) => rmsnorm(device, pass, xb, ob, yb2, T, H));
    const g2 = await readF32(device, yb2, T * H * F32);

    let worst = 0;
    for (let t = 0; t < T; t++) {
        let ms = 0;
        for (let h = 0; h < H; h++) ms += g2[t * H + h] ** 2;
        worst = Math.max(worst, Math.abs(ms / H - 1));
    }
    r.assert('rmsnorm  mean-square == 1 (weight=1)', worst < 1e-4, `worst |ms-1| ${worst.toExponential(2)}`);
}

async function testReshapeMergeHeads(device, r) {
    const T = 3, nHeads = 4, D = 6;
    const rng = makeRng(4);
    const src = randF32(T * nHeads * D, rng);

    const sb = uploadF32(device, src);
    const hb = makeStorage(device, nHeads * T * D * F32);
    submit(device, 'reshape_heads', (pass) => reshapeHeads(device, pass, sb, hb, T, nHeads, D));
    const heads = await readF32(device, hb, nHeads * T * D * F32);
    r.close('reshape_heads', heads, reshapeHeadsCPU(src, T, nHeads, D));

    const mb = makeStorage(device, T * nHeads * D * F32);
    submit(device, 'merge_heads', (pass) => mergeHeads(device, pass, hb, mb, T, nHeads, D));
    const merged = await readF32(device, mb, T * nHeads * D * F32);
    r.close('merge_heads', merged, mergeHeadsCPU(heads, T, nHeads, D));

    // merge(reshape(x)) == x. Catches a pair of transposed strides that the
    // two references would each accept.
    r.close('reshape→merge round trip', merged, src, 0);
}

// An int8 cache for attention tests: `rows` is [N_max, nKV*D] f32, quantized
// by store_kv into a contiguous [nKV, N_max] cache. Returns the buffer and
// its contents read back as f32 [nKV, N_max, D], which the CPU references
// take as K or V, so they check the attention arithmetic on the exact values
// the kernels read.
async function int8Cache(device, rows, N_max, nKV, D) {
    const words = nKV * N_max * kvRowWords(D);
    const cb = makeStorage(device, words * 4);
    const sb = uploadF32(device, rows);
    submit(device, 'store_kv', (pass) => storeKV(device, pass, sb, cb, N_max, 0, N_max, nKV, D));
    const got = new Uint32Array((await readF32(device, cb, words * 4)).buffer);
    return { buf: cb, f32: dequantKV(got, D, nKV * N_max) };
}

// Reads a contiguous int8 cache's words.
const readWords = async (device, buf, n) => new Uint32Array((await readF32(device, buf, n * 4)).buffer);

async function testStoreKV(device, r) {
    const T_new = 3, T_past = 2, N_max = 11, nKV = 3;
    const rng = makeRng(5);
    const SENTINEL = 0xdeadbeef;

    for (const D of [16, 64]) {
        const QB = Math.min(32, D), RW = kvRowWords(D);
        const src = randF32(T_new * nKV * D, rng);
        // One block per row holds zeros only: its scale must be 0 and its
        // values exactly 0, not NaN.
        for (let i = 0; i < QB; i++) src[i] = 0;
        const sb = uploadF32(device, src);
        const words = nKV * N_max * RW;

        for (const rot of [0, D / 2]) {
            const cb = makeStorage(device, words * 4);
            device.queue.writeBuffer(cb, 0, new Uint32Array(words).fill(SENTINEL));
            submit(device, 'store_kv', (pass) => storeKV(device, pass, sb, cb, T_new, T_past, N_max, nKV, D,
                rot ? { theta: DIMS.rope_theta, rotDim: rot } : null));
            const got = await readWords(device, cb, words);
            const kind = rot ? `K, rot ${rot}` : 'V';

            // The expected values: the rows, rotated for K, head-major.
            const dense = new Float32Array(nKV * T_new * D);
            for (let t = 0; t < T_new; t++)
                for (let n = 0; n < nKV; n++)
                    dense.set(src.subarray((t * nKV + n) * D, (t * nKV + n + 1) * D), (n * T_new + t) * D);
            const want = rot ? ropeCPU(dense, nKV, T_new, D, T_past, T_new, 0, { rotDim: rot }) : dense;

            // Every value within half a step of its block's scale, and each
            // scale max|x|/127 of its block.
            let worstStep = 0, worstScale = 0, nan = 0;
            const f = new Float32Array(got.buffer);
            for (let n = 0; n < nKV; n++)
                for (let t = 0; t < T_new; t++) {
                    const row = n * N_max + T_past + t;
                    const deq = dequantKV(got, D, 1, row);
                    for (let b = 0; b < D / QB; b++) {
                        let amax = 0;
                        for (let i = 0; i < QB; i++) amax = Math.max(amax, Math.abs(want[(n * T_new + t) * D + b * QB + i]));
                        const scale = f[row * RW + D / 4 + b];
                        worstScale = Math.max(worstScale, Math.abs(scale - amax / 127) / Math.max(amax / 127, 1e-30));
                        for (let i = 0; i < QB; i++) {
                            const d = b * QB + i, x = deq[d];
                            if (Number.isNaN(x)) nan++;
                            const err = Math.abs(x - want[(n * T_new + t) * D + d]);
                            worstStep = Math.max(worstStep, amax ? err / (amax / 127) : err);
                        }
                    }
                }
            r.assert(`store_kv  ${kind}, D ${D}: each value within half a step`, worstStep <= 0.5 + 1e-3 && !nan,
                `worst ${worstStep.toFixed(4)} steps, ${nan} NaN`);
            r.assert(`store_kv  ${kind}, D ${D}: scale is max|x|/127`, worstScale < 1e-5,
                `worst relative ${worstScale.toExponential(2)}`);

            // Rows outside [T_past, T_past+T_new) must be unchanged. A wrong
            // head stride would write into a neighbouring head's rows.
            let clobbered = 0;
            for (let n = 0; n < nKV; n++)
                for (let t = 0; t < N_max; t++)
                    if (t < T_past || t >= T_past + T_new)
                        for (let w = 0; w < RW; w++)
                            if (got[(n * N_max + t) * RW + w] !== SENTINEL) clobbered++;
            r.assert(`store_kv  ${kind}, D ${D}: leaves the rest of the cache alone`, clobbered === 0,
                `${clobbered} clobbered words`);
        }
    }

    // A row's bytes depend only on that row: one T_new = 5 job and five
    // T_new = 1 jobs write the same words, and a paged cache holds the same
    // rows as a contiguous one. Rewinds, speculation and chunked prefill rely
    // on both.
    {
        const D = 64, T = 5, page = 4, N = 8, RW = kvRowWords(D);
        const src = randF32(T * nKV * D, rng);
        const sb = uploadF32(device, src);
        const rope = { theta: DIMS.rope_theta, rotDim: D / 4 };
        const whole = makeStorage(device, nKV * N * RW * 4), steps = makeStorage(device, nKV * N * RW * 4);
        submit(device, 'store_kv whole', (pass) => storeKV(device, pass, sb, whole, T, 1, N, nKV, D, rope));
        for (let t = 0; t < T; t++) {
            const one = uploadF32(device, src.subarray(t * nKV * D, (t + 1) * nKV * D));
            submit(device, 'store_kv step', (pass) => storeKV(device, pass, one, steps, 1, 1 + t, N, nKV, D, rope));
        }
        const a = await readWords(device, whole, nKV * N * RW), b = await readWords(device, steps, nKV * N * RW);
        let diff = 0;
        for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) diff++;
        r.assert('store_kv  one T=5 job writes the bits of five T=1 jobs', diff === 0, `${diff} words differ`);

        // Logical page p lives at physical page table[p]; 2 pages of 4 rows.
        const table = [1, 0];
        const paged = makeStorage(device, 2 * nKV * page * RW * 4);
        submit(device, 'store_kv paged', (pass) =>
            storeKV(device, pass, sb, paged, T, 1, page, nKV, D, rope, uploadU32(device, new Uint32Array(table))));
        const p = await readWords(device, paged, 2 * nKV * page * RW);
        let pdiff = 0;
        for (let n = 0; n < nKV; n++)
            for (let t = 1; t < 1 + T; t++) {
                const at = ((table[Math.floor(t / page)] * nKV + n) * page + t % page) * RW;
                for (let w = 0; w < RW; w++) if (p[at + w] !== a[(n * N + t) * RW + w]) pdiff++;
            }
        r.assert('store_kv  paged rows match contiguous bit for bit', pdiff === 0, `${pdiff} words differ`);
    }
}

// round_f16 must give web/f16.js's values bit for bit: the Runner converts its
// exit rows with f16.js, and that is lossless only for values the GPU already
// rounded the same way.
async function testRoundF16(device, r) {
    const rng = makeRng(23);
    const xs = [0, -0, NaN, Infinity, -Infinity, 65504, 65519, 65520, 1e9, -1e9,
                2 ** -24, 2 ** -25, 3 * 2 ** -25, 2 ** -14, 2 ** -15, 1, -1, 1 + 2 ** -11, 1 + 3 * 2 ** -11];
    // Every tie between neighbouring halves, both signs, and wide-range noise.
    const halves = fromF16(Uint16Array.from({ length: 0x7c00 }, (_, i) => i));
    for (let i = 0; i + 1 < halves.length; i++) {
        const mid = Math.fround((halves[i] + halves[i + 1]) / 2);
        xs.push(mid, -mid);
    }
    for (let i = 0; i < 50000; i++) xs.push((rng() - 0.5) * 2 ** (rng() * 40 - 25));
    const x = Float32Array.from(xs);
    const b = uploadF32(device, x);
    submit(device, 'round_f16', (pass) => roundF16(device, pass, b, x.length));
    const got = await readF32(device, b, x.length * F32);
    const want = fromF16(toF16(x));
    let bad = 0, first = -1;
    for (let i = 0; i < x.length; i++) {
        // ±inf clamp in f16.js; NaN is NaN either way.
        if (Number.isNaN(want[i]) ? !Number.isNaN(got[i]) : !Object.is(got[i], want[i])) {
            bad++; if (first < 0) first = i;
        }
    }
    r.assert('round_f16  matches f16.js bit for bit (ties, subnormals, clamps)', bad === 0,
        bad ? `${bad} of ${x.length} differ, first x=${x[first]}: got ${got[first]}, want ${want[first]}` : `${x.length} values`);
}

async function testRope(device, r) {
    const nHeads = 3, T = 4, D = 8, T_past = 5;
    const rng = makeRng(6);

    // --- Q call site: dense [nHeads, T, D], time stride T, rows start at 0 ---
    const q = randF32(nHeads * T * D, rng);
    const qb = uploadF32(device, q);
    submit(device, 'rope Q', (pass) => rope(device, pass, qb, nHeads, T, D, T_past, T, 0));
    const gotQ = await readF32(device, qb, nHeads * T * D * F32);

    r.close('rope  Q (split-half)', gotQ, ropeCPU(q, nHeads, T, D, T_past, T, 0));

    // If the interleaved pairing matched, the split-half check above would
    // prove nothing.
    const inter = ropeCPU(q, nHeads, T, D, T_past, T, 0, { interleaved: true });
    let maxVsInterleaved = 0;
    for (let i = 0; i < gotQ.length; i++)
        maxVsInterleaved = Math.max(maxVsInterleaved, Math.abs(gotQ[i] - inter[i]));
    r.assert('rope  differs from interleaved (GPT-J) pairing', maxVsInterleaved > 1e-3,
        `max diff vs interleaved ${maxVsInterleaved.toExponential(2)}`);

    // A rotation preserves the length of each (i, i+half) pair for any angle.
    // This does not use the reference, so it catches a wrong sign or a dropped
    // term that the reference might share.
    const half = D / 2;
    let worstNorm = 0;
    for (let h = 0; h < nHeads; h++)
        for (let t = 0; t < T; t++) {
            const base = h * T * D + t * D;
            for (let i = 0; i < half; i++) {
                const before = Math.hypot(q[base + i], q[base + i + half]);
                const after = Math.hypot(gotQ[base + i], gotQ[base + i + half]);
                worstNorm = Math.max(worstNorm, Math.abs(after - before));
            }
        }
    r.assert('rope  preserves each pair\'s magnitude', worstNorm < 1e-5,
        `worst |Δ| ${worstNorm.toExponential(2)}`);

    // Position 0 has angle 0 for every channel, so with T_past = 0, row 0 must
    // be bitwise unchanged.
    const q2 = randF32(nHeads * T * D, rng);
    const q2b = uploadF32(device, q2);
    submit(device, 'rope pos0', (pass) => rope(device, pass, q2b, nHeads, T, D, 0, T, 0));
    const gotQ2 = await readF32(device, q2b, nHeads * T * D * F32);
    let pos0Err = 0;
    for (let h = 0; h < nHeads; h++)
        for (let d = 0; d < D; d++)
            pos0Err = Math.max(pos0Err, Math.abs(gotQ2[h * T * D + d] - q2[h * T * D + d]));
    r.assert('rope  is identity at absolute position 0', pos0Err === 0,
        `max |Δ| ${pos0Err}`);

    // --- K-cache call site: [nKV, N_max, D], time stride N_max, rows at T_past ---
    // N_max differs from T, so a stride mix-up cannot pass by coincidence.
    const nKV = 3, N_max = 11;
    const k = randF32(nKV * N_max * D, rng);
    const kb = uploadF32(device, k);
    submit(device, 'rope K', (pass) => rope(device, pass, kb, nKV, T, D, T_past, N_max, T_past));
    const gotK = await readF32(device, kb, nKV * N_max * D * F32);

    r.close('rope  K cache (stride N_max, row0 T_past)', gotK,
        ropeCPU(k, nKV, T, D, T_past, N_max, T_past));

    // Rows outside the requested range must be bit-identical. Rotating a
    // cached row twice is a common KV-cache RoPE bug.
    let touched = 0;
    for (let n = 0; n < nKV; n++)
        for (let t = 0; t < N_max; t++)
            if (t < T_past || t >= T_past + T)
                for (let d = 0; d < D; d++) {
                    const idx = n * N_max * D + t * D + d;
                    if (gotK[idx] !== k[idx]) touched++;
                }
    r.assert('rope  touches only rows [T_past, T_past+T)', touched === 0,
        `${touched} rows outside the window changed`);

    // --- llama3 rope scaling (Llama 3.1's config; SmolLM2's DIMS has none) ---
    const scaling = { factor: 8, low_freq_factor: 1, high_freq_factor: 4,
                       original_max_position_embeddings: 8192 };
    const theta3 = 500000;
    const q3 = randF32(nHeads * T * D, rng);
    const q3b = uploadF32(device, q3);
    submit(device, 'rope llama3', (pass) =>
        rope(device, pass, q3b, nHeads, T, D, T_past, T, 0, theta3, scaling));
    const gotQ3 = await readF32(device, q3b, nHeads * T * D * F32);
    r.close('rope  llama3 scaling matches the reference', gotQ3,
        ropeCPU(q3, nHeads, T, D, T_past, T, 0, { theta: theta3, scaling }));

    // Scaling must change the result, or the assertion above would also pass
    // with scaling ignored.
    const unscaled = ropeCPU(q3, nHeads, T, D, T_past, T, 0, { theta: theta3 });
    let maxVsUnscaled = 0;
    for (let i = 0; i < gotQ3.length; i++)
        maxVsUnscaled = Math.max(maxVsUnscaled, Math.abs(gotQ3[i] - unscaled[i]));
    r.assert('rope  llama3 scaling differs from the plain form', maxVsUnscaled > 1e-3,
        `max diff vs unscaled ${maxVsUnscaled.toExponential(2)}`);

    // --- partial rotary (Qwen3.8-27B: rot_dim < head_dim) ---
    const rotDim = D / 2;                             // rotate only the first half
    const q4 = randF32(nHeads * T * D, rng);
    const q4b = uploadF32(device, q4);
    submit(device, 'rope partial', (pass) =>
        rope(device, pass, q4b, nHeads, T, D, T_past, T, 0, undefined, undefined, rotDim));
    const gotQ4 = await readF32(device, q4b, nHeads * T * D * F32);
    r.close('rope  partial rotary matches the reference', gotQ4,
        ropeCPU(q4, nHeads, T, D, T_past, T, 0, { rotDim }));

    // Channels [rotDim, D) must be bit-identical: the pass-through half of a
    // partial-rotary checkpoint (apply_rotary_pos_emb's q_rot/q_pass split).
    let untouched = 0;
    for (let h = 0; h < nHeads; h++)
        for (let t = 0; t < T; t++)
            for (let d = rotDim; d < D; d++) {
                const idx = h * T * D + t * D + d;
                if (gotQ4[idx] !== q4[idx]) untouched++;
            }
    r.assert('rope  partial rotary leaves [rotDim, D) untouched', untouched === 0,
        `${untouched} channels outside rot_dim changed`);
}

async function testAttention(device, r) {
    // Every dim distinct. N_max > T_act, so the cache stride is tested.
    const T_new = 3, T_past = 2, T_act = T_past + T_new, N_max = 11;
    const D = 8, nHeads = 9, group = DIMS.group, nKV = nHeads / group;
    const rng = makeRng(7);

    const Q = randF32(nHeads * T_new * D, rng);
    // Only the first T_act rows of each head are valid. The rest is random, so
    // a read past T_act shows up as a mismatch.
    const { buf: kb, f32: K } = await int8Cache(device, randF32(N_max * nKV * D, rng), N_max, nKV, D);
    const { buf: vb, f32: V } = await int8Cache(device, randF32(N_max * nKV * D, rng), N_max, nKV, D);

    const qb = uploadF32(device, Q);
    const sb = makeStorage(device, nHeads * T_new * T_act * F32);
    const ob = makeStorage(device, nHeads * T_new * D * F32);

    // --- qk_scores_gqa ---
    submit(device, 'qk_scores', (pass) =>
        qkScoresGQA(device, pass, qb, kb, sb, T_new, T_act, N_max, D, nHeads, group));
    const rawScores = await readF32(device, sb, nHeads * T_new * T_act * F32);
    const wantScores = qkScoresGQACPU(Q, K, T_new, T_act, N_max, D, nHeads, group);
    r.close('qk_scores_gqa', rawScores, wantScores);

    // Heads in one GQA group share a KV head, so with the same query they
    // would agree. Assert they differ, which shows Q is indexed by h.
    let spread = 0;
    for (let i = 0; i < T_new * T_act; i++)
        spread = Math.max(spread, Math.abs(rawScores[i] - rawScores[T_new * T_act + i]));
    r.assert('qk_scores_gqa  distinct heads within a GQA group', spread > 1e-3,
        `head0 vs head1 max diff ${spread.toExponential(2)}`);

    // --- causal_softmax ---
    submit(device, 'softmax', (pass) =>
        causalSoftmax(device, pass, sb, T_new, T_act, T_past, nHeads));
    const probs = await readF32(device, sb, nHeads * T_new * T_act * F32);
    r.close('causal_softmax', probs, causalSoftmaxCPU(wantScores, T_new, T_act, T_past, nHeads));

    let worstSum = 0, leaked = 0;
    for (let h = 0; h < nHeads; h++)
        for (let i = 0; i < T_new; i++) {
            const base = h * T_new * T_act + i * T_act;
            let sum = 0;
            for (let k = 0; k < T_act; k++) {
                sum += probs[base + k];
                if (k > T_past + i && probs[base + k] !== 0) leaked++;
            }
            worstSum = Math.max(worstSum, Math.abs(sum - 1));
        }
    r.assert('causal_softmax  rows sum to 1', worstSum < 1e-5, `worst |Σ-1| ${worstSum.toExponential(2)}`);
    r.assert('causal_softmax  masks the future exactly', leaked === 0, `${leaked} unmasked cells`);

    // --- attn_av_gqa ---
    submit(device, 'attn_av', (pass) =>
        attnAVGQA(device, pass, sb, vb, ob, T_new, T_act, N_max, D, nHeads, group));
    const ctx = await readF32(device, ob, nHeads * T_new * D * F32);
    r.close('attn_av_gqa', ctx, attnAVGQACPU(probs, V, T_new, T_act, N_max, D, nHeads, group));

    // All three kernels chained, from the original inputs. Catches a layout
    // disagreement between kernels that each match their own reference.
    const chain = attnAVGQACPU(
        causalSoftmaxCPU(qkScoresGQACPU(Q, K, T_new, T_act, N_max, D, nHeads, group),
            T_new, T_act, T_past, nHeads),
        V, T_new, T_act, N_max, D, nHeads, group);
    r.close('attention chain (qk→softmax→av)', ctx, chain, 2e-5);

    // fullBlock runs attention in chunks of query rows (model.js attnRows):
    // rows r0.. of Q and of the output, with the causal limit moved by r0.
    // Every output element must have the same bits as in one pass.
    const chunked = makeStorage(device, nHeads * T_new * D * F32);
    const sc = makeStorage(device, nHeads * 2 * T_act * F32);
    submit(device, 'attn chunked', (pass) => {
        for (let r0 = 0; r0 < T_new; r0 += 2) {
            const R = Math.min(2, T_new - r0);
            qkScoresGQA(device, pass, qb, kb, sc, R, T_act, N_max, D, nHeads, group, null, r0, T_new);
            causalSoftmax(device, pass, sc, R, T_act, T_past + r0, nHeads);
            attnAVGQA(device, pass, sc, vb, chunked, R, T_act, N_max, D, nHeads, group, null, r0, T_new);
        }
    });
    const got = await readF32(device, chunked, nHeads * T_new * D * F32);
    let same = 0;
    for (let i = 0; i < got.length; i++) if (Object.is(got[i], ctx[i])) same++;
    r.assert('attention in row chunks matches one pass bit for bit', same === got.length,
        `${got.length - same} of ${got.length} differ`);
}

// A speculative verify runs n query rows at once. Row i must match a one-row
// job at T_past + i; the detail says whether it does to the bit (see
// testMatmulRowsBitwise).
async function testAttentionRowsBitwise(device, r) {
    const T_past = 37, n = 6, N_max = 64;
    const D = 32, nHeads = 8, group = 4, nKV = nHeads / group;
    const rng = makeRng(17);
    const Q = randF32(nHeads * n * D, rng);
    const { buf: kb } = await int8Cache(device, randF32(N_max * nKV * D, rng), N_max, nKV, D);
    const { buf: vb } = await int8Cache(device, randF32(N_max * nKV * D, rng), N_max, nKV, D);

    async function run(Qrows, T_new, past) {
        const T_act = past + T_new;
        const qb = uploadF32(device, Qrows);
        const sb = makeStorage(device, nHeads * T_new * T_act * F32);
        const ob = makeStorage(device, nHeads * T_new * D * F32);
        submit(device, 'attn rows', (pass) => {
            qkScoresGQA(device, pass, qb, kb, sb, T_new, T_act, N_max, D, nHeads, group);
            causalSoftmax(device, pass, sb, T_new, T_act, past, nHeads);
            attnAVGQA(device, pass, sb, vb, ob, T_new, T_act, N_max, D, nHeads, group);
        });
        return readF32(device, ob, nHeads * T_new * D * F32);
    }

    const all = await run(Q, n, T_past);
    let bitwise = true, worst = 0;
    for (let i = 0; i < n; i++) {
        const q1 = new Float32Array(nHeads * D);
        for (let h = 0; h < nHeads; h++) q1.set(Q.subarray((h * n + i) * D, (h * n + i + 1) * D), h * D);
        const one = await run(q1, 1, T_past + i);
        for (let h = 0; h < nHeads; h++)
            for (let d = 0; d < D; d++) {
                const a = one[h * D + d], b = all[(h * n + i) * D + d];
                if (!Object.is(a, b)) bitwise = false;
                worst = Math.max(worst, Math.abs(a - b));
            }
    }
    r.assert(`attention row i of T_new=${n} matches T_new=1 at T_past+i`, worst <= 1e-5,
        bitwise ? 'bitwise' : `not bitwise, max diff ${worst.toExponential(2)}`);
}

// The head samples from the raw top-M logits of each row (sampling.js
// candidatesFor). topkRows must return exactly the CPU's top M: the same ids
// in the same order, larger value first, ties to the lower index.
async function testTopkRows(device, r) {
    const rng = makeRng(41);
    for (const [V, T, Ms] of [[3001, 3, [1, 40, 200]], [248320, 8, [40, 104, 256]]]) {
        const X = new Float32Array(T * V);
        for (let i = 0; i < X.length; i++) X[i] = Math.round((rng() - 0.5) * 2000) / 64;   // many ties
        for (let t = 0; t < T; t++) X[t * V + 5] = -Infinity;
        const xb = uploadF32(device, X);
        // Each row's ids, best first, sorted once for every M.
        const sorted = Array.from({ length: T }, (_, t) => {
            const row = X.subarray(t * V, (t + 1) * V);
            return Array.from(row.keys()).sort((p, q) => row[q] - row[p] || p - q);
        });
        for (const M of Ms) {
            const n = topkPairs(T, V, M) * 8;
            const a = makeStorage(device, n), b = makeStorage(device, n);
            let out;
            submit(device, 'topk', (pass) => { out = topkRows(device, pass, xb, T, V, M, a, b); });
            const pairs = await readF32(device, out, T * M * 8);
            const ids = new Uint32Array(pairs.buffer);
            let ok = true, detail = '';
            for (let t = 0; t < T && ok; t++) {
                const row = X.subarray(t * V, (t + 1) * V);
                const want = sorted[t];
                for (let m = 0; m < M; m++) {
                    const id = ids[(t * M + m) * 2 + 1], v = pairs[(t * M + m) * 2];
                    if (id !== want[m] || !Object.is(v, row[want[m]])) {
                        ok = false; detail = `row ${t} slot ${m}: got ${id} (${v}), want ${want[m]} (${row[want[m]]})`;
                        break;
                    }
                }
            }
            r.assert(`topk_rows V=${V} T=${T} M=${M}: the CPU's top M, in order`, ok, detail);
        }
    }
}

// GPU sampling end to end: the GPU's top M and sampleFromCandidates pick the
// token sampleFromLogitsRow picks from the whole row, with the same random
// draw.
async function testGpuSampling(device, r) {
    const rng = makeRng(43);
    const V = 248320, T = 4;
    const X = new Float32Array(T * V);
    for (let i = 0; i < X.length; i++) X[i] = (rng() - 0.5) * 6;
    for (let j = 0; j < 200; j++) X[Math.floor(rng() * X.length)] += rng() * 14;
    const xb = uploadF32(device, X);
    let same = 0, n = 0, detail = '';
    const real = Math.random;
    for (const opts of [
        { temp: 0 }, { temp: 0.7, topK: 40 }, { temp: 1, topK: 200 },
        { temp: 0.7, topK: 40, rep: 1.3, freq: 0.5, pres: 0.4, pen: [[7, 3], [11, 1]], ban: [13, 17] },
    ]) {
        const M = candidatesFor(opts, V);
        const size = topkPairs(T, V, M) * 8;
        const a = makeStorage(device, size), b = makeStorage(device, size);
        let out;
        submit(device, 'gpu sampling', (pass) => { out = topkRows(device, pass, xb, T, V, M, a, b); });
        const pairs = await readF32(device, out, T * M * 8);
        const ids = new Uint32Array(pairs.buffer);
        for (let t = 0; t < T; t++) {
            // Penalize and ban the row's actual top ids, so the penalties bite.
            const row = X.subarray(t * V, (t + 1) * V);
            const top = Array.from({ length: M }, (_, m) => ids[(t * M + m) * 2 + 1]);
            const o = opts.pen ? { ...opts, pen: [[top[0], 3], [top[2], 1]], ban: [top[1]] } : opts;
            const Mo = candidatesFor(o, V);
            const seed = Math.floor(rng() * 1e9);
            let st = seed;
            const draw = () => { st = (Math.imul(st, 1664525) + 1013904223) >>> 0; return st / 4294967296; };
            Math.random = draw;
            const want = sampleFromLogitsRow(row, o);
            st = seed;
            const got = sampleFromCandidates(top.slice(0, Mo), Array.from({ length: Mo }, (_, m) => pairs[(t * M + m) * 2]), o, V);
            Math.random = real;
            n++;
            if (got === want) same++;
            else detail ||= `opts ${JSON.stringify(o)} row ${t}: got ${got}, want ${want}`;
        }
    }
    r.assert(`GPU top-M + candidates == the whole row's token (${same}/${n})`, same === n, detail);
}

async function testAddInplace(device, r) {
    const N = 1000;                                 // not a multiple of 256
    const rng = makeRng(8);
    const a = randF32(N, rng), b = randF32(N, rng);

    const ab = uploadF32(device, a), bb = uploadF32(device, b);
    submit(device, 'add_inplace', (pass) => addInplace(device, pass, ab, bb, N));

    r.close('add_inplace', await readF32(device, ab, N * F32), addInplaceCPU(a, b));
}

async function testAddBias(device, r) {
    const T = 7, N = 150;                           // T*N is not a multiple of 256
    const rng = makeRng(9);
    const y = randF32(T * N, rng), b = randF32(N, rng);

    const yb = uploadF32(device, y), bb = uploadF32(device, b);
    submit(device, 'add_bias', (pass) => addBias(device, pass, yb, bb, T, N));

    r.close('add_bias', await readF32(device, yb, T * N * F32), y.map((v, i) => v + b[i % N]));
}

// What a k_proj bias adds to the scores: q . rope_t(b) / sqrt(D), computed
// here in f64 with the rope table's own angles, on top of scores already there.
async function testKBiasScores(device, r) {
    const T_new = 5, T_act = 11, D = 16, nHeads = 4, group = 2, nKV = nHeads / group, theta = 10000;
    const rng = makeRng(21);
    for (const rot of [D, D / 2]) {                 // full and partial rotary
        const Q = randF32(nHeads * T_new * D, rng), bias = randF32(nKV * D, rng);
        const before = randF32(nHeads * T_new * T_act, rng);
        const want = Float32Array.from(before);
        const half = rot / 2;
        for (let h = 0; h < nHeads; h++) for (let i = 0; i < T_new; i++) for (let t = 0; t < T_act; t++) {
            const q = h * T_new * D + i * D, b = Math.floor(h / group) * D;
            let sum = 0;
            for (let p = 0; p < half; p++) {
                const ang = t * Math.pow(theta, -(2 * p) / rot), cs = Math.cos(ang), sn = Math.sin(ang);
                sum += Q[q + p] * (bias[b + p] * cs - bias[b + p + half] * sn)
                     + Q[q + p + half] * (bias[b + p + half] * cs + bias[b + p] * sn);
            }
            for (let c = rot; c < D; c++) sum += Q[q + c] * bias[b + c];
            want[h * T_new * T_act + i * T_act + t] += sum / Math.sqrt(D);
        }
        const qb = uploadF32(device, Q), bb = uploadF32(device, bias), sb = uploadF32(device, before);
        submit(device, 'k_bias_scores', (pass) =>
            kBiasScores(device, pass, qb, bb, sb, T_new, T_act, D, nHeads, group, { theta, rotDim: rot }));
        r.close(`k_bias_scores rot=${rot}`, await readF32(device, sb, want.length * F32), want);
    }
}

async function testSiluMul(device, r) {
    const N = 1000;
    const rng = makeRng(9);
    // Scaled to ±8 to cover the sigmoid's tails as well as its linear part.
    const g = randF32(N, rng).map((v) => v * 8);
    const up = randF32(N, rng);

    const gb = uploadF32(device, g), ub = uploadF32(device, up);
    const ob = makeStorage(device, N * F32);
    submit(device, 'silu_mul', (pass) => siluMul(device, pass, gb, ub, ob, N));

    r.close('silu_mul', await readF32(device, ob, N * F32), siluMulCPU(g, up));
}

async function testSigmoidMul(device, r) {
    const N = 777;
    const rng = makeRng(13);
    const gate = randF32(N, rng).map((v) => v * 8);   // covers the sigmoid's tails
    const a = randF32(N, rng);

    const gb = uploadF32(device, gate), ab = uploadF32(device, a);
    const ob = makeStorage(device, N * F32);
    submit(device, 'sigmoid_mul', (pass) => sigmoidMul(device, pass, gb, ab, ob, N));

    r.close('sigmoid_mul', await readF32(device, ob, N * F32), sigmoidMulCPU(gate, a));
}

async function testCausalConv1d(device, r) {
    const T = 7, C = 5, K = 4;                        // awkward dims, none a multiple of 64
    const rng = makeRng(10);
    const x = randF32(T * C, rng);
    const weight = randF32(C * K, rng);

    const xb = uploadF32(device, x), wb = uploadF32(device, weight);
    const yb = makeStorage(device, T * C * F32);
    submit(device, 'causal_conv1d', (pass) => causalConv1d(device, pass, xb, wb, yb, T, C, K));

    r.close('causal_conv1d', await readF32(device, yb, T * C * F32),
        causalConv1dCPU(x, weight, T, C, K));

    // T_past > 0 indexes x by absolute position. A buffer holding earlier rows
    // plus T_new new ones must match the same window read directly.
    const T_past = 3, T_new = 4;
    const full = randF32((T_past + T_new) * C, rng);
    const fb = uploadF32(device, full);
    const yb2 = makeStorage(device, T_new * C * F32);
    submit(device, 'causal_conv1d T_past', (pass) =>
        causalConv1d(device, pass, fb, wb, yb2, T_new, C, K, T_past));
    r.close('causal_conv1d  T_past > 0 (absolute-position window)',
        await readF32(device, yb2, T_new * C * F32),
        causalConv1dCPU(full, weight, T_new, C, K, T_past));

    // hist: a persistent [K-1,C] ring holding rows an earlier job computed.
    // This is the usual decode case, where `x` holds only this job's rows and
    // T_past is 0.
    const Kh = K - 1;
    const hist = randF32(Kh * C, rng);
    const histb = uploadF32(device, hist);
    const T3 = 3;
    const x3 = randF32(T3 * C, rng);
    const xb3 = uploadF32(device, x3);
    const yb3 = makeStorage(device, T3 * C * F32);
    submit(device, 'causal_conv1d hist', (pass) =>
        causalConv1d(device, pass, xb3, wb, yb3, T3, C, K, 0, histb));
    r.close('causal_conv1d  hist (decode-across-jobs window)',
        await readF32(device, yb3, T3 * C * F32),
        causalConv1dHistCPU(x3, weight, hist, T3, C, K));
}

async function testUpdateConvHistory(device, r) {
    const C = 5, K = 4, Kh = K - 1;               // awkward dims, none a multiple of 64
    const rng = makeRng(14);
    const hist = randF32(Kh * C, rng);

    // T_new < K-1: the new ring mixes shifted old history with new rows.
    const T1 = 2;
    const new1 = randF32(T1 * C, rng);
    const histb1 = uploadF32(device, hist);
    const newb1 = uploadF32(device, new1);
    submit(device, 'update_conv_history T_new<Kh', (pass) =>
        updateConvHistory(device, pass, histb1, newb1, T1, C, K));
    r.close('update_conv_history  T_new < K-1 (shifted mix)',
        await readF32(device, histb1, Kh * C * F32),
        updateConvHistoryCPU(hist, new1, T1, C, K));

    // T_new >= K-1: the new ring is the tail of the new rows.
    const T2 = 5;
    const new2 = randF32(T2 * C, rng);
    const histb2 = uploadF32(device, hist);
    const newb2 = uploadF32(device, new2);
    submit(device, 'update_conv_history T_new>=Kh', (pass) =>
        updateConvHistory(device, pass, histb2, newb2, T2, C, K));
    r.close('update_conv_history  T_new >= K-1 (own tail)',
        await readF32(device, histb2, Kh * C * F32),
        updateConvHistoryCPU(hist, new2, T2, C, K));
}

async function testL2NormalizeHeads(device, r) {
    const T = 5, srcHeads = 3, D = 7;
    const rng = makeRng(11);
    const x = randF32(T * srcHeads * D, rng);

    const xb = uploadF32(device, x);
    const yb = makeStorage(device, T * srcHeads * D * F32);
    submit(device, 'l2norm_heads', (pass) => l2NormalizeHeads(device, pass, xb, yb, T, srcHeads, D));
    r.close('l2norm_heads', await readF32(device, yb, T * srcHeads * D * F32),
        l2NormalizeHeadsCPU(x, T, srcHeads, D));

    // group > 1 applies a GQA-style repeat_interleave in the same pass.
    const group = 2;
    const yb2 = makeStorage(device, T * srcHeads * group * D * F32);
    submit(device, 'l2norm_heads group', (pass) =>
        l2NormalizeHeads(device, pass, xb, yb2, T, srcHeads, D, group));
    r.close('l2norm_heads  group>1 (repeat_interleave)',
        await readF32(device, yb2, T * srcHeads * group * D * F32),
        l2NormalizeHeadsCPU(x, T, srcHeads, D, group));
}

// One GDN run for (T, heads, Dk, Dv) on random inputs. Returns the GPU output
// and final state from running the kernel two ways, plus the CPU reference:
// the whole chunk in one dispatch (as prefill does) and one dispatch per token
// (as decode does, which also checks that the state persists between
// dispatches).
async function runGdn(device, T, heads, Dk, Dv, seed, bRawOverride = null) {
    const rng = makeRng(seed);
    const q = randF32(T * heads * Dk, rng), k = randF32(T * heads * Dk, rng);
    const v = randF32(T * heads * Dv, rng);
    const aRaw = randF32(T * heads, rng);
    const bRaw = bRawOverride ?? randF32(T * heads, rng);
    const ALog = randF32(heads, rng).map((x) => x - 1);   // A_log is typically negative
    const dtBias = randF32(heads, rng);

    const qb = uploadF32(device, q), kb = uploadF32(device, k), vb = uploadF32(device, v);
    const ab = uploadF32(device, aRaw), bb = uploadF32(device, bRaw);
    const params = uploadF32(device, Float32Array.of(...ALog, ...dtBias));
    const sBytes = heads * Dk * Dv * F32, oBytes = T * heads * Dv * F32;

    const run = async (label, record) => {
        const S = makeStorage(device, sBytes);   // zeroed by makeStorage
        const out = makeStorage(device, oBytes);
        const enc = device.createCommandEncoder();
        withPass(enc, (pass) => record(pass, S, out), label);
        device.queue.submit([enc.finish()]);
        return { out: await readF32(device, out, oBytes), S: await readF32(device, S, sBytes) };
    };
    const batched = await run('gated_delta_net_step batched', (pass, S, out) =>
        gatedDeltaNetStep(device, pass, qb, kb, vb, ab, bb, params, S, out, 0, heads, Dk, Dv, T));
    const perToken = await run('gated_delta_net_step per-token', (pass, S, out) => {
        for (let t = 0; t < T; t++) {
            gatedDeltaNetStep(device, pass, qb, kb, vb, ab, bb, params, S, out, t, heads, Dk, Dv);
        }
    });
    const want = gatedDeltaNetCPU(q, k, v, aRaw, bRaw, ALog, dtBias, T, heads, Dk, Dv);
    return { batched, perToken, want };
}

async function testGatedDeltaNetStep(device, r) {
    // Dk=5 gives one live row per k-group, and Dv=7 leaves most of the column
    // tile out of range. This tests the out-of-range guards.
    {
        const T = 5, heads = 3, Dk = 5, Dv = 7;
        const { batched, perToken, want } = await runGdn(device, T, heads, Dk, Dv, 12);
        r.close('gated_delta_net_step  chunk in one dispatch', batched.out, want, 1e-4);
        r.close('gated_delta_net_step  one dispatch per token', perToken.out, want, 1e-4);
        // Both ways must leave the same state: the arithmetic is the same and
        // only the span held in registers differs.
        r.close('gated_delta_net_step  state agrees batched vs per-token', batched.S, perToken.S, 1e-6);
    }

    // Production shape: every thread owns a full 16-row strip, with four
    // column tiles per head and 48 heads. No lanes are out of range.
    {
        const T = 8, heads = 48, Dk = 128, Dv = 128;
        const { batched, perToken, want } = await runGdn(device, T, heads, Dk, Dv, 13);
        r.close('gated_delta_net_step  48×128×128 chunk', batched.out, want, 1e-4);
        r.close('gated_delta_net_step  48×128×128 per-token', perToken.out, want, 1e-4);
        r.close('gated_delta_net_step  48×128×128 state agrees', batched.S, perToken.S, 1e-6);
    }

    // With beta ≈ 0 (b_raw very negative) and a zero initial state, the
    // readout must be near zero. This does not use the reference, and catches
    // beta failing to gate delta, which the comparison above could miss on
    // random inputs.
    {
        const T = 5, heads = 3, Dk = 5, Dv = 7;
        const bZero = new Float32Array(T * heads).fill(-30);
        const { batched } = await runGdn(device, T, heads, Dk, Dv, 12, bZero);
        let maxOut = 0;
        for (const val of batched.out) maxOut = Math.max(maxOut, Math.abs(val));
        r.assert('gated_delta_net_step  beta≈0 keeps the readout near zero',
            maxOut < 1e-3, `max |out| ${maxOut.toExponential(2)}`);
    }
}

// --- Runner ---

// --- MoE: routing, expert SwiGLU, combine, shared-expert gate ---

// The same order-total key moe_route uses: sign-flipped IEEE bits, -0 keyed
// as +0, NaN keyed 0 (below everything). The reference compares keys, not
// floats, so a tie's winner is pinned by the spec rather than by JS compare.
const routeKeyView = new DataView(new ArrayBuffer(4));
function cpuRouteKey(v) {
    routeKeyView.setFloat32(0, Object.is(v, -0) ? 0 : v, true);
    const b = routeKeyView.getUint32(0, true);
    if ((b & 0x7f800000) === 0x7f800000 && (b & 0x007fffff) !== 0) return 0;
    return (b & 0x80000000) === 0 ? ((b | 0x80000000) >>> 0) : (~b >>> 0);
}

// docs/model.md, MoE FFN: top-K by (key desc, index asc); weights are
// exp(l_k - l_top) over the picked sum (norm) or the full softmax (plain).
function cpuMoeRoute(logits, T, nExp, K, stride, norm) {
    const sel = new Uint32Array(T * K);
    const selw = new Float32Array(T * K);
    for (let t = 0; t < T; t++) {
        const keys = new Array(nExp);
        for (let i = 0; i < nExp; i++) keys[i] = cpuRouteKey(logits[t * stride + i]);
        for (let k = 0; k < K; k++) {
            let bestK = -1, bestI = 0xffffffff;
            for (let i = 0; i < nExp; i++) {
                if (keys[i] > bestK || (keys[i] === bestK && i < bestI)) {
                    bestK = keys[i];
                    bestI = i;
                }
            }
            sel[t * K + k] = bestI;
            keys[bestI] = -1;
        }
        const top = logits[t * stride + sel[t * K]];
        let denom = 0;
        if (norm) {
            for (let k = 0; k < K; k++) denom += Math.exp(logits[t * stride + sel[t * K + k]] - top);
        } else {
            for (let i = 0; i < nExp; i++) denom += Math.exp(logits[t * stride + i] - top);
        }
        for (let k = 0; k < K; k++) {
            selw[t * K + k] = Math.exp(logits[t * stride + sel[t * K + k]] - top) / denom;
        }
    }
    return { sel, selw };
}

function cpuMoeGus(x, gate, up, sel, T, K, H, inter) {
    const h = new Float32Array(T * K * inter);
    for (let t = 0; t < T; t++) {
        for (let k = 0; k < K; k++) {
            const e = sel[t * K + k];
            for (let c = 0; c < inter; c++) {
                let g = 0, u = 0;
                for (let i = 0; i < H; i++) {
                    g += x[t * H + i] * gate[(e * inter + c) * H + i];
                    u += x[t * H + i] * up[(e * inter + c) * H + i];
                }
                h[(t * K + k) * inter + c] = (g / (1 + Math.exp(-g))) * u;
            }
        }
    }
    return h;
}

// Combine in slot order, one accumulator per (row, col), as the kernel pins.
function cpuMoeDnc(h, down, sel, selw, x, T, K, inter, H) {
    const out = Float32Array.from(x);
    for (let t = 0; t < T; t++) {
        for (let c = 0; c < H; c++) {
            let acc = 0;
            for (let k = 0; k < K; k++) {
                const e = sel[t * K + k];
                let dot = 0;
                for (let i = 0; i < inter; i++) {
                    dot += h[(t * K + k) * inter + i] * down[(e * H + c) * inter + i];
                }
                acc += selw[t * K + k] * dot;
            }
            out[t * H + c] += acc;
        }
    }
    return out;
}

async function testMoeRoute(device, r) {
    const rng = makeRng(71);
    const T = 5, nExp = 37, K = 5, stride = nExp + 1;   // one shared-gate column to skip
    const logits = randF32(T * stride, rng);
    for (let i = 0; i < logits.length; i++) logits[i] *= 4;

    // Crafted rows: exact ties (the lower id must win), a +0/-0 pair (they
    // tie, and the -0 at the lower index wins), and a NaN (never picked while
    // a real logit remains).
    logits[0 * stride + 3] = logits[0 * stride + 17] = 2.5;
    logits[1 * stride + 4] = -0;
    logits[1 * stride + 9] = +0;
    for (let i = 0; i < nExp; i++) logits[1 * stride + i] = i === 4 ? -0 : i === 9 ? 0 : -1 - i / nExp;
    logits[2 * stride + 11] = NaN;

    for (const norm of [true, false]) {
        // A NaN logit must never be picked (keyed below everything), which
        // the norm run checks. The plain-softmax denominator sums every
        // logit, so a NaN there makes NaN weights by definition — garbage
        // in, garbage out — and the plain run replaces it.
        const l = Float32Array.from(logits);
        if (!norm) l[2 * stride + 11] = -9;
        const lb = uploadF32(device, l);
        const selB = makeStorage(device, T * K * 4);
        const wB = makeStorage(device, T * K * F32);
        submit(device, 'moe_route', (pass) =>
            moeRoute(device, pass, lb, selB, wB, T, nExp, K, stride, norm));
        const sel = await readWords(device, selB, T * K);
        const want = cpuMoeRoute(l, T, nExp, K, stride, norm);
        r.assert(`moe_route sel (norm=${norm})`, sel.every((v, i) => v === want.sel[i]),
            `got [${sel}], want [${want.sel}]`);
        r.close(`moe_route weights (norm=${norm})`, await readF32(device, wB, T * K * F32),
            want.selw, 1e-5);
    }

    // K = nExp: every expert picked, in key order.
    {
        const n = 6, lb = uploadF32(device, logits.subarray(0, n));
        const selB = makeStorage(device, n * 4), wB = makeStorage(device, n * F32);
        submit(device, 'moe_route all', (pass) =>
            moeRoute(device, pass, lb, selB, wB, 1, n, n, n, true));
        const sel = await readWords(device, selB, n);
        const want = cpuMoeRoute(logits.subarray(0, n), 1, n, n, n, true);
        r.assert('moe_route K=nExp', sel.every((v, i) => v === want.sel[i]),
            `got [${sel}], want [${want.sel}]`);
    }
}

// The expert tables, stacked as the loader uploads them, plus a q8 build of
// the same values for the quantized kernels.
function makeExpertTables(device, rng, nExp, inter, H) {
    const gate = randF32(nExp * inter * H, rng);
    const up = randF32(nExp * inter * H, rng);
    const down = randF32(nExp * H * inter, rng);
    return { gate, up, down,
             f32: { gate: uploadF32(device, gate), up: uploadF32(device, up),
                    down: uploadF32(device, down) } };
}

// quantize_q8's math (tools/convert_hf.py): symmetric int8 clipped to ±127,
// one f32 scale per `group` along K. Returns the buffer and the values the
// GPU effectively reads, for the reference.
function quantizeQ8(device, w, N, K, group) {
    const ngroup = Math.ceil(K / group);
    const q = new Int8Array(N * K);
    const scales = new Float32Array(N * ngroup);
    const deq = new Float32Array(N * K);
    for (let n = 0; n < N; n++) {
        for (let g = 0; g < ngroup; g++) {
            let m = 0;
            for (let i = g * group; i < Math.min(K, (g + 1) * group); i++) {
                m = Math.max(m, Math.abs(w[n * K + i]));
            }
            const s = m / 127 || 1;
            scales[n * ngroup + g] = Math.fround(s);
            for (let i = g * group; i < Math.min(K, (g + 1) * group); i++) {
                const v = Math.max(-127, Math.min(127, Math.round(w[n * K + i] / s)));
                q[n * K + i] = v;
                deq[n * K + i] = Math.fround(v * Math.fround(s));
            }
        }
    }
    return { buf: uploadQ8(device, new Uint8Array(q.buffer), scales, group), deq };
}

async function testMoeExperts(device, r) {
    const rng = makeRng(72);
    const T = 3, K = 4, H = 24, inter = 20, nExp = 7;   // H, inter % 4, not of 8
    const x = randF32(T * H, rng);
    const t = makeExpertTables(device, rng, nExp, inter, H);
    const sel = new Uint32Array(T * K);
    for (let i = 0; i < sel.length; i++) sel[i] = Math.floor(rng() * nExp);
    sel[1] = sel[0];                                     // a repeated expert
    const selw = randF32(T * K, rng);

    const xb = uploadF32(device, x);
    const selB = uploadU32(device, sel), wB = uploadF32(device, selw);
    const hB = makeStorage(device, T * K * inter * F32);
    submit(device, 'moe_gus', (pass) =>
        moeGus(device, pass, xb, t.f32.gate, t.f32.up, selB, hB, T, K, H, inter));
    const hWant = cpuMoeGus(x, t.gate, t.up, sel, T, K, H, inter);
    r.close('moe_gus f32', await readF32(device, hB, T * K * inter * F32), hWant, 1e-4);

    const x0 = randF32(T * H, rng);
    const xB = uploadF32(device, x0);
    submit(device, 'moe_dnc', (pass) =>
        moeDnc(device, pass, hB, t.f32.down, selB, wB, xB, T, K, inter, H));
    r.close('moe_dnc f32', await readF32(device, xB, T * H * F32),
        cpuMoeDnc(hWant, t.down, sel, selw, x0, T, K, inter, H), 1e-4);

    // q8 experts, at the shipped group and one that forces a partial group.
    for (const group of [64, 32]) {
        const gq = quantizeQ8(device, t.gate, nExp * inter, H, group);
        const uq = quantizeQ8(device, t.up, nExp * inter, H, group);
        const dq = quantizeQ8(device, t.down, nExp * H, inter, group);
        const hQ = makeStorage(device, T * K * inter * F32);
        submit(device, 'moe_gus q8', (pass) =>
            moeGus(device, pass, xb, gq.buf, uq.buf, selB, hQ, T, K, H, inter));
        const hQWant = cpuMoeGus(x, gq.deq, uq.deq, sel, T, K, H, inter);
        r.close(`moe_gus q8 group ${group}`, await readF32(device, hQ, T * K * inter * F32),
            hQWant, 1e-3);

        const xQ = uploadF32(device, x0);
        submit(device, 'moe_dnc q8', (pass) =>
            moeDnc(device, pass, hQ, dq.buf, selB, wB, xQ, T, K, inter, H));
        r.close(`moe_dnc q8 group ${group}`, await readF32(device, xQ, T * H * F32),
            cpuMoeDnc(hQWant, dq.deq, sel, selw, x0, T, K, inter, H), 1e-3);
    }
}

// A row's routing, expert SwiGLU and combine must be bit-identical alone and
// inside a 32-row batch: the whole MoE path is per-row work, which is what
// lets batching, speculation and offload keep plain decoding's bits.
async function testMoeRowsBitwise(device, r) {
    const rng = makeRng(73);
    const T = 32, K = 3, H = 16, inter = 12, nExp = 9, stride = nExp;
    const logits = randF32(T * stride, rng);
    const x = randF32(T * H, rng);
    const t = makeExpertTables(device, rng, nExp, inter, H);

    const run = async (rows, logitsArr, xArr) => {
        const lb = uploadF32(device, logitsArr), xb = uploadF32(device, xArr);
        const selB = makeStorage(device, rows * K * 4);
        const wB = makeStorage(device, rows * K * F32);
        const hB = makeStorage(device, rows * K * inter * F32);
        const outB = uploadF32(device, new Float32Array(rows * H));
        submit(device, 'moe bitwise', (pass) => {
            moeRoute(device, pass, lb, selB, wB, rows, nExp, K, stride, true);
            moeGus(device, pass, xb, t.f32.gate, t.f32.up, selB, hB, rows, K, H, inter);
            moeDnc(device, pass, hB, t.f32.down, selB, wB, outB, rows, K, inter, H);
        });
        return readF32(device, outB, rows * H * F32);
    };

    const batch = await run(T, logits, x);
    let same = true;
    for (const row of [0, 7, 31]) {
        const one = await run(1, logits.slice(row * stride, (row + 1) * stride),
                              x.slice(row * H, (row + 1) * H));
        for (let i = 0; i < H; i++) {
            if (one[i] !== batch[row * H + i]) { same = false; break; }
        }
    }
    r.assert('moe row in batch == row alone (bitwise)', same);
}

async function testSigmoidScaleAdd(device, r) {
    const rng = makeRng(74);
    const T = 5, H = 19, stride = 9, off = 8;
    const g = randF32(T * stride, rng), y = randF32(T * H, rng), out = randF32(T * H, rng);
    const gb = uploadF32(device, g), yb = uploadF32(device, y), ob = uploadF32(device, out);
    submit(device, 'sigmoid_scale_add', (pass) =>
        sigmoidScaleAdd(device, pass, gb, yb, ob, T, H, stride, off));
    const want = Float32Array.from(out);
    for (let t = 0; t < T; t++) {
        const s = 1 / (1 + Math.exp(-g[t * stride + off]));
        for (let i = 0; i < H; i++) want[t * H + i] += s * y[t * H + i];
    }
    r.close('sigmoid_scale_add', await readF32(device, ob, T * H * F32), want, 1e-5);
}

// --- QSA indexer ---
// CPU references for the indexer chain (docs/model.md, QSA). The prep/pool
// refs compute from the raw projections; the score ref reads the GPU's own
// qQ/pooled readbacks (the int8Cache discipline), so it checks the scoring
// arithmetic on the exact values the kernel reads. The select ref is the
// order-total rule itself, compared exactly.

// One value through round_f16's rounding, via web/f16.js (bit-identical).
const f16r = (v) => fromF16(toF16(Float32Array.of(v)))[0];

// cos/sin as the GPU table holds them: f64 angles rounded once to f32.
function qsaAngles(rot, theta, pos) {
    const half = rot / 2, out = new Float32Array(half * 2);
    for (let i = 0; i < half; i++) {
        const ang = pos * Math.pow(theta, -(2 * i) / rot);
        out[i * 2] = Math.fround(Math.cos(ang));
        out[i * 2 + 1] = Math.fround(Math.sin(ang));
    }
    return out;
}

// Rotate the first `rot` channels of one row at absolute position `pos`.
function qsaRopeRow(row, rot, theta, pos) {
    const out = Float32Array.from(row), half = rot / 2, tbl = qsaAngles(rot, theta, pos);
    for (let i = 0; i < half; i++) {
        const c = tbl[i * 2], s = tbl[i * 2 + 1];
        const a = row[i], b = row[i + half];
        out[i] = a * c - b * s;
        out[i + half] = b * c + a * s;
    }
    return out;
}

// Queries: RMSNorm × qnorm, roped at the row's position. Raw keys: f16-rounded.
function cpuQsaPrep(proj, qnorm, T, T_past, nh, ixD, rot, eps, theta) {
    const qQ = new Float32Array(T * nh * ixD), raw = new Float32Array(T * ixD);
    for (let t = 0; t < T; t++) {
        for (let h = 0; h < nh; h++) {
            const base = t * (nh + 1) * ixD + h * ixD;
            let ms = 0;
            for (let c = 0; c < ixD; c++) { const v = proj[base + c]; ms += v * v; }
            const inv = 1 / Math.sqrt(ms / ixD + eps);
            const normed = new Float32Array(ixD);
            for (let c = 0; c < ixD; c++) normed[c] = proj[base + c] * inv * qnorm[c];
            qQ.set(qsaRopeRow(normed, rot, theta, T_past + t), t * nh * ixD + h * ixD);
        }
        const kb = t * (nh + 1) * ixD + nh * ixD;
        for (let c = 0; c < ixD; c++) raw[t * ixD + c] = f16r(proj[kb + c]);
    }
    return { qQ, raw };
}

// Pooled keys for blocks [b0, b0+nB): mean of ratio raw rows, RMSNorm × knorm,
// roped at the block's first position, f16-rounded. `raw` is indexed by
// absolute position.
function cpuQsaPool(raw, knorm, b0, nB, ixD, ratio, rot, eps, theta) {
    const out = new Float32Array(nB * ixD);
    for (let n = 0; n < nB; n++) {
        const b = b0 + n;
        const mean = new Float32Array(ixD);
        for (let c = 0; c < ixD; c++) {
            let m = 0;
            for (let j = 0; j < ratio; j++) m += raw[(b * ratio + j) * ixD + c];
            mean[c] = m / ratio;
        }
        let ms = 0;
        for (let c = 0; c < ixD; c++) ms += mean[c] * mean[c];
        const inv = 1 / Math.sqrt(ms / ixD + eps);
        const normed = new Float32Array(ixD);
        for (let c = 0; c < ixD; c++) normed[c] = mean[c] * inv * knorm[c];
        const roped = qsaRopeRow(normed, rot, theta, b * ratio);
        for (let c = 0; c < ixD; c++) out[n * ixD + c] = f16r(roped[c]);
    }
    return out;
}

// Sum of relu'd head dots over visible complete blocks, in the kernel's order.
function cpuQsaScore(qQ, pooled, T, T_past, nh, ixD, ratio, bCap) {
    const out = new Float32Array(T * bCap);
    for (let t = 0; t < T; t++) {
        const nblk = Math.floor((T_past + t + 1) / ratio);
        for (let b = 0; b < nblk; b++) {
            let s = 0;
            for (let h = 0; h < nh; h++) {
                let d = 0;
                for (let c = 0; c < ixD; c++)
                    d += qQ[t * nh * ixD + h * ixD + c] * pooled[b * ixD + c];
                s += Math.max(d, 0);
            }
            out[t * bCap + b] = s / Math.sqrt(ixD);
        }
    }
    return out;
}

// The order-total selection rule: key = the f32 bits of a score, with -0 and
// NaN flushed to 0 (scores are relu sums, so every real key is >= 0 and the
// bits order like the floats); larger key first, ties to the lower block id.
// Selected members ascending, then the incomplete tail.
function cpuQsaSelect(scores, T, T_past, ratio, k, bCap, stride) {
    const sel = new Uint32Array(T * stride);
    const f = new Float32Array(1), ub = new Uint32Array(f.buffer);
    const key = (s) => { if (!(s > 0)) return 0; f[0] = s; return ub[0]; };
    for (let t = 0; t < T; t++) {
        const pos = T_past + t, nblk = Math.floor((pos + 1) / ratio), out = t * stride;
        if (nblk <= k) {
            for (let j = 0; j <= pos; j++) sel[out + 1 + j] = j;
            sel[out] = pos + 1;
            continue;
        }
        const ids = Array.from({ length: nblk }, (_, b) => b)
            .sort((a, b) => (key(scores[t * bCap + b]) - key(scores[t * bCap + a])) || (a - b))
            .slice(0, k).sort((a, b) => a - b);
        let at = out + 1;
        for (const b of ids) for (let j = 0; j < ratio; j++) sel[at++] = b * ratio + j;
        for (let p = nblk * ratio; p <= pos; p++) sel[at++] = p;
        sel[out] = at - (out + 1);
    }
    return sel;
}

// Gather-attention references: the dense refs restricted to each row's list.
function qkScoresSelCPU(Q, K, sel, stride, S, T, N_max, D, nHeads, group) {
    const out = new Float32Array(nHeads * T * S), scale = 1 / Math.sqrt(D);
    for (let h = 0; h < nHeads; h++) {
        const kvh = Math.floor(h / group);
        for (let i = 0; i < T; i++) {
            const n = sel[i * stride];
            for (let j = 0; j < n; j++) {
                const t = sel[i * stride + 1 + j];
                let acc = 0;
                for (let d = 0; d < D; d++)
                    acc += Q[h * T * D + i * D + d] * K[kvh * N_max * D + t * D + d];
                out[h * T * S + i * S + j] = acc * scale;
            }
        }
    }
    return out;
}

function softmaxSelCPU(scores, sel, stride, S, T, nHeads) {
    const out = new Float32Array(scores.length);
    for (let h = 0; h < nHeads; h++)
        for (let i = 0; i < T; i++) {
            const base = h * T * S + i * S, n = sel[i * stride];
            let max = -Infinity;
            for (let j = 0; j < n; j++) max = Math.max(max, scores[base + j]);
            let sum = 0;
            for (let j = 0; j < n; j++) { const e = Math.exp(scores[base + j] - max); out[base + j] = e; sum += e; }
            for (let j = 0; j < n; j++) out[base + j] /= sum;
        }
    return out;
}

function attnAVSelCPU(scores, V, sel, stride, S, T, N_max, D, nHeads, group) {
    const out = new Float32Array(nHeads * T * D);
    for (let h = 0; h < nHeads; h++) {
        const kvh = Math.floor(h / group);
        for (let i = 0; i < T; i++)
            for (let d = 0; d < D; d++) {
                let acc = 0;
                const n = sel[i * stride];
                for (let j = 0; j < n; j++) {
                    const t = sel[i * stride + 1 + j];
                    acc += scores[h * T * S + i * S + j] * V[kvh * N_max * D + t * D + d];
                }
                out[h * T * D + i * D + d] = acc;
            }
    }
    return out;
}

// Decode an f16-pair u32 buffer readback into f32 values.
const unpackF16Words = (f32buf, n) =>
    fromF16(new Uint16Array(f32buf.buffer, f32buf.byteOffset, n));

async function testQsa(device, r) {
    // Every dim distinct, nothing a multiple of a workgroup size; ratio 3 and
    // k 2 so the prompt crosses the budget early (sparse rows t >= 3).
    const ixD = 12, nh = 3, rot = 4, eps = 1e-6, theta = DIMS.rope_theta;
    const ratio = 3, k = 2, stride = k * ratio + ratio, S = stride - 1;
    const Nmax = 16, Bcap = Math.ceil(Nmax / ratio);
    const TA = 5, TB = 7, Tall = TA + TB;       // two chunks: 0..4, then 5..11
    const rng = makeRng(31);

    const proj = randF32(Tall * (nh + 1) * ixD, rng);
    const qnorm = randF32(ixD, rng), knorm = randF32(ixD, rng);
    const qn = uploadF32(device, qnorm), kn = uploadF32(device, knorm);
    const rawK = makeStorage(device, Nmax * (ixD / 2) * 4);
    const pooled = makeStorage(device, Bcap * (ixD / 2) * 4);
    const scores = makeStorage(device, TB * Bcap * F32);
    const selB = makeStorage(device, TB * stride * 4);
    const blocksIn = (past, T) => [Math.floor(past / ratio), Math.floor((past + T) / ratio)];

    // Chunked prefill: pass A fills positions 0..4 (completing block 0), pass
    // B 5..11 (blocks 1..3) then scores and selects for its own rows.
    const qQa = makeStorage(device, TA * nh * ixD * F32);
    const qQb = makeStorage(device, TB * nh * ixD * F32);
    const pa = uploadF32(device, proj.subarray(0, TA * (nh + 1) * ixD));
    const pb = uploadF32(device, proj.subarray(TA * (nh + 1) * ixD));
    submit(device, 'qsa pass A', (pass) => {
        qsaPrep(device, pass, pa, qn, qQa, rawK, TA, 0, nh, ixD, rot, eps, theta);
        const [b0, b1] = blocksIn(0, TA);
        qsaPool(device, pass, rawK, kn, pooled, b0, b1 - b0, ixD, ratio, rot, eps, theta);
    });
    submit(device, 'qsa pass B', (pass) => {
        qsaPrep(device, pass, pb, qn, qQb, rawK, TB, TA, nh, ixD, rot, eps, theta);
        const [b0, b1] = blocksIn(TA, TB);
        qsaPool(device, pass, rawK, kn, pooled, b0, b1 - b0, ixD, ratio, rot, eps, theta);
        qsaScore(device, pass, qQb, pooled, scores, TB, TA, nh, ixD, ratio,
                 Math.floor((TA + TB) / ratio), Bcap);
        qsaSelect(device, pass, scores, selB, TB, TA, ratio, k, Bcap, stride);
    });

    const ref = cpuQsaPrep(proj, qnorm, Tall, 0, nh, ixD, rot, eps, theta);
    const gotQ = await readF32(device, qQb, TB * nh * ixD * F32);
    r.close('qsa_prep  queries (chunk B)', gotQ, ref.qQ.subarray(TA * nh * ixD), 1e-5);
    const gotRaw = unpackF16Words(await readF32(device, rawK, Nmax * (ixD / 2) * 4), Tall * ixD);
    r.close('qsa_prep  raw keys across chunks', gotRaw, ref.raw, 0);

    const nBlocks = Math.floor(Tall / ratio);
    const refPooled = cpuQsaPool(ref.raw, knorm, 0, nBlocks, ixD, ratio, rot, eps, theta);
    const gotPooled = unpackF16Words(await readF32(device, pooled, Bcap * (ixD / 2) * 4), nBlocks * ixD);
    // f16-rounded on both sides; the one reduction-order difference (the rms
    // tree) can move a value by at most a half-step.
    r.close('qsa_pool  pooled keys across chunks', gotPooled, refPooled, 1e-3);

    // The score reference reads the GPU's own qQ and pooled values, so it
    // checks the arithmetic, not the upstream rounding.
    const gotScores = await readF32(device, scores, TB * Bcap * F32);
    const refScores = cpuQsaScore(gotQ, gotPooled, TB, TA, nh, ixD, ratio, Bcap);
    {   // only visible cells are defined
        const mask = Float32Array.from(gotScores);
        for (let t = 0; t < TB; t++) {
            const nblk = Math.floor((TA + t + 1) / ratio);
            for (let b = nblk; b < Bcap; b++) mask[t * Bcap + b] = refScores[t * Bcap + b];
        }
        r.close('qsa_score', mask, refScores, 1e-5);
    }

    // Selection compared exactly, list by list.
    const gotSel = new Uint32Array((await readF32(device, selB, TB * stride * 4)).buffer);
    const refSel = cpuQsaSelect(gotScores, TB, TA, ratio, k, Bcap, stride);
    {
        let bad = -1;
        for (let t = 0; t < TB && bad < 0; t++) {
            const n = refSel[t * stride];
            if (gotSel[t * stride] !== n) { bad = t; break; }
            for (let j = 1; j <= n; j++)
                if (gotSel[t * stride + j] !== refSel[t * stride + j]) { bad = t; break; }
        }
        r.assert('qsa_select matches the order-total rule', bad < 0,
            bad >= 0 ? `row ${bad}: got [${gotSel.slice(bad * stride, bad * stride + 1 + gotSel[bad * stride])}], `
                + `want [${refSel.slice(bad * stride, bad * stride + 1 + refSel[bad * stride])}]` : '');
    }
    r.assert('qsa_select dense rows select everything',
        gotSel[0] === TA + 1 && gotSel[1 + TA] === TA, `n=${gotSel[0]}`);

    // Tie vectors: equal scores break to the lower block id; -0 and NaN are
    // zeros and zeros tie by id too.
    {
        const T = 1, past = 17;                       // nblk = 6 > k
        const hand = new Float32Array(Bcap);
        hand.set([0.5, NaN, 0.5, -0.0, 0, 0.25]);
        const hb = uploadF32(device, hand);
        const sb = makeStorage(device, stride * 4);
        submit(device, 'qsa_select ties', (pass) =>
            qsaSelect(device, pass, hb, sb, T, past, ratio, k, Bcap, stride));
        const got = new Uint32Array((await readF32(device, sb, stride * 4)).buffer);
        const want = cpuQsaSelect(hand, T, past, ratio, k, Bcap, stride);
        r.assert('qsa_select ties: equal scores to the lower id, -0/NaN as 0',
            got[0] === want[0] && got.slice(1, 1 + got[0]).join() === want.slice(1, 1 + want[0]).join(),
            `got [${got.slice(0, 1 + got[0])}], want [${want.slice(0, 1 + want[0])}]`);
    }

    // Long-context streaming top-K: 32K positions (nblk = 8191, K = 512, ratio = 4)
    // crosses 16 streaming 512-block chunks, with deliberate ties and NaN/-0
    // spanning chunk boundaries.
    {
        const lr = 4, lk = 512, lBcap = 8192, lStride = lk * lr + lr;
        const lPast = 32766; // pos = 32766 -> nblk = 8191, nTail = 3
        const lScores = new Float32Array(lBcap);
        for (let b = 0; b < 8191; b++) {
            const v = rng();
            // Mix positive values, exact ties at 0.5, zeros, -0, and NaN across chunks.
            if (b % 37 === 0) lScores[b] = 0.5;
            else if (b % 23 === 0) lScores[b] = -0.0;
            else if (b % 29 === 0) lScores[b] = NaN;
            else lScores[b] = Math.max(0, v - 0.2);
        }
        // Put the highest scores in the very last chunk to verify late chunks win.
        lScores[8190] = 99.0;
        lScores[8189] = 50.0;
        lScores[4096] = 75.0;
        const sbIn = uploadF32(device, lScores);
        const sbOut = makeStorage(device, lStride * 4);
        submit(device, 'qsa_select 32K', (pass) =>
            qsaSelect(device, pass, sbIn, sbOut, 1, lPast, lr, lk, lBcap, lStride));
        const got = new Uint32Array((await readF32(device, sbOut, lStride * 4)).buffer);
        const want = cpuQsaSelect(lScores, 1, lPast, lr, lk, lBcap, lStride);
        let diffAt = -1;
        if (got[0] !== want[0]) diffAt = 0;
        else {
            for (let j = 1; j <= want[0]; j++) {
                if (got[j] !== want[j]) { diffAt = j; break; }
            }
        }
        r.assert('qsa_select 32K (8191 blocks, K=512): exact match across streaming chunks',
            diffAt < 0, diffAt >= 0 ? `diff at ${diffAt}: got ${got[diffAt]}, want ${want[diffAt]} (count ${got[0]} vs ${want[0]})` : '');
    }

    // --- gather attention over the lists ---
    const D = 16, nHeads = 4, group = 2, nKV = nHeads / group, N_max = 14;
    const kvRows = randF32(N_max * nKV * D, rng);
    const { buf: Kc, f32: Kf } = await int8Cache(device, kvRows, N_max, nKV, D);
    const { buf: Vc, f32: Vf } = await int8Cache(device, randF32(N_max * nKV * D, rng), N_max, nKV, D);
    const Q = randF32(nHeads * TB * D, rng);
    const Qb = uploadF32(device, Q);
    const sc2 = makeStorage(device, nHeads * TB * S * F32);
    const ob = makeStorage(device, nHeads * TB * D * F32);
    submit(device, 'qsa gather attention', (pass) => {
        qkScoresGQA(device, pass, Qb, Kc, sc2, TB, S, N_max, D, nHeads, group, null, 0, TB, selB, stride);
        causalSoftmax(device, pass, sc2, TB, S, 0, nHeads, selB, stride);
        attnAVGQA(device, pass, sc2, Vc, ob, TB, S, N_max, D, nHeads, group, null, 0, TB, selB, stride);
    });
    const gotAttn = await readF32(device, ob, nHeads * TB * D * F32);
    const refQk = qkScoresSelCPU(Q, Kf, gotSel, stride, S, TB, N_max, D, nHeads, group);
    const refSm = softmaxSelCPU(refQk, gotSel, stride, S, TB, nHeads);
    const refAv = attnAVSelCPU(refSm, Vf, gotSel, stride, S, TB, N_max, D, nHeads, group);
    r.close('qsa gather qk→softmax→av vs composed refs', gotAttn, refAv, 1e-4);

    // A gather over a full ascending list equals the dense kernels, bitwise.
    {
        const T = 4, past = 7, act = past + T, fullStride = act + 1;
        const full = new Uint32Array(T * fullStride);
        for (let t = 0; t < T; t++) {
            full[t * fullStride] = past + t + 1;
            for (let j = 0; j <= past + t; j++) full[t * fullStride + 1 + j] = j;
        }
        const fb = uploadU32(device, full);
        const Q2 = uploadF32(device, randF32(nHeads * T * D, rng));
        const dn = makeStorage(device, nHeads * T * act * F32);
        const gt = makeStorage(device, nHeads * T * act * F32);
        const dOut = makeStorage(device, nHeads * T * D * F32);
        const gOut = makeStorage(device, nHeads * T * D * F32);
        submit(device, 'qsa full-list == dense', (pass) => {
            qkScoresGQA(device, pass, Q2, Kc, dn, T, act, N_max, D, nHeads, group);
            causalSoftmax(device, pass, dn, T, act, past, nHeads);
            attnAVGQA(device, pass, dn, Vc, dOut, T, act, N_max, D, nHeads, group);
            qkScoresGQA(device, pass, Q2, Kc, gt, T, act, N_max, D, nHeads, group, null, 0, T, fb, fullStride);
            causalSoftmax(device, pass, gt, T, act, 0, nHeads, fb, fullStride);
            attnAVGQA(device, pass, gt, Vc, gOut, T, act, N_max, D, nHeads, group, null, 0, T, fb, fullStride);
        });
        const a = new Uint32Array((await readF32(device, dOut, nHeads * T * D * F32)).buffer);
        const b = new Uint32Array((await readF32(device, gOut, nHeads * T * D * F32)).buffer);
        let diff = 0;
        for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) diff++;
        r.assert('qsa gather over a full list == dense, bitwise', diff === 0, `${diff} words differ`);
    }
}

// The indexer chain is a pure per-row function: a T-token pass and T
// single-token passes produce identical raw keys, pooled keys, scores,
// selections and gathered rows, to the bit. Chunked prefill, decode and the
// mesh's batching freedom all rest on this.
async function testQsaRowsBitwise(device, r) {
    const ixD = 8, nh = 2, rot = 4, eps = 1e-6, theta = DIMS.rope_theta;
    const ratio = 3, k = 1, stride = k * ratio + ratio;
    const Nmax = 13, Bcap = Math.ceil(Nmax / ratio), T = 11;
    const rng = makeRng(87);
    const proj = randF32(T * (nh + 1) * ixD, rng);
    const qnorm = randF32(ixD, rng), knorm = randF32(ixD, rng);
    const qn = uploadF32(device, qnorm), kn = uploadF32(device, knorm);

    const run = async (chunks) => {
        const rawK = makeStorage(device, Nmax * (ixD / 2) * 4);
        const pooled = makeStorage(device, Bcap * (ixD / 2) * 4);
        const sel = makeStorage(device, T * stride * 4);
        let past = 0;
        for (const n of chunks) {
            const t0 = past;
            const pc = uploadF32(device, proj.subarray(t0 * (nh + 1) * ixD, (t0 + n) * (nh + 1) * ixD));
            const qQ = makeStorage(device, n * nh * ixD * F32);
            const scores = makeStorage(device, n * Bcap * F32);
            const selPart = makeStorage(device, n * stride * 4);
            submit(device, `qsa chunk @${t0}`, (pass) => {
                qsaPrep(device, pass, pc, qn, qQ, rawK, n, t0, nh, ixD, rot, eps, theta);
                const b0 = Math.floor(t0 / ratio), b1 = Math.floor((t0 + n) / ratio);
                qsaPool(device, pass, rawK, kn, pooled, b0, b1 - b0, ixD, ratio, rot, eps, theta);
                qsaScore(device, pass, qQ, pooled, scores, n, t0, nh, ixD, ratio,
                         Math.floor((t0 + n) / ratio), Bcap);
                qsaSelect(device, pass, scores, selPart, n, t0, ratio, k, Bcap, stride);
            });
            // Collect each chunk's rows into one list buffer for comparison.
            const part = new Uint32Array((await readF32(device, selPart, n * stride * 4)).buffer);
            device.queue.writeBuffer(sel, t0 * stride * 4, part);
            past += n;
        }
        return {
            raw: new Uint32Array((await readF32(device, rawK, Nmax * (ixD / 2) * 4)).buffer),
            pooled: new Uint32Array((await readF32(device, pooled, Bcap * (ixD / 2) * 4)).buffer),
            sel: new Uint32Array((await readF32(device, sel, T * stride * 4)).buffer),
        };
    };

    const whole = await run([T]);
    const steps = await run(Array.from({ length: T }, () => 1));
    const ragged = await run([4, 1, 6]);

    const cmp = (name, a, b, rows, strideU) => {
        let diff = 0;
        for (let t = 0; t < rows; t++) {
            const n = a[t * strideU];
            if (n !== b[t * strideU]) { diff++; continue; }
            for (let j = 1; j <= n; j++) if (a[t * strideU + j] !== b[t * strideU + j]) diff++;
        }
        r.assert(name, diff === 0, `${diff} entries differ`);
    };
    const eq = (name, a, b) => {
        let diff = 0;
        for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) diff++;
        r.assert(name, diff === 0, `${diff}/${a.length} words differ`);
    };
    eq('qsa raw keys: 1-row == batch, bitwise', whole.raw.subarray(0, T * ixD / 2), steps.raw.subarray(0, T * ixD / 2));
    eq('qsa pooled: 1-row == batch, bitwise',
        whole.pooled.subarray(0, Math.floor(T / ratio) * ixD / 2),
        steps.pooled.subarray(0, Math.floor(T / ratio) * ixD / 2));
    cmp('qsa select: 1-row == batch', whole.sel, steps.sel, T, stride);
    cmp('qsa select: ragged chunks == batch', whole.sel, ragged.sel, T, stride);
}

// --- Hyper-connections ---
// CPU references for the hc site chain (docs/model.md): grouped norm, the
// lowrank gate sandwich, the gated mean mix, and the gated stream write.

function hcNormCPU(x, weight, T, H, C, eps = 1e-6) {
    const y = new Float32Array(T * C * H);
    for (let t = 0; t < T; t++)
        for (let c = 0; c < C; c++) {
            let ms = 0;
            for (let h = 0; h < H; h++) { const v = x[(t * C + c) * H + h]; ms += v * v; }
            const scale = 1 / Math.sqrt(ms / H + eps);
            for (let h = 0; h < H; h++)
                y[(t * C + c) * H + h] = x[(t * C + c) * H + h] * scale * weight[c * H + h];
        }
    return y;
}

const siluScaleCPU = (a, scale) => a.map((v) => {
    const z = v * scale;
    return z / (1 + Math.exp(-z));
});

function hcMixCPU(gate, xn, T, H, C) {
    const out = new Float32Array(T * H);
    for (let t = 0; t < T; t++)
        for (let i = 0; i < H; i++) {
            let acc = 0;
            for (let c = 0; c < C; c++) {
                const g = gate[(t * C + c) * H + i];
                acc += (1 / (1 + Math.exp(-g))) * xn[(t * C + c) * H + i];
            }
            out[t * H + i] = acc / C;
        }
    return out;
}

function hcWriteCPU(x, out, inj, T, H, C) {
    const y = Float32Array.from(x);
    for (let t = 0; t < T; t++)
        for (let c = 0; c < C; c++) {
            const g = 2 / (1 + Math.exp(-inj[t * C + c] / C));
            for (let i = 0; i < H; i++) y[(t * C + c) * H + i] += out[t * H + i] * g;
        }
    return y;
}

async function testHc(device, r) {
    const T = 5, H = 19, C = 3, W = H * C, R = 7, eps = 1e-6;
    const rng = makeRng(53);
    const x = randF32(T * W, rng), weight = randF32(W, rng);
    const xb = uploadF32(device, x), wb = uploadF32(device, weight);
    const yn = makeStorage(device, T * W * F32);
    submit(device, 'hc_norm', (pass) => hcNorm(device, pass, xb, wb, yn, T, H, C, eps));
    const gotN = await readF32(device, yn, T * W * F32);
    r.close('hc_norm', gotN, hcNormCPU(x, weight, T, H, C, eps), 1e-5);

    const low = randF32(T * R, rng);
    const lb = uploadF32(device, low);
    submit(device, 'silu_scale', (pass) => siluScale(device, pass, lb, T * R, 1 / C));
    r.close('silu_scale', await readF32(device, lb, T * R * F32), siluScaleCPU(low, 1 / C), 1e-6);

    const gate = randF32(T * W, rng);
    const gb = uploadF32(device, gate);
    const mixed = makeStorage(device, T * H * F32);
    submit(device, 'hc_mix', (pass) => hcMix(device, pass, gb, yn, mixed, T, H, C));
    r.close('hc_mix', await readF32(device, mixed, T * H * F32),
        hcMixCPU(gate, gotN, T, H, C), 1e-6);

    const out = randF32(T * H, rng), inj = randF32(T * C, rng);
    const ob = uploadF32(device, out), ib = uploadF32(device, inj);
    submit(device, 'hc_write', (pass) => hcWrite(device, pass, xb, ob, ib, T, H, C));
    r.close('hc_write', await readF32(device, xb, T * W * F32),
        hcWriteCPU(x, out, inj, T, H, C), 1e-6);

    const src = randF32(T * H, rng);
    const sb = uploadF32(device, src);
    const ex = makeStorage(device, T * W * F32);
    submit(device, 'hc_expand + zero_f32', (pass) => {
        hcExpand(device, pass, sb, ex, T, H, C);
        zeroF32(device, pass, sb, T * H);
    });
    const gotE = await readF32(device, ex, T * W * F32);
    let expandBad = 0;
    for (let t = 0; t < T; t++)
        for (let c = 0; c < C; c++)
            for (let i = 0; i < H; i++)
                if (gotE[(t * C + c) * H + i] !== src[t * H + i]) expandBad++;
    r.assert('hc_expand replicates every stream', expandBad === 0, `${expandBad} differ`);
    const gotZ = await readF32(device, sb, T * H * F32);
    r.assert('zero_f32', gotZ.every((v) => v === 0), '');

    // The whole site chain is row-pure: one row's mixed input, inject logits
    // and written streams are bitwise the row of a batch. (The matmuls in a
    // real site have their own rows-bitwise guarantee; the chain here runs
    // the hc kernels alone.)
    {
        const whole = { n: makeStorage(device, T * W * F32), m: makeStorage(device, T * H * F32) };
        const one = { n: makeStorage(device, T * W * F32), m: makeStorage(device, T * H * F32) };
        // A fresh upload: the hc_write check above mutated xb in place.
        const xb2 = uploadF32(device, x);
        submit(device, 'hc batch', (pass) => {
            hcNorm(device, pass, xb2, wb, whole.n, T, H, C, eps);
            hcMix(device, pass, gb, whole.n, whole.m, T, H, C);
        });
        for (let t = 0; t < T; t++) {
            const xr = uploadF32(device, x.subarray(t * W, (t + 1) * W));
            const gr = uploadF32(device, gate.subarray(t * W, (t + 1) * W));
            const nr = makeStorage(device, W * F32), mr = makeStorage(device, H * F32);
            submit(device, 'hc row', (pass) => {
                hcNorm(device, pass, xr, wb, nr, 1, H, C, eps);
                hcMix(device, pass, gr, nr, mr, 1, H, C);
            });
            const got = await readF32(device, mr, H * F32);
            const dst = new Float32Array(got.length);
            dst.set(got);
            // collected row-by-row into `one.m` via CPU staging
            device.queue.writeBuffer(one.m, t * H * F32, dst);
        }
        const a = new Uint32Array((await readF32(device, whole.m, T * H * F32)).buffer);
        const b = new Uint32Array((await readF32(device, one.m, T * H * F32)).buffer);
        let diff = 0;
        for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) diff++;
        r.assert('hc mix: 1-row == batch, bitwise', diff === 0, `${diff} words differ`);
    }
}

// --- PLE: the per-stream gate and the dilated conv ---

function pleGateCPU(kn, qn, value, T, H, C) {
    const out = new Float32Array(T * C * H);
    for (let t = 0; t < T; t++)
        for (let c = 0; c < C; c++) {
            let dot = 0;
            for (let h = 0; h < H; h++) dot += kn[(t * C + c) * H + h] * qn[(t * C + c) * H + h];
            const sv = dot / Math.sqrt(H);
            const g = Math.sqrt(Math.max(Math.abs(sv), 1e-6)) * Math.sign(sv);
            const gate = 1 / (1 + Math.exp(-g));
            for (let h = 0; h < H; h++) out[(t * C + c) * H + h] = gate * value[t * H + h];
        }
    return out;
}

// The dilated depthwise causal conv with a history ring: tap k reads the row
// (K-1-k)*dil back, from the ring when it falls before the chunk.
function dilatedConvCPU(x, hist, w, T, C, K, dil) {
    const Kh = (K - 1) * dil;
    const out = new Float32Array(T * C);
    for (let t = 0; t < T; t++)
        for (let c = 0; c < C; c++) {
            let acc = 0;
            for (let k = 0; k < K; k++) {
                const tt = t - (K - 1 - k) * dil;
                const v = tt >= 0 ? x[tt * C + c] : hist[(tt + Kh) * C + c];
                acc += w[c * K + k] * v;
            }
            out[t * C + c] = acc / (1 + Math.exp(-acc));
        }
    return out;
}

async function testPle(device, r) {
    const rng = makeRng(71);
    {
        const T = 5, H = 13, C = 3;
        const kn = randF32(T * C * H, rng), qn = randF32(T * C * H, rng), v = randF32(T * H, rng);
        const kb = uploadF32(device, kn), qb = uploadF32(device, qn), vb = uploadF32(device, v);
        const ob = makeStorage(device, T * C * H * F32);
        submit(device, 'ple_gate', (pass) => pleGate(device, pass, kb, qb, vb, ob, T, H, C));
        r.close('ple_gate', await readF32(device, ob, T * C * H * F32),
            pleGateCPU(kn, qn, v, T, H, C), 1e-5);
    }
    {
        // The dilated conv with its ring, against the reference — and chunked
        // (ring advanced between chunks) against the whole run, bitwise.
        const C = 21, K = 4, dil = 3, Kh = (K - 1) * dil, T = 11;
        const x = randF32(T * C, rng), w = randF32(C * K, rng);
        const wb = uploadF32(device, w);
        const run = async (chunks) => {
            const hist = makeStorage(device, Kh * C * F32);   // zero: context start
            const out = makeStorage(device, T * C * F32);
            let past = 0;
            for (const n of chunks) {
                const xb = uploadF32(device, x.subarray(past * C, (past + n) * C));
                const yb = makeStorage(device, n * C * F32);
                const p0 = past;
                submit(device, 'ple conv chunk', (pass) => {
                    causalConv1d(device, pass, xb, wb, yb, n, C, K, 0, hist, dil);
                    updateConvHistory(device, pass, hist, xb, n, C, K, dil);
                    copyF32(device, pass, yb, out, n * C, 0, p0 * C);
                });
                past += n;
            }
            return readF32(device, out, T * C * F32);
        };
        const whole = await run([T]);
        r.close('causal_conv1d  dilated, ring from zero', whole,
            dilatedConvCPU(x, new Float32Array(Kh * C), w, T, C, K, dil), 1e-5);
        const steps = await run(Array.from({ length: T }, () => 1));
        const a = new Uint32Array(whole.buffer), b = new Uint32Array(steps.buffer);
        let diff = 0;
        for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) diff++;
        r.assert('causal_conv1d  dilated: 1-row == batch, bitwise', diff === 0,
            `${diff} words differ`);
    }
}

async function testBucket06EdgeCases(device, r) {
    const rng = makeRng(606);

    // 1. causal_conv1d with hasHist && T_past > 0 must read x[rel] and hist, never OOB x[T_past+t].
    {
        const T = 3, C = 5, K = 4, Kh = K - 1;
        const x = randF32(T * C, rng), w = randF32(C * K, rng), hist = randF32(Kh * C, rng);
        const xb = uploadF32(device, x), wb = uploadF32(device, w), hb = uploadF32(device, hist);
        const yb = makeStorage(device, T * C * F32);
        submit(device, 'causal_conv1d hist T_past>0', (pass) =>
            causalConv1d(device, pass, xb, wb, yb, T, C, K, 10, hb));
        r.close('causal_conv1d  hist with T_past=10',
            await readF32(device, yb, T * C * F32), causalConv1dHistCPU(x, w, hist, T, C, K));
    }

    // 2. Register-blocked 64x64 tiled matmul (f32 and q8) with awkward M > 64, K, N.
    {
        const M = 70, K = 52, N = 71;
        const X = randF32(M * K, rng), W = randF32(N * K, rng);
        const xb = uploadF32(device, X), wb = uploadF32(device, W), yb = makeStorage(device, M * N * F32);
        submit(device, 'matmul_tiled 64x64 f32', (pass) => matmulNobias(device, pass, xb, wb, yb, M, K, N));
        r.close('matmul_tiled 64x64 f32 (M=70,K=52,N=71)',
            await readF32(device, yb, M * N * F32), matmulNobiasCPU(X, W, M, K, N), 1e-4);

        const q = quantizeQ8(device, W, N, K, 32);
        const yq = makeStorage(device, M * N * F32);
        submit(device, 'matmul_tiled 64x64 q8', (pass) => matmulNobias(device, pass, xb, q.buf, yq, M, K, N));
        r.close('matmul_tiled 64x64 q8 (M=70,K=52,N=71)',
            await readF32(device, yq, M * N * F32), matmulNobiasCPU(X, q.deq, M, K, N), 1e-3);
    }

    // 3. topk_stage with NaN logits sorts all real logits (including -Infinity) ahead of NaN.
    {
        const V = 64, M = 4;
        const X = new Float32Array(V).fill(-5);
        X[0] = NaN; X[7] = NaN; X[13] = 9.5; X[21] = 4.25; X[3] = 4.25; X[40] = -Infinity;
        const xb = uploadF32(device, X);
        const n = topkPairs(1, V, M) * 8;
        const a = makeStorage(device, n), b = makeStorage(device, n);
        let out;
        submit(device, 'topk nan', (pass) => { out = topkRows(device, pass, xb, 1, V, M, a, b); });
        const pairs = await readF32(device, out, M * 8);
        const ids = new Uint32Array(pairs.buffer);
        const gotIds = Array.from({ length: M }, (_, m) => ids[m * 2 + 1]);
        r.assert('topk_stage ranks finite logits above NaN (ties to lower id)',
            gotIds[0] === 13 && gotIds[1] === 3 && gotIds[2] === 21 && gotIds[3] === 1,
            `got ${gotIds.join(',')}`);

        // Multi-stage topk with almost all NaN: stage-1 padding (0xffffffffu) must NOT outrank real NaN ids in stage 2.
        const V2 = 2050, M2 = 4;
        const X2 = new Float32Array(V2).fill(NaN);
        X2[1500] = 3.0;
        const xb2 = uploadF32(device, X2);
        const n2 = topkPairs(1, V2, M2) * 8;
        const a2 = makeStorage(device, n2), b2 = makeStorage(device, n2);
        let out2;
        submit(device, 'topk multistage nan', (pass) => { out2 = topkRows(device, pass, xb2, 1, V2, M2, a2, b2); });
        const pairs2 = await readF32(device, out2, M2 * 8);
        const ids2 = new Uint32Array(pairs2.buffer);
        const got2 = Array.from({ length: M2 }, (_, m) => ids2[m * 2 + 1]);
        r.assert('topk_stage multi-stage ranks real NaN entries ahead of padding sentinel',
            got2[0] === 1500 && got2.every((id) => id < V2),
            `got ${got2.join(',')}`);
    }

    // 4. argmax_rows on all-NaN and all-<-3e38 rows never emits 0xffffffff / 4294967296.
    {
        const N = 16;
        const X = new Float32Array(2 * N);
        X.fill(NaN, 0, N);
        X.fill(-3.4e38, N, 2 * N);
        X[N + 5] = -3.2e38;
        const xb = uploadF32(device, X), ib = makeStorage(device, 2 * F32);
        submit(device, 'argmax edge', (pass) => argmaxRows(device, pass, xb, ib, 2, N, 0));
        const got = await readF32(device, ib, 2 * F32);
        r.assert('argmax_rows handles all-NaN (-> 0) and <-3e38 (-> true argmax)',
            got[0] === 0 && got[1] === 5, `got [${got[0]}, ${got[1]}]`);
    }

    // 5. moe_route with expert 0 finite and remaining NaN picks distinct experts (no duplicate 0).
    {
        const nExp = 8, K = 3;
        const logits = new Float32Array(nExp).fill(NaN);
        logits[0] = 2.0;
        const lb = uploadF32(device, logits);
        const selB = makeStorage(device, K * F32), wB = makeStorage(device, K * F32);
        submit(device, 'moe_route nan', (pass) => moeRoute(device, pass, lb, selB, wB, 1, nExp, K, nExp, true));
        const raw = await readF32(device, selB, K * F32);
        const sel = Array.from(new Uint32Array(raw.buffer));
        r.assert('moe_route with NaN logits picks distinct experts without duplicating expert 0',
            sel[0] === 0 && new Set(sel).size === K && sel.every((e) => e < nExp),
            `got [${sel.join(',')}]`);
    }

    // 6. causal_softmax with all visible scores < -1e30 produces finite probabilities summing to 1.
    {
        const scores = new Float32Array([-1e35, -1e35 - 1e33, -1e35, -1e35]);
        const sb = uploadF32(device, scores);
        submit(device, 'causal_softmax <-1e30', (pass) => causalSoftmax(device, pass, sb, 1, 4, 3, 1));
        const got = await readF32(device, sb, 4 * F32);
        const sum = got.reduce((a, b) => a + b, 0);
        r.assert('causal_softmax with scores < -1e30 is finite and sums to 1',
            got.every(Number.isFinite) && Math.abs(sum - 1) < 1e-5, `got [${got.join(',')}], sum=${sum}`);
    }

    // 7. store_kv with tiny subnormal-scale amax=1e-37 produces zero NaNs.
    {
        const D = 32, nKV = 1;
        const src = new Float32Array(D);
        src[0] = 1e-37;
        const sb = uploadF32(device, src);
        const cb = makeStorage(device, kvRowWords(D) * 4);
        submit(device, 'store_kv tiny amax', (pass) => storeKV(device, pass, sb, cb, 1, 0, 1, nKV, D));
        const raw = await readF32(device, cb, kvRowWords(D) * 4);
        const deq = dequantKV(new Uint32Array(raw.buffer), D, 1);
        r.assert('store_kv with tiny subnormal-scale amax has no NaNs',
            deq.every(Number.isFinite));
    }

    // 8. gated_delta_net_step with extreme |a| > 89 produces finite outputs.
    {
        const heads = 2, Dk = 8, Dv = 8;
        const q = uploadF32(device, new Float32Array(2 * heads * Dk).fill(0.1));
        const k = uploadF32(device, new Float32Array(2 * heads * Dk).fill(0.1));
        const v = uploadF32(device, new Float32Array(2 * heads * Dv).fill(0.2));
        const aRaw = uploadF32(device, new Float32Array([100, -100, 100, -100]));
        const bRaw = uploadF32(device, new Float32Array(2 * heads).fill(0.0));
        const params = uploadF32(device, new Float32Array(2 * heads).fill(0.0));
        const S = makeStorage(device, heads * Dk * Dv * F32);
        const out = makeStorage(device, 2 * heads * Dv * F32);
        submit(device, 'gdn extreme a', (pass) =>
            gatedDeltaNetStep(device, pass, q, k, v, aRaw, bRaw, params, S, out, 0, heads, Dk, Dv, 2));
        const got = await readF32(device, out, 2 * heads * Dv * F32);
        r.assert('gated_delta_net_step with |a|=100 produces finite outputs',
            got.every(Number.isFinite));
    }
    // 9. attn_av_gqa prefill variant (T_q > GEMV_ROWS_MAX) matches CPU reference (contiguous & paged).
    {
        const T_new = 40, T_act = 53, N_max = 64, page = 16, D = 32, nHeads = 4, group = 2, nKV = 2;
        const scores = randF32(nHeads * T_new * T_act, rng);
        const Vraw = randF32(N_max * nKV * D, rng);
        const { buf: vb, f32: V } = await int8Cache(device, Vraw, N_max, nKV, D);
        const sb = uploadF32(device, scores);
        const ob = makeStorage(device, nHeads * T_new * D * F32);
        submit(device, 'attn_av prefill contiguous', (pass) =>
            attnAVGQA(device, pass, sb, vb, ob, T_new, T_act, N_max, D, nHeads, group));
        const want = attnAVGQACPU(scores, V, T_new, T_act, N_max, D, nHeads, group);
        r.close('attn_av_gqa prefill contiguous (T_q=40)',
            await readF32(device, ob, nHeads * T_new * D * F32), want, 1e-4);

        const pages = uploadU32(device, new Uint32Array([2, 0, 3, 1]));
        const vp = makeStorage(device, nKV * N_max * kvRowWords(D) * 4);
        const vr = uploadF32(device, Vraw);
        const op = makeStorage(device, nHeads * T_new * D * F32);
        submit(device, 'attn_av prefill paged', (pass) => {
            storeKV(device, pass, vr, vp, N_max, 0, page, nKV, D, null, pages);
            attnAVGQA(device, pass, sb, vp, op, T_new, T_act, page, D, nHeads, group, pages);
        });
        r.close('attn_av_gqa prefill paged (T_q=40, page=16)',
            await readF32(device, op, nHeads * T_new * D * F32), want, 1e-4);
    }
}

export async function runAllTests(device) {
    const r = makeReporter();

    // Check the references before using them.
    checkReferences(r);

    // In dependency order, cheapest first.
    await testMatmulNobias(device, r);
    await testMatmulNobiasF16(device, r);
    await testMatmulNobiasGemv(device, r);
    await testMatmulRowsBitwise(device, r);
    await testGatherEmbed(device, r);
    await testRmsnorm(device, r);
    await testSiluMul(device, r);
    await testAddInplace(device, r);
    await testAddBias(device, r);
    await testKBiasScores(device, r);
    await testReshapeMergeHeads(device, r);
    await testStoreKV(device, r);
    await testRoundF16(device, r);
    await testRope(device, r);
    await testAttention(device, r);
    await testAttentionRowsBitwise(device, r);
    await testQsa(device, r);
    await testQsaRowsBitwise(device, r);
    await testHc(device, r);
    await testPle(device, r);
    await testTopkRows(device, r);
    await testGpuSampling(device, r);
    await testSigmoidMul(device, r);
    await testCausalConv1d(device, r);
    await testUpdateConvHistory(device, r);
    await testL2NormalizeHeads(device, r);
    await testGatedDeltaNetStep(device, r);
    await testMoeRoute(device, r);
    await testMoeExperts(device, r);
    await testMoeRowsBitwise(device, r);
    await testSigmoidScaleAdd(device, r);
    await testBucket06EdgeCases(device, r);
    // DeepSeek V4.1 (model/kernels-dsv41.js), every build the device has.
    await testsDsv41(device, r);

    const failed = r.rows.filter((x) => !x.ok);
    console.group(`kernel tests: ${r.rows.length - failed.length}/${r.rows.length} passed`);
    for (const row of r.rows) {
        console.log(`${row.ok ? 'PASS' : 'FAIL'}  ${row.name.padEnd(42)} ${row.detail}`);
    }
    console.groupEnd();

    if (failed.length) console.error(`${failed.length} kernel test(s) failed:`, failed.map((f) => f.name));
    return { ok: failed.length === 0, rows: r.rows };
}
