// The kernels DeepSeek V4.1 adds (docs/deepseek-v41.md): MXFP4 routed
// experts, the sqrt(softplus) router, the 4-stream hyper-connection mixes
// with their Sinkhorn projection, interleaved YaRN RoPE, the KV compressor,
// the lightning indexer and its radix top-k, sparse flash attention with a
// per-head sink, the grouped O-LoRA projection, and the Engram gate. Tests
// (CPU references written from the spec) are in web/dev/kernels-dsv41.test.js.
//
// The designs follow llama.cpp, which runs this model (src/models/deepseek41.cpp):
//
//   moe_*_fp4      ggml-webgpu mul_mat_id_vec / mul_mat_vec_acc (MXFP4): four
//                  threads per 32-value block, several output rows per
//                  workgroup sharing one load of the activations; and its MMVQ
//                  path, activations quantized to int8 per 32 and the nibbles
//                  widened through a doubled LUT into dot4I8Packed.
//   hc_*           ggml-vulkan dsv4_hc_comb / dsv4_hc_pre / dsv4_hc_post, with
//                  the mix projection, its RMS scale and Sinkhorn fused into
//                  one workgroup per token.
//   index_scores   ggml-vulkan lightning_indexer: a key tile staged once, the
//                  queries streamed a head at a time.
//   topk_radix     ggml-vulkan topk_radix_select: 8-bit radix select of the
//                  k-th key, then compaction; here the compaction is a prefix
//                  sum, so the output is in ascending index order (llama.cpp
//                  argsorts it afterwards for the same reason: determinism).
//   sparse_attn    flash decoding over the gathered rows (window, then the
//                  selected compressed rows, as llama.cpp's gather path
//                  concatenates them), several heads per workgroup sharing
//                  every key row (MQA), split over the rows with a reduce
//                  that adds the sink.
//
// Two invariants carry over from kernels.js. Every reduction has a fixed
// shape, so a row's bits never depend on how many rows share the dispatch.
// And each kernel has a subgroup build and a workgroup-memory build: the
// subgroup one where the device has `subgroups` with `subgroup_id` and
// subgroups of at least 32 lanes, the other everywhere.

import { dispatch, dynUniform, makeStorage, uploadF32, isF16, q8Of } from './kernels.js';

const memo = new Map();
const memoSrc = (key, build) => {
    let s = memo.get(key);
    if (s === undefined) { s = build(); memo.set(key, s); }
    return s;
};
const u32s = (...v) => new Uint32Array([...v, ...Array((4 - (v.length % 4)) % 4).fill(0)]);
const f32bits = (v) => new Uint32Array(new Float32Array([v]).buffer)[0];

// --- device capabilities ---

let langFeatures = null;
// The WGSL language features of the GPU object the device came from
// (navigator.gpu.wgslLanguageFeatures in a page; the CLI passes Dawn's).
export function setWgslLanguageFeatures(set) { langFeatures = set ?? null; }
const langHas = (f) => Boolean((langFeatures ?? globalThis.navigator?.gpu?.wgslLanguageFeatures)?.has?.(f));

const capsMemo = new WeakMap();
export function dsCaps(device) {
    let c = capsMemo.get(device);
    if (!c) {
        const minSg = device.adapterInfo?.subgroupMinSize ?? 0;
        c = {
            sg: Boolean(device.features?.has('subgroups')) && langHas('subgroup_id') && minSg >= 32,
            dot4: langHas('packed_4x8_integer_dot_product'),
            f16: Boolean(device.features?.has('shader-f16')),
            wgMem: device.limits?.maxComputeWorkgroupStorageSize ?? 16384,
        };
        capsMemo.set(device, c);
    }
    return c;
}
// Which build a call takes: the device's best unless the caller forces one
// (the tests run both).
const pick = (device, opts = {}) => {
    const c = dsCaps(device);
    return { sg: opts.sg ?? c.sg, dot4: opts.dot4 ?? c.dot4 };
};
const sgEnable = (sg) => (sg ? 'enable subgroups;\n' : '');
const sgBuiltins = (sg) => (sg ? `, @builtin(subgroup_id) sgId: u32, @builtin(subgroup_invocation_id) sgLane: u32,
        @builtin(num_subgroups) nSg: u32` : '');

// --- MXFP4 tables ---
//
// One stacked table per expert matrix (gate, up, down), like the q8 ones:
// expert e's row r is words (e*rows + r) * K/8 of the data (8 e2m1 values
// per u32, element i in bits 4i..4i+3, which is the release's byte order
// read little-endian), and bytes (e*rows + r) * K/32 of the scales (one
// e8m0 per 32 values, four to a u32).
const fp4Meta = new WeakMap();
export const isMxfp4 = (buf) => fp4Meta.has(buf);
export const mxfp4Of = (buf) => fp4Meta.get(buf);
export function makeMxfp4Storage(device, dataBytes, scaleBytes) {
    const data = makeStorage(device, dataBytes);
    fp4Meta.set(data, { scales: makeStorage(device, Math.ceil(scaleBytes / 4) * 4) });
    return data;
}
export function uploadMxfp4(device, data, scales) {
    const buf = makeMxfp4Storage(device, data.byteLength, scales.byteLength);
    device.queue.writeBuffer(buf, 0, data);
    const padded = new Uint8Array(Math.ceil(scales.byteLength / 4) * 4);
    padded.set(new Uint8Array(scales.buffer, scales.byteOffset, scales.byteLength));
    device.queue.writeBuffer(fp4Meta.get(buf).scales, 0, padded);
    return buf;
}

// e2m1 values. The f32 build decodes them to f32 (deq); the integer build to
// int8 of twice their value (widen) against a halved scale, 2^(e - 128).
// e2m1 code c = sign | e1 e0 | m, decoded arithmetically. A constant table
// indexed at run time is copied into per-thread local memory on NVIDIA
// Vulkan, which made the MoE kernels bound by local-memory loads (~50 GB/s on
// an RTX 3090). These give the table's values bit for bit:
//   magnitude  e = 0: m / 2 (0, 0.5);  e > 0: 2^(e-1) * (1 + m/2)
//   f32 bits   e > 0: exponent e + 126, top mantissa bit m;  e = 0, m = 1: 0.5
//   int8 (x2)  e = 0: m;  e > 0: (2 + m) << (e - 1);  negated two's complement
const FP4_WGSL = /* wgsl */ `
fn byteAt(i: u32, w: u32) -> u32 { return (w >> ((i & 3u) * 8u)) & 0xffu; }
fn e8(b: u32) -> f32 { return ldexp(1.0, i32(b) - 127); }
// Four e2m1 codes (one per lane, low 4 bits) as f32.
fn fp4x4(c: vec4<u32>) -> vec4<f32> {
    let e = (c >> vec4<u32>(1u)) & vec4<u32>(3u);
    let m = c & vec4<u32>(1u);
    let normal = ((e + vec4<u32>(126u)) << vec4<u32>(23u)) | (m << vec4<u32>(22u));
    let small = m * (126u << 23u);
    return bitcast<vec4<f32>>(((c & vec4<u32>(8u)) << vec4<u32>(28u)) | select(small, normal, e > vec4<u32>(0u)));
}
// The 8 values of word w, as two vec4 of elements 0..3 and 4..7.
fn deq(w: u32) -> mat2x4<f32> {
    let sh = vec4<u32>(0u, 4u, 8u, 12u);
    return mat2x4<f32>(fp4x4((vec4<u32>(w) >> sh) & vec4<u32>(15u)),
                       fp4x4((vec4<u32>(w >> 16u) >> sh) & vec4<u32>(15u)));
}
// Four e2m1 codes (one per lane) as int8 of twice their value, packed.
fn fp4x2i8(c: vec4<u32>) -> u32 {
    let e = (c >> vec4<u32>(1u)) & vec4<u32>(3u);
    let m = c & vec4<u32>(1u);
    let mag = select(m, (vec4<u32>(2u) + m) << (max(e, vec4<u32>(1u)) - vec4<u32>(1u)), e > vec4<u32>(0u));
    let v = select(mag, (vec4<u32>(256u) - mag) & vec4<u32>(0xffu), (c & vec4<u32>(8u)) != vec4<u32>(0u));
    return v.x | (v.y << 8u) | (v.z << 16u) | (v.w << 24u);
}
// Word w widened to int8: .x the even elements 0,2,4,6, .y the odd ones,
// matching how quant_x32 packs the activations.
fn widen(w: u32) -> vec2<u32> {
    let bytes = vec4<u32>(w, w >> 8u, w >> 16u, w >> 24u);
    return vec2<u32>(fp4x2i8(bytes & vec4<u32>(15u)), fp4x2i8((bytes >> vec4<u32>(4u)) & vec4<u32>(15u)));
}
`;

// --- quant_x32 ---
// Activations for the integer build: per row, per 32 values, d = amax/127
// and q = round(x/d) in [-127, 127]. Packed for widen(): each 8 values are
// two words, (x0, x2, x4, x6) then (x1, x3, x5, x7).
// bindings: x, xq, xd, u{rows, K}     dispatch: ceil(K/32 / 64), rows
export const quantX32Src = () => memoSrc('quant_x32', () => /* wgsl */ `
struct U { rows: u32, K: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<storage, read>       x:  array<f32>;
@group(0) @binding(1) var<storage, read_write> xq: array<u32>;
@group(0) @binding(2) var<storage, read_write> xd: array<f32>;
@group(0) @binding(3) var<uniform>             u:  U;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nb = u.K / 32u;
    let b = gid.x;
    let row = gid.y;
    if (b >= nb || row >= u.rows) { return; }
    let base = row * u.K + b * 32u;
    var amax = 0.0;
    for (var i = 0u; i < 32u; i++) { amax = max(amax, abs(x[base + i])); }
    let d = amax / 127.0;
    let inv = select(0.0, 1.0 / d, d > 0.0);
    xd[row * nb + b] = d;
    for (var o = 0u; o < 4u; o++) {
        var a = 0u;
        var c = 0u;
        for (var j = 0u; j < 4u; j++) {
            let qa = i32(clamp(round(x[base + o * 8u + 2u * j] * inv), -127.0, 127.0));
            let qb = i32(clamp(round(x[base + o * 8u + 2u * j + 1u] * inv), -127.0, 127.0));
            a |= (bitcast<u32>(qa) & 0xffu) << (8u * j);
            c |= (bitcast<u32>(qb) & 0xffu) << (8u * j);
        }
        let w = (row * u.K / 8u) + b * 4u + o;
        xq[2u * w] = a;
        xq[2u * w + 1u] = c;
    }
}
`);

export function quantX32(device, pass, x, xq, xd, rows, K) {
    if (K % 32) throw new Error(`quant_x32: K ${K} is not a multiple of 32`);
    dispatchU(device, pass, quantX32Src(), [x, xq, xd, u32s(rows, K)],
             Math.ceil(K / 32 / 64), rows, 1, pass.prof && 'quant_x32');
}

// The shared reduction epilogue of the MoE kernels: NV values per thread
// (acc[0..NV)) summed over the workgroup into red[v], in a fixed order.
// Subgroup build: subgroupAdd, then the subgroup totals in subgroup order.
const reduceNV = (sg, NV, WG) => sg ? /* wgsl */ `
    for (var v = 0u; v < ${NV}u; v++) {
        let s = subgroupAdd(acc[v]);
        if (sgLane == 0u) { part[v * 64u + sgId] = s; }
    }
    workgroupBarrier();
    if (tid < ${NV}u) {
        var t = 0.0;
        for (var i = 0u; i < nSg; i++) { t += part[tid * 64u + i]; }
        red[tid] = t;
    }
    workgroupBarrier();
` : /* wgsl */ `
    // At most RB values at a time through the tree, so the build without
    // subgroups stays inside WebGPU's default 16 KiB at any NV.
    for (var v0 = 0u; v0 < ${NV}u; v0 += ${rb(NV)}u) {
        for (var v = 0u; v < ${rb(NV)}u; v++) { part[v * ${WG}u + tid] = select(0.0, acc[min(v0 + v, ${NV - 1}u)], v0 + v < ${NV}u); }
        workgroupBarrier();
        for (var s = ${WG / 2}u; s > 0u; s >>= 1u) {
            if (tid < s) {
                for (var v = 0u; v < ${rb(NV)}u; v++) { part[v * ${WG}u + tid] += part[v * ${WG}u + tid + s]; }
            }
            workgroupBarrier();
        }
        if (tid < ${rb(NV)}u && v0 + tid < ${NV}u) { red[v0 + tid] = part[tid * ${WG}u]; }
        workgroupBarrier();
    }
`;
const rb = (NV) => Math.min(NV, 8);
const partSize = (sg, NV, WG) => (sg ? NV * 64 : rb(NV) * WG);

// --- moe_mv_fp4 ---
// The routed experts' matrix-vector products over MXFP4 weights, after
// llama.cpp's mul_mat_id_vec: one workgroup per (R output rows, pair), where
// pair = row * K + slot picks expert sel[pair]. Each thread takes TPB-ths of
// a 32-value block (WPT = 4/TPB words, loaded as one vector), striding over
// the blocks by WG/TPB; its activations are loaded once and used for the R
// rows of every matrix. Two builds of the arithmetic:
//
//   f32   e8(s) * (x . deq(nibbles)), activations as they are
//   dot4  2^(s-128) * d_x * dot4I8Packed(widen(nibbles), q_x), the activations
//         quantized per 32 by quant_x32 (llama.cpp's MMVQ)
//
// Two shapes:
//   gate/up  NM = 2, input row pair / K, out h[pair*rows + c] =
//            silu(min(g, lim)) * clamp(u, -lim, lim)   (lim 0: no clamp)
//   down     NM = 1, input row pair, out y[pair*rows + c]; moe_combine then
//            adds sum over slots of selw * y to the residual, in slot order.
// The sums of a (pair, c) do not depend on the batch.
// bindings: x | (xq, xd), A, AS, [B, BS], sel, out, u{T, K, Kin, rows, div, lim}
// dispatch: ceil(rows/R), T*K
// Measured on an RTX 3060 (Dawn, decode): gate/up 259 GB/s, down 176 GB/s
// of ~336, against 210 for kernels.js's q8 GEMV. The integer build is no
// faster here (the kernel is bound by memory, and widening costs 16 lookups
// a word), so it is opt-in.
export const MOE_CFG = { gus: { WG: 64, TPB: 2, R: 4 }, down: { WG: 64, TPB: 2, R: 8 } };
export const moeMvFp4Src = (sg, dot4, NM, cfg, split = false) => memoSrc(`moe_mv_fp4:${sg}:${dot4}:${NM}:${cfg.WG}:${cfg.TPB}:${cfg.R}:${split}`, () => {
    const { WG, TPB, R } = cfg;
    const WPT = 4 / TPB, BL = WG / TPB;
    const WV = WPT === 4 ? 'vec4<u32>' : WPT === 2 ? 'vec2<u32>' : 'u32';
    const wAt = (v, i) => (WPT === 1 ? v : `${v}[${i}]`);
    const mats = NM === 2 ? ['A', 'B'] : ['A'];
    return /* wgsl */ `
${sgEnable(sg)}struct U { T: u32, K: u32, Kin: u32, rows: u32, div: u32, lim: f32, eSplit: u32, _b: u32 }
${dot4 ? `@group(0) @binding(0) var<storage, read> xq: array<u32>;
@group(0) @binding(9) var<storage, read> xd: array<f32>;`
       : '@group(0) @binding(0) var<storage, read> X: array<vec4<f32>>;'}
@group(0) @binding(1) var<storage, read>       A:   array<${WV}>;
@group(0) @binding(2) var<storage, read>       AS:  array<u32>;
${NM === 2 ? `@group(0) @binding(3) var<storage, read>       B:   array<${WV}>;
@group(0) @binding(4) var<storage, read>       BS:  array<u32>;` : ''}
${split ? `@group(0) @binding(10) var<storage, read>      A2:  array<${WV}>;
${NM === 2 ? `@group(0) @binding(11) var<storage, read>      B2:  array<${WV}>;` : ''}` : ''}
@group(0) @binding(5) var<storage, read>       sel: array<u32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@group(0) @binding(7) var<uniform>             u:   U;
${FP4_WGSL}
var<workgroup> part: array<f32, ${partSize(sg, NM * R, WG)}u>;
var<workgroup> red: array<f32, ${NM * R}u>;

@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${sgBuiltins(sg)}) {
    let tid = lid.x;
    let pair = wg.y;
    let row = pair / u.div;
    let e = sel[pair];
    let c0 = wg.x * ${R}u;
    let nb = u.Kin / 32u;
    let wpr = u.Kin / 8u;
    let sub = tid % ${TPB}u;
${split ? '    let hi = e >= u.eSplit;\n    let eLocal = select(e, e - u.eSplit, hi);' : ''}

    var acc: array<f32, ${NM * R}>;
    for (var b = tid / ${TPB}u; b < nb; b += ${BL}u) {
        let w0 = b * 4u + sub * ${WPT}u;            // first word of this thread's share
${dot4 ? `        var xa: array<u32, ${WPT}>;
        var xb: array<u32, ${WPT}>;
        for (var i = 0u; i < ${WPT}u; i++) {
            xa[i] = xq[2u * (row * wpr + w0 + i)];
            xb[i] = xq[2u * (row * wpr + w0 + i) + 1u];
        }
        let dx = xd[row * nb + b];`
       : `        var xv: array<vec4<f32>, ${2 * WPT}>;
        for (var i = 0u; i < ${2 * WPT}u; i++) { xv[i] = X[2u * (row * wpr + w0) + i]; }`}
        for (var r = 0u; r < ${R}u; r++) {
            let c = c0 + r;
            if (c < u.rows) {
                let wr = e * u.rows + c;
                let si = wr * nb + b;
${split ? '                let wIdx = ((eLocal * u.rows + c) * nb + b) * ' + TPB + 'u + sub;' : ''}
${mats.map((M, mi) => `                {
${split ? `                    // A branch, not select(): select() would load both halves.
                    // hi is the same for the whole workgroup (its expert).
                    var wv: ${WV};
                    if (hi) { wv = ${M}2[wIdx]; } else { wv = ${M}[wIdx]; }`
         : `                    let wv = ${M}[(wr * nb + b) * ${TPB}u + sub];`}
                    var s = 0.0;
                    for (var i = 0u; i < ${WPT}u; i++) {
${dot4 ? `                        let q = widen(${wAt('wv', 'i')});
                        s += f32(dot4I8Packed(q.x, xa[i]) + dot4I8Packed(q.y, xb[i]));`
       : `                        let q = deq(${wAt('wv', 'i')});
                        s += dot(xv[2u * i], q[0]) + dot(xv[2u * i + 1u], q[1]);`}
                    }
                    acc[${NM}u * r + ${mi}u] += s * ${dot4 ? `(ldexp(1.0, i32(byteAt(si, ${M}S[si / 4u])) - 128) * dx)` : `e8(byteAt(si, ${M}S[si / 4u]))`};
                }`).join('\n')}
            }
        }
    }
${reduceNV(sg, NM * R, WG)}
    if (tid < ${R}u && c0 + tid < u.rows) {
${NM === 2 ? `        var g = red[2u * tid];
        var v = red[2u * tid + 1u];
        if (u.lim > 0.0) {
            g = min(g, u.lim);
            v = clamp(v, -u.lim, u.lim);
        }
        out[pair * u.rows + c0 + tid] = g / (1.0 + exp(-g)) * v;`
     : '        out[pair * u.rows + c0 + tid] = red[tid];'}
    }
}
`;
});

// --- moe_combine ---
// x[t, c] += sum over slots k (in order) of selw[t*K + k] * y[(t*K + k)*H + c].
// bindings: y, selw, x, u{T, K, H, rowLen}    dispatch: ceil(T*H/256) (2-D)
export const moeCombineSrc = () => memoSrc('moe_combine', () => /* wgsl */ `
struct U { T: u32, K: u32, H: u32, rowLen: u32 }
@group(0) @binding(0) var<storage, read>       y:    array<f32>;
@group(0) @binding(1) var<storage, read>       selw: array<f32>;
@group(0) @binding(2) var<storage, read_write> x:    array<f32>;
@group(0) @binding(3) var<uniform>             u:    U;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * u.rowLen + gid.x;
    if (gid.x >= u.rowLen || i >= u.T * u.H) { return; }
    let t = i / u.H;
    let c = i % u.H;
    var acc = 0.0;
    for (var k = 0u; k < u.K; k++) { acc += selw[t * u.K + k] * y[(t * u.K + k) * u.H + c]; }
    x[i] += acc;
}
`);

const checkFp4 = (name, K) => {
    if (K % 32) throw new Error(`${name}: K ${K} is not a multiple of 32`);
};

// Per-device scratch by name and size: the integer build's quantized
// activations, the down projection's per-slot rows.
const scratchMemo = new WeakMap();
function scratch(device, name, bytes) {
    let m = scratchMemo.get(device);
    if (!m) { m = new Map(); scratchMemo.set(device, m); }
    let s = m.get(name);
    if (!s || s.size < bytes) {
        // Not destroyed: a dispatch already encoded (not yet submitted) may
        // still read the smaller one.
        s = makeStorage(device, Math.max(16, bytes));
        m.set(name, s);
    }
    return s;
}

const gcd = (a, b) => (b ? gcd(b, a % b) : a);
const bufSlice = (buffer, offset, size) => ({ __slice: true, buffer, offset, size });

function moeMv(device, pass, x, mats, sel, out, T, K, Kin, rows, div, lim, opts, name) {
    checkFp4(name, Kin);
    const sg = opts?.sg ?? dsCaps(device).sg;
    const dot4 = opts?.dot4 ?? false;
    const cfg = opts?.cfg ?? MOE_CFG[mats.length === 2 ? 'gus' : 'down'];
    // Dawn/Vulkan caps maxStorageBufferBindingSize at 2 GiB - 4 even when
    // maxBufferSize is 4 GiB+. DeepSeek-V4.1's 384 MXFP4 experts take 2.11 GiB
    // per slice, so tables past maxBind bind as two expert-aligned half-ranges
    // [0, offBytes) and [offBytes, size) on the same GPUBuffer.
    const maxBind = opts?.maxBind ?? device.limits?.maxStorageBufferBindingSize ?? Infinity;
    const expBytes = rows * (Kin / 2);
    const split = mats.some((m) => (m.size ?? 0) > maxBind);
    let eSplit = 0, offBytes = 0;
    if (split) {
        const align = Math.max(256, device.limits?.minStorageBufferOffsetAlignment ?? 256);
        const step = align / gcd(expBytes, align);
        eSplit = Math.floor((maxBind / expBytes) / step) * step;
        offBytes = eSplit * expBytes;
        if (!(eSplit > 0) || mats.some((m) => m.size - offBytes > maxBind)) {
            throw new Error(`${name}: expert table (${mats[0].size} B) exceeds two storage bindings (maxBind=${maxBind})`);
        }
    }
    const u = u32s(T, K, Kin, rows, div, f32bits(lim), eSplit);
    const m0 = split ? bufSlice(mats[0], 0, offBytes) : mats[0];
    const m0Hi = split ? bufSlice(mats[0], offBytes, mats[0].size - offBytes) : null;
    const m1 = mats.length === 2 ? (split ? bufSlice(mats[1], 0, offBytes) : mats[1]) : null;
    const m1Hi = mats.length === 2 && split ? bufSlice(mats[1], offBytes, mats[1].size - offBytes) : null;
    const tabs = mats.length === 2
        ? [m0, mxfp4Of(mats[0]).scales, m1, mxfp4Of(mats[1]).scales]
        : [m0, mxfp4Of(mats[0]).scales, null, null];
    const inRows = T * K / div;
    let bufs;
    if (dot4) {
        const q = scratch(device, `${name}:q`, inRows * Kin), d = scratch(device, `${name}:d`, inRows * Kin / 8);
        quantX32(device, pass, x, q, d, inRows, Kin);
        bufs = [q, ...tabs, sel, out, u, null, d];
    } else {
        bufs = [x, ...tabs, sel, out, u];
    }
    if (split) {
        while (bufs.length < 10) bufs.push(null);
        bufs.push(m0Hi, ...(mats.length === 2 ? [m1Hi] : []));
    }
    dispatchU(device, pass, moeMvFp4Src(sg, dot4, mats.length, cfg, split), bufs, Math.ceil(rows / cfg.R), T * K, 1,
             pass.prof && `${name} ${Kin}→${rows}×${K}`);
}

// h[(t*K+k)*inter + c]: gate and up of the K experts sel picked per row,
// with the clamped SwiGLU. opts { sg, dot4, cfg } forces a build.
export function moeGusFp4(device, pass, x, gate, up, sel, h, T, K, H, inter, lim, opts) {
    moeMv(device, pass, x, [gate, up], sel, h, T, K, H, inter, K, lim, opts, 'moe_gus_fp4');
}

// x[t] += sum over slots of selw[t*K+k] * (h[t*K+k] . down_e): the per-slot
// products into scratch, then moe_combine.
export function moeDncFp4(device, pass, h, down, sel, selw, x, T, K, inter, H, opts) {
    const y = scratch(device, 'moe_dnc_fp4:y', T * K * H * 4);
    moeMv(device, pass, h, [down], sel, y, T, K, inter, H, 1, 0, opts, 'moe_dnc_fp4');
    const { wgX, wgY, rowLen } = grid(T * H);
    dispatchU(device, pass, moeCombineSrc(), [y, selw, x, u32s(T, K, H, rowLen)], wgX, wgY, 1, 'moe_combine');
}

// --- dispatch ---
// Every kernel here has one uniform block, and most carry a value that moves
// every token (T_past, a row count). Through kernels.js's content-cached
// uniform() each new value was a new buffer and a new bind group, every
// token: about half a millisecond of CPU per block, during which the
// keep-warm rounds cannot be refilled and the GPU idles (keepwarm.js). So
// the values go in a slot of kernels.js's dynamic-uniform ring, bound by
// dynamic offset: a kernel's bind group is the same on every token.
//
// A dynamic offset needs an explicit layout. It is read off the shader's
// own declarations, once per shader: storage read, storage read_write, and
// the uniform block. Unlike an 'auto' layout it keeps a binding a build
// declares but does not use, so such a binding gets a placeholder.

const BINDING_RE = /@binding\((\d+)\)\s*var(<[^>]*>)?/g;
const pipelinesU = new WeakMap();      // device -> Map(code -> pipeline)
function pipelineU(device, code) {
    let m = pipelinesU.get(device);
    if (!m) { m = new Map(); pipelinesU.set(device, m); }
    let p = m.get(code);
    if (p) return p;
    const entries = [...code.matchAll(BINDING_RE)].map(([, n, kind = '']) => ({
        binding: Number(n),
        visibility: 0x4,               // GPUShaderStage.COMPUTE
        buffer: kind.includes('uniform') ? { type: 'uniform', hasDynamicOffset: true }
            : { type: kind.includes('read_write') ? 'storage' : 'read-only-storage' },
    }));
    const layout = device.createPipelineLayout({ bindGroupLayouts: [device.createBindGroupLayout({ entries })] });
    p = device.createComputePipeline({ layout, compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
    p.declared = entries.map((e) => e.binding);
    m.set(code, p);
    return p;
}

// A placeholder for binding `i`: one per index, so two placeholders in one
// dispatch never alias a writable binding.
const placeholders = new WeakMap();
function placeholder(device, i) {
    let a = placeholders.get(device);
    if (!a) { a = []; placeholders.set(device, a); }
    return (a[i] ??= makeStorage(device, 16));
}

// Run `code` over `entries`, one per binding index: a buffer, a range of one
// ({ __slice, buffer, offset, size }), null for an index the shader does not
// declare, and at the uniform's index its values (u32s(...)).
const groupsU = new WeakMap();         // pipeline -> Map(entries key -> bind group)
function dispatchU(device, pass, code, entries, x, y, z, name) {
    const p = pipelineU(device, code);
    let offset = 0;
    const res = entries.map((e) => {
        if (!(e instanceof Uint32Array)) return e;
        const u = dynUniform(device, pass, e);
        offset = u.offset;
        return bufSlice(u.buf, 0, u.size);
    });
    for (const i of p.declared) res[i] ??= placeholder(device, i);
    let m = groupsU.get(p);
    if (!m) { m = new Map(); groupsU.set(p, m); }
    const key = res.map(keyOfEntry).join(',');
    let bg = m.get(key);
    if (!bg) {
        bg = device.createBindGroup({
            layout: p.getBindGroupLayout(0),
            entries: res.flatMap((b, i) => (b ? [{ binding: i, resource: resOfEntry(b) }] : [])),
        });
        if (m.size > 256) m.clear();
        m.set(key, bg);
    }
    dispatch(pass, p, bg, x, y, z, name, [offset]);
}
const keyOfEntry = (b) => (!b ? '-' : b.__slice ? `${idOfBuf(b.buffer)}@${b.offset}:${b.size}` : String(idOfBuf(b)));
const resOfEntry = (b) => (b.__slice ? { buffer: b.buffer, offset: b.offset, size: b.size } : { buffer: b });
let nextBufId = 1;
const bufIds = new WeakMap();
function idOfBuf(b) {
    let i = bufIds.get(b);
    if (i === undefined) { i = nextBufId++; bufIds.set(b, i); }
    return i;
}

// --- moe_route_sqsp ---
// DeepSeek V4's router: per row of logits,
//
//   s_i = sqrt(softplus(l_i))                      (torch softplus: x past 20 is x)
//   sel = the K largest s_i + bias_i, by (value desc, index asc)
//   selw[k] = s_sel[k] / (sum over the K picked of s + 1e-20) * scale
//
// The bias only chooses. Ranking is moe_route's order-total u32 keys (a NaN
// below every number, 0 reserved for picked).
// bindings: logits, bias, sel, selw, u{T, nExp, K, stride, scale}    dispatch: T
const ROUTE_WG = 256;
export const moeRouteSqspSrc = () => memoSrc('moe_route_sqsp', () => /* wgsl */ `
struct U { T: u32, nExp: u32, K: u32, stride: u32, scale: f32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read>       logits: array<f32>;
@group(0) @binding(1) var<storage, read>       bias:   array<f32>;
@group(0) @binding(2) var<storage, read_write> sel:    array<u32>;
@group(0) @binding(3) var<storage, read_write> selw:   array<f32>;
@group(0) @binding(4) var<uniform>             u:      U;

var<workgroup> keys: array<u32, 1024u>;
var<workgroup> rv: array<u32, ${ROUTE_WG}u>;
var<workgroup> ri: array<u32, ${ROUTE_WG}u>;

fn keyOf(v: f32) -> u32 {
    var b = bitcast<u32>(select(v, 0.0, v == 0.0));
    if ((b & 0x7f800000u) == 0x7f800000u && (b & 0x007fffffu) != 0u) { return 1u; }
    return select(~b, b | 0x80000000u, (b & 0x80000000u) == 0u);
}

// log1p(exp(x)) without losing the small values: a series below 1e-3.
fn softplus(x: f32) -> f32 {
    if (x > 20.0) { return x; }
    let y = exp(x);
    if (y < 1e-3) { return y * (1.0 - y * (0.5 - y / 3.0)); }
    return log(1.0 + y);
}
fn score(i: u32, base: u32) -> f32 { return sqrt(softplus(logits[base + i])); }

@compute @workgroup_size(${ROUTE_WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
    let base = row * u.stride;
    let t = lid.x;
    for (var i = t; i < u.nExp; i += ${ROUTE_WG}u) { keys[i] = keyOf(score(i, base) + bias[i]); }
    workgroupBarrier();
    for (var k = 0u; k < u.K; k++) {
        var bestK = 0u;
        var bestI = 0xffffffffu;
        for (var i = t; i < u.nExp; i += ${ROUTE_WG}u) {
            let kk = keys[i];
            if (kk > 0u && (kk > bestK || (kk == bestK && i < bestI))) { bestK = kk; bestI = i; }
        }
        rv[t] = bestK;
        ri[t] = bestI;
        workgroupBarrier();
        for (var s = ${ROUTE_WG / 2}u; s > 0u; s >>= 1u) {
            if (t < s) {
                let ov = rv[t + s];
                let oi = ri[t + s];
                if (ov > rv[t] || (ov == rv[t] && oi < ri[t])) { rv[t] = ov; ri[t] = oi; }
            }
            workgroupBarrier();
        }
        if (t == 0u) {
            sel[row * u.K + k] = ri[0];
            keys[ri[0]] = 0u;
        }
        workgroupBarrier();
    }
    if (t == 0u) {
        var sum = 0.0;
        for (var k = 0u; k < u.K; k++) { sum += score(sel[row * u.K + k], base); }
        for (var k = 0u; k < u.K; k++) {
            selw[row * u.K + k] = score(sel[row * u.K + k], base) / (sum + 1e-20) * u.scale;
        }
    }
}
`);

export function moeRouteSqsp(device, pass, logits, bias, sel, selw, T, nExp, K, stride, scale) {
    if (nExp > 1024) throw new Error(`moe_route_sqsp: ${nExp} experts exceed 1024`);
    dispatchU(device, pass, moeRouteSqspSrc(), [logits, bias, sel, selw, u32s(T, nExp, K, stride, f32bits(scale))], T, 1, 1,
             pass.prof && `moe_route_sqsp ${nExp}→${K}`);
}

// --- swiglu_clamp ---
// The shared expert's activation: out = silu(min(g, lim)) * clamp(u, -lim, lim).
// bindings: g, up, out, u{N, lim}     dispatch: ceil(N/256) (2-D past 65535)
export const swigluClampSrc = () => memoSrc('swiglu_clamp', () => /* wgsl */ `
struct U { N: u32, lim: f32, rowLen: u32, _a: u32 }
@group(0) @binding(0) var<storage, read>       g:   array<f32>;
@group(0) @binding(1) var<storage, read>       up:  array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform>             u:   U;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * u.rowLen + gid.x;
    if (gid.x >= u.rowLen || i >= u.N) { return; }
    var a = g[i];
    var b = up[i];
    if (u.lim > 0.0) {
        a = min(a, u.lim);
        b = clamp(b, -u.lim, u.lim);
    }
    out[i] = a / (1.0 + exp(-a)) * b;
}
`);

const grid = (n) => {
    const groups = Math.ceil(n / 256);
    const wgX = Math.min(groups, 4096);
    return { wgX, wgY: Math.ceil(groups / wgX), rowLen: wgX * 256 };
};

export function swigluClamp(device, pass, g, up, out, N, lim) {
    if (!N) return;
    const { wgX, wgY, rowLen } = grid(N);
    dispatchU(device, pass, swigluClampSrc(), [g, up, out, u32s(N, f32bits(lim), rowLen)], wgX, wgY, 1, 'swiglu_clamp');
}

// --- hc_pre ---
// The input side of a sub-block, for each token (kernel.py hc_split_sinkhorn
// with the collapse before it):
//
//   v[d] = sum over s (in order) of mixPrev[t*24 + s] * x[t, s, d]      the collapse, with
//          the PREVIOUS sub-block's pre (docs/deepseek-v41.md)
//   h[d] = v[d] * rsqrt(mean(v^2) + eps) * w[d]
//   and, unless mixes are off (the final norm), this sub-block's mixes:
//   m    = (fn[24, 4D] . flat(x)) * rsqrt(mean(flat(x)^2) + eps)
//   pre  = sigmoid(m[0:4] * sc0 + base[0:4]) + hcEps
//   post = 2 * sigmoid(m[4:8] * sc1 + base[4:8])
//   C    = m[8:24] * sc2 + base[8:24] as [4][4] (row r = input stream, col s = output),
//          softmax over s, + hcEps, column-normalized, then iters-1 times
//          row- then column-normalized (each sum + hcEps)
//   mix[t*24 ..] = pre[4] post[4] C[16]
//
// Two dispatches, so a single token is spread over the GPU (llama.cpp does
// the projection as a matmul and the rest in dsv4_hc_pre / dsv4_hc_comb):
//   hc_pre_part  one workgroup per (64 values of d, token): v for its d, and
//                the 26 partial sums (24 dots, flat sum of squares, v's)
//   hc_pre_fin   one workgroup per token: the partials summed in slice
//                order, Sinkhorn on one thread, then h.
// The slices depend only on D, so a token's bits do not depend on T.
const HCP_D = 64;
export const hcPrePartSrc = (sg, mixes) => memoSrc(`hc_pre_part:${sg}:${mixes}`, () => {
    const NV = mixes ? 26 : 1;
    return /* wgsl */ `
${sgEnable(sg)}struct U { T: u32, D: u32, nb: u32, _a: u32 }
@group(0) @binding(0) var<storage, read>       x:       array<f32>;
@group(0) @binding(1) var<storage, read>       mixPrev: array<f32>;
@group(0) @binding(2) var<storage, read>       fn_:     array<f32>;
@group(0) @binding(3) var<storage, read_write> v:       array<f32>;
@group(0) @binding(4) var<storage, read_write> parts:   array<f32>;
@group(0) @binding(5) var<uniform>             u:       U;

var<workgroup> part: array<f32, ${partSize(sg, NV, 256)}u>;
var<workgroup> red: array<f32, ${NV}u>;
var<workgroup> xs: array<f32, 256u>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${sgBuiltins(sg)}) {
    let tid = lid.x;
    let b = wg.x;
    let t = wg.y;
    let s = tid / ${HCP_D}u;                 // stream
    let d = b * ${HCP_D}u + tid % ${HCP_D}u;
    let live = d < u.D;
    let xv = select(0.0, x[(t * 4u + s) * u.D + min(d, u.D - 1u)], live);
    xs[tid] = xv;
    var acc: array<f32, ${NV}>;
${mixes ? `    if (live) {
        let f = s * u.D + d;
        for (var j = 0u; j < 24u; j++) { acc[j] = fn_[j * 4u * u.D + f] * xv; }
        acc[24] = xv * xv;
    }` : ''}
    workgroupBarrier();
    if (tid < ${HCP_D}u && live) {
        let m = t * 24u;
        var vv = mixPrev[m] * xs[tid];
        vv += mixPrev[m + 1u] * xs[${HCP_D}u + tid];
        vv += mixPrev[m + 2u] * xs[${2 * HCP_D}u + tid];
        vv += mixPrev[m + 3u] * xs[${3 * HCP_D}u + tid];
        v[t * u.D + d] = vv;
        acc[${NV - 1}] = vv * vv;
    }
${reduceNV(sg, NV, 256)}
    if (tid < ${NV}u) { parts[(t * u.nb + b) * ${NV}u + tid] = red[tid]; }
}
`;
});

export const hcPreFinSrc = (mixes) => memoSrc(`hc_pre_fin:${mixes}`, () => {
    const NV = mixes ? 26 : 1;
    return /* wgsl */ `
struct U { T: u32, D: u32, nb: u32, iters: u32, eps: f32, hcEps: f32, _a: u32, _b: u32 }
@group(0) @binding(0) var<storage, read>       parts: array<f32>;
@group(0) @binding(1) var<storage, read>       v:     array<f32>;
@group(0) @binding(2) var<storage, read>       w:     array<f32>;
@group(0) @binding(3) var<storage, read_write> h:     array<f32>;
${mixes ? `@group(0) @binding(4) var<storage, read>       base:  array<f32>;
@group(0) @binding(5) var<storage, read>       sc:    array<f32>;
@group(0) @binding(6) var<storage, read_write> mix:   array<f32>;` : ''}
@group(0) @binding(7) var<uniform>             u:     U;

var<workgroup> tot: array<f32, ${NV}u>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let t = wg.x;
    // In slice order, but with eight loads in flight before their adds:
    // each add waiting on its own load was most of this kernel's time.
    if (tid < ${NV}u) {
        var a = 0.0;
        var b = 0u;
        for (; b + 8u <= u.nb; b += 8u) {
            let base = (t * u.nb + b) * ${NV}u + tid;
            let p0 = parts[base];
            let p1 = parts[base + ${NV}u];
            let p2 = parts[base + ${2 * NV}u];
            let p3 = parts[base + ${3 * NV}u];
            let p4 = parts[base + ${4 * NV}u];
            let p5 = parts[base + ${5 * NV}u];
            let p6 = parts[base + ${6 * NV}u];
            let p7 = parts[base + ${7 * NV}u];
            a += p0; a += p1; a += p2; a += p3; a += p4; a += p5; a += p6; a += p7;
        }
        for (; b < u.nb; b++) { a += parts[(t * u.nb + b) * ${NV}u + tid]; }
        tot[tid] = a;
    }
    workgroupBarrier();
${mixes ? `    if (tid == 0u) {
        let rs = inverseSqrt(tot[24] / f32(4u * u.D) + u.eps);
        let o = t * 24u;
        for (var i = 0u; i < 4u; i++) {
            mix[o + i] = 1.0 / (1.0 + exp(-(tot[i] * rs * sc[0] + base[i]))) + u.hcEps;
            mix[o + 4u + i] = 2.0 / (1.0 + exp(-(tot[4u + i] * rs * sc[1] + base[4u + i])));
        }
        var c: array<f32, 16>;
        for (var r = 0u; r < 4u; r++) {
            var mx = -3.4e38;
            for (var s = 0u; s < 4u; s++) {
                c[r * 4u + s] = tot[8u + r * 4u + s] * rs * sc[2] + base[8u + r * 4u + s];
                mx = max(mx, c[r * 4u + s]);
            }
            var sum = 0.0;
            for (var s = 0u; s < 4u; s++) { c[r * 4u + s] = exp(c[r * 4u + s] - mx); sum += c[r * 4u + s]; }
            for (var s = 0u; s < 4u; s++) { c[r * 4u + s] = c[r * 4u + s] / sum + u.hcEps; }
        }
        for (var it = 0u; it < u.iters; it++) {
            if (it > 0u) {
                for (var r = 0u; r < 4u; r++) {
                    let sum = c[r * 4u] + c[r * 4u + 1u] + c[r * 4u + 2u] + c[r * 4u + 3u] + u.hcEps;
                    for (var s = 0u; s < 4u; s++) { c[r * 4u + s] /= sum; }
                }
            }
            for (var s = 0u; s < 4u; s++) {
                let sum = c[s] + c[4u + s] + c[8u + s] + c[12u + s] + u.hcEps;
                for (var r = 0u; r < 4u; r++) { c[r * 4u + s] /= sum; }
            }
        }
        for (var i = 0u; i < 16u; i++) { mix[o + 8u + i] = c[i]; }
    }` : ''}
    let rv = inverseSqrt(tot[${NV - 1}] / f32(u.D) + u.eps);
    for (var d = tid; d < u.D; d += 256u) { h[t * u.D + d] = v[t * u.D + d] * rv * w[d]; }
}
`;
});

// h [T, D] = RMSNorm of the streams x [T, 4, D] collapsed by the pre of
// mixPrev's rows, and, with `hc` = { fn, base, scale, mix, iters, hcEps },
// this sub-block's mix rows into hc.mix. Without `hc`, the final norm.
// opts.v: keep the collapse before its norm ([T, D]) in this buffer (the
// DSpark confidence head reads it).
export function hcPre(device, pass, x, mixPrev, w, h, T, D, eps, hc = null, opts) {
    if (!T) return;
    const sg = opts?.sg ?? dsCaps(device).sg;
    const mixes = Boolean(hc);
    const nb = Math.ceil(D / HCP_D);
    const NV = mixes ? 26 : 1;
    const v = opts?.v ?? scratch(device, 'hc_pre:v', T * D * 4), parts = scratch(device, 'hc_pre:parts', T * nb * NV * 4);
    dispatchU(device, pass, hcPrePartSrc(sg, mixes), [x, mixPrev, mixes ? hc.fn : null, v, parts, u32s(T, D, nb)],
              nb, T, 1, 'hc_pre_part');
    const u = u32s(T, D, nb, hc?.iters ?? 0, f32bits(eps), f32bits(hc?.hcEps ?? 0));
    dispatchU(device, pass, hcPreFinSrc(mixes), [parts, v, w, h, ...(mixes ? [hc.base, hc.scale, hc.mix] : [null, null, null]), u],
              T, 1, 1, 'hc_pre_fin');
}

// --- hc_post ---
// A sub-block's output fanned back into the streams, in place:
//
//   x[t, s, d] = post[s] * o[t, d] + sum over r (in order) of comb[r][s] * x[t, r, d]
//
// (dsv4_hc_post). One thread per (t, d) reads the four streams before
// writing any.
// bindings: x, o, mix, u{T, D, rowLen}    dispatch: ceil(T*D/256) (2-D)
export const hcPostSrc = () => memoSrc('hc_post', () => /* wgsl */ `
struct U { T: u32, D: u32, rowLen: u32, _a: u32 }
@group(0) @binding(0) var<storage, read_write> x:   array<f32>;
@group(0) @binding(1) var<storage, read>       o:   array<f32>;
@group(0) @binding(2) var<storage, read>       mix: array<f32>;
@group(0) @binding(3) var<uniform>             u:   U;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * u.rowLen + gid.x;
    if (gid.x >= u.rowLen || i >= u.T * u.D) { return; }
    let t = i / u.D;
    let d = i % u.D;
    let m = t * 24u;
    let b = t * 4u * u.D + d;
    let r0 = x[b];
    let r1 = x[b + u.D];
    let r2 = x[b + 2u * u.D];
    let r3 = x[b + 3u * u.D];
    let ov = o[i];
    for (var s = 0u; s < 4u; s++) {
        var acc = mix[m + 8u + s] * r0;
        acc += mix[m + 12u + s] * r1;
        acc += mix[m + 16u + s] * r2;
        acc += mix[m + 20u + s] * r3;
        x[b + s * u.D] = mix[m + 4u + s] * ov + acc;
    }
}
`);

export function hcPost(device, pass, x, o, mix, T, D) {
    if (!T) return;
    const { wgX, wgY, rowLen } = grid(T * D);
    dispatchU(device, pass, hcPostSrc(), [x, o, mix, u32s(T, D, rowLen)], wgX, wgY, 1, 'hc_post');
}

// --- rope_pairs ---
// RoPE on adjacent pairs (2i, 2i+1) of the last `rd` values of each head,
// for rows t at position posBase + t * posStep (compressed rows sit at
// j * ratio), optionally inverted (the attention output is rotated back).
// The angles come from a table built on the CPU in f64 and rounded once,
// like tools/dsv41_ref.py rope_freqs; YaRN when `yarn` is given.
// bindings: buf, table, u{T, nHeads, D, rd, rowStride, posBase, posStep, inverse}
// dispatch: ceil(rd/2 / 64), T, nHeads
export const ropePairsSrc = () => memoSrc('rope_pairs', () => /* wgsl */ `
struct U { T: u32, nHeads: u32, D: u32, rd: u32, rowStride: u32, posBase: u32, posStep: u32, inverse: u32 }
@group(0) @binding(0) var<storage, read_write> buf: array<f32>;
@group(0) @binding(1) var<storage, read>       tbl: array<vec2<f32>>;
@group(0) @binding(2) var<uniform>             u:   U;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let half = u.rd / 2u;
    if (i >= half || gid.y >= u.T) { return; }
    let pos = u.posBase + gid.y * u.posStep;
    let cs = tbl[pos * half + i];
    let s = select(cs.y, -cs.y, u.inverse != 0u);
    let at = gid.y * u.rowStride + gid.z * u.D + (u.D - u.rd) + 2u * i;
    let a = buf[at];
    let b = buf[at + 1u];
    buf[at] = a * cs.x - b * s;
    buf[at + 1u] = a * s + b * cs.x;
}
`);

// [pos][rd/2] (cos, sin), grown by doubling. yarn: { factor, orig, betaFast, betaSlow }.
const ropeTables = new WeakMap();
export function ropePairsTable(device, rd, theta, needPos, yarn = null) {
    let m = ropeTables.get(device);
    if (!m) { m = new Map(); ropeTables.set(device, m); }
    const key = `${rd}:${theta}:${yarn ? `${yarn.factor}:${yarn.orig}:${yarn.betaFast}:${yarn.betaSlow}` : ''}`;
    const hit = m.get(key);
    if (hit && hit.cap >= needPos) return hit.buf;
    const cap = Math.max(needPos, hit ? hit.cap * 2 : 256);
    const half = rd / 2;
    const freqs = Array.from({ length: half }, (_, i) => 1 / theta ** ((2 * i) / rd));
    if (yarn) {
        const corrected = (rot) => (rd * Math.log(yarn.orig / (rot * 2 * Math.PI))) / (2 * Math.log(theta));
        const low = Math.max(Math.floor(corrected(yarn.betaFast)), 0);
        const high = Math.min(Math.ceil(corrected(yarn.betaSlow)), rd - 1);
        for (let i = 0; i < half; i++) {
            const smooth = 1 - Math.min(1, Math.max(0, (i - low) / Math.max(high - low, 1e-3)));
            freqs[i] = (freqs[i] / yarn.factor) * (1 - smooth) + freqs[i] * smooth;
        }
    }
    const data = new Float32Array(cap * half * 2);
    for (let pos = 0; pos < cap; pos++) {
        for (let i = 0; i < half; i++) {
            const ang = Math.fround(pos * freqs[i]);
            data[(pos * half + i) * 2] = Math.cos(ang);
            data[(pos * half + i) * 2 + 1] = Math.sin(ang);
        }
    }
    const buf = uploadF32(device, data);
    // The smaller table is not destroyed: a dispatch already encoded (not yet
    // submitted) may still read it. It is collected once unreferenced.
    m.set(key, { cap, buf });
    return buf;
}

export function ropePairs(device, pass, buf, T, nHeads, D, rd, rowStride, posBase, posStep, table, inverse = false) {
    if (!T || !nHeads) return;
    const u = u32s(T, nHeads, D, rd, rowStride, posBase, posStep, inverse ? 1 : 0);
    dispatchU(device, pass, ropePairsSrc(), [buf, table, u], Math.ceil(rd / 2 / 64), T, nHeads, 'rope_pairs');
}

// --- comp_pool ---
// The ratio > 1 compressor: each group of `r` consecutive rows pooled per
// channel by a softmax over its gate values,
//
//   out[j, c] = sum over i < r (in order) of kv[j*r + i, c] * softmax_i(g[j*r + i, c])
//
// (the RMSNorm after it is rmsnorm()). Rows come from wherever the caller
// staged them: kv and g are [n*r, HD].
// bindings: kv, g, out, u{n, HD, r, rowLen}    dispatch: ceil(n*HD/256) (2-D)
export const compPoolSrc = () => memoSrc('comp_pool', () => /* wgsl */ `
struct U { n: u32, HD: u32, r: u32, rowLen: u32 }
@group(0) @binding(0) var<storage, read>       kv:  array<f32>;
@group(0) @binding(1) var<storage, read>       g:   array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform>             u:   U;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * u.rowLen + gid.x;
    if (gid.x >= u.rowLen || i >= u.n * u.HD) { return; }
    let j = i / u.HD;
    let c = i % u.HD;
    let b = j * u.r * u.HD + c;
    var mx = -3.4e38;
    for (var k = 0u; k < u.r; k++) { mx = max(mx, g[b + k * u.HD]); }
    var sum = 0.0;
    for (var k = 0u; k < u.r; k++) { sum += exp(g[b + k * u.HD] - mx); }
    var acc = 0.0;
    for (var k = 0u; k < u.r; k++) { acc += kv[b + k * u.HD] * (exp(g[b + k * u.HD] - mx) / sum); }
    out[i] = acc;
}
`);

export function compPool(device, pass, kv, g, out, n, HD, r) {
    if (!n) return;
    const { wgX, wgY, rowLen } = grid(n * HD);
    dispatchU(device, pass, compPoolSrc(), [kv, g, out, u32s(n, HD, r, rowLen)], wgX, wgY, 1, 'comp_pool');
}

// --- engram_gate ---
// The Engram injection into each stream (engram.py):
//
//   key_s = kv[t, s*D : (s+1)*D], value = kv[t, 4D : 5D]
//   dot   = sum_d x_s * (qw_s * kw_s) * key_s * rsqrt(mean x_s^2 + eps) * rsqrt(mean key_s^2 + eps) / sqrt(D)
//   x_s  += sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6))) * value
//
// One workgroup per (token, stream).
// bindings: x, kv, qw, kw, u{T, D, eps}    dispatch: 4, T
const ENG_WG = 256;
export const engramGateSrc = (sg) => memoSrc(`engram_gate:${sg}`, () => /* wgsl */ `
${sgEnable(sg)}struct U { T: u32, D: u32, eps: f32, _a: u32 }
@group(0) @binding(0) var<storage, read_write> x:  array<f32>;
@group(0) @binding(1) var<storage, read>       kv: array<f32>;
@group(0) @binding(2) var<storage, read>       qw: array<f32>;
@group(0) @binding(3) var<storage, read>       kw: array<f32>;
@group(0) @binding(4) var<uniform>             u:  U;

var<workgroup> part: array<f32, ${partSize(sg, 3, ENG_WG)}u>;
var<workgroup> red: array<f32, 3u>;

@compute @workgroup_size(${ENG_WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>${sgBuiltins(sg)}) {
    let tid = lid.x;
    let s = wg.x;
    let t = wg.y;
    let xb = (t * 4u + s) * u.D;
    let kb = t * 5u * u.D + s * u.D;
    var acc: array<f32, 3>;
    for (var d = tid; d < u.D; d += ${ENG_WG}u) {
        let xv = x[xb + d];
        let kv_ = kv[kb + d];
        acc[0] += xv * xv;
        acc[1] += kv_ * kv_;
        acc[2] += xv * (qw[s * u.D + d] * kw[s * u.D + d]) * kv_;
    }
${reduceNV(sg, 3, ENG_WG)}
    let rstd = inverseSqrt(red[0] / f32(u.D) + u.eps) * inverseSqrt(red[1] / f32(u.D) + u.eps);
    let dt = red[2] * rstd * inverseSqrt(f32(u.D));
    let gate = 1.0 / (1.0 + exp(-(select(1.0, -1.0, dt < 0.0) * sqrt(max(abs(dt), 1e-6)))));
    let vb = t * 5u * u.D + 4u * u.D;
    for (var d = tid; d < u.D; d += ${ENG_WG}u) { x[xb + d] += gate * kv[vb + d]; }
}
`);

export function engramGate(device, pass, x, kv, qw, kw, T, D, eps, opts) {
    const { sg } = pick(device, opts);
    dispatchU(device, pass, engramGateSrc(sg), [x, kv, qw, kw, u32s(T, D, f32bits(eps))], 4, T, 1, 'engram_gate');
}

// --- store_rows ---
// Rows into a KV store: dst row (base + i) % mod = src row (src0 + i), as f32
// or f16 (the store's type: isF16). The window is a ring (mod = its slots); a
// compressed store appends (mod = capacity).
// bindings: src, dst, u{n, D, base, mod, src0}    dispatch: ceil(D/2 / 64), n
export const storeRowsSrc = (f16) => memoSrc(`store_rows:${f16}`, () => /* wgsl */ `
${f16 ? 'enable f16;\n' : ''}struct U { n: u32, D: u32, base: u32, slots: u32, src0: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read>       src: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<${f16 ? 'vec2<f16>' : 'vec2<f32>'}>;
@group(0) @binding(2) var<uniform>             u:   U;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = u.D / 2u;
    if (gid.x >= h || gid.y >= u.n) { return; }
    let row = (u.base + gid.y) % u.slots;
    dst[row * h + gid.x] = ${f16 ? 'vec2<f16>' : 'vec2<f32>'}(src[(u.src0 + gid.y) * h + gid.x]);
}
`);

export function storeRows(device, pass, src, dst, n, D, base, mod, src0 = 0, name = 'store_rows') {
    if (!n) return;
    dispatchU(device, pass, storeRowsSrc(isF16(dst)), [src, dst, u32s(n, D, base, mod, src0)],
              Math.ceil(D / 2 / 64), n, 1, name);
}

// --- grouped_gemv ---
// The grouped O-LoRA projection: X [M, G*Kg] (a row is G groups of Kg),
// W [G*Rg, Kg] (q8 or f32), Y [M, G*Rg] with
//
//   Y[m, n] = X[m, g*Kg : (g+1)*Kg] . W[n],  g = n / Rg
//
// The q8 GEMV's lane layout (matmulGemvRowsQ8Src): LANES threads per
// column, one quantization group's words per lane pass, up to GG_ROWS rows of
// X per dispatch sharing each weight word. Larger M is cut into dispatches of
// GG_ROWS rows, each row computed the same way, so its bits do not depend
// on M.
// bindings: X, W, Y, u{M, Kg, N, Rg}, S (q8)    dispatch: ceil(N/COLS), 1
const GG_ROWS = 8;
export const groupedGemvSrc = (group, R = GG_ROWS) => memoSrc(`grouped_gemv:${group}:${R}`, () => {
    const q8 = group > 0;
    const LANES = q8 ? group / 4 : 32;
    const COLS = Math.max(1, Math.floor(256 / LANES));
    const WG = LANES * COLS;
    return /* wgsl */ `
struct U { M: u32, Kg: u32, N: u32, Rg: u32 }
@group(0) @binding(0) var<storage, read>       X: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       W: array<${q8 ? 'u32' : 'vec4<f32>'}>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform>             u: U;
${q8 ? '@group(0) @binding(4) var<storage, read> S: array<f32>;' : ''}

var<workgroup> red: array<f32, ${WG * R}u>;

@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let lane = tid % ${LANES}u;
    let col = wg.x * ${COLS}u + tid / ${LANES}u;
    let live = col < u.N;
    let K4 = u.Kg / 4u;
    let G = u.N / u.Rg;
    let xOff = (col / u.Rg) * K4;
    var acc: array<f32, ${R}>;
    if (live) {
${q8 ? `        let nGroup = (u.Kg + ${group}u - 1u) / ${group}u;
        for (var gi = 0u; gi < nGroup; gi++) {
            let idx = gi * ${LANES}u + lane;
            if (idx < K4) {
                let q = vec4<f32>(unpack4xI8(W[col * K4 + idx]));
                let sc = S[col * nGroup + gi];
                for (var m = 0u; m < ${R}u; m++) {
                    if (m < u.M) { acc[m] += sc * dot(X[m * G * K4 + xOff + idx], q); }
                }
            }
        }`
     : `        for (var idx = lane; idx < K4; idx += ${LANES}u) {
            let wv = W[col * K4 + idx];
            for (var m = 0u; m < ${R}u; m++) {
                if (m < u.M) { acc[m] += dot(X[m * G * K4 + xOff + idx], wv); }
            }
        }`}
    }
    for (var m = 0u; m < ${R}u; m++) { red[m * ${WG}u + tid] = acc[m]; }
    workgroupBarrier();
    for (var s = ${LANES}u / 2u; s > 0u; s >>= 1u) {
        if (lane < s) {
            for (var m = 0u; m < ${R}u; m++) { red[m * ${WG}u + tid] += red[m * ${WG}u + tid + s]; }
        }
        workgroupBarrier();
    }
    if (lane == 0u && live) {
        for (var m = 0u; m < ${R}u; m++) {
            if (m < u.M) { Y[m * u.N + col] = red[m * ${WG}u + tid]; }
        }
    }
}
`;
});


// Rows of X and Y are bound whole; a chunk of GG_ROWS rows is addressed by
// binding offsets, which must be 256-byte aligned: every row size here is
// (G*Kg and G*Rg floats are multiples of 64 for this model).
export function groupedGemv(device, pass, X, W, Y, M, G, Kg, Rg) {
    if (!M) return;
    const q8 = q8Of(W);
    if (Kg % 4 || (q8 && q8.group % 4)) throw new Error(`grouped_gemv: Kg ${Kg} must be a multiple of 4`);
    // Rows per dispatch: M itself up to 8, rounded up to 1, 2, 4 or 8, so a
    // decode row gets the plain GEMV (a row's arithmetic is the same at any R).
    const R = M >= GG_ROWS ? GG_ROWS : 2 ** Math.ceil(Math.log2(M));
    const src = groupedGemvSrc(q8 ? q8.group : 0, R);
    const LANES = q8 ? q8.group / 4 : 32;
    const COLS = Math.max(1, Math.floor(256 / LANES));
    const N = G * Rg;
    for (let m0 = 0; m0 < M; m0 += R) {
        const rows = Math.min(R, M - m0);
        const xo = m0 * G * Kg * 4, yo = m0 * N * 4;
        if (xo % 256 || yo % 256) throw new Error('grouped_gemv: row chunks must be 256-byte aligned');
        // The first chunk (all of decode) binds X and Y whole; later chunks
        // bind their rows' ranges.
        const xs = m0 === 0 ? X : bufSlice(X, xo, rows * G * Kg * 4);
        const ys = m0 === 0 ? Y : bufSlice(Y, yo, rows * N * 4);
        dispatchU(device, pass, src, [xs, W, ys, u32s(rows, Kg, N, Rg), ...(q8 ? [q8.scales] : [])],
                  Math.ceil(N / COLS), 1, 1, pass.prof && `grouped_gemv ${G}x${Kg}→${Rg}`);
    }
}

// --- index_scores ---
// The lightning indexer (DSA): for query t and compressed entry j,
//
//   score[t, j] = sum over heads h (in order) of relu(q[t, h] . k[j]) * w[t, h]
//
// -inf where j is not yet visible (j >= (T_past + t + 1) / ratio) or, with a
// candidate mask (layers after the candidate source), where block j / bs is
// not kept. Keys are f32 or f16 (the store's type).
//
// A thread per key with a sum per head in registers, the query's heads staged
// in workgroup memory and read as broadcasts. llama.cpp's lightning_indexer
// tiles keys x queries instead; measured here (RTX 3060, 32 heads x 128) this
// layout is 11x faster for one query (187 us over 64K keys, against 2 ms)
// and level with the tiled one from 8 to 256 queries, where both are bound
// by arithmetic. One kernel for every batch also keeps a query's scores the
// same bits alone or in a batch.
// bindings: q, w, keys, keep, scores, u{T, nh, N, stride, T_past, ratio, bs, masked}
// dispatch: ceil(N/256)
export const indexScoresSrc = (ID, NH, f16) => memoSrc(`index_scores:${ID}:${NH}:${f16}`, () => {
    const C4 = ID / 4;
    const KV = f16 ? 'vec4<f16>' : 'vec4<f32>';
    return /* wgsl */ `
${f16 ? 'enable f16;\n' : ''}struct U { T: u32, nh: u32, N: u32, stride: u32, T_past: u32, ratio: u32, bs: u32, masked: u32 }
@group(0) @binding(0) var<storage, read>       q:      array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       w:      array<f32>;
@group(0) @binding(2) var<storage, read>       keys:   array<${KV}>;
@group(0) @binding(3) var<storage, read>       keep:   array<u32>;
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;
@group(0) @binding(5) var<uniform>             u:      U;

// 32 heads x 128 is exactly WebGPU's default 16 KiB; w is read from storage.
var<workgroup> qs: array<vec4<f32>, ${NH * C4}u>;

// +inf as a runtime value (a constant expression may not be infinite).
fn posInf() -> f32 { var b = 0x7f800000u; return bitcast<f32>(b); }

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let j = wg.x * 256u + tid;
    let kj = min(j, u.N - 1u);
    for (var t = 0u; t < u.T; t++) {
        workgroupBarrier();
        for (var i = tid; i < ${NH * C4}u; i += 256u) { qs[i] = q[t * ${NH * C4}u + i]; }
        workgroupBarrier();
        var acc: array<f32, ${NH}>;
        for (var h = 0u; h < ${NH}u; h++) { acc[h] = 0.0; }
        for (var c = 0u; c < ${C4}u; c++) {
            let kv = vec4<f32>(keys[kj * ${C4}u + c]);
            for (var h = 0u; h < ${NH}u; h++) { acc[h] += dot(kv, qs[h * ${C4}u + c]); }
        }
        var sc = 0.0;
        for (var h = 0u; h < ${NH}u; h++) { sc += max(acc[h], 0.0) * w[t * ${NH}u + h]; }
        if (j < u.N) {
            let visible = j < (u.T_past + t + 1u) / u.ratio;
            var kept = true;
            if (u.masked != 0u) {
                let b = j / u.bs;
                let words = (u.N + u.bs * 32u - 1u) / (u.bs * 32u);
                kept = ((keep[t * words + b / 32u] >> (b % 32u)) & 1u) != 0u;
            }
            scores[t * u.stride + j] = select(-posInf(), sc, visible && kept);
        }
    }
}
`;
});

// scores [T, stride] for entries [0, N) of the store. keep: the candidate
// bitmask ([T, ceil(N/bs/32)] u32) or null.
export function indexScores(device, pass, q, w, keys, keep, scores, T, nh, ID, N, stride, T_past, ratio, bs) {
    if (!T || !N) return;
    if (ID % 4) throw new Error(`index_scores: head dim ${ID} is not a multiple of 4`);
    const u = u32s(T, nh, N, stride, T_past, ratio, bs || 1, keep ? 1 : 0);
    dispatchU(device, pass, indexScoresSrc(ID, nh, isF16(keys)), [q, w, keys, keep ?? w, scores, u], Math.ceil(N / 256), 1, 1,
             pass.prof && `index_scores ${N}`);
}

// --- block_max ---
// Candidate selection's block scores (layer 20 of 40): per query, the max of
// each block of `bs` entries, with the block holding the query's newest
// visible entry pinned to +inf (it is always kept); blocks with nothing
// visible stay -inf.
// bindings: scores, bmax, u{T, n, stride, bs, T_past, ratio, bstride}    dispatch: ceil(nB/64), T
export const blockMaxSrc = () => memoSrc('block_max', () => /* wgsl */ `
struct U { T: u32, n: u32, stride: u32, bs: u32, T_past: u32, ratio: u32, bstride: u32, _a: u32 }
@group(0) @binding(0) var<storage, read>       scores: array<f32>;
@group(0) @binding(1) var<storage, read_write> bmax:   array<f32>;
@group(0) @binding(2) var<uniform>             u:      U;

// +inf as a runtime value (a constant expression may not be infinite).
fn posInf() -> f32 { var b = 0x7f800000u; return bitcast<f32>(b); }

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    let t = gid.y;
    let nB = (u.n + u.bs - 1u) / u.bs;
    if (b >= nB || t >= u.T) { return; }
    let len = (u.T_past + t + 1u) / u.ratio;
    var m = -posInf();
    for (var i = 0u; i < u.bs; i++) {
        let j = b * u.bs + i;
        if (j < u.n) { m = max(m, scores[t * u.stride + j]); }
    }
    if (len > 0u && b == (len - 1u) / u.bs) { m = posInf(); }
    bmax[t * u.bstride + b] = m;
}
`);

export function blockMax(device, pass, scores, bmax, T, n, stride, bs, T_past, ratio, bstride) {
    if (!T || !n) return;
    dispatchU(device, pass, blockMaxSrc(), [scores, bmax, u32s(T, n, stride, bs, T_past, ratio, bstride)],
              Math.ceil(Math.ceil(n / bs) / 64), T, 1, 'block_max');
}

// --- keep_bits ---
// A top-k list of blocks (topk_radix's, -1 padded) as a bitmask per query,
// the `keep` index_scores reads. One workgroup per query clears then sets.
// bindings: idx, keep, u{T, k, words}    dispatch: T
export const keepBitsSrc = () => memoSrc('keep_bits', () => /* wgsl */ `
struct U { T: u32, k: u32, words: u32, _a: u32 }
@group(0) @binding(0) var<storage, read>       idx:  array<i32>;
@group(0) @binding(1) var<storage, read_write> keep: array<atomic<u32>>;
@group(0) @binding(2) var<uniform>             u:    U;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x;
    for (var i = lid.x; i < u.words; i += 64u) { atomicStore(&keep[t * u.words + i], 0u); }
    storageBarrier();
    for (var i = lid.x; i < u.k; i += 64u) {
        let b = idx[t * u.k + i];
        if (b >= 0) { atomicOr(&keep[t * u.words + u32(b) / 32u], 1u << (u32(b) % 32u)); }
    }
}
`);

export function keepBits(device, pass, idx, keep, T, k, words) {
    if (!T) return;
    dispatchU(device, pass, keepBitsSrc(), [idx, keep, u32s(T, k, words)], T, 1, 1, 'keep_bits');
}

// --- topk_radix ---
// Per row, the k largest finite entries of the first n, by (value desc,
// index asc), written in ascending index order, -1 padded when fewer than k
// are finite (-inf entries are never picked: they are invisible or masked).
// llama.cpp's topk_radix_select: four 8-bit radix passes find the k-th key,
// then a compaction. Here the compaction is two prefix sums over contiguous
// per-thread ranges, so ties go to the lowest indices and the output order
// never depends on scheduling.
// bindings: vals, idx, u{rows, n, stride, k}    dispatch: rows
const TOPK_WG = 256;
// An inclusive scan of scan[0..256) in place, by doubling (Hillis-Steele,
// ping-ponging between the two halves of scan2): every thread calls it.
const SCAN = /* wgsl */ `
fn scanIncl(tid: u32, v: u32) -> u32 {
    var src = 0u;
    scan2[tid] = v;
    workgroupBarrier();
    for (var off = 1u; off < ${TOPK_WG}u; off <<= 1u) {
        let x = scan2[src + tid];
        scan2[(${TOPK_WG}u - src) + tid] = select(x, x + scan2[src + tid - min(off, tid)], tid >= off);
        src = ${TOPK_WG}u - src;
        workgroupBarrier();
    }
    let r = scan2[src + tid];
    workgroupBarrier();
    return r;
}
`;
export const topkRadixSrc = () => memoSrc('topk_radix', () => /* wgsl */ `
struct U { rows: u32, n: u32, stride: u32, k: u32 }
@group(0) @binding(0) var<storage, read>       vals: array<f32>;
@group(0) @binding(1) var<storage, read_write> idx:  array<i32>;
@group(0) @binding(2) var<uniform>             u:    U;

var<workgroup> histo: array<atomic<u32>, 256u>;
var<workgroup> scan2: array<u32, ${2 * TOPK_WG}u>;
var<workgroup> pick: array<u32, 2u>;          // the bucket, how many above it
var<workgroup> total: atomic<u32>;
${SCAN}
// Key of entry j of the row, 0 past the end. Loops take 8 at a time, so
// eight loads are in flight before their uses (one at a time, a pass over a
// long row was a chain of load latencies).
fn keyAt(base: u32, j: u32) -> u32 { return select(0u, keyOf(vals[base + min(j, max(u.n, 1u) - 1u)]), j < u.n); }

// Order-preserving f32 -> u32; 0 for -inf and NaN, which are never picked.
// -0 takes +0's key (relu(q.k) * w is -0 for a negative w), so the two tie
// and the lower index wins, as for any other equal values.
fn keyOf(v: f32) -> u32 {
    let b = bitcast<u32>(select(v, 0.0, v == 0.0));
    if (b == 0xff800000u || ((b & 0x7f800000u) == 0x7f800000u && (b & 0x007fffffu) != 0u)) { return 0u; }
    return select(~b, b | 0x80000000u, (b & 0x80000000u) == 0u);
}

@compute @workgroup_size(${TOPK_WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let row = wg.x;
    // An empty row (no compressed entry visible yet): all -1. u.n is uniform,
    // so returning here keeps the barriers below in uniform control flow.
    if (u.n == 0u) {
        for (var i = tid; i < u.k; i += ${TOPK_WG}u) { idx[row * u.k + i] = -1; }
        return;
    }
    let base = row * u.stride;
    let chunk = (u.n + ${TOPK_WG - 1}u) / ${TOPK_WG}u;
    let lo = min(u.n, tid * chunk);
    let hi = min(u.n, lo + chunk);

    if (tid == 0u) { atomicStore(&total, 0u); }
    workgroupBarrier();
    var valid = 0u;
    for (var j0 = tid; j0 < u.n; j0 += ${8 * TOPK_WG}u) {
        var ks: array<u32, 8>;
        for (var i = 0u; i < 8u; i++) { ks[i] = keyAt(base, j0 + i * ${TOPK_WG}u); }
        for (var i = 0u; i < 8u; i++) { valid += select(0u, 1u, ks[i] != 0u); }
    }
    if (valid > 0u) { atomicAdd(&total, valid); }
    workgroupBarrier();
    let kEff = min(u.k, atomicLoad(&total));
    var prefix = 0u;
    var desired = kEff;

    // Radix select of the kEff-th largest key, 8 bits at a time. Buckets are
    // scanned from the top: thread i holds bucket 255 - i.
    for (var pass_ = 0u; pass_ < 4u; pass_++) {
        let shift = 24u - 8u * pass_;
        atomicStore(&histo[tid], 0u);
        workgroupBarrier();
        let hiMask = select(0xffffffffu << (shift + 8u), 0u, shift == 24u);
        // Counts are combined per run of one bucket before the atomic (as
        // llama.cpp does): early passes put nearly every key in a few
        // buckets, and one atomic per key serialized on them.
        if (kEff > 0u) {
            var runB = 256u;
            var runN = 0u;
            for (var j0 = tid; j0 < u.n; j0 += ${8 * TOPK_WG}u) {
                var ks: array<u32, 8>;
                for (var i = 0u; i < 8u; i++) { ks[i] = keyAt(base, j0 + i * ${TOPK_WG}u); }
                for (var i = 0u; i < 8u; i++) {
                    let key = ks[i];
                    if (key != 0u && (key & hiMask) == (prefix & hiMask)) {
                        let b = (key >> shift) & 255u;
                        if (b != runB) {
                            if (runN > 0u) { atomicAdd(&histo[runB], runN); }
                            runB = b;
                            runN = 0u;
                        }
                        runN++;
                    }
                }
            }
            if (runN > 0u) { atomicAdd(&histo[runB], runN); }
        }
        workgroupBarrier();
        let c = atomicLoad(&histo[255u - tid]);
        let incl = scanIncl(tid, c);
        if (incl >= desired && incl - c < desired) { pick[0] = 255u - tid; pick[1] = incl - c; }
        workgroupBarrier();
        if (kEff > 0u) {
            prefix = prefix | (pick[0] << shift);
            desired = desired - pick[1];
        }
        workgroupBarrier();
    }
    let thr = prefix;
    let ties = desired;          // how many entries equal to thr are taken

    // Compaction in index order over each thread's contiguous range.
    var gt = 0u;
    var eq = 0u;
    if (kEff > 0u) {
        for (var j0 = lo; j0 < hi; j0 += 8u) {
            var ks: array<u32, 8>;
            for (var i = 0u; i < 8u; i++) { ks[i] = select(0u, keyAt(base, j0 + i), j0 + i < hi); }
            for (var i = 0u; i < 8u; i++) {
                gt += select(0u, 1u, ks[i] > thr);
                eq += select(0u, 1u, ks[i] == thr && ks[i] != 0u);
            }
        }
    }
    let eqBefore = scanIncl(tid, eq) - eq;
    let take = min(eq, select(ties - eqBefore, 0u, eqBefore >= ties));
    var pos = scanIncl(tid, gt + take) - (gt + take);
    var tk = 0u;
    if (kEff > 0u) {
        for (var j0 = lo; j0 < hi; j0 += 8u) {
            var ks: array<u32, 8>;
            for (var i = 0u; i < 8u; i++) { ks[i] = select(0u, keyAt(base, j0 + i), j0 + i < hi); }
            for (var i = 0u; i < 8u; i++) {
                let key = ks[i];
                if (key > thr || (key == thr && key != 0u && tk < take)) {
                    if (key == thr) { tk++; }
                    idx[row * u.k + pos] = i32(j0 + i);
                    pos++;
                }
            }
        }
    }
    for (var i = kEff + tid; i < u.k; i += ${TOPK_WG}u) { idx[row * u.k + i] = -1; }
}
`);

export function topkRadix(device, pass, vals, idx, rows, n, stride, k) {
    if (!rows) return;
    dispatchU(device, pass, topkRadixSrc(), [vals, idx, u32s(rows, n, stride, k)], rows, 1, 1,
             pass.prof && `topk_radix ${n}→${k}`);
}

// --- sparse_attn ---
// Attention over each query's own rows: the window (positions max(0, p-W+1)
// .. p, at ring slot pos % ring) then its selected compressed rows (idx,
// ascending, -1 padded). K and V are the same row (MQA over one latent).
// Per head h, with s_j = (q_h . row_j) * scale:
//
//   out_h = sum_j exp(s_j - M) row_j / (sum_j exp(s_j - M) + exp(sink_h - M)),  M = max_j s_j
//
// Rows are taken CH at a time, each chunk an online softmax of its own, and
// chunks fold in order: (M, L, O) <- (M', L e^(M-M') + l e^(m-M'), O e^(M-M') + o e^(m-M')).
// A workgroup either folds every chunk itself (split = 0) or writes its one
// chunk's (m, l, o) for sparse_attn_reduce to fold (split = 1, decode): the
// same arithmetic in the same order, so both give the same bits.
//
// HG heads per workgroup, 32 lanes per head, each lane holding HD/32 values
// of q and o: every row is read once for the HG heads. Within a chunk rows go
// TR at a time: their TR dot products reduce together (independent shuffles
// in flight), then one softmax update per tile,
//   mn = max(m, s_1..s_TR), l = l e^(m-mn) + sum_i e^(s_i-mn), o = o e^(m-mn) + sum_i e^(s_i-mn) row_i.
// The subgroup build sums a head's 32 lanes with xor shuffles (every lane
// ends with the same bits); the other build goes through workgroup memory.
// bindings: q, win, comp, idx, sink, out, part, u{...}
// dispatch: ceil(H/HG), T, split ? nChunks : 1
// Measured on an RTX 3060 laptop (Dawn): decode with 64 heads x 512, a
// 128-row window and 512 selected rows takes ~108 us; one-workgroup kernels
// cost ~12 us of GPU time there (rmsnorm over 5120), so this is latency, not
// bandwidth. Prefetching the next tile was slower (registers).
export const ATT_CFG = { HG: 4, CH: 64, TR: 4 };
// The tile and lane loops are unrolled here, into named values: shuffles of a
// dynamically indexed private array summed only within 16-lane halves on
// Dawn/Vulkan (NVIDIA, 2026-12), and such arrays risk living in memory.
export const sparseAttnSrc = (HD, f16, sg, cfg = ATT_CFG) => memoSrc(`sparse_attn:${HD}:${f16}:${sg}:${cfg.HG}:${cfg.CH}:${cfg.TR}`, () => {
    const { HG, CH, TR } = cfg;
    // LN lanes per head, each holding P4 vec4 of q and o: 32 lanes from a
    // head dim of 128 up, fewer below (the tiny oracle's 64).
    const LN = Math.min(32, HD / 4);
    const WG = HG * LN;
    const P4 = HD / (4 * LN);
    const KV = f16 ? 'vec4<f16>' : 'vec4<f32>';
    const Cs = [...Array(P4).keys()], Ks = [...Array(TR).keys()];
    const each = (xs, f, sep = '\n') => xs.map(f).join(sep);
    return /* wgsl */ `
${f16 ? 'enable f16;\n' : ''}${sgEnable(sg)}struct U { T: u32, H: u32, ring: u32, W: u32, T_past: u32, kc: u32, split: u32, nChunks: u32, scale: f32, blk: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read>       q:    array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       win:  array<${KV}>;
@group(0) @binding(2) var<storage, read>       comp: array<${KV}>;
@group(0) @binding(3) var<storage, read>       idx:  array<i32>;
@group(0) @binding(4) var<storage, read>       sink: array<f32>;
@group(0) @binding(5) var<storage, read_write> out:  array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> part: array<f32>;
@group(0) @binding(7) var<uniform>             u:    U;
${sg ? '' : `var<workgroup> red: array<f32, ${WG * TR}u>;`}
// The chunk's rows as vec4 offsets into their store, staged once per chunk
// so the row loads of a tile go out together: a window row has WINB set, an
// unselected slot (idx -1, or past the end) is NONE and weighs nothing.
var<workgroup> offs: array<u32, ${CH}u>;
const WINB = 0x80000000u;
const NONE = 0xffffffffu;

// The running maxima start at, and rows past the end score, a finite floor
// with an explicit zero weight: infinities in this arithmetic were not
// honoured (exp(-inf - m) came back nonzero on Dawn/Vulkan, NVIDIA, 2026-12).
const NEG = -3.0e38;

@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let lane = tid % ${LN}u;
    let h = wg.x * ${HG}u + tid / ${LN}u;
    let t = wg.y;
    let hh = min(h, u.H - 1u);
    // A causal row sees the W positions up to its own. A DSpark block (blk
    // rows) has no mask inside it: every row sees the W positions before the
    // block and the whole block.
    let p = u.T_past + t;
    let pe = select(p, u.T_past + u.blk - 1u, u.blk != 0u);
    let we = u.W + u.blk;
    let p0 = select(0u, pe + 1u - we, pe + 1u > we);
    let nw = pe - p0 + 1u;
    // Rows: the window's nw, then kc slots of idx (-1 padded at the end).
    let n = nw + u.kc;

    let qb = (t * u.H + hh) * ${HD / 4}u + lane * ${P4}u;
${each(Cs, (c) => `    let q${c} = q[qb + ${c}u];`)}
    var M = NEG;
    var L = 0.0;
${each(Cs, (c) => `    var O${c} = vec4<f32>(0.0);`)}
    let c0 = select(0u, wg.z, u.split != 0u);
    let c1 = select(u.nChunks, wg.z + 1u, u.split != 0u);
    for (var ch = c0; ch < c1; ch++) {
        var m = NEG;
        var l = 0.0;
${each(Cs, (c) => `        var o${c} = vec4<f32>(0.0);`)}
        let rows = min(${CH}u, select(0u, n - ch * ${CH}u, n > ch * ${CH}u));
        workgroupBarrier();
        for (var i = tid; i < ${CH}u; i += ${WG}u) {
            let r = ch * ${CH}u + i;
            var o_ = NONE;
            if (i < rows) {
                if (r < nw) {
                    o_ = (((p0 + r) % u.ring) * ${HD / 4}u) | WINB;
                } else {
                    let j = idx[t * u.kc + (r - nw)];
                    if (j >= 0) { o_ = u32(j) * ${HD / 4}u; }
                }
            }
            offs[i] = o_;
        }
        workgroupBarrier();
        for (var i0 = 0u; i0 < rows; i0 += ${TR}u) {
${each(Ks, (k) => `            let f${k} = offs[min(i0 + ${k}u, ${CH - 1}u)];
            let v${k} = i0 + ${k}u < rows && f${k} != NONE;
            let b${k} = select(0u, f${k} & ~WINB, v${k}) + lane * ${P4}u;
            let isWin${k} = v${k} && (f${k} & WINB) != 0u;
${each(Cs, (c) => `            let r${k}_${c} = select(vec4<f32>(comp[b${k} + ${c}u]), vec4<f32>(win[b${k} + ${c}u]), isWin${k});`)}
            var d${k} = ${Cs.map((c) => `dot(q${c}, r${k}_${c})`).join(' + ')};`)}
${sg ? each([16, 8, 4, 2, 1].filter((mk) => mk < LN), (mk) => each(Ks, (k) => `            d${k} += subgroupShuffleXor(d${k}, ${mk}u);`))
     : `${each(Ks, (k) => `            red[${k * WG}u + tid] = d${k};`)}
            workgroupBarrier();
            for (var s = ${LN / 2}u; s > 0u; s >>= 1u) {
                if (lane < s) {
${each(Ks, (k) => `                    red[${k * WG}u + tid] += red[${k * WG}u + tid + s];`)}
                }
                workgroupBarrier();
            }
${each(Ks, (k) => `            d${k} = red[${k * WG}u + tid - lane];`)}
            workgroupBarrier();`}
${each(Ks, (k) => `            d${k} = select(NEG, d${k} * u.scale, v${k});`)}
            let mn = max(m, ${Ks.reduce((acc, k) => (acc ? `max(${acc}, d${k})` : `d${k}`), '')});
            let a = exp(m - mn);
${each(Ks, (k) => `            let w${k} = select(0.0, exp(d${k} - mn), v${k});`)}
            l = l * a + ${Ks.map((k) => `w${k}`).join(' + ')};
${each(Cs, (c) => `            o${c} = o${c} * a + ${Ks.map((k) => `w${k} * r${k}_${c}`).join(' + ')};`)}
            m = mn;
        }
        if (u.split != 0u) {
            if (h < u.H) {
                let pb = ((t * u.H + h) * u.nChunks + ch);
${each(Cs, (c) => `                {
                    let at = (pb * ${HD / 4}u + lane * ${P4}u + ${c}u) * 4u;
                    part[at] = o${c}.x; part[at + 1u] = o${c}.y; part[at + 2u] = o${c}.z; part[at + 3u] = o${c}.w;
                }`)}
                if (lane == 0u) {
                    let ml = u.T * u.H * u.nChunks * ${HD}u + pb * 2u;
                    part[ml] = m;
                    part[ml + 1u] = l;
                }
            }
        } else if (l > 0.0) {
            let mn = max(M, m);
            let a = exp(M - mn);
            let b = exp(m - mn);
            L = L * a + l * b;
${each(Cs, (c) => `            O${c} = O${c} * a + o${c} * b;`)}
            M = mn;
        }
    }
    if (u.split == 0u && h < u.H) {
        // The sink joins the max, so neither exp can overflow (and no
        // infinity is relied on: see NEG).
        let ms = max(M, sink[h]);
        let a = exp(M - ms);
        let den = L * a + exp(sink[h] - ms);
${each(Cs, (c) => `        out[qb + ${c}u] = (O${c} * a) / den;`)}
    }
}
`;
});

// The fold of sparse_attn's chunk partials, then the sink: one workgroup per
// (head, query), a thread per 4 values.
// bindings: part, sink, out, u{T, H, nChunks}    dispatch: H, T
export const sparseAttnReduceSrc = (HD) => memoSrc(`sparse_attn_reduce:${HD}`, () => /* wgsl */ `
struct U { T: u32, H: u32, nChunks: u32, _a: u32 }
@group(0) @binding(0) var<storage, read>       part: array<f32>;
@group(0) @binding(1) var<storage, read>       sink: array<f32>;
@group(0) @binding(2) var<storage, read_write> out:  array<vec4<f32>>;
@group(0) @binding(3) var<uniform>             u:    U;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    let t = wg.y;
    var M = -3.0e38;
    var L = 0.0;
    for (var c4 = lid.x; c4 < ${HD / 4}u; c4 += 64u) {
        M = -3.0e38;
        L = 0.0;
        var O = vec4<f32>(0.0);
        for (var ch = 0u; ch < u.nChunks; ch++) {
            let pb = (t * u.H + h) * u.nChunks + ch;
            let ml = u.T * u.H * u.nChunks * ${HD}u + pb * 2u;
            let m = part[ml];
            let l = part[ml + 1u];
            if (l > 0.0) {
                let at = (pb * ${HD / 4}u + c4) * 4u;
                let o = vec4<f32>(part[at], part[at + 1u], part[at + 2u], part[at + 3u]);
                let mn = max(M, m);
                let a = exp(M - mn);
                let b = exp(m - mn);
                L = L * a + l * b;
                O = O * a + o * b;
                M = mn;
            }
        }
        let ms = max(M, sink[h]);
        let a = exp(M - ms);
        out[(t * u.H + h) * ${HD / 4}u + c4] = (O * a) / (L * a + exp(sink[h] - ms));
    }
}
`);

// out [T, H, HD] = attention of q [T, H, HD] over each query's window and
// selected compressed rows. comp/idx may be null (a window-only layer).
// `blk` (the DSpark drafter): the T rows are one block at T_past with no
// causal mask, each seeing the ring's W rows before it and the whole block
// (the ring must hold W + T rows).
// `split` (decode): one workgroup per chunk and a reduce, with `part`
// scratch from sparseAttnPartBytes(); the result's bits are the same either way.
// A writable binding nothing writes (fold mode's `part`): WebGPU forbids
// binding one buffer to two writable slots.
const dummies = new WeakMap();
const dummy = (device) => {
    let b = dummies.get(device);
    if (!b) { b = makeStorage(device, 16); dummies.set(device, b); }
    return b;
};
export const sparseAttnChunks = (W, kc, cfg = ATT_CFG) => Math.ceil((W + kc) / cfg.CH);
export const sparseAttnPartBytes = (T, H, HD, W, kc, cfg = ATT_CFG) => T * H * sparseAttnChunks(W, kc, cfg) * (HD + 2) * 4;
export function sparseAttn(device, pass, q, win, comp, idx, sink, out, T, H, HD, ring, W, T_past, kc, scale,
                           { split = false, part = null, sg, cfg = ATT_CFG, blk = false } = {}) {
    if (!T) return;
    if (HD % 4 || (HD > 128 && HD % 128) || (HD < 128 && (HD / 4) & (HD / 4 - 1)))
        throw new Error(`sparse_attn: head dim ${HD} must be 4 x a power of two up to 128, or a multiple of 128`);
    const f16 = isF16(win);
    if (comp && isF16(comp) !== f16) throw new Error('sparse_attn: the window and compressed stores differ in type');
    const useSg = sg ?? dsCaps(device).sg;
    if (blk && ring < W + T) throw new Error(`sparse_attn: a block of ${T} needs a ring of ${W + T}, not ${ring}`);
    const nChunks = sparseAttnChunks(W + (blk ? T : 0), comp ? kc : 0, cfg);
    const u = u32s(T, H, ring, W, T_past, comp ? kc : 0, split ? 1 : 0, nChunks, f32bits(scale), blk ? T : 0);
    const idxBuf = comp ? idx : sink;
    dispatchU(device, pass, sparseAttnSrc(HD, f16, useSg, cfg),
              [q, win, comp ?? win, idxBuf, sink, out, split ? part : dummy(device), u],
              Math.ceil(H / cfg.HG), T, split ? nChunks : 1, pass.prof && `sparse_attn ${split ? 'split' : 'fold'}`);
    if (split) {
        dispatchU(device, pass, sparseAttnReduceSrc(HD), [part, sink, out, u32s(T, H, nChunks)], H, T, 1,
                  'sparse_attn_reduce');
    }
}

// --- scale_inplace ---
// a[i] *= s: the indexer's head weights times index_head_dim^-0.5 * n_heads^-0.5
// (applied after the projection, as the reference does).
// bindings: a, u{N, s, rowLen}    dispatch: ceil(N/256) (2-D)
export const scaleInplaceSrc = () => memoSrc('scale_inplace', () => /* wgsl */ `
struct U { N: u32, s: f32, rowLen: u32, _a: u32 }
@group(0) @binding(0) var<storage, read_write> a: array<f32>;
@group(0) @binding(1) var<uniform>             u: U;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * u.rowLen + gid.x;
    if (gid.x >= u.rowLen || i >= u.N) { return; }
    a[i] = a[i] * u.s;
}
`);

export function scaleInplace(device, pass, a, N, s) {
    if (!N) return;
    const { wgX, wgY, rowLen } = grid(N);
    dispatchU(device, pass, scaleInplaceSrc(), [a, u32s(N, f32bits(s), rowLen)], wgX, wgY, 1, 'scale_inplace');
}

// --- DSpark drafter (dsv41.js dsDraft*) ---

// stream_mean: out[t * stride + off + d] = mean over the 4 streams of
// x[t, s, d] (summed in stream order, then / 4), the drafter's main_hidden
// slice of one target layer (dsv41_ref layer(): x.mean(1)).
// bindings: x, out, u{T, D, stride, off, rowLen}    dispatch: ceil(T*D/256) (2-D)
export const streamMeanSrc = () => memoSrc('stream_mean', () => /* wgsl */ `
struct U { T: u32, D: u32, stride: u32, off: u32, rowLen: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read>       x:   array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform>             u:   U;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * u.rowLen + gid.x;
    if (gid.x >= u.rowLen || i >= u.T * u.D) { return; }
    let t = i / u.D;
    let d = i % u.D;
    let b = t * 4u * u.D + d;
    var acc = x[b];
    acc += x[b + u.D];
    acc += x[b + 2u * u.D];
    acc += x[b + 3u * u.D];
    out[t * u.stride + u.off + d] = acc / 4.0;
}
`);

export function streamMean(device, pass, x, out, T, D, stride, off) {
    if (!T) return;
    const { wgX, wgY, rowLen } = grid(T * D);
    dispatchU(device, pass, streamMeanSrc(), [x, out, u32s(T, D, stride, off, rowLen)], wgX, wgY, 1, 'stream_mean');
}

// A [rows, R] table read four values at a time, in its stored format: f32,
// f16, or q8 (int8 x4 per word, an f32 scale per `group` along R).
const fmtOf = (buf) => {
    const q8 = q8Of(buf);
    return q8 ? `q8:${q8.group}` : isF16(buf) ? 'f16' : 'f32';
};
const tableWgsl = (name, fmt, binding, sBinding, R4) => {
    if (fmt.startsWith('q8')) {
        const group = Number(fmt.slice(3));
        return {
            decl: `@group(0) @binding(${binding}) var<storage, read> ${name}: array<u32>;
@group(0) @binding(${sBinding}) var<storage, read> ${name}S: array<f32>;`,
            fn: `fn ${name}At(v: u32, w: u32) -> vec4<f32> {
    let nG = (${R4 * 4}u + ${group - 1}u) / ${group}u;
    return vec4<f32>(unpack4xI8(${name}[v * ${R4}u + w])) * ${name}S[v * nG + (w * 4u) / ${group}u];
}`,
        };
    }
    const T = fmt === 'f16' ? 'vec4<f16>' : 'vec4<f32>';
    return {
        decl: `@group(0) @binding(${binding}) var<storage, read> ${name}: array<${T}>;`,
        fn: `fn ${name}At(v: u32, w: u32) -> vec4<f32> { return vec4<f32>(${name}[v * ${R4}u + w]); }`,
    };
};
const KEY_OF = /* wgsl */ `
// argmax_rows' order key (kernels.js): monotone f32 -> u32, NaN lowest, -0 = +0.
fn keyOf(v: f32) -> u32 {
    let b = bitcast<u32>(select(v, 0.0, v == 0.0));
    if ((b & 0x7f800000u) == 0x7f800000u && (b & 0x007fffffu) != 0u) { return 0u; }
    return select(~b, b | 0x80000000u, (b & 0x80000000u) == 0u);
}`;

// dspark_markov: one Markov step of the draft at block row i, in place:
//   me[i]        = markov_embed[tok[i]]                    (R values)
//   logits[i, v] += markov_head[v] . me[i]
// and each workgroup's best (key, index) of its MK_ROWS rows of logits[i]
// into part, for dspark_pick. MK_LN lanes per vocab row.
// bindings: logits, tok, head, headS, emb, embS, me, part, u{V, i}
// dispatch: ceil(V / MK_ROWS)
const MK_WG = 256, MK_LN = 8, MK_ROWS = MK_WG / MK_LN;
export const dsparkMarkovSrc = (R, headFmt, embFmt) => memoSrc(`dspark_markov:${R}:${headFmt}:${embFmt}`, () => {
    const R4 = R / 4;
    const head = tableWgsl('head', headFmt, 2, 3, R4), emb = tableWgsl('emb', embFmt, 4, 5, R4);
    const f16 = headFmt === 'f16' || embFmt === 'f16';
    return /* wgsl */ `
${f16 ? 'enable f16;\n' : ''}struct U { V: u32, i: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<storage, read_write> logits: array<f32>;
@group(0) @binding(1) var<storage, read>       tok:    array<f32>;
${head.decl}
${emb.decl}
@group(0) @binding(6) var<storage, read_write> me:     array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> part:   array<u32>;
@group(0) @binding(8) var<uniform>             u:      U;
${head.fn}
${emb.fn}
${KEY_OF}

var<workgroup> mev: array<vec4<f32>, ${R4}u>;
var<workgroup> red: array<f32, ${MK_WG}u>;
var<workgroup> bk: array<u32, ${MK_ROWS}u>;
var<workgroup> bi: array<u32, ${MK_ROWS}u>;

@compute @workgroup_size(${MK_WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let prev = u32(tok[u.i]);
    for (var w = tid; w < ${R4}u; w += ${MK_WG}u) {
        let e = embAt(prev, w);
        mev[w] = e;
        if (wg.x == 0u) { me[u.i * ${R4}u + w] = e; }
    }
    workgroupBarrier();
    let r = tid / ${MK_LN}u;
    let lane = tid % ${MK_LN}u;
    let v = wg.x * ${MK_ROWS}u + r;
    var acc = 0.0;
    if (v < u.V) {
        for (var w = lane; w < ${R4}u; w += ${MK_LN}u) { acc += dot(headAt(v, w), mev[w]); }
    }
    red[tid] = acc;
    workgroupBarrier();
    for (var s = ${MK_LN / 2}u; s > 0u; s >>= 1u) {
        if (lane < s) { red[tid] += red[tid + s]; }
        workgroupBarrier();
    }
    if (lane == 0u) {
        var k = 0u;
        var at = 0xffffffffu;
        if (v < u.V) {
            let nv = logits[u.i * u.V + v] + red[tid];
            logits[u.i * u.V + v] = nv;
            k = keyOf(nv);
            at = v;
        }
        bk[r] = k;
        bi[r] = at;
    }
    workgroupBarrier();
    for (var s = ${MK_ROWS / 2}u; s > 0u; s >>= 1u) {
        if (tid < s) {
            let k = bk[tid + s];
            let j = bi[tid + s];
            if (k > bk[tid] || (k == bk[tid] && j < bi[tid])) { bk[tid] = k; bi[tid] = j; }
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        part[2u * wg.x] = bk[0];
        part[2u * wg.x + 1u] = bi[0];
    }
}
`;
});

// dspark_pick: the best of dspark_markov's partials, as an f32 id, into
// tok[i + 1] (the next step's input). One workgroup.
// bindings: part, tok, u{n, i}    dispatch: 1
export const dsparkPickSrc = () => memoSrc('dspark_pick', () => /* wgsl */ `
struct U { n: u32, i: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<storage, read>       part: array<u32>;
@group(0) @binding(1) var<storage, read_write> tok:  array<f32>;
@group(0) @binding(2) var<uniform>             u:    U;

var<workgroup> bk: array<u32, 256u>;
var<workgroup> bi: array<u32, 256u>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var k = 0u;
    var at = 0xffffffffu;
    for (var j = tid; j < u.n; j += 256u) {
        let kj = part[2u * j];
        let ij = part[2u * j + 1u];
        if (kj > k || (kj == k && ij < at)) { k = kj; at = ij; }
    }
    bk[tid] = k;
    bi[tid] = at;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            let kj = bk[tid + s];
            let ij = bi[tid + s];
            if (kj > bk[tid] || (kj == bk[tid] && ij < bi[tid])) { bk[tid] = kj; bi[tid] = ij; }
        }
        workgroupBarrier();
    }
    if (tid == 0u) { tok[u.i + 1u] = f32(select(bi[0], 0u, bi[0] == 0xffffffffu)); }
}
`);

// The Markov choice of a whole block on the GPU: for i in 0..B-1, logits[i]
// += markov_head . markov_embed[tok[i]], tok[i + 1] = argmax(logits[i]) (the
// lowest index on a tie). tok[0] is the block's first token; me [B, R] keeps
// the embeddings the confidence head reads. `part` holds 2 * ceil(V / 32) u32.
export const dsparkPartWords = (V) => 2 * Math.ceil(V / MK_ROWS);
export function dsparkMarkov(device, pass, logits, tok, head, emb, me, part, B, V, R) {
    if (R % 4) throw new Error(`dspark_markov: rank ${R} is not a multiple of 4`);
    const code = dsparkMarkovSrc(R, fmtOf(head), fmtOf(emb));
    const nWg = Math.ceil(V / MK_ROWS);
    for (let i = 0; i < B; i++) {
        dispatchU(device, pass, code, [logits, tok, head, q8Of(head)?.scales ?? null, emb, q8Of(emb)?.scales ?? null,
                                       me, part, u32s(V, i)], nWg, 1, 1, 'dspark_markov');
        dispatchU(device, pass, dsparkPickSrc(), [part, tok, u32s(nWg, i)], 1, 1, 1, 'dspark_pick');
    }
}

// dspark_conf: out[off + t] = [h[t], me[t]] . w, the confidence head (f32
// weights [1, D + R]), summed in one fixed order per row.
// bindings: h, me, w, out, u{D, R, off}    dispatch: B
export const dsparkConfSrc = () => memoSrc('dspark_conf', () => /* wgsl */ `
struct U { D: u32, R: u32, off: u32, _a: u32 }
@group(0) @binding(0) var<storage, read>       h:   array<f32>;
@group(0) @binding(1) var<storage, read>       me:  array<f32>;
@group(0) @binding(2) var<storage, read>       w:   array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform>             u:   U;

var<workgroup> red: array<f32, 256u>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wg.x;
    let tid = lid.x;
    var acc = 0.0;
    for (var j = tid; j < u.D + u.R; j += 256u) {
        let a = select(me[t * u.R + select(0u, j - u.D, j >= u.D)], h[t * u.D + min(j, u.D - 1u)], j < u.D);
        acc += a * w[j];
    }
    red[tid] = acc;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) { red[tid] += red[tid + s]; }
        workgroupBarrier();
    }
    if (tid == 0u) { out[u.off + t] = red[0]; }
}
`);

export function dsparkConf(device, pass, h, me, w, out, B, D, R, off) {
    if (q8Of(w) || isF16(w)) throw new Error('dspark_conf: the confidence head must be f32');
    dispatchU(device, pass, dsparkConfSrc(), [h, me, w, out, u32s(D, R, off)], B, 1, 1, 'dspark_conf');
}
