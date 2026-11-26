// Generates a checkpoint small enough to run eight copies on one GPU.
//
// tools/mesh.test.mjs uses a stub GPU and a toy digest, because it tests which
// blocks are dispatched over which positions and needs no numbers.
// tools/mesh.gpu.test.mjs tests whether a mesh of real peers, on a real GPU
// and a real wire, produces the same tokens under load as without load. That
// needs real kernels and real weights, and several copies of the 27B
// checkpoint do not fit on one GPU.
//
// This script writes a model with the same architecture, about a thousand
// times smaller. The weights are random and seeded, in the on-disk format
// tools/convert_hf.py writes, so web/model/loader.js loads it like any
// checkpoint. The tokenizer is byte-level with no merges, which is enough for
// a harness: text encodes to ids and decodes back to the same text.
//
//   node tools/tinymodel.mjs [--out weights/tiny-test] [--layers 8] [--hidden 64]
//
// The output is ~1.3 MB and deterministic: the same --seed writes
// byte-identical files, so a recorded reference token sequence stays valid.

import { writeFileSync, mkdirSync } from 'node:fs';
import { resolve, dirname } from 'node:path';

// --- Arguments ---

const argv = process.argv.slice(2);
const flag = (name, fallback) => {
    const i = argv.indexOf(`--${name}`);
    return i < 0 ? fallback : argv[i + 1];
};
const num = (name, fallback) => Number(flag(name, fallback));
const has = (name) => argv.includes(`--${name}`);

// The defaults give a whole model in ~1.3 MB, with a shape that uses every
// path in model.js: GQA (n_head > n_kv_head), an even head_dim for RoPE's
// split-half pairing, an untied head so the LM head's weight is
// distinguishable from the embedding's, and n_pos covering split.js's shortest context (CONTEXTS[0]) so
// a context can fill up.
const OUT      = resolve(flag('out', 'weights/tiny-test'));
const SEED     = num('seed', 1);
const HIDDEN   = num('hidden', 64);
const N_LAYER  = num('layers', 8);
const N_HEAD   = num('heads', 4);
const N_KV     = num('kv-heads', 2);
const HEAD_DIM = num('head-dim', HIDDEN / N_HEAD);
const FFN      = num('ffn', 2 * HIDDEN);
const N_POS    = num('n-pos', 4096);
// How strongly each block writes into the residual stream. Without these
// scales the model's argmax is the same token for every input (see attnOut
// below). Attention and the MLP have separate scales because they fail in
// different ways. Attention is the only term that carries the prefix, so it is
// kept strong. SwiGLU's output has a nonzero mean direction that accumulates
// over blocks into a constant, and a constant in the residual stream makes one
// LM-head row win for every input.
// A hybrid checkpoint: Gated DeltaNet on most layers, full attention on every
// fourth, as Qwen3.5-4B and Qwen3.8-27B are published. Without this the repo
// has no real-GPU coverage of the linear_attention kernels at all, and none of
// the recurrent-state buffer copies a shared prefix snapshot makes.
// --qsa turns the hybrid mix's full_attention layers into qwen4's
// indexed_attention: the same gated GQA block plus a QSA indexer whose
// selection masks what attention reads. The tiny budget (two blocks of four)
// puts the sparse path in reach of every mesh prompt; below it the layers run
// dense, which the kernels' full-list equivalence makes bit-identical.
// --qwen4 is the full qwen4_exp shape: QSA + hyper-connections + the PLE
// n-gram table + MoE with a gated shared expert.
const QWEN4 = has('qwen4');
const QSA = has('qsa') || QWEN4;
// --ple puts the n-gram lookup injection on linear block 1 (qwen4's shape)
// and writes a tiny ple.bin beside the weights.
const PLE = has('ple') || QWEN4;
const HYBRID = has('hybrid') || QSA || PLE;
// Gated DeltaNet's widths. `valueDim` is `hidden` so out_proj is square, and
// nV/nK is the value-head repeat factor the kernels expect.
const LIN_DV = num('linear-head-dim', 16);
const LIN_NV = num('linear-value-heads', HIDDEN / LIN_DV);
const LIN_NK = num('linear-key-heads', Math.max(1, LIN_NV / 2));
const LIN_K4 = num('linear-conv', 4);
// The indexer's shape: a tiny MQA scorer (one shared key).
const IX_NH     = num('indexer-heads', 2);
const IX_D      = num('indexer-dim', 16);
const IX_BUDGET = num('indexer-budget', 8);
const IX_RATIO  = num('indexer-ratio', 4);

// --hc gives the residual stream HC_COUNT parallel streams (qwen4's gated
// residual): the two per-block norms disappear into the hyper-connection
// sites, client.bin carries the top-level mixer instead of `norm`, and every
// boundary row is hidden * HC_COUNT wide.
const HC       = has('hc') || QWEN4;
const HC_COUNT = num('hc-count', 2);
const HC_RANK  = num('hc-lowrank', 8);
const HC_W     = HIDDEN * HC_COUNT;

// A mixture-of-experts FFN on every block (composes with --hybrid): a router
// picks MOE_TOPK of MOE_EXP experts per row, each a small SwiGLU, and
// --moe-shared adds a gated shared expert, which is qwen3_next's shape
// (qwen3_moe has none). Expert tables go to block_NN.experts.bin in the
// per-expert record format tools/convert_hf.py writes, so the loader's and
// the offload tiers' record paths are both exercised.
const MOE       = has('moe') || QWEN4;
// --attn-bias: a bias on q, k and v (Qwen2's attention), plain blocks only.
const ATTN_BIAS = has('attn-bias') && !HYBRID;
const MOE_EXP   = num('moe-experts', 8);
const MOE_TOPK  = num('moe-topk', 2);
const MOE_INTER = num('moe-inter', HIDDEN / 2);
const MOE_SHARED = has('moe-shared') || QWEN4;
const EXPERT_ALIGN = 4096;

// Doubled under --hc: the hyper-connection mix norms the streams and halves
// them through its sigmoid gates, and writes at the plain scales never
// override the shifted-head default walk (every reply identical — the
// reference scenario's quality gates catch it). Louder still with --moe on
// top, whose expert writes otherwise drown the attention signal that carries
// the prefix (the harness's PROBE gate).
const ATTN_SCALE = num('attn-scale', HC ? (MOE ? 1.8 : 1.2) : 0.6);
const MLP_SCALE  = num('mlp-scale', HC ? 0.6 : 0.25);
// How peaked attention is. Random q/k projections give scores of order 1, so
// the softmax is nearly flat and the attention output is close to an average
// over the prefix, which is almost the same vector for any prefix. The reply
// would then depend only on the last token, and a peer answering from another
// chat's KV cache would produce the same tokens. Scaling q and k up peaks the
// softmax, so attention picks out one earlier position, and which one depends
// on the context. The harness asserts this (see its PROBE).
const QK_SCALE = num('qk-scale', 4);

// --- Numbers ---

// xorshift32, the generator tools/mesh.test.mjs seeds its soak from. One
// integer seed reproduces the whole file.
function rng(seed) {
    let s = seed >>> 0 || 1;
    return () => {
        s ^= s << 13; s >>>= 0;
        s ^= s >>> 17;
        s ^= s << 5; s >>>= 0;
        return s / 0x100000000;
    };
}

const rand = rng(SEED);

// Box-Muller. Gaussian, not uniform, because a uniform [-a, a] weight matrix
// has a sample mean far enough from zero to bias every projection the same
// way. That pushes the model toward emitting one token, and a reference
// sequence of one repeated id would make the harness's assertions pass
// trivially.
function normal(std) {
    const u = Math.max(rand(), 1e-12), v = rand();
    return std * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

const gaussian = (n, std) => {
    const a = new Float32Array(n);
    for (let i = 0; i < n; i++) a[i] = normal(std);
    return a;
};

const ones = (n) => new Float32Array(n).fill(1);

// `n` rows of `dim`, each scaled to the same norm. Used for the embedding and
// the LM head. With unequal norms, the longest head row wins the argmax for
// almost every input, and a model that emits one token cannot distinguish a
// working mesh from a broken one. With equal norms no token is favoured.
function unitRows(n, dim, scale = 1) {
    const a = new Float32Array(n * dim);
    for (let r = 0; r < n; r++) {
        let sum = 0;
        for (let i = 0; i < dim; i++) { const v = normal(1); a[r * dim + i] = v; sum += v * v; }
        const k = scale / Math.sqrt(sum || 1);
        for (let i = 0; i < dim; i++) a[r * dim + i] *= k;
    }
    return a;
}

// --- The .bin format ---

// A file is its tensors concatenated, and the manifest gives each tensor's
// offset. Every tensor is a whole number of f32s, so offsets are f32-aligned,
// which loader.js's alignment check requires.
function binFile(tensors) {
    const entries = [];
    let offset = 0;
    for (const { name, shape, data } of tensors) {
        entries.push({ name, shape, offset, size: data.byteLength, dtype: 'f32' });
        offset += data.byteLength;
    }
    const buf = Buffer.allocUnsafe(offset);
    let at = 0;
    for (const { data } of tensors) {
        Buffer.from(data.buffer, data.byteOffset, data.byteLength).copy(buf, at);
        at += data.byteLength;
    }
    return { buf, entries };
}

// --- The tokenizer ---

// OpenAI's bytes_to_unicode, the table web/model/tokenizer.js also builds.
// Duplicated, not imported, because that module is a browser module that
// fetches its vocabulary, and this script writes one.
function byteEncoder() {
    const bs = [];
    for (let b = 0x21; b <= 0x7e; b++) bs.push(b);
    for (let b = 0xa1; b <= 0xac; b++) bs.push(b);
    for (let b = 0xae; b <= 0xff; b++) bs.push(b);
    const cs = bs.slice();
    const present = new Set(bs);
    let n = 0;
    for (let b = 0; b < 256; b++) if (!present.has(b)) { bs.push(b); cs.push(256 + n++); }
    const enc = new Array(256);
    for (let i = 0; i < bs.length; i++) enc[bs[i]] = String.fromCodePoint(cs[i]);
    return enc;
}

// Byte-level with an empty merge list: every byte is its own token. The
// harness needs `decode(encode(s)) === s` and every id to be inside the
// vocabulary the LM head is sized for. It does not need merges.
//
// The four ChatML specials are real added_tokens, so web/prompt.js's 'chatml'
// wrapper and its stop-sequence regex match and the turn-boundary code is
// tested.
function tokenizer() {
    const enc = byteEncoder();
    const vocab = {};
    enc.forEach((ch, b) => { vocab[ch] = b; });

    const specials = ['<|im_start|>', '<|im_end|>', '<|endoftext|>'];
    const added_tokens = specials.map((content, i) => ({
        id: 256 + i, content, special: true,
        single_word: false, lstrip: false, rstrip: false, normalized: false,
    }));
    for (const a of added_tokens) vocab[a.content] = a.id;

    return {
        json: {
            version: '1.0',
            added_tokens,
            normalizer: null,
            // A bare ByteLevel, the simplest shape readPreTokenizer accepts.
            // The GPT-2 split regex applies, as in the production encoder.
            pre_tokenizer: { type: 'ByteLevel', add_prefix_space: false,
                             trim_offsets: true, use_regex: true },
            post_processor: null,
            decoder: { type: 'ByteLevel', add_prefix_space: false, trim_offsets: true },
            model: { type: 'BPE', dropout: null, unk_token: null,
                     continuing_subword_prefix: null, end_of_word_suffix: null,
                     fuse_unk: false, byte_fallback: false,
                     vocab, merges: [] },
        },
        // Exactly the number of entries, not rounded up. With a head wider
        // than the tokenizer, the model can sample an id that has no token,
        // and web/model/tokenizer.js's decode() throws `unknown id N`, which
        // looks like a mesh failure. At vocab 320 with 259 entries, two of
        // three weight seeds sampled an unmapped id within a dozen tokens.
        size: Object.keys(vocab).length,
        eos: 257,          // <|im_end|>
        bos: 256,          // <|im_start|>
    };
}

// --- Writing it out ---

const tk = tokenizer();
const VOCAB = tk.size;
const H = HIDDEN, qDim = N_HEAD * HEAD_DIM, kvDim = N_KV * HEAD_DIM;

if (qDim !== H) {
    console.error(`n_head*head_dim (${qDim}) != hidden (${H}): web/model/model.js's ` +
        `checkDims() rejects that for a non-hybrid checkpoint`);
    process.exit(1);
}
if (HEAD_DIM % 2) {
    console.error(`head_dim ${HEAD_DIM} must be even for RoPE's split-half pairing`);
    process.exit(1);
}
if (N_HEAD % N_KV) {
    console.error(`n_head ${N_HEAD} is not divisible by n_kv_head ${N_KV}`);
    process.exit(1);
}

mkdirSync(`${OUT}/tokenizer`, { recursive: true });

const files = {};
const write = (name, tensors) => {
    const { buf, entries } = binFile(tensors);
    writeFileSync(`${OUT}/${name}`, buf);
    files[name] = entries;
    return buf.length;
};

// 1/sqrt(fan_in) on every projection, which keeps the residual stream from
// vanishing or saturating through eight blocks.
const proj = (out, inn, scale = 1) => gaussian(out * inn, scale / Math.sqrt(inn));

// The two projections that write into the residual stream. Each has its own
// scale, and both are damped by 1/sqrt(2L), as in GPT-2's initialization.
//
// A greedy decode is an argmax, so the reply is a deterministic walk of the
// map `next = f(context)`. The harness checks that every arrangement of peers
// walks the same path, which is only meaningful if the path is long and
// depends on the context. Undamped, eight blocks of random weights add noise
// with a large constant component, one head row wins every argmax, and the
// model emits the same id repeatedly. Damped too much, the residual is only
// the embedding, f depends on the last token alone, and a corrupted KV cache
// would produce the same tokens, so the harness could not detect it.
//
// Attention is therefore kept strong enough to carry the prefix, and the MLP
// is scaled down to keep its mean out of the residual.
// tools/mesh.gpu.test.mjs asserts both properties (varied tokens, and
// different prompts diverging).
const attnOut = (out, inn) => proj(out, inn, ATTN_SCALE / Math.sqrt(2 * N_LAYER));
const mlpOut  = (out, inn) => proj(out, inn, MLP_SCALE / Math.sqrt(2 * N_LAYER));

const wte = unitRows(VOCAB, H);

let bytes = 0;
bytes += write('client.bin', [
    { name: 'wte',  shape: [VOCAB, H], data: wte },
    ...(HC ? [
        { name: 'mixer_norm', shape: [HC_W],          data: ones(HC_W) },
        { name: 'mixer_down', shape: [HC_RANK, HC_W], data: proj(HC_RANK, HC_W) },
        { name: 'mixer_up',   shape: [HC_W, HC_RANK], data: proj(HC_W, HC_RANK) },
    ] : [
        { name: 'norm', shape: [H], data: ones(H) },
    ]),
]);
// The LM head is the embedding shifted by one row. This part of the model is
// not random.
//
// A greedy decode walks `next = f(context)`. With a random head, f has an
// attractor: one id wins the argmax from almost every context, the walk
// reaches it within two or three steps, and the reply is one token repeated.
// This happens at every scale: the residual's constant component decides the
// argmax, and damping the blocks enough to remove the constant leaves f
// depending only on the last token.
//
// With the shifted head, f is close to a permutation, which has cycles and no
// attractor. Here it is one cycle over the whole vocabulary. When the residual
// is dominated by the current token's embedding, logit j is
// <wte[(j+1) % V], h> ~= <wte[j+1], wte[t]>, which is 1 at j = t-1 and
// ~1/sqrt(hidden) elsewhere, so the model counts down through the vocabulary
// and emits V distinct tokens before repeating.
//
// The blocks add the context dependence: their output carries the whole prefix
// through attention, and where it is large enough to overcome that margin it
// changes the next token. The reply is long and varied because of the shift,
// and depends on the whole context because of the blocks.
// tools/mesh.gpu.test.mjs's oracle needs both properties and asserts them.
const shifted = (rows, n, dim) => {
    const out = new Float32Array(n * dim);
    for (let r = 0; r < n; r++) {
        out.set(rows.subarray(((r + 1) % n) * dim, ((r + 1) % n) * dim + dim), r * dim);
    }
    return out;
};

bytes += write('lm_head.bin', [
    { name: 'lm_head', shape: [VOCAB, H], data: shifted(wte, VOCAB, H) },
]);

// Which kind each block is. A hybrid checkpoint runs Gated DeltaNet on most
// layers and full attention on every fourth, which is how Qwen3.5-4B and
// Qwen3.8-27B are published (`...F...F...`). Most ranges a peer can claim are
// therefore mixed, which is the case worth testing.
const LAYER_TYPES = HYBRID
    ? Array.from({ length: N_LAYER }, (_, i) =>
        (i % 4 === 3 ? (QSA ? 'indexed_attention' : 'full_attention') : 'linear_attention'))
    : null;

// A depthwise causal conv that mostly passes the current row through: the last
// tap is the current token (output[t] reads x[t-K+1..t]), so weight it 1 and
// leave the history taps small. An all-random conv of width 4 attenuates the
// signal the recurrence is supposed to carry.
const convW = (dim, k) => {
    const a = new Float32Array(dim * k);
    for (let r = 0; r < dim; r++) {
        for (let j = 0; j < k; j++) a[r * k + j] = j === k - 1 ? 1 : normal(0.1);
    }
    return a;
};

// A_log and dt_bias, concatenated as the converter packs them
// (tools/convert_hf.py's linear_attn_layer_tensors). The decay per token is
// `g = exp(-exp(A_log) * softplus(a + dt_bias))`, and with `a` near zero that
// is exp(-exp(A_log) * 0.693). A_log -3 gives g ~= 0.966: the state remembers
// a few dozen tokens, so the reply depends on the prefix, which is what the
// GPU suite's oracle checks and what a shared snapshot has to reproduce.
const gateParams = (nV) => {
    const a = new Float32Array(2 * nV);
    for (let i = 0; i < nV; i++) { a[i] = -3; a[nV + i] = 0; }
    return a;
};

const linKeyDim = LIN_NK * LIN_DV, linValueDim = LIN_NV * LIN_DV;

// --- MoE: the router rows and the experts record file ---

// The experts manifest section convert_hf.py also writes: per block, the
// record geometry and each slice's offset within one record. Slices here are
// f32 (the fixture is f32 end to end); the converter writes q8 ones with the
// same field names plus group/scales_offset/scales_size.
const expertsManifest = {};

// Routing must vary with the token, or every row would pick the same experts
// and the untaken experts' weights would be dead weight no test can catch.
// Router logits of order a few means the top-2 set changes across tokens.
const ROUTE_SCALE = 4;

function writeExperts(blockName) {
    const slices = [];
    let at = 0;
    const slice = (name, rows, cols) => {
        slices.push({ name, shape: [rows, cols], dtype: 'f32', offset: at,
                      size: rows * cols * 4 });
        at += rows * cols * 4;
    };
    slice('gate', MOE_INTER, H);
    slice('up',   MOE_INTER, H);
    slice('down', H, MOE_INTER);
    const recordBytes = Math.ceil(at / EXPERT_ALIGN) * EXPERT_ALIGN;

    const buf = Buffer.alloc(MOE_EXP * recordBytes);
    for (let e = 0; e < MOE_EXP; e++) {
        const tensors = {
            gate: proj(MOE_INTER, H),
            up:   proj(MOE_INTER, H),
            down: mlpOut(H, MOE_INTER),
        };
        for (const sl of slices) {
            const a = tensors[sl.name];
            Buffer.from(a.buffer, a.byteOffset, a.byteLength)
                .copy(buf, e * recordBytes + sl.offset);
        }
    }
    const file = `${blockName}.experts.bin`;
    writeFileSync(`${OUT}/${file}`, buf);
    expertsManifest[blockName] = {
        file, experts: MOE_EXP, record_bytes: recordBytes, align: EXPERT_ALIGN,
        size: buf.length, slices,
    };
    return buf.length;
}

// The MoE replacement for a block's FFN tensor list: the router (with the
// shared expert's gate row appended when gated) and the shared expert.
const moeFfnTensors = () => [
    { name: 'router', shape: [MOE_EXP + (MOE_SHARED ? 1 : 0), H],
      data: proj(MOE_EXP + (MOE_SHARED ? 1 : 0), H, ROUTE_SCALE) },
    ...(MOE_SHARED ? [
        { name: 'shared_gate_proj', shape: [MOE_INTER, H], data: proj(MOE_INTER, H) },
        { name: 'shared_up_proj',   shape: [MOE_INTER, H], data: proj(MOE_INTER, H) },
        { name: 'shared_down_proj', shape: [H, MOE_INTER], data: mlpOut(H, MOE_INTER) },
    ] : []),
];

// --- PLE: the n-gram table and the injection tensors on block PLE_LAYER ---
// The hash geometry is the fixture's to choose (the manifest drives
// everything): small prime head vocabularies, and one multiplier past 2^53 so
// the BigInt hash path is load-bearing here too. Rows are f32 records, as
// convert_hf.py writes for an f32 build.
const PLE_LAYER = 1;
const PLE_WIDTH = 16;
const PLE_HEADS = 4;                               // (ngram 3 - 1) x 2 per order
const PLE_DIM   = PLE_WIDTH * PLE_HEADS;
const PLE_VOCABS  = [29, 31, 37, 41];
const PLE_OFFSETS = PLE_VOCABS.map((_, i) => PLE_VOCABS.slice(0, i).reduce((a, b) => a + b, 0));
const PLE_ROWS    = PLE_VOCABS.reduce((a, b) => a + b, 0);
const PLE_MULT    = ['14588517997587087', '8329271297290853', '7461193897124281'];

function writePle() {
    const table = gaussian(PLE_ROWS * PLE_WIDTH, 0.5);
    writeFileSync(`${OUT}/ple.bin`, Buffer.from(table.buffer));
    return table.byteLength;
}

const pleTensors = () => [
    { name: 'ple_key',        shape: [HC_W, PLE_DIM], data: proj(HC_W, PLE_DIM) },
    { name: 'ple_value',      shape: [H, PLE_DIM],    data: mlpOut(H, PLE_DIM) },
    { name: 'ple_norm_key',   shape: [HC_W],          data: ones(HC_W) },
    { name: 'ple_norm_query', shape: [HC_W],          data: ones(HC_W) },
    { name: 'ple_norm_conv',  shape: [HC_W],          data: ones(HC_W) },
    { name: 'ple_conv',       shape: [HC_W, 4],       data: gaussian(HC_W * 4, 0.3) },
];

if (PLE) bytes += writePle();

// One block's two hyper-connection sites. The norms are ones ((1+w) with
// w = 0, as the converter folds); the mix sandwich at scale 1 keeps the
// sigmoid gates near one half, and the inject rows near today's residual
// write (2*sigmoid ~ 1).
const hcSiteTensors = () => ['attn', 'mlp'].flatMap((site) => [
    { name: `hc_${site}_norm`,   shape: [HC_W],          data: ones(HC_W) },
    { name: `hc_${site}_down`,   shape: [HC_RANK, HC_W], data: proj(HC_RANK, HC_W) },
    { name: `hc_${site}_up`,     shape: [HC_W, HC_RANK], data: proj(HC_W, HC_RANK) },
    { name: `hc_${site}_inject`, shape: [HC_COUNT, HC_W], data: proj(HC_COUNT, HC_W) },
]);

// The QSA indexer's tensors, on every indexed_attention block. The fused
// projection is peaked like q/k so the block scores spread apart and the
// selection depends on the context, which the harness's PROBE needs.
const indexerTensors = () => [
    { name: 'indexer_qk_proj', shape: [(IX_NH + 1) * IX_D, H],
      data: proj((IX_NH + 1) * IX_D, H, QK_SCALE) },
    { name: 'indexer_q_norm', shape: [IX_D], data: ones(IX_D) },
    { name: 'indexer_k_norm', shape: [IX_D], data: ones(IX_D) },
];

for (let i = 0; i < N_LAYER; i++) {
    const fn = `block_${String(i).padStart(2, '0')}.bin`;
    if (LAYER_TYPES?.[i] === 'linear_attention') {
        // Names and shapes from web/model/loader.js's linearAttnBlockShapes().
        // q and k are l2-normalised per head by the kernel, so their scale
        // does not matter; b and a are kept small so beta ~= 0.5 and the decay
        // stays near the gate_params value above.
        bytes += write(fn, [
            ...(HC ? [] : [
                { name: 'input_layernorm',          shape: [H], data: ones(H) },
                { name: 'post_attention_layernorm', shape: [H], data: ones(H) },
            ]),
            ...(HC ? hcSiteTensors() : []),
            ...(PLE && i === PLE_LAYER ? pleTensors() : []),
            { name: 'in_proj_q',   shape: [linKeyDim, H],   data: proj(linKeyDim, H, QK_SCALE) },
            { name: 'in_proj_k',   shape: [linKeyDim, H],   data: proj(linKeyDim, H, QK_SCALE) },
            { name: 'in_proj_v',   shape: [linValueDim, H], data: proj(linValueDim, H) },
            { name: 'in_proj_z',   shape: [linValueDim, H], data: proj(linValueDim, H) },
            { name: 'in_proj_b',   shape: [LIN_NV, H],      data: proj(LIN_NV, H, 0.5) },
            { name: 'in_proj_a',   shape: [LIN_NV, H],      data: proj(LIN_NV, H, 0.5) },
            { name: 'conv1d_q',    shape: [linKeyDim, LIN_K4],   data: convW(linKeyDim, LIN_K4) },
            { name: 'conv1d_k',    shape: [linKeyDim, LIN_K4],   data: convW(linKeyDim, LIN_K4) },
            { name: 'conv1d_v',    shape: [linValueDim, LIN_K4], data: convW(linValueDim, LIN_K4) },
            { name: 'gate_params', shape: [2 * LIN_NV],     data: gateParams(LIN_NV) },
            { name: 'gated_norm',  shape: [LIN_DV],         data: ones(LIN_DV) },
            { name: 'out_proj',    shape: [H, linValueDim], data: attnOut(H, linValueDim) },
            ...(MOE ? moeFfnTensors() : [
                { name: 'gate_proj', shape: [FFN, H], data: proj(FFN, H) },
                { name: 'up_proj',   shape: [FFN, H], data: proj(FFN, H) },
                { name: 'down_proj', shape: [H, FFN], data: mlpOut(H, FFN) },
            ]),
        ]);
        if (MOE) bytes += writeExperts(`block_${String(i).padStart(2, '0')}`);
        continue;
    }
    bytes += write(fn, [
        ...(HC ? [] : [{ name: 'input_layernorm', shape: [H], data: ones(H) }]),
        ...(HC ? hcSiteTensors() : []),
        { name: 'q_proj',                   shape: [qDim, H],   data: proj(qDim, H, QK_SCALE) },
        { name: 'k_proj',                   shape: [kvDim, H],  data: proj(kvDim, H, QK_SCALE) },
        { name: 'v_proj',                   shape: [kvDim, H],  data: proj(kvDim, H) },
        { name: 'o_proj',                   shape: [H, qDim],   data: attnOut(H, qDim) },
        ...(HC ? [] : [{ name: 'post_attention_layernorm', shape: [H], data: ones(H) }]),
        ...(MOE ? moeFfnTensors() : [
            { name: 'gate_proj', shape: [FFN, H],  data: proj(FFN, H) },
            { name: 'up_proj',   shape: [FFN, H],  data: proj(FFN, H) },
            { name: 'down_proj', shape: [H, FFN],  data: mlpOut(H, FFN) },
        ]),
        // A hybrid checkpoint's full_attention blocks are gated and
        // QK-normalised (loader.js's fullAttnBlockShapes). `attn_gate` goes
        // through sigmoid and multiplies the attention output, so a zero-mean
        // gate leaves about half of it: scaled like any other projection.
        ...(HYBRID ? [
            { name: 'attn_gate', shape: [qDim, H],     data: proj(qDim, H) },
            { name: 'q_norm',    shape: [HEAD_DIM],    data: ones(HEAD_DIM) },
            { name: 'k_norm',    shape: [HEAD_DIM],    data: ones(HEAD_DIM) },
        ] : []),
        ...(LAYER_TYPES?.[i] === 'indexed_attention' ? indexerTensors() : []),
        // Large enough to move the scores: a bias the forward pass dropped
        // would change the tokens the mesh test compares.
        ...(ATTN_BIAS ? [
            { name: 'q_bias', shape: [qDim],  data: gaussian(qDim, 0.5) },
            { name: 'k_bias', shape: [kvDim], data: gaussian(kvDim, 0.5) },
            { name: 'v_bias', shape: [kvDim], data: gaussian(kvDim, 0.5) },
        ] : []),
    ]);
    if (MOE) bytes += writeExperts(`block_${String(i).padStart(2, '0')}`);
}

const manifest = {
    model: `tiny-test-${N_LAYER}L-${H}h${HYBRID ? '-hybrid' : ''}${MOE ? '-moe' : ''}`,
    arch: 'llama',
    hidden: H,
    n_layer: N_LAYER,
    n_head: N_HEAD,
    n_kv_head: N_KV,
    head_dim: HEAD_DIM,
    group: N_HEAD / N_KV,
    ffn: FFN,
    vocab: VOCAB,
    n_pos: N_POS,
    rms_eps: 1e-5,
    ...(ATTN_BIAS ? { attn_bias: true } : {}),
    rope_theta: 10000.0,
    norm: 'rmsnorm',
    act: 'silu',
    layout: 'row_major',
    weight_layout: 'out_in',
    dtype: 'f32',
    tied_lm_head: false,
    chat_format: 'chatml',
    bos_token_id: tk.bos,
    eos_token_id: tk.eos,
    // A hybrid checkpoint. loader.js reads `layer_types` to decide each
    // block's kind, and the `linear_*` widths to size the recurrent state.
    ...(MOE && {
        moe_num_experts: MOE_EXP,
        moe_top_k: MOE_TOPK,
        moe_intermediate_size: MOE_INTER,
        moe_norm_topk: true,
        ...(MOE_SHARED && { moe_shared_expert_intermediate_size: MOE_INTER,
                            moe_shared_gate: true }),
        moe_layers: Array.from({ length: N_LAYER }, (_, i) => i),
        experts: expertsManifest,
    }),
    ...(HYBRID && {
        layer_types: LAYER_TYPES,
        linear_num_key_heads: LIN_NK,
        linear_num_value_heads: LIN_NV,
        linear_key_head_dim: LIN_DV,
        linear_value_head_dim: LIN_DV,
        linear_conv_kernel_dim: LIN_K4,
    }),
    ...(QSA && {
        indexer: { n_heads: IX_NH, kv_heads: 1, head_dim: IX_D,
                   budget: IX_BUDGET, ratio: IX_RATIO },
    }),
    ...(HC && {
        hc: { count: HC_COUNT, lowrank: HC_RANK },
    }),
    ...(PLE && {
        ple: { file: 'ple.bin', rows: PLE_ROWS, width: PLE_WIDTH, dtype: 'f32',
               multipliers: PLE_MULT, head_offsets: PLE_OFFSETS,
               head_vocab_sizes: PLE_VOCABS, ngram_size: 3, heads_per_ngram: 2,
               embed_dim: PLE_DIM, conv_kernel: 4, dilation: 3, layer: PLE_LAYER,
               eos_token_id: tk.eos },
    }),
    // Not read by any code. Records how this checkpoint was generated.
    generated_by: `tools/tinymodel.mjs --seed ${SEED}${HYBRID ? ' --hybrid' : ''}`
        + `${QWEN4 ? ' --qwen4' : ''}${QSA && !QWEN4 ? ' --qsa' : ''}`
        + `${HC ? ` --hc --hc-count ${HC_COUNT}` : ''}${PLE && !QWEN4 ? ' --ple' : ''}`
        + `${MOE ? ` --moe --moe-experts ${MOE_EXP} --moe-topk ${MOE_TOPK}` : ''}`
        + `${MOE_SHARED ? ' --moe-shared' : ''}`,
    files,
};

writeFileSync(`${OUT}/manifest.json`, `${JSON.stringify(manifest, null, 1)}\n`);
writeFileSync(`${OUT}/tokenizer/tokenizer.json`, `${JSON.stringify(tk.json)}\n`);

const kinds = LAYER_TYPES
    ? ` (${LAYER_TYPES.filter((k) => k === 'linear_attention').length} linear, `
        + `${LAYER_TYPES.filter((k) => k !== 'linear_attention').length} ${QSA ? 'indexed' : 'full'})` : '';
const moeDesc = MOE ? `, ${MOE_EXP} experts top-${MOE_TOPK}${MOE_SHARED ? '+shared' : ''}` : '';
console.log(`${OUT}: ${manifest.model}, ${N_LAYER} blocks${kinds}${moeDesc} over ${N_LAYER + 2} positions, ` +
    `vocab ${VOCAB}, ${(bytes / 1024).toFixed(0)} KiB of weights (seed ${SEED})`);
