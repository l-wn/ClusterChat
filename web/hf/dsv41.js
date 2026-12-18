// DeepSeek V4.1 (deepseek_v41): its config and tensors checked, and its
// checkpoint described as ClusterChat files, the way ingest.js does for the
// Qwen families. docs/deepseek-v41.md is the spec; tools/dsv41_ref.py the
// reference the converted bytes are checked against
// (tools/dsv41_convert_check.py).
//
// The release is quantized-only, and two of its formats are kept apart:
//   - dense linears are FP8 e4m3 with an e8m0 scale per 32x32 block. They are
//     widened to f32 (exact) and stored as the build's dtype: q8 requantizes
//     them, f32 keeps them exact.
//   - routed experts are MXFP4: packed e2m1 (low nibble first) with an e8m0
//     scale per 32 along K. They are copied as they are into expert records
//     (stored dtype 'mxfp4') in every build; the kernels read them natively.
// The Engram tables (2 x ~100 GB of fp8 rows) are not converted at all: the
// manifest says where each one lies in its shard, and its rows are read from
// there a token at a time.
//
// Text only: the vision tower and the image routing bias (gate.bias_vl) are
// dropped.
//
// The DSpark draft head (mtp.0 .. mtp.{n-1}, the release's speculative
// drafter) is described when the config enables it (dspark_block_size > 0):
// its stages' dense tensors in mtp.bin, each named `mtp.<s>.<block name>`,
// and each stage's routed experts in mtp.<s>.experts.bin. Like the Qwen MTP
// head it is optional: a checkpoint whose draft tensors are incomplete still
// converts, with a warning and no drafter. Files are produced on demand
// (source.js), so only the peer that loads the drafter (the head peer) ever
// reads the mtp shards.

import { engramPrimes, engramOffsets, engramMultipliers } from '../engram-params.js';
import { EXPERT_ALIGN, RecipeError, Recipes, layout, validate } from './ingest.js';

export const DSV41_TYPES = ['deepseek_v41', 'deepseek_v41_text'];
export const isDsv41 = (type) => DSV41_TYPES.includes(type);

// The one quantization_config this family converts, exactly.
export const DSV41_QUANT = { quant_method: 'fp8', activation_scheme: 'dynamic', weight_block_size: [32, 32],
                             scale_fmt: 'ue8m0', expert_dtype: 'fp4' };
export function quantProblem(q) {
    const want = JSON.stringify(Object.entries(DSV41_QUANT).sort());
    return q && typeof q === 'object' && JSON.stringify(Object.entries(q).sort()) === want ? null
        : `quantization_config ${JSON.stringify(q)}: DeepSeek V4.1 converts only from the release's ` +
          `${JSON.stringify(DSV41_QUANT)}`;
}

// text_config keys this family reads (config.js asks for them by family, so
// a Qwen config carrying one is still refused as unknown).
export const DSV41_READ = new Set([
    'qk_rope_head_dim', 'q_lora_rank', 'o_lora_rank', 'o_groups', 'swiglu_limit', 'n_routed_experts',
    'n_shared_experts', 'scoring_func', 'topk_method', 'routed_scaling_factor', 'sliding_window',
    'compress_ratios', 'compress_rope_theta', 'kv_source_layer_ids', 'index_source_layer_ids',
    'index_n_heads', 'index_head_dim', 'index_topk', 'candidate_source_layer_id', 'candidate_topk_blocks',
    'candidate_block_size', 'hc_mult', 'hc_sinkhorn_iters', 'hc_eps', 'engram_layer_ids',
    'engram_num_embeddings', 'engram_max_ngram_size', 'engram_vocab_size', 'engram_n_heads',
    'engram_head_dim', 'engram_pad_token_id', 'engram_compressed_vocab_size',
    // The draft head (DSpark, under mtp.*): its stages are converted to mtp.bin.
    'num_nextn_predict_layers', 'dspark_block_size', 'dspark_noise_token_id', 'dspark_target_layer_ids',
    'dspark_markov_rank', 'dspark_n_routed_experts', 'dspark_num_experts_per_tok',
]);
const YARN_KEYS = ['rope_type', 'factor', 'beta_fast', 'beta_slow', 'original_max_position_embeddings'];

const NEEDED = ['vocab_size', 'hidden_size', 'num_hidden_layers', 'num_attention_heads', 'num_key_value_heads',
    'head_dim', 'qk_rope_head_dim', 'q_lora_rank', 'o_lora_rank', 'o_groups', 'moe_intermediate_size',
    'n_routed_experts', 'n_shared_experts', 'num_experts_per_tok', 'routed_scaling_factor', 'swiglu_limit',
    'rms_norm_eps', 'rope_theta', 'rope_scaling', 'max_position_embeddings', 'sliding_window',
    'compress_ratios', 'compress_rope_theta', 'kv_source_layer_ids', 'index_source_layer_ids', 'index_n_heads',
    'index_head_dim', 'index_topk', 'candidate_source_layer_id', 'candidate_topk_blocks', 'candidate_block_size',
    'hc_mult', 'hc_sinkhorn_iters', 'hc_eps', 'engram_layer_ids', 'engram_num_embeddings',
    'engram_max_ngram_size', 'engram_vocab_size', 'engram_n_heads', 'engram_head_dim', 'engram_pad_token_id',
    'engram_compressed_vocab_size'];

const int = (v) => Number.isSafeInteger(v);
const ascending = (a) => a.every((v, i) => i === 0 || v > a[i - 1]);

// Every reason in the text config's values (the keys are config.js's).
export function configProblems(cfg) {
    const errs = [];
    const missing = NEEDED.filter((k) => cfg[k] == null);
    if (missing.length) return [`DeepSeek V4.1 config leaves out ${missing.join(', ')}`];
    const must = (cond, why) => { if (!cond) errs.push(why); };
    const n = cfg.num_hidden_layers;
    must((cfg.hidden_act ?? 'silu') === 'silu', `hidden_act ${cfg.hidden_act}: the experts are a clamped SwiGLU`);
    must(cfg.scoring_func === 'sqrtsoftplus', `scoring_func ${cfg.scoring_func}: the router kernel is sqrt(softplus)`);
    must(cfg.topk_method === 'noaux_tc', `topk_method ${cfg.topk_method}: the router selects on score + bias (noaux_tc)`);
    must(cfg.norm_topk_prob === true, 'norm_topk_prob must be true: the router renormalizes the top-k weights');
    must(cfg.n_shared_experts === 1, `n_shared_experts ${cfg.n_shared_experts}: one shared expert is implemented`);
    must(cfg.num_key_value_heads === 1, `num_key_value_heads ${cfg.num_key_value_heads}: the attention is MQA over one latent`);
    must(!cfg.attention_bias, 'attention_bias: the projections have no bias');
    must(cfg.hc_mult === 4, `hc_mult ${cfg.hc_mult}: the Sinkhorn kernel mixes 4 streams`);
    must(int(cfg.hc_sinkhorn_iters) && cfg.hc_sinkhorn_iters >= 1, 'hc_sinkhorn_iters must be a positive integer');
    must(cfg.qk_rope_head_dim % 2 === 0 && cfg.qk_rope_head_dim < cfg.head_dim,
        `qk_rope_head_dim ${cfg.qk_rope_head_dim}: an even part of head_dim ${cfg.head_dim}`);
    must((cfg.num_attention_heads * cfg.head_dim) % cfg.o_groups === 0, 'n_heads * head_dim must split into o_groups');
    for (const k of ['hidden_size', 'moe_intermediate_size', 'head_dim', 'q_lora_rank', 'engram_head_dim']) {
        must(cfg[k] % 32 === 0, `${k} ${cfg[k]} is not a multiple of 32, the FP8/FP4 scale block`);
    }
    must(cfg.num_experts_per_tok >= 1 && cfg.num_experts_per_tok <= cfg.n_routed_experts,
        `num_experts_per_tok ${cfg.num_experts_per_tok} outside [1, ${cfg.n_routed_experts}]`);
    must(cfg.n_routed_experts <= 1024, `n_routed_experts ${cfg.n_routed_experts} exceeds the route kernel's 1024`);
    for (const k of ['sliding_window', 'index_topk', 'index_n_heads', 'index_head_dim', 'candidate_topk_blocks',
                     'candidate_block_size']) must(int(cfg[k]) && cfg[k] > 0, `${k} must be a positive integer`);
    must(cfg.index_head_dim > cfg.qk_rope_head_dim, 'index_head_dim must hold the rope part');

    const rs = cfg.rope_scaling;
    if (!rs || typeof rs !== 'object' || rs.rope_type !== 'yarn') {
        errs.push(`rope_scaling ${JSON.stringify(rs)}: DeepSeek V4.1 applies YaRN on its compressed layers`);
    } else {
        const extra = Object.keys(rs).filter((k) => !YARN_KEYS.includes(k));
        const gone = YARN_KEYS.filter((k) => rs[k] == null);
        if (extra.length || gone.length) errs.push(`rope_scaling: YaRN needs exactly ${YARN_KEYS.join(', ')}`);
    }

    const ratios = cfg.compress_ratios;
    if (!Array.isArray(ratios) || ratios.length < n || !ratios.slice(0, n).every((r) => [0, 1, 2].includes(r))) {
        errs.push(`compress_ratios ${JSON.stringify(ratios)}: one of 0, 1, 2 per layer is implemented`);
        return errs;
    }
    const owners = cfg.kv_source_layer_ids, sources = cfg.index_source_layer_ids;
    const inRange = (a) => Array.isArray(a) && a.every((L) => int(L) && L >= 0 && L < n) && ascending(a);
    if (!inRange(owners) || !inRange(sources)) {
        errs.push('kv_source_layer_ids / index_source_layer_ids must be ascending layer indices');
        return errs;
    }
    for (let L = 0; L < n; L++) {
        if (!ratios[L]) continue;
        const own = owners.filter((o) => o <= L).at(-1), src = sources.filter((s) => s <= L).at(-1);
        if (own == null || ratios[own] !== ratios[L]) {
            errs.push(`layer ${L} (compress ratio ${ratios[L]}) has no compressed-KV owner of the same ratio before it`);
        }
        if (src == null || (own != null && src < own)) errs.push(`layer ${L} has no index source since its KV owner`);
    }
    for (const o of owners) {
        if (!ratios[o]) errs.push(`kv source ${o} has compress ratio 0`);
        if (!sources.includes(o)) errs.push(`kv source ${o} is not an index source: its indexer key would have no queries`);
    }
    for (const s of sources) if (!ratios[s]) errs.push(`index source ${s} has compress ratio 0`);
    must(sources.includes(cfg.candidate_source_layer_id), `candidate_source_layer_id ${cfg.candidate_source_layer_id} is not an index source`);

    const eng = cfg.engram_layer_ids;
    if (!Array.isArray(eng) || !eng.every((L) => int(L) && L >= 0 && L < n) || !ascending(eng)
        || !Array.isArray(cfg.engram_num_embeddings) || cfg.engram_num_embeddings.length !== eng.length) {
        errs.push('engram_layer_ids / engram_num_embeddings: one table size per ascending layer');
    }
    must(int(cfg.engram_max_ngram_size) && cfg.engram_max_ngram_size >= 2, 'engram_max_ngram_size must be >= 2');
    must(int(cfg.engram_compressed_vocab_size) && cfg.engram_compressed_vocab_size >= 1, 'engram_compressed_vocab_size must be positive');
    return errs;
}

// The DSpark draft head's settings, or null when the config has none
// (dspark_block_size 0: any mtp.* tensors are then dropped unread). Expert
// counts of 0 fall back to the backbone's, as the release's ModelArgs does.
export function dsparkOf(cfg) {
    if (!cfg.dspark_block_size || !cfg.num_nextn_predict_layers) return null;
    return {
        stages: cfg.num_nextn_predict_layers, blockSize: cfg.dspark_block_size,
        noise: cfg.dspark_noise_token_id, targets: cfg.dspark_target_layer_ids ?? [],
        rank: cfg.dspark_markov_rank,
        nExp: cfg.dspark_n_routed_experts || cfg.n_routed_experts,
        K: cfg.dspark_num_experts_per_tok || cfg.num_experts_per_tok,
    };
}

// Every reason the config gives for not converting its draft head.
function dsparkConfigProblems(cfg, ds) {
    const errs = [];
    const must = (cond, why) => { if (!cond) errs.push(why); };
    const n = cfg.num_hidden_layers;
    must(int(ds.stages) && ds.stages >= 1, `num_nextn_predict_layers ${ds.stages} must be a positive integer`);
    must(int(ds.blockSize) && ds.blockSize >= 1, `dspark_block_size ${ds.blockSize} must be a positive integer`);
    must(int(ds.noise) && ds.noise >= 0 && ds.noise < cfg.vocab_size,
        `dspark_noise_token_id ${ds.noise} is not a token id`);
    must(Array.isArray(ds.targets) && ds.targets.length >= 1 && ascending(ds.targets)
        && ds.targets.every((L) => int(L) && L >= 0 && L < n),
        `dspark_target_layer_ids ${JSON.stringify(ds.targets)} must be ascending layer indices`);
    must(int(ds.rank) && ds.rank >= 1, `dspark_markov_rank ${ds.rank} must be a positive integer`);
    must(int(ds.nExp) && ds.nExp >= 1 && ds.nExp <= 1024, `dspark_n_routed_experts ${ds.nExp} outside [1, 1024]`);
    must(int(ds.K) && ds.K >= 1 && ds.K <= ds.nExp, `dspark_num_experts_per_tok ${ds.K} outside [1, ${ds.nExp}]`);
    // The stages are layers n .. n+stages-1 of compress_ratios: window-only.
    const r = cfg.compress_ratios.slice(n, n + ds.stages);
    must(r.length === ds.stages && r.every((x) => x === 0),
        `compress_ratios for the draft stages are ${JSON.stringify(r)}: DSpark stages are window-only (0)`);
    return errs;
}

// --- tensors ---

const DENSE = ['wq_a', 'wq_b', 'wkv', 'wo_a', 'wo_b'];
const EXPERT_MATS = ['w1', 'w2', 'w3'];
const fp8 = (m) => [`${m}.weight`, `${m}.scale`];

// The tensors layer L holds, as suffixes after `layers.L.`.
function layerSuffixes(cfg, L, { experts = true, nExp = cfg.n_routed_experts } = {}) {
    const ratio = cfg.compress_ratios[L];
    const out = ['attn_norm.weight', 'ffn_norm.weight',
        ...['attn', 'ffn'].flatMap((s) => ['fn', 'base', 'scale'].map((x) => `hc_${s}_${x}`)),
        'attn.attn_sink', 'attn.q_norm.weight', 'attn.kv_norm.weight', ...DENSE.flatMap((m) => fp8(`attn.${m}`)),
        'ffn.gate.weight', 'ffn.gate.bias', 'ffn.gate.bias_vl',
        ...EXPERT_MATS.flatMap((m) => fp8(`ffn.shared_experts.${m}`))];
    if (cfg.kv_source_layer_ids.includes(L)) {
        out.push('attn.compressor.wkv.weight', 'attn.compressor.norm.weight',
                 'attn.indexer.wk.weight', 'attn.indexer.k_norm.weight');
        if (ratio > 1) out.push('attn.compressor.wgate.weight');
    }
    if (cfg.index_source_layer_ids.includes(L)) {
        out.push(...fp8('attn.indexer.wq_b'), 'attn.indexer.weights_proj.weight');
    }
    if (cfg.engram_layer_ids.includes(L)) {
        out.push(...fp8('engram.embed'), 'engram.q_weight', 'engram.k_weight', ...fp8('engram.wkv'));
    }
    if (experts) {
        for (let e = 0; e < nExp; e++) out.push(...EXPERT_MATS.flatMap((m) => fp8(`ffn.experts.${e}.${m}`)));
    }
    return out;
}

// The tensors DSpark stage s holds, as suffixes after `mtp.s.`: a window-only
// block (no compressor, indexer or Engram) with the drafter's expert count,
// plus the input projection on the first stage and the heads on the last.
function stageSuffixes(cfg, ds, s) {
    const out = layerSuffixes(cfg, cfg.num_hidden_layers + s, { nExp: ds.nExp });
    if (s === 0) out.push(...fp8('main_proj'), 'main_norm.weight');
    if (s === ds.stages - 1) {
        out.push('norm.weight', 'markov_head.embed.weight', 'markov_head.head.weight', 'confidence_head.proj.weight');
    }
    return out;
}

// What is wrong with one layer's tensors (`got`, suffixes after `prefix`)
// against the ones it must hold (`want`): missing, extra, or stored as
// another dtype than the release's.
function suffixProblems(prefix, got, want, keys, label = prefix) {
    const errs = [];
    const clip = (list) => list.slice(0, 8).join(', ') + (list.length > 8 ? ', ...' : '');
    const missing = [...want].filter((s) => !got.has(s));
    const more = [...got].filter((s) => !want.has(s));
    if (missing.length) errs.push(`${label} is missing ${clip(missing)}`);
    if (more.length) errs.push(`${label} carries tensors the forward pass ignores: ${clip(more)}. Converting would silently drop them`);
    if (missing.length || more.length) return errs;
    for (const s of want) {
        const t = keys.get(`${prefix}.${s}`);
        const expert = /^ffn\.experts\.\d+\.w\d\.weight$/.test(s);
        const want8 = expert ? 'I8' : s.endsWith('.scale') ? 'F8_E8M0'
            : want.has(s.replace(/\.weight$/, '.scale')) && s.endsWith('.weight') ? 'F8_E4M3' : null;
        if (want8 ? t.dtype !== want8 : !FLOAT.has(t.dtype)) {
            errs.push(`${prefix}.${s} is stored as ${t.dtype}, expected ${want8 ?? 'a float'}`);
            break;
        }
    }
    return errs;
}

// The draft head's tensors by stage (suffixes after `mtp.s.`), and any
// mtp.* name outside a stage.
function mtpPresent(keys) {
    const stages = new Map();
    const stray = [];
    for (const k of keys.keys()) {
        if (!k.startsWith('mtp.')) continue;
        const m = /^mtp\.(\d+)\.(.+)$/.exec(k);
        if (!m) { stray.push(k); continue; }
        const s = Number(m[1]);
        if (!stages.has(s)) stages.set(s, new Set());
        stages.get(s).add(m[2]);
    }
    return { stages, stray };
}

// Top-level names the text model does not use: the vision tower and its
// image delimiters. The draft layers (mtp.*) are checked apart from the
// backbone: they are optional (describeDsv41 warns and leaves them out).
const DROP = [/^vision\./, /^aligner\./, /^image_(start|end|newline)$/, /^mtp\./];
const FLOAT = new Set(['F32', 'BF16', 'F16']);

// Every reason the tensors give for not running this checkpoint.
export function checkTensors(cfg, keys, dtype) {
    const errs = [];
    if (dtype === 'f16') errs.push('MoE expert kernels read f32, q8 or mxfp4 weights; use q8 (or f32)');
    const n = cfg.num_hidden_layers;
    const present = new Map();
    const orphans = [];
    for (const k of keys.keys()) {
        if (DROP.some((p) => p.test(k))) continue;
        const m = /^layers\.(\d+)\.(.+)$/.exec(k);
        if (m) {
            const L = Number(m[1]);
            if (!present.has(L)) present.set(L, new Set());
            present.get(L).add(m[2]);
        } else if (!['embed.weight', 'head.weight', 'norm.weight'].includes(k)) {
            orphans.push(k);
        }
    }
    for (const k of ['embed.weight', 'head.weight', 'norm.weight']) if (!keys.has(k)) errs.push(`checkpoint has no ${k}`);
    if (orphans.length) errs.push(`checkpoint carries tensors this converter doesn't recognize: ${orphans.slice(0, 10).join(', ')}`);
    const extra = [...present.keys()].filter((L) => L >= n);
    if (extra.length) errs.push(`checkpoint carries layers beyond num_hidden_layers (${n}): ${extra.slice(0, 8).join(', ')}`);
    for (let L = 0; L < n; L++) {
        errs.push(...suffixProblems(`layers.${L}`, present.get(L) ?? new Set(), new Set(layerSuffixes(cfg, L)), keys,
            `layer ${L}`));
    }
    return errs;
}

// Every reason the draft head cannot be converted (config, then tensors). An
// empty list means mtp.bin and the stages' expert files can be described.
export function dsparkProblems(cfg, keys) {
    const ds = dsparkOf(cfg);
    if (!ds) return [];
    const errs = dsparkConfigProblems(cfg, ds);
    if (errs.length) return errs;
    const { stages, stray } = mtpPresent(keys);
    if (stray.length) errs.push(`checkpoint carries draft tensors outside a stage: ${stray.slice(0, 8).join(', ')}`);
    const extra = [...stages.keys()].filter((s) => s >= ds.stages);
    if (extra.length) errs.push(`checkpoint carries draft stages beyond num_nextn_predict_layers (${ds.stages}): ${extra.join(', ')}`);
    for (let s = 0; s < ds.stages; s++) {
        errs.push(...suffixProblems(`mtp.${s}`, stages.get(s) ?? new Set(), new Set(stageSuffixes(cfg, ds, s)), keys));
    }
    return errs;
}

// --- the description ---

// The block file's dense tensors, in file order. FP8 linears follow the
// build's dtype; `f32` marks the 2-D tensors a q8 build keeps exact: each
// feeds a discrete choice (router, indexer) or every channel (the HC mixes,
// the compressor's gate, the Engram gate's query and key rows).
function blockSpecs(R, cfg, L, p = `layers.${L}`) {
    const w = (name, key, opts = {}) => ({ ...R.whole(name, key), ...opts });
    const specs = [
        w('attn_norm', `${p}.attn_norm.weight`), w('ffn_norm', `${p}.ffn_norm.weight`),
        ...['attn', 'ffn'].flatMap((s) => [w(`hc_${s}_fn`, `${p}.hc_${s}_fn`, { f32: true }),
            w(`hc_${s}_base`, `${p}.hc_${s}_base`), w(`hc_${s}_scale`, `${p}.hc_${s}_scale`)]),
        w('wq_a', `${p}.attn.wq_a.weight`), w('q_norm', `${p}.attn.q_norm.weight`),
        w('wq_b', `${p}.attn.wq_b.weight`), w('wkv', `${p}.attn.wkv.weight`), w('kv_norm', `${p}.attn.kv_norm.weight`),
        w('wo_a', `${p}.attn.wo_a.weight`), w('wo_b', `${p}.attn.wo_b.weight`), w('attn_sink', `${p}.attn.attn_sink`),
    ];
    if (cfg.kv_source_layer_ids.includes(L)) {
        specs.push(w('comp_wkv', `${p}.attn.compressor.wkv.weight`, { f32: true }));
        if (cfg.compress_ratios[L] > 1) specs.push(w('comp_wgate', `${p}.attn.compressor.wgate.weight`, { f32: true }));
        specs.push(w('comp_norm', `${p}.attn.compressor.norm.weight`),
                   w('idx_wk', `${p}.attn.indexer.wk.weight`, { f32: true }),
                   w('idx_k_norm', `${p}.attn.indexer.k_norm.weight`));
    }
    if (cfg.index_source_layer_ids.includes(L)) {
        specs.push(w('idx_wq_b', `${p}.attn.indexer.wq_b.weight`),
                   w('idx_weights', `${p}.attn.indexer.weights_proj.weight`, { f32: true }));
    }
    specs.push(w('router', `${p}.ffn.gate.weight`, { f32: true }), w('router_bias', `${p}.ffn.gate.bias`),
               w('shared_gate', `${p}.ffn.shared_experts.w1.weight`),
               w('shared_up', `${p}.ffn.shared_experts.w3.weight`),
               w('shared_down', `${p}.ffn.shared_experts.w2.weight`));
    if (cfg.engram_layer_ids.includes(L)) {
        specs.push(w('engram_wkv', `${p}.engram.wkv.weight`),
                   w('engram_q', `${p}.engram.q_weight`, { f32: true }),
                   w('engram_k', `${p}.engram.k_weight`, { f32: true }));
    }
    return specs;
}

// One routed expert's record: gate (w1) | up (w3) | down (w2), each its packed
// nibbles then its scales, copied from the checkpoint.
function expertSpecs(R, L, e, p = `layers.${L}`) {
    const q = `${p}.ffn.experts.${e}`;
    return [['gate', 'w1'], ['up', 'w3'], ['down', 'w2']].map(([name, m]) => {
        const [out, half] = R.shapeOf(`${q}.${m}.weight`);
        return { name, shape: [out, 2 * half], stored: 'mxfp4', parts: [],
                 raw: { weight: `${q}.${m}.weight`, scale: `${q}.${m}.scale` } };
    });
}

// DSpark stage s's dense tensors, for mtp.bin: its block's tensors (blockSpecs
// over a window-only layer) then the first stage's input projection and the
// last stage's heads, every name prefixed `mtp.<s>.`. The confidence head
// stays f32 in a q8 build (the release computes it in fp32), as the router
// and HC mixes do.
function stageSpecs(R, cfg, ds, s) {
    const p = `mtp.${s}`;
    const w = (name, key, opts = {}) => ({ ...R.whole(name, key), ...opts });
    const specs = blockSpecs(R, cfg, cfg.num_hidden_layers + s, p);
    if (s === 0) specs.push(w('main_proj', `${p}.main_proj.weight`), w('main_norm', `${p}.main_norm.weight`));
    if (s === ds.stages - 1) {
        specs.push(w('norm', `${p}.norm.weight`), w('markov_embed', `${p}.markov_head.embed.weight`),
                   w('markov_head', `${p}.markov_head.head.weight`),
                   w('confidence', `${p}.confidence_head.proj.weight`, { f32: true }));
    }
    return specs.map((x) => ({ ...x, name: `${p}.${x.name}` }));
}

// Each stage tensor's shape where the release fixes it: what the block's
// counterpart in layer 0 has, and the drafter's own tensors.
function stageShapeProblems(R, cfg, ds, s, specs) {
    const D = cfg.hidden_size, p = `mtp.${s}.`;
    const fixed = {
        router: [ds.nExp, D], router_bias: [ds.nExp], main_proj: [D, ds.targets.length * D], main_norm: [D],
        norm: [D], markov_embed: [cfg.vocab_size, ds.rank], markov_head: [cfg.vocab_size, ds.rank],
        confidence: [1, D + ds.rank],
    };
    const layer0 = new Map(blockSpecs(R, cfg, 0).map((x) => [x.name, x.shape]));
    for (const spec of specs) {
        const name = spec.name.slice(p.length);
        const want = fixed[name] ?? layer0.get(name);
        if (want && !same(spec.shape, want)) {
            return [`mtp.${s} ${name} is [${spec.shape}], expected [${want}]`];
        }
    }
    const inter = cfg.moe_intermediate_size;
    const [gate, , down] = expertSpecs(R, cfg.num_hidden_layers + s, 0, `mtp.${s}`);
    if (!same(gate.shape, [inter, D]) || !same(down.shape, [D, inter])) {
        return [`mtp.${s} experts are gate [${gate.shape}] / down [${down.shape}], expected [${inter}, ${D}] / [${D}, ${inter}]`];
    }
    return [];
}

// `where(key)` → { path, at, bytes }: a tensor's place in its shard, for the
// Engram tables the manifest points into.
export function describeDsv41(config, cfg, keys, { model, dtype, tok = {}, where }) {
    const n = cfg.num_hidden_layers;
    const R = new Recipes(keys);
    const files = {};
    const pad2 = (i) => String(i).padStart(2, '0');
    let eos = cfg.eos_token_id ?? config.eos_token_id ?? null;
    if (Array.isArray(eos)) eos = eos[0];
    const fmt = tok.chatFormat ?? null;
    if (fmt && tok.eosTokenId != null) eos = tok.eosTokenId;
    const rs = cfg.rope_scaling;
    const manifest = {
        model, arch: 'deepseek_v41',
        hidden: cfg.hidden_size, n_layer: n, n_head: cfg.num_attention_heads, n_kv_head: 1, head_dim: cfg.head_dim,
        group: cfg.num_attention_heads, ffn: 0, vocab: cfg.vocab_size, n_pos: cfg.max_position_embeddings,
        rms_eps: cfg.rms_norm_eps, rope_theta: cfg.rope_theta, rope_scaling: null,
        norm: 'rmsnorm', act: 'silu', dtype, layout: 'row_major', weight_layout: 'out_in',
        tied_lm_head: false, chat_format: fmt, bos_token_id: cfg.bos_token_id ?? config.bos_token_id ?? null,
        eos_token_id: eos, rot_dim: cfg.qk_rope_head_dim,
        moe_num_experts: cfg.n_routed_experts, moe_top_k: cfg.num_experts_per_tok,
        moe_intermediate_size: cfg.moe_intermediate_size, moe_norm_topk: true,
        moe_shared_expert_intermediate_size: cfg.moe_intermediate_size, moe_shared_gate: false,
        moe_layers: Array.from({ length: n }, (_, i) => i), experts: {},
        dsv41: {
            q_lora_rank: cfg.q_lora_rank, o_lora_rank: cfg.o_lora_rank, o_groups: cfg.o_groups,
            window: cfg.sliding_window, compress_ratios: cfg.compress_ratios.slice(0, n),
            compress_rope_theta: cfg.compress_rope_theta,
            yarn: { factor: rs.factor, original_max_position_embeddings: rs.original_max_position_embeddings,
                    beta_fast: rs.beta_fast, beta_slow: rs.beta_slow },
            kv_source_layers: cfg.kv_source_layer_ids, index_source_layers: cfg.index_source_layer_ids,
            index: { n_heads: cfg.index_n_heads, head_dim: cfg.index_head_dim, topk: cfg.index_topk },
            candidate: { source: cfg.candidate_source_layer_id, topk_blocks: cfg.candidate_topk_blocks,
                         block_size: cfg.candidate_block_size },
            hc: { mult: cfg.hc_mult, sinkhorn_iters: cfg.hc_sinkhorn_iters, eps: cfg.hc_eps },
            router: { score: 'sqrtsoftplus', route_scale: cfg.routed_scaling_factor },
            swiglu_limit: cfg.swiglu_limit,
        },
        files: {},
    };
    const addFile = (name, specs) => {
        validate(specs, keys);
        const { entries, size } = layout(specs, dtype);
        manifest.files[name] = entries;
        files[name] = { kind: 'tensors', specs, entries, size };
    };
    try {
        addFile('client.bin', [R.whole('wte', 'embed.weight'), R.whole('norm', 'norm.weight')]);
        addFile('lm_head.bin', [R.whole('lm_head', 'head.weight')]);
        for (let L = 0; L < n; L++) {
            addFile(`block_${pad2(L)}.bin`, blockSpecs(R, cfg, L));
            const name = `block_${pad2(L)}.experts.bin`;
            const expert = (e) => expertSpecs(R, L, e);
            for (let e = 0; e < cfg.n_routed_experts; e++) validate(expert(e), keys);
            const { entries, size } = layout(expert(0), dtype);
            const record = Math.ceil(size / EXPERT_ALIGN) * EXPERT_ALIGN;
            manifest.experts[`block_${pad2(L)}`] = { file: name, experts: cfg.n_routed_experts, record_bytes: record,
                align: EXPERT_ALIGN, size: cfg.n_routed_experts * record, slices: entries };
            files[name] = { kind: 'experts', count: cfg.n_routed_experts, record, expert, size: cfg.n_routed_experts * record };
        }

        // The Engram tables stay in the checkpoint. Their hash parameters are
        // derived here and checked against the table sizes the config states.
        const primes = engramPrimes(cfg);
        const tables = cfg.engram_layer_ids.map((L, i) => {
            const wk = `layers.${L}.engram.embed.weight`, sk = `layers.${L}.engram.embed.scale`;
            const [rows, width] = R.shapeOf(wk);
            const total = primes[i].flat().reduce((a, b) => a + b, 0);
            if (rows !== cfg.engram_num_embeddings[i] || rows !== total) {
                throw new RecipeError(`Engram table of layer ${L} has ${rows} rows; the config says ` +
                    `${cfg.engram_num_embeddings[i]} and its hash buckets sum to ${total}`);
            }
            if (width !== cfg.engram_head_dim || !same(R.shapeOf(sk), [rows, width / 32])) {
                throw new RecipeError(`Engram table of layer ${L} is [${rows}, ${width}] with scales [${R.shapeOf(sk)}]; ` +
                    `expected rows of ${cfg.engram_head_dim} and one scale per 32`);
            }
            const wt = where(wk), st = where(sk);
            return { layer: L, rows, width, block: 32,
                     weight: { path: wt.path, at: wt.at, bytes: wt.bytes },
                     scale: { path: st.path, at: st.at, bytes: st.bytes } };
        });
        manifest.engram = {
            layers: cfg.engram_layer_ids, max_ngram: cfg.engram_max_ngram_size, n_heads: cfg.engram_n_heads,
            head_dim: cfg.engram_head_dim, compressed_vocab: cfg.engram_compressed_vocab_size,
            pad_token_id: cfg.engram_pad_token_id, primes, offsets: engramOffsets(primes),
            multipliers: engramMultipliers(cfg), tables,
        };
    } catch (e) {
        if (e instanceof RecipeError) return { errors: [e.message] };
        throw e;
    }
    const warnings = [];
    const ds = dsparkOf(cfg);
    if (ds) {
        try {
            const problems = dsparkProblems(cfg, keys);
            if (problems.length) throw new RecipeError(problems.join('; '));
            describeDspark(R, cfg, ds, keys, dtype, manifest, files);
        } catch (e) {
            if (!(e instanceof RecipeError)) throw e;
            warnings.push(`skipped optional DSpark draft head: ${e.message}`);
        }
    }
    return { errors: [], warnings, manifest, files };
}

// The draft head: mtp.bin (every stage's dense tensors), one expert file per
// stage (mtp.<s>.experts.bin, its records laid out as a block's), and
// manifest.mtp. Changes `manifest` and `files` only once all of it is valid.
function describeDspark(R, cfg, ds, keys, dtype, manifest, files) {
    const n = cfg.num_hidden_layers;
    const specs = [];
    for (let s = 0; s < ds.stages; s++) {
        const st = stageSpecs(R, cfg, ds, s);
        const bad = stageShapeProblems(R, cfg, ds, s, st);
        if (bad.length) throw new RecipeError(bad[0]);
        specs.push(...st);
    }
    validate(specs, keys);
    const dense = layout(specs, dtype);
    const experts = [];
    for (let s = 0; s < ds.stages; s++) {
        const expert = (e) => expertSpecs(R, n + s, e, `mtp.${s}`);
        for (let e = 0; e < ds.nExp; e++) validate(expert(e), keys);
        const { entries, size } = layout(expert(0), dtype);
        const record = Math.ceil(size / EXPERT_ALIGN) * EXPERT_ALIGN;
        experts.push({ key: `mtp.${s}`, file: `mtp.${s}.experts.bin`, expert, entries, record });
    }
    manifest.files['mtp.bin'] = dense.entries;
    files['mtp.bin'] = { kind: 'tensors', specs, entries: dense.entries, size: dense.size };
    for (const x of experts) {
        manifest.experts[x.key] = { file: x.file, experts: ds.nExp, record_bytes: x.record, align: EXPERT_ALIGN,
            size: ds.nExp * x.record, slices: x.entries };
        files[x.file] = { kind: 'experts', count: ds.nExp, record: x.record, expert: x.expert, size: ds.nExp * x.record };
    }
    manifest.mtp = {
        file: 'mtp.bin', draft_vocab: cfg.vocab_size,
        dspark: {
            stages: ds.stages, block_size: ds.blockSize, noise_token_id: ds.noise, target_layers: ds.targets,
            markov_rank: ds.rank, n_routed_experts: ds.nExp, top_k: ds.K, window: cfg.sliding_window,
            // Stage s: its mtp.bin tensors are named `${prefix[s]}<name>`, its
            // routed experts are manifest.experts[experts[s]].
            prefix: Array.from({ length: ds.stages }, (_, s) => `mtp.${s}.`),
            experts: experts.map((x) => x.key),
        },
    };
}

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
