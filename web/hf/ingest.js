// Describes a HuggingFace checkpoint as a ClusterChat checkpoint without
// reading a single weight: from config.json and the safetensors headers it
// decides whether the kernels can run the model, and if so writes the same
// manifest.json tools/convert_hf.py would, plus a recipe for every file in it.
//
// The JS twin of convert_hf.py's check_supported(), tensor tables and
// manifest block. The two must agree byte for byte on what a file contains;
// tools/hf-convert.test.mjs holds them to each other.
//
// A recipe is a list of output tensors. Every transform the converter does is
// a selection of source rows (splitting a fused projection, de-interleaving
// per-head blocks, concatenating two vectors, truncating a table), so an
// output tensor is described as
//
//     { name, shape, parts: [{ key, r0, n }], add, srcWidth, col0 }
//
// meaning: view each source tensor as [rows, srcWidth], take rows
// [r0, r0 + n) from each part in order, keep columns [col0, col0 + width),
// add `add` to every value. convert.js executes it in bounded memory.
//
// qwen4_exp (hyper-connections, the QSA indexer, the PLE n-gram table) is
// converted too. Its table file, ple.bin, is the one file that is not a list
// of tensors: fixed-size row records, read a row at a time and never uploaded
// to a GPU, so it has its own recipe kind ('ple').

import { checkConfig, withDefaults, VERIFIED_TYPES, LLAMA3_ROPE_KEYS, isQwen4 } from './config.js';
import { isDsv41, configProblems as dsv41Config, checkTensors as dsv41Tensors, describeDsv41 } from './dsv41.js';

export const Q8_GROUP = 64;
export const EXPERT_ALIGN = 4096;
export const MTP_DRAFT_VOCAB = 65536;


const BLOCK_TENSORS = [
    ['input_layernorm',          'input_layernorm.weight'],
    ['q_proj',                   'self_attn.q_proj.weight'],
    ['k_proj',                   'self_attn.k_proj.weight'],
    ['v_proj',                   'self_attn.v_proj.weight'],
    ['o_proj',                   'self_attn.o_proj.weight'],
    ['post_attention_layernorm', 'post_attention_layernorm.weight'],
    ['gate_proj',                'mlp.gate_proj.weight'],
    ['up_proj',                  'mlp.up_proj.weight'],
    ['down_proj',                'mlp.down_proj.weight'],
];
const QK_NORM_SUFFIXES = ['self_attn.q_norm.weight', 'self_attn.k_norm.weight'];
// Qwen2's attention: a bias on the q, k and v projections, none on o_proj.
const ATTN_BIAS = [['q_bias', 'self_attn.q_proj.bias'], ['k_bias', 'self_attn.k_proj.bias'],
                   ['v_bias', 'self_attn.v_proj.bias']];
// Buffers some checkpoints save beside their weights; the kernels build their own.
const SAVED_BUFFERS = ['self_attn.rotary_emb.inv_freq'];

// Whether the plain (Llama-shaped, no QK-norm) path's layers carry the three
// biases. Decided on layer 0; the per-layer diff holds the rest to it.
function hasAttnBias(keys, hybrid) {
    return !hybrid && !keys.has('model.layers.0.self_attn.q_norm.weight')
        && ATTN_BIAS.every(([, s]) => keys.has(`model.layers.0.${s}`));
}
const DENSE_FFN_SUFFIXES = ['mlp.gate_proj.weight', 'mlp.up_proj.weight', 'mlp.down_proj.weight'];
const MOE_DENSE = ['gate_proj', 'up_proj', 'down_proj'];

const LINEAR_ATTN_SUFFIXES = [
    'input_layernorm.weight', 'post_attention_layernorm.weight',
    ...DENSE_FFN_SUFFIXES,
    'linear_attn.in_proj_qkv.weight', 'linear_attn.in_proj_z.weight',
    'linear_attn.in_proj_b.weight', 'linear_attn.in_proj_a.weight',
    'linear_attn.conv1d.weight', 'linear_attn.A_log', 'linear_attn.dt_bias',
    'linear_attn.norm.weight', 'linear_attn.out_proj.weight',
];
const LINEAR_ATTN_FUSED_SUFFIXES = [
    'input_layernorm.weight', 'post_attention_layernorm.weight',
    'linear_attn.in_proj_qkvz.weight', 'linear_attn.in_proj_ba.weight',
    'linear_attn.conv1d.weight', 'linear_attn.A_log', 'linear_attn.dt_bias',
    'linear_attn.norm.weight', 'linear_attn.out_proj.weight',
];

// Tensors a q8 build keeps f32 although they are 2-D: small, and each feeds
// either a discrete choice (the router, the QSA indexer's projection) or
// every channel (the convs, the hyper-connection inject rows).
const FORCE_F32 = new Set(['conv1d_q', 'conv1d_k', 'conv1d_v', 'router',
                           'indexer_qk_proj', 'hc_attn_inject', 'hc_mlp_inject', 'ple_conv']);

// --- qwen4_exp ---
// Hyper-connections move every per-block RMSNorm into two per-block sites,
// so an hc checkpoint has no input_layernorm / post_attention_layernorm and
// no model.norm: a top-level mixer collapses the streams before the head.
const INDEXER_SUFFIXES = ['self_attn.indexer.index_qk_proj.weight', 'self_attn.indexer.q_layernorm.weight',
                          'self_attn.indexer.k_layernorm.weight'];
const HC_SITE_SUFFIXES = ['attn', 'mlp'].flatMap((site) =>
    ['hc_norm', 'input_mix_weight_down', 'input_mix_weight_up', 'block_inject_weight']
        .map((n) => `${site}_hyper_connection.${n}.weight`));
const BLOCK_NORM_SUFFIXES = ['input_layernorm.weight', 'post_attention_layernorm.weight'];
const PLE_PROJ_SUFFIXES = ['key_proj', 'value_proj', 'conv1d', 'norm_key', 'norm_query', 'norm_conv']
    .map((n) => `ple.${n}.weight`);
// Hash parameters, shipped as integer buffers and copied into the manifest.
export const PLE_HASH = ['layer_multipliers', 'ngram_heads_offsets', 'ngram_heads_vocab_sizes'];
const PLE_HASH_SUFFIXES = PLE_HASH.map((n) => `ple.ple_embedding.${n}`);
// q8 group along a PLE table row: narrower than Q8_GROUP because a row is a
// few hundred values and the group must divide it. The table is dequantized
// on the CPU (web/ple.js), so the GPU kernels' group does not apply.
export const PLE_GROUP = 32;

function hcDims(cfg) {
    return cfg.hc_count ? { count: cfg.hc_count, lowrank: cfg.hc_lowrank } : null;
}
function indexerDims(cfg) {
    return cfg.indexer_budget ? { n_heads: cfg.indexer_n_heads, kv_heads: cfg.indexer_kv_heads,
        head_dim: cfg.indexer_head_dim, budget: cfg.indexer_budget, ratio: cfg.indexer_compress_ratio } : null;
}
// ple_layer_ids is 1-based in config.json.
function pleDims(cfg) {
    const layers = cfg.ple_layer_ids || [];
    return layers.length ? { layers: layers.map((i) => i - 1), ngram: cfg.ngram_size, perNgram: cfg.heads_per_ngram,
        conv: cfg.ple_conv_kernel_size, dim: cfg.ple_embed_dim } : null;
}
// The table's tensors in order: one ngram_embedding.weight, or shard_NN
// pieces concatenated by index.
function pleTableKeys(keys, i) {
    const p = `model.layers.${i}.ple.ple_embedding.ngram_embedding.`;
    const shards = [...keys.keys()].filter((k) => k.startsWith(`${p}shard_`))
        .sort((a, b) => Number(/_(\d+)(?:\.|$)/.exec(a.slice(p.length))[1]) - Number(/_(\d+)(?:\.|$)/.exec(b.slice(p.length))[1]));
    return shards.length ? shards : [`${p}weight`];
}

// modeling_qwen4_exp.py's seed hash, to cross-check the multipliers a
// checkpoint ships: a misread buffer would hash every token to the wrong rows
// and nothing later would notice.
function splitmix64(v) {
    const mask = (1n << 64n) - 1n;
    v = (v + 0x9E3779B97F4A7C15n) & mask;
    v = ((v ^ (v >> 30n)) * 0xBF58476D1CE4E5B9n) & mask;
    v = ((v ^ (v >> 27n)) * 0x94D049BB133111EBn) & mask;
    return (v ^ (v >> 31n)) & mask;
}
export function pleExpectedMultipliers(cfg) {
    const mask = (1n << 64n) - 1n;
    const vocab = BigInt(Math.max(cfg.vocab_size, 1));
    let half = ((1n << 63n) - 1n) / vocab / 2n;
    if (half < 1n) half = 1n;
    const base = BigInt(cfg.seed ?? 1234);
    return Array.from({ length: cfg.ngram_size }, (_, i) =>
        String(2n * (splitmix64((base + 0x9E3779B97F4A7C15n * BigInt(i + 1)) & mask) % half) + 1n));
}

// f32 in every build, an f16 one included: the add_bias kernel reads f32.
const ALWAYS_F32 = new Set(['q_bias', 'k_bias', 'v_bias']);

// Top-level prefixes the text model does not use: the vision tower, and the
// MTP head, which has its own file.
const KNOWN_DROP_PREFIXES = ['visual.', 'vision_tower.', 'model.visual.', 'mtp.'];
const KNOWN_PREFIXES = ['model.layers.', 'model.embed_tokens.', 'model.norm.', 'model.hyper_connection_mixer.', 'lm_head.',
                        ...KNOWN_DROP_PREFIXES];

const count = (shape) => shape.reduce((a, b) => a * b, 1);
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

// config.json's text model: a composite VLM config keeps it in text_config.
export function textConfig(config) {
    return config.text_config ?? config;
}

const FLOAT_DTYPES = new Set(['F32', 'F16', 'BF16', 'F64']);

export class RecipeError extends Error {
    constructor(message) {
        super(message);
        this.permanent = true;
    }
}

function specsAreFloat(specs, keys) {
    for (const spec of specs) {
        for (const part of spec.parts) {
            const t = keys.get(part.key);
            if (!t || !FLOAT_DTYPES.has(t.dtype)) return false;
        }
    }
    return true;
}

function ropeSettings(cfg) {
    const rp = cfg.rope_parameters && typeof cfg.rope_parameters === 'object' ? cfg.rope_parameters : null;
    const rs = cfg.rope_scaling && typeof cfg.rope_scaling === 'object' ? cfg.rope_scaling : null;
    let rope = { ...(rs ?? {}), ...(rp ?? {}) };
    const theta = rp?.rope_theta ?? rs?.rope_theta ?? cfg.rope_theta ?? 10000;
    const rpType = rp?.rope_type || rp?.type;
    const rsType = rs?.rope_type || rs?.type;
    const type = (rpType && rpType !== 'default') ? rpType : (rsType || rpType || 'default');
    // Older configs keep the rotary fraction at the top level.
    if (rope.partial_rotary_factor == null && cfg.partial_rotary_factor != null) {
        rope = { ...rope, partial_rotary_factor: cfg.partial_rotary_factor };
    }
    return { theta: Number(theta), type, rope };
}

function moeDims(cfg) {
    // transformers 5 writes Qwen3-MoE's expert count as num_local_experts, the
    // name Mixtral uses for a layout the kernels do not run; only the Qwen3
    // family also has a moe_intermediate_size.
    const nExp = cfg.num_experts || cfg.n_routed_experts
        || (cfg.moe_intermediate_size ? cfg.num_local_experts : null);
    if (!nExp) return null;
    return {
        nExp,
        topK: cfg.num_experts_per_tok,
        inter: cfg.moe_intermediate_size,
        sharedInter: cfg.shared_expert_intermediate_size || 0,
        normTopk: Boolean(cfg.norm_topk_prob),
    };
}

function moeLayerSet(cfg, nLayer) {
    const only = new Set(cfg.mlp_only_layers || []);
    const step = cfg.decoder_sparse_step || 1;
    const out = [];
    for (let i = 0; i < nLayer; i++) if (!only.has(i) && (i + 1) % step === 0) out.push(i);
    return out;
}

function moeFfnSuffixes(m, stacked) {
    const names = ['mlp.gate.weight'];
    if (stacked) {
        names.push('mlp.experts.gate_up_proj', 'mlp.experts.down_proj');
    } else {
        for (let e = 0; e < m.nExp; e++) {
            for (const part of MOE_DENSE) names.push(`mlp.experts.${e}.${part}.weight`);
        }
    }
    if (m.sharedInter) {
        names.push('mlp.shared_expert_gate.weight', 'mlp.shared_expert.gate_proj.weight',
                   'mlp.shared_expert.up_proj.weight', 'mlp.shared_expert.down_proj.weight');
    }
    return names;
}

function linearAttnDims(cfg) {
    const nK = cfg.linear_num_key_heads, nV = cfg.linear_num_value_heads;
    const Dk = cfg.linear_key_head_dim, Dv = cfg.linear_value_head_dim;
    const keyDim = nK * Dk, valueDim = nV * Dv;
    return { nK, nV, Dk, Dv, keyDim, valueDim, convDim: 2 * keyDim + valueDim,
             K4: cfg.linear_conv_kernel_dim };
}

// Every dimension the manifest needs, with the converter's own defaults.
function readDims(cfg) {
    const nLayer = cfg.num_hidden_layers;
    const hidden = cfg.hidden_size;
    const nHead = cfg.num_attention_heads;
    const nKv = cfg.num_key_value_heads || nHead;
    const headDim = cfg.head_dim || Math.floor(hidden / nHead);
    // The hybrid configs may leave layer_types to the model class's default:
    // every `full_attention_interval`-th layer is full attention.
    let layerTypes = [...(cfg.layer_types || [])];
    if (!layerTypes.length && cfg.linear_num_key_heads) {
        const every = cfg.full_attention_interval ?? 4;
        layerTypes = Array.from({ length: nLayer }, (_, i) => (i + 1) % every ? 'linear_attention' : 'full_attention');
    }
    // One name for qwen4's sparse attention. The manifest and the kernels
    // call it indexed_attention; transformers has called it that and
    // qwen_sparse_attention, and a published config writes full_attention,
    // which the config class turns into the sparse kind when an indexer is
    // configured.
    const hc = hcDims(cfg), indexer = indexerDims(cfg), ple = pleDims(cfg);
    if (indexer) {
        const sparse = ['full_attention', 'qwen_sparse_attention', 'indexed_attention'];
        layerTypes = layerTypes.map((k) => (sparse.includes(k) ? 'indexed_attention' : k));
    }
    const hybrid = new Set(layerTypes).size > 1;
    const moe = moeDims(cfg);
    return { nLayer, hidden, nHead, nKv, headDim, layerTypes, hybrid, moe, hc, indexer, ple,
             moeSet: new Set(moe ? moeLayerSet(cfg, nLayer) : []),
             ffn: cfg.intermediate_size ?? null, vocab: cfg.vocab_size,
             ...ropeSettings(cfg) };
}

// Every reason the weights give for not running this checkpoint (the config's
// own reasons are config.js checkConfig), so one pass reports them all. The
// main check is a per-layer diff of the tensors present against the tensors
// the forward pass uses: an extra one (a bias, an adapter) means the model
// does something the kernels do not.
export function checkSupported(cfg, keys, dims, dtype) {
    const errs = [];
    const { nLayer, nHead, nKv, headDim, layerTypes, hybrid, moe, moeSet } = dims;
    const type = cfg.model_type ?? '?';
    const has = (k) => keys.has(k);

    for (const field of ['num_hidden_layers', 'hidden_size', 'num_attention_heads', 'vocab_size']) {
        if (!Number.isInteger(cfg[field]) || cfg[field] <= 0) {
            errs.push(`config.json has no usable ${field}: not a decoder-only transformer config`);
        }
    }
    if (errs.length) return errs;

    const { hc, indexer, ple } = dims;
    if ((hc || indexer || ple) && !hybrid) {
        errs.push('hc_count/indexer_budget/ple_layer_ids without hybrid layer_types: the qwen4 kernels sit on the hybrid path');
    }
    if (indexer) {
        if (indexer.kv_heads !== 1) errs.push(`indexer_kv_heads ${indexer.kv_heads}: the QSA kernels pool one shared key per position`);
        if (indexer.budget % indexer.ratio) {
            errs.push(`indexer_budget ${indexer.budget} not divisible by indexer_compress_ratio ${indexer.ratio}: the budget is spent in whole blocks`);
        }
        if (indexer.head_dim % 2) errs.push(`indexer_head_dim ${indexer.head_dim} is odd; RoPE pairs channel i with i+dim/2`);
    }
    if (ple) {
        for (const li of ple.layers) {
            if (!(li >= 0 && li < nLayer) || layerTypes[li] !== 'linear_attention') {
                errs.push(`ple_layer_ids names layer ${li + 1}, which is not a linear_attention layer`);
            }
        }
        if (ple.dim % (ple.perNgram * (ple.ngram - 1))) {
            errs.push(`ple_embed_dim ${ple.dim} does not divide into ${(ple.ngram - 1) * ple.perNgram} n-gram heads`);
        }
        if (ple.layers.length !== 1) errs.push(`ple_layer_ids names ${ple.layers.length} layers; one is supported`);
    }
    if (isQwen4(type)) {
        const gate = cfg.output_gate_type || cfg.hidden_act || 'silu';
        if (!['silu', 'swish', 'sigmoid'].includes(gate)) errs.push(`output_gate_type '${gate}': the gated norm kernel has silu and sigmoid`);
    }
    for (const [name, t] of keys) {
        // Vision/MTP drops, saved rotary buffers, and PLE integer hash buffers
        // are excluded; every kept weight tensor (including embeddings and head)
        // must be stored as float.
        if (KNOWN_DROP_PREFIXES.some((p) => name.startsWith(p))) continue;
        if (PLE_HASH_SUFFIXES.some((x) => name.endsWith(x))) continue;
        if (SAVED_BUFFERS.some((x) => name.endsWith(`.${x}`))) continue;
        if (!FLOAT_DTYPES.has(t.dtype)) {
            errs.push(`${name} is stored as ${t.dtype}: only float checkpoints convert ` +
                `(a quantized or integer export is a different format)`);
            break;
        }
    }

    if (cfg.num_local_experts && !moe) {
        errs.push(`num_local_experts=${cfg.num_local_experts}: a Mixtral-shaped MoE ` +
            `(block_sparse_moe); only the Qwen3-family mlp.gate/mlp.experts layout is implemented`);
    }
    if (moe) {
        if (moe.inter % 4) errs.push(`moe_intermediate_size ${moe.inter} is not a multiple of 4; the MoE kernels read vec4`);
        if (!(moe.topK >= 1 && moe.topK <= moe.nExp)) errs.push(`num_experts_per_tok ${moe.topK} outside [1, ${moe.nExp}]`);
        if (moe.nExp > 1024) errs.push(`num_experts ${moe.nExp} exceeds the route kernel's 1024`);
        if (dtype === 'f16') errs.push('MoE expert kernels read f32 or q8 weights; use q8 (or f32)');
    }
    if (dims.ffn === null && (!moe || moeSet.size !== nLayer)) {
        errs.push("config has no intermediate_size, but not every layer's FFN is MoE");
    }

    const qkNorm = !hybrid && has('model.layers.0.self_attn.q_norm.weight');
    const attnBias = hasAttnBias(keys, hybrid);
    // Two settings that describe the tensors: they have to agree with them.
    const anyQkNorm = [...keys.keys()].some((k) => k.endsWith('.self_attn.q_norm.weight'));
    if (cfg.use_qk_norm != null && Boolean(cfg.use_qk_norm) !== anyQkNorm) {
        errs.push(`use_qk_norm is ${cfg.use_qk_norm} but the checkpoint ${anyQkNorm ? 'has' : 'has no'} q_norm/k_norm weights`);
    }
    if (cfg.attention_bias != null && Boolean(cfg.attention_bias) !== attnBias) {
        errs.push(`attention_bias is ${cfg.attention_bias} but the checkpoint ${attnBias ? 'has' : 'has no'} ` +
            `q/k/v biases (and only those three: a bias on o_proj is not implemented)`);
    }

    if (nHead % nKv) errs.push(`num_attention_heads ${nHead} not divisible by num_key_value_heads ${nKv}`);
    if (headDim % 2) errs.push(`head_dim ${headDim} is odd; RoPE pairs channel i with i+head_dim/2`);
    if (!hybrid && !qkNorm && nHead * headDim !== cfg.hidden_size) {
        errs.push(`n_head*head_dim (${nHead * headDim}) != hidden_size (${cfg.hidden_size}); ` +
            `the kernels assume attention output is exactly the residual width`);
    }

    const { rope } = dims;
    if ('mrope_section' in rope) {
        const rot = Math.trunc(headDim * (rope.partial_rotary_factor ?? 1));
        if (rope.mrope_section.reduce((a, b) => a + b, 0) * 2 !== rot) {
            errs.push(`mrope_section [${rope.mrope_section}] does not cover the rotary dim ${rot}; ` +
                `text-only degeneration to 1-D RoPE fails`);
        }
    }

    // --- the per-layer tensor diff ---
    const present = new Map();     // layer index → Set of suffixes
    for (const k of keys.keys()) {
        const m = /^model\.layers\.(\d+)\.(.+)$/.exec(k);
        if (!m) continue;
        const i = Number(m[1]);
        if (!present.has(i)) present.set(i, new Set());
        if (!SAVED_BUFFERS.includes(m[2])) present.get(i).add(m[2]);
    }
    const diff = (i, expected, label) => {
        const got = present.get(i) ?? new Set();
        const want = new Set(expected);
        const missing = [...want].filter((s) => !got.has(s)).sort();
        const extra = [...got].filter((s) => !want.has(s)).sort();
        const clip = (list) => list.slice(0, 8).join(', ') + (list.length > 8 ? ', ...' : '');
        if (missing.length) errs.push(`layer ${i}${label} is missing ${clip(missing)}`);
        if (extra.length) {
            errs.push(`layer ${i}${label} carries tensors the forward pass ignores: ` +
                `${clip(extra)}. Converting would silently drop them`);
        }
    };
    const withFfn = (base, i) => {
        if (!moeSet.has(i)) return base;
        const stacked = has(`model.layers.${i}.mlp.experts.gate_up_proj`);
        return [...base.filter((s) => !DENSE_FFN_SUFFIXES.includes(s)), ...moeFfnSuffixes(moe, stacked)];
    };

    const extraLayers = [...present.keys()].filter((i) => i >= nLayer).sort((a, b) => a - b);
    if (extraLayers.length) {
        errs.push(`checkpoint carries layers beyond num_hidden_layers (${nLayer}): ` +
            extraLayers.slice(0, 8).join(', ') + (extraLayers.length > 8 ? ', ...' : ''));
    }

    if (hybrid) {
        const nK = cfg.linear_num_key_heads, nV = cfg.linear_num_value_heads;
        if (!nK || !nV) {
            errs.push('layer_types includes linear_attention but linear_num_key_heads/linear_num_value_heads are missing');
        } else if (nV % nK) {
            errs.push(`linear_num_value_heads ${nV} not divisible by linear_num_key_heads ${nK}`);
        }
        if (layerTypes.length !== nLayer) errs.push(`layer_types lists ${layerTypes.length} layers, num_hidden_layers is ${nLayer}`);
        layerTypes.forEach((kind, i) => {
            let expected;
            if (kind === 'linear_attention') {
                expected = has(`model.layers.${i}.linear_attn.in_proj_qkvz.weight`)
                    ? [...LINEAR_ATTN_FUSED_SUFFIXES, ...DENSE_FFN_SUFFIXES] : LINEAR_ATTN_SUFFIXES;
            } else if (kind === 'full_attention' || kind === 'indexed_attention') {
                // indexed_attention: the same gated GQA block plus the indexer.
                expected = [...BLOCK_TENSORS.map(([, s]) => s), ...QK_NORM_SUFFIXES,
                            ...(kind === 'indexed_attention' ? INDEXER_SUFFIXES : [])];
            } else {
                errs.push(`layer ${i} is a '${kind}' layer, which this path does not convert`);
                return;
            }
            if (hc) expected = [...expected.filter((x) => !BLOCK_NORM_SUFFIXES.includes(x)), ...HC_SITE_SUFFIXES];
            if (ple?.layers.includes(i)) {
                const p = `model.layers.${i}.`;
                expected = [...expected, ...PLE_PROJ_SUFFIXES, ...PLE_HASH_SUFFIXES,
                            ...pleTableKeys(keys, i).map((k) => k.slice(p.length))];
            }
            diff(i, withFfn(expected, i), ` (${kind})`);
        });
    } else {
        if (layerTypes.length) {
            if (layerTypes.length !== nLayer) {
                errs.push(`layer_types lists ${layerTypes.length} layers, num_hidden_layers is ${nLayer}`);
            }
            layerTypes.forEach((kind, i) => {
                if (kind !== 'full_attention') {
                    errs.push(`layer ${i} is a '${kind}' layer, which this path does not convert`);
                }
            });
        }
        const base = [...BLOCK_TENSORS.map(([, s]) => s), ...(qkNorm ? QK_NORM_SUFFIXES : []),
                      ...(attnBias ? ATTN_BIAS.map(([, s]) => s) : [])];
        for (let i = 0; i < nLayer; i++) diff(i, withFfn(base, i), '');
        if (!moe && present.size !== nLayer) {
            errs.push(`checkpoint holds ${present.size} layers, num_hidden_layers is ${nLayer}`);
        }
    }

    // An hc checkpoint has no model.norm: the top-level mixer is the final
    // collapse before the head.
    const needed = ['model.embed_tokens.weight', ...(hc
        ? ['hc_norm', 'input_mix_weight_down', 'input_mix_weight_up'].map((n) => `model.hyper_connection_mixer.${n}.weight`)
        : ['model.norm.weight'])];
    for (const key of needed) if (!has(key)) errs.push(`checkpoint has no ${key}`);
    const orphans = [...keys.keys()].filter((k) => !KNOWN_PREFIXES.some((p) => k.startsWith(p)));
    if (orphans.length) {
        errs.push(`checkpoint carries tensors this converter doesn't recognize: ` +
            orphans.slice(0, 10).join(', ') + (orphans.length > 10 ? ' ...' : ''));
    }
    return errs;
}

// Every reason a checkpoint cannot run, from its config and its tensor names
// alone (shapes are not needed, so a shard index is enough). `parts` keeps
// them apart by where they come from, for a caller that reports on them.
export function reasons(config, keys, dtype = 'q8') {
    const filled = withDefaults(textConfig(config));
    const cfg = filled.cfg;
    if (isDsv41(cfg.model_type)) {
        // Its values are checked once its keys are known, and its tensors
        // once its values are (the tensor diff reads the layer lists).
        let cfgErrors = [...checkConfig(config), ...filled.errors];
        if (!cfgErrors.length) cfgErrors = dsv41Config(cfg);
        const parts = { config: cfgErrors, weights: cfgErrors.length ? [] : dsv41Tensors(cfg, keys, dtype) };
        return { errors: [...parts.config, ...parts.weights], parts, cfg, dims: null };
    }
    const dims = readDims(cfg);
    const parts = { config: [...checkConfig(config), ...filled.errors],
                    weights: checkSupported(cfg, keys, dims, dtype) };
    return { errors: [...parts.config, ...parts.weights], parts, cfg, dims };
}

// --- recipes ---

export class Recipes {
    constructor(keys) { this.keys = keys; }

    shapeOf(key) {
        const t = this.keys.get(key);
        if (!t) throw new RecipeError(`checkpoint has no tensor ${key}`);
        return t.shape;
    }

    // The whole tensor. `squeeze` drops a middle axis of 1 (a depthwise
    // conv's [C, 1, K]).
    whole(name, key, { add = 0, squeeze = false } = {}) {
        let shape = this.shapeOf(key);
        if (squeeze) shape = [shape[0], ...shape.slice(1).filter((d) => d !== 1)];
        return { name, shape, add, parts: [{ key, r0: 0, n: shape[0] }] };
    }

    // Rows picked from one source, viewed as [rows, width] with `width` the
    // last axis. `ranges` is [[r0, n], ...]; `tail` the output's trailing axes.
    pick(name, key, ranges, tail, { add = 0 } = {}) {
        const n = ranges.reduce((a, [, c]) => a + c, 0);
        return { name, shape: [n, ...tail], add, parts: ranges.map(([r0, c]) => ({ key, r0, n: c })) };
    }
}

function fullAttn(R, p, d, { plusOne, gate, qkNorm, ffn, norms = true }) {
    const add = plusOne ? 1 : 0;
    // `norms: false` is the hc path: the per-block norms do not exist, the
    // hyper-connection sites (hcSites) carry their replacement.
    const out = norms ? [R.whole('input_layernorm', `${p}.input_layernorm.weight`, { add })] : [];
    if (gate) {
        // q_proj's rows interleave query and gate per head: [q of head 0,
        // gate of head 0, q of head 1, ...].
        const key = `${p}.self_attn.q_proj.weight`;
        const K = R.shapeOf(key)[1], D = d.headDim;
        const heads = [...Array(d.nHead).keys()];
        out.push(R.pick('q_proj', key, heads.map((h) => [h * 2 * D, D]), [K]),
                 R.pick('attn_gate', key, heads.map((h) => [h * 2 * D + D, D]), [K]));
    } else {
        out.push(R.whole('q_proj', `${p}.self_attn.q_proj.weight`));
    }
    out.push(R.whole('k_proj', `${p}.self_attn.k_proj.weight`),
             R.whole('v_proj', `${p}.self_attn.v_proj.weight`));
    if (qkNorm) {
        out.push(R.whole('q_norm', `${p}.self_attn.q_norm.weight`, { add }),
                 R.whole('k_norm', `${p}.self_attn.k_norm.weight`, { add }));
    }
    out.push(R.whole('o_proj', `${p}.self_attn.o_proj.weight`));
    if (norms) out.push(R.whole('post_attention_layernorm', `${p}.post_attention_layernorm.weight`, { add }));
    if (ffn) out.push(...MOE_DENSE.map((n) => R.whole(n, `${p}.mlp.${n}.weight`)));
    return out;
}

// One layer's two hyper-connection sites. hc_norm is a (1 + w) norm like the
// family's others; the inject rows stay f32 in a q8 build (FORCE_F32).
function hcSites(R, p) {
    return ['attn', 'mlp'].flatMap((site) => {
        const q = `${p}.${site}_hyper_connection`;
        return [R.whole(`hc_${site}_norm`, `${q}.hc_norm.weight`, { add: 1 }),
                R.whole(`hc_${site}_down`, `${q}.input_mix_weight_down.weight`),
                R.whole(`hc_${site}_up`, `${q}.input_mix_weight_up.weight`),
                R.whole(`hc_${site}_inject`, `${q}.block_inject_weight.weight`)];
    });
}

// An indexed_attention layer's QSA indexer: the fused query+key projection
// and its two head-dim norms.
function indexerTensors(R, p) {
    const q = `${p}.self_attn.indexer`;
    return [R.whole('indexer_qk_proj', `${q}.index_qk_proj.weight`),
            R.whole('indexer_q_norm', `${q}.q_layernorm.weight`, { add: 1 }),
            R.whole('indexer_k_norm', `${q}.k_layernorm.weight`, { add: 1 })];
}

// The PLE layer's resident tensors (its table goes to ple.bin). The conv is
// depthwise [4H, 1, K], squeezed to [4H, K].
function pleLayer(R, p) {
    const q = `${p}.ple`;
    return [R.whole('ple_key', `${q}.key_proj.weight`), R.whole('ple_value', `${q}.value_proj.weight`),
            R.whole('ple_norm_key', `${q}.norm_key.weight`, { add: 1 }),
            R.whole('ple_norm_query', `${q}.norm_query.weight`, { add: 1 }),
            R.whole('ple_norm_conv', `${q}.norm_conv.weight`, { add: 1 }),
            R.whole('ple_conv', `${q}.conv1d.weight`, { squeeze: true })];
}

function linearAttn(R, p, la, { ffn, norms = true }) {
    const { nK, nV, Dk, Dv, keyDim, valueDim, convDim } = la;
    const g = nV / nK;
    const conv = `${p}.linear_attn.conv1d.weight`;
    const K4 = R.shapeOf(conv).at(-1);
    const out = norms ? [
        R.whole('input_layernorm', `${p}.input_layernorm.weight`, { add: 1 }),
        R.whole('post_attention_layernorm', `${p}.post_attention_layernorm.weight`, { add: 1 }),
    ] : [];
    const fused = R.keys.has(`${p}.linear_attn.in_proj_qkvz.weight`);
    if (fused) {
        // qwen3_next: one in_proj_qkvz whose rows interleave q, k, v, z per
        // key head, and one in_proj_ba interleaving b and a the same way.
        const key = `${p}.linear_attn.in_proj_qkvz.weight`, H = R.shapeOf(key)[1];
        const per = 2 * Dk + 2 * g * Dv;
        const heads = [...Array(nK).keys()];
        out.push(R.pick('in_proj_q', key, heads.map((h) => [h * per, Dk]), [H]),
                 R.pick('in_proj_k', key, heads.map((h) => [h * per + Dk, Dk]), [H]),
                 R.pick('in_proj_v', key, heads.map((h) => [h * per + 2 * Dk, g * Dv]), [H]),
                 R.pick('in_proj_z', key, heads.map((h) => [h * per + 2 * Dk + g * Dv, g * Dv]), [H]));
        const ba = `${p}.linear_attn.in_proj_ba.weight`;
        out.push(R.pick('in_proj_b', ba, heads.map((h) => [h * 2 * g, g]), [H]),
                 R.pick('in_proj_a', ba, heads.map((h) => [h * 2 * g + g, g]), [H]));
    } else {
        const key = `${p}.linear_attn.in_proj_qkv.weight`, H = R.shapeOf(key)[1];
        out.push(R.pick('in_proj_q', key, [[0, keyDim]], [H]),
                 R.pick('in_proj_k', key, [[keyDim, keyDim]], [H]),
                 R.pick('in_proj_v', key, [[2 * keyDim, valueDim]], [H]),
                 R.whole('in_proj_z', `${p}.linear_attn.in_proj_z.weight`),
                 R.whole('in_proj_b', `${p}.linear_attn.in_proj_b.weight`),
                 R.whole('in_proj_a', `${p}.linear_attn.in_proj_a.weight`));
    }
    out.push(R.pick('conv1d_q', conv, [[0, keyDim]], [K4]),
             R.pick('conv1d_k', conv, [[keyDim, keyDim]], [K4]),
             R.pick('conv1d_v', conv, [[2 * keyDim, convDim - 2 * keyDim]], [K4]));
    // A_log and dt_bias share one buffer, so the step kernel fits WebGPU's
    // eight storage bindings.
    out.push({ name: 'gate_params', shape: [2 * nV], add: 0, parts: [
        { key: `${p}.linear_attn.A_log`, r0: 0, n: nV },
        { key: `${p}.linear_attn.dt_bias`, r0: 0, n: nV }] });
    out.push(R.whole('gated_norm', `${p}.linear_attn.norm.weight`),       // RMSNormGated: no +1
             R.whole('out_proj', `${p}.linear_attn.out_proj.weight`));
    if (ffn) out.push(...MOE_DENSE.map((n) => R.whole(n, `${p}.mlp.${n}.weight`)));
    return out;
}

// A MoE layer's resident FFN tensors: the router, with the shared expert's
// gate row appended so one matmul scores both, and the shared expert.
function moeFfn(R, p, m) {
    const gate = `${p}.mlp.gate.weight`;
    const [nExp, H] = R.shapeOf(gate);
    const router = { name: 'router', shape: [nExp, H], add: 0, parts: [{ key: gate, r0: 0, n: nExp }] };
    if (!m.sharedInter) return [router];
    router.shape = [nExp + 1, H];
    router.parts.push({ key: `${p}.mlp.shared_expert_gate.weight`, r0: 0, n: 1 });
    return [router, ...MOE_DENSE.map((n) => R.whole(`shared_${n}`, `${p}.mlp.shared_expert.${n}.weight`))];
}

// One routed expert's three tables, from either source layout: per-expert
// Linear modules, or stacked gate_up_proj [nExp, 2*inter, H] (gate rows
// first) and down_proj [nExp, H, inter].
function expertTensors(R, p, e) {
    const pe = `${p}.mlp.experts`;
    if (R.keys.has(`${pe}.${e}.gate_proj.weight`)) {
        return [R.whole('gate', `${pe}.${e}.gate_proj.weight`),
                R.whole('up', `${pe}.${e}.up_proj.weight`),
                R.whole('down', `${pe}.${e}.down_proj.weight`)];
    }
    const [, twoInter, H] = R.shapeOf(`${pe}.gate_up_proj`);
    const [, Hd, inter] = R.shapeOf(`${pe}.down_proj`);
    return [R.pick('gate', `${pe}.gate_up_proj`, [[e * twoInter, twoInter / 2]], [H]),
            R.pick('up', `${pe}.gate_up_proj`, [[e * twoInter + twoInter / 2, twoInter / 2]], [H]),
            R.pick('down', `${pe}.down_proj`, [[e * Hd, Hd]], [inter])];
}

// --- layout: where each tensor lands in its file ---

const width = (shape) => count(shape.slice(1));

// The dtype one tensor is stored in. A q8 build keeps 1-D weights (norms),
// the FORCE_F32 names and specs marked `f32` in f32. A spec with `stored` is
// copied in its source format whatever the build (DeepSeek V4.1's MXFP4
// experts).
export function storedDtype(spec, dtype) {
    if (spec.stored) return spec.stored;
    if (spec.f32 || ALWAYS_F32.has(spec.name)) return 'f32';
    return dtype === 'q8' && (spec.shape.length < 2 || FORCE_F32.has(spec.name)) ? 'f32' : dtype;
}

// MXFP4: 2 e2m1 values per byte along K (low nibble first, so a u32 holds 8
// in order), then one e8m0 byte per MXFP4_GROUP of them.
export const MXFP4_GROUP = 32;

function entry(spec, dtype, offset) {
    const per = storedDtype(spec, dtype);
    const n = count(spec.shape);
    if (per === 'mxfp4') {
        const [rows, K] = spec.shape;
        if (spec.shape.length !== 2 || K % MXFP4_GROUP) {
            throw new RecipeError(`${spec.name}: mxfp4 expects a 2-D weight with K a multiple of ${MXFP4_GROUP}, got [${spec.shape}]`);
        }
        return { name: spec.name, shape: spec.shape, offset, size: n / 2, dtype: 'mxfp4', group: MXFP4_GROUP,
                 scales_offset: offset + n / 2, scales_size: n / MXFP4_GROUP };
    }
    if (per !== 'q8') {
        return { name: spec.name, shape: spec.shape, offset, size: n * (per === 'f16' ? 2 : 4), dtype: per };
    }
    const [rows, K] = spec.shape;
    if (spec.shape.length !== 2) throw new RecipeError(`${spec.name}: q8 expects a 2-D weight, got [${spec.shape}]`);
    if (K % 4) throw new RecipeError(`${spec.name}: q8 needs K divisible by 4, got K=${K}`);
    const scales = rows * Math.ceil(K / Q8_GROUP) * 4;
    return { name: spec.name, shape: spec.shape, offset, size: n, dtype: 'q8', group: Q8_GROUP,
             scales_offset: offset + n, scales_size: scales };
}

const entryBytes = (e) => e.size + (e.scales_size ?? 0);

export function layout(specs, dtype) {
    const entries = [];
    let at = 0;
    for (const spec of specs) {
        const e = entry(spec, dtype, at);
        entries.push(e);
        at += entryBytes(e);
    }
    return { entries, size: at };
}

// Check every part against its source's real size, so a wrong assumption
// about a layout fails here and not as garbage weights.
export function validate(specs, keys) {
    for (const spec of specs) {
        if (spec.stored === 'mxfp4') {
            const [rows, K] = spec.shape;
            const w = keys.get(spec.raw.weight), sc = keys.get(spec.raw.scale);
            if (!w || !sc || w.dtype !== 'I8' || sc.dtype !== 'F8_E8M0' || !same(w.shape, [rows, K / 2])
                || !same(sc.shape, [rows, K / MXFP4_GROUP])) {
                throw new RecipeError(`${spec.name}: ${spec.raw.weight} must be packed e2m1 [${rows}, ${K / 2}] (I8) ` +
                    `with ${spec.raw.scale} [${rows}, ${K / MXFP4_GROUP}] (F8_E8M0)`);
            }
            continue;
        }
        const w = width(spec.shape) || 1;
        const srcW = spec.srcWidth ?? w;
        let rows = 0;
        for (const part of spec.parts) {
            const t = keys.get(part.key);
            if (!t) throw new RecipeError(`checkpoint has no tensor ${part.key}`);
            const total = count(t.shape);
            if (total % srcW || (part.r0 + part.n) * srcW > total) {
                throw new RecipeError(`${spec.name}: rows ${part.r0}..${part.r0 + part.n} of width ${srcW} ` +
                    `do not fit ${part.key} [${t.shape}]`);
            }
            rows += part.n;
        }
        if (rows !== (spec.shape[0] ?? 1)) throw new RecipeError(`${spec.name}: parts hold ${rows} rows, shape is [${spec.shape}]`);
    }
}

// The whole description. `tok` is { chatFormat, eosTokenId } from the repo's
// tokenizer files (repo.js tokenizerFacts). Returns { errors } when the model
// cannot run, else { manifest, files } with files[name] one of
//   { kind: 'tensors', specs, entries, size }     entries: the manifest's, one per spec
//   { kind: 'experts', count, record, expert(e) → specs, size }
//
// `buffers` holds the PLE hash parameters of a qwen4_exp checkpoint, read
// from its integer tensors by the caller (they go into the manifest):
// { layer_multipliers: [decimal strings], ngram_heads_offsets: [numbers],
//   ngram_heads_vocab_sizes: [numbers] }.
//
// `where(key)` → { path, at, bytes } places a source tensor in its shard
// (source.js passes it): DeepSeek V4.1's manifest points into the checkpoint
// for its Engram tables.
export function describe(config, keys, { model, dtype = 'q8', tok = {}, mtpVocab = MTP_DRAFT_VOCAB,
                                         buffers = null, where = null } = {}) {
    if (!['f32', 'f16', 'q8'].includes(dtype)) throw new Error(`dtype ${dtype}: one of f32, f16, q8`);
    // The config is read strictly first (config.js): a setting this code does
    // not know refuses the model, since it could change the arithmetic
    // without changing a tensor. Then the family's defaults fill what the
    // config leaves out, and the tensors are diffed against the forward pass.
    const { errors, cfg, dims: d } = reasons(config, keys, dtype);
    if (errors.length) return { errors };
    if (isDsv41(cfg.model_type)) {
        if (!where) return { errors: ['DeepSeek V4.1 needs the shard positions of its Engram tables (describe `where`)'] };
        return describeDsv41(config, cfg, keys, { model, dtype, tok, where });
    }

    const { nLayer, hidden, nHead, nKv, headDim, layerTypes, hybrid, moe, moeSet, theta, type, rope,
            hc, indexer, ple } = d;
    const has = (k) => keys.has(k);
    const qkNorm = !hybrid && has('model.layers.0.self_attn.q_norm.weight');
    const attnBias = hasAttnBias(keys, hybrid);
    // Absent from config.json means the model class's default, which this
    // code cannot know; the checkpoint itself says whether a head is stored.
    const tied = cfg.tie_word_embeddings ?? !has('lm_head.weight');
    if (!tied && !has('lm_head.weight')) return { errors: ['untied embeddings but no lm_head.weight in the checkpoint'] };
    const la = hybrid ? linearAttnDims(cfg) : null;
    const fmt = tok.chatFormat ?? null;

    let eos = cfg.eos_token_id ?? null;
    if (Array.isArray(eos)) eos = eos[0];
    // The config can list a different token first from the one the chat
    // template ends a turn with; the tokenizer's eos_token is that one.
    if (fmt && tok.eosTokenId != null) eos = tok.eosTokenId;

    const manifest = {
        model, arch: cfg.model_type ?? 'llama',
        hidden, n_layer: nLayer, n_head: nHead, n_kv_head: nKv, head_dim: headDim,
        group: nHead / nKv, ffn: d.ffn ?? 0, vocab: d.vocab,
        n_pos: cfg.max_position_embeddings,
        rms_eps: cfg.rms_norm_eps,
        rope_theta: theta,
        rope_scaling: type === 'llama3'
            ? Object.fromEntries(LLAMA3_ROPE_KEYS.map((k) => [k, rope[k]])) : null,
        norm: 'rmsnorm', act: 'silu', dtype,
        layout: 'row_major', weight_layout: 'out_in',
        tied_lm_head: tied, chat_format: fmt,
        bos_token_id: cfg.bos_token_id ?? null, eos_token_id: eos,
        files: {},
    };
    const rotFactor = rope.partial_rotary_factor ?? 1;
    if (hybrid || rotFactor !== 1) manifest.rot_dim = Math.trunc(headDim * rotFactor);
    if (qkNorm) manifest.qk_norm = true;
    if (attnBias) manifest.attn_bias = true;
    if (moe) {
        manifest.moe_num_experts = moe.nExp;
        manifest.moe_top_k = moe.topK;
        manifest.moe_intermediate_size = moe.inter;
        manifest.moe_norm_topk = moe.normTopk;
        if (moe.sharedInter) {
            manifest.moe_shared_expert_intermediate_size = moe.sharedInter;
            manifest.moe_shared_gate = true;
        }
        manifest.moe_layers = [...moeSet].sort((a, b) => a - b);
        manifest.experts = {};
    }
    if (hc) manifest.hc = hc;
    if (indexer) manifest.indexer = indexer;
    if (hybrid) {
        // The gate on the Gated DeltaNet's output norm. Hardcoded to silu in
        // every family but Qwen 4, whose config chooses; written only when
        // it is not the kernels' default.
        if (isQwen4(cfg.model_type) && (cfg.output_gate_type || cfg.hidden_act) === 'sigmoid') {
            manifest.gated_norm_act = 'sigmoid';
        }
        manifest.layer_types = layerTypes;
        manifest.linear_key_head_dim = la.Dk;
        manifest.linear_value_head_dim = la.Dv;
        manifest.linear_num_key_heads = la.nK;
        manifest.linear_num_value_heads = la.nV;
        manifest.linear_conv_kernel_dim = la.K4;
    }

    const R = new Recipes(keys);
    const files = {};
    const mtpWarnings = [];
    const addFile = (name, specs) => {
        validate(specs, keys);
        const { entries, size } = layout(specs, dtype);
        manifest.files[name] = entries;
        files[name] = { kind: 'tensors', specs, entries, size };
    };

    try {
        // The hybrid family's RMSNorm computes norm(x) * (1 + weight) and the
        // kernel computes norm(x) * weight, so the +1 is folded into the weight.
        // An hc checkpoint ends in the stream mixer (a grouped norm and a
        // low-rank mix) in place of the final norm.
        const mixer = (q) => [R.whole('mixer_norm', `${q}.hc_norm.weight`, { add: 1 }),
                              R.whole('mixer_down', `${q}.input_mix_weight_down.weight`),
                              R.whole('mixer_up', `${q}.input_mix_weight_up.weight`)];
        addFile('client.bin', [R.whole('wte', 'model.embed_tokens.weight'),
            ...(hc ? mixer('model.hyper_connection_mixer')
                   : [R.whole('norm', 'model.norm.weight', { add: hybrid ? 1 : 0 })])]);
        // Its own file: with a large vocabulary the two tables together pass the
        // ~2 GiB a browser allows one fetched body.
        if (!tied) addFile('lm_head.bin', [R.whole('lm_head', 'lm_head.weight')]);

        const pad2 = (i) => String(i).padStart(2, '0');
        for (let i = 0; i < nLayer; i++) {
            const p = `model.layers.${i}`;
            const isMoe = moeSet.has(i);
            let specs;
            if (hybrid) {
                specs = layerTypes[i] === 'linear_attention'
                    ? linearAttn(R, p, la, { ffn: !isMoe, norms: !hc })
                    : fullAttn(R, p, d, { plusOne: true, gate: true, qkNorm: true, ffn: !isMoe, norms: !hc });
                if (layerTypes[i] === 'indexed_attention') specs.push(...indexerTensors(R, p));
                if (hc) specs.push(...hcSites(R, p));
                if (ple?.layers.includes(i)) specs.push(...pleLayer(R, p));
            } else if (qkNorm) {
                specs = fullAttn(R, p, d, { plusOne: false, gate: false, qkNorm: true, ffn: !isMoe });
            } else {
                const base = isMoe
                    ? BLOCK_TENSORS.filter(([, suffix]) => !DENSE_FFN_SUFFIXES.includes(suffix))
                    : BLOCK_TENSORS;
                specs = [...base, ...(attnBias ? ATTN_BIAS : [])]
                    .map(([name, suffix]) => R.whole(name, `${p}.${suffix}`));
            }
            if (isMoe) specs.push(...moeFfn(R, p, moe));
            addFile(`block_${pad2(i)}.bin`, specs);

            if (isMoe) {
                const name = `block_${pad2(i)}.experts.bin`;
                const expert = (e) => expertTensors(R, p, e);
                const first = expert(0);
                for (let e = 0; e < moe.nExp; e++) validate(expert(e), keys);
                const { entries, size } = layout(first, dtype);
                const record = Math.ceil(size / EXPERT_ALIGN) * EXPERT_ALIGN;
                manifest.experts[`block_${pad2(i)}`] = { file: name, experts: moe.nExp, record_bytes: record,
                    align: EXPERT_ALIGN, size: moe.nExp * record, slices: entries };
                files[name] = { kind: 'experts', count: moe.nExp, record, expert, size: moe.nExp * record };
            }
        }

        // The PLE n-gram table: fixed-size row records, read a row at a time by
        // whoever enqueues tokens and never uploaded to a GPU. Not in
        // manifest.files, which split.js prices as weights a peer holds.
        if (ple) {
            if (!buffers) return { errors: ['the PLE hash parameters were not read from the checkpoint'] };
            const li = ple.layers[0];
            const expected = pleExpectedMultipliers(cfg);
            if (!same(buffers.layer_multipliers, expected)) {
                return { errors: [`ple.layer_multipliers [${buffers.layer_multipliers}] differ from the seed's [${expected}]: ` +
                    'a misread buffer would hash every token to the wrong rows'] };
            }
            const parts = pleTableKeys(keys, li).map((key) => ({ key, rows: R.shapeOf(key)[0], width: R.shapeOf(key)[1] }));
            const width = parts[0].width;
            if (parts.some((x) => x.width !== width)) return { errors: ['the PLE table\'s shards differ in row width'] };
            if (dtype === 'q8' && width % PLE_GROUP) return { errors: [`PLE row width ${width} is not a multiple of ${PLE_GROUP}`] };
            const rows = parts.reduce((a, x) => a + x.rows, 0);
            const rowBytes = dtype === 'q8' ? width + 4 * width / PLE_GROUP : width * (dtype === 'f16' ? 2 : 4);
            let pleEos = cfg.eos_token_id ?? null;
            if (Array.isArray(pleEos)) pleEos = pleEos[0];
            manifest.ple = {
                file: 'ple.bin', rows, width, dtype, ...(dtype === 'q8' ? { group: PLE_GROUP } : {}),
                multipliers: buffers.layer_multipliers, head_offsets: buffers.ngram_heads_offsets,
                head_vocab_sizes: buffers.ngram_heads_vocab_sizes, layer: li,
                ngram_size: ple.ngram, heads_per_ngram: ple.perNgram, embed_dim: ple.dim, conv_kernel: ple.conv,
                // The PLE conv is dilated by the n-gram order.
                dilation: ple.ngram, eos_token_id: pleEos,
            };
            files['ple.bin'] = { kind: 'ple', parts, width, rowBytes, rows, size: rows * rowBytes };
        }

        // qwen4's draft head: a whole qwen4 block (gated attention, indexer,
        // hyper-connection sites, the MoE's router and shared expert) under
        // mtp.layers.0, the fc halves already separate, its own stream mixer in
        // place of mtp.norm. Its routed experts go to mtp.experts.bin. Optional:
        // skipped cleanly (with a warning) if incomplete or incompatible.
        if (hybrid && cfg.mtp_num_hidden_layers && !has('mtp.fc.weight') && has('mtp.fc_embedding.weight')) {
            if (!(moe && hc && indexer)) {
                mtpWarnings.push('skipped optional MTP draft head: qwen4 MTP layout requires MoE, hyper-connections, and indexer');
            } else {
                try {
                    const p = 'mtp.layers.0';
                    const v = Math.min(mtpVocab, d.vocab);
                    const table = tied ? 'model.embed_tokens.weight' : 'lm_head.weight';
                    const mtpSpecs = [
                        R.whole('enorm', 'mtp.pre_fc_norm_embedding.weight', { add: 1 }),
                        R.whole('hnorm', 'mtp.pre_fc_norm_hidden.weight', { add: 1 }),
                        R.whole('fc_e', 'mtp.fc_embedding.weight'),
                        R.whole('fc_h', 'mtp.fc_hidden.weight'),
                        ...fullAttn(R, p, d, { plusOne: true, gate: true, qkNorm: true, ffn: false, norms: false }),
                        ...indexerTensors(R, p), ...hcSites(R, p), ...moeFfn(R, p, moe),
                        ...mixer('mtp.hyper_connection_mixer'),
                        R.pick('embed_draft', 'model.embed_tokens.weight', [[0, v]], [hidden]),
                        R.pick('head_draft', table, [[0, v]], [hidden]),
                    ];
                    if (!specsAreFloat(mtpSpecs, keys)) throw new RecipeError('optional qwen4 MTP contains non-float tensors');
                    validate(mtpSpecs, keys);
                    const mtpFile = layout(mtpSpecs, dtype);
                    const expert = (e) => expertTensors(R, p, e);
                    for (let e = 0; e < moe.nExp; e++) {
                        const eSpecs = expert(e);
                        if (!specsAreFloat(eSpecs, keys)) throw new RecipeError('optional qwen4 MTP experts contain non-float tensors');
                        validate(eSpecs, keys);
                    }
                    const { entries, size } = layout(expert(0), dtype);
                    const record = Math.ceil(size / EXPERT_ALIGN) * EXPERT_ALIGN;
                    manifest.files['mtp.bin'] = mtpFile.entries;
                    files['mtp.bin'] = { kind: 'tensors', specs: mtpSpecs, entries: mtpFile.entries, size: mtpFile.size };
                    manifest.mtp = { file: 'mtp.bin', draft_vocab: v, qwen4: true };
                    manifest.experts.mtp = { file: 'mtp.experts.bin', experts: moe.nExp, record_bytes: record,
                        align: EXPERT_ALIGN, size: moe.nExp * record, slices: entries };
                    files['mtp.experts.bin'] = { kind: 'experts', count: moe.nExp, record, expert, size: moe.nExp * record };
                } catch (e) {
                    if (!(e instanceof RecipeError)) throw e;
                    mtpWarnings.push(`skipped optional MTP draft head: ${e.message}`);
                }
            }
        }

        // The multi-token-prediction draft head: one dense full-attention layer
        // between an fc over [embedding | hidden] and the shared head. Optional:
        // hybrid MoE checkpoints whose mtp.layers.0 uses a routed FFN (no dense
        // mlp.gate_proj.weight) are skipped cleanly (with a warning).
        if (hybrid && cfg.mtp_num_hidden_layers && has('mtp.fc.weight')) {
            if (!has('mtp.layers.0.mlp.gate_proj.weight')) {
                mtpWarnings.push('skipped optional MTP draft head: mtp.layers.0 does not use a dense FFN');
            } else {
                try {
                    const fc = R.shapeOf('mtp.fc.weight');
                    if (fc[0] !== hidden || fc[1] !== 2 * hidden) {
                        throw new RecipeError(`mtp.fc.weight is [${fc}], expected [${hidden}, ${2 * hidden}]`);
                    }
                    const v = Math.min(mtpVocab, d.vocab);
                    const table = tied ? 'model.embed_tokens.weight' : 'lm_head.weight';
                    const mtpSpecs = [
                        R.whole('enorm', 'mtp.pre_fc_norm_embedding.weight', { add: 1 }),
                        R.whole('hnorm', 'mtp.pre_fc_norm_hidden.weight', { add: 1 }),
                        { name: 'fc_e', shape: [hidden, hidden], add: 0, srcWidth: 2 * hidden, col0: 0,
                          parts: [{ key: 'mtp.fc.weight', r0: 0, n: hidden }] },
                        { name: 'fc_h', shape: [hidden, hidden], add: 0, srcWidth: 2 * hidden, col0: hidden,
                          parts: [{ key: 'mtp.fc.weight', r0: 0, n: hidden }] },
                        ...fullAttn(R, 'mtp.layers.0', d, { plusOne: true, gate: true, qkNorm: true, ffn: true }),
                        R.whole('mtp_norm', 'mtp.norm.weight', { add: 1 }),
                        R.pick('embed_draft', 'model.embed_tokens.weight', [[0, v]], [hidden]),
                        R.pick('head_draft', table, [[0, v]], [hidden]),
                    ];
                    if (!specsAreFloat(mtpSpecs, keys)) throw new RecipeError('optional MTP contains non-float tensors');
                    validate(mtpSpecs, keys);
                    const mtpFile = layout(mtpSpecs, dtype);
                    manifest.files['mtp.bin'] = mtpFile.entries;
                    files['mtp.bin'] = { kind: 'tensors', specs: mtpSpecs, entries: mtpFile.entries, size: mtpFile.size };
                    manifest.mtp = { file: 'mtp.bin', draft_vocab: v };
                } catch (e) {
                    if (!(e instanceof RecipeError)) throw e;
                    mtpWarnings.push(`skipped optional MTP draft head: ${e.message}`);
                }
            }
        }
    } catch (e) {
        if (e instanceof RecipeError) return { errors: [e.message] };
        throw e;
    }

    // The tensor diff proves the weights are the ones the kernels read. It
    // cannot see a config switch that changes the arithmetic without changing
    // a tensor, so a family nobody has run against its reference says so.
    const warnings = [
        ...(VERIFIED_TYPES.includes(cfg.model_type) ? [] : [
            `model_type '${cfg.model_type}' has not been checked against its reference implementation: ` +
            `its weights have the shape the kernels run, but a config option this converter does not ` +
            `know could make its output differ`]),
        ...mtpWarnings,
    ];
    return { errors: [], warnings, manifest, files };
}

// Which of the client's prompt wrappers a chat template is, by the tokens it
// uses. web/prompt.js implements exactly these; anything else falls back to
// a User:/Assistant: transcript.
export function chatFormat(template) {
    if (!template) return null;
    if (template.includes('<|im_start|>')) {
        // Qwen4 puts tool results in their own <|im_start|>tool\n turn (and
        // tight <think> with no padding newline). Checked before 'qwen' since
        // Qwen4's compat template also mentions enable_thinking.
        if (template.includes('<|im_start|>tool\\n') || template.includes('<|im_start|>tool\n')) return 'qwen4';
        return template.includes('enable_thinking') ? 'qwen' : 'chatml';
    }
    if (template.includes('<|start_header_id|>') && template.includes('<|eot_id|>')) return 'llama3';
    if (template.includes('<｜User｜>') && template.includes('<｜Assistant｜>')) return 'deepseek_v41';
    return null;
}
