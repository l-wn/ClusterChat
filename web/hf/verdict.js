// Why a HuggingFace model cannot run, in one line a person can act on, and
// which models that do run to offer instead.
//
// A refusal carries every reason the converter found (source.js), often
// dozens of config keys. This file sorts them into the one thing that
// matters most, first match wins:
//
//   access        gated or private: it needs a token
//   not-chat      a drafting head, a diffusion model, an encoder-decoder, a
//                 classifier, an adapter: not something that answers a chat
//   format        only published quantized (FP8, NVFP4, GGUF, MLX…) with no
//                 full-precision original to convert
//   architecture  a family these kernels have no kernels for
//   variant       a known family, with settings the kernels do not run
//   other         the rest (tokenizer, weights), titled by its first reason
//
// The survey tools (tools/hf-features.rules.mjs) use the same rules, so the
// page and the analysis never disagree about what a repo is. No fs, no DOM.

import { VERIFIED_TYPES } from './config.js';

// The families these kernels run, as people know them: the browse links and
// the headline's wording. Every VERIFIED_TYPES entry maps to one.
export const FAMILIES = [
    { name: 'Qwen3', types: ['qwen3'] },
    { name: 'Qwen3 MoE', types: ['qwen3_moe'] },
    { name: 'Qwen3-Next', types: ['qwen3_next'] },
    { name: 'Qwen3.5', types: ['qwen3_5', 'qwen3_5_text', 'qwen3_5_moe', 'qwen3_5_moe_text'] },
    { name: 'Qwen2 / 2.5', types: ['qwen2'] },
    { name: 'Llama', types: ['llama'] },
    { name: 'Qwen 4', types: ['qwen4_moe', 'qwen4_moe_text', 'qwen4_exp', 'qwen4_exp_text'] },
    // Published only quantized (FP8 dense, MXFP4 experts), which web/hf/dsv41.js
    // reads as it is: its fp8 / 8-bit tags don't mean "no way back".
    { name: 'DeepSeek V4.1', types: ['deepseek_v41', 'deepseek_v41_text'], nativeQuant: true },
];
export const familyOf = (type) => FAMILIES.find((f) => f.types.includes(type))?.name ?? null;

// The popular families that are another architecture, with what they are made
// of (from their settings and tensor names). Shown under an `architecture`
// headline; the survey counts what each would unlock.
export const FAR = {
    gpt2: 'GPT-2: learned absolute positions, LayerNorm, GELU, biases everywhere, Conv1D weights stored transposed. Most of its downloads are automated tests.',
    deepseek_v3: 'DeepSeek V3: multi-head latent attention (low-rank q and kv, a RoPE part and a no-position part), MoE with sigmoid scoring, grouped top-k and shared experts, YaRN.',
    deepseek_v32: 'DeepSeek V3.2: V3 plus sparse attention selected by an indexer (index_topk), the idea the qwen4 QSA kernels implement.',
    deepseek_v4: 'DeepSeek V4: the V3.2 design with a clamped SwiGLU (swiglu_limit).',
    deepseek_v2: 'DeepSeek V2: latent attention and grouped MoE, the V3 kernels\' ancestor.',
    glm_moe_dsa: 'GLM (MoE + sparse attention): the DeepSeek V3.2 design under another name.',
    glm4_moe: 'GLM-4 MoE: grouped MoE with shared experts, QK-norm, partial RoPE.',
    glm4_moe_lite: 'GLM-4 MoE Lite: latent attention and grouped MoE.',
    gpt_oss: 'gpt-oss: MoE with top-4 routing and expert biases, attention sinks, alternating sliding-window layers, YaRN, a clamped SwiGLU.',
    nemotron_h: 'Nemotron-H: Mamba state-space layers mixed with attention and MoE layers.',
    gemma2: 'Gemma 2: (1 + weight) norms, scaled embeddings, logit soft-capping, alternating sliding-window layers, GELU.',
    gemma3_text: 'Gemma 3: Gemma 2 with QK-norm in place of soft-capping and two RoPE bases.',
    gemma4_text: 'Gemma 4: Gemma 3 plus optional MoE blocks and tied key/value projections.',
    gemma4_unified_text: 'Gemma 4 (unified): as Gemma 4.',
    phi3: 'Phi-3 / Phi-4: a Llama block with fused qkv and gate/up projections (a converter split), a SentencePiece-style tokenizer, and on some sizes a long-context RoPE variant.',
    gpt_neox: 'GPT-NeoX (Pythia, StableLM): LayerNorm, GELU, fused qkv with biases, RoPE on a fraction of each head.',
    opt: 'OPT: learned positions, LayerNorm, ReLU, biases. Mostly test traffic.',
    bloom: 'BLOOM: ALiBi position biases, LayerNorm, GELU.',
    mixtral: 'Mixtral: a Mistral block with the Mixtral MoE.',
    falcon: 'Falcon: parallel attention and MLP, LayerNorm, fused qkv.',
    olmo3: 'OLMo 3: alternating sliding-window layers with YaRN.',
    ernie5_5_moe: 'ERNIE 5.5: latent attention, grouped MoE, attention sinks.',
    mimo_v2: 'MiMo v2: grouped MoE with attention sinks.',
};

const ENC_DEC = ['t5', 'bart', 'mt5', 'pegasus', 'marian', 'm2m_100', 'mbart', 'encoder-decoder', 'blenderbot'];

// The model type a config names: a composite config's text model's.
const typeOf = (config) => (config?.text_config ?? config)?.model_type ?? config?.model_type ?? null;

// What a repo is when it is not a model that answers a chat, from its config
// and file listing, or null. Worded to follow "This is ".
export function notChat({ config = null, files = [] } = {}) {
    if (!config && files.includes('adapter_config.json')) return 'an adapter (LoRA) for another model';
    if (!config) return null;
    const cfg = config.text_config ?? config;
    const type = String(typeOf(config) ?? '');
    if (cfg.num_target_layers != null || cfg.dflash_config || cfg.draft_vocab_size != null
        || cfg.target_layer_ids != null) return 'a drafting head that speeds up another model';
    if (cfg.is_causal === false || /diffusion|llada|dream/i.test(type)) return 'a diffusion language model';
    if (ENC_DEC.includes(type) || cfg.is_encoder_decoder || config.is_encoder_decoder) return 'an encoder-decoder model';
    const arch = (config.architectures ?? []).join(' ');
    if (/For(Sequence|Token)Classification|RewardModel|ForReward/.test(arch)) return 'a classifier or reward model';
    return null;
}

// The quantized format a config says its weights are in, as it reads after
// "in": "NVFP4", "FP8", "4-bit MLX". Null when it is not quantized.
export function formatOf(config) {
    for (const c of [config, config?.text_config]) {
        const q = c?.quantization_config;
        if (q) {
            const algo = q.quant_algo ?? q.quant_method ?? q.format;
            return algo ? String(algo).toUpperCase().replace(/^COMPRESSED-TENSORS$/, 'compressed-tensors') : 'a quantized format';
        }
        if (c?.quantization) return `${c.quantization.bits ?? 'low'}-bit MLX`;
    }
    return null;
}

// The headline for a model that cannot run. `copy` is repo.js reupload()'s
// answer when the repo is a copy with no readable original; `reasons` every
// reason found; `files` the repo's listing.
export function headline({ id = '', config = null, copy = null, reasons = [], files = [], gated = false } = {}) {
    const type = typeOf(config);
    const family = familyOf(type);
    const known = type != null && (VERIFIED_TYPES.includes(type) || family != null);
    // `also`: a second reason shown beside the title, when the first is not
    // the whole story (a quantized copy of a new architecture).
    const out = (kind, title, detail = null, also = null) => ({ kind, title, detail, also, type, family });

    if (gated || reasons.some((r) => /access token|gated or private/.test(r))) {
        return out('access', 'It is gated: reading it needs a HuggingFace access token.',
            'Accept its licence on HuggingFace, then load it with a token.');
    }
    const what = notChat({ config, files });
    if (what) {
        return out('not-chat', `This is ${what}, not a chat model.`,
            what.startsWith('a drafting') ? 'It cannot answer on its own. Load the model it was made for instead.' : null);
    }
    if (copy) {
        const fmt = /GGUF/.test(copy.why) ? 'as GGUF' : /MLX/.test(copy.why) ? 'as an MLX export'
            : /no safetensors/.test(copy.why) ? 'without safetensors weights'
            : `in ${formatOf(config) ?? 'a quantized format'}`;
        const archToo = config && !known && type;
        return out('format', `Only published ${fmt}, with no full-precision original to convert.`,
            null, archToo ? `architecture ${type} not supported by the kernels` : null);
    }
    if (type && !known) {
        return out('architecture', `A new architecture (${type}) these kernels do not run yet.`,
            Object.hasOwn(FAR, type) ? FAR[type] : null);
    }
    if (known && reasons.length) {
        return out('variant', `A ${family ?? type} model with settings these kernels do not run.`);
    }
    return out('other', reasons[0] ?? `${id} cannot run here yet.`);
}

// Whether a config names a mixture-of-experts model.
export const isMoe = (config) => {
    const c = config?.text_config ?? config ?? {};
    return Boolean(c.num_experts || c.n_routed_experts || c.num_local_experts || c.moe_num_experts);
};

// Up to `n` models to offer instead: `related` first (ids the page already
// checked can run, e.g. the original a copy was made from), then a
// known-good model the id itself names (a drafter "dspark_qwen3_4b_block7"
// names Qwen3-4B; a fine-tune "…-Qwen3-8B-…" its base), then the known-good
// entries closest in size on a log scale, a MoE model's own kind first. `params` is the failed model's parameter count, or null (then the
// list's own order: its first entries are the safest picks).
export function suggest({ id = '', params = null, moe = false, related = [] } = {}, list = [], n = 3) {
    const seen = new Set([id]);
    const picks = [];
    for (const r of related) {
        if (picks.length >= n || seen.has(r.id)) continue;
        seen.add(r.id);
        picks.push({ ...r, by: 'related' });
    }
    // Names compared without case or separators: "qwen3_4b" is "Qwen3-4B".
    // The longest name wins, so "Qwen3-4B-Instruct-2507" beats "Qwen3-4B"
    // only when the id spells it all out.
    const norm = (x) => String(x).toLowerCase().replace(/[^a-z0-9]/g, '');
    const own = norm(id.split('/').pop());
    const named = list.filter((e) => !seen.has(e.id) && norm(e.name).length >= 5 && own.includes(norm(e.name))
        && norm(e.name) !== own).sort((a, b) => norm(b.name).length - norm(a.name).length)[0];
    if (named && picks.length < n) { seen.add(named.id); picks.push({ ...named, by: 'named' }); }
    const rest = list.filter((e) => !seen.has(e.id));
    const score = (e, i) => {
        if (!params || !e.params) return i;
        return Math.abs(Math.log(e.params / params)) + (Boolean(e.active) !== moe ? 1 : 0);
    };
    rest.map((e, i) => ({ e, s: score(e, i) })).sort((a, b) => a.s - b.s)
        .slice(0, n - picks.length).forEach(({ e }) => picks.push({ ...e, by: 'size' }));
    return picks;
}

// "4B", "30B · 3B active", "0.6B".
export function paramsLabel(e) {
    const b = (x) => { const v = x / 1e9; return `${v >= 10 ? Math.round(v) : +v.toFixed(1)}B`; };
    if (!e?.params) return '';
    return e.active ? `${b(e.params)} · ${b(e.active)} active` : b(e.params);
}

// HuggingFace's own model list, filtered to one family's model_type tag.
export const browseUrl = (type) =>
    `https://huggingface.co/models?other=${encodeURIComponent(type)}&library=safetensors&pipeline_tag=text-generation&sort=trending`;

// --- search results ---

// Tags that say a repo's weights are not plain float safetensors.
const QUANT_TAGS = new Set(['gguf', 'fp8', '4-bit', '8-bit', 'awq', 'gptq', 'mlx', 'nvfp4', 'mxfp4', 'mxfp8',
    'bitsandbytes', 'bnb', 'compressed-tensors', 'modelopt', 'exl2', 'onnx']);
const FAMILY_TYPES = new Set(FAMILIES.flatMap((f) => f.types));
const NATIVE_QUANT_TYPES = new Set(FAMILIES.filter((f) => f.nativeQuant).flatMap((f) => f.types));

// A search result's badge, from the listing's tags alone (no request per
// result): `runs` (on the known-good list: passed the full check),
// `likely` (a family the kernels run, plain safetensors: the full check
// still decides), `original` (a quantized copy whose original the tags name;
// the page loads that instead), or `no` (another architecture, or a format
// with no way back). `known` is the set of known-good ids.
export function badge({ id, tags = [] }, known = new Set()) {
    if (known.has(id)) return { kind: 'runs', label: 'Runs' };
    const family = tags.some((t) => FAMILY_TYPES.has(t));
    const quantized = tags.some((t) => QUANT_TAGS.has(t.toLowerCase()));
    const original = baseOf(tags);
    if (quantized && tags.includes('safetensors') && tags.some((t) => NATIVE_QUANT_TYPES.has(t))) {
        return { kind: 'likely', label: 'Should run' };
    }
    if (quantized) {
        return original && family ? { kind: 'original', label: 'Loads original', original }
            : { kind: 'no', label: 'Not yet' };
    }
    if (family && tags.includes('safetensors')) return { kind: 'likely', label: 'Should run' };
    return { kind: 'no', label: 'Not yet' };
}

// The model a copy says it was quantized from (a `base_model:quantized:`
// tag), or null.
function baseOf(tags) {
    for (const t of tags) {
        const m = /^base_model:quantized:(.+\/.+)$/.exec(t);
        if (m) return m[1];
    }
    return null;
}

// Known-good entries matching what was typed, ignoring case and separators:
// "qwen3 30b" finds "Qwen3-30B-A3B-Instruct-2507".
export function matchKnown(query, list) {
    const words = String(query).toLowerCase().split(/[\s/]+/).map((w) => w.replace(/[^a-z0-9.]/g, '')).filter(Boolean);
    if (!words.length) return [];
    const flat = (s) => s.toLowerCase().replace(/[^a-z0-9.]/g, '');
    return list.filter((e) => words.every((w) => flat(e.id).includes(w)));
}

// "1.2M", "34K", "980".
export const countLabel = (n) => !n ? '' : n >= 1e6 ? `${+(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${Math.round(n / 1e3)}K` : String(n);
