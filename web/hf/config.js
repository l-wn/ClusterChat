import { isDsv41, quantProblem, DSV41_READ } from './dsv41.js';

// Reads a HuggingFace config.json strictly: every setting in it must be one
// this converter knows the meaning of. A setting it does not know refuses the
// model and is named, because it may change what the model computes without
// changing a single weight (SmolLM3's no_rope_layers turns the position
// rotation off in some layers of what is otherwise a Llama checkpoint).
//
// Each key falls in one of three classes:
//
//   READ    the converter uses the value (ingest.js checks it where it is used)
//   MUST    understood, and only some values are implemented: a function
//           returning the reason the value cannot run, or null
//   INERT   cannot change what text inference computes
//
// This closes "a setting nobody looked at". It cannot see behaviour a model's
// code hardcodes with no setting at all (Gemma scales its embeddings); that
// is what the family name is for, and why ingest.js warns on a family that
// has not been diffed against its reference.
//
// The list of inert keys grows: tools that re-upload checkpoints add their
// own. A refusal names the key, so adding one is a line here with its reason.

const READ = new Set([
    'model_type', 'vocab_size', 'hidden_size', 'intermediate_size', 'num_hidden_layers',
    'num_attention_heads', 'num_key_value_heads', 'head_dim', 'max_position_embeddings',
    'rms_norm_eps', 'tie_word_embeddings', 'bos_token_id', 'eos_token_id',
    // Checked against the tensors the checkpoint actually has (ingest.js).
    'attention_bias', 'use_qk_norm',
    // RoPE: flat in older configs, nested in rope_parameters since transformers 5.
    'rope_theta', 'rope_scaling', 'rope_parameters', 'partial_rotary_factor',
    // The hybrid family (Gated DeltaNet + full attention).
    'layer_types', 'full_attention_interval', 'linear_conv_kernel_dim', 'linear_key_head_dim',
    'linear_value_head_dim', 'linear_num_key_heads', 'linear_num_value_heads', 'mtp_num_hidden_layers',
    // Mixture of experts.
    'num_experts', 'n_routed_experts', 'num_local_experts', 'num_experts_per_tok',
    'moe_intermediate_size', 'shared_expert_intermediate_size', 'norm_topk_prob',
    'decoder_sparse_step', 'mlp_only_layers',
    // qwen4_exp: hyper-connections, the QSA indexer (indexer_*), the PLE
    // n-gram table (ple_*, and the seed its hash multipliers are checked
    // against).
    'hc_count', 'hc_lowrank', 'ple_layer_ids', 'ngram_size', 'heads_per_ngram', 'seed',
    // How the table's head sizes were derived and how it is sharded on disk.
    // The sizes themselves ship as buffers in the checkpoint, which is what
    // the converter reads; these only produced them.
    'ngram_vocab_size_base', 'make_ngram_vocab_size_divisible_by', 'split_ngram_parts',
    // The draft head's own sub-config. The head is converted and not run.
    'mtp', 'num_mtp_layers', 'mtp_layer_types',
]);
const READ_PATTERNS = [/^indexer_/, /^ple_/];

// Keys only one family reads: another family's config carrying one is still
// refused as unknown. (Looked up at call time: dsv41.js imports this module.)
const familyReads = (type, key) => isDsv41(type) && DSV41_READ.has(key);

// Every Qwen 4 family (experimental Flash-Next and release Qwen4 MoE).
export const isQwen4 = (type) => /^qwen4(?:_|$)/.test(String(type ?? ''));

const slidingWindow = (cfg) => {
    // DeepSeek V4.1's window is its own attention kernel's (dsv41.js).
    if (isDsv41(cfg.model_type)) return null;
    const sw = cfg.sliding_window;
    return sw && (cfg.use_sliding_window ?? true) && sw < (cfg.max_position_embeddings ?? 2 ** 30)
        ? `sliding_window=${sw}: causal_softmax masks only the future, not a window, ` +
          `so long contexts would attend too far back` : null;
};
const only = (want, why) => (v) => (want.includes(v) ? null : `${why} (it is ${JSON.stringify(v)})`);

const MUST = {
    hidden_act: only(['silu', 'swish'], 'hidden_act: the MLP kernel is silu(gate)*up'),
    hidden_activation: only(['silu', 'swish'], 'hidden_activation: the MLP kernel is silu(gate)*up'),
    mlp_bias: only([false], 'mlp_bias: the MLP projections are matmuls with no bias'),
    qkv_bias: only([false], 'qkv_bias: a fused or biased qkv projection is another layout'),
    use_mrope: only([false], 'use_mrope: multimodal position grids are not implemented'),
    rope_interleaved: only([false], 'rope_interleaved: the kernel pairs (i, i+D/2), not (2i, 2i+1)'),
    is_encoder_decoder: only([false], 'encoder-decoder models are not supported; this is a decoder-only stack'),
    add_cross_attention: only([false], 'add_cross_attention: there is no cross-attention kernel'),
    // The three window settings mean one thing together.
    sliding_window: (v, cfg) => slidingWindow(cfg),
    use_sliding_window: (v, cfg) => slidingWindow(cfg),
    max_window_layers: (v, cfg) => slidingWindow(cfg),
    no_rope_layers: (v) => (Array.isArray(v) && v.every(Boolean) ? null
        : 'no_rope_layers turns RoPE off in some layers (SmolLM3); the kernels rotate in every layer'),
    // Without the list, the model class derives it from the interval.
    no_rope_layer_interval: (v, cfg) => (Array.isArray(cfg.no_rope_layers) ? null
        : `no_rope_layer_interval=${v} turns RoPE off in every ${v}th layer; the kernels rotate in every layer`),
    // The hybrid family. HuggingFace's implementation reads none of these
    // three: it always gates the attention output with a sigmoid, always uses
    // silu in the gated norm, and has no MTP head. The kernels do what it
    // does, so a checkpoint that says otherwise was trained as something else.
    attn_output_gate: only([true], 'attn_output_gate: the full-attention kernel always applies the output gate'),
    // Qwen 4 reads it, and both of its values have a kernel (the
    // manifest's gated_norm_act).
    output_gate_type: (v, cfg) => (isQwen4(cfg.model_type)
        ? only(['silu', 'swish', 'sigmoid'], 'output_gate_type: the gated norm kernel has silu and sigmoid')(v)
        : only(['swish', 'silu'], "output_gate_type: this family's gated norm is silu whatever the config says")(v)),
    mtp_use_dedicated_embeddings: only([false],
        'mtp_use_dedicated_embeddings: the draft head shares the trunk embeddings'),
    // DeepSeek V4.1 ships quantized only; its one format is converted.
    quantization_config: (v, cfg) => (isDsv41(cfg.model_type) ? quantProblem(v)
        : 'quantization_config: the weights are already quantized; only float checkpoints convert'),
    auto_map: () => "auto_map: the model is defined by Python code inside the repository, which this converter cannot read",
};

const INERT = new Set([
    // Bookkeeping about the file or the tool that wrote it.
    'architectures', 'torch_dtype', 'dtype', 'transformers_version', 'transformers.js_config',
    'unsloth_fixed', 'unsloth_fixed_mtp', 'is_llama_config', 'tokenizer_class', 'model_name',
    'name_or_path', 'modification_notice',
    // A context length under another name; the manifest takes max_position_embeddings.
    'max_sequence_length', 'seq_length', 'max_seq_len',
    // Training only.
    'initializer_range', 'pretraining_tp', 'router_aux_loss_coef', 'gradient_checkpointing',
    'problem_type', 'finetuning_task', 'task_specific_params', 'id2label', 'label2id',
    // What a forward pass returns or caches, not what it computes.
    'use_cache', 'cache_implementation', 'output_router_logits', 'output_attentions',
    'output_hidden_states', 'return_dict', 'use_return_dict', 'torchscript', 'is_decoder',
    // How many cache states the reference keeps per layer: derived by the
    // config class from whether there is a PLE layer, read by nothing.
    'number_of_conv_states',
    // The precision HuggingFace runs the recurrent state in; the kernels are f32.
    'mamba_ssm_dtype',
    // Token ids the engine does not use (padding, and the tokenizer's own).
    'pad_token_id', 'sep_token_id', 'decoder_start_token_id',
    // Sampling defaults that older transformers versions wrote into config.json.
    'max_length', 'min_length', 'do_sample', 'early_stopping', 'num_beams', 'num_beam_groups',
    'diversity_penalty', 'temperature', 'top_k', 'top_p', 'typical_p', 'repetition_penalty',
    'length_penalty', 'no_repeat_ngram_size', 'encoder_no_repeat_ngram_size', 'bad_words_ids',
    'num_return_sequences', 'output_scores', 'return_dict_in_generate', 'forced_bos_token_id',
    'forced_eos_token_id', 'remove_invalid_values', 'exponential_decay_length_penalty',
    'suppress_tokens', 'begin_suppress_tokens', 'chunk_size_feed_forward', 'prefix',
]);
// Dropout is off at inference; a leading underscore is transformers' private
// bookkeeping (_name_or_path); a *_version records a tool.
const INERT_PATTERNS = [/dropout/, /_pdrop$/, /^_/, /_version$/];

// Inside rope_parameters / rope_scaling. Which rope_type is implemented is
// ingest.js's check; an unknown key here is a scaling scheme's own parameter.
const ROPE = new Set(['rope_theta', 'rope_type', 'type', 'factor', 'low_freq_factor', 'high_freq_factor',
                      'original_max_position_embeddings', 'partial_rotary_factor',
                      // Multimodal position grids; for text they collapse to 1-D (ingest.js checks the sections).
                      'mrope_section', 'mrope_interleaved']);

// The top level of a composite (vision + text) config: only the text model
// is run, and its settings are in text_config.
const COMPOSITE = new Set(['text_config', 'vision_config', 'model_type', 'tie_word_embeddings',
                           'image_token_id', 'video_token_id', 'vision_start_token_id',
                           'vision_end_token_id', 'language_model_only',
                           // Repeated from the text config by some exporters; the
                           // text config's own values are the ones read.
                           'eos_token_id', 'bos_token_id', 'hidden_size', 'rope_parameters',
                           'mtp_num_hidden_layers']);

// The four numbers Llama 3's frequency rescale needs.
export const LLAMA3_ROPE_KEYS = ['factor', 'low_freq_factor', 'high_freq_factor',
                                 'original_max_position_embeddings'];

const inert = (key) => INERT.has(key) || INERT_PATTERNS.some((p) => p.test(key));
const show = (v) => {
    const s = JSON.stringify(v);
    return s.length > 60 ? `${s.slice(0, 57)}...` : s;
};
const unknown = (key, v, where = '') =>
    `config sets ${where}${key} (${show(v)}), which this converter does not know; ` +
    `it may change what the model computes`;

// Which class a setting is in: 'read', 'must', 'inert' or 'unknown'. `where`
// is '' for the text model's own settings, 'rope' inside rope_parameters /
// rope_scaling, 'composite' at the top of a vision + text config. The check
// below and the survey's census (tools/hf-survey.mjs) both go through this.
export function classify(key, where = '') {
    if (where === 'rope') return ROPE.has(key) ? 'read' : 'unknown';
    if (where === 'composite' && COMPOSITE.has(key)) return 'read';
    if (Object.hasOwn(MUST, key)) return 'must';
    if (where === '' && (READ.has(key) || READ_PATTERNS.some((p) => p.test(key)))) return 'read';
    return inert(key) ? 'inert' : 'unknown';
}

// Every reason the config alone gives for not running the model.
export function checkConfig(config) {
    const errs = [];
    const add = (e) => { if (e && !errs.includes(e)) errs.push(e); };
    const composite = config.text_config && typeof config.text_config === 'object';
    const cfg = composite ? config.text_config : config;

    if (composite) {
        for (const [key, v] of Object.entries(config)) {
            if (v === null || COMPOSITE.has(key) || inert(key)) continue;
            add(Object.hasOwn(MUST, key) ? MUST[key](v, config) : unknown(key, v));
        }
    }
    if (String(cfg.model_type ?? '').startsWith('gemma')) {
        add(`model_type ${cfg.model_type}: Gemma normalises with (1 + weight) and scales ` +
            `embeddings by sqrt(hidden); the rmsnorm kernel does neither`);
    }
    for (const [key, v] of Object.entries(cfg)) {
        if (v === null) continue;                 // unset
        if (Object.hasOwn(MUST, key)) { add(MUST[key](v, cfg)); continue; }
        if (READ.has(key) || READ_PATTERNS.some((p) => p.test(key)) || familyReads(cfg.model_type, key)
            || inert(key)) continue;
        add(unknown(key, v));
    }
    // Its YaRN (on the compressed layers only) is checked with the rest of
    // its settings (dsv41.js configProblems).
    if (isDsv41(cfg.model_type)) return errs;
    // Which position scheme: the kernel has the plain form and Llama 3's.
    // Validate both rope_parameters and rope_scaling when both are present so
    // an unsupported scaling in one is never masked by a default in the other.
    for (const nest of ['rope_parameters', 'rope_scaling']) {
        const rope = cfg[nest];
        if (!rope || typeof rope !== 'object') continue;
        const ropeType = rope.rope_type || rope.type || 'default';
        if (ropeType === 'llama3') {
            const missing = LLAMA3_ROPE_KEYS.filter((k) => !Object.hasOwn(rope, k));
            if (missing.length) add(`rope_type 'llama3' but ${nest} is missing ${missing.join(', ')}`);
        } else if (ropeType !== 'default') {
            add(`rope_type '${ropeType}': the rope kernel implements only the plain form ` +
                `and Llama 3's NTK-aware ('llama3') scaling`);
        }
        for (const [key, v] of Object.entries(rope)) {
            if (v !== null && !ROPE.has(key)) add(unknown(key, v, `${nest}.`));
        }
    }
    return errs;
}

// What each verified family's model class assumes for a setting config.json
// leaves out (transformers' Configuration classes). A config is written as a
// diff against these, so a missing key is not "no value".
const HYBRID = { head_dim: 256, linear_conv_kernel_dim: 4, linear_key_head_dim: 128,
                 linear_value_head_dim: 128, linear_num_key_heads: 16, linear_num_value_heads: 32 };
const COMMON = { hidden_act: 'silu', rms_norm_eps: 1e-6, max_position_embeddings: 32768 };
export const FAMILY_DEFAULTS = {
    llama: { ...COMMON, max_position_embeddings: 2048, bos_token_id: 1, eos_token_id: 2 },
    qwen2: { ...COMMON, num_key_value_heads: 32 },
    qwen3: { ...COMMON, num_key_value_heads: 32, head_dim: 128 },
    qwen3_moe: { ...COMMON, num_key_value_heads: 4, decoder_sparse_step: 1, moe_intermediate_size: 768,
                 num_experts_per_tok: 8, norm_topk_prob: false },
    qwen3_next: { ...COMMON, ...HYBRID, num_key_value_heads: 2, decoder_sparse_step: 1,
                  moe_intermediate_size: 512, shared_expert_intermediate_size: 512,
                  num_experts_per_tok: 10, norm_topk_prob: true },
    qwen3_5_text: { ...COMMON, ...HYBRID, num_key_value_heads: 4 },
    // The Qwen3.5 hybrid with routed FFNs. norm_topk_prob is not a setting of
    // this family at all: its router renormalises the top-k weights
    // unconditionally (modeling_qwen3_5_moe.py), so it is true here, where a
    // config that never mentions it would otherwise read as false.
    qwen3_5_moe_text: { ...COMMON, ...HYBRID, num_key_value_heads: 2, num_experts: 256, num_experts_per_tok: 8,
                        moe_intermediate_size: 512, shared_expert_intermediate_size: 512, norm_topk_prob: true },
};
// Qwen 4 (experimental Flash-Next and release Qwen4 MoE): the hybrid with
// hyper-connections, the QSA indexer and PLE. Its class turns
// hyper-connections on by default; qwen4_moe also defaults indexer_*.
FAMILY_DEFAULTS.qwen4_exp_text = { ...COMMON, ...HYBRID, num_key_value_heads: 2, num_experts: 512,
    num_experts_per_tok: 10, moe_intermediate_size: 512, shared_expert_intermediate_size: 512,
    norm_topk_prob: true, hc_count: 4, hc_lowrank: 320, ple_embed_dim: 2048, ple_conv_kernel_size: 4,
    ngram_size: 3, heads_per_ngram: 8, seed: 1234 };
FAMILY_DEFAULTS.qwen4_exp = FAMILY_DEFAULTS.qwen4_exp_text;
FAMILY_DEFAULTS.qwen4_moe_text = { ...FAMILY_DEFAULTS.qwen4_exp_text,
    indexer_n_heads: 4, indexer_kv_heads: 1, indexer_head_dim: 256,
    indexer_budget: 2048, indexer_compress_ratio: 4 };
FAMILY_DEFAULTS.qwen4_moe = FAMILY_DEFAULTS.qwen4_moe_text;
FAMILY_DEFAULTS.qwen3_5 = FAMILY_DEFAULTS.qwen3_5_text;
FAMILY_DEFAULTS.qwen3_5_moe = FAMILY_DEFAULTS.qwen3_5_moe_text;
// DeepSeek V4.1: no transformers class supplies defaults (the release's own
// inference/model.py is the reference), so its config must state every
// setting it uses (dsv41.js refuses one that leaves any out).
FAMILY_DEFAULTS.deepseek_v41_text = {};
FAMILY_DEFAULTS.deepseek_v41 = FAMILY_DEFAULTS.deepseek_v41_text;

export const VERIFIED_TYPES = Object.keys(FAMILY_DEFAULTS);

// Settings whose default is the model class's business. For a family this
// file has no defaults for, leaving one out is a reason not to run it.
const NEEDS_VALUE = ['rms_norm_eps', 'max_position_embeddings', 'num_key_value_heads'];

// The text config with its family's defaults filled in, and the reasons a
// missing setting cannot be filled.
export function withDefaults(cfg) {
    const defaults = Object.hasOwn(FAMILY_DEFAULTS, cfg.model_type) ? FAMILY_DEFAULTS[cfg.model_type] : null;
    if (defaults) {
        const set = Object.fromEntries(Object.entries(cfg).filter(([, v]) => v !== null));
        return { cfg: { ...cfg, ...defaults, ...set }, errors: [] };
    }
    const errors = NEEDS_VALUE.filter((k) => cfg[k] == null).map((k) =>
        `config leaves out ${k}; its default belongs to model_type '${cfg.model_type}', ` +
        `which this converter has no defaults for`);
    const rope = cfg.rope_parameters ?? cfg.rope_scaling ?? {};
    if (cfg.rope_theta == null && rope?.rope_theta == null) {
        errors.push(`config leaves out rope_theta; its default belongs to model_type '${cfg.model_type}'`);
    }
    return { cfg, errors };
}
