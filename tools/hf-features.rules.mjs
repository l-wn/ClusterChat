// The features of tools/hf-features.mjs: each one buildable thing that would
// let more HuggingFace models run, and the rules that say which of a repo's
// refusal reasons it removes. This file is the judgement in that analysis;
// everything else is counting. Review it as a list of claims.
//
//   kind     what sort of work: table (the strict config table or the
//            converter's drop-list), tokenizer, converter, kernel, product
//   effort   S (a day or two), M (about a week), L (weeks: new kernels and a
//            reference to verify against). Estimates, not measurements.
//   basis    how the claim was established: 'code' (the family's reference
//            implementation was read against the kernels), 'dossier' (tensor
//            names, shapes and settings), 'reasons' (the refusal text only)
//
// A rule is { feature, test } where test sees one reason kind and the repo.
// The first rule that matches a reason claims it. Reasons no rule claims fall
// to the repo's family (below) or are reported as unmapped.

import { FAR, notChat } from '../web/hf/verdict.js';

export const FEATURES = {
    // --- product: reaching the weights at all ---
    'resolve-base': { kind: 'product', effort: 'S', basis: 'dossier',
        name: 'Resolve a re-upload to its original',
        what: 'A GGUF-only or re-quantized repo names its base model in its tags (or its name). Load that instead, and say so.' },
    'access-token': { kind: 'product', effort: 'S', basis: 'reasons',
        name: 'Access token for gated repos',
        what: 'Send a HuggingFace token with the requests. The tools already honour HF_TOKEN; the product has no place to enter one.' },
    'read-gguf': { kind: 'converter', effort: 'L', basis: 'reasons',
        name: 'Read GGUF weights directly',
        what: 'For a GGUF-only model with no original anywhere: parse GGUF, de-quantize its blocks and re-quantize to q8. Lossy twice over, and a second tensor naming scheme.' },
    'read-bin': { kind: 'converter', effort: 'M', basis: 'reasons',
        name: 'Read PyTorch .bin weights',
        what: 'A pickle inside a zip. Ranges are possible (the zip is stored, not deflated) but the pickle must be parsed safely.' },

    // --- table: no new arithmetic ---
    'table-fixes': { kind: 'table', effort: 'S', basis: 'code',
        name: 'Config table and drop-list fixes',
        what: 'Settings the strict check refuses that change nothing: eos_token_id / hidden_size repeated at the top of a composite config, qkv_bias: false, use_qk_norm matching the tensors, use_mrope: false, max_sequence_length and other bookkeeping; and saved buffers (rotary_emb.inv_freq) the converter should ignore.' },
    'family-defaults': { kind: 'table', effort: 'S', basis: 'code',
        name: 'Generated family defaults',
        what: 'Fill a missing setting from the family\'s transformers config class (tools/hf_family_defaults.py) instead of refusing.' },
    'verify-qwen3_5_moe': { kind: 'kernel', effort: 'S', basis: 'dossier',
        name: 'Verify the Qwen3.5 hybrid-MoE family',
        what: 'qwen3_5_moe_text passes every check already; its kernels are the hybrid family\'s plus the MoE FFN. Needs an oracle run against the reference before it is called supported.' },

    // --- tokenizer ---
    'tok-sentencepiece-bpe': { kind: 'tokenizer', effort: 'M', basis: 'dossier',
        name: 'SentencePiece-style BPE tokenizer',
        what: 'tokenizer.json with model BPE and no ByteLevel step: a Metaspace pre-tokenizer or a Prepend/Replace normalizer, score-ordered merges, byte fallback. Llama 2, Mistral, Phi-3, TinyLlama.' },
    'tok-sentencepiece-file': { kind: 'tokenizer', effort: 'M', basis: 'reasons',
        name: 'SentencePiece model file',
        what: 'No tokenizer.json at all, only tokenizer.model (a protobuf). Parse it and run BPE or Unigram from it.' },
    'tok-unigram': { kind: 'tokenizer', effort: 'M', basis: 'reasons',
        name: 'Unigram tokenizer',
        what: 'A different algorithm from BPE (Viterbi over piece scores).' },
    'tok-pretok-variants': { kind: 'tokenizer', effort: 'S', basis: 'dossier',
        name: 'More pre-tokenizer shapes',
        what: 'Byte-level BPE whose pre-tokenizer the client refuses: add_prefix_space, a Split with another behaviour, several Split steps, Split with Digits.' },
    'tok-split-only': { kind: 'tokenizer', effort: 'M', basis: 'dossier',
        name: 'BPE over a Split, no ByteLevel',
        what: 'Gemma-style: pieces are text, not bytes, with a Split pre-tokenizer and its own normalizer.' },
    'tok-legacy-json': { kind: 'tokenizer', effort: 'S', basis: 'dossier',
        name: 'Old tokenizer.json without model.type',
        what: 'Early files leave the type out; with a vocab and merges it is BPE.' },
    'tok-missing': { kind: 'tokenizer', effort: 'M', basis: 'reasons',
        name: 'Tokenizer from another repo',
        what: 'The repo ships no tokenizer; it would have to come from its base model.' },

    // --- converter and small kernel changes on a Llama-shaped block ---
    'attn-bias': { kind: 'kernel', effort: 'M', basis: 'code',
        name: 'Attention biases on q, k, v',
        what: 'Qwen2 / Qwen2.5 are Llama blocks whose q, k and v projections have a bias (o_proj and the MLP do not). Three bias vectors per layer and an add after each matmul.' },
    'attn-width': { kind: 'kernel', effort: 'S', basis: 'code',
        name: 'Attention width other than hidden, without QK-norm',
        what: 'n_head * head_dim != hidden_size. The Qwen3 path already handles it; the plain Llama path assumes they are equal.' },
    'granite-scalars': { kind: 'converter', effort: 'S', basis: 'code',
        name: 'Granite\'s four scalar multipliers',
        what: 'embedding_multiplier, attention_multiplier, residual_multiplier, logits_scaling: constants that can be folded into the embedding, q_proj, o_proj/down_proj and the head at conversion.' },
    'rope-per-layer': { kind: 'kernel', effort: 'S', basis: 'code',
        name: 'RoPE switched off per layer',
        what: 'SmolLM3: no_rope_layers lists layers that skip the rotation.' },
    'rope-yarn': { kind: 'kernel', effort: 'M', basis: 'dossier',
        name: 'YaRN RoPE scaling',
        what: 'Another frequency table (built on the CPU, like llama3\'s) and an attention factor on the rotated vectors.' },
    'rope-other': { kind: 'kernel', effort: 'S', basis: 'reasons',
        name: 'Linear / dynamic RoPE scaling',
        what: 'Positions scaled by a constant factor before the rotation.' },
    'post-norm': { kind: 'kernel', effort: 'M', basis: 'code',
        name: 'Norm after the sublayer',
        what: 'OLMo 2 normalises the attention and MLP outputs instead of their inputs.' },
    'sliding-window': { kind: 'kernel', effort: 'M', basis: 'code',
        name: 'Sliding-window attention',
        what: 'A causal mask that also forgets positions further back than the window.' },
    'moe-mixtral': { kind: 'converter', effort: 'M', basis: 'dossier',
        name: 'Mixtral-shaped MoE',
        what: 'block_sparse_moe: a router and experts w1/w2/w3, top-k softmax routing. Close to the Qwen3 MoE path with other tensor names; the routing rule needs checking per family.' },
    'activations': { kind: 'kernel', effort: 'S', basis: 'reasons',
        name: 'MLP activations other than SiLU',
        what: 'GELU and its variants in the gated MLP.' },
    'custom-code': { kind: 'kernel', effort: 'L', basis: 'reasons',
        name: 'Models defined by code in their own repo',
        what: 'auto_map: the architecture is whatever the repo\'s Python says. Each is its own project; counted here so they are not mistaken for near misses.' },
};

// Features that exist now. A repo whose every need is here runs today; the
// rest of the analysis is about what is not built yet.
export const BUILT = new Set(['resolve-base', 'access-token', 'table-fixes', 'attn-bias', 'verify-qwen3_5_moe']);

// Families the analysis reads closely: a reason of theirs that no rule claims
// is a gap in this file, and is reported as unmapped rather than hidden
// behind "support the family".
export const NEAR = new Set(['llama', 'qwen3', 'qwen3_moe', 'qwen3_next', 'qwen3_5_text', 'qwen3_5', 'qwen3_5_moe_text', 'qwen3_5_moe',
                             'qwen2', 'mistral', 'granite', 'smollm3', 'olmo2']);

// The popular families that are another architecture, with what they are made
// of (from their settings and tensor names; the reference code was read only
// for the families in NEAR). One feature each; the notes say
// which pieces are shared, which is where a kernel pays twice.
// The far families' dossier lives with the page's verdicts (web/hf/verdict.js),
// which show it under an `architecture` headline.
export { FAR };

// Families whose feature is smaller than "weeks of kernels".
export const FAMILY_EFFORT = { qwen4_exp_text: 'M' };

// A re-quantized upload, recognised from its config or from what the weight
// check found in place of float tensors.
const QUANT_RE = /qweight|qzeros|weight_scale|input_scale|quant_map|absmax|weight_packed|\.biases|global_scale|g_idx|is stored as (U|I|FN_E|F8)|SCB/;
export const isQuantized = (repo) =>
    // MLX exports rename the tensors even when they keep the precision.
    repo.rec?.library === 'mlx' || repo.rec?.tags?.includes('mlx')
    || [repo.config, repo.config?.text_config].some((c) => c && (c.quantization_config || c.quantization))
    || [...repo.reasons.weights, ...repo.reasons.config].some((r) => QUANT_RE.test(r));

// Not chat models, or not models: nothing to build for them.
const TEST_RE = /tiny-random|tiny_random|-testing\/|internal-testing|\/tiny-|dummy|test-model/i;
export function outOfScope(repo) {
    if (TEST_RE.test(repo.id)) return 'a test fixture';
    if (repo.detail === 'an adapter, not a model') return 'an adapter';
    // The rest is the page's own rule (web/hf/verdict.js notChat), so the
    // survey and the create page agree on what is not a chat model.
    return notChat({ config: repo.config ?? { model_type: repo.type } });
}

const TABLE_KEYS = ['eos_token_id', 'hidden_size', 'qkv_bias', 'use_qk_norm', 'use_mrope', 'max_sequence_length', 'seq_length',
                    'name_or_path', 'modification_notice', 'max_seq_len', 'rope_parameters', 'mtp_num_hidden_layers',
                    'unsloth_fixed_mtp', 'bos_token_id', 'pad_token_id'];
const YARN_KEYS = /^unknown setting: rope_(scaling|parameters)\.(beta_fast|beta_slow|attn_factor|attention_factor|mscale|mscale_all_dim|truncate|original_max_position_embeddings)$/;
const GRANITE = /^unknown setting: (attention_multiplier|embedding_multiplier|logits_scaling|residual_multiplier)$/;

// Does the table fix really apply: the value has to be the harmless one.
function harmless(key, repo) {
    const cfg = repo.config?.text_config ?? repo.config ?? {};
    if (key === 'qkv_bias') return cfg.qkv_bias === false;
    if (key === 'use_mrope') return cfg.use_mrope === false;
    return true;
}

export const RULES = [
    { feature: 'table-fixes', test: (r, repo) => {
        const m = /^unknown setting: (\S+)$/.exec(r);
        return Boolean(m && TABLE_KEYS.includes(m[1]) && harmless(m[1], repo));
    } },
    { feature: 'table-fixes', test: (r) => /^extra tensors: self_attn\.rotary_emb\.inv_freq$/.test(r) },
    { feature: 'family-defaults', test: (r, repo) => /^unstated default: /.test(r) && repo.inLibrary },
    { feature: 'attn-bias', test: (r) => /^extra tensors: self_attn\.k_proj\.bias, self_attn\.q_proj\.bias, self_attn\.v_proj\.bias$/.test(r) },
    { feature: 'attn-width', test: (r) => /^n_head\*head_dim/.test(r) },
    { feature: 'granite-scalars', test: (r) => GRANITE.test(r) },
    { feature: 'rope-per-layer', test: (r) => /^no_rope_layer/.test(r) },
    { feature: 'rope-yarn', test: (r) => /^rope_type 'yarn'/.test(r) || YARN_KEYS.test(r) },
    { feature: 'rope-other', test: (r) => /^rope_type '(linear|dynamic)'/.test(r) },
    { feature: 'post-norm', test: (r, repo) => repo.type === 'olmo2'
        && /post_feedforward_layernorm|^missing tensors: input_layernorm\.weight$/.test(r) },
    { feature: 'sliding-window', test: (r) => /^sliding_window=/.test(r) },
    { feature: 'moe-mixtral', test: (r) => /^num_local_experts=|block_sparse_moe/.test(r) },
    { feature: 'activations', test: (r) => /^hidden_act/.test(r) },
    { feature: 'custom-code', test: (r) => /^auto_map/.test(r) },
];

// The tokenizer's own reason, from the facts the survey kept about it.
export function tokenizerFeature(repo) {
    const reason = repo.reasons.tokenizer[0];
    if (!reason) return null;
    if (/SentencePiece tokenizer/.test(reason)) return 'tok-sentencepiece-file';
    if (/^no tokenizer\.json/.test(reason) || /unreadable/.test(reason)) return 'tok-missing';
    const tok = repo.tok ?? {};
    if (tok.model === 'Unigram') return 'tok-unigram';
    if (tok.model == null) return 'tok-legacy-json';
    const pre = tok.pre_tokenizer;
    const kinds = pre?.type === 'Sequence' ? pre.pretokenizers.map((p) => p.type) : [pre?.type];
    if (!pre || kinds.includes('Metaspace')) return 'tok-sentencepiece-bpe';
    if (!kinds.includes('ByteLevel')) return 'tok-split-only';
    return 'tok-pretok-variants';
}
