// Writes tiny HuggingFace-format checkpoints (config.json, safetensors
// shards, the shard index) for tools/hf.test.mjs. One per architecture the
// HF-direct path converts, with every tensor the real family has and nothing
// trained: the values are a seeded stream, so the same files come out
// anywhere and tools/convert_hf.py's output for them can be committed as
// hashes (tools/fixtures/hf-golden.json).
//
// No Python and no network. The shapes are small but keep the awkward
// properties of the real ones: a K that is not a multiple of the q8 group, a
// checkpoint split over two shards, f32 tensors inside a bf16 checkpoint, the
// model.language_model. prefix and a vision tensor on the composite config.

import fs from 'node:fs';
import path from 'node:path';
import { pleExpectedMultipliers } from '../web/hf/ingest.js';

function prng(seed) {
    let a = seed >>> 0;
    return () => {
        a = (a + 0x6D2B79F5) >>> 0;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0);
    };
}

// Integer buffers with given values (a checkpoint's hash parameters).
const ints = (values) => new Uint8Array(BigInt64Array.from(values.map(BigInt)).buffer);

// Finite floats over a few binades, both signs, with some exact zeros and
// some values that land on a q8 rounding tie.
function fill(count, dtype, rand) {
    if (dtype === 'F32') {
        const out = new Float32Array(count);
        for (let i = 0; i < count; i++) out[i] = ((rand() / 2 ** 32) * 2 - 1) * 2 ** ((rand() % 5) - 3);
        return new Uint8Array(out.buffer);
    }
    const out = new Uint16Array(count);                  // BF16: the top half of an f32
    for (let i = 0; i < count; i++) {
        const r = rand();
        if (r % 97 === 0) { out[i] = 0; continue; }
        const sign = (r & 1) << 15;
        const exp = 124 + ((r >>> 1) % 5);               // 2^-3 .. 2^1
        const man = (r >>> 8) & 0x7f;
        out[i] = sign | (exp << 7) | man;
    }
    return new Uint8Array(out.buffer);
}

const count = (shape) => shape.reduce((a, b) => a * b, 1);

// tensors: [[name, shape, dtype?]] → two shards and their index.
function writeCheckpoint(dir, config, tensors, seed) {
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, 'config.json'), JSON.stringify(config, null, 2));
    const rand = prng(seed);
    const shards = [[], []];
    tensors.forEach((t, i) => shards[i % 2].push(t));
    const weightMap = {};
    shards.forEach((list, s) => {
        const file = `model-0000${s + 1}-of-00002.safetensors`;
        const header = { __metadata__: { format: 'pt' } };
        const blobs = [];
        let at = 0;
        for (const [name, shape, dtype = 'BF16', values = null] of list) {
            const bytes = values ? ints(values) : fill(count(shape), dtype, rand);
            header[name] = { dtype, shape, data_offsets: [at, at + bytes.byteLength] };
            blobs.push(bytes);
            at += bytes.byteLength;
            weightMap[name] = file;
        }
        let json = JSON.stringify(header);
        json += ' '.repeat((8 - (json.length % 8)) % 8);  // the format pads the header to 8 bytes
        const head = Buffer.alloc(8);
        head.writeBigUInt64LE(BigInt(json.length));
        fs.writeFileSync(path.join(dir, file), Buffer.concat([head, Buffer.from(json), ...blobs]));
    });
    fs.writeFileSync(path.join(dir, 'model.safetensors.index.json'),
        JSON.stringify({ metadata: {}, weight_map: weightMap }, null, 2));
}

const attn = (p, H, nHead, nKv, D, { qkNorm = false, gate = false } = {}) => [
    [`${p}.self_attn.q_proj.weight`, [(gate ? 2 : 1) * nHead * D, H]],
    [`${p}.self_attn.k_proj.weight`, [nKv * D, H]],
    [`${p}.self_attn.v_proj.weight`, [nKv * D, H]],
    [`${p}.self_attn.o_proj.weight`, [H, nHead * D]],
    ...(qkNorm ? [[`${p}.self_attn.q_norm.weight`, [D]], [`${p}.self_attn.k_norm.weight`, [D]]] : []),
];
const norms = (p, H) => [[`${p}.input_layernorm.weight`, [H]], [`${p}.post_attention_layernorm.weight`, [H]]];
const dense = (p, H, F) => [
    [`${p}.mlp.gate_proj.weight`, [F, H]], [`${p}.mlp.up_proj.weight`, [F, H]], [`${p}.mlp.down_proj.weight`, [H, F]]];

// Llama-shaped: GQA, untied head, llama3 RoPE scaling. H and the FFN width
// are not multiples of 64, so every q8 tensor has a short last group.
function llama(dir) {
    const H = 72, F = 136, nHead = 4, nKv = 2, D = 18, V = 300, L = 2;
    const config = {
        architectures: ['LlamaForCausalLM'], model_type: 'llama', hidden_size: H, intermediate_size: F,
        num_hidden_layers: L, num_attention_heads: nHead, num_key_value_heads: nKv, vocab_size: V,
        hidden_act: 'silu', max_position_embeddings: 512, rms_norm_eps: 1e-5, rope_theta: 500000.0,
        rope_scaling: { factor: 8.0, low_freq_factor: 1.0, high_freq_factor: 4.0,
                        original_max_position_embeddings: 256, rope_type: 'llama3' },
        tie_word_embeddings: false, bos_token_id: 1, eos_token_id: [2, 3], torch_dtype: 'bfloat16',
    };
    const tensors = [['model.embed_tokens.weight', [V, H]], ['model.norm.weight', [H]], ['lm_head.weight', [V, H]]];
    for (let i = 0; i < L; i++) {
        const p = `model.layers.${i}`;
        tensors.push(...norms(p, H), ...attn(p, H, nHead, nKv, D), ...dense(p, H, F));
    }
    writeCheckpoint(dir, config, tensors, 11);
}

// Qwen2 / Qwen2.5: a Llama block with a bias on q, k and v, a tied head, and
// the saved rotary buffer old checkpoints carry (which converts to nothing).
function qwen2(dir) {
    const H = 72, F = 136, nHead = 4, nKv = 2, D = 18, V = 300, L = 2;
    const config = {
        architectures: ['Qwen2ForCausalLM'], model_type: 'qwen2', hidden_size: H, intermediate_size: F,
        num_hidden_layers: L, num_attention_heads: nHead, num_key_value_heads: nKv, vocab_size: V,
        hidden_act: 'silu', max_position_embeddings: 512, rms_norm_eps: 1e-6, rope_theta: 1000000.0,
        sliding_window: 512, max_window_layers: 2, use_sliding_window: false,
        tie_word_embeddings: true, bos_token_id: 1, eos_token_id: 2, torch_dtype: 'bfloat16',
    };
    const tensors = [['model.embed_tokens.weight', [V, H]], ['model.norm.weight', [H]]];
    for (let i = 0; i < L; i++) {
        const p = `model.layers.${i}`;
        tensors.push(...norms(p, H), ...attn(p, H, nHead, nKv, D), ...dense(p, H, F),
            [`${p}.self_attn.q_proj.bias`, [nHead * D]], [`${p}.self_attn.k_proj.bias`, [nKv * D]],
            [`${p}.self_attn.v_proj.bias`, [nKv * D]], [`${p}.self_attn.rotary_emb.inv_freq`, [D / 2], 'F32']);
    }
    writeCheckpoint(dir, config, tensors, 55);
}

// Qwen3-MoE as the hub publishes it: QK-norm attention, per-expert Linear
// modules, one dense layer among the routed ones.
function qwen3Moe(dir) {
    const H = 64, F = 128, nHead = 4, nKv = 2, D = 16, V = 280, L = 3, nExp = 4, inter = 32;
    const config = {
        architectures: ['Qwen3MoeForCausalLM'], model_type: 'qwen3_moe', hidden_size: H, intermediate_size: F,
        num_hidden_layers: L, num_attention_heads: nHead, num_key_value_heads: nKv, head_dim: D, vocab_size: V,
        hidden_act: 'silu', max_position_embeddings: 1024, rms_norm_eps: 1e-6, rope_theta: 1000000.0,
        num_experts: nExp, num_experts_per_tok: 2, moe_intermediate_size: inter, norm_topk_prob: true,
        decoder_sparse_step: 1, mlp_only_layers: [1], tie_word_embeddings: false,
        bos_token_id: 1, eos_token_id: 2, torch_dtype: 'bfloat16',
    };
    const tensors = [['model.embed_tokens.weight', [V, H]], ['model.norm.weight', [H]], ['lm_head.weight', [V, H]]];
    for (let i = 0; i < L; i++) {
        const p = `model.layers.${i}`;
        tensors.push(...norms(p, H), ...attn(p, H, nHead, nKv, D, { qkNorm: true }));
        if (i === 1) { tensors.push(...dense(p, H, F)); continue; }
        tensors.push([`${p}.mlp.gate.weight`, [nExp, H]]);
        for (let e = 0; e < nExp; e++) {
            tensors.push([`${p}.mlp.experts.${e}.gate_proj.weight`, [inter, H]],
                         [`${p}.mlp.experts.${e}.up_proj.weight`, [inter, H]],
                         [`${p}.mlp.experts.${e}.down_proj.weight`, [H, inter]]);
        }
    }
    writeCheckpoint(dir, config, tensors, 22);
}

const linearDims = { nK: 2, nV: 4, Dk: 8, Dv: 8, K4: 4 };

// Gated DeltaNet layer, separate projections (qwen3_5) or fused (qwen3_next).
function linearAttn(p, H, { fused }) {
    const { nK, nV, Dk, Dv, K4 } = linearDims;
    const keyDim = nK * Dk, valueDim = nV * Dv, convDim = 2 * keyDim + valueDim;
    const proj = fused
        ? [[`${p}.linear_attn.in_proj_qkvz.weight`, [2 * keyDim + 2 * valueDim, H]],
           [`${p}.linear_attn.in_proj_ba.weight`, [2 * nV, H]]]
        : [[`${p}.linear_attn.in_proj_qkv.weight`, [convDim, H]],
           [`${p}.linear_attn.in_proj_z.weight`, [valueDim, H]],
           [`${p}.linear_attn.in_proj_b.weight`, [nV, H]],
           [`${p}.linear_attn.in_proj_a.weight`, [nV, H]]];
    return [...proj,
        [`${p}.linear_attn.conv1d.weight`, [convDim, 1, K4]],
        // The real checkpoints keep these two in f32 inside a bf16 file.
        [`${p}.linear_attn.A_log`, [nV], 'F32'],
        [`${p}.linear_attn.dt_bias`, [nV]],
        [`${p}.linear_attn.norm.weight`, [Dv], 'F32'],
        [`${p}.linear_attn.out_proj.weight`, [H, valueDim]]];
}

const hybridText = (H, F, nHead, nKv, D, V, layerTypes) => ({
    hidden_size: H, intermediate_size: F, num_hidden_layers: layerTypes.length,
    num_attention_heads: nHead, num_key_value_heads: nKv, head_dim: D, vocab_size: V, hidden_act: 'silu',
    max_position_embeddings: 2048, rms_norm_eps: 1e-6, layer_types: layerTypes,
    linear_conv_kernel_dim: linearDims.K4, linear_key_head_dim: linearDims.Dk,
    linear_value_head_dim: linearDims.Dv, linear_num_key_heads: linearDims.nK,
    linear_num_value_heads: linearDims.nV,
});

// Qwen3.5/3.8: a composite config, the text stack under
// model.language_model., a vision tensor to drop, and the MTP draft head.
function qwen35(dir) {
    const H = 64, F = 128, nHead = 4, nKv = 2, D = 16, V = 320;
    const layerTypes = ['linear_attention', 'full_attention', 'linear_attention'];
    const config = {
        architectures: ['Qwen3_5ForConditionalGeneration'], model_type: 'qwen3_5',
        text_config: {
            ...hybridText(H, F, nHead, nKv, D, V, layerTypes), model_type: 'qwen3_5_text',
            attn_output_gate: true, eos_token_id: 7, mtp_num_hidden_layers: 1, tie_word_embeddings: true,
            rope_parameters: { mrope_interleaved: true, mrope_section: [1, 1, 0], rope_type: 'default',
                               rope_theta: 10000000, partial_rotary_factor: 0.25 },
            dtype: 'bfloat16',
        },
        tie_word_embeddings: true,
    };
    const m = 'model.language_model';
    const tensors = [[`${m}.embed_tokens.weight`, [V, H]], [`${m}.norm.weight`, [H]],
                     ['model.visual.patch_embed.proj.weight', [8, 3]]];
    layerTypes.forEach((kind, i) => {
        const p = `${m}.layers.${i}`;
        tensors.push(...norms(p, H), ...dense(p, H, F),
            ...(kind === 'linear_attention' ? linearAttn(p, H, { fused: false })
                                            : attn(p, H, nHead, nKv, D, { qkNorm: true, gate: true })));
    });
    const p = 'mtp.layers.0';
    tensors.push(['mtp.fc.weight', [H, 2 * H]], ['mtp.pre_fc_norm_embedding.weight', [H]],
                 ['mtp.pre_fc_norm_hidden.weight', [H]], ['mtp.norm.weight', [H]],
                 ...norms(p, H), ...dense(p, H, F), ...attn(p, H, nHead, nKv, D, { qkNorm: true, gate: true }));
    writeCheckpoint(dir, config, tensors, 33);
}

// The Qwen3.5 hybrid with routed FFNs (Qwen3.6-35B-A3B): a composite config,
// separate Gated DeltaNet projections, every FFN a MoE with a gated shared
// expert, and no norm_topk_prob anywhere: the family always renormalises.
function qwen35Moe(dir) {
    const H = 64, F = 128, nHead = 4, nKv = 2, D = 16, V = 300, nExp = 4, inter = 32, shared = 32;
    const layerTypes = ['linear_attention', 'full_attention'];
    const { intermediate_size, ...text } = hybridText(H, F, nHead, nKv, D, V, layerTypes);
    const config = {
        architectures: ['Qwen3_5MoeForConditionalGeneration'], model_type: 'qwen3_5_moe',
        text_config: {
            ...text, model_type: 'qwen3_5_moe_text', attn_output_gate: true, eos_token_id: 7,
            num_experts: nExp, num_experts_per_tok: 2, moe_intermediate_size: inter,
            shared_expert_intermediate_size: shared, tie_word_embeddings: false,
            rope_parameters: { mrope_interleaved: true, mrope_section: [1, 1, 0], rope_type: 'default',
                               rope_theta: 10000000, partial_rotary_factor: 0.25 },
            dtype: 'bfloat16',
        },
        tie_word_embeddings: false, eos_token_id: 7, hidden_size: H,
    };
    const m = 'model.language_model';
    const tensors = [[`${m}.embed_tokens.weight`, [V, H]], [`${m}.norm.weight`, [H]], ['lm_head.weight', [V, H]]];
    layerTypes.forEach((kind, i) => {
        const p = `${m}.layers.${i}`;
        tensors.push(...norms(p, H),
            ...(kind === 'linear_attention' ? linearAttn(p, H, { fused: false })
                                            : attn(p, H, nHead, nKv, D, { qkNorm: true, gate: true })),
            [`${p}.mlp.gate.weight`, [nExp, H]],
            [`${p}.mlp.experts.gate_up_proj`, [nExp, 2 * inter, H]],
            [`${p}.mlp.experts.down_proj`, [nExp, H, inter]],
            [`${p}.mlp.shared_expert_gate.weight`, [1, H]],
            [`${p}.mlp.shared_expert.gate_proj.weight`, [shared, H]],
            [`${p}.mlp.shared_expert.up_proj.weight`, [shared, H]],
            [`${p}.mlp.shared_expert.down_proj.weight`, [H, shared]]);
    });
    writeCheckpoint(dir, config, tensors, 66);
}

// Qwen 4 (experimental; Flash-Next): the hybrid with hyper-connections in
// place of the per-block norms, a QSA indexer on the attention layers, a PLE
// layer whose n-gram table is sharded, a sigmoid gate on the DeltaNet's
// output norm, and a draft head that is itself a whole block with experts.
function qwen4(dir, { arch = 'Qwen4ExpForConditionalGeneration', modelType = 'qwen4_exp',
                      textType = 'qwen4_exp_text', seed = 77 } = {}) {
    const H = 64, nHead = 4, nKv = 2, D = 16, V = 300, nExp = 4, inter = 32, shared = 32;
    const HC = 2, LOW = 8, IXH = 2, IXD = 16, PD = 64, K = 4, WIDTH = 32, W = H * HC;
    const layerTypes = ['linear_attention', 'full_attention'];          // the published spelling
    const { intermediate_size, ...text } = hybridText(H, 128, nHead, nKv, D, V, layerTypes);
    const cfg = {
        ...text, model_type: textType, attn_output_gate: true, eos_token_id: 7,
        num_experts: nExp, num_experts_per_tok: 2, moe_intermediate_size: inter,
        shared_expert_intermediate_size: shared, tie_word_embeddings: false,
        hc_count: HC, hc_lowrank: LOW, indexer_n_heads: IXH, indexer_kv_heads: 1, indexer_head_dim: IXD,
        indexer_budget: 8, indexer_compress_ratio: 4, output_gate_type: 'sigmoid',
        ple_layer_ids: [1], ple_embed_dim: PD, ple_conv_kernel_size: K, ngram_size: 3, heads_per_ngram: 1,
        ngram_vocab_size_base: 5, make_ngram_vocab_size_divisible_by: 1, split_ngram_parts: 2, seed: 1234,
        mtp_num_hidden_layers: 1, mtp_use_dedicated_embeddings: false,
        rope_parameters: { mrope_interleaved: true, mrope_section: [1, 1, 0], rope_type: 'default',
                           rope_theta: 10000000, partial_rotary_factor: 0.25 },
        dtype: 'bfloat16',
    };
    const config = { architectures: [arch], model_type: modelType,
                     text_config: cfg, tie_word_embeddings: false };
    const sites = (p) => ['attn', 'mlp'].flatMap((s) => [
        [`${p}.${s}_hyper_connection.hc_norm.weight`, [W]],
        [`${p}.${s}_hyper_connection.input_mix_weight_down.weight`, [LOW, W]],
        [`${p}.${s}_hyper_connection.input_mix_weight_up.weight`, [HC, LOW]],
        [`${p}.${s}_hyper_connection.block_inject_weight.weight`, [HC, H]]]);
    const indexer = (p) => [[`${p}.self_attn.indexer.index_qk_proj.weight`, [(IXH + 1) * IXD, H]],
        [`${p}.self_attn.indexer.q_layernorm.weight`, [IXD]], [`${p}.self_attn.indexer.k_layernorm.weight`, [IXD]]];
    const moe = (p) => [[`${p}.mlp.gate.weight`, [nExp, H]],
        [`${p}.mlp.experts.gate_up_proj`, [nExp, 2 * inter, H]], [`${p}.mlp.experts.down_proj`, [nExp, H, inter]],
        [`${p}.mlp.shared_expert_gate.weight`, [1, H]], [`${p}.mlp.shared_expert.gate_proj.weight`, [shared, H]],
        [`${p}.mlp.shared_expert.up_proj.weight`, [shared, H]], [`${p}.mlp.shared_expert.down_proj.weight`, [H, shared]]];
    const mixer = (q) => [[`${q}.hc_norm.weight`, [W]], [`${q}.input_mix_weight_down.weight`, [LOW, W]],
                          [`${q}.input_mix_weight_up.weight`, [HC, LOW]]];
    const m = 'model.language_model';
    const tensors = [[`${m}.embed_tokens.weight`, [V, H]], ['lm_head.weight', [V, H]],
                     ...mixer(`${m}.hyper_connection_mixer`), ['model.visual.patch_embed.proj.weight', [8, 3]]];
    const l0 = `${m}.layers.0`, e = `${l0}.ple.ple_embedding`;
    tensors.push(...linearAttn(l0, H, { fused: false }), ...sites(l0), ...moe(l0),
        [`${l0}.ple.key_proj.weight`, [H, PD]], [`${l0}.ple.value_proj.weight`, [H, PD]],
        [`${l0}.ple.conv1d.weight`, [4 * H, 1, K]], [`${l0}.ple.norm_key.weight`, [H]],
        [`${l0}.ple.norm_query.weight`, [H]], [`${l0}.ple.norm_conv.weight`, [4 * H]],
        // The multipliers a seed of 1234 and this vocabulary generate
        // (web/hf/ingest.js pleExpectedMultipliers); both converters check them.
        [`${e}.layer_multipliers`, [3], 'I64', pleExpectedMultipliers({ vocab_size: V, seed: 1234, ngram_size: 3 })],
        [`${e}.ngram_heads_offsets`, [2], 'I64', [0, 5]],
        [`${e}.ngram_heads_vocab_sizes`, [2], 'I64', [5, 7]],
        [`${e}.ngram_embedding.shard_0.weight`, [5, WIDTH]], [`${e}.ngram_embedding.shard_1.weight`, [7, WIDTH]]);
    const l1 = `${m}.layers.1`;
    tensors.push(...attn(l1, H, nHead, nKv, D, { qkNorm: true, gate: true }), ...indexer(l1), ...sites(l1), ...moe(l1));
    const p = 'mtp.layers.0';
    tensors.push(['mtp.pre_fc_norm_embedding.weight', [H]], ['mtp.pre_fc_norm_hidden.weight', [H]],
        ['mtp.fc_embedding.weight', [H, H]], ['mtp.fc_hidden.weight', [H, H]],
        ...attn(p, H, nHead, nKv, D, { qkNorm: true, gate: true }), ...indexer(p), ...sites(p), ...moe(p),
        ...mixer('mtp.hyper_connection_mixer'));
    writeCheckpoint(dir, config, tensors, seed);
}

const qwen4Moe = (dir) => qwen4(dir, {
    arch: 'Qwen4MoeForConditionalGeneration', modelType: 'qwen4_moe',
    textType: 'qwen4_moe_text', seed: 78,
});

// Qwen3-Next: fused Gated DeltaNet projections, every FFN routed with a gated
// shared expert, and the experts as transformers 5 stacks them.
function qwen3Next(dir) {
    const H = 64, F = 128, nHead = 4, nKv = 2, D = 16, V = 300, nExp = 4, inter = 32, shared = 32;
    const layerTypes = ['linear_attention', 'full_attention'];
    const config = {
        architectures: ['Qwen3NextForCausalLM'], model_type: 'qwen3_next',
        ...hybridText(H, F, nHead, nKv, D, V, layerTypes),
        num_experts: nExp, num_experts_per_tok: 2, moe_intermediate_size: inter, norm_topk_prob: true,
        shared_expert_intermediate_size: shared, decoder_sparse_step: 1, mlp_only_layers: [],
        partial_rotary_factor: 0.25,
        rope_parameters: { partial_rotary_factor: 0.25, rope_theta: 10000.0, rope_type: 'default' },
        tie_word_embeddings: false, bos_token_id: 1, eos_token_id: 2, dtype: 'bfloat16',
    };
    const tensors = [['model.embed_tokens.weight', [V, H]], ['model.norm.weight', [H]], ['lm_head.weight', [V, H]]];
    layerTypes.forEach((kind, i) => {
        const p = `model.layers.${i}`;
        tensors.push(...norms(p, H),
            ...(kind === 'linear_attention' ? linearAttn(p, H, { fused: true })
                                            : attn(p, H, nHead, nKv, D, { qkNorm: true, gate: true })),
            [`${p}.mlp.gate.weight`, [nExp, H]],
            [`${p}.mlp.experts.gate_up_proj`, [nExp, 2 * inter, H]],
            [`${p}.mlp.experts.down_proj`, [nExp, H, inter]],
            [`${p}.mlp.shared_expert_gate.weight`, [1, H]],
            [`${p}.mlp.shared_expert.gate_proj.weight`, [shared, H]],
            [`${p}.mlp.shared_expert.up_proj.weight`, [shared, H]],
            [`${p}.mlp.shared_expert.down_proj.weight`, [H, shared]]);
    });
    writeCheckpoint(dir, config, tensors, 44);
}

export const FIXTURES = { llama, qwen2, 'qwen3-moe': qwen3Moe, 'qwen3.5': qwen35, 'qwen3.5-moe': qwen35Moe, 'qwen3-next': qwen3Next, qwen4, 'qwen4-moe': qwen4Moe };

// Builds every fixture under `root`, returning { name: dir }.
export function buildFixtures(root) {
    const out = {};
    for (const [name, build] of Object.entries(FIXTURES)) {
        out[name] = path.join(root, name);
        build(out[name]);
    }
    return out;
}

if (process.argv[1] === new URL(import.meta.url).pathname) {
    const root = process.argv[2];
    if (!root) { console.error('usage: node tools/hf-fixture.mjs <dir>'); process.exit(2); }
    console.log(buildFixtures(root));
}
