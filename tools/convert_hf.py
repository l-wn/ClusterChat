"""
Converts a HuggingFace decoder-only transformer into flat binary files and a
manifest. The WebGPU client (web/model/loader.js) fetches them and uploads them
to GPU buffers.

    python tools/convert_hf.py                                  # SmolLM2-135M
    python tools/convert_hf.py --model HuggingFaceTB/SmolLM2-360M
    python tools/convert_hf.py --model unsloth/Llama-3.2-1B --out weights/llama32
    python tools/convert_hf.py --model Qwen/Qwen3.8-27B --dtype q8

Every dimension is read from config.json and written to the manifest, which
web/model/loader.js uses to size its buffers. The kernels implement a fixed set
of architecture features, and this script rejects anything outside that set
with a reason, so it never exports weights the browser would run incorrectly.

Supported (check_supported below verifies each):

    * Llama-shaped blocks: RMSNorm → GQA/MHA attention → RMSNorm → SwiGLU MLP,
      pre-norm residual, as in Llama and SmolLM2.
    * Grouped-query attention (n_kv_head <= n_head) and plain MHA.
    * Tied or untied LM heads.
    * A bias on the q, k and v projections (Qwen2 / Qwen2.5), written as
      q_bias/k_bias/v_bias and flagged attn_bias in the manifest.
    * Any RoPE theta, any even head_dim, any rms_norm_eps.
    * Llama 3.1+ "llama3" RoPE scaling (the NTK-aware frequency rescale). The
      four rope_scaling numbers are written to the manifest and applied on the
      CPU when the frequency table is built.

Rejected, because no kernel implements it:

    * Biases on o_proj or the MLP                   only q/k/v have a bias kernel
    * Any RoPE scaling other than "llama3"          the rope kernel has no other form
    * Interleaved RoPE                              the kernel is Llama split-half
    * Sliding-window attention (Mistral)            causal_softmax is dense
    * Gemma-family                                  (1+w) norm + embedding scale
    * Any dtype but f32/f16/q8                      the storage dtypes the kernels read

Also supported: Qwen3-family mixture-of-experts FFNs (qwen3_moe, and the
hybrid family's MoE layers): the router (`mlp.gate`), top-K routed experts, and
qwen3_next's gated shared expert. The routed expert tables are written to a
block_NN.experts.bin of per-expert 4 KiB-aligned records
(gate|up|down, each quantized like any projection), so the browser's offload
tiers can read one expert in one contiguous read; the manifest's `experts`
section describes the record. The router rows stay f32 (small and
precision-sensitive near routing ties), with the shared expert's gate row
appended so one matmul produces both. Qwen3's plain attention (QK-norm,
n_head*head_dim != hidden) is accepted with it and recorded as `qk_norm`.

Also supported: Qwen3.8-27B's hybrid architecture (model_type "qwen3_5(_text)",
`layer_types` a mix of "linear_attention"/"full_attention"; see
docs/architecture.md). Most layers use Gated DeltaNet, a linear/recurrent
attention with no KV cache. The rest use standard GQA with partial RoPE,
QK-norm, and an attention-output gate stored in a double-width q_proj. QK-norm
is therefore accepted on this path and rejected elsewhere. Each layer is
checked against the tensor table for its kind (FULL_ATTN_BLOCK_TENSORS /
LINEAR_ATTN_BLOCK_TENSORS), not against BLOCK_TENSORS.
tools/make_qwen_fixture.py builds a tiny checkpoint of this shape, to test
this path without the ~55GB model.

Layout: every weight is an nn.Linear weight stored [out, in], and nothing is
transposed. The matmul kernel computes Y[M,N] = X[M,K] @ W[N,K]^T and reads
[out, in] directly, `wte` included.

Tensor names in the manifest are the keys of web/model/model.js's weights
object (q_proj, input_layernorm, ...), so the loader needs no rename table.
"""

import argparse
import json
import os
import re
import shutil
import sys

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M"

# config.json's rope_scaling block for rope_type "llama3". These four numbers
# are what llama3Scale() in web/model/kernels.js needs, and they are the whole
# rope_scaling entry in the manifest.
LLAMA3_ROPE_KEYS = ("factor", "low_freq_factor", "high_freq_factor",
                    "original_max_position_embeddings")

# name in model.js's weights object  →  suffix under model.layers.{i}.
BLOCK_TENSORS = [
    ("input_layernorm",          "input_layernorm.weight"),
    ("q_proj",                   "self_attn.q_proj.weight"),
    ("k_proj",                   "self_attn.k_proj.weight"),
    ("v_proj",                   "self_attn.v_proj.weight"),
    ("o_proj",                   "self_attn.o_proj.weight"),
    ("post_attention_layernorm", "post_attention_layernorm.weight"),
    ("gate_proj",                "mlp.gate_proj.weight"),
    ("up_proj",                  "mlp.up_proj.weight"),
    ("down_proj",                "mlp.down_proj.weight"),
]

# --- Qwen3.8-27B hybrid-attention support (model_type "qwen3_5") ---
# Most layers (`layer_types`) use Gated DeltaNet, a linear/recurrent attention.
# The rest use standard GQA with partial RoPE and an attention-output gate
# stored in a double-width q_proj. The names below match the Qwen3_5* HF
# modeling code (tools/dump_qwen_oracle.py hooks the same module attributes).

FULL_ATTN_BLOCK_TENSORS = BLOCK_TENSORS + [
    ("q_norm", "self_attn.q_norm.weight"),
    ("k_norm", "self_attn.k_norm.weight"),
]

LINEAR_ATTN_BLOCK_TENSORS = [
    ("input_layernorm",          "input_layernorm.weight"),
    ("post_attention_layernorm", "post_attention_layernorm.weight"),
    ("gate_proj",                "mlp.gate_proj.weight"),
    ("up_proj",                  "mlp.up_proj.weight"),
    ("down_proj",                "mlp.down_proj.weight"),
    ("in_proj_qkv",               "linear_attn.in_proj_qkv.weight"),
    ("in_proj_z",                "linear_attn.in_proj_z.weight"),
    ("in_proj_b",                "linear_attn.in_proj_b.weight"),
    ("in_proj_a",                "linear_attn.in_proj_a.weight"),
    ("conv1d",                   "linear_attn.conv1d.weight"),
    ("A_log",                    "linear_attn.A_log"),
    ("dt_bias",                  "linear_attn.dt_bias"),
    ("gated_norm",               "linear_attn.norm.weight"),
    ("out_proj",                 "linear_attn.out_proj.weight"),
]

# conv1d is small (width 4) and precision-sensitive, so a q8 build keeps it
# f32. It is 2-D ([conv_dim, 4]), so the ndim<2 rule does not cover it.
# The QSA indexer projection and the hyper-connection inject rows join it:
# the indexer feeds a discrete top-k selection (like the router), and the
# inject rows gate what each block writes back into every residual stream.
# ple_conv is the PLE layer's dilated depthwise conv, conv1d's twin.
# Qwen2's attention has a bias on the q, k and v projections and none on
# o_proj. Written after BLOCK_TENSORS as q_bias/k_bias/v_bias (1-D, so f32 in
# every build); the manifest's attn_bias tells the loader to expect them.
ATTN_BIAS_TENSORS = [
    ("q_bias", "self_attn.q_proj.bias"),
    ("k_bias", "self_attn.k_proj.bias"),
    ("v_bias", "self_attn.v_proj.bias"),
]

# f32 in every build, an f16 one included: the add_bias kernel reads f32.
ALWAYS_F32_NAMES = {name for name, _ in ATTN_BIAS_TENSORS}

# Buffers some checkpoints save beside their weights; the kernels build their own.
SAVED_BUFFER_SUFFIXES = {"self_attn.rotary_emb.inv_freq"}


def has_attn_bias(sd, hybrid):
    """Whether the plain (Llama-shaped, no QK-norm) path's layers carry the
    three biases. Decided on layer 0; the per-layer diff holds the rest to it."""
    return (not hybrid and "model.layers.0.self_attn.q_norm.weight" not in sd
            and all(f"model.layers.0.{s}" in sd for _, s in ATTN_BIAS_TENSORS))


FORCE_F32_NAMES = {"conv1d_q", "conv1d_k", "conv1d_v",
                   "indexer_qk_proj", "hc_attn_inject", "hc_mlp_inject",
                   "ple_conv"}

# --- Qwen 4 (model_type "qwen4_exp", first shipped as Qwen3.8-Flash-Next) ---
# Three features on top of the hybrid family, each keyed off config fields,
# never the model name. Hyper-connections (`hc_count` residual streams) move
# every per-block RMSNorm into the two per-block hyper-connection sites, so an
# hc checkpoint has no input_layernorm / post_attention_layernorm and no
# model.norm; the top-level hyper_connection_mixer collapses the streams
# before the head. Full-attention layers carry a QSA indexer whose selection
# mask needs three small tensors (the config class spells these layers
# "indexed_attention" in layer_types). The PLE layer's n-gram table is packed
# separately (its projections and conv ride in the block file).

INDEXER_SUFFIXES = {
    "self_attn.indexer.index_qk_proj.weight",
    "self_attn.indexer.q_layernorm.weight",
    "self_attn.indexer.k_layernorm.weight",
}

HC_SITE_SUFFIXES = {
    f"{site}_hyper_connection.{name}.weight"
    for site in ("attn", "mlp")
    for name in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up",
                 "block_inject_weight")
}

# The hyper-connection norms replace these on an hc checkpoint.
BLOCK_NORM_SUFFIXES = {"input_layernorm.weight", "post_attention_layernorm.weight"}

PLE_PROJ_SUFFIXES = {
    f"ple.{name}.weight" for name in ("key_proj", "value_proj", "conv1d",
                                      "norm_key", "norm_query", "norm_conv")
}

# The hash parameters ship as buffers; they are read into the manifest and
# cross-checked against the seeded recomputation, never recomputed as the
# source of truth.
PLE_HASH_SUFFIXES = {
    "ple.ple_embedding.layer_multipliers",
    "ple.ple_embedding.ngram_heads_offsets",
    "ple.ple_embedding.ngram_heads_vocab_sizes",
}


def hc_dims(cfg):
    """Hyper-connection widths, or None. hc_count 1 is still the hc path: the
    mix/inject weights exist and the per-block norms do not."""
    count = getattr(cfg, "hc_count", None)
    if not count:
        return None
    return dict(count=int(count), lowrank=int(cfg.hc_lowrank))


def indexer_dims(cfg):
    """The QSA indexer's shape, or None for checkpoints without one."""
    budget = getattr(cfg, "indexer_budget", None)
    if not budget:
        return None
    return dict(n_heads=int(cfg.indexer_n_heads),
                kv_heads=int(cfg.indexer_kv_heads),
                head_dim=int(cfg.indexer_head_dim),
                budget=int(budget),
                ratio=int(cfg.indexer_compress_ratio))


def norm_layer_types(cfg):
    """layer_types with one name for qwen4's sparse attention. The manifest
    and the kernels call it "indexed_attention". transformers has called it
    that and "qwen_sparse_attention", and a published config.json writes
    "full_attention" for it: with an indexer configured, the config class
    turns every full_attention layer into the sparse kind."""
    kinds = list(getattr(cfg, "layer_types", None) or [])
    if not indexer_dims(cfg):
        return kinds
    sparse = {"full_attention", "qwen_sparse_attention", "indexed_attention"}
    return ["indexed_attention" if k in sparse else k for k in kinds]


def ple_dims(cfg):
    """The PLE (n-gram lookup embedding) config, or None. ple_layer_ids is
    1-based in config.json (Qwen4ExpTextConfig checks layer_types[id - 1])."""
    layers = list(getattr(cfg, "ple_layer_ids", None) or [])
    if not layers:
        return None
    return dict(layers=[i - 1 for i in layers],
                ngram=int(cfg.ngram_size),
                per_ngram=int(cfg.heads_per_ngram),
                conv=int(cfg.ple_conv_kernel_size),
                dim=int(cfg.ple_embed_dim))


def ple_suffixes(sd, i):
    """One PLE layer's state-dict suffixes: the projections/norms/conv, the
    hash parameter buffers, and the table itself — a single ngram_embedding
    tensor on a small save_pretrained checkpoint, or shard_NN pieces
    (split_ngram_parts) on the published one."""
    names = PLE_PROJ_SUFFIXES | PLE_HASH_SUFFIXES
    prefix = f"model.layers.{i}.ple.ple_embedding.ngram_embedding."
    shards = {k[len(f"model.layers.{i}."):] for k in sd if k.startswith(prefix)}
    return names | (shards or {"ple.ple_embedding.ngram_embedding.weight"})

# Top-level state-dict prefixes AutoModelForCausalLM does not load: the vision
# tower, which text-only chat does not use, and the multi-token-prediction
# head, which export_mtp() reads from the shards separately.
# AutoModelForCausalLM instantiates only the text backbone, so these never
# appear in model.state_dict(). They appear in from_pretrained's
# unexpected_keys report, which main() checks against this list.
KNOWN_DROP_PREFIXES = ("visual.", "vision_tower.", "model.visual.", "mtp.")


def linear_attn_dims(cfg):
    """Gated DeltaNet's head and width config, separate from full-attention's
    num_attention_heads/head_dim."""
    nK = cfg.linear_num_key_heads
    nV = cfg.linear_num_value_heads
    Dk = cfg.linear_key_head_dim
    Dv = cfg.linear_value_head_dim
    key_dim = nK * Dk
    value_dim = nV * Dv
    return dict(nK=nK, nV=nV, Dk=Dk, Dv=Dv, key_dim=key_dim, value_dim=value_dim,
                conv_dim=2 * key_dim + value_dim, K4=cfg.linear_conv_kernel_dim)


def moe_dims(cfg):
    """The MoE FFN's widths, or None for a dense checkpoint. Spellings per
    Qwen3MoeConfig/Qwen3NextConfig; `n_routed_experts` is the DeepSeek-style
    alias some configs use, and transformers 5 writes Qwen3-MoE's count as
    `num_local_experts` (paired with `moe_intermediate_size`)."""
    n_exp = (getattr(cfg, "num_experts", None)
             or getattr(cfg, "n_routed_experts", None)
             or (getattr(cfg, "num_local_experts", None)
                 if getattr(cfg, "moe_intermediate_size", None) else None))
    if not n_exp:
        return None
    shared = int(getattr(cfg, "shared_expert_intermediate_size", 0) or 0)
    return dict(
        n_exp=int(n_exp),
        top_k=int(cfg.num_experts_per_tok),
        inter=int(cfg.moe_intermediate_size),
        shared_inter=shared,
        # The Qwen3.5 hybrid-MoE router always renormalises its top-k weights:
        # its config has no norm_topk_prob and its code no branch.
        norm_topk=bool(getattr(cfg, "norm_topk_prob",
                               str(getattr(cfg, "model_type", "")).startswith("qwen3_5_moe"))),
    )


def moe_layer_set(cfg, n_layer):
    """Which layers' FFN is routed, per Qwen3MoeDecoderLayer's rule: every
    layer not in mlp_only_layers whose (index+1) divides by
    decoder_sparse_step. qwen3_next and qwen4 route every layer and have
    neither knob, which this reduces to."""
    only = set(getattr(cfg, "mlp_only_layers", None) or [])
    step = int(getattr(cfg, "decoder_sparse_step", 1) or 1)
    return [i for i in range(n_layer) if i not in only and (i + 1) % step == 0]


def moe_ffn_suffixes(cfg, m, stacked=False):
    """The state-dict suffixes of one MoE layer's FFN, for the per-layer
    diff: the router, the routed experts in whichever layout the source uses
    (per-expert nn.Linear modules on the published hub checkpoints; stacked
    fused gate_up/down tensors in transformers 5's state dict), and the
    shared expert when the config has one."""
    names = {"mlp.gate.weight"}
    if stacked:
        names |= {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}
    else:
        for e in range(m["n_exp"]):
            for part in ("gate_proj", "up_proj", "down_proj"):
                names.add(f"mlp.experts.{e}.{part}.weight")
    if m["shared_inter"]:
        names |= {"mlp.shared_expert_gate.weight",
                  "mlp.shared_expert.gate_proj.weight",
                  "mlp.shared_expert.up_proj.weight",
                  "mlp.shared_expert.down_proj.weight"}
    return names


DENSE_FFN_SUFFIXES = {"mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"}


def moe_ffn_tensors(sd, i, cfg, m, plus_one, prefix=None):
    """One MoE layer's resident FFN tensors: the router (with the shared
    expert's gate row appended when gated, so the loader's one matmul scores
    both) and the shared expert's projections. The routed expert tables go to
    the experts file (expert_tensors), not here. `prefix` names a layer
    outside the stack (the qwen4 MTP head's)."""
    p = prefix or f"model.layers.{i}"
    router = f32(sd[f"{p}.mlp.gate.weight"])
    out = []
    if m["shared_inter"]:
        gate_row = f32(sd[f"{p}.mlp.shared_expert_gate.weight"])
        router = np.concatenate([router, gate_row.reshape(1, -1)])
        out += [
            ("shared_gate_proj", f32(sd[f"{p}.mlp.shared_expert.gate_proj.weight"])),
            ("shared_up_proj",   f32(sd[f"{p}.mlp.shared_expert.up_proj.weight"])),
            ("shared_down_proj", f32(sd[f"{p}.mlp.shared_expert.down_proj.weight"])),
        ]
    return [("router", np.ascontiguousarray(router))] + out


def sd_slice(sd, key, e):
    """Row `e` of a stacked [nExp, ...] tensor, without materializing the
    whole stack on the --stream path (Shards.slice reads only that range)."""
    return sd.slice(key, e) if hasattr(sd, "slice") else sd[key][e]


def expert_tensors(sd, i, e, prefix=None):
    """One routed expert's three tables, in the record's slice order. Handles
    both source layouts: per-expert nn.Linear modules (hub checkpoints), and
    stacked fused tensors (transformers 5 state dicts: gate_up_proj
    [nExp, 2*inter, H] with the gate rows first, down_proj [nExp, H, inter]).
    `prefix` names a layer outside the stack (the qwen4 MTP head's)."""
    p = f"{prefix or f'model.layers.{i}'}.mlp.experts"
    if f"{p}.{e}.gate_proj.weight" in sd:
        pe = f"{p}.{e}"
        return [
            ("gate", f32(sd[f"{pe}.gate_proj.weight"])),
            ("up",   f32(sd[f"{pe}.up_proj.weight"])),
            ("down", f32(sd[f"{pe}.down_proj.weight"])),
        ]
    gu = f32(sd_slice(sd, f"{p}.gate_up_proj", e))
    down = f32(sd_slice(sd, f"{p}.down_proj", e))
    inter = gu.shape[0] // 2
    return [
        ("gate", np.ascontiguousarray(gu[:inter])),
        ("up",   np.ascontiguousarray(gu[inter:])),
        ("down", np.ascontiguousarray(down)),
    ]


def qwen3_attn_layer_tensors(sd, i, cfg, plus_one=False):
    """A plain Qwen3 attention layer's non-FFN tensors: BLOCK_TENSORS'
    attention plus q_norm/k_norm. No +1 on the norms (standard RMSNorm) and
    no attention gate — those are the hybrid family's (full_attn_layer_tensors)."""
    p = f"model.layers.{i}"
    add = 1.0 if plus_one else 0.0
    return [
        ("input_layernorm", f32(sd[f"{p}.input_layernorm.weight"]) + add),
        ("q_proj", f32(sd[f"{p}.self_attn.q_proj.weight"])),
        ("k_proj", f32(sd[f"{p}.self_attn.k_proj.weight"])),
        ("v_proj", f32(sd[f"{p}.self_attn.v_proj.weight"])),
        ("q_norm", f32(sd[f"{p}.self_attn.q_norm.weight"]) + add),
        ("k_norm", f32(sd[f"{p}.self_attn.k_norm.weight"]) + add),
        ("o_proj", f32(sd[f"{p}.self_attn.o_proj.weight"])),
        ("post_attention_layernorm", f32(sd[f"{p}.post_attention_layernorm.weight"]) + add),
    ]


def hc_site_tensors(sd, i, prefix=None):
    """One layer's two hyper-connection sites (attn and mlp). hc_norm is a
    grouped RMSNorm with (1+w) weights like every other hybrid-family norm.
    The inject rows stay f32 in a q8 build (FORCE_F32_NAMES): they gate what
    the block writes back into every residual stream."""
    p = prefix or f"model.layers.{i}"
    out = []
    for site in ("attn", "mlp"):
        q = f"{p}.{site}_hyper_connection"
        out += [
            (f"hc_{site}_norm", f32(sd[f"{q}.hc_norm.weight"]) + 1.0),
            (f"hc_{site}_down", f32(sd[f"{q}.input_mix_weight_down.weight"])),
            (f"hc_{site}_up", f32(sd[f"{q}.input_mix_weight_up.weight"])),
            (f"hc_{site}_inject", f32(sd[f"{q}.block_inject_weight.weight"])),
        ]
    return out


def indexer_tensors(sd, i, prefix=None):
    """One indexed_attention layer's QSA indexer: the fused query+key
    projection (the loader splits it by rows like any fused Linear) and the
    two head-dim RMSNorms, (1+w) like the family's other norms."""
    p = prefix or f"model.layers.{i}"
    q = f"{p}.self_attn.indexer"
    return [
        ("indexer_qk_proj", f32(sd[f"{q}.index_qk_proj.weight"])),
        ("indexer_q_norm", f32(sd[f"{q}.q_layernorm.weight"]) + 1.0),
        ("indexer_k_norm", f32(sd[f"{q}.k_layernorm.weight"]) + 1.0),
    ]


# q8 group along a PLE table row. Narrower than Q8_GROUP because a row is 160
# values and the group must divide it; the table is dequantized on the CPU
# (web/ple.js), so the GPU kernels' group-64 assumption does not apply.
PLE_GROUP = 32
PLE_PACK_ROWS = 65536
_DROP_CACHE_THRESHOLD = 16 << 20  # 16 MiB: skip fsync/fadvise on tiny fixtures


def _drop_file_cache(path_or_fd, length=0):
    """Ask Linux to evict clean page-cache pages for a read-once or write-once
    file. Streaming conversions of 35B+ checkpoints read >100 GB and write
    >50 GB; without this, cgroup page cache fills RAM and trips systemd-oomd."""
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        if isinstance(path_or_fd, int):
            os.posix_fadvise(path_or_fd, 0, length, os.POSIX_FADV_DONTNEED)
        else:
            fd = os.open(path_or_fd, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, length, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
    except OSError:
        pass


def _flush_and_drop(f, written):
    """Flush dirty writeback pages and evict them from the OS page cache once
    `written` reaches _DROP_CACHE_THRESHOLD."""
    if written < _DROP_CACHE_THRESHOLD:
        return
    f.flush()
    fd = f.fileno()
    try:
        if hasattr(os, "fdatasync"):
            os.fdatasync(fd)
        else:
            os.fsync(fd)
    except OSError:
        pass
    _drop_file_cache(fd, f.tell())


def _splitmix64(value):
    """modeling_qwen4_exp.py's seed hash, for the multiplier cross-check."""
    mask = (1 << 64) - 1
    value = (value + 0x9E3779B97F4A7C15) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return (value ^ (value >> 31)) & mask


def ple_expected_multipliers(cfg, ple_layer_index=0):
    """The multipliers the config's seed generates. The checkpoint's own
    buffers are the source of truth (they are what trained); these only catch
    a buffer misread, since a silent mismatch would hash every token to the
    wrong rows and no later check would notice."""
    mask = (1 << 64) - 1
    half = max(1, ((1 << 63) - 1) // max(cfg.vocab_size, 1) // 2)
    base = getattr(cfg, "seed", 1234) + 10007 * ple_layer_index
    return [2 * (_splitmix64((base + 0x9E3779B97F4A7C15 * (i + 1)) & mask) % half) + 1
            for i in range(cfg.ngram_size)]


def pack_ple_file(out_dir, sd, i, ple, dtype):
    """Write ple.bin — the n-gram lookup table, one fixed-size row record per
    row — and return the manifest's `ple` section. Never uploaded to a GPU:
    the enqueuer (web/ple.js, cli/ple.js) reads single rows by offset and
    dequantizes on the CPU, so the record is just the row in the build's
    dtype (q8: width int8 then one f32 scale per PLE_GROUP values).

    The hash parameters ship as buffers on the checkpoint and are copied into
    the manifest — as strings for the multipliers, which exceed 2^53 and
    would lose bits in any JSON reader's doubles. The table itself may be a
    single tensor (a small save_pretrained checkpoint) or split_ngram_parts
    shards, concatenated in index order (transformers' own load rule).
    """
    p = f"model.layers.{i}.ple.ple_embedding"
    mult = [int(v) for v in sd[f"{p}.layer_multipliers"]]
    offsets = [int(v) for v in sd[f"{p}.ngram_heads_offsets"]]
    vocab = [int(v) for v in sd[f"{p}.ngram_heads_vocab_sizes"]]
    shards = sorted((k for k in sd if k.startswith(f"{p}.ngram_embedding.shard_")),
                    key=lambda k: int(k.rsplit("_", 1)[1].split(".")[0]))
    keys = shards or [f"{p}.ngram_embedding.weight"]

    rows = 0
    width = None
    filename = "ple.bin"
    last_drop = 0
    with open(f"{out_dir}/{filename}", "wb") as f:
        for idx, key in enumerate(keys, 1):
            if hasattr(sd, "get_slice"):
                sl = sd.get_slice(key)
                n_rows, w = sl.get_shape()
            else:
                sl = sd[key]
                n_rows, w = sl.shape
            width = w if width is None else width
            if w != width:
                raise ValueError(f"{key}: row width {w}, expected {width}")
            rows += n_rows
            for lo in range(0, n_rows, PLE_PACK_ROWS):
                arr = f32(sl[lo:lo + PLE_PACK_ROWS])
                if dtype == "q8":
                    q, scale = quantize_q8(arr, group=PLE_GROUP)
                    # Interleave per row: the readers fetch one record at a time.
                    rec = np.concatenate(
                        [q.view(np.uint8), scale.astype("<f4").view(np.uint8)], axis=1)
                    f.write(np.ascontiguousarray(rec).tobytes())
                else:
                    f.write(np.ascontiguousarray(cast(arr, dtype)).tobytes())
            if hasattr(sd, "consume"):
                sd.consume(key)
            pos = f.tell()
            if pos - last_drop >= _DROP_CACHE_THRESHOLD:
                _flush_and_drop(f, pos - last_drop)
                last_drop = pos
            if len(keys) >= 16 and (idx % 16 == 0 or idx == len(keys)):
                print(f"  {filename}: shard {idx}/{len(keys)} ({pos / 1e9:.2f} GB)...")
        _flush_and_drop(f, f.tell() - last_drop)
    row_bytes = width + 4 * width // PLE_GROUP if dtype == "q8" \
        else width * (2 if dtype == "f16" else 4)
    print(f"  {filename}: {rows} rows of {width}, {rows * row_bytes / 1e6:.2f} MB as {dtype}")
    return {
        "file": filename,
        "rows": rows,
        "width": width,
        "dtype": dtype,
        **({"group": PLE_GROUP} if dtype == "q8" else {}),
        "multipliers": [str(v) for v in mult],
        "head_offsets": offsets,
        "head_vocab_sizes": vocab,
        "layer": i,
    }


def ple_layer_tensors(sd, i):
    """The PLE layer's resident tensors (the n-gram table itself goes to
    ple.bin, not the block file). The conv is depthwise [4H, 1, K] like
    linear_attn's; squeezed to [4H, K] for the same kernel family."""
    p = f"model.layers.{i}.ple"
    return [
        ("ple_key", f32(sd[f"{p}.key_proj.weight"])),
        ("ple_value", f32(sd[f"{p}.value_proj.weight"])),
        ("ple_norm_key", f32(sd[f"{p}.norm_key.weight"]) + 1.0),
        ("ple_norm_query", f32(sd[f"{p}.norm_query.weight"]) + 1.0),
        ("ple_norm_conv", f32(sd[f"{p}.norm_conv.weight"]) + 1.0),
        ("ple_conv", f32(sd[f"{p}.conv1d.weight"]).squeeze(1)),
    ]


# One expert record is 4 KiB-aligned so a disk tier reads it in one aligned
# contiguous read (web/model/expert-disk.js); the resident loader re-stacks
# records into the kernels' tables either way.
EXPERT_ALIGN = 4096


def pack_expert_file(out_dir, filename, experts, dtype):
    """Write per-expert records (gate|up|down, quantized like any projection)
    and return the manifest descriptor. `experts` yields one expert's
    [(name, f32 array)] at a time, so a 30 GB layer never sits in memory."""
    slices = None
    record = None
    bufs = []
    count = 0
    with open(f"{out_dir}/{filename}", "wb") as f:
        for tensors in experts:
            parts = []
            entries = []
            at = 0
            for name, arr in tensors:
                if dtype == "q8":
                    q, scale = quantize_q8(arr)
                    qb, sb = np.ascontiguousarray(q).tobytes(), np.ascontiguousarray(scale).tobytes()
                    entries.append({"name": name, "shape": list(arr.shape), "dtype": "q8",
                                    "group": Q8_GROUP, "offset": at, "size": len(qb),
                                    "scales_offset": at + len(qb), "scales_size": len(sb)})
                    parts += [qb, sb]
                    at += len(qb) + len(sb)
                else:
                    ob = np.ascontiguousarray(cast(arr, dtype)).tobytes()
                    entries.append({"name": name, "shape": list(arr.shape), "dtype": dtype,
                                    "offset": at, "size": len(ob)})
                    parts.append(ob)
                    at += len(ob)
            if slices is None:
                slices = entries
                record = (at + EXPERT_ALIGN - 1) // EXPERT_ALIGN * EXPERT_ALIGN
            blob = b"".join(parts)
            assert len(blob) <= record
            f.write(blob + b"\0" * (record - len(blob)))
            count += 1
        _flush_and_drop(f, count * (record or 0))
    size = count * record
    print(f"  {filename}: {count} experts, {record} B records, {size / 1e6:.2f} MB")
    return {"file": filename, "experts": count, "record_bytes": record,
            "align": EXPERT_ALIGN, "size": size, "slices": slices}


def split_rows(arr, ranges):
    """[rows, ...] -> {name: arr[r0:r1]}. An nn.Linear's output rows are the
    concatenation of the rows of separate smaller Linears, so slicing rows is
    exact (as in splitRows in web/dev/verify_qwen_spike.js)."""
    return {name: np.ascontiguousarray(arr[r0:r1]) for name, (r0, r1) in ranges.items()}


def split_q_gate(arr, n_heads, head_dim):
    """q_proj's rows interleave query and gate per head ([q0..q63,g0..g63,
    q64..], not [q0..q383,g0..g383]). torch.chunk(view(*,heads,2*D),2,dim=-1)
    splits the last axis, which after the reshape is two halves within each
    head's block. tools/dump_qwen_oracle.py checks this with torch.chunk (max
    abs diff < 1e-6 against the real q_norm input)."""
    k = arr.shape[1]
    view = arr.reshape(n_heads, 2, head_dim, k)
    q = np.ascontiguousarray(view[:, 0].reshape(n_heads * head_dim, k))
    gate = np.ascontiguousarray(view[:, 1].reshape(n_heads * head_dim, k))
    return q, gate


def full_attn_layer_tensors(sd, i, cfg, prefix=None, ffn=True, norms=True):
    """One full_attention layer's (name, array) pairs. The double-width q_proj
    is split into the query and the attention-output gate. The RMSNorm weights
    get +1 added (see linear_attn_layer_tensors). `prefix` names a layer
    outside the stack (the MTP head's). `norms=False` is the hc path: the
    per-block norms don't exist, hc_site_tensors carries their replacement."""
    p = prefix or f"model.layers.{i}"
    n_head = cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_head
    q, gate = split_q_gate(f32(sd[f"{p}.self_attn.q_proj.weight"]), n_head, head_dim)
    return ([
        ("input_layernorm", f32(sd[f"{p}.input_layernorm.weight"]) + 1.0),
    ] if norms else []) + [
        ("q_proj", q),
        ("attn_gate", gate),
        ("k_proj", f32(sd[f"{p}.self_attn.k_proj.weight"])),
        ("v_proj", f32(sd[f"{p}.self_attn.v_proj.weight"])),
        ("q_norm", f32(sd[f"{p}.self_attn.q_norm.weight"]) + 1.0),
        ("k_norm", f32(sd[f"{p}.self_attn.k_norm.weight"]) + 1.0),
        ("o_proj", f32(sd[f"{p}.self_attn.o_proj.weight"])),
    ] + ([
        ("post_attention_layernorm", f32(sd[f"{p}.post_attention_layernorm.weight"]) + 1.0),
    ] if norms else []) + ([
        ("gate_proj", f32(sd[f"{p}.mlp.gate_proj.weight"])),
        ("up_proj", f32(sd[f"{p}.mlp.up_proj.weight"])),
        ("down_proj", f32(sd[f"{p}.mlp.down_proj.weight"])),
    ] if ffn else [])


# qwen3_next fuses the Gated DeltaNet inputs differently from qwen3_5: one
# in_proj_qkvz whose rows interleave q, k, v, z per key head (each head's
# block is [Dk q | Dk k | g*Dv v | g*Dv z], g = nV/nK), and one in_proj_ba
# interleaving b and a per key head. fix_query_key_value_ordering in HF's
# modeling_qwen3_next.py defines the layout; slicing nn.Linear rows is exact.
LINEAR_ATTN_FUSED_SUFFIXES = {
    "input_layernorm.weight", "post_attention_layernorm.weight",
    "linear_attn.in_proj_qkvz.weight", "linear_attn.in_proj_ba.weight",
    "linear_attn.conv1d.weight", "linear_attn.A_log", "linear_attn.dt_bias",
    "linear_attn.norm.weight", "linear_attn.out_proj.weight",
}


def split_qkvz(arr, dims):
    """[nK*(2*Dk + 2*g*Dv), H] -> q [nK*Dk], k [nK*Dk], v [nV*Dv], z [nV*Dv],
    de-interleaved from per-key-head blocks into head-major projections (the
    order mixed_qkv = cat(q, k, v) feeds the conv in)."""
    nK, Dk, Dv = dims["nK"], dims["Dk"], dims["Dv"]
    g = dims["nV"] // nK
    H = arr.shape[1]
    per = 2 * Dk + 2 * g * Dv
    view = arr.reshape(nK, per, H)
    q = view[:, :Dk].reshape(nK * Dk, H)
    k = view[:, Dk:2 * Dk].reshape(nK * Dk, H)
    v = view[:, 2 * Dk:2 * Dk + g * Dv].reshape(dims["nV"] * Dv, H)
    z = view[:, 2 * Dk + g * Dv:].reshape(dims["nV"] * Dv, H)
    return (np.ascontiguousarray(q), np.ascontiguousarray(k),
            np.ascontiguousarray(v), np.ascontiguousarray(z))


def split_ba(arr, dims):
    """[nK*2g, H] -> b [nV, H], a [nV, H], same per-key-head interleaving."""
    nK = dims["nK"]
    g = dims["nV"] // nK
    H = arr.shape[1]
    view = arr.reshape(nK, 2 * g, H)
    b = view[:, :g].reshape(dims["nV"], H)
    a = view[:, g:].reshape(dims["nV"], H)
    return np.ascontiguousarray(b), np.ascontiguousarray(a)


def linear_attn_fused_layer_tensors(sd, i, dims):
    """One qwen3_next linear_attention layer, split to the same tensor names
    linear_attn_layer_tensors produces, so the loader and kernels see one
    layout for both families."""
    p = f"model.layers.{i}"
    key_dim, value_dim, conv_dim = dims["key_dim"], dims["value_dim"], dims["conv_dim"]
    ranges = {"q": (0, key_dim), "k": (key_dim, 2 * key_dim), "v": (2 * key_dim, conv_dim)}

    q, k, v, z = split_qkvz(f32(sd[f"{p}.linear_attn.in_proj_qkvz.weight"]), dims)
    b, a = split_ba(f32(sd[f"{p}.linear_attn.in_proj_ba.weight"]), dims)
    conv = split_rows(f32(sd[f"{p}.linear_attn.conv1d.weight"]).squeeze(1), ranges)
    gate_params = np.concatenate([f32(sd[f"{p}.linear_attn.A_log"]),
                                   f32(sd[f"{p}.linear_attn.dt_bias"])])

    return [
        ("input_layernorm", f32(sd[f"{p}.input_layernorm.weight"]) + 1.0),
        ("post_attention_layernorm", f32(sd[f"{p}.post_attention_layernorm.weight"]) + 1.0),
        ("in_proj_q", q), ("in_proj_k", k), ("in_proj_v", v),
        ("in_proj_z", z), ("in_proj_b", b), ("in_proj_a", a),
        ("conv1d_q", conv["q"]), ("conv1d_k", conv["k"]), ("conv1d_v", conv["v"]),
        ("gate_params", gate_params),
        ("gated_norm", f32(sd[f"{p}.linear_attn.norm.weight"])),  # RMSNormGated: no +1
        ("out_proj", f32(sd[f"{p}.linear_attn.out_proj.weight"])),
    ]


def linear_attn_layer_tensors(sd, i, dims, ffn=True, norms=True):
    """One linear_attention (Gated DeltaNet) layer's (name, array) pairs, split
    and packed for the Gated DeltaNet kernels in web/model/kernels.js:
    in_proj_qkv becomes three projections, and conv1d is split into the same
    q/k/v row ranges (in a depthwise conv, output channel c depends only on
    input channel c, so splitting rows before or after the conv is
    equivalent). A_log and dt_bias are packed into one [2*nV] buffer, so
    gatedDeltaNetStep fits WebGPU's limit of 8 storage buffers per stage."""
    p = f"model.layers.{i}"
    key_dim, value_dim, conv_dim = dims["key_dim"], dims["value_dim"], dims["conv_dim"]
    ranges = {"q": (0, key_dim), "k": (key_dim, 2 * key_dim), "v": (2 * key_dim, conv_dim)}

    qkv = split_rows(f32(sd[f"{p}.linear_attn.in_proj_qkv.weight"]), ranges)
    conv = split_rows(f32(sd[f"{p}.linear_attn.conv1d.weight"]).squeeze(1), ranges)
    gate_params = np.concatenate([f32(sd[f"{p}.linear_attn.A_log"]),
                                   f32(sd[f"{p}.linear_attn.dt_bias"])])

    return ([
        ("input_layernorm", f32(sd[f"{p}.input_layernorm.weight"]) + 1.0),
        ("post_attention_layernorm", f32(sd[f"{p}.post_attention_layernorm.weight"]) + 1.0),
    ] if norms else []) + [
        ("in_proj_q", qkv["q"]), ("in_proj_k", qkv["k"]), ("in_proj_v", qkv["v"]),
        ("in_proj_z", f32(sd[f"{p}.linear_attn.in_proj_z.weight"])),
        ("in_proj_b", f32(sd[f"{p}.linear_attn.in_proj_b.weight"])),
        ("in_proj_a", f32(sd[f"{p}.linear_attn.in_proj_a.weight"])),
        ("conv1d_q", conv["q"]), ("conv1d_k", conv["k"]), ("conv1d_v", conv["v"]),
        ("gate_params", gate_params),
        ("gated_norm", f32(sd[f"{p}.linear_attn.norm.weight"])),  # RMSNormGated: no +1
        ("out_proj", f32(sd[f"{p}.linear_attn.out_proj.weight"])),
    ] + ([
        ("gate_proj", f32(sd[f"{p}.mlp.gate_proj.weight"])),
        ("up_proj", f32(sd[f"{p}.mlp.up_proj.weight"])),
        ("down_proj", f32(sd[f"{p}.mlp.down_proj.weight"])),
    ] if ffn else [])


# Vocabulary rows the MTP draft head embeds and scores. Byte-level BPE ids
# are ordered by merge frequency, so the first rows cover most text. A token
# outside them is never drafted, and drafting pauses after one.
MTP_DRAFT_VOCAB = 65536


def mtp_tensors(sd, cfg, embed, lm_head, draft_vocab=MTP_DRAFT_VOCAB):
    """The multi-token-prediction head's (name, array) pairs, for mtp.bin.

    Qwen3.8's MTP head drafts the token after next from the trunk's last
    hidden state h (before the final norm) and the embedding e of the next
    token:

        x      = fc([enorm(e) | hnorm(h)])          fc: [H, 2H]
        x      = one full-attention layer (x)        its own KV cache
        logits = lm_head(norm(x))                    the shared head

    fc is split into its embedding and hidden halves (fc_e, fc_h), so the
    client adds two [H, H] products and needs no concatenation. The three
    norms get +1 like every other Qwen3.5 RMSNorm. `embed` and `lm_head` are
    the full tables; only their first `draft_vocab` rows are kept, so the
    bundle can be held by a peer that holds neither end.
    """
    H = cfg.hidden_size
    fc = f32(sd["mtp.fc.weight"])
    if fc.shape != (H, 2 * H):
        raise ValueError(f"mtp.fc.weight is {fc.shape}, expected {(H, 2 * H)}")
    v = min(draft_vocab, embed.shape[0])
    return [
        ("enorm", f32(sd["mtp.pre_fc_norm_embedding.weight"]) + 1.0),
        ("hnorm", f32(sd["mtp.pre_fc_norm_hidden.weight"]) + 1.0),
        ("fc_e", np.ascontiguousarray(fc[:, :H])),
        ("fc_h", np.ascontiguousarray(fc[:, H:])),
        *full_attn_layer_tensors(sd, 0, cfg, prefix="mtp.layers.0"),
        ("mtp_norm", f32(sd["mtp.norm.weight"]) + 1.0),
        ("embed_draft", np.ascontiguousarray(embed[:v])),
        ("head_draft", np.ascontiguousarray(lm_head[:v])),
    ]


def qwen4_mtp_tensors(sd, cfg, embed, lm_head, draft_vocab=MTP_DRAFT_VOCAB):
    """The qwen4 MTP head's resident tensors: a full qwen4 block (gated
    attention + indexer + hyper-connection sites + the MoE's router and
    shared expert) under the mtp.layers.0 prefix, the fc halves (already
    split on this family), its own stream mixer in place of mtp.norm, and
    the truncated draft tables. The routed experts go to mtp.experts.bin
    (pack_expert_file), like any MoE layer's.

    Converted so the ~335 GB BF16 checkpoint can be deleted after conversion
    without losing the head; the runtime does not load it yet (speculation is
    off for hc/ple checkpoints — a GPU draft chain cannot get PLE rows)."""
    H = cfg.hidden_size
    p = "mtp.layers.0"
    m = moe_dims(cfg)
    v = min(draft_vocab, embed.shape[0])
    q = "mtp.hyper_connection_mixer"
    return [
        ("enorm", f32(sd["mtp.pre_fc_norm_embedding.weight"]) + 1.0),
        ("hnorm", f32(sd["mtp.pre_fc_norm_hidden.weight"]) + 1.0),
        ("fc_e", f32(sd["mtp.fc_embedding.weight"])),
        ("fc_h", f32(sd["mtp.fc_hidden.weight"])),
        *full_attn_layer_tensors(sd, 0, cfg, prefix=p, ffn=False, norms=False),
        *indexer_tensors(sd, 0, prefix=p),
        *hc_site_tensors(sd, 0, prefix=p),
        *moe_ffn_tensors(sd, 0, cfg, m, plus_one=True, prefix=p),
        ("mixer_norm", f32(sd[f"{q}.hc_norm.weight"]) + 1.0),
        ("mixer_down", f32(sd[f"{q}.input_mix_weight_down.weight"])),
        ("mixer_up",   f32(sd[f"{q}.input_mix_weight_up.weight"])),
        ("embed_draft", np.ascontiguousarray(embed[:v])),
        ("head_draft", np.ascontiguousarray(lm_head[:v])),
    ]


_UNSAFE_SHARD_RE = re.compile(r"[\x00-\x1f\x7f\\?#]")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _validate_shard_path(base_dir, shard):
    """Validate that a shard path from model.safetensors.index.json is a safe
    relative path contained inside `base_dir`, and return its resolved path."""
    if not isinstance(shard, str) or not shard:
        raise ValueError(f"invalid shard path: {shard!r}")
    if (_UNSAFE_SHARD_RE.search(shard) or shard.startswith("/") or shard.endswith("/")
            or _DRIVE_RE.match(shard)):
        raise ValueError(f"unsafe shard path: {shard!r}")
    parts = shard.split("/")
    if any(not seg or seg in (".", "..") for seg in parts):
        raise ValueError(f"unsafe shard path: {shard!r}")
    base_abs = os.path.abspath(base_dir)
    target_abs = os.path.abspath(os.path.join(base_abs, *parts))
    try:
        inside = os.path.commonpath([base_abs, target_abs]) == base_abs and target_abs != base_abs
    except ValueError:
        inside = False
    if not inside:
        raise ValueError(f"shard path escapes checkpoint directory: {shard!r}")
    # Also ensure no intermediate symlinked directory escapes base_dir
    # (while still allowing leaf symlinks into the HF Hub cache blobs dir).
    base_real = os.path.realpath(base_dir)
    parent_real = os.path.realpath(os.path.dirname(target_abs))
    try:
        parent_inside = os.path.commonpath([base_real, parent_real]) == base_real
    except ValueError:
        parent_inside = False
    if not parent_inside:
        raise ValueError(f"shard directory escapes checkpoint directory: {shard!r}")
    return target_abs


def _is_safe_symlink_delete_target(base_dir, real_target):
    """Return True if `real_target` is inside `base_dir` itself or, for an HF
    Hub cache snapshot (`<model_cache>/snapshots/<rev>`), inside its sibling
    `<model_cache>/blobs` directory."""
    base_real = os.path.realpath(base_dir)
    target_real = os.path.realpath(real_target)
    try:
        if os.path.commonpath([base_real, target_real]) == base_real and target_real != base_real:
            return True
    except ValueError:
        pass
    snapshots_dir = os.path.dirname(base_real)
    if os.path.basename(snapshots_dir) == "snapshots":
        blobs_dir = os.path.realpath(os.path.join(os.path.dirname(snapshots_dir), "blobs"))
        if os.path.isdir(blobs_dir):
            try:
                if os.path.commonpath([blobs_dir, target_real]) == blobs_dir and target_real != blobs_dir:
                    return True
            except ValueError:
                pass
    return False


class Shards:
    """Tensors read one at a time from a checkpoint's safetensors shards, by
    name. Originally for the MTP head; --stream drives the whole conversion
    through it, so a checkpoint larger than RAM converts in one pass.

    `delete=True` removes each shard file once every one of its tensors has
    been read once, which caps peak disk at roughly the unread shards plus the
    converted output. Only for --stream runs that own their download."""

    def __init__(self, model, delete=False):
        from collections import Counter
        from safetensors import safe_open
        try:
            path = model if os.path.isdir(model) else __import__(
                "huggingface_hub").snapshot_download(model, local_files_only=True)
        except Exception as e:                                   # noqa: BLE001
            sys.exit(f"{model} is not downloaded locally ({e}). --stream reads the "
                     f"safetensors shards from disk; download them first, e.g.\n"
                     f"  huggingface-cli download {model}")
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            index = json.load(f)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("model.safetensors.index.json: missing or invalid weight_map")
        self.shard_paths = {}
        for shard in weight_map.values():
            if isinstance(shard, str) and shard in self.shard_paths:
                continue
            self.shard_paths[shard] = _validate_shard_path(path, shard)
        self.where = dict(weight_map)
        # A composite VLM checkpoint nests the text stack under
        # model.language_model. (qwen4_exp). The converter addresses tensors
        # by the text backbone's names — the same names AutoModelForCausalLM
        # loads them under — so the index is normalized here, keeping each
        # original spelling for the shard reads.
        self.orig = {}
        for k in list(self.where):
            n = k.replace("model.language_model.", "model.", 1)
            if n != k:
                self.where[n] = self.where.pop(k)
                self.orig[n] = k
        self.path, self.open, self.handles = path, safe_open, {}
        self.delete = delete
        self.left = Counter(self.where.values())
        self.read = set()

    def __contains__(self, key):
        return key in self.where

    def __iter__(self):
        return iter(self.where)

    def __getitem__(self, key):
        t = self._handle(key).get_tensor(self.orig.get(key, key))
        self.consume(key)
        return t

    def get_slice(self, key):
        """Return a lazy safetensors slice handle for `key` (no deletion
        bookkeeping: caller calls consume() after reading all chunks)."""
        return self._handle(key).get_slice(self.orig.get(key, key))

    def slice(self, key, e):
        """Row `e` of a stacked tensor, reading only its bytes. No deletion
        bookkeeping: the caller consume()s the key after the last row."""
        return self.get_slice(key)[e]

    def _handle(self, key):
        shard = self.where[key]
        h = self.handles.pop(shard, None)
        if h is None:
            while len(self.handles) >= 4:
                old = next(iter(self.handles))
                self.handles.pop(old, None)
                _drop_file_cache(self.shard_paths[old])
            h = self.open(self.shard_paths[shard], framework="pt")
        self.handles[shard] = h
        return h

    def consume(self, key):
        """Mark one tensor fully read. One decrement per distinct tensor, so
        a re-read (the embedding is read for client.bin and again for the MTP
        head) cannot close or delete a shard early."""
        if key in self.read or key not in self.where:
            return
        self.read.add(key)
        shard = self.where[key]
        self.left[shard] -= 1
        if self.left[shard] <= 0:
            self.handles.pop(shard, None)
            path = self.shard_paths[shard]
            _drop_file_cache(path)
            if not self.delete:
                return
            try:
                # The HF hub cache stores shards as symlinks into its blob
                # dir; removing only the link would free nothing while
                # claiming to, so the blob goes first — only when the target
                # resides inside this checkpoint or its HF cache blobs dir.
                if os.path.islink(path):
                    real_target = os.path.realpath(path)
                    if _is_safe_symlink_delete_target(self.path, real_target):
                        os.remove(real_target)
                    else:
                        print(f"  skipped deleting out-of-tree symlink target for {shard}")
                os.remove(path)
                print(f"  freed {shard}")
            except OSError as e:
                print(f"  could not delete {shard}: {e}")


def export_mtp(model, out_dir, dtype, draft_vocab, embed=None, lm_head=None):
    """Write mtp.bin into a converted checkpoint and add it to manifest.json.
    `embed`/`lm_head` are the full tables if already loaded."""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model)
    cfg = getattr(cfg, "text_config", cfg)
    if not getattr(cfg, "mtp_num_hidden_layers", 0):
        print("  no MTP head in this checkpoint")
        return None
    sd = Shards(model)
    qwen4 = "mtp.fc.weight" not in sd and "mtp.fc_embedding.weight" in sd
    if qwen4:
        if not (moe_dims(cfg) and hc_dims(cfg) and indexer_dims(cfg)):
            print("  skipping optional MTP draft head: qwen4 MTP layout requires MoE, hyper-connections, and indexer")
            return None
    else:
        if "mtp.fc.weight" not in sd:
            print("  no MTP head weights in this checkpoint")
            return None
        if "mtp.layers.0.mlp.gate_proj.weight" not in sd:
            print("  skipping optional MTP draft head: mtp.layers.0 does not use a dense FFN")
            return None
    if embed is None:
        key = next(k for k in ("model.language_model.embed_tokens.weight",
                               "model.embed_tokens.weight") if k in sd)
        embed = f32(sd[key])
    if lm_head is None:
        lm_head = f32(sd["lm_head.weight"]) if "lm_head.weight" in sd else embed
    try:
        tensors = (qwen4_mtp_tensors if qwen4 else mtp_tensors)(
            sd, cfg, embed, lm_head, draft_vocab)
    except (KeyError, ValueError) as e:
        print(f"  skipping optional MTP draft head: {e}")
        return None
    raw = {n: float(np.abs(a - 1.0).mean()) for n, a in tensors if n in ("enorm", "hnorm", "mtp_norm")}
    print(f"  MTP norms, mean |w| after +1 minus 1: {raw}")
    print("Packing mtp.bin...")
    entries = pack_file(out_dir, "mtp.bin", tensors, dtype,
                        force_f32=FORCE_F32_NAMES | {"router"})
    path = f"{out_dir}/manifest.json"
    with open(path) as f:
        manifest = json.load(f)
    manifest["files"]["mtp.bin"] = entries
    manifest["mtp"] = {"file": "mtp.bin", "draft_vocab": int(min(draft_vocab, embed.shape[0])),
                       **({"qwen4": True} if qwen4 else {})}
    if qwen4:
        # The head's routed experts, in the same record file format as a
        # block's, so a future loader can treat it as one more MoE layer.
        m = moe_dims(cfg)
        print("Packing mtp.experts.bin...")
        manifest.setdefault("experts", {})["mtp"] = pack_expert_file(
            out_dir, "mtp.experts.bin",
            (expert_tensors(sd, 0, e, prefix="mtp.layers.0") for e in range(m["n_exp"])),
            dtype)
        if isinstance(sd, Shards):
            sd.consume("mtp.layers.0.mlp.experts.gate_up_proj")
            sd.consume("mtp.layers.0.mlp.experts.down_proj")
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"  added mtp to {path}")
    return tensors


def parse_args():
    p = argparse.ArgumentParser(
        description="Convert a HF decoder-only model for the WebGPU client.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"HF model id or local path (default: {DEFAULT_MODEL})")
    p.add_argument("--out", default=None,
                   help="output dir (default: weights/<model-name-lowercased>)")
    p.add_argument("--force", action="store_true",
                   help="overwrite a non-empty output dir")
    p.add_argument("--skip-tokenizer", action="store_true",
                   help="don't export tokenizer.json")
    p.add_argument("--dtype", default="f32", choices=("f32", "f16", "q8"),
                   help="weight storage. f16 halves the download and the VRAM a "
                        "block costs; the kernels still accumulate in f32, so "
                        "only the stored weights lose precision.")
    p.add_argument("--no-verify", action="store_true",
                   help="skip the round-trip check (faster, less safe)")
    p.add_argument("--stream", action="store_true",
                   help="read tensors one at a time from the checkpoint's safetensors "
                        "shards instead of loading the model into RAM. For checkpoints "
                        "larger than memory; needs the shards downloaded locally")
    p.add_argument("--delete-shards", action="store_true",
                   help="with --stream: delete each shard once all its tensors are read, "
                        "to cap peak disk during conversion")
    p.add_argument("--mtp-only", action="store_true",
                   help="add the MTP draft head (mtp.bin) to an already converted --out "
                        "dir, reading only its tensors from the checkpoint")
    p.add_argument("--mtp-vocab", type=int, default=MTP_DRAFT_VOCAB,
                   help=f"vocabulary rows the MTP head drafts over (default {MTP_DRAFT_VOCAB})")
    return p.parse_args()


def default_out(model_id):
    """weights/<slug>, e.g. 'HuggingFaceTB/SmolLM2-135M' → 'weights/smollm2-135m'."""
    slug = re.sub(r"[^a-z0-9.-]+", "-", model_id.split("/")[-1].lower()).strip("-")
    return os.path.join("weights", slug)


def rope_settings(cfg):
    """transformers 5 nests RoPE config; older versions had flat attributes."""
    rp = getattr(cfg, "rope_parameters", None)
    rs = getattr(cfg, "rope_scaling", None)
    rp = rp if isinstance(rp, dict) else None
    rs = rs if isinstance(rs, dict) else None
    rope = {**(rs or {}), **(rp or {})}
    theta = (rp.get("rope_theta") if rp and rp.get("rope_theta") is not None
             else rs.get("rope_theta") if rs and rs.get("rope_theta") is not None
             else getattr(cfg, "rope_theta", 10000.0))
    rp_type = (rp.get("rope_type") or rp.get("type")) if rp else None
    rs_type = (rs.get("rope_type") or rs.get("type")) if rs else None
    rope_type = (rp_type if rp_type and rp_type != "default"
                 else rs_type or rp_type or "default")
    # Older configs keep the rotary fraction at the top level.
    if rope.get("partial_rotary_factor") is None and getattr(cfg, "partial_rotary_factor", None) is not None:
        rope["partial_rotary_factor"] = cfg.partial_rotary_factor
    return float(theta), rope_type, rope


def check_supported(cfg, sd, n_layer, head_dim, layer_types=None):
    """Returns every reason this checkpoint cannot run, so one run reports all.

    The main check is a per-layer key diff. It does not allow-list model types.
    It lists what each layer contains and compares that with the tensors the
    forward pass uses. Any extra tensor (a bias, a q_norm, a router, an expert)
    means the architecture does something the kernels do not, and it is
    reported by name.

    `layer_types` (Qwen3.8-27B's mix of Gated DeltaNet and full attention):
    when present and not uniform, each layer is checked against the tensor
    table for its kind (FULL_ATTN_BLOCK_TENSORS / LINEAR_ATTN_BLOCK_TENSORS),
    not against BLOCK_TENSORS. A full-attention layer with q_norm/k_norm is
    therefore accepted here, where a kernel exists for it. A non-hybrid model
    with the same extra tensors is rejected by the BLOCK_TENSORS check below.
    """
    errs = []
    model_type = getattr(cfg, "model_type", "?")
    hybrid = bool(layer_types) and len(set(layer_types)) > 1
    hc = hc_dims(cfg)
    indexer = indexer_dims(cfg)
    ple = ple_dims(cfg)

    # --- architecture family ---
    if model_type.startswith("gemma"):
        errs.append(f"model_type {model_type}: Gemma normalises with (1 + weight) and "
                    f"scales embeddings by sqrt(hidden); the rmsnorm kernel does neither")

    # --- Qwen 4 features: each is hybrid-family only, like the kernels ---
    if (hc or indexer or ple) and not hybrid:
        errs.append("hc_count/indexer_budget/ple_layer_ids without hybrid layer_types: "
                    "the qwen4 kernels sit on the hybrid path")
    if indexer:
        if indexer["kv_heads"] != 1:
            errs.append(f"indexer_kv_heads {indexer['kv_heads']}: the QSA kernels pool "
                        f"one shared key per position")
        if indexer["budget"] % indexer["ratio"]:
            errs.append(f"indexer_budget {indexer['budget']} not divisible by "
                        f"indexer_compress_ratio {indexer['ratio']}: the budget is "
                        f"spent in whole blocks")
        if indexer["head_dim"] % 2:
            errs.append(f"indexer_head_dim {indexer['head_dim']} is odd; RoPE pairs "
                        f"channel i with i+dim/2")
    if ple:
        for li in ple["layers"]:
            if not (0 <= li < n_layer) or layer_types[li] != "linear_attention":
                errs.append(f"ple_layer_ids names layer {li + 1}, which is not a "
                            f"linear_attention layer (the config class enforces this too)")
        if ple["dim"] % (ple["per_ngram"] * (ple["ngram"] - 1)):
            errs.append(f"ple_embed_dim {ple['dim']} does not divide into "
                        f"{(ple['ngram'] - 1) * ple['per_ngram']} n-gram heads")

    moe = moe_dims(cfg)
    if getattr(cfg, "num_local_experts", None) and not moe:
        errs.append(f"num_local_experts={cfg.num_local_experts}: a Mixtral-shaped MoE "
                    f"(block_sparse_moe); only the Qwen3-family mlp.gate/mlp.experts "
                    f"layout is implemented")
    if moe:
        if moe["inter"] % 4:
            errs.append(f"moe_intermediate_size {moe['inter']} is not a multiple of 4; "
                        f"the MoE kernels read vec4")
        if not (1 <= moe["top_k"] <= moe["n_exp"]):
            errs.append(f"num_experts_per_tok {moe['top_k']} outside [1, {moe['n_exp']}]")
        if moe["n_exp"] > 1024:
            errs.append(f"num_experts {moe['n_exp']} exceeds the route kernel's 1024")

    # Qwen3's plain attention: QK-norm, and an attention width of
    # n_head*head_dim that need not equal hidden. Detected from the state
    # dict, recorded in the manifest as qk_norm.
    qk_norm = not hybrid and "model.layers.0.self_attn.q_norm.weight" in sd

    # --- attention shape ---
    n_head = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", None) or n_head
    if n_head % n_kv:
        errs.append(f"num_attention_heads {n_head} not divisible by "
                    f"num_key_value_heads {n_kv}")
    if head_dim % 2:
        errs.append(f"head_dim {head_dim} is odd; RoPE pairs channel i with i+head_dim/2")
    # Llama-shaped blocks assume n_head*head_dim equals hidden_size, and the
    # kernels and scratch buffers for them are sized that way. The hybrid
    # full-attention layer's o_proj (FULL_ATTN_BLOCK_TENSORS) maps
    # n_head*head_dim to hidden explicitly (Qwen3.8-27B: 24*256=6144 -> 5120),
    # so the check applies only to the non-hybrid path below.
    if not hybrid and not qk_norm and n_head * head_dim != cfg.hidden_size:
        errs.append(f"n_head*head_dim ({n_head * head_dim}) != hidden_size "
                    f"({cfg.hidden_size}); the kernels assume attention output is "
                    f"exactly the residual width")

    sw = getattr(cfg, "sliding_window", None)
    uses_sw = sw and getattr(cfg, "use_sliding_window", True)
    if uses_sw and sw < getattr(cfg, "max_position_embeddings", 1 << 30):
        errs.append(f"sliding_window={sw}: causal_softmax masks only the future, "
                    f"not a window, so long contexts would attend too far back")

    # --- RoPE ---
    theta, rope_type, rope = rope_settings(cfg)
    for nest_name in ("rope_parameters", "rope_scaling"):
        nest = getattr(cfg, nest_name, None)
        if not isinstance(nest, dict):
            continue
        nt = nest.get("rope_type") or nest.get("type") or "default"
        if nt == "llama3":
            missing = [k for k in LLAMA3_ROPE_KEYS if k not in nest]
            if missing:
                errs.append(f"rope_type 'llama3' but {nest_name} is missing {missing}")
        elif nt != "default":
            detail = {k: v for k, v in nest.items() if k != "rope_type"}
            errs.append(f"rope_type {nt!r} {detail}: the rope kernel implements "
                        f"only the plain form and Llama 3's NTK-aware ('llama3') scaling")
    if not all(getattr(cfg, "no_rope_layers", None) or [1]):
        errs.append("no_rope_layers turns RoPE off in some layers (SmolLM3); "
                    "the kernels rotate in every layer")
    if getattr(cfg, "rope_interleaved", False):
        errs.append("rope_interleaved: the kernel pairs (i, i+D/2), not (2i, 2i+1)")
    # Text-only mrope (qwen4_exp): every position-id grid holds the same text
    # position, so the per-section recomposition writes identical values and
    # mrope degenerates to plain 1-D RoPE on the rotary quarter (the HF
    # modeling's recomposition_frequencies, with equal positions). That only
    # holds when the sections cover exactly the rotary half.
    if "mrope_section" in rope:
        rot = int(head_dim * rope.get("partial_rotary_factor", 1.0))
        if sum(rope["mrope_section"]) * 2 != rot:
            errs.append(f"mrope_section {rope['mrope_section']} does not cover the "
                        f"rotary dim {rot}; text-only degeneration to 1-D RoPE fails")

    # --- activation / norm ---
    act = getattr(cfg, "hidden_act", None) or getattr(cfg, "hidden_activation", None)
    if act not in (None, "silu", "swish"):
        errs.append(f"hidden_act {act!r}: the MLP kernel is silu(gate)*up")

    # --- the per-layer tensor diff ---
    present_layers = set()
    for k in sd:
        m_layer = re.match(r"^model\.layers\.(\d+)\.", k)
        if m_layer:
            present_layers.add(int(m_layer.group(1)))
    extra_layers = sorted(i for i in present_layers if i >= n_layer)
    if extra_layers:
        errs.append(f"checkpoint carries layers beyond num_hidden_layers ({n_layer}): "
                    f"{extra_layers[:8]}" + (" ..." if len(extra_layers) > 8 else ""))

    if hybrid:
        nK = getattr(cfg, "linear_num_key_heads", None)
        nV = getattr(cfg, "linear_num_value_heads", None)
        if not nK or not nV:
            errs.append("layer_types includes linear_attention but "
                        "linear_num_key_heads/linear_num_value_heads are missing")
        elif nV % nK:
            errs.append(f"linear_num_value_heads {nV} not divisible by "
                        f"linear_num_key_heads {nK}: l2NormalizeHeads' "
                        f"repeat-interleave folding needs an integer group factor")

        moe_layers = set(moe_layer_set(cfg, n_layer)) if moe else set()
        for i, kind in enumerate(layer_types):
            prefix = f"model.layers.{i}."
            present = {k[len(prefix):] for k in sd if k.startswith(prefix)}
            fused = f"{prefix}linear_attn.in_proj_qkvz.weight" in sd
            if kind == "linear_attention" and fused:
                expected = LINEAR_ATTN_FUSED_SUFFIXES | DENSE_FFN_SUFFIXES
            elif kind == "linear_attention":
                expected = {suffix for _, suffix in LINEAR_ATTN_BLOCK_TENSORS}
            else:
                # full_attention, and qwen4's indexed_attention: the same gated
                # GQA block, plus the indexer's three tensors.
                expected = {suffix for _, suffix in FULL_ATTN_BLOCK_TENSORS}
                if kind == "indexed_attention":
                    expected |= INDEXER_SUFFIXES
            if hc:
                expected = (expected - BLOCK_NORM_SUFFIXES) | HC_SITE_SUFFIXES
            if ple and i in ple["layers"]:
                expected |= ple_suffixes(sd, i)
            if i in moe_layers:
                stacked = f"{prefix}mlp.experts.gate_up_proj" in sd
                expected = (expected - DENSE_FFN_SUFFIXES) | moe_ffn_suffixes(cfg, moe, stacked)
            missing = expected - present
            extra = present - expected
            if missing:
                errs.append(f"layer {i} ({kind}) is missing {sorted(missing)}")
            if extra:
                errs.append(f"layer {i} ({kind}) carries tensors the forward pass "
                            f"ignores: {sorted(extra)}. Exporting would silently drop them")
    else:
        if layer_types:
            if len(layer_types) != n_layer:
                errs.append(f"layer_types lists {len(layer_types)} layers, num_hidden_layers is {n_layer}")
            for i, kind in enumerate(layer_types):
                if kind != "full_attention":
                    errs.append(f"layer {i} is a {kind!r} layer, which this path does not convert")
        moe_layers = set(moe_layer_set(cfg, n_layer)) if moe else set()
        attn = {s for _, s in BLOCK_TENSORS} - DENSE_FFN_SUFFIXES
        if qk_norm:
            attn |= {"self_attn.q_norm.weight", "self_attn.k_norm.weight"}
        if has_attn_bias(sd, hybrid):
            attn |= {s for _, s in ATTN_BIAS_TENSORS}
        for i in range(n_layer):
            prefix = f"model.layers.{i}."
            present = {k[len(prefix):] for k in sd if k.startswith(prefix)} - SAVED_BUFFER_SUFFIXES
            stacked = f"{prefix}mlp.experts.gate_up_proj" in sd
            expected = attn | (moe_ffn_suffixes(cfg, moe, stacked) if i in moe_layers
                               else DENSE_FFN_SUFFIXES)
            missing = expected - present
            extra = present - expected
            if missing:
                errs.append(f"layer {i} is missing {sorted(missing)[:8]}"
                            + ("..." if len(missing) > 8 else "")
                            + (": not a Llama-shaped block" if not moe else ""))
            if extra:
                errs.append(f"layer {i} carries tensors the forward pass ignores: "
                            f"{sorted(extra)[:8]}" + ("..." if len(extra) > 8 else "")
                            + ". Exporting would silently drop them")

    # --- what the loader needs ---
    # An hc checkpoint has no model.norm: the top-level hyper_connection_mixer
    # (norm + lowrank mix, no inject) is the final collapse before the head.
    needed = ["model.embed_tokens.weight"]
    if hc:
        needed += [f"model.hyper_connection_mixer.{n}.weight"
                   for n in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up")]
    else:
        needed.append("model.norm.weight")
    for key in needed:
        if key not in sd:
            errs.append(f"state dict has no {key}")

    if not getattr(cfg, "tie_word_embeddings", False) and "lm_head.weight" not in sd:
        errs.append("untied embeddings but no lm_head.weight in the state dict")

    return errs


# Every tensor is read from the checkpoint as f32 and cast once, when packed.
# NUMPY_DTYPE is the storage dtype. The kernels convert to f32 on read and
# accumulate in f32, so the dtype affects storage only.
NUMPY_DTYPE = {"f32": np.float32, "f16": np.float16}

# q8: symmetric int8 weights with one f32 scale per group of 64 along the K
# (input) axis. Scales are per group, not per tensor or per row, because
# Llama-family activations have a few very large channels (verify.js notes one
# reaching ~19000 by block 11). A scale wide enough for an outlier would
# quantize everything else to a couple of levels. With groups of 64, an outlier
# affects only its own group.
#
# The cost is one f32 per 64 weights, 1.0625 bytes per weight in total: a
# quarter of f32 and half of f16. q8 also needs no `shader-f16` feature, so it
# runs on GPUs that cannot read f16.
Q8_GROUP = 64
Q8_PACK_ROWS = 8192  # rows quantized per chunk in pack_file, bounding temporaries


def quantize_q8(arr, group=Q8_GROUP):
    """f32 [N, K] -> (int8 [N, K], f32 scales [N, ceil(K/group)]).

    Symmetric and clipped to [-127, 127], not [-128, 127]. The extra negative
    level would make the range asymmetric about zero, which adds a small bias
    to every dequantized group.
    """
    if arr.ndim != 2:
        raise ValueError(f"q8 expects a 2-D weight, got shape {arr.shape}")
    n, k = arr.shape
    if k % 4 != 0:
        raise ValueError(f"q8 needs K divisible by 4 (4 weights per u32), got K={k}")

    ngroup = (k + group - 1) // group
    pad = ngroup * group - k
    a = np.pad(arr, ((0, 0), (0, pad))) if pad else arr
    a = a.reshape(n, ngroup, group)

    scale = np.abs(a).max(axis=2) / 127.0
    # An all-zero group would divide by zero. Any non-zero scale reproduces it.
    scale[scale == 0] = 1.0
    q = np.rint(a / scale[:, :, None]).clip(-127, 127).astype(np.int8)

    return np.ascontiguousarray(q.reshape(n, ngroup * group)[:, :k]), \
           scale.astype(np.float32)


def q8_error(arr, q, scale, group=Q8_GROUP):
    """Max relative error of the round trip, for the converter's report."""
    n, k = arr.shape
    ngroup = scale.shape[1]
    pad = ngroup * group - k
    qq = np.pad(q, ((0, 0), (0, pad))) if pad else q
    back = (qq.astype(np.float32).reshape(n, ngroup, group)
            * scale[:, :, None]).reshape(n, ngroup * group)[:, :k]
    denom = np.abs(arr).max()
    return float(np.abs(back - arr).max() / denom) if denom else 0.0


def is_qwen4(model_type):
    """Every Qwen 4 family (experimental Flash-Next and release Qwen4 MoE)."""
    s = str(model_type or "")
    return s == "qwen4" or s.startswith("qwen4_")


def load_tokenizer(model_id):
    """Load the HF fast tokenizer, falling back to `tokenizer-compat/` when a
    checkpoint ships its HF-format tokenizer.json + Jinja template there
    (Qwen4's root uses tiktoken.model + custom Python code via auto_map)."""
    if os.path.isdir(model_id):
        compat = os.path.join(model_id, "tokenizer-compat")
        if not os.path.exists(os.path.join(model_id, "tokenizer.json")) and os.path.exists(
            os.path.join(compat, "tokenizer.json")
        ):
            return AutoTokenizer.from_pretrained(compat)
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        if getattr(tok, "is_fast", False):
            return tok
    except Exception:                                        # noqa: BLE001
        tok = None
    try:
        return AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer-compat")
    except Exception:                                        # noqa: BLE001
        if tok is not None:
            return tok
        raise


def chat_format(model_id):
    """Returns the prompt format the client should wrap a turn in.

    An instruction-tuned checkpoint has a chat template and an end-of-turn
    token. A base checkpoint has neither and can only be prompted with a plain
    User:/Assistant: transcript that it continues. The browser cannot tell the
    two apart from the weights, and with the wrong format the model echoes the
    question. So the format is written to the manifest here, where the
    tokenizer is available. web/prompt.js reads it.

    ChatML, Qwen3's variant of it with a thinking mode, Qwen4's chat protocol,
    and Llama 3's header-token format are recognized, because web/prompt.js
    implements those wrappers. Anything else is reported and falls back to the
    transcript, as for a base checkpoint.
    """
    try:
        template = load_tokenizer(model_id).chat_template
    except Exception as e:                                   # noqa: BLE001
        print(f"  WARNING: could not read the tokenizer ({e}); "
              f"assuming a base checkpoint")
        return None
    if not template:
        return None
    if "<|im_start|>" in template:
        if "<|im_start|>tool\\n" in template or "<|im_start|>tool\n" in template:
            return "qwen4"
        # Qwen3's ChatML-shaped template also has a thinking mode
        # (enable_thinking), which plain ChatML (e.g. SmolLM2) lacks.
        # web/prompt.js needs to tell them apart to handle the reasoning
        # instruction and <think>.
        return "qwen" if "enable_thinking" in template else "chatml"
    if "<|start_header_id|>" in template and "<|eot_id|>" in template:
        return "llama3"
    print("  WARNING: this checkpoint's chat template is not ChatML or Llama 3's "
          "header format. web/prompt.js has no wrapper for it, so the client "
          "will fall back to the User:/Assistant: transcript and replies will "
          "be poor.")
    return None


def f32(t):
    return t.detach().cpu().to(torch.float32).numpy().astype(np.float32, copy=False)


def cast(arr, dtype):
    """f32 array -> the storage dtype, checking that nothing overflowed to inf.

    f16's maximum is 65504. Real weights are far below it, so an inf means the
    checkpoint is wrong, not that a value was rounded. An inf weight would
    produce NaN in the first matmul that reads it, and downstream peers could
    not tell that from a valid activation.
    """
    out = arr.astype(NUMPY_DTYPE[dtype], copy=False)
    if dtype != "f32":
        bad = np.isinf(out) & ~np.isinf(arr)
        if bad.any():
            raise ValueError(f"{bad.sum()} weights overflowed {dtype} "
                             f"(max |w| = {float(np.abs(arr).max())})")
    return out


def pack_file(out_dir, filename, tensors, dtype="f32", force_f32=frozenset()):
    """Write tensors consecutively into one .bin and return manifest entries.

    Each entry has its own `dtype`, because a q8 file is mixed: the 2-D
    projections are quantized and the 1-D RMSNorm weights stay f32. The norm
    weights are a tiny part of the file (576 floats next to a 1.3 MB
    projection) and they multiply every channel of the residual stream, so
    quantizing them would cost accuracy for no gain. `force_f32` keeps
    further tensors f32 by name: ones that are 2-D but small and
    precision-sensitive (Qwen3.8-27B's causal-conv1d weight).

    A q8 tensor is written as its int8 block followed by its f32 scales. The
    int8 block is N*K bytes with K divisible by 4, so the scales are 4-byte
    aligned.
    """
    entries = []
    offset = 0
    worst = 0.0
    with open(f"{out_dir}/{filename}", "wb") as f:
        for name, arr in tensors:
            # 1-D tensors are norm weights and stay f32 in every build.
            per_tensor = "f32" if (name in ALWAYS_F32_NAMES or (
                dtype == "q8" and (arr.ndim < 2 or name in force_f32))) else dtype

            if per_tensor == "q8":
                # In row chunks: groups run along K, so rows quantize
                # independently and the bytes are identical, but whole-tensor
                # quantization makes several full-size f32 temporaries, which
                # on a 250k-vocab wte/lm_head (~2.5 GB each) OOMed a 16 GB box.
                qsize, scales = 0, []
                for lo in range(0, arr.shape[0], Q8_PACK_ROWS):
                    rows = arr[lo:lo + Q8_PACK_ROWS]
                    q, scale = quantize_q8(rows)
                    worst = max(worst, q8_error(rows, q, scale))
                    f.write(q.tobytes())
                    qsize += q.nbytes
                    scales.append(scale)
                scale = np.concatenate(scales)
                entry = {
                    "name": name,
                    "shape": list(arr.shape),
                    "offset": offset,
                    "size": qsize,
                    "dtype": "q8",
                    "group": Q8_GROUP,
                    "scales_offset": offset + qsize,
                    "scales_size": scale.nbytes,
                }
                f.write(np.ascontiguousarray(scale).tobytes())
                offset += qsize + scale.nbytes
            else:
                out = cast(arr, per_tensor)
                out = np.ascontiguousarray(out)
                f.write(out.tobytes())
                entry = {
                    "name": name,
                    "shape": list(out.shape),
                    "offset": offset,
                    "size": out.nbytes,
                    "dtype": per_tensor,
                }
                offset += out.nbytes
            entries.append(entry)
        _flush_and_drop(f, offset)

    extra = f", worst q8 error {worst * 100:.2f}% of max|w|" if dtype == "q8" else ""
    print(f"  {filename}: {len(tensors)} tensors, {offset / 1e6:.2f} MB{extra}")
    return entries


def main():
    args = parse_args()
    out_dir = args.out or default_out(args.model)
    torch.set_grad_enabled(False)
    if args.mtp_only:
        with open(f"{out_dir}/manifest.json") as f:
            dtype = json.load(f)["dtype"]
        export_mtp(args.model, out_dir, dtype, args.mtp_vocab)
        return

    # A Windows console defaults to cp1252, which cannot encode characters
    # outside Latin-1, and HF model ids can contain them. Without this a
    # print() can raise UnicodeEncodeError and end the run.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if os.path.isdir(out_dir) and os.listdir(out_dir) and not args.force:
        sys.exit(f"{out_dir} exists and is not empty. Pass --force to overwrite.")
    os.makedirs(out_dir, exist_ok=True)

    # Load the config first. AutoConfig fetches a few KB, so a rejected model
    # does not cost a multi-GB weights download.
    print(f"Reading config for {args.model}...")
    cfg = AutoConfig.from_pretrained(args.model)
    # Qwen3.8-27B's checkpoint config is a composite VLM wrapper (model_type
    # "qwen3_5"). Its top-level fields are architectures, text_config,
    # vision_config and so on, and hidden_size, layer_types etc. are on
    # cfg.text_config, a Qwen3_5TextConfig (as in the Qwen/Qwen3.8-27B repo's
    # config.json). get_text_config() is the HF API for this: it returns
    # cfg.text_config for a composite config and cfg itself for any other
    # model.
    cfg = cfg.get_text_config()
    if getattr(cfg, "is_encoder_decoder", False):
        sys.exit("encoder-decoder models are not supported; this is a decoder-only stack")

    n_layer = cfg.num_hidden_layers
    hidden = cfg.hidden_size
    n_head = cfg.num_attention_heads
    n_kv_head = getattr(cfg, "num_key_value_heads", None) or n_head
    head_dim = getattr(cfg, "head_dim", None) or hidden // n_head
    # qwen4_exp's text config has no dense intermediate_size: every layer's
    # FFN is routed. 0 keeps the manifest field numeric, and nothing reads it
    # when every layer is MoE (model.js sizes FFN scratch off the larger of
    # ffn and the shared expert).
    ffn = getattr(cfg, "intermediate_size", None)
    vocab = cfg.vocab_size
    theta, rope_type, rope = rope_settings(cfg)
    tied = bool(getattr(cfg, "tie_word_embeddings", False))
    # Qwen3.8-27B's mix of Gated DeltaNet and full attention (model_type
    # "qwen3_5"). Absent or uniform on every other supported model, which uses
    # the non-hybrid path below.
    layer_types = norm_layer_types(cfg)
    hybrid = len(set(layer_types)) > 1
    n_lin = layer_types.count("linear_attention") if hybrid else 0
    n_full = n_layer - n_lin if hybrid else 0
    moe = moe_dims(cfg)
    moe_set = set(moe_layer_set(cfg, n_layer)) if moe else set()
    if ffn is None:
        if moe_set != set(range(n_layer)):
            sys.exit("config has no intermediate_size, but not every layer's FFN is MoE")
        ffn = 0
    hc = hc_dims(cfg)
    indexer = indexer_dims(cfg)
    ple = ple_dims(cfg)
    if moe and args.dtype == "f16":
        sys.exit("MoE expert kernels read f32 or q8 weights; use --dtype q8 (or f32)")

    # f32 everywhere: the browser download is 4 bytes per parameter.
    if hybrid:
        dims = linear_attn_dims(cfg)
        full_params = (2 * hidden + 2 * n_head * head_dim * hidden  # q_proj (doubled) + o_proj-ish
                       + 2 * n_kv_head * head_dim * hidden + hidden * hidden + 3 * ffn * hidden)
        lin_params = (2 * hidden + dims["conv_dim"] * hidden + dims["value_dim"] * hidden
                      + 2 * dims["nV"] * hidden + hidden * dims["value_dim"] + 3 * ffn * hidden)
        approx = vocab * hidden * (1 if tied else 2) + hidden + n_full * full_params + n_lin * lin_params
    else:
        approx = vocab * hidden * (1 if tied else 2) + hidden + n_layer * (
            2 * hidden + n_head * head_dim * hidden + 2 * n_kv_head * head_dim * hidden
            + hidden * hidden + 3 * ffn * hidden)
    rope_desc = f"rope_theta {theta:g}" + (f" ({rope_type} scaling)" if rope_type != "default" else "")
    hybrid_desc = f", {n_full} full-attn / {n_lin} linear-attn (Gated DeltaNet) layers" if hybrid else ""
    if indexer:
        hybrid_desc += f", QSA indexer (budget {indexer['budget']})"
    if hc:
        hybrid_desc += f", {hc['count']}-stream hyper-connections"
    print(f"  {getattr(cfg, 'model_type', '?')}: {n_layer} layers, hidden {hidden}, "
          f"{n_head} Q / {n_kv_head} KV heads, head_dim {head_dim}, ffn {ffn}, "
          f"vocab {vocab}, {rope_desc}, {'tied' if tied else 'untied'} head{hybrid_desc}")
    # q8 is one byte per weight plus one f32 scale per group: 1.0625 bytes at
    # group 64. The reported size uses that figure, not 4 bytes.
    width = {"f16": 2, "q8": 1 + 4 / Q8_GROUP}.get(args.dtype, 4)
    print(f"  ~{approx / 1e6:.0f} M params -> {approx * width / 1e6:.0f} MB as {args.dtype}")

    if args.stream:
        # One tensor at a time from the shards: nothing but the tensor being
        # packed (and the embedding table) is ever in RAM. The per-layer key
        # diff below reads only shard names.
        print("Streaming weights from the safetensors shards...")
        sd = Shards(args.model, delete=args.delete_shards)
        loading_info = None
    else:
        print("Loading weights...")
        model, loading_info = AutoModelForCausalLM.from_pretrained(
            args.model, dtype="auto", output_loading_info=True)
        model = model.eval()
        sd = model.state_dict()

    # A multimodal checkpoint's vision-tower and MTP tensors are not in sd,
    # since AutoModelForCausalLM instantiates only the text backbone. They are
    # listed in from_pretrained's unexpected-keys report. Each is checked
    # against KNOWN_DROP_PREFIXES, so a naming mismatch that dropped real
    # text-model tensors is a hard error.
    unknown, missing = [], []
    if hybrid and loading_info is not None:
        unexpected = loading_info.get("unexpected_keys") or []
        missing = loading_info.get("missing_keys") or []
        known_dropped = [k for k in unexpected if k.startswith(KNOWN_DROP_PREFIXES)]
        unknown = [k for k in unexpected if k not in known_dropped]
        if known_dropped:
            extra = f" (+{len(known_dropped) - 1} more)" if len(known_dropped) > 1 else ""
            print(f"  stripping {len(known_dropped)} vision/MTP checkpoint tensors "
                  f"(text-only chat): {known_dropped[0]}{extra}")

    errs = check_supported(cfg, sd, n_layer, head_dim, layer_types)
    if args.stream:
        # The per-layer diff sees only model.layers.*. On this path there is
        # no from_pretrained unexpected-keys report, so any other top-level
        # tensor the loader doesn't read would be dropped silently; make it a
        # hard error instead, like the non-stream cross-check below.
        known = ("model.layers.", "model.embed_tokens.", "model.norm.",
                 "model.hyper_connection_mixer.", "lm_head.") + KNOWN_DROP_PREFIXES
        orphans = [k for k in sd if not k.startswith(known)]
        if orphans:
            errs.append(f"checkpoint carries tensors this converter doesn't recognize: "
                        f"{orphans[:10]}" + (" ..." if len(orphans) > 10 else ""))
    if hybrid and loading_info is not None:
        if unknown:
            errs.append(f"checkpoint carries tensors this converter doesn't recognize and "
                        f"can't classify as known-dropped vision/MTP weights: {unknown[:10]}"
                        + (" ..." if len(unknown) > 10 else ""))
        if missing:
            errs.append(f"checkpoint is missing tensors the model expects (random-init "
                        f"parts would be exported): {missing[:10]}"
                        + (" ..." if len(missing) > 10 else ""))
    if errs:
        print(f"\n{args.model} cannot run on these kernels:\n")
        for e in errs:
            print(f"  x {e}")
        print("\nNothing was written. See the module docstring for what is supported.")
        sys.exit(1)

    qk_norm = not hybrid and "model.layers.0.self_attn.q_norm.weight" in sd

    print("Reading the tokenizer's chat template...")
    fmt = chat_format(args.model)
    print(f"  chat_format: {fmt or 'transcript (no chat template: base checkpoint)'}")

    manifest = {
        "model": args.model,
        "arch": getattr(cfg, "model_type", "llama"),
        "hidden": hidden,
        "n_layer": n_layer,
        "n_head": n_head,
        "n_kv_head": n_kv_head,
        "head_dim": head_dim,
        "group": n_head // n_kv_head,
        "ffn": ffn,
        "vocab": vocab,
        "n_pos": getattr(cfg, "max_position_embeddings", 2048),
        "rms_eps": getattr(cfg, "rms_norm_eps", 1e-5),
        "rope_theta": theta,
        # Always the llama3 form (check_supported rejects any other): the four
        # numbers llama3Scale() in web/model/kernels.js applies to the plain
        # frequency table. Absent on a plain-RoPE checkpoint.
        "rope_scaling": (
            {k: rope[k] for k in LLAMA3_ROPE_KEYS} if rope_type == "llama3" else None
        ),
        "norm": "rmsnorm",
        "act": "silu",
        "dtype": args.dtype,
        "layout": "row_major",
        "weight_layout": "out_in",   # [out, in], no transpose
        "tied_lm_head": tied,
        # The wrapper web/prompt.js uses for a turn. None means the
        # User:/Assistant: transcript, for a base checkpoint.
        "chat_format": fmt,
        "bos_token_id": getattr(cfg, "bos_token_id", None),
        "eos_token_id": getattr(cfg, "eos_token_id", None),
        "files": {},
    }
    # Some configs list several EOS ids. The client compares against one.
    if isinstance(manifest["eos_token_id"], (list, tuple)):
        manifest["eos_token_id"] = manifest["eos_token_id"][0]
    if fmt in ("chatml", "qwen", "qwen4", "llama3"):
        # cfg.eos_token_id can list a different token first from the one the
        # chat template ends a turn with (Llama 3: <|end_of_text|> vs.
        # <|eot_id|>; Qwen3.8-27B / Qwen4: <|endoftext|> vs. <|im_end|>). The
        # tokenizer's `eos_token` is the one the template uses. web/route.js's
        # `eos` is a single id compared with ===, so with the wrong id
        # generation would not stop at a turn boundary.
        manifest["eos_token_id"] = load_tokenizer(args.model).eos_token_id

    # rot_dim: the client's partial rotary takes a dimension, not a fraction.
    # The fraction is in rope_parameters/rope_scaling (rope_settings()'s
    # `rope` dict), not a top-level config attribute. Emitted for any
    # checkpoint with partial rotary, hybrid (Qwen3.8-27B) or not; absent
    # means the full head_dim (the loader's default).
    rot_factor = rope.get("partial_rotary_factor", 1.0)
    if hybrid or rot_factor != 1.0:
        manifest["rot_dim"] = int(head_dim * rot_factor)

    if qk_norm:
        manifest["qk_norm"] = True
    attn_bias = has_attn_bias(sd, hybrid)
    if attn_bias:
        manifest["attn_bias"] = True
    if hc:
        manifest["hc"] = hc            # {count, lowrank}
    if indexer:
        manifest["indexer"] = indexer  # {n_heads, kv_heads, head_dim, budget, ratio}
    if moe:
        manifest["moe_num_experts"] = moe["n_exp"]
        manifest["moe_top_k"] = moe["top_k"]
        manifest["moe_intermediate_size"] = moe["inter"]
        manifest["moe_norm_topk"] = moe["norm_topk"]
        if moe["shared_inter"]:
            manifest["moe_shared_expert_intermediate_size"] = moe["shared_inter"]
            manifest["moe_shared_gate"] = True
        manifest["moe_layers"] = sorted(moe_set)
        manifest["experts"] = {}

    if hybrid:
        # The gate on the Gated DeltaNet's output norm, norm(x) * act(z).
        # Hardcoded to silu in qwen3_5 / qwen3_next / qwen3_5_moe, which never
        # read output_gate_type; chosen by it in qwen4_exp (falling back to
        # hidden_act), and the published Flash-Next sets "sigmoid". Written
        # only when it is not the kernels' default.
        if is_qwen4(getattr(cfg, "model_type", "")):
            gate_act = getattr(cfg, "output_gate_type", None) or getattr(cfg, "hidden_act", "silu")
            if gate_act not in ("silu", "swish", "sigmoid"):
                sys.exit(f"output_gate_type {gate_act!r}: the gated norm kernel has silu and sigmoid")
            if gate_act == "sigmoid":
                manifest["gated_norm_act"] = "sigmoid"
        manifest["layer_types"] = layer_types
        manifest["linear_key_head_dim"] = dims["Dk"]
        manifest["linear_value_head_dim"] = dims["Dv"]
        manifest["linear_num_key_heads"] = dims["nK"]
        manifest["linear_num_value_heads"] = dims["nV"]
        manifest["linear_conv_kernel_dim"] = dims["K4"]

    # --- Client weights: embeddings + final norm (+ lm_head if untied) ---
    # Qwen3.5's RMSNorm computes norm(x)*(1+weight) (modeling_qwen3_5.py), and
    # kernels.js's rmsnorm computes norm(x)*weight. The +1 is added to the
    # weight here, so the kernel needs no per-architecture branch.
    # full_attn_layer_tensors and linear_attn_layer_tensors do the same for the
    # per-layer norms.
    # The verify step below reloads and compares only a few blocks: the first,
    # the last, and one of each layer kind. They are chosen here, from n_layer,
    # hybrid and layer_types, so the packing loop keeps only those in memory.
    # Keeping every block's f32 arrays (4 bytes/param, about 4x a q8 block's
    # packed size) for all 64 layers would add tens of GB on top of the loaded
    # checkpoint.
    verify_block_idxs = set()
    if not args.no_verify:
        verify_block_idxs = {0, n_layer - 1}
        if hybrid:
            for kind in set(layer_types):
                verify_block_idxs.add(layer_types.index(kind))

    print("Packing client.bin...")
    packed = {}  # filename -> {tensor name: array}, kept only for blocks the verify step below checks
    # The two sampled experts of the first MoE block, captured as they are
    # packed: with --delete-shards the source may be gone by verify time.
    packed_experts = {}
    # Verify compares a row prefix, not whole tensors: q8 scales are per row,
    # so deeper rows add no failure mode the prefix misses, and the full
    # wte/lm_head (~2.5 GB f32 each at vocab 248320) would otherwise sit in
    # RAM until the verify step. Copies, because a numpy slice pins its base.
    VERIFY_ROWS = 8192

    def keep(tensors):
        return {n: np.ascontiguousarray(a[:VERIFY_ROWS]) for n, a in tensors}
    if hc:
        # No model.norm: the stream collapse before the head is the top-level
        # hyper_connection_mixer (grouped norm + lowrank mix, no inject row).
        q = "model.hyper_connection_mixer"
        client = [
            ("wte",  f32(sd["model.embed_tokens.weight"])),
            ("mixer_norm", f32(sd[f"{q}.hc_norm.weight"]) + 1.0),
            ("mixer_down", f32(sd[f"{q}.input_mix_weight_down.weight"])),
            ("mixer_up",   f32(sd[f"{q}.input_mix_weight_up.weight"])),
        ]
    else:
        norm_arr = f32(sd["model.norm.weight"])
        if hybrid:
            norm_arr = norm_arr + 1.0
        client = [
            ("wte",  f32(sd["model.embed_tokens.weight"])),
            ("norm", norm_arr),
        ]
    if not args.no_verify:
        packed["client.bin"] = keep(client)
    manifest["files"]["client.bin"] = pack_file(out_dir, "client.bin", client, args.dtype)
    # The MTP head below reads only the first draft_vocab embedding rows;
    # keeping that prefix (a copy) frees the full table with `client`.
    wte_draft = np.ascontiguousarray(dict(client)["wte"][:args.mtp_vocab]) if hybrid else None
    del client

    # An untied lm_head gets its own file and is not appended to client.bin.
    # On a large-vocab checkpoint wte and lm_head together can exceed the
    # ~2 GiB several browsers allow for one fetched body (Qwen3.8-27B: 2.5 GiB
    # at q8). See loadClient in web/model/loader.js.
    if not tied:
        print("Packing lm_head.bin...")
        lm_head = [("lm_head", f32(sd["lm_head.weight"]))]
        if not args.no_verify:
            packed["lm_head.bin"] = keep(lm_head)
        manifest["files"]["lm_head.bin"] = pack_file(out_dir, "lm_head.bin", lm_head, args.dtype)
        # Taken now because lm_head.weight's shard may be gone by the MTP
        # step: --delete-shards frees a shard at its last read, and this
        # checkpoint stores lm_head.weight alone in one.
        head_draft = np.ascontiguousarray(dict(lm_head)["lm_head"][:args.mtp_vocab]) if hybrid else None
        del lm_head

    # --- Per-block weights ---
    # The router stays f32 like conv1d: small, and quantization noise near a
    # routing tie changes which experts run.
    force_f32 = FORCE_F32_NAMES | {"router"}
    MOE_DENSE = ("gate_proj", "up_proj", "down_proj")
    for i in range(n_layer):
        filename = f"block_{i:02d}.bin"
        is_moe = i in moe_set
        if hybrid:
            kind = layer_types[i]
            if kind != "linear_attention":
                # full_attention, and qwen4's indexed_attention (the same
                # gated GQA block plus the QSA indexer's tensors).
                tensors = full_attn_layer_tensors(sd, i, cfg, ffn=not is_moe, norms=not hc)
                if kind == "indexed_attention":
                    tensors += indexer_tensors(sd, i)
            elif f"model.layers.{i}.linear_attn.in_proj_qkvz.weight" in sd:
                tensors = linear_attn_fused_layer_tensors(sd, i, dims)
                # The fused builder carries no FFN; a dense layer's rides along.
                if not is_moe:
                    p = f"model.layers.{i}"
                    tensors += [(n, f32(sd[f"{p}.mlp.{n}.weight"])) for n in MOE_DENSE]
            else:
                tensors = linear_attn_layer_tensors(sd, i, dims, ffn=not is_moe, norms=not hc)
            if hc:
                tensors += hc_site_tensors(sd, i)
            if ple and i in ple["layers"]:
                tensors += ple_layer_tensors(sd, i)
            if is_moe:
                tensors += moe_ffn_tensors(sd, i, cfg, moe, plus_one=True)
            print(f"Packing {filename} ({kind}{', moe' if is_moe else ''})...")
            manifest["files"][filename] = pack_file(out_dir, filename, tensors, args.dtype,
                                                      force_f32=force_f32)
        elif qk_norm:
            tensors = qwen3_attn_layer_tensors(sd, i, cfg)
            if is_moe:
                tensors += moe_ffn_tensors(sd, i, cfg, moe, plus_one=False)
            else:
                p = f"model.layers.{i}"
                tensors += [(name, f32(sd[f"{p}.mlp.{name}.weight"])) for name in MOE_DENSE]
            print(f"Packing {filename}{' (moe)' if is_moe else ''}...")
            manifest["files"][filename] = pack_file(out_dir, filename, tensors, args.dtype,
                                                      force_f32=force_f32)
        else:
            p = f"model.layers.{i}"
            base = [(name, key) for name, key in BLOCK_TENSORS
                    if not is_moe or key not in DENSE_FFN_SUFFIXES]
            tensors = [(name, f32(sd[f"{p}.{key}"]))
                       for name, key in base + (ATTN_BIAS_TENSORS if attn_bias else [])]
            if is_moe:
                tensors += moe_ffn_tensors(sd, i, cfg, moe, plus_one=False)
            print(f"Packing {filename}{' (moe)' if is_moe else ''}...")
            manifest["files"][filename] = pack_file(out_dir, filename, tensors, args.dtype,
                                                      force_f32=force_f32)
        if is_moe:
            def experts_of(layer):
                for e in range(moe["n_exp"]):
                    tensors_e = expert_tensors(sd, layer, e)
                    if (layer == min(moe_set) and not args.no_verify
                            and e in (0, moe["n_exp"] - 1)):
                        packed_experts[e] = dict(tensors_e)
                    yield tensors_e
            manifest["experts"][f"block_{i:02d}"] = pack_expert_file(
                out_dir, f"block_{i:02d}.experts.bin", experts_of(i), args.dtype)
            if isinstance(sd, Shards):
                sd.consume(f"model.layers.{i}.mlp.experts.gate_up_proj")
                sd.consume(f"model.layers.{i}.mlp.experts.down_proj")
        if i in verify_block_idxs:
            packed[filename] = keep(tensors)

    # --- The PLE n-gram table ---
    # Packed after the blocks (its projections rode in the block file above).
    # NOT in manifest["files"]: split.js's storedBytes sums those into block
    # pricing, and the table is never uploaded to a GPU — it stays in weights/
    # for the enqueuer's row reads.
    if ple:
        if len(ple["layers"]) != 1:
            sys.exit(f"ple_layer_ids names {len(ple['layers'])} layers; one is supported")
        li = ple["layers"][0]
        print(f"Packing ple.bin (the n-gram table at block {li})...")
        section = pack_ple_file(out_dir, sd, li, ple, args.dtype)
        expect = ple_expected_multipliers(cfg)
        got = [int(v) for v in section["multipliers"]]
        if got != expect:
            sys.exit(f"ple.layer_multipliers {got} differ from the seed's {expect}: "
                     f"a misread buffer would hash every token to the wrong rows")
        eos = cfg.eos_token_id
        manifest["ple"] = {
            **section,
            "ngram_size": ple["ngram"],
            "heads_per_ngram": ple["per_ngram"],
            "embed_dim": ple["dim"],
            "conv_kernel": ple["conv"],
            # The PLE conv is dilated by the n-gram order (HF: conv_dilation
            # = ngram_size).
            "dilation": ple["ngram"],
            "eos_token_id": eos[0] if isinstance(eos, (list, tuple)) else eos,
        }

    with open(f"{out_dir}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest: {out_dir}/manifest.json")

    # --- The MTP draft head, read from the shards (sd has no mtp.* tensors) ---
    if hybrid:
        export_mtp(args.model, out_dir, args.dtype, args.mtp_vocab, embed=wte_draft,
                   lm_head=wte_draft if tied else head_draft)
        with open(f"{out_dir}/manifest.json") as f:
            manifest = json.load(f)

    # --- Tokenizer ---
    # web/model/tokenizer.js reads tokenizer.json from next to the weights. It
    # implements byte-level BPE only, so a SentencePiece checkpoint exports
    # here and fails in the browser. That is a warning, not an error, since
    # the weights are still usable.
    if not args.skip_tokenizer:
        print("\nSaving tokenizer...")
        tok_dir = f"{out_dir}/tokenizer"
        if os.path.isdir(tok_dir):
            shutil.rmtree(tok_dir)
        tok = load_tokenizer(args.model)
        tok.save_pretrained(tok_dir)
        if not os.path.exists(f"{tok_dir}/tokenizer.json"):
            print("  WARNING: no tokenizer.json (slow/SentencePiece tokenizer). "
                  "web/model/tokenizer.js needs one.")
        else:
            with open(f"{tok_dir}/tokenizer.json", encoding="utf-8") as f:
                tj = json.load(f)
            pre = (tj.get("pre_tokenizer") or {}).get("type")
            if pre != "ByteLevel" and pre != "Sequence":
                print(f"  WARNING: pre_tokenizer is {pre!r}, not ByteLevel. "
                      f"web/model/tokenizer.js assumes byte-level BPE and will refuse it.")
            print(f"  {tok_dir}/tokenizer.json")

    # --- Verify: reload tensors from disk and compare ---
    if not args.no_verify:
        print("\nVerifying round-trip...")

        def reload(filename, name):
            """Read one tensor back from disk, dequantized if it was quantized.

            Uses the entry's dtype, not the file's. A q8 build keeps its norm
            weights in f32, and reading them by the file's dtype would decode
            576 floats as 2304 int8s.
            """
            entry = next(e for e in manifest["files"][filename] if e["name"] == name)
            with open(f"{out_dir}/{filename}", "rb") as f:
                f.seek(entry["offset"])
                buf = f.read(entry["size"])
                if entry.get("dtype") == "q8":
                    f.seek(entry["scales_offset"])
                    sbuf = f.read(entry["scales_size"])

            if entry.get("dtype") != "q8":
                dt = NUMPY_DTYPE[entry.get("dtype", args.dtype)]
                return np.frombuffer(buf, dtype=dt).reshape(entry["shape"])

            n, k = entry["shape"]
            group = entry["group"]
            ngroup = (k + group - 1) // group
            q = np.frombuffer(buf, dtype=np.int8).reshape(n, k)
            scale = np.frombuffer(sbuf, dtype=np.float32).reshape(n, ngroup)
            pad = ngroup * group - k
            qq = np.pad(q, ((0, 0), (0, pad))) if pad else q
            return (qq.astype(np.float32).reshape(n, ngroup, group)
                    * scale[:, :, None]).reshape(n, ngroup * group)[:, :k]

        checks = [("client.bin", "wte")]
        checks += ([("client.bin", "mixer_norm"), ("client.bin", "mixer_up")]
                   if hc else [("client.bin", "norm")])
        if not tied:
            checks.append(("lm_head.bin", "lm_head"))

        seen = set()

        def add_block_checks(i):
            if hybrid:
                if layer_types[i] != "linear_attention":
                    names = ["q_proj", "attn_gate", "k_proj", "down_proj"]
                    if layer_types[i] == "indexed_attention":
                        names.append("indexer_qk_proj")
                else:
                    names = ["in_proj_q", "in_proj_k", "conv1d_v",
                             "gate_params", "down_proj"]
                names += ["hc_attn_norm", "hc_mlp_up"] if hc else ["input_layernorm"]
            elif qk_norm:
                names = ["input_layernorm", "q_proj", "q_norm", "k_proj", "down_proj"]
            else:
                names = ["input_layernorm", "q_proj", "k_proj", "down_proj"]
            # A MoE block has no dense FFN; its router (and shared expert)
            # stand in. The routed expert tables are checked separately below.
            if i in moe_set:
                names = [n for n in names if n not in MOE_DENSE] + ["router"]
                if moe["shared_inter"]:
                    names.append("shared_down_proj")
            for name in names:
                key = (f"block_{i:02d}.bin", name)
                if key not in seen:
                    seen.add(key)
                    checks.append(key)

        # The first and last block, plus one of each layer kind, chosen before
        # packing as verify_block_idxs.
        for i in verify_block_idxs:
            add_block_checks(i)

        # Compared bit for bit against `cast(orig)`, not the f32 original. The
        # check is on the memory -> disk -> memory round trip, and on an f16
        # build the rounding is expected. Its size is reported separately.
        #
        # q8 has no bit-exact comparison, since quantization changes the
        # values. The check is that the dequantized tensor is within the error
        # the quantizer guarantees. A transposed scale index or an off-by-one
        # group would put whole groups on the wrong scale and fail this, where
        # a loose absolute threshold would not catch it.
        worst = 0.0
        for fname, tname in checks:
            loaded = reload(fname, tname)[:VERIFY_ROWS]
            orig = packed[fname][tname]
            entry_dtype = next(e for e in manifest["files"][fname]
                               if e["name"] == tname).get("dtype", args.dtype)

            if entry_dtype == "q8":
                span = float(np.abs(orig).max()) or 1.0
                rel = float(np.abs(loaded - orig).max()) / span
                # 127 levels over a group's range, so half a step is 1/254. A
                # small margin is allowed for rounding.
                if rel > 1.5 / 254:
                    sys.exit(f"FAIL {fname}:{tname}  q8 round trip off by "
                             f"{rel * 100:.2f}% of max|w|. Scales misaligned?")
                worst = max(worst, rel)
                print(f"  ok  {fname}:{tname}  shape {list(loaded.shape)}"
                      f"  max Δ {rel * 100:.3f}% of max|w|")
                continue

            if not np.array_equal(loaded, cast(orig, entry_dtype)):
                sys.exit(f"FAIL {fname}:{tname}  round trip is not bit-exact")
            err = float(np.abs(loaded.astype(np.float32) - orig).max())
            worst = max(worst, err)
            print(f"  ok  {fname}:{tname}  shape {list(loaded.shape)}"
                  + (f"  max |Δ| {err:.2e}" if entry_dtype != "f32" else ""))
        # A sample of expert records, read back through the record geometry
        # the browser uses (offset arithmetic, slice table), so a wrong
        # record_bytes or slice offset fails here, not in a tab.
        if moe:
            first = min(moe_set)
            desc = manifest["experts"][f"block_{first:02d}"]
            for e in (0, moe["n_exp"] - 1):
                want = packed_experts[e]
                with open(f"{out_dir}/{desc['file']}", "rb") as f:
                    f.seek(e * desc["record_bytes"])
                    rec = f.read(desc["record_bytes"])
                for sl in desc["slices"]:
                    if sl["dtype"] == "q8":
                        n, k = sl["shape"]
                        group = sl["group"]
                        ngroup = (k + group - 1) // group
                        q = np.frombuffer(rec, np.int8, n * k, sl["offset"]).reshape(n, k)
                        scale = np.frombuffer(rec, np.float32, n * ngroup,
                                              sl["scales_offset"]).reshape(n, ngroup)
                        pad = ngroup * group - k
                        qq = np.pad(q, ((0, 0), (0, pad))) if pad else q
                        back = (qq.astype(np.float32).reshape(n, ngroup, group)
                                * scale[:, :, None]).reshape(n, ngroup * group)[:, :k]
                        span = float(np.abs(want[sl["name"]]).max()) or 1.0
                        rel = float(np.abs(back - want[sl["name"]]).max()) / span
                        if rel > 1.5 / 254:
                            sys.exit(f"FAIL {desc['file']} expert {e} {sl['name']}: q8 "
                                     f"round trip off by {rel * 100:.2f}% of max|w|")
                    else:
                        dt = NUMPY_DTYPE[sl["dtype"]]
                        back = np.frombuffer(rec, dt, sl["shape"][0] * sl["shape"][1],
                                             sl["offset"]).reshape(sl["shape"])
                        if not np.array_equal(back, cast(want[sl["name"]], sl["dtype"])):
                            sys.exit(f"FAIL {desc['file']} expert {e} {sl['name']}: "
                                     f"round trip is not bit-exact")
                print(f"  ok  {desc['file']} expert {e}: all slices round-trip")

        if args.dtype == "q8":
            print(f"  worst dequantisation error: {worst * 100:.3f}% of max|w|")
        elif args.dtype != "f32":
            print(f"  worst rounding error across the sampled tensors: {worst:.2e}")

    total = sum(os.path.getsize(f"{out_dir}/{f}") for f in manifest["files"])
    total += sum(os.path.getsize(f"{out_dir}/{d['file']}")
                 for d in manifest.get("experts", {}).values())
    print(f"\nAll checks passed.  {total / 1e6:.1f} MB across "
          f"{len(manifest['files'])} files in {out_dir}/")
    print(f"\nTo serve it, set checkpoint.json to "
          f"{{\"url\": \"/{out_dir.replace(os.sep, '/')}\"}} and restart the signal server.")


if __name__ == "__main__":
    main()
