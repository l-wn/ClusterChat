"""
Builds a tiny RANDOM-INIT HuggingFace MoE checkpoint, converts it with
tools/convert_hf.py, and dumps an oracle for web/dev/verify.js — so the MoE
forward pass is diffed against HuggingFace's own modeling code without
downloading a real checkpoint (the laptop's RAM cannot hold one in torch).

    .venv/bin/python tools/dump_tiny_moe_oracle.py                    # qwen3_moe
    .venv/bin/python tools/dump_tiny_moe_oracle.py --family qwen3_next

Outputs (qwen3_moe):
    weights/.hf-tiny-moe/      the HF source checkpoint (gitignored with weights/)
    weights/tiny-moe-hf/       the converted f32 checkpoint
    oracle/tiny-moe/           embeddings, per-block outs, final_norm, logits,
                               tokens/next_token/decode_greedy/tokenizer_cases

Then, headless or in a browser:
    web/dev.html?weights=/weights/tiny-moe-hf&stream=1&oracle=/oracle/tiny-moe

f32 on both sides, so the diff measures the WebGPU implementation, not a
dtype. The greedy decode must match token for token. The tokenizer is
byte-level with no merges (tools/tinymodel.mjs's), so text round-trips in JS.
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch

SEED = 9   # picked for a varied greedy walk (15 distinct ids on qwen3_moe)
PROMPT = "The capital of France is"
DECODE_STEPS = 20


def byte_vocab():
    """OpenAI's bytes_to_unicode table, as web/model/tokenizer.js builds it."""
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def make_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers import pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast

    vocab = byte_vocab()
    specials = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    for i, s in enumerate(specials):
        vocab[s] = 256 + i
    tok = Tokenizer(BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok,
                                   bos_token="<|im_start|>", eos_token="<|im_end|>")
    fast.add_special_tokens({"additional_special_tokens": ["<|endoftext|>"]})
    return fast, len(vocab)


def make_model(family, vocab, seed=0):
    # initializer_range well above the 0.02 default: a tiny random-init model
    # at 0.02 collapses to one repeated token, and a constant greedy sequence
    # would let a broken forward pass match the oracle by accident. The
    # varied-sequence assert below is the real guard.
    common = dict(hidden_size=64, num_hidden_layers=6, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=16, intermediate_size=128,
                  moe_intermediate_size=32, num_experts=8, num_experts_per_tok=2,
                  norm_topk_prob=True, decoder_sparse_step=1,
                  vocab_size=vocab, max_position_embeddings=4096,
                  tie_word_embeddings=False, initializer_range=0.1,
                  bos_token_id=256, eos_token_id=257)
    if family == "qwen3_moe":
        from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
        cfg = Qwen3MoeConfig(mlp_only_layers=[2], **common)   # one dense layer
        model = Qwen3MoeForCausalLM(cfg)
    elif family == "qwen3_5_moe":
        # The Qwen3.5 hybrid with routed FFNs (Qwen3.6-35B-A3B and its kin):
        # separate Gated DeltaNet projections like qwen3_5, a gated shared
        # expert like qwen3_next, and top-k weights that are always
        # renormalised (the config has no norm_topk_prob).
        from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM
        kw = {k: v for k, v in common.items()
              if k not in ("intermediate_size", "norm_topk_prob", "decoder_sparse_step")}
        cfg = Qwen3_5MoeTextConfig(shared_expert_intermediate_size=32,
                                   linear_num_key_heads=2, linear_num_value_heads=4,
                                   linear_key_head_dim=16, linear_value_head_dim=16,
                                   linear_conv_kernel_dim=4,
                                   rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                                    "partial_rotary_factor": 0.25},
                                   **kw)
        model = Qwen3_5MoeForCausalLM(cfg)
    else:
        from transformers import Qwen3NextConfig, Qwen3NextForCausalLM
        cfg = Qwen3NextConfig(shared_expert_intermediate_size=32,
                              linear_num_key_heads=2, linear_num_value_heads=4,
                              linear_key_head_dim=16, linear_value_head_dim=16,
                              linear_conv_kernel_dim=4, **common)
        model = Qwen3NextForCausalLM(cfg)
    shape_weights(model, seed)
    return model


def shape_weights(model, seed=0):
    """tools/tinymodel.mjs's weight recipe, in torch. Plain random init either
    collapses the greedy walk to one token or (at a larger scale) produces
    activations big enough that the engine's int8 KV quantization error
    exceeds the oracle tolerances. The shaped weights keep the residual
    stream at order one (damped writes), the walk long and varied (unit-norm
    embeddings, the LM head shifted one row), attention peaked enough to
    carry the prefix (scaled q/k), and routing margins far from f32 drift
    (scaled router) — see tinymodel.mjs's comments for each choice."""
    cfg = model.config
    H = cfg.hidden_size
    L = cfg.num_hidden_layers
    damp = 1.0 / (2 * L) ** 0.5
    g = torch.Generator().manual_seed(12345 + seed)

    def setw(w, scale):
        fan_in = w.shape[-1]
        w.data.copy_(torch.randn(w.shape, generator=g) * (scale / fan_in ** 0.5))

    wte = model.model.embed_tokens.weight
    rows = torch.randn(wte.shape, generator=g)
    wte.data.copy_(rows / rows.norm(dim=1, keepdim=True))
    model.lm_head.weight.data.copy_(wte.data.roll(-1, dims=0))

    for blk in model.model.layers:
        attn = getattr(blk, "self_attn", None)
        if attn is not None:
            setw(attn.q_proj.weight, 4.0)
            setw(attn.k_proj.weight, 4.0)
            setw(attn.v_proj.weight, 1.0)
            # Halved from tinymodel's 0.6: the int8-KV drift vs HF scales
            # with the attention write, and it must stay under MIN_MARGIN.
            setw(attn.o_proj.weight, 0.3 * damp)
        lin = getattr(blk, "linear_attn", None)
        if lin is not None:
            if hasattr(lin, "in_proj_qkvz"):       # qwen3_next fuses these
                setw(lin.in_proj_qkvz.weight, 1.0)  # q/k are l2-normalized anyway
                setw(lin.in_proj_ba.weight, 0.5)
            else:                                   # qwen3_5 / qwen3_5_moe: separate
                setw(lin.in_proj_qkv.weight, 1.0)
                setw(lin.in_proj_z.weight, 1.0)
                setw(lin.in_proj_b.weight, 0.5)
                setw(lin.in_proj_a.weight, 0.5)
            conv = lin.conv1d.weight                # [conv_dim, 1, K]: mostly
            conv.data.copy_(torch.randn(conv.shape, generator=g) * 0.1)
            conv.data[:, :, -1] = 1.0               # pass the current row through
            lin.A_log.data.fill_(-3.0)              # remember a few dozen tokens
            lin.dt_bias.data.fill_(0.0)
            setw(lin.out_proj.weight, 0.6 * damp)
        mlp = blk.mlp
        experts = getattr(mlp, "experts", None)
        if experts is not None:
            setw(mlp.gate.weight, 4.0)              # wide routing margins
            gu, dn = experts.gate_up_proj, experts.down_proj
            gu.data.copy_(torch.randn(gu.shape, generator=g) / H ** 0.5)
            # Stronger than tinymodel's MLP damp: the routed experts are
            # what this oracle exists to check, and their writes reach the
            # residual without passing through the int8 KV cache, so they can
            # be loud without costing routing margin.
            dn.data.copy_(torch.randn(dn.shape, generator=g)
                          * (0.6 * damp / dn.shape[-1] ** 0.5))
            shared = getattr(mlp, "shared_expert", None)
            if shared is not None:
                setw(shared.gate_proj.weight, 1.0)
                setw(shared.up_proj.weight, 1.0)
                setw(shared.down_proj.weight, 0.6 * damp)
                setw(mlp.shared_expert_gate.weight, 1.0)
        else:
            setw(mlp.gate_proj.weight, 1.0)
            setw(mlp.up_proj.weight, 1.0)
            setw(mlp.down_proj.weight, 0.25 * damp)


def router_margin(model, full_ids):
    """The smallest gap between any row's K-th and (K+1)-th router logit,
    over every MoE layer and every position of the full greedy sequence. A
    causal model's full-sequence forward reproduces each decode step's row."""
    k = model.config.num_experts_per_tok
    margins = []
    hooks = []
    for blk in model.model.layers:
        gate = getattr(blk.mlp, "gate", None)
        if gate is None:
            continue
        def hook(_m, _i, out):
            logits = out[0] if isinstance(out, tuple) else out
            top = torch.topk(logits.reshape(-1, logits.shape[-1]).float(),
                             k + 1, dim=-1).values
            margins.append(float((top[:, k - 1] - top[:, k]).min()))
        hooks.append(gate.register_forward_hook(hook))
    model(full_ids, use_cache=False)
    for h in hooks:
        h.remove()
    return min(margins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="qwen3_moe", choices=("qwen3_moe", "qwen3_next", "qwen3_5_moe"))
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    slug = {"qwen3_moe": "tiny-moe", "qwen3_next": "tiny-next", "qwen3_5_moe": "tiny-qwen35moe"}[args.family]
    src_dir = f"weights/.hf-{slug}"
    out_dir = f"weights/{slug}-hf"
    oracle = f"oracle/{slug}"

    torch.set_grad_enabled(False)
    tok, vocab = make_tokenizer()
    ids = tok(PROMPT, add_special_tokens=False, return_tensors="pt").input_ids

    # Routing is a discontinuous function of the router logits: a row whose
    # K-th and (K+1)-th logits are within f32 matmul drift can route
    # differently on the GPU than in torch, and the oracle would then diff an
    # honestly different forward pass. So seeds are tried until every row of
    # the whole greedy walk clears the boundary by a wide margin.
    # Above the int8-KV drift the engine accumulates vs HF's f32 KV by the
    # last block (~3e-3 with the damped attention writes below): a smaller
    # margin lets that drift flip a row's routing, which is a 5e-2 jump no
    # tolerance can absorb honestly.
    MIN_MARGIN = 1e-2
    for seed in range(args.seed, args.seed + 60):
        torch.manual_seed(seed)
        model = make_model(args.family, vocab, seed).eval().float()
        gen = model.generate(ids, attention_mask=torch.ones_like(ids),
                             max_new_tokens=DECODE_STEPS, do_sample=False,
                             pad_token_id=model.config.eos_token_id)
        margin = router_margin(model, gen)
        new = gen[0].tolist()[ids.shape[1]:]
        distinct = len(set(new))
        # The shifted LM head makes `next = prev - 1` the walk's default; a
        # run that never deviates from it would pass with attention and the
        # MoE both broken. Demand some steps where the blocks overrode it.
        breaks = sum(1 for a, b in zip(new, new[1:]) if b != (a - 1) % 259)
        print(f"  seed {seed}: min routing margin {margin:.2e}, "
              f"{distinct} distinct greedy ids, {breaks} cycle breaks")
        if margin >= MIN_MARGIN and distinct >= 6 and breaks >= 3:
            break
    else:
        sys.exit("no seed in range gave wide routing margins and a varied walk")

    print(f"Saving random-init {args.family} (seed {seed}) to {src_dir}/")
    model.save_pretrained(src_dir)
    tok.save_pretrained(src_dir)

    print(f"Converting with tools/convert_hf.py -> {out_dir}/")
    subprocess.run([sys.executable, "tools/convert_hf.py", "--model", src_dir,
                    "--out", out_dir, "--dtype", "f32", "--force"], check=True)

    os.makedirs(oracle, exist_ok=True)
    T = ids.shape[1]
    print(f"Prompt {PROMPT!r} -> {ids[0].tolist()}")

    with open(f"{oracle}/tokens.json", "w") as f:
        json.dump({"prompt": PROMPT, "input_ids": ids[0].tolist(),
                   "decoded": tok.decode(ids[0]), "T": T}, f, indent=2)

    n_layer = model.config.num_hidden_layers
    block_outs = [None] * n_layer
    caps = {}

    def block_hook(i):
        def hook(_m, _i, out):
            x = out[0] if isinstance(out, tuple) else out
            block_outs[i] = x.detach().float().numpy()
        return hook

    for i, blk in enumerate(model.model.layers):
        blk.register_forward_hook(block_hook(i))
    model.model.norm.register_forward_hook(
        lambda _m, _i, out: caps.__setitem__("final_norm", out.detach().float().numpy()))

    out = model(ids, output_hidden_states=True, use_cache=False)
    np.save(f"{oracle}/embeddings.npy", out.hidden_states[0][0].float().numpy())
    for i in range(n_layer):
        np.save(f"{oracle}/block_{i:02d}_out.npy", block_outs[i][0])
    np.save(f"{oracle}/final_norm.npy", caps["final_norm"][0])
    np.save(f"{oracle}/logits.npy", out.logits[0].float().numpy())

    last = out.logits[0, -1].float().numpy()
    next_id = int(last.argmax())
    with open(f"{oracle}/next_token.json", "w") as f:
        json.dump({"next_id": next_id, "decoded": tok.decode([next_id]),
                   "top5": [{"id": int(i), "logit": float(last[i]),
                             "decoded": tok.decode([int(i)])}
                            for i in last.argsort()[-5:][::-1]]}, f, indent=2)

    gen = model.generate(ids, attention_mask=torch.ones_like(ids),
                         max_new_tokens=DECODE_STEPS, do_sample=False,
                         pad_token_id=model.config.eos_token_id)
    new_ids = gen[0].tolist()[T:]
    print(f"greedy: {new_ids}")
    distinct = len(set(new_ids))
    if distinct < 6:
        sys.exit(f"greedy decode has only {distinct} distinct ids — a near-constant "
                 f"sequence makes a weak oracle. Try another --seed.")
    with open(f"{oracle}/decode_greedy.json", "w") as f:
        json.dump({"prompt": PROMPT, "prompt_ids": ids[0].tolist(),
                   "generated_ids": new_ids, "full_ids": gen[0].tolist(),
                   "full_text": tok.decode(gen[0])}, f, indent=2)

    cases = [PROMPT, "Hello world", " leading space", "tabs\tand\nnewlines",
             "unicode: café — naïve ✨"]
    with open(f"{oracle}/tokenizer_cases.json", "w", encoding="utf-8") as f:
        json.dump([{"text": c, "ids": tok(c, add_special_tokens=False).input_ids}
                   for c in cases], f, indent=2, ensure_ascii=False)

    print(f"\nOracle written to {oracle}/. Verify headlessly against "
          f"/{out_dir}?stream=1&oracle=/{oracle}")


if __name__ == "__main__":
    main()
