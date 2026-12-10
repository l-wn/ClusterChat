"""
Builds a tiny RANDOM-INIT qwen4_exp (Qwen 4 / Flash-Next architecture)
checkpoint, converts it with tools/convert_hf.py, and dumps an oracle for
web/dev/verify.js — the same flow as tools/dump_tiny_moe_oracle.py, which is
the template for everything here.

    .venv/bin/python tools/dump_tiny_qwen4_oracle.py                 # full
    .venv/bin/python tools/dump_tiny_qwen4_oracle.py --variant qsa

Two variants, so a bit mismatch bisects to a feature instead of appearing
only with everything stacked (the config class refuses hc_count 1, so the
hyper-connection path cannot be isolated away — `qsa` keeps it minimal):

    qsa    8 layers 3:1 GDN:QSA, MoE + shared expert, hc_count 2, no PLE
    full   the same, hc_count 4 and a PLE layer (n-gram lookup) at layer 2

Outputs (full):
    weights/.hf-tiny-qwen4/    the HF source checkpoint (gitignored)
    weights/tiny-qwen4-hf/     the converted f32 checkpoint
    oracle/tiny-qwen4/         embeddings, per-block outs (hc_count*hidden
                               wide), final_norm (the mixer's collapse),
                               logits, tokens/next_token/decode_greedy,
                               tokenizer_cases, and ngram_ids.json (hash test
                               vectors for web/ple.js)

The QSA indexer's top-k block selection is a discontinuity like MoE routing,
so the seed search demands a wide margin at the selection boundary too. The
tiny indexer_budget (8 tokens = 2 blocks) forces the sparse path within the
24-token prompt, which a realistic budget would never reach in a fixture.
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch

from dump_tiny_moe_oracle import (PROMPT, DECODE_STEPS, make_tokenizer,
                                  router_margin)

SEED = 11


def make_model(variant, vocab, seed=0, gate=None, family="qwen4_exp", n_pos=4096):
    if family == "qwen4_moe":
        from transformers.models.qwen4_moe import Qwen4MoeTextConfig as TextConfig
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM as ModelCls
    else:
        from transformers.models.qwen4_exp import Qwen4ExpTextConfig as TextConfig
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM as ModelCls

    n_layer = 8
    cfg = TextConfig(
        vocab_size=vocab, hidden_size=64, num_hidden_layers=n_layer,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        intermediate_size=128, max_position_embeddings=n_pos,
        tie_word_embeddings=False, initializer_range=0.1,
        # (i+1) % 4 == 0 -> indexed, the 3:1 mix of the real checkpoint.
        layer_types=["linear_attention" if (i + 1) % 4 else "full_attention"
                     for i in range(n_layer)],
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32,
        shared_expert_intermediate_size=32, norm_topk_prob=True,
        hc_count=2 if variant == "qsa" else 4, hc_lowrank=8,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16,
        indexer_budget=8, indexer_compress_ratio=4,
        # rot_dim = 16 * 0.25 = 4; the mrope sections cover its half and
        # degenerate to 1-D for text, as on the real checkpoint.
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 0.25,
                         "mrope_interleaved": True, "mrope_section": [1, 1, 0]},
        bos_token_id=256, eos_token_id=257,
        **({"output_gate_type": gate} if gate else {}),
        **({"ple_layer_ids": [2], "ple_embed_dim": 64, "ngram_size": 3,
            "heads_per_ngram": 2, "ngram_vocab_size_base": 97,
            "make_ngram_vocab_size_divisible_by": 4, "split_ngram_parts": 2}
           if variant == "full" else {}),
    )
    model = ModelCls(cfg)
    shape_weights(model, seed)
    return model


def shape_weights(model, seed=0):
    """dump_tiny_moe_oracle.shape_weights' recipe extended to the qwen4
    modules: split GDN projections, the QSA indexer (peaked like the router,
    so block selection clears its boundary), the hyper-connection sites (mix
    near 0.5, inject gates near 1, so blocks neither vanish nor blow up the
    streams), and the PLE table."""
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
    rows = rows / rows.norm(dim=1, keepdim=True)
    # Every embedding row gets a common positive component along e_dir, and
    # the indexer projections below get a matching rank-1 term, so the
    # relu'd indexer dots are mostly positive BY CONSTRUCTION. Without this
    # most blocks score exactly 0 and torch's topk breaks the resulting ties
    # in an unreproducible order (measured: [1,0,0,0] top-3 -> [0,2,3] on
    # torch 2.15 CPU), which no engine tie rule can match. The component is
    # shared by all rows, so it shifts every logit equally and leaves the
    # greedy walk's argmax untouched.
    e_dir = torch.randn(rows.shape[1], generator=g)
    e_dir = e_dir / e_dir.norm()
    rows = rows + 0.5 * e_dir
    wte.data.copy_(rows / rows.norm(dim=1, keepdim=True))
    model.lm_head.weight.data.copy_(wte.data.roll(-1, dims=0))

    def shape_mixer(hcm, inject):
        # hc_norm stays 0 ((1+w) ~ identity). The mix sandwich at scale 1
        # keeps sigmoid gates near 0.5; the inject rows at scale 1 keep
        # 2*sigmoid(inject/hc) near 1, today's residual write.
        setw(hcm.input_mix_weight_down.weight, 1.0)
        setw(hcm.input_mix_weight_up.weight, 1.0)
        if inject:
            setw(hcm.block_inject_weight.weight, 1.0)

    for blk in model.model.layers:
        attn = getattr(blk, "self_attn", None)
        if attn is not None:
            setw(attn.q_proj.weight, 4.0)
            setw(attn.k_proj.weight, 4.0)
            setw(attn.v_proj.weight, 1.0)
            setw(attn.o_proj.weight, 0.3 * damp)
            # The matching half of the e_dir construction above: every query
            # head and the shared key get the same rank-1 u (x . e_dir) term,
            # so q.k picks up a positive (e.x)(e.y)|u|^2 component at every
            # position pair. u lives on the unrotated dims (>= rot_dim), so
            # rope cannot turn it. The key's boost is much weaker than the
            # queries': pooling averages 4 keys, halving their noise, and a
            # key too aligned with u makes every pooled key identical — the
            # scores then tie at the budget boundary instead of at zero.
            setw(attn.indexer.index_qk_proj.weight, 4.0)
            Wi = attn.indexer.index_qk_proj.weight
            D = cfg.indexer_head_dim
            u = torch.zeros(D)
            u[4:] = torch.randn(D - 4, generator=g)
            u = u / u.norm()
            boost = torch.outer(u, e_dir)
            for h in range(cfg.indexer_n_heads):
                Wi.data[h * D:(h + 1) * D] += 10.0 * boost
            Wi.data[cfg.indexer_n_heads * D:] += 3.0 * boost
        lin = getattr(blk, "linear_attn", None)
        if lin is not None:
            setw(lin.in_proj_qkv.weight, 1.0)      # q/k are l2-normalized anyway
            setw(lin.in_proj_z.weight, 1.0)
            setw(lin.in_proj_b.weight, 0.5)
            setw(lin.in_proj_a.weight, 0.5)
            conv = lin.conv1d.weight                # [conv_dim, 1, K]
            conv.data.copy_(torch.randn(conv.shape, generator=g) * 0.1)
            conv.data[:, :, -1] = 1.0               # pass the current row through
            lin.A_log.data.fill_(-3.0)              # remember a few dozen tokens
            lin.dt_bias.data.fill_(0.0)
            # Louder than the moe oracle's 0.6: the hc mix halves and norms
            # every block input, so writes this quiet never override the
            # shifted-head default walk (zero cycle breaks). GDN and MoE
            # writes don't pass through the int8 KV cache, so loud is safe
            # for the drift budget; the attention write (o_proj) stays 0.3.
            setw(lin.out_proj.weight, 1.2 * damp)
        mlp = blk.mlp
        setw(mlp.gate.weight, 4.0)                  # wide routing margins
        gu, dn = mlp.experts.gate_up_proj, mlp.experts.down_proj
        gu.data.copy_(torch.randn(gu.shape, generator=g) / H ** 0.5)
        dn.data.copy_(torch.randn(dn.shape, generator=g)
                      * (1.2 * damp / dn.shape[-1] ** 0.5))
        setw(mlp.shared_expert.gate_proj.weight, 1.0)
        setw(mlp.shared_expert.up_proj.weight, 1.0)
        setw(mlp.shared_expert.down_proj.weight, 1.2 * damp)
        setw(mlp.shared_expert_gate.weight, 1.0)
        shape_mixer(blk.attn_hyper_connection, inject=True)
        shape_mixer(blk.mlp_hyper_connection, inject=True)
        if getattr(blk, "ple", None) is not None:
            setw(blk.ple.key_proj.weight, 1.0)
            setw(blk.ple.value_proj.weight, 0.6 * damp)
            conv = blk.ple.conv1d.weight            # [hc*H, 1, K] dilated
            conv.data.copy_(torch.randn(conv.shape, generator=g) * 0.3)
            emb = blk.ple.ple_embedding.ngram_embedding.weight
            emb.data.copy_(torch.randn(emb.shape, generator=g) * 0.5)
    shape_mixer(model.model.hyper_connection_mixer, inject=False)


# The engine may compute each relu'd head dot off by this much (int8-KV
# residual drift through the layernorms and the x4 projection scale). The
# stability check below perturbs every dot by ±DELTA and demands the selected
# block SET cannot change.
DOT_DRIFT = 0.01


def indexer_margin(model, full_ids):
    """Drift-stability of the QSA block selection, over every QSA layer and
    every query position whose visible complete blocks exceed the budget.
    Returns the worst stability gap; selection is drift-stable iff it is > 0.

    A plain score-gap criterion (router_margin's shape) cannot work here:
    relu scoring gives any block whose head dots are all negative a score of
    exactly 0, so ties at 0 are structural, not seed luck — and torch's CPU
    topk breaks ties in an unreproducible order (measured on torch 2.15:
    [1,0,0,0] top-3 selects [0,2,3]), which no engine tie rule can match. So
    a valid oracle may never need a tied zero at the boundary: each dot gets
    the interval [d-DOT_DRIFT, d+DOT_DRIFT], giving per-block score bounds
    lo/hi, and with k = block_topk:

      * more than k blocks possibly positive (hi > 0): the k-th best lo among
        them must exceed the (k+1)-th best hi — the boundary is decided
        strictly inside the possibly-positive set, zeros rank below it;
      * exactly k possibly positive: each needs lo > 0, so all are selected
        on both sides and no zero is needed to fill the budget;
      * fewer than k possibly positive: the budget must be filled from tied
        zeros, whose order is unreproducible — unconditionally rejected
        (gap -inf; the e_dir construction in shape_weights exists to make
        this case rare).

    The scores are internal to Qwen4ExpTextQSAIndexer.forward, so this
    replicates its scoring (pool -> k_layernorm -> rope at the block start;
    q_layernorm -> rope; sum of relu(q.k)/sqrt(D)) from a forward hook's
    inputs, using the module's own submodules. Causal text-only, so visible
    positions at query q are 0..q."""
    import math
    if getattr(model.config, "model_type", "").startswith("qwen4_moe"):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb
    else:
        from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb

    gaps = []
    hooks = []

    def hook(mod, args, kwargs, _out):
        hidden_states = args[0] if args else kwargs["hidden_states"]
        position_embeddings = args[1] if len(args) > 1 else kwargs["position_embeddings"]
        full_cos, full_sin = position_embeddings
        bsz, T, _ = hidden_states.shape
        shape = (bsz, T, -1, mod.index_head_dim)
        qk = mod.index_qk_proj(hidden_states)
        q, token_k = torch.split(
            qk, [mod.index_n_heads * mod.index_head_dim,
                 mod.index_kv_heads * mod.index_head_dim], dim=-1)
        q, raw = q.reshape(*shape), token_k.reshape(*shape).squeeze(2)
        q = mod.q_layernorm(q)
        q = apply_rotary_pos_emb(q, cos=full_cos[:, -T:], sin=full_sin[:, -T:],
                                 unsqueeze_dim=2)
        R = mod.compress_ratio
        rsq = math.sqrt(mod.index_head_dim)
        block_topk = getattr(mod, "block_topk", mod.token_budget // R)
        for b in range(bsz):
            for t in range(T):
                nblk = (t + 1) // R
                k = block_topk
                if nblk <= k:
                    continue
                grp = raw[b, :nblk * R].view(nblk, R, -1)
                pooled = mod.k_layernorm(grp.float().mean(dim=1).to(raw.dtype))
                starts = torch.arange(0, nblk * R, R)
                keys = apply_rotary_pos_emb(
                    pooled.unsqueeze(1), cos=full_cos[b].index_select(0, starts),
                    sin=full_sin[b].index_select(0, starts)).squeeze(1)
                d = torch.matmul(q[b, t].float(), keys.float().T)   # [heads, nblk]
                lo = torch.relu(d - DOT_DRIFT).sum(dim=0) / rsq
                hi = torch.relu(d + DOT_DRIFT).sum(dim=0) / rsq
                pos = hi > 0
                npos = int(pos.sum())
                if npos > k:
                    lp = lo[pos].sort(descending=True).values
                    hp = hi[pos].sort(descending=True).values
                    gaps.append(float(lp[k - 1] - hp[k]))
                elif npos == k:
                    gaps.append(float(lo[pos].min()))
                else:
                    gaps.append(float("-inf"))

    for blk in model.model.layers:
        attn = getattr(blk, "self_attn", None)
        if attn is not None:
            hooks.append(attn.indexer.register_forward_hook(hook, with_kwargs=True))
    model(full_ids, use_cache=False)
    for h in hooks:
        h.remove()
    return min(gaps) if gaps else float("inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full", choices=("qsa", "full"))
    ap.add_argument("--family", default="qwen4_exp", choices=("qwen4_exp", "qwen4_moe"))
    # The published Flash-Next / Qwen4-35B-A3B gates its DeltaNet output norm with
    # a sigmoid (output_gate_type), where the family's default is its hidden_act, silu.
    ap.add_argument("--gate", default=None, choices=("silu", "sigmoid"))
    ap.add_argument("--n-pos", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    base = "tiny-qwen4-moe" if args.family == "qwen4_moe" else (
        "tiny-qwen4" if args.variant == "full" else "tiny-qwen4-qsa")
    slug = base + ("-qsa" if args.family == "qwen4_moe" and args.variant == "qsa" else "") + (
        "-sig" if args.gate == "sigmoid" and args.family != "qwen4_moe" else "")
    src_dir = f"weights/.hf-{slug}"
    out_dir = f"weights/{slug}-hf"
    oracle = f"oracle/{slug}"

    torch.set_grad_enabled(False)
    tok, vocab = make_tokenizer()
    ids = tok(PROMPT, add_special_tokens=False, return_tensors="pt").input_ids

    # Routing AND block selection are discontinuous: a boundary within f32
    # (or int8-KV) drift of a tie can resolve differently on the GPU, and the
    # oracle would diff an honestly different forward pass. Seeds are tried
    # until both clear their boundaries, with the same varied-walk criteria
    # as the MoE oracle. The routing threshold is half the MoE oracle's 1e-2:
    # only 2 of 8 layers here are int8-KV attention and their writes are
    # damped 0.3, so the residual drift at any router is well under 1e-3.
    MIN_MARGIN = 5e-3
    for seed in range(args.seed, args.seed + 120):
        torch.manual_seed(seed)
        model = make_model(args.variant, vocab, seed, args.gate, args.family, args.n_pos).eval().float()
        gen = model.generate(ids, attention_mask=torch.ones_like(ids),
                             max_new_tokens=DECODE_STEPS, do_sample=False,
                             pad_token_id=model.config.eos_token_id)
        margin = router_margin(model, gen)
        sel_margin = indexer_margin(model, gen)
        new = gen[0].tolist()[ids.shape[1]:]
        distinct = len(set(new))
        breaks = sum(1 for a, b in zip(new, new[1:]) if b != (a - 1) % 259)
        print(f"  seed {seed}: routing margin {margin:.2e}, selection stability "
              f"{sel_margin:.2e}, {distinct} distinct ids, {breaks} cycle breaks")
        # Selection needs only > 0: DOT_DRIFT is already folded into the
        # stability gap, where router_margin's raw gap is not.
        if (margin >= MIN_MARGIN and sel_margin > 0
                and distinct >= 6 and breaks >= 3):
            break
    else:
        sys.exit("no seed in range gave wide margins and a varied walk")

    print(f"Saving random-init {args.family} ({args.variant}, seed {seed}) to {src_dir}/")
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
    # There is no model.norm: the top-level mixer's collapse is the pre-head
    # row, dumped under the name verify.js already reads.
    model.model.hyper_connection_mixer.register_forward_hook(
        lambda _m, _i, out: caps.__setitem__("final_norm", out.detach().float().numpy()))
    # The gathered embedding, before the hc stream replication.
    model.model.embed_tokens.register_forward_hook(
        lambda _m, _i, out: caps.__setitem__("embeddings", out.detach().float().numpy()))
    # The PLE layer's n-gram row ids: the nn.Embedding's input inside
    # Qwen4ExpTextNGramEmbedding.forward — hash test vectors for web/ple.js.
    for blk in model.model.layers:
        if getattr(blk, "ple", None) is not None:
            blk.ple.ple_embedding.ngram_embedding.register_forward_hook(
                lambda _m, i, _o: caps.__setitem__("ngram_ids", i[0].detach().numpy()))

    out = model(ids, use_cache=False)
    np.save(f"{oracle}/embeddings.npy", caps["embeddings"][0])
    for i in range(n_layer):
        np.save(f"{oracle}/block_{i:02d}_out.npy", block_outs[i][0])
    np.save(f"{oracle}/final_norm.npy", caps["final_norm"][0])
    np.save(f"{oracle}/logits.npy", out.logits[0].float().numpy())

    if "ngram_ids" in caps:
        ple = next(b.ple for b in model.model.layers if getattr(b, "ple", None))
        emb = ple.ple_embedding
        with open(f"{oracle}/ngram_ids.json", "w") as f:
            json.dump({"input_ids": ids[0].tolist(),
                       "eos_token_id": int(emb.eos_token_id),
                       # Strings: the multipliers exceed 2^53 and a JSON
                       # reader's doubles would round them (web/ple.js reads
                       # them into BigInt).
                       "multipliers": [str(int(v)) for v in emb.layer_multipliers],
                       "head_offsets": [int(v) for v in emb.ngram_heads_offsets],
                       "head_vocab_sizes": [int(v) for v in emb.ngram_heads_vocab_sizes],
                       "rows": caps["ngram_ids"][0].tolist()}, f, indent=2)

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
