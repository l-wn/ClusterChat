"""
Builds a tiny RANDOM-INIT DeepSeek-V4.1 (`deepseek_v41`) checkpoint **in the
release's own storage format** and dumps an oracle for web/dev/verify.js,
computed by tools/dsv41_ref.py. Template: tools/dump_tiny_qwen4_oracle.py.

    .venv/bin/python tools/dump_tiny_dsv41_oracle.py

The tiny model keeps every structural feature of the real one (docs/deepseek-v41.md):
10 layers with compress ratios [0,0,2,2,2,1,1,1,1,1]; KV owners 2 and 5 (an
r=2 group and an r=1 group serving 5..9); index sources 2, 5, 7, 9 (3, 4, 6, 8
reuse a source's top-k); layer 5 is the candidate source that masks 7 and 9;
Engram at 1 (a window-only layer) and 4 (a consumer of owner 2); a window of 8
and index_topk 4, so the 24-token prompt runs past both; mHC with 4 streams;
16 experts top-3 with the selection bias and a shared expert. The DSpark
drafter (mtp.0-2, release naming and dtypes, own shards after head/norm as
the release has them): block 3, targets 7-9, 8 experts top-2, Markov rank 32,
noise id 258; drawn from its own generator (--mtp-seed) after the backbone,
so the backbone and its oracle files are unchanged by it.

Weights are written as the release stores them: FP8 e4m3 dense with an e8m0
scale per 32x32 block, packed e2m1 experts with an e8m0 scale per 32, fp8
Engram tables, bf16 embed/head/norms/compressor, f32 hc/sinks/bias.
Its config.json carries the release's key set (the real text_config with
tiny values) and quantization_config, so the online converter (M2) ingests it
exactly as it would the real repo.

Outputs:
    weights/.hf-tiny-dsv41/   the release-format checkpoint + tokenizer (gitignored)
    oracle/tiny-dsv41/        embeddings, block_NN_out ([T, 4*hidden] streams),
                              block_NN_pre ([T, 4] collapse mix carried to the next
                              layer), compressed_NN (owner latents after RoPE),
                              final_norm, logits, next_token, decode_greedy,
                              tokenizer_cases, engram_ids.json (hash vectors),
                              select.json (top-k sets, candidates, experts),
                              dspark.json + dspark_*.npy (dump_dspark: the
                              drafts along the greedy walk, dsv41_ref.draft)

Routing, top-k and candidate selection are discontinuities, so seeds are tried
until every boundary clears a margin (see MIN_* below).
"""

import argparse
import json
import os
import glob
import re
import subprocess
import sys

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(__file__))
from dsv41_ref import (DeepseekV41Ref, Weights, build_compressed_token_map, engram_primes,
                       quantize_fp4, quantize_fp8)
from dump_tiny_moe_oracle import DECODE_STEPS, PROMPT, make_tokenizer

SEED = 38      # the first seed (searching from 1) that clears every margin
SLUG = "tiny-dsv41"
REAL_CONFIG = "docs/dsv41-config.json"
# The engine's int8 KV and f16 hops drift scores by well under 1e-3 at this
# size; a boundary closer than these is a tie the GPU may break differently.
MIN_ROUTE = 3e-3
MIN_INDEX = 5e-3
MIN_CAND = 5e-3
# the draft's argmax over the vocab (after the Markov bias)
MIN_DRAFT = 1e-2
MTP_STAGES = 3
MARKOV_PULL = 8.0   # a walk bigram's logit bias, against the stages' head logits
MTP_SEED = 2   # the first DSpark seed (searching from 1) that clears every margin


def tiny_config(vocab, cvocab, bos, eos):
    """The release config.json with tiny values: same keys, so ingest sees
    the real key set."""
    real = json.load(open(REAL_CONFIG))
    t = dict(real["text_config"])
    NL = 10
    t.update(
        vocab_size=vocab, hidden_size=128, moe_intermediate_size=64, num_hidden_layers=NL,
        num_attention_heads=4, num_key_value_heads=1, head_dim=64, qk_rope_head_dim=16,
        q_lora_rank=64, o_lora_rank=32, o_groups=2, max_position_embeddings=4096,
        rope_scaling={"rope_type": "yarn", "factor": 4, "beta_fast": 32, "beta_slow": 1,
                      "original_max_position_embeddings": 32},
        n_routed_experts=16, n_shared_experts=1, num_experts_per_tok=3, routed_scaling_factor=1.5,
        # one ratio per layer, DSpark stages included (all 0: window only), as the release lists them
        sliding_window=8, compress_ratios=[0, 0, 2, 2, 2, 1, 1, 1, 1, 1] + [0] * MTP_STAGES,
        kv_source_layer_ids=[2, 5], index_source_layer_ids=[2, 5, 7, 9],
        # 8 index heads, not 2: an entry whose every relu'd head dot is 0
        # scores exactly 0, and ties at 0 break in an order no engine can
        # reproduce. With 2 heads a quarter of all entries tie there.
        index_n_heads=8, index_head_dim=32, index_topk=4,
        candidate_source_layer_id=5, candidate_topk_blocks=3, candidate_block_size=2,
        engram_layer_ids=[1, 4], engram_max_ngram_size=3, engram_vocab_size=1000,
        engram_n_heads=2, engram_head_dim=64, engram_pad_token_id=2,
        engram_compressed_vocab_size=cvocab,
        # DSpark: the release's 3 stages, a block of 3, its last 3 blocks as
        # targets, its own (smaller) expert count. The noise id is the
        # tokenizer's unused <|endoftext|>, as the release's is a reserved token.
        num_nextn_predict_layers=MTP_STAGES, dspark_block_size=3, dspark_noise_token_id=vocab - 1,
        dspark_target_layer_ids=[NL - 3, NL - 2, NL - 1], dspark_markov_rank=32,
        dspark_n_routed_experts=8, dspark_num_experts_per_tok=2,
    )
    primes = engram_primes(t)
    t["engram_num_embeddings"] = [sum(p for sizes in per_n for p in sizes) for per_n in primes]
    # Every reachable candidate set must hold index_topk entries, as on the
    # real model (2048 blocks x 8 >> 512): otherwise top-k falls into masked
    # -inf ties (dsv41_ref asserts this never happens).
    assert (t["candidate_topk_blocks"] - 1) * t["candidate_block_size"] + 1 >= t["index_topk"]
    cfg = {k: v for k, v in real.items() if k not in ("text_config", "vision_config")}
    cfg.update(bos_token_id=bos, eos_token_id=eos, pad_token_id=2, text_config=t)
    return cfg


def make_weights(cfg, seed):
    """f32 masters, shaped like the qwen4 oracle's: peaked attention and
    routing (wide margins), damped writes, hc mixes near their midpoints."""
    t = cfg["text_config"]
    g = torch.Generator().manual_seed(1000 + seed)
    D, NL, HC = t["hidden_size"], t["num_hidden_layers"], t["hc_mult"]
    H, HD, QR = t["num_attention_heads"], t["head_dim"], t["q_lora_rank"]
    G, OR, I, E = t["o_groups"], t["o_lora_rank"], t["moe_intermediate_size"], t["n_routed_experts"]
    IH, ID = t["index_n_heads"], t["index_head_dim"]
    damp = 1.0 / (2 * NL) ** 0.5

    def rnd(*shape, scale=1.0):
        w = torch.randn(shape, generator=g)
        return w * (scale / shape[-1] ** 0.5) if len(shape) > 1 else w * scale

    w = {}
    rows = torch.randn(t["vocab_size"], D, generator=g)
    rows = rows / rows.norm(dim=1, keepdim=True)
    e_dir = torch.randn(D, generator=g)
    rows = rows + 0.5 * e_dir / e_dir.norm()
    rows = rows / rows.norm(dim=1, keepdim=True)
    w["embed.weight"] = rows
    w["head.weight"] = rows.roll(-1, dims=0)        # the shifted-head default walk
    w["norm.weight"] = torch.ones(D)
    for L in range(NL):
        p = f"layers.{L}."
        r = t["compress_ratios"][L]
        w[p + "attn_norm.weight"] = torch.ones(D)
        w[p + "ffn_norm.weight"] = torch.ones(D)
        for site in ("attn", "ffn"):
            w[p + f"hc_{site}_fn"] = rnd((2 + HC) * HC, HC * D)
            w[p + f"hc_{site}_base"] = rnd((2 + HC) * HC, scale=0.3)
            w[p + f"hc_{site}_scale"] = torch.ones(3)
        a = p + "attn."
        w[a + "attn_sink"] = rnd(H, scale=0.5)
        w[a + "wq_a.weight"] = rnd(QR, D)
        w[a + "q_norm.weight"] = torch.ones(QR)
        w[a + "wq_b.weight"] = rnd(H * HD, QR, scale=4.0)
        w[a + "wkv.weight"] = rnd(HD, D)
        w[a + "kv_norm.weight"] = torch.ones(HD)
        w[a + "wo_a.weight"] = rnd(G * OR, H * HD // G)
        w[a + "wo_b.weight"] = rnd(D, G * OR, scale=0.3 * damp)
        if L in t["kv_source_layer_ids"]:
            c = a + "compressor."
            w[c + "wkv.weight"] = rnd(HD, D)
            if r > 1:
                w[c + "wgate.weight"] = rnd(HD, D, scale=2.0)
            w[c + "norm.weight"] = torch.ones(HD)
            w[a + "indexer.wk.weight"] = rnd(ID, HD)
            w[a + "indexer.k_norm.weight"] = torch.ones(ID)
        if L in t["index_source_layer_ids"]:
            w[a + "indexer.wq_b.weight"] = rnd(IH * ID, QR, scale=4.0)
            w[a + "indexer.weights_proj.weight"] = rnd(IH, D, scale=2.0)
        f = p + "ffn."
        # sqrt(softplus(.)) squashes logit gaps, so the router is far louder
        # than the softmax oracles' scale 4
        w[f + "gate.weight"] = rnd(E, D, scale=16.0)
        w[f + "gate.bias"] = rnd(E, scale=0.1)
        w[f + "gate.bias_vl"] = rnd(E, scale=0.1)    # vision routing; text never reads it
        for e in [f"experts.{i}." for i in range(E)] + ["shared_experts."]:
            # loud enough that a few percent of gate/up values pass the
            # swiglu_limit of 10 (h is rms-normed, so w.h ~ N(0, 5^2)): the
            # clamp is part of the model, and an oracle that never clips
            # cannot catch a kernel that forgets it
            w[f + e + "w1.weight"] = rnd(I, D, scale=5.0)
            w[f + e + "w3.weight"] = rnd(I, D, scale=5.0)
            w[f + e + "w2.weight"] = rnd(D, I, scale=1.2 * damp)
        if L in t["engram_layer_ids"]:
            n = t["engram_num_embeddings"][t["engram_layer_ids"].index(L)]
            cols = (t["engram_max_ngram_size"] - 1) * t["engram_n_heads"] * t["engram_head_dim"]
            en = p + "engram."
            w[en + "embed.weight"] = torch.randn(n, t["engram_head_dim"], generator=g)
            wkv = rnd(D * (HC + 1), cols)
            wkv[HC * D:] *= 0.6 * damp                  # the value rows: a damped write
            w[en + "wkv.weight"] = wkv
            w[en + "q_weight"] = 1 + 0.1 * torch.randn(HC, D, generator=g)
            w[en + "k_weight"] = 1 + 0.1 * torch.randn(HC, D, generator=g)
    return w


def make_mtp_weights(cfg, seed, walk):
    """The DSpark stages (mtp.*), from their own generator so the backbone's
    tensors (and every pre-DSpark oracle output) stay bit-identical. Shaped
    like the backbone's blocks, window-only. A random drafter never guesses
    the random main model, so the Markov head stands in for training: it
    holds the bigrams of three in four steps of the greedy `walk` (one rank
    direction each), and drafts follow the walk until they reach a missing
    bigram. A verify pass then sees full accepts, partial ones and rejects."""
    t = cfg["text_config"]
    g = torch.Generator().manual_seed(5000 + seed)
    D, NL, HC = t["hidden_size"], t["num_hidden_layers"], t["hc_mult"]
    H, HD, QR = t["num_attention_heads"], t["head_dim"], t["q_lora_rank"]
    G, OR, I = t["o_groups"], t["o_lora_rank"], t["moe_intermediate_size"]
    E, R, NS = t["dspark_n_routed_experts"], t["dspark_markov_rank"], t["num_nextn_predict_layers"]
    V = t["vocab_size"]
    damp = 1.0 / (2 * NL) ** 0.5

    def rnd(*shape, scale=1.0):
        x = torch.randn(shape, generator=g)
        return x * (scale / shape[-1] ** 0.5) if len(shape) > 1 else x * scale

    out = {}
    for s in range(NS):
        p = f"mtp.{s}."
        out[p + "attn_norm.weight"] = torch.ones(D)
        out[p + "ffn_norm.weight"] = torch.ones(D)
        for site in ("attn", "ffn"):
            out[p + f"hc_{site}_fn"] = rnd((2 + HC) * HC, HC * D)
            out[p + f"hc_{site}_base"] = rnd((2 + HC) * HC, scale=0.3)
            out[p + f"hc_{site}_scale"] = torch.ones(3)
        a = p + "attn."
        out[a + "attn_sink"] = rnd(H, scale=0.5)
        out[a + "wq_a.weight"] = rnd(QR, D)
        out[a + "q_norm.weight"] = torch.ones(QR)
        out[a + "wq_b.weight"] = rnd(H * HD, QR, scale=4.0)
        out[a + "wkv.weight"] = rnd(HD, D)
        out[a + "kv_norm.weight"] = torch.ones(HD)
        out[a + "wo_a.weight"] = rnd(G * OR, H * HD // G)
        out[a + "wo_b.weight"] = rnd(D, G * OR, scale=0.3 * damp)
        f = p + "ffn."
        out[f + "gate.weight"] = rnd(E, D, scale=16.0)
        out[f + "gate.bias"] = rnd(E, scale=0.1)
        out[f + "gate.bias_vl"] = rnd(E, scale=0.1)
        for e in [f"experts.{i}." for i in range(E)] + ["shared_experts."]:
            out[f + e + "w1.weight"] = rnd(I, D, scale=5.0)
            out[f + e + "w3.weight"] = rnd(I, D, scale=5.0)
            out[f + e + "w2.weight"] = rnd(D, I, scale=1.2 * damp)
        if s == 0:
            out[p + "main_proj.weight"] = rnd(D, len(t["dspark_target_layer_ids"]) * D)
            out[p + "main_norm.weight"] = 1 + 0.1 * torch.randn(D, generator=g)
        if s == NS - 1:
            out[p + "norm.weight"] = 1 + 0.1 * torch.randn(D, generator=g)
            me = 0.3 * rnd(V, R)
            mh = 0.3 * rnd(V, R)
            pairs = {a: b for k, (a, b) in enumerate(zip(walk, walk[1:])) if k % 4 != 3}
            assert len(pairs) <= R
            for k, (a, b) in enumerate(pairs.items()):
                me[a, k] += 1.0
                mh[b, k] += MARKOV_PULL
            out[p + "markov_head.embed.weight"] = me
            out[p + "markov_head.head.weight"] = mh
            out[p + "confidence_head.proj.weight"] = rnd(1, D + R, scale=0.3)
    return out


FP8_DENSE = ("main_proj.weight", "attn.wq_a.weight", "attn.wq_b.weight", "attn.wkv.weight", "attn.wo_a.weight",
             "attn.wo_b.weight", "indexer.wq_b.weight", "shared_experts.w1.weight",
             "shared_experts.w2.weight", "shared_experts.w3.weight", "engram.wkv.weight")
F32 = ("_fn", "_base", "_scale", "attn_sink", "gate.bias", "gate.bias_vl")


def shard_of(name, cfg):
    """The release's shard grouping: embed, one shard per layer (dense and every
    expert together), head + norm, one per DSpark stage, then one shard per
    Engram table. Within a shard safetensors orders by dtype (F32, BF16, E8M0,
    E4M3, I8), then by name, which puts every expert scale before every expert
    weight, in string order."""
    n = cfg["text_config"]["num_hidden_layers"]
    ns = cfg["text_config"]["num_nextn_predict_layers"]
    eng = cfg["text_config"]["engram_layer_ids"]
    m = re.match(r"layers\.(\d+)\.", name)
    if name.startswith("embed."):
        return 0
    mt = re.match(r"mtp\.(\d+)\.", name)
    if mt:
        return n + 2 + int(mt.group(1))
    if m and ".engram.embed." in name:
        return n + 2 + ns + eng.index(int(m.group(1)))
    if m:
        return 1 + int(m.group(1))
    return n + 1


def write_shards(stored, src, cfg):
    groups = {}
    for name, t in stored.items():
        groups.setdefault(shard_of(name, cfg), {})[name] = t
    total = max(groups) + 1
    weight_map = {}
    for i in range(total):
        f = f"model-{i + 1:05d}-of-{total:05d}.safetensors"
        save_file(groups.get(i, {}), f"{src}/{f}", metadata={"format": "pt"})
        weight_map.update({k: f for k in groups.get(i, {})})
    json.dump({"metadata": {}, "weight_map": dict(sorted(weight_map.items()))},
              open(f"{src}/model.safetensors.index.json", "w"), indent=2)



def stored_as(name, cfg):
    """The release's storage for a tensor name (read off its safetensors headers)."""
    if name.endswith("engram.embed.weight"):
        return "fp8rows"
    if ".experts." in name:
        return "fp4"
    if name.endswith(FP8_DENSE):
        return "fp8"
    if name.endswith(F32):
        return "f32"
    return "bf16"   # norms, embed, head, router, compressor, indexer wk / weights_proj, engram q/k


def to_release(w, cfg):
    """f32 masters -> the tensors and dtypes the release stores."""
    out = {}
    for name, x in w.items():
        kind = stored_as(name, cfg)
        scale = name[:-len("weight")] + "scale"
        if kind == "fp8rows":
            n, d = x.shape
            blocks = x.view(n, d // 32, 32)
            e = torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(1e-30) / 448.0))
            out[name] = (blocks / torch.exp2(e).unsqueeze(-1)).view(n, d).to(torch.float8_e4m3fn)
            out[scale] = (e + 127).to(torch.uint8).view(torch.float8_e8m0fnu)
        elif kind == "fp4":
            out[name], out[scale] = quantize_fp4(x)
        elif kind == "fp8":
            out[name], out[scale] = quantize_fp8(x)
        else:
            out[name] = x.float() if kind == "f32" else x.bfloat16()
    return {k: v.contiguous() for k, v in out.items()}


def dspark_walk(ref, main_hidden, full, T):
    """The drafts along the greedy walk. Step k drafts after the main model
    committed full[:T+k] and chose full[T+k]: the window rings hold the
    main_hidden rows 0..T+k-1 (fed by the committed tokens only), the block
    starts with full[T+k] at position T+k. Step 0 is the prompt's draft (right
    after prefill); steps 1.. are the decode walk. `accepted` is how many
    leading drafts a greedy verify would keep."""
    out = []
    for k in range(len(full) - T):
        P = T + k
        rec = {}
        draft, logits, conf = ref.draft(main_hidden[:P], full[P], rec)
        truth = full[P + 1:P + 1 + len(draft)]
        acc = 0
        while acc < len(truth) and draft[acc] == truth[acc]:
            acc += 1
        out.append({"pos": P, "token": full[P], "draft": draft, "logits": logits,
                    "confidence": conf, "rec": rec, "accepted": acc})
    return out


def dump_dspark(oracle, cfg, walk, main_hidden, full, T, mseed):
    """dspark.json + dspark_*.npy (S = steps, B = block size, NS = stages)."""
    t = cfg["text_config"]
    np.save(f"{oracle}/dspark_main_hidden.npy", main_hidden.numpy())         # [len(full)-1, 3*D]
    np.save(f"{oracle}/dspark_main_x.npy", walk[-1]["rec"]["main_x"].numpy())  # [len(full)-1, D]
    np.save(f"{oracle}/dspark_logits.npy", torch.stack([d["logits"] for d in walk]).numpy())      # [S, B, V]
    np.save(f"{oracle}/dspark_confidence.npy", torch.stack([d["confidence"] for d in walk]).numpy())  # [S, B]
    np.save(f"{oracle}/dspark_stages.npy",                                    # [S, NS, B, 4*D]
            torch.stack([torch.stack(d["rec"]["stages"]).flatten(2) for d in walk]).numpy())
    np.save(f"{oracle}/dspark_pre.npy",                                       # [S, NS, B, 4]
            torch.stack([torch.stack(d["rec"]["pre"]) for d in walk]).numpy())
    json.dump({
        "block_size": t["dspark_block_size"], "noise_token_id": t["dspark_noise_token_id"],
        "target_layer_ids": t["dspark_target_layer_ids"], "stages": t["num_nextn_predict_layers"],
        "markov_rank": t["dspark_markov_rank"], "n_routed_experts": t["dspark_n_routed_experts"],
        "num_experts_per_tok": t["dspark_num_experts_per_tok"], "mtp_seed": mseed,
        "full_ids": full, "T": T,
        "steps": [{"pos": d["pos"], "rows": d["pos"], "token": d["token"], "draft_ids": d["draft"],
                   "confidence": d["confidence"].tolist(), "accepted": d["accepted"],
                   "experts": d["rec"]["experts"]} for d in walk],
        "min_gaps": {"route": min(g for d in walk for g in d["rec"]["route_gaps"]),
                     "draft": min(g for d in walk for g in d["rec"]["draft_gaps"])},
    }, open(f"{oracle}/dspark.json", "w"), indent=1)
    print(f"dspark: accepted per step {[d['accepted'] for d in walk]}")


def dump_dspark_wide(bs, steps=(0, 1, 7, 19)):
    """--dspark-block N: drafts with a runtime block size other than the
    trained one (dspark_block_size is symbolic in every shape; the extra
    slots are noise ids), from the checkpoint and walk already written.
    dspark_b<N>.json + dspark_b<N>_logits.npy [len(steps), N, V]; the rest of
    the oracle is untouched."""
    src, oracle = f"weights/.hf-{SLUG}", f"oracle/{SLUG}"
    cfg = json.load(open(f"{src}/config.json"))
    walk = json.load(open(f"{oracle}/dspark.json"))
    main_hidden = torch.from_numpy(np.load(f"{oracle}/dspark_main_hidden.npy"))
    ref = DeepseekV41Ref(cfg, Weights(src))
    ref.dspark_bs = bs
    out, logits = [], []
    for k in steps:
        P = walk["steps"][k]["pos"]
        draft, lg, conf = ref.draft(main_hidden[:P], walk["full_ids"][P])
        out.append({"step": k, "pos": P, "token": walk["full_ids"][P], "draft_ids": draft,
                    "confidence": conf.tolist()})
        logits.append(lg)
    np.save(f"{oracle}/dspark_b{bs}_logits.npy", torch.stack(logits).numpy())
    json.dump({"block_size": bs, "steps": out}, open(f"{oracle}/dspark_b{bs}.json", "w"), indent=1)
    print(f"dspark block {bs}: {[d['draft_ids'] for d in out]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tries", type=int, default=200)
    ap.add_argument("--mtp-seed", type=int, default=MTP_SEED)
    ap.add_argument("--dspark-block", type=int, default=0,
                    help="only write dspark_b<N>.* (drafts at block size N) from the existing checkpoint")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    if args.dspark_block:
        dump_dspark_wide(args.dspark_block)
        return

    tok, vocab = make_tokenizer()
    token_map, cvocab = build_compressed_token_map(tok)
    ids = tok(PROMPT, add_special_tokens=False).input_ids
    cfg = tiny_config(vocab, cvocab, tok.bos_token_id, tok.eos_token_id)

    for seed in range(args.seed, args.seed + args.tries):
        stored = to_release(make_weights(cfg, seed), cfg)
        ref = DeepseekV41Ref(cfg, Weights(None, tensors=stored), token_map)
        gen = ref.greedy(ids, DECODE_STEPS)
        _, rec = ref.forward(ids + gen)
        rg, ig, cg = (min(rec[k]) for k in ("route_gaps", "index_gaps", "cand_gaps"))
        breaks = sum(1 for a, b in zip(gen, gen[1:]) if b != (a - 1) % vocab)
        print(f"  seed {seed}: route {rg:.1e} index {ig:.1e} cand {cg:.1e}, "
              f"{len(set(gen))} distinct, {breaks} cycle breaks")
        if (rg >= MIN_ROUTE and ig >= MIN_INDEX and cg >= MIN_CAND
                and len(set(gen)) >= 6 and breaks >= 3):
            break
    else:
        sys.exit("no seed gave wide margins and a varied walk")

    # The DSpark stages, seeded apart: every draft of the walk must clear the
    # routing and argmax margins, and the drafts must both match and miss
    # the greedy walk (a verify pass then accepts some and rejects some).
    full = ids + gen
    _, rec_full = ref.forward(full[:-1])
    for mseed in range(args.mtp_seed, args.mtp_seed + args.tries):
        stored_m = {**stored, **to_release(make_mtp_weights(cfg, mseed, full[len(ids) - 1:]), cfg)}
        ref = DeepseekV41Ref(cfg, Weights(None, tensors=stored_m), token_map)
        walk = dspark_walk(ref, rec_full["main_hidden"], full, len(ids))
        mrg = min(g for d in walk for g in d["rec"]["route_gaps"])
        dg = min(g for d in walk for g in d["rec"]["draft_gaps"])
        hits = sum(d["accepted"] for d in walk)
        print(f"  mtp seed {mseed}: route {mrg:.1e} draft {dg:.1e}, accepted "
              f"{[d['accepted'] for d in walk]}")
        bs = cfg["text_config"]["dspark_block_size"]
        judged = walk[:len(walk) - bs]          # the last steps run past the walk's end
        if (mrg >= MIN_ROUTE and dg >= MIN_DRAFT and hits >= len(judged) // 2
                and any(d["accepted"] == 0 for d in judged) and any(d["accepted"] == bs for d in judged)):
            break
    else:
        sys.exit("no DSpark seed gave wide margins and a mixed acceptance")
    stored = stored_m

    src = f"weights/.hf-{SLUG}"
    oracle = f"oracle/{SLUG}"
    os.makedirs(src, exist_ok=True)
    os.makedirs(oracle, exist_ok=True)
    print(f"seed {seed}, mtp seed {mseed}: writing {src}/ and {oracle}/")
    for old in glob.glob(f"{src}/model*.safetensors*"):
        os.remove(old)
    write_shards(stored, src, cfg)
    json.dump(cfg, open(f"{src}/config.json", "w"), indent=2)
    tok.save_pretrained(src)

    T = len(ids)
    logits, rec = ref.forward(ids)
    json.dump({"prompt": PROMPT, "input_ids": ids, "decoded": tok.decode(ids), "T": T},
              open(f"{oracle}/tokens.json", "w"), indent=2)
    np.save(f"{oracle}/embeddings.npy", rec["embeddings"].numpy())
    for L, (x, pre) in enumerate(zip(rec["blocks"], rec["pre"])):
        np.save(f"{oracle}/block_{L:02d}_out.npy", x.flatten(1).numpy())
        np.save(f"{oracle}/block_{L:02d}_pre.npy", pre.numpy())
    for L, kv in rec["compressed"].items():
        np.save(f"{oracle}/compressed_{L:02d}.npy", kv.numpy())
    np.save(f"{oracle}/final_norm.npy", rec["final_norm"].numpy())
    np.save(f"{oracle}/logits.npy", logits.numpy())

    t = cfg["text_config"]
    eh = ref.hash
    json.dump({"input_ids": ids, "token_map": token_map, "compressed_vocab_size": cvocab,
               "pad_token_id": t["engram_pad_token_id"], "layer_ids": t["engram_layer_ids"],
               "primes": eh.primes, "offsets": eh.offsets,
               # strings: the multipliers pass 2^53 (web/ple.js-style BigInt readers)
               "multipliers": [[str(m) for m in row] for row in eh.mult],
               "rows": rec["engram_ids"]}, open(f"{oracle}/engram_ids.json", "w"))
    cand = {L: [torch.nonzero(m[t_][:: t["candidate_block_size"]]).flatten().tolist()
                for t_ in range(T)] for L, m in rec["cand"].items()}
    json.dump({"topk": rec["topk"], "candidate_blocks": cand, "experts": rec["experts"],
               "min_gaps": {"route": rg, "index": ig, "cand": cg}},
              open(f"{oracle}/select.json", "w"))

    last = logits[-1]
    next_id = int(last.argmax())
    json.dump({"next_id": next_id, "decoded": tok.decode([next_id]),
               "top5": [{"id": int(i), "logit": float(last[i]), "decoded": tok.decode([int(i)])}
                        for i in last.argsort(descending=True)[:5]]},
              open(f"{oracle}/next_token.json", "w"), indent=2)
    json.dump({"prompt": PROMPT, "prompt_ids": ids, "generated_ids": gen, "full_ids": ids + gen,
               "full_text": tok.decode(ids + gen)}, open(f"{oracle}/decode_greedy.json", "w"), indent=2)
    print(f"greedy: {gen}")
    dump_dspark(oracle, cfg, walk, rec_full["main_hidden"], full, T, mseed)
    cases = [PROMPT, "Hello world", " leading space", "tabs\tand\nnewlines", "unicode: café — naïve ✨"]
    json.dump([{"text": c, "ids": tok(c, add_special_tokens=False).input_ids} for c in cases],
              open(f"{oracle}/tokenizer_cases.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    inf = "weights/.hf-dsv41-meta/inference"
    if os.path.exists(f"{inf}/model.py"):
        print("Cross-checking against the release's own inference/model.py", flush=True)
        subprocess.run([sys.executable, "tools/dsv41_official_check.py", src, inf, oracle], check=True)
    else:
        print(f"(skipped the inference/model.py cross-check: {inf} not downloaded)")


if __name__ == "__main__":
    main()
