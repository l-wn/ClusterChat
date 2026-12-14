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
16 experts top-3 with the selection bias and a shared expert.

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
                              select.json (top-k sets, candidates, experts)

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
        sliding_window=8, compress_ratios=[0, 0, 2, 2, 2, 1, 1, 1, 1, 1],
        kv_source_layer_ids=[2, 5], index_source_layer_ids=[2, 5, 7, 9],
        # 8 index heads, not 2: an entry whose every relu'd head dot is 0
        # scores exactly 0, and ties at 0 break in an order no engine can
        # reproduce. With 2 heads a quarter of all entries tie there.
        index_n_heads=8, index_head_dim=32, index_topk=4,
        candidate_source_layer_id=5, candidate_topk_blocks=3, candidate_block_size=2,
        engram_layer_ids=[1, 4], engram_max_ngram_size=3, engram_vocab_size=1000,
        engram_n_heads=2, engram_head_dim=64, engram_pad_token_id=2,
        engram_compressed_vocab_size=cvocab,
        num_nextn_predict_layers=0, dspark_block_size=0, dspark_target_layer_ids=[],
        dspark_n_routed_experts=0, dspark_num_experts_per_tok=0,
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


FP8_DENSE = ("attn.wq_a.weight", "attn.wq_b.weight", "attn.wkv.weight", "attn.wo_a.weight",
             "attn.wo_b.weight", "indexer.wq_b.weight", "shared_experts.w1.weight",
             "shared_experts.w2.weight", "shared_experts.w3.weight", "engram.wkv.weight")
F32 = ("_fn", "_base", "_scale", "attn_sink", "gate.bias", "gate.bias_vl")


def shard_of(name, cfg):
    """The release's shard grouping: embed, one shard per layer (dense and every
    expert together), head + norm, then one shard per Engram table. Within a
    shard safetensors orders by dtype (F32, BF16, E8M0, E4M3, I8), then by name,
    which puts every expert scale before every expert weight, in string order."""
    n = cfg["text_config"]["num_hidden_layers"]
    eng = cfg["text_config"]["engram_layer_ids"]
    m = re.match(r"layers\.(\d+)\.", name)
    if name.startswith("embed."):
        return 0
    if m and ".engram.embed." in name:
        return n + 2 + eng.index(int(m.group(1)))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tries", type=int, default=200)
    args = ap.parse_args()
    torch.set_grad_enabled(False)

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

    src = f"weights/.hf-{SLUG}"
    oracle = f"oracle/{SLUG}"
    os.makedirs(src, exist_ok=True)
    os.makedirs(oracle, exist_ok=True)
    print(f"seed {seed}: writing {src}/ and {oracle}/")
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
