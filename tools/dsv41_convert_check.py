"""
Checks a DeepSeek V4.1 checkpoint converted by the JS converter (web/hf/,
written with tools/hf-convert.mjs) against the release-format source, with
nothing shared with the JS code but the file format:

    node tools/hf-convert.mjs --model weights/.hf-tiny-dsv41 --dtype q8 --out /tmp/t
    .venv/bin/python tools/dsv41_convert_check.py weights/.hf-tiny-dsv41 /tmp/t

The expected bytes are built here independently: every source tensor is
dequantized by tools/dsv41_ref.py (FP8 by its 32x32 e8m0 blocks, bf16
widened), then
  - an f32 entry must equal it exactly;
  - a q8 entry must equal tools/convert_hf.py quantize_q8 of it, byte for byte;
  - an mxfp4 expert slice must be the source's packed nibbles and scales
    unchanged (and dequantize to what dsv41_ref.dequant_fp4 gives);
  - the Engram tables' recorded shard positions must hold exactly those
    tensors' bytes, and the hash parameters must equal dsv41_ref's;
  - with a DSpark draft head (dspark_block_size > 0), mtp.bin holds every
    stage's dense tensors (as `mtp.<s>.<name>`) by the same rules, each
    stage's routed experts are mtp.<s>.experts.bin, and manifest.mtp states
    the config.
The name table below is this file's own reading of the release layout.
"""

import json
import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from convert_hf import quantize_q8
from dsv41_ref import Weights, dequant_fp4, engram_multipliers, engram_primes


def block_names(t, L, p=None):
    """Manifest name -> release tensor name for block L (or under prefix p)."""
    p = p or f"layers.{L}."
    out = {"attn_norm": "attn_norm.weight", "ffn_norm": "ffn_norm.weight",
           "hc_attn_fn": "hc_attn_fn", "hc_attn_base": "hc_attn_base", "hc_attn_scale": "hc_attn_scale",
           "hc_ffn_fn": "hc_ffn_fn", "hc_ffn_base": "hc_ffn_base", "hc_ffn_scale": "hc_ffn_scale",
           "wq_a": "attn.wq_a.weight", "q_norm": "attn.q_norm.weight", "wq_b": "attn.wq_b.weight",
           "wkv": "attn.wkv.weight", "kv_norm": "attn.kv_norm.weight", "wo_a": "attn.wo_a.weight",
           "wo_b": "attn.wo_b.weight", "attn_sink": "attn.attn_sink",
           "router": "ffn.gate.weight", "router_bias": "ffn.gate.bias",
           "shared_gate": "ffn.shared_experts.w1.weight", "shared_up": "ffn.shared_experts.w3.weight",
           "shared_down": "ffn.shared_experts.w2.weight"}
    if L in t["kv_source_layer_ids"]:
        out.update(comp_wkv="attn.compressor.wkv.weight", comp_norm="attn.compressor.norm.weight",
                   idx_wk="attn.indexer.wk.weight", idx_k_norm="attn.indexer.k_norm.weight")
        if t["compress_ratios"][L] > 1:
            out["comp_wgate"] = "attn.compressor.wgate.weight"
    if L in t["index_source_layer_ids"]:
        out.update(idx_wq_b="attn.indexer.wq_b.weight", idx_weights="attn.indexer.weights_proj.weight")
    if L in t["engram_layer_ids"]:
        out.update(engram_wkv="engram.wkv.weight", engram_q="engram.q_weight", engram_k="engram.k_weight")
    return {k: p + v for k, v in out.items()}


def stage_names(t, s, stages):
    """Manifest name -> release tensor name for DSpark stage s (mtp.bin)."""
    p = f"mtp.{s}."
    out = block_names(t, t["num_hidden_layers"] + s, p)   # a window-only layer: no compressor/indexer/Engram
    if s == 0:
        out.update(main_proj=p + "main_proj.weight", main_norm=p + "main_norm.weight")
    if s == stages - 1:
        out.update(norm=p + "norm.weight", markov_embed=p + "markov_head.embed.weight",
                   markov_head=p + "markov_head.head.weight", confidence=p + "confidence_head.proj.weight")
    return {p + k: v for k, v in out.items()}


# Kept f32 in a q8 build although 2-D.
F32_2D = {"hc_attn_fn", "hc_ffn_fn", "comp_wkv", "comp_wgate", "idx_wk", "idx_weights", "router",
          "engram_q", "engram_k", "confidence"}


def expected_dtype(name, shape, dtype):
    name = name.split(".")[-1]   # mtp.<s>.<name>
    if dtype == "f32" or len(shape) < 2 or name in F32_2D:
        return "f32"
    return "q8"


def raw_bytes(ckpt, index, name):
    """A tensor's bytes straight from its shard, and its header entry."""
    f = os.path.join(ckpt, index[name])
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        head = json.loads(fh.read(n))
        a, b = head[name]["data_offsets"]
        fh.seek(8 + n + a)
        return fh.read(b - a), 8 + n + a, index[name]


def main():
    ckpt, out = sys.argv[1:3]
    man = json.load(open(os.path.join(out, "manifest.json")))
    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    t = cfg["text_config"]
    index = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    W = Weights(ckpt)
    dtype = man["dtype"]
    fails = checked = 0

    def fail(msg):
        nonlocal fails
        fails += 1
        print(f"  FAIL  {msg}")

    def check_file(fname, names):
        nonlocal checked
        data = open(os.path.join(out, fname), "rb").read()
        entries = man["files"][fname]
        if sorted(e["name"] for e in entries) != sorted(names):   # the order is the converter's
            fail(f"{fname}: tensors {sorted(e['name'] for e in entries)} != {sorted(names)}")
            return
        for e in entries:
            want = W(names[e["name"]]).float().numpy()
            if list(want.shape) != e["shape"]:
                fail(f"{fname} {e['name']}: shape {e['shape']} != {list(want.shape)}")
                continue
            exp = expected_dtype(e["name"], want.shape, dtype)
            if e["dtype"] != exp:
                fail(f"{fname} {e['name']}: stored {e['dtype']}, expected {exp}")
                continue
            got = data[e["offset"]:e["offset"] + e["size"]]
            if exp == "f32":
                ok = got == want.astype(np.float32).tobytes()
            else:
                q, s = quantize_q8(want)
                ok = got == q.tobytes() and \
                    data[e["scales_offset"]:e["scales_offset"] + e["scales_size"]] == s.tobytes()
            checked += 1
            if not ok:
                fail(f"{fname} {e['name']} ({exp}) differs")

    def check_experts(name, prefix, count):
        nonlocal checked
        ex = man["experts"][name]
        data = open(os.path.join(out, ex["file"]), "rb").read()
        if ex["experts"] != count or len(data) != ex["experts"] * ex["record_bytes"] or ex["record_bytes"] % 4096:
            fail(f"{ex['file']}: {len(data)} bytes for {ex['experts']} records of {ex['record_bytes']} (want {count})")
            return
        for e in range(count):
            rec = data[e * ex["record_bytes"]:(e + 1) * ex["record_bytes"]]
            end = 0
            for sl, m in zip(ex["slices"], ("w1", "w3", "w2")):
                key = f"{prefix}ffn.experts.{e}.{m}"
                w, s = W.raw(key + ".weight"), W.raw(key + ".scale")
                got_w = rec[sl["offset"]:sl["offset"] + sl["size"]]
                got_s = rec[sl["scales_offset"]:sl["scales_offset"] + sl["scales_size"]]
                end = max(end, sl["scales_offset"] + sl["scales_size"])
                ok = (sl["dtype"] == "mxfp4" and got_w == w.numpy().tobytes() and
                      got_s == s.view(torch.uint8).numpy().tobytes())
                if ok:   # and the bytes mean the same weights
                    gw = torch.frombuffer(bytearray(got_w), dtype=torch.int8).view(w.shape)
                    gs = torch.frombuffer(bytearray(got_s), dtype=torch.uint8).view(s.shape).view(torch.float8_e8m0fnu)
                    ok = torch.equal(dequant_fp4(gw, gs), W(key + ".weight"))
                checked += 1
                if not ok:
                    fail(f"{ex['file']} expert {e} {sl['name']} differs")
            if any(rec[end:]):
                fail(f"{ex['file']} expert {e}: record padding is not zero")

    check_file("client.bin", {"wte": "embed.weight", "norm": "norm.weight"})
    check_file("lm_head.bin", {"lm_head": "head.weight"})
    for L in range(t["num_hidden_layers"]):
        check_file(f"block_{L:02d}.bin", block_names(t, L))
        check_experts(f"block_{L:02d}", f"layers.{L}.", t["n_routed_experts"])

    # The DSpark draft head (absent when the config has none).
    stages = t.get("num_nextn_predict_layers", 0) if t.get("dspark_block_size") else 0
    if not stages:
        if "mtp" in man or "mtp.bin" in man["files"]:
            fail("manifest describes a draft head the config does not enable")
    elif "mtp" not in man:
        fail("the config enables DSpark but the manifest has no mtp section")
    else:
        names = {}
        for s in range(stages):
            names.update(stage_names(t, s, stages))
        check_file("mtp.bin", names)
        n_exp = t.get("dspark_n_routed_experts") or t["n_routed_experts"]
        for s in range(stages):
            check_experts(f"mtp.{s}", f"mtp.{s}.", n_exp)
        want = {"stages": stages, "block_size": t["dspark_block_size"],
                "noise_token_id": t["dspark_noise_token_id"], "target_layers": t["dspark_target_layer_ids"],
                "markov_rank": t["dspark_markov_rank"], "n_routed_experts": n_exp,
                "top_k": t.get("dspark_num_experts_per_tok") or t["num_experts_per_tok"],
                "window": t["sliding_window"], "prefix": [f"mtp.{s}." for s in range(stages)],
                "experts": [f"mtp.{s}" for s in range(stages)]}
        got = man["mtp"]
        if got.get("file") != "mtp.bin" or got.get("draft_vocab") != t["vocab_size"] or got.get("dspark") != want:
            fail(f"manifest.mtp {got} != file mtp.bin, draft_vocab {t['vocab_size']}, dspark {want}")
        checked += 1

    eng = man["engram"]
    if eng["primes"] != engram_primes(t):
        fail("engram primes")
    if eng["multipliers"] != [[str(x) for x in r] for r in engram_multipliers(t)]:
        fail("engram multipliers")
    for tab in eng["tables"]:
        for part, suffix in (("weight", "embed.weight"), ("scale", "embed.scale")):
            data, at, path = raw_bytes(ckpt, index, f"layers.{tab['layer']}.engram.{suffix}")
            loc = tab[part]
            if (loc["path"], loc["at"], loc["bytes"]) != (path, at, len(data)):
                fail(f"engram layer {tab['layer']} {part}: at {loc} but the shard has it at {(path, at, len(data))}")
        checked += 1
    print(f"{'FAILED' if fails else 'all match'}: {checked} tensors checked ({dtype}), {fails} differ")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
