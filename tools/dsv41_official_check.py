"""
Runs the release's own inference/model.py (DeepSeek-V4.1-Flash-1214) on CPU
over a release-format checkpoint, and diffs it against an oracle dumped from
tools/dsv41_ref.py. This is the check that the port is the model: same
weights, independent orchestration (the release's SharedAttentionRuntime,
Compressor/Indexer state, ring buffers, real incremental decode).

    .venv/bin/python tools/dsv41_official_check.py weights/.hf-tiny-dsv41 \
        weights/.hf-dsv41-meta/inference oracle/tiny-dsv41

kernel.py's tilelang kernels are replaced by torch with the reference's
numerics policy (f32 activations, no activation fake-quant): act_quant /
fp4_act_quant are identities, fp8_gemm / fp4_gemm dequantize the weight and
matmul, sparse_attn gathers by index with the sink in the denominator, and
hc_split_sinkhorn is dsv41_ref's. The Engram row lookup is patched to stay
f32 (the release casts the rows to bf16). Everything else is model.py as
shipped. Its vision imports and sympy are stubbed (text only; no sympy here).
With a DSpark config it also runs forward_spec along the oracle's walk
(dspark_check: how it is called is documented there).
"""

import importlib.util
import json
import math
import os
import re
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from dsv41_ref import dequant_fp4, dequant_fp8, hc_split_sinkhorn, isprime


def stub_kernels():
    k = types.ModuleType("kernel")

    def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
        return x if inplace else (x, None)

    def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=None):
        return x if inplace else (x, None)

    def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
        return a.float() @ dequant_fp8(b, b_s).T

    def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
        return a.float() @ dequant_fp4(b.view(torch.int8), b_s).T

    def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
        """q [b,m,h,d], kv [b,n,d], topk_idxs [b,m,k] (-1 = none) -> [b,m,h,d]."""
        b, m, h, d = q.shape
        idx = topk_idxs.long()
        valid = idx >= 0
        g = torch.gather(kv.unsqueeze(1).expand(b, m, -1, d), 2,
                         idx.clamp_min(0).unsqueeze(-1).expand(b, m, idx.shape[-1], d))
        s = torch.einsum("bmhd,bmkd->bmhk", q.float(), g.float()) * softmax_scale
        s = s.masked_fill(~valid.unsqueeze(2), -math.inf)
        mx = s.amax(-1, keepdim=True)
        e = (s - mx).exp()
        den = e.sum(-1, keepdim=True) + (attn_sink.view(1, 1, h, 1) - mx).exp()
        return torch.einsum("bmhk,bmkd->bmhd", e / den, g.float())

    def hc_split(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
        return hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps)

    k.act_quant, k.fp4_act_quant, k.fp8_gemm, k.fp4_gemm = act_quant, fp4_act_quant, fp8_gemm, fp4_gemm
    k.sparse_attn, k.hc_split_sinkhorn = sparse_attn, hc_split
    sys.modules["kernel"] = k

    ip = types.ModuleType("image_processor")
    ip.IMAGE, ip.IMAGE_END, ip.IMAGE_NEW_LINE, ip.IMAGE_START = 0, 1, 2, 3
    sys.modules["image_processor"] = ip
    vis = types.ModuleType("vision")
    vis.Aligner = vis.ViT = None
    sys.modules["vision"] = vis
    sp = types.ModuleType("sympy")
    sp.isprime = isprime
    sys.modules["sympy"] = sp


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def model_args(ModelArgs, t, max_seq_len):
    rs = t["rope_scaling"]
    return ModelArgs(
        max_batch_size=1, max_seq_len=max_seq_len, dtype="fp8", expert_dtype="fp4",
        vocab_size=t["vocab_size"], dim=t["hidden_size"], moe_inter_dim=t["moe_intermediate_size"],
        n_layers=t["num_hidden_layers"], n_mtp_layers=t["num_nextn_predict_layers"],
        n_heads=t["num_attention_heads"], n_routed_experts=t["n_routed_experts"],
        n_shared_experts=t["n_shared_experts"], n_activated_experts=t["num_experts_per_tok"],
        score_func=t["scoring_func"], norm_topk_prob=t["norm_topk_prob"],
        route_scale=t["routed_scaling_factor"], swiglu_limit=t["swiglu_limit"],
        q_lora_rank=t["q_lora_rank"], head_dim=t["head_dim"], rope_head_dim=t["qk_rope_head_dim"],
        norm_eps=t["rms_norm_eps"], o_groups=t["o_groups"], o_lora_rank=t["o_lora_rank"],
        window_size=t["sliding_window"], compress_ratios=tuple(t["compress_ratios"]),
        kv_source_layers=tuple(t["kv_source_layer_ids"]),
        index_source_layers=tuple(t["index_source_layer_ids"]),
        compress_rope_theta=t["compress_rope_theta"],
        original_seq_len=rs["original_max_position_embeddings"], rope_theta=t["rope_theta"],
        rope_factor=rs["factor"], beta_fast=rs["beta_fast"], beta_slow=rs["beta_slow"],
        index_n_heads=t["index_n_heads"], index_head_dim=t["index_head_dim"], index_topk=t["index_topk"],
        candidate_source_layer=t["candidate_source_layer_id"],
        candidate_topk_blocks=t["candidate_topk_blocks"], candidate_block_size=t["candidate_block_size"],
        hc_mult=t["hc_mult"], hc_sinkhorn_iters=t["hc_sinkhorn_iters"], hc_eps=t["hc_eps"],
        engram_layer_ids=tuple(t["engram_layer_ids"]),
        engram_num_embeddings=tuple(t["engram_num_embeddings"]),
        engram_max_ngram_size=t["engram_max_ngram_size"], engram_vocab_size=t["engram_vocab_size"],
        engram_n_heads=t["engram_n_heads"], engram_head_dim=t["engram_head_dim"],
        engram_pad_id=t["engram_pad_token_id"],
        engram_compressed_vocab_size=t["engram_compressed_vocab_size"],
        vision_n_layers=0, dspark_block_size=t["dspark_block_size"],
        dspark_noise_token_id=t["dspark_noise_token_id"],
        dspark_target_layer_ids=tuple(t["dspark_target_layer_ids"]),
        dspark_markov_rank=t["dspark_markov_rank"], dspark_n_routed_experts=t["dspark_n_routed_experts"],
        dspark_n_activated_experts=t["dspark_num_experts_per_tok"],
        temperature=0.0,      # greedy: forward_spec picks its drafts by argmax
    )


def main():
    ckpt, inference, oracle = sys.argv[1:4]
    torch.set_grad_enabled(False)
    stub_kernels()
    load("engram", os.path.join(inference, "engram.py"))
    m = load("model", os.path.join(inference, "model.py"))

    def engram_lookup_f32(self, indices):
        values = F.embedding(indices, self.weight).float()
        scales = F.embedding(indices, self.scale.view(torch.uint8)).float()
        values = values.unflatten(-1, (-1, self.block_size)) * torch.exp2(scales - 127).unsqueeze(-1)
        return values.flatten(-2)
    m.ParallelEngramEmbedding.forward = engram_lookup_f32

    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    t = cfg["text_config"]
    tok = AutoTokenizer.from_pretrained(ckpt)
    greedy = json.load(open(os.path.join(oracle, "decode_greedy.json")))
    prompt, gen = greedy["prompt_ids"], greedy["generated_ids"]
    full = prompt + gen

    model = m.Transformer(model_args(m.ModelArgs, t, len(full) + 8), tok)
    index = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    sd = {}
    for f in sorted(set(index.values())):
        sd.update(load_file(os.path.join(ckpt, f)))
    for name in list(sd):      # what convert.py does for this stack
        if name.endswith("gate.bias_vl"):
            del sd[name]
        elif name.endswith("wo_a.weight"):
            sd[name] = dequant_fp8(sd[name], sd.pop(name[:-len("weight")] + "scale"))
        elif ".experts." in name and sd[name].dtype == torch.int8:
            sd[name] = sd[name].view(torch.float4_e2m1fn_x2)
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    # the stages' embed/head are the model's own modules, loaded under their top-level names
    missing = [k for k in missing if not k.endswith(("cache", "state", "freqs_cis"))
               and not re.fullmatch(r"mtp\.\d+\.(embed|head)\.weight", k)]
    assert not missing and not unexpected, (missing, unexpected)
    for mod in model.modules():      # assign=True replaced the params `linear()` reads scales from
        if isinstance(mod, m.Linear) and mod.scale is not None:
            mod.weight.scale = mod.scale
    for prm in model.parameters():
        if prm.dtype == torch.bfloat16:
            prm.data = prm.data.float()

    outs = {}
    for i, layer in enumerate(model.layers):
        layer.register_forward_hook(lambda _m, _i, o, i=i: outs.__setitem__(i, (o[0][0].clone(), o[1][0].clone())))

    fails = 0
    def check(name, got, want, tol):
        nonlocal fails
        err = float((got - want).abs().max() / (want.abs().max() + 1e-30))
        good = err < tol
        fails += not good
        print(f"  {'ok  ' if good else 'FAIL'}  {name}: max rel err {err:.2e}")

    T = len(prompt)
    _, logits, main_hidden = model(torch.tensor([prompt]), 0)
    hiddens = [main_hidden]
    for L in range(t["num_hidden_layers"]):
        x, pre = outs[L]
        check(f"prefill block {L:02d}", x.flatten(1), torch.from_numpy(np.load(f"{oracle}/block_{L:02d}_out.npy")), 1e-4)
        check(f"prefill block {L:02d} pre", pre, torch.from_numpy(np.load(f"{oracle}/block_{L:02d}_pre.npy")), 1e-4)
    want = torch.from_numpy(np.load(f"{oracle}/logits.npy"))
    check("prefill logits (last row)", logits[0], want[-1], 1e-4)

    # Real incremental decode: one token per step from the release's caches,
    # against the oracle's greedy walk (which re-prefills every prefix).
    agree = 0
    step_logits = [logits[0]]
    for i, tid in enumerate(gen[:-1]):
        _, logits, main_hidden = model(torch.tensor([[tid]]), T + i)
        step_logits.append(logits[0])
        hiddens.append(main_hidden)
    for i, lg in enumerate(step_logits):
        agree += int(lg.argmax()) == gen[i]
    print(f"  {'ok  ' if agree == len(gen) else 'FAIL'}  incremental decode argmax == oracle greedy: {agree}/{len(gen)}")
    fails += agree != len(gen)

    sys.path.insert(0, os.path.dirname(__file__))
    from dsv41_ref import DeepseekV41Ref, Weights
    ref = DeepseekV41Ref(cfg, Weights(ckpt), _token_map(tok))
    full_logits, _ = ref.forward(full[:-1])
    check("decode logits, every step vs re-prefill", torch.stack(step_logits), full_logits[T - 1:], 1e-4)
    if t["dspark_block_size"]:
        fails += dspark_check(model, torch.cat(hiddens, 1), full, T, oracle)
    print(f"{'FAILED' if fails else 'all agree'}")
    sys.exit(1 if fails else 0)


def dspark_check(model, main_hidden, full, T, oracle):
    """The release's forward_spec against the oracle's DSpark walk
    (dspark.json / dspark_*.npy, from dsv41_ref.draft).

    The release ships no speculative loop (generate.py never calls
    forward_spec); its `__main__` shows the intended calls, mirrored here:
      * forward_spec(ids, main_hidden[:, :P], 0) after prefill only seeds each
        stage's window KV from main_x of rows 0..P-1 and returns None;
      * after the main model's step at position i (one row, main_hidden of
        row i, sampled output_ids = the token at i+1),
        forward_spec(output_ids, main_hidden_i, i) writes row i into the rings
        and drafts the block [output_ids, noise...] at positions i+1...
    The oracle's step k drafts after rows 0..T+k-1 with full[T+k] as the
    block's first token, i.e. the call at i = T+k-1. Step 0 (the prompt's own
    draft, which generate-style use would skip) is reached by seeding T-1
    rows and calling at i = T-1; the walk (steps 1..) by the plain flow:
    seed all T prompt rows, then one call per decode step. main_hidden here is
    the release's own (Transformer.forward's main_hiddens), not the oracle's."""
    import torch
    fails = 0
    js = json.load(open(os.path.join(oracle, "dspark.json")))
    want_logits = torch.from_numpy(np.load(os.path.join(oracle, "dspark_logits.npy")))
    want_conf = torch.from_numpy(np.load(os.path.join(oracle, "dspark_confidence.npy")))
    want_stages = torch.from_numpy(np.load(os.path.join(oracle, "dspark_stages.npy")))
    want_mh = torch.from_numpy(np.load(os.path.join(oracle, "dspark_main_hidden.npy")))
    steps = js["steps"]
    assert full == js["full_ids"]

    stage_outs = []
    for s, layer in enumerate(model.mtp):
        layer.register_forward_hook(lambda _m, _i, o, s=s: stage_outs.append((s, o[0][0].clone())))

    def reset():
        for layer in model.mtp:
            layer.attn.window_kv_cache.zero_()

    def spec(mh, token, rows, start_pos):
        stage_outs.clear()
        r = model.forward_spec(torch.tensor([token]), mh[:, rows], start_pos)
        return r, torch.stack([x for _, x in stage_outs]) if r is not None else None

    def walk(mh):
        got = {}
        reset()
        assert spec(mh, full[T - 1], slice(0, T - 1), 0)[0] is None     # seed rows 0..T-2
        got[0] = spec(mh, full[T], slice(T - 1, T), T - 1)
        reset()
        spec(mh, full[T], slice(0, T), 0)                                # seed the prompt's rows
        for k in range(1, len(steps)):
            i = T + k - 1
            got[k] = spec(mh, full[i + 1], slice(i, i + 1), i)
        return got

    def rel(a, b):
        return float((a - b).abs().max() / b.abs().max())

    mh_err = float((main_hidden[0, :want_mh.shape[0]] - want_mh).abs().max())
    print(f"  DSpark: release forward_spec vs dsv41_ref.draft, {len(steps)} steps, block {js['block_size']}")
    check = lambda name, good, msg: print(f"  {'ok  ' if good else 'FAIL'}  {name}: {msg}") or (not good)
    fails += check("dspark main_hidden (release decode vs oracle)", rel(main_hidden[0, :want_mh.shape[0]], want_mh) < 1e-4,
                   f"max abs diff {mh_err:.2e}, rel {rel(main_hidden[0, :want_mh.shape[0]], want_mh):.2e}")
    # (a) the drafter alone: the oracle's main_hidden rows fed to forward_spec;
    # (b) end to end: the rows the release's own incremental decode produced.
    for label, mh, tol in (("oracle rows", want_mh.unsqueeze(0), 1e-5), ("release rows", main_hidden, 1e-4)):
        got = walk(mh)
        ids_ok, worst, worst_rel = 0, {}, {}
        for k, st in enumerate(steps):
            (out_ids, logits, conf), stages = got[k]
            ids_ok += out_ids[0].tolist() == [st["token"]] + st["draft_ids"]
            for name, g, w in (("logits", logits[0], want_logits[k]), ("confidence", conf[0], want_conf[k]),
                               ("stages", stages.flatten(2), want_stages[k])):
                worst[name] = max(worst.get(name, 0.0), float((g - w).abs().max()))
        for name, w in (("logits", want_logits), ("confidence", want_conf), ("stages", want_stages)):
            r = worst[name] / float(w.abs().max())
            fails += check(f"dspark {name} [{label}]", r < tol,
                           f"max abs diff {worst[name]:.2e}, rel to max |want| {float(w.abs().max()):.1f}: {r:.2e}")
        fails += check(f"dspark draft ids == oracle [{label}]", ids_ok == len(steps), f"{ids_ok}/{len(steps)}")
    return fails


def _token_map(tok):
    from dsv41_ref import build_compressed_token_map
    return build_compressed_token_map(tok)[0]


if __name__ == "__main__":
    main()
