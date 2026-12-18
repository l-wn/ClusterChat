"""
Pure-torch CPU reference for DeepSeek-V4.1 (`deepseek_v41`), the oracle the
WebGPU engine is checked against. A port of the release's inference/model.py
(deepseek-ai/DeepSeek-V4.1-Flash-1214 @ 8108c1f, MIT) with the tilelang
kernels of kernel.py redone in torch, text only. docs/deepseek-v41.md is the
spec in prose.

    .venv/bin/python tools/dsv41_ref.py --check     # cross-check vs transformers deepseek_v4
    .venv/bin/python tools/dsv41_ref.py --engram-golden weights/.hf-dsv41-meta \
        docs/dsv41-config.json oracle/dsv41-engram-golden.json
    .venv/bin/python tools/dsv41_ref.py --layer-check <hf dir> <dump dir>
                                         # real blocks on the GPU vs here
                                         # (tools/dsv41-layers.gpu.mjs --dump)

Deliberate differences from the release, matching what the engine computes:
  * activations stay f32: no FP8/FP4 activation fake-quant (act_quant,
    fp4_act_quant) on GEMM inputs, window KV, compressed KV or index q/k;
  * every forward is a full prefill from position 0 (start_pos = 0). The
    release's decode path (ring buffers, compressor carry) computes the same
    values, so a greedy walk here simply re-runs the prefix.

The DSpark drafter (mtp.*, DSparkBlock / forward_spec) is `draft()`, fed by
the target layers' mean-stream rows that forward() records as
rec["main_hidden"]; it too recomputes its window rings instead of keeping them.

Weights are read in the release's stored formats (FP8 e4m3 with an e8m0
scale per 32x32 block, packed e2m1 experts with an e8m0 scale per 32 along K,
the fp8 Engram tables) and dequantized to f32 on load. The quantize_* helpers
here write those formats, for the tiny oracle (dump_tiny_dsv41_oracle.py).
"""

import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

FP4_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                          -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
BLOCK = 32          # fp8 weight block (both dims), fp4 and engram scale groups


# --- the release's storage formats -----------------------------------------

def e8m0_value(s):
    """e8m0 scale bytes -> f32 powers of two (2^(byte - 127))."""
    return torch.exp2(s.view(torch.uint8).float() - 127.0)


def _e8m0_for(amax, top):
    """The smallest power of two p with amax / p <= top, as e8m0 bytes."""
    e = torch.ceil(torch.log2(amax.clamp_min(1e-30) / top)).clamp(-127, 127)
    return (e + 127).to(torch.uint8).view(torch.float8_e8m0fnu)


def dequant_fp8(w, s):
    """F8_E4M3 [out, in] with an e8m0 scale per 32x32 block -> f32."""
    sc = e8m0_value(s).repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    return w.float() * sc[: w.shape[0], : w.shape[1]]


def quantize_fp8(W):
    out, inn = W.shape
    assert out % BLOCK == 0 and inn % BLOCK == 0, W.shape
    blocks = W.view(out // BLOCK, BLOCK, inn // BLOCK, BLOCK)
    s = _e8m0_for(blocks.abs().amax(dim=(1, 3)), 448.0)
    sc = e8m0_value(s).repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    return (W / sc).to(torch.float8_e4m3fn), s


def dequant_fp4(packed, s):
    """'I8' [out, in/2] of e2m1 nibbles (low nibble = even element) with an
    e8m0 scale per 32 along `in` -> f32 [out, in]."""
    b = packed.view(torch.uint8).long()
    vals = torch.stack([FP4_TABLE[b & 15], FP4_TABLE[b >> 4]], dim=-1).flatten(1)
    return vals * e8m0_value(s).repeat_interleave(BLOCK, 1)


def quantize_fp4(W):
    out, inn = W.shape
    assert inn % BLOCK == 0, W.shape
    s = _e8m0_for(W.view(out, inn // BLOCK, BLOCK).abs().amax(-1), 6.0)
    x = W / e8m0_value(s).repeat_interleave(BLOCK, 1)
    codes = (x.abs().unsqueeze(-1) - FP4_TABLE[:8]).abs().argmin(-1)   # nearest magnitude
    codes = codes + torch.where((x < 0) & (codes > 0), 8, 0)          # sign bit, no -0
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    return packed.view(torch.int8), s


def dequant_rows(w, s):
    """Engram table rows: F8_E4M3 [n, d] with an e8m0 scale per 32 -> f32."""
    return w.float() * e8m0_value(s).repeat_interleave(BLOCK, -1)


class Weights:
    """Release-named tensors from a safetensors checkpoint (sharded or not),
    read lazily and dequantized to f32 by name."""

    def __init__(self, path, tensors=None):
        from safetensors import safe_open
        self.tensors = tensors
        self.files = {}
        if tensors is not None:
            return
        idx = os.path.join(path, "model.safetensors.index.json")
        if os.path.exists(idx):
            wm = json.load(open(idx))["weight_map"]
        else:
            f = os.path.join(path, "model.safetensors")
            with safe_open(f, "pt") as h:
                wm = {k: "model.safetensors" for k in h.keys()}
        self.map = {k: os.path.join(path, v) for k, v in wm.items()}
        self._open = safe_open

    def has(self, name):
        return name in (self.tensors if self.tensors is not None else self.map)

    def raw(self, name):
        if self.tensors is not None:
            return self.tensors[name]
        f = self.map[name]
        if f not in self.files:
            self.files[f] = self._open(f, "pt")
        return self.files[f].get_tensor(name)

    def __call__(self, name):
        """`<name>` as f32; `<module>.weight` picks up its `.scale` companion."""
        w = self.raw(name)
        if name.endswith(".weight") and self.has(name[:-len("weight")] + "scale"):
            s = self.raw(name[:-len("weight")] + "scale")
            return dequant_fp4(w, s) if w.dtype == torch.int8 else dequant_fp8(w, s)
        return w.float()


# --- Engram n-gram hashing (inference/engram.py) ------------------------------

def isprime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    r = int(math.isqrt(n))
    f = 3
    while f <= r:
        if n % f == 0:
            return False
        f += 2
    return True


def engram_primes(cfg):
    """[layer][ngram n=2..max][head] bucket moduli: successive unused primes
    above engram_vocab_size - 1, one global sequence across layers."""
    out, seen = [], set()
    for _ in cfg["engram_layer_ids"]:
        per_n = []
        for _ in range(cfg["engram_max_ngram_size"] - 1):
            sizes, cur = [], cfg["engram_vocab_size"] - 1
            for _ in range(cfg["engram_n_heads"]):
                cur += 1
                while not isprime(cur) or cur in seen:
                    cur += 1
                seen.add(cur)
                sizes.append(cur)
            per_n.append(sizes)
        out.append(per_n)
    return out


def engram_multipliers(cfg):
    """[layer][lookback] odd int64 multipliers, numpy PCG64 seeded per layer."""
    vocab = cfg["engram_compressed_vocab_size"]
    bound = max(1, (np.iinfo(np.int64).max // vocab) // 2)
    rows = []
    for layer in cfg["engram_layer_ids"]:
        g = np.random.default_rng(10007 * layer)
        v = g.integers(low=0, high=bound, size=(cfg["engram_max_ngram_size"],), dtype=np.int64)
        rows.append([int(x) * 2 + 1 for x in v])
    return rows


def build_compressed_token_map(tokenizer):
    """engram.py build_compressed_token_map, verbatim in behaviour: every id
    -> a class of ids whose decoded text normalizes alike."""
    from tokenizers import Regex, normalizers
    sentinel = ""
    normalizer = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    backend = tokenizer.backend_tokenizer
    key_to_new, lookup = {}, [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "�" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


class EngramHash:
    def __init__(self, cfg, token_map):
        assert max(token_map) + 1 == cfg["engram_compressed_vocab_size"], \
            (max(token_map) + 1, cfg["engram_compressed_vocab_size"])
        self.cfg = cfg
        self.token_map = token_map
        self.pad = token_map[cfg["engram_pad_token_id"]]
        self.primes = engram_primes(cfg)
        self.mult = engram_multipliers(cfg)
        self.offsets = []
        for per_n in self.primes:
            flat = [p for sizes in per_n for p in sizes]
            self.offsets.append([int(x) for x in np.cumsum([0, *flat[:-1]])])

    def ids(self, input_ids):
        """[T][n_engram_layers][(max_ngram-1) * n_heads] table rows (Python ints)."""
        N = self.cfg["engram_max_ngram_size"]
        comp = [self.token_map[i] for i in input_ids]
        out = []
        for t in range(len(comp)):
            toks = [comp[t - k] if t - k >= 0 else self.pad for k in range(N)]
            per_layer = []
            for li in range(len(self.primes)):
                m = self.mult[li]
                v = toks[0] * m[0]
                cols = []
                for n in range(1, N):
                    v ^= toks[n] * m[n]
                    for p in self.primes[li][n - 1]:
                        cols.append(v % p)
                per_layer.append([c + o for c, o in zip(cols, self.offsets[li])])
            out.append(per_layer)
        return out


# --- the model --------------------------------------------------------------

def rmsnorm(x, w, eps):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w


def rope_freqs(rd, n, theta, orig=0, factor=1.0, beta_fast=32, beta_slow=1):
    """[n, rd/2] angles, YaRN when orig > 0 (precompute_freqs_cis)."""
    freqs = 1.0 / (theta ** (torch.arange(0, rd, 2, dtype=torch.float64) / rd))
    if orig > 0:
        def corrected(rot):
            return rd * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(theta))
        low = max(math.floor(corrected(beta_fast)), 0)
        high = min(math.ceil(corrected(beta_slow)), rd - 1)
        ramp = ((torch.arange(rd // 2, dtype=torch.float64) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    return torch.outer(torch.arange(n, dtype=torch.float64), freqs).float()


def rope(x, ang, inverse=False):
    """Rotate adjacent pairs of the last dim of x [..., P, (heads,) rd] by
    ang [P, rd/2] (row p of x at angle row p)."""
    a, b = x[..., 0::2], x[..., 1::2]
    while ang.dim() < a.dim():
        ang = ang.unsqueeze(-2)
    c, s = torch.cos(ang), torch.sin(ang)
    if inverse:
        s = -s
    return torch.stack([a * c - b * s, a * s + b * c], dim=-1).flatten(-2)


def hc_split_sinkhorn(m, scale, base, hc, iters, eps):
    pre = torch.sigmoid(m[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(m[..., hc:2 * hc] * scale[1] + base[hc:2 * hc])
    comb = (m[..., 2 * hc:] * scale[2] + base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def select_candidate_blocks(score, lens, topk_blocks, bs):
    """[T, width] scores (unreachable already -inf) -> bool keep mask, and the
    per-query block-score gap at the keep boundary (for oracle margins)."""
    T, width = score.shape
    pad = -width % bs
    sc = F.pad(score, (0, pad), value=-math.inf).unflatten(-1, (-1, bs)).amax(-1)
    nb = sc.shape[-1]
    last = (lens - 1) // bs
    sc = sc.masked_fill(torch.arange(nb) == last.unsqueeze(-1), math.inf)
    k = min(topk_blocks, nb)
    top = sc.topk(k, dim=-1)
    keep = torch.zeros_like(sc, dtype=torch.bool).scatter_(-1, top.indices, top.values > -math.inf)
    gaps = []
    for t in range(T):
        fin = sc[t][sc[t] > -math.inf].sort(descending=True).values
        if fin.numel() > k:
            gaps.append(float(fin[k - 1] - fin[k]))
    return keep.repeat_interleave(bs, -1)[:, :width], gaps


class DeepseekV41Ref:
    def __init__(self, cfg, weights, token_map=None):
        self.c = c = cfg.get("text_config", cfg)
        assert c["scoring_func"] == "sqrtsoftplus" and c["norm_topk_prob"], "only the released routing"
        assert c["n_shared_experts"] == 1
        self.W = weights
        self.D, self.NL = c["hidden_size"], c["num_hidden_layers"]
        self.H, self.HD, self.rd = c["num_attention_heads"], c["head_dim"], c["qk_rope_head_dim"]
        self.HC, self.eps = c["hc_mult"], c["rms_norm_eps"]
        self.ratio = c["compress_ratios"][: self.NL]
        self.kv_src, self.idx_src = c["kv_source_layer_ids"], c["index_source_layer_ids"]
        self.cand_src = c.get("candidate_source_layer_id", -1)
        self.engram_layers = c.get("engram_layer_ids") or []
        # Without a token map (a block-level check) the Engram blocks cannot run.
        self.hash = EngramHash(c, token_map) if self.engram_layers and token_map is not None else None
        self.cache = {}
        # DSpark draft head (mtp.*): off when dspark_block_size is 0
        self.dspark_bs = c.get("dspark_block_size") or 0
        self.dspark_targets = list(c.get("dspark_target_layer_ids") or []) if self.dspark_bs else []
        self.dspark_stages = c.get("num_nextn_predict_layers", 0) if self.dspark_bs else 0

    # weights, dequantized once per name
    def w(self, name):
        if name not in self.cache:
            self.cache[name] = self.W(name)
        return self.cache[name]

    def freqs(self, L, n):
        c = self.c
        if self.ratio[L]:
            rs = c["rope_scaling"]
            return rope_freqs(self.rd, n, c["compress_rope_theta"], rs["original_max_position_embeddings"],
                              rs["factor"], rs["beta_fast"], rs["beta_slow"])
        return rope_freqs(self.rd, n, c["rope_theta"])

    def hc_mixes(self, x, p):
        flat = x.flatten(-2)
        m = (flat @ self.w(p + "_fn").T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.eps)
        return hc_split_sinkhorn(m, self.w(p + "_scale"), self.w(p + "_base"), self.HC,
                                 self.c["hc_sinkhorn_iters"], self.c["hc_eps"])

    def engram(self, L, x, rows):
        """x [T, HC, D]; rows [T, cols] table row ids."""
        c, p = self.c, f"layers.{L}.engram."
        ids = torch.tensor(rows, dtype=torch.long)
        e = dequant_rows(self.W.raw(p + "embed.weight")[ids], self.W.raw(p + "embed.scale")[ids])
        kv = e.flatten(-2) @ self.w(p + "wkv.weight").T
        key, value = kv.split([self.HC * self.D, self.D], dim=-1)
        key = key.unflatten(-1, (self.HC, self.D))
        weight = self.w(p + "q_weight") * self.w(p + "k_weight")
        rstd = torch.rsqrt(x.square().mean(-1) + self.eps) * torch.rsqrt(key.square().mean(-1) + self.eps)
        dot = (x * weight * key).sum(-1) * rstd * self.D ** -0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        return x + gate.unsqueeze(-1) * value.unsqueeze(-2)

    def compress(self, L, h):
        """Owner layer's pre-RoPE latents [T // r, HD]."""
        p, r = f"layers.{L}.attn.compressor.", self.ratio[L]
        kv = h @ self.w(p + "wkv.weight").T
        if r == 1:
            return rmsnorm(kv, self.w(p + "norm.weight"), self.eps)
        C = h.shape[0] // r
        sc = (h @ self.w(p + "wgate.weight").T)[: C * r].unflatten(0, (C, r))
        lat = (kv[: C * r].unflatten(0, (C, r)) * sc.softmax(dim=1)).sum(1)
        return rmsnorm(lat, self.w(p + "norm.weight"), self.eps)

    def indexer(self, L, h, qr, shared, rec):
        c, p, r = self.c, f"layers.{L}.attn.indexer.", self.ratio[L]
        T = h.shape[0]
        C = T // r
        IH, ID = c["index_n_heads"], c["index_head_dim"]
        ang = self.freqs(L, T)
        q = (qr @ self.w(p + "wq_b.weight").T).unflatten(-1, (IH, ID))
        q = torch.cat([q[..., :-self.rd], rope(q[..., -self.rd:], ang)], -1)
        wts = (h @ self.w(p + "weights_proj.weight").T) * (ID ** -0.5 * IH ** -0.5)
        k = shared["index_k"][:C]
        score = (torch.einsum("thd,jd->thj", q, k).relu() * wts.unsqueeze(-1)).sum(1)
        lens = torch.arange(1, T + 1) // r
        score = score.masked_fill(torch.arange(C) >= lens.unsqueeze(-1), -math.inf)
        if L == self.cand_src:
            shared["cand"], gaps = select_candidate_blocks(
                score, lens, c["candidate_topk_blocks"], c["candidate_block_size"])
            rec["cand_gaps"] += gaps
            rec["cand"][L] = shared["cand"]
        elif 0 <= self.cand_src < L:
            score = score.masked_fill(~shared["cand"], -math.inf)
        k_top = min(c["index_topk"], C)
        idx = score.topk(k_top, dim=-1, sorted=False).indices.sort(-1).values
        sel = torch.zeros(T, C, dtype=torch.bool)
        for t in range(T):
            keep = idx[t][idx[t] < lens[t]]
            assert torch.isfinite(score[t, keep]).all(), \
                f"layer {L} query {t}: top-k reached a masked entry (candidates < index_topk)"
            sel[t, keep] = True
            fin = score[t][torch.isfinite(score[t])].sort(descending=True).values
            if fin.numel() > k_top:
                rec["index_gaps"].append(float(fin[k_top - 1] - fin[k_top]))
        rec["topk"][L] = [torch.nonzero(sel[t]).flatten().tolist() for t in range(T)]
        return sel

    def attention(self, L, h, shared, rec):
        c, p, r = self.c, f"layers.{L}.attn.", self.ratio[L]
        T, H, HD, rd = h.shape[0], self.H, self.HD, self.rd
        ang = self.freqs(L, T)
        qr = rmsnorm(h @ self.w(p + "wq_a.weight").T, self.w(p + "q_norm.weight"), self.eps)
        q = (qr @ self.w(p + "wq_b.weight").T).unflatten(-1, (H, HD))
        q = torch.cat([q[..., :-rd], rope(q[..., -rd:], ang)], -1)
        kv = rmsnorm(h @ self.w(p + "wkv.weight").T, self.w(p + "kv_norm.weight"), self.eps)
        kv = torch.cat([kv[..., :-rd], rope(kv[..., -rd:], ang)], -1)
        t_ = torch.arange(T)
        win = (t_.unsqueeze(0) <= t_.unsqueeze(1)) & (t_.unsqueeze(0) > t_.unsqueeze(1) - c["sliding_window"])
        scale = HD ** -0.5
        s_w = torch.einsum("thd,sd->ths", q, kv) * scale
        s_w = s_w.masked_fill(~win.unsqueeze(1), -math.inf)
        parts, vals = [s_w], [kv]
        if r:
            C = T // r
            if L in self.kv_src:
                lat = self.compress(L, h)                         # pre-RoPE
                pos = torch.arange(C) * r
                cang = ang[pos]
                ik = rmsnorm(lat @ self.w(p + "indexer.wk.weight").T,
                             self.w(p + "indexer.k_norm.weight"), self.eps)
                shared["index_k"] = torch.cat([ik[..., :-rd], rope(ik[..., -rd:], cang)], -1)
                shared["kv"] = torch.cat([lat[..., :-rd], rope(lat[..., -rd:], cang)], -1)
                rec["compressed"][L] = shared["kv"]
            if L in self.idx_src:
                shared["sel"] = self.indexer(L, h, qr, shared, rec) if C else torch.zeros(T, 0, dtype=torch.bool)
            ckv = shared["kv"][:C]
            s_c = torch.einsum("thd,jd->thj", q, ckv) * scale
            s_c = s_c.masked_fill(~shared["sel"].unsqueeze(1), -math.inf)
            parts.append(s_c)
            vals.append(ckv)
        sink = self.w(p + "attn_sink").view(1, H, 1).expand(T, H, 1)
        s = torch.cat(parts + [sink], -1)
        prob = (s - s[..., :-1].amax(-1, keepdim=True)).exp()
        prob = prob / prob.sum(-1, keepdim=True)
        o = torch.einsum("thj,jd->thd", prob[..., :-1], torch.cat(vals, 0))
        o = torch.cat([o[..., :-rd], rope(o[..., -rd:], ang, inverse=True)], -1)
        G, OR = c["o_groups"], c["o_lora_rank"]
        wo_a = self.w(p + "wo_a.weight").view(G, OR, -1)
        y = torch.einsum("tgd,grd->tgr", o.reshape(T, G, -1), wo_a)
        return y.flatten(1) @ self.w(p + "wo_b.weight").T

    def expert(self, p, h):
        lim = self.c["swiglu_limit"]
        g = (h @ self.w(p + "w1.weight").T).clamp(max=lim)
        u = (h @ self.w(p + "w3.weight").T).clamp(-lim, lim)
        return (F.silu(g) * u) @ self.w(p + "w2.weight").T

    def moe(self, L, h, rec, p=None, K=None):
        """`p`/`K` name a DSpark stage's FFN (its own expert count) instead of block L's."""
        c, p = self.c, p or f"layers.{L}.ffn."
        s = F.softplus(h @ self.w(p + "gate.weight").T).sqrt()
        biased = s + self.w(p + "gate.bias")
        K = K or c["num_experts_per_tok"]
        srt = biased.sort(-1, descending=True).values
        rec["route_gaps"] += (srt[:, K - 1] - srt[:, K]).tolist()
        idx = biased.topk(K, dim=-1).indices
        wts = s.gather(1, idx)
        wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * c["routed_scaling_factor"]
        rec["experts"][L] = idx.tolist()
        y = self.expert(p + "shared_experts.", h)
        for e in idx.unique().tolist():
            rows, slot = torch.where(idx == e)
            y[rows] += wts[rows, slot, None] * self.expert(f"{p}experts.{e}.", h[rows])
        return y

    def layer(self, L, x, pre, shared, rec, hashes=None):
        """Block L over the streams x [T, HC, D], collapsed by the previous
        FFN's pre [T, HC]. `shared` carries the compressed stores and top-k
        between layers. Returns the new streams and this FFN's pre."""
        p = f"layers.{L}."
        if L in self.engram_layers:
            li = self.engram_layers.index(L)
            x = self.engram(L, x, [hh[li] for hh in hashes])
        if L in self.dspark_targets:
            # the drafter reads the attention input of its target layers (after
            # Engram), averaged over the hc streams: Transformer.forward main_hiddens
            rec.setdefault("main_hidden", {})[L] = x.mean(1)
        return self.block(p, x, pre, lambda h: self.attention(L, h, shared, rec),
                          lambda h: self.moe(L, h, rec))

    def block(self, p, x, pre, attn, ffn):
        """Block.forward: the mHC wiring around an attention and an FFN."""
        a_pre, a_post, a_comb = self.hc_mixes(x, p + "hc_attn")
        h = rmsnorm((pre.unsqueeze(-1) * x).sum(1), self.w(p + "attn_norm.weight"), self.eps)
        o = attn(h)
        x = a_post.unsqueeze(-1) * o.unsqueeze(1) + torch.einsum("trs,trd->tsd", a_comb, x)
        f_pre, f_post, f_comb = self.hc_mixes(x, p + "hc_ffn")
        h = rmsnorm((a_pre.unsqueeze(-1) * x).sum(1), self.w(p + "ffn_norm.weight"), self.eps)
        y = ffn(h)
        x = f_post.unsqueeze(-1) * y.unsqueeze(1) + torch.einsum("trs,trd->tsd", f_comb, x)
        return x, f_pre

    def forward(self, input_ids):
        """Full prefill. Returns logits [T, vocab] and a record of every
        intermediate the oracle dumps (block outs, pre mixes, selections, gaps)."""
        T = len(input_ids)
        rec = {"blocks": [], "pre": [], "topk": {}, "cand": {}, "experts": {}, "compressed": {},
               "route_gaps": [], "index_gaps": [], "cand_gaps": [], "engram_ids": None}
        emb = self.w("embed.weight")[torch.tensor(input_ids)]
        rec["embeddings"] = emb
        x = emb.unsqueeze(1).repeat(1, self.HC, 1)
        pre = torch.zeros(T, self.HC)
        pre[:, 0] = 1.0
        assert self.hash or not self.engram_layers, "the Engram blocks need a token map"
        hashes = self.hash.ids(input_ids) if self.hash else None
        rec["engram_ids"] = hashes
        shared = {}
        for L in range(self.NL):
            x, pre = self.layer(L, x, pre, shared, rec, hashes)
            rec["blocks"].append(x.clone())
            rec["pre"].append(pre.clone())
        h = rmsnorm((pre.unsqueeze(-1) * x).sum(1), self.w("norm.weight"), self.eps)
        rec["final_norm"] = h
        if self.dspark_targets:
            rec["main_hidden"] = torch.cat([rec["main_hidden"][L] for L in sorted(self.dspark_targets)], -1)
        return h @ self.w("head.weight").T, rec

    def greedy(self, input_ids, steps):
        ids = list(input_ids)
        for _ in range(steps):
            logits, _ = self.forward(ids)
            ids.append(int(logits[-1].argmax()))
        return ids[len(input_ids):]

    # --- DSpark: the release's block-parallel drafter (mtp.0 .. mtp.N-1) -----
    #
    # model.py DSparkBlock / DSparkAttention / Transformer.forward_spec, with
    # the stage caches recomputed instead of kept (as forward() does for the
    # backbone). One draft reads:
    #   main_hidden [P, n_targets * D]: Transformer.forward's main_hiddens for
    #       the committed positions 0..P-1 (rec["main_hidden"]);
    #   token: the token at position P, the one the main model chose from row
    #       P-1 (forward_spec's `input_ids`).
    # Every stage keeps its own window ring of K = rope(kv_norm(wkv(main_x)))
    # over the last `sliding_window` real positions, main_x being stage 0's
    # main_norm(main_proj(main_hidden)), shared by all stages. The block
    # [token, noise x (bs-1)] sits at positions P..P+bs-1 and every block row
    # attends to the whole ring plus the whole block (no causal mask inside
    # it: get_dspark_topk_idxs). A stage is Block.forward with that attention
    # and its own expert count; stage 0 starts from the one-hot pre mix.
    # The last stage's head: logits = head(norm(hc_pre(x))), then, in order,
    # logits[i] += markov_head(ids[i]) and ids[i+1] = argmax(logits[i])
    # (temperature 0); confidence[i] = proj([hc_pre(x)[i], markov_embed(ids[i])]).

    def dspark_attention(self, p, h, kv_main, P):
        """h [bs, D] block rows at positions P.., kv_main [n, HD] the ring
        (post-RoPE, any order)."""
        c, H, HD, rd = self.c, self.H, self.HD, self.rd
        bs = h.shape[0]
        ang = rope_freqs(rd, P + bs, c["rope_theta"])[P:]
        qr = rmsnorm(h @ self.w(p + "wq_a.weight").T, self.w(p + "q_norm.weight"), self.eps)
        q = (qr @ self.w(p + "wq_b.weight").T).unflatten(-1, (H, HD))
        q = torch.cat([q[..., :-rd], rope(q[..., -rd:], ang)], -1)
        kv = rmsnorm(h @ self.w(p + "wkv.weight").T, self.w(p + "kv_norm.weight"), self.eps)
        kv = torch.cat([kv[..., :-rd], rope(kv[..., -rd:], ang)], -1)
        vals = torch.cat([kv_main, kv], 0)
        s = torch.einsum("thd,sd->ths", q, vals) * HD ** -0.5
        sink = self.w(p + "attn_sink").view(1, H, 1).expand(bs, H, 1)
        s = torch.cat([s, sink], -1)
        prob = (s - s[..., :-1].amax(-1, keepdim=True)).exp()
        prob = prob / prob.sum(-1, keepdim=True)
        o = torch.einsum("thj,jd->thd", prob[..., :-1], vals)
        o = torch.cat([o[..., :-rd], rope(o[..., -rd:], ang, inverse=True)], -1)
        G, OR = c["o_groups"], c["o_lora_rank"]
        wo_a = self.w(p + "wo_a.weight").view(G, OR, -1)
        y = torch.einsum("tgd,grd->tgr", o.reshape(bs, G, -1), wo_a)
        return y.flatten(1) @ self.w(p + "wo_b.weight").T

    def dspark_main_x(self, main_hidden):
        return rmsnorm(main_hidden @ self.w("mtp.0.main_proj.weight").T, self.w("mtp.0.main_norm.weight"), self.eps)

    def dspark_ring(self, s, main_x):
        """Stage s's window KV over the last sliding_window rows of main_x
        [P, D] (positions P-n..P-1): what DSparkAttention keeps in its ring."""
        c, rd, p = self.c, self.rd, f"mtp.{s}.attn."
        P = main_x.shape[0]
        lo = max(0, P - c["sliding_window"])
        ang = rope_freqs(rd, P, c["rope_theta"])[lo:]
        kv = rmsnorm(main_x[lo:] @ self.w(p + "wkv.weight").T, self.w(p + "kv_norm.weight"), self.eps)
        return torch.cat([kv[..., :-rd], rope(kv[..., -rd:], ang)], -1)

    def draft(self, main_hidden, token, rec=None):
        """One forward_spec: the bs draft ids following `token`, the logits
        they were chosen from ([bs, vocab], Markov bias included) and the
        confidence [bs]. `rec` (a dict) collects every stage's streams and pre
        mix, the routing gaps and the experts."""
        c, bs, HC = self.c, self.dspark_bs, self.HC
        assert bs and main_hidden.shape[0] >= 1
        rec = {} if rec is None else rec
        for k in ("stages", "pre", "experts"):
            rec.setdefault(k, [])
        rec.setdefault("route_gaps", [])
        P = main_hidden.shape[0]
        main_x = self.dspark_main_x(main_hidden)
        rec["main_x"] = main_x
        ids = [token] + [c["dspark_noise_token_id"]] * (bs - 1)
        x = self.w("embed.weight")[torch.tensor(ids)].unsqueeze(1).repeat(1, HC, 1)
        pre = torch.zeros(bs, HC)
        pre[:, 0] = 1.0
        K = c.get("dspark_num_experts_per_tok") or c["num_experts_per_tok"]
        for s in range(self.dspark_stages):
            p = f"mtp.{s}."
            kv_main = self.dspark_ring(s, main_x)
            moe_rec = {"route_gaps": rec["route_gaps"], "experts": {}}
            x, pre = self.block(p, x, pre, lambda h: self.dspark_attention(p + "attn.", h, kv_main, P),
                                lambda h: self.moe(None, h, moe_rec, p + "ffn.", K))
            rec["experts"].append(moe_rec["experts"][None])
            rec["stages"].append(x.clone())
            rec["pre"].append(pre.clone())
        last = f"mtp.{self.dspark_stages - 1}."
        h = (pre.unsqueeze(-1) * x).sum(1)
        logits = rmsnorm(h, self.w(last + "norm.weight"), self.eps) @ self.w("head.weight").T
        out, membeds, gaps = [token], [], []
        for i in range(bs):
            me = self.w(last + "markov_head.embed.weight")[out[i]]
            logits[i] += self.w(last + "markov_head.head.weight") @ me
            membeds.append(me)
            top = logits[i].topk(2).values
            gaps.append(float(top[0] - top[1]))
            out.append(int(logits[i].argmax()))
        conf = torch.cat([h, torch.stack(membeds)], -1) @ self.w(last + "confidence_head.proj.weight").T
        rec["draft_gaps"] = gaps
        return out[1:], logits, conf.squeeze(-1)


# --- cross-check against transformers' deepseek_v4 ----------------------------

def crosscheck():
    """The components V4.1 shares with transformers' deepseek_v4 (Sinkhorn
    mHC, sqrtsoftplus routing with selection bias, clamped SwiGLU, sink
    softmax), on random inputs, against the transformers modules themselves."""
    from types import SimpleNamespace
    from transformers.models.deepseek_v4 import modeling_deepseek_v4 as m
    torch.manual_seed(0)
    worst = {}

    D, HC, T = 64, 4, 7
    cfg = SimpleNamespace(hc_mult=HC, hc_sinkhorn_iters=20, hc_eps=1e-6, rms_norm_eps=1e-20, hidden_size=D)
    hcm = m.DeepseekV4HyperConnection(cfg)
    for prm in (hcm.fn, hcm.base, hcm.scale):
        prm.data.normal_()
    x = torch.randn(1, T, HC, D)
    post, comb, collapsed = hcm(x)
    flat = x.flatten(-2)
    mm = (flat @ hcm.fn.T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-20)
    pre2, post2, comb2 = hc_split_sinkhorn(mm, hcm.scale, hcm.base, HC, 20, 1e-6)
    worst["hc post"] = (post - post2).abs().max().item()
    worst["hc comb"] = (comb - comb2).abs().max().item()
    worst["hc collapse"] = (collapsed - (pre2.unsqueeze(-1) * x).sum(2)).abs().max().item()

    E, K = 16, 3
    rcfg = SimpleNamespace(num_experts_per_tok=K, num_local_experts=E, hidden_size=D,
                           scoring_func="sqrtsoftplus", routed_scaling_factor=1.5)
    router = m.DeepseekV4TopKRouter(rcfg)
    router.weight.data.normal_()
    router.e_score_correction_bias.normal_()
    h = torch.randn(T, D)
    _, wts, idx = router(h)
    s = F.softplus(h @ router.weight.T).sqrt()
    myidx = (s + router.e_score_correction_bias).topk(K, -1).indices
    o1, o2 = idx.sort(-1), myidx.sort(-1)
    worst["router ids differ"] = float((o1.values != o2.values).any())
    myw = s.gather(1, o2.values)
    myw = myw / (myw.sum(-1, keepdim=True) + 1e-20) * 1.5
    worst["router weights"] = (wts.gather(1, o1.indices) - myw).abs().max().item()

    mcfg = SimpleNamespace(hidden_size=D, intermediate_size=32, mlp_bias=False, hidden_act="silu",
                           swiglu_limit=10.0)
    mlp = m.DeepseekV4MLP(mcfg)
    for lin in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
        lin.weight.data.normal_(std=2.0)                   # big enough to hit the clamps
    ref = DeepseekV41Ref.__new__(DeepseekV41Ref)
    ref.c = {"swiglu_limit": 10.0}
    ref.cache = {"e.w1.weight": mlp.gate_proj.weight, "e.w3.weight": mlp.up_proj.weight,
                 "e.w2.weight": mlp.down_proj.weight}
    worst["clamped swiglu"] = (mlp(h) - ref.expert("e.", h)).abs().max().item()

    Hh, S = 4, 9
    mod = SimpleNamespace(num_key_value_groups=Hh, sinks=torch.randn(Hh), training=False)
    q, kv = torch.randn(1, Hh, T, D), torch.randn(1, 1, S, D)
    mask = torch.where(torch.rand(T, S) < 0.6, 0.0, -math.inf)
    mask[:, 0] = 0.0
    out, _ = m.eager_attention_forward(mod, q, kv, kv, mask.view(1, 1, T, S), D ** -0.5)
    sc = torch.einsum("htd,sd->ths", q[0], kv[0, 0]) * D ** -0.5 + mask.unsqueeze(1)
    full = torch.cat([sc, mod.sinks.view(1, Hh, 1).expand(T, Hh, 1)], -1)
    prob = (full - sc.amax(-1, keepdim=True)).exp()
    prob = prob / prob.sum(-1, keepdim=True)
    mine = torch.einsum("ths,sd->thd", prob[..., :-1], kv[0, 0])
    worst["sink attention"] = (out[0] - mine).abs().max().item()

    fails = 0
    for k, v in worst.items():
        good = v < 1e-5
        fails += not good
        print(f"  {'ok  ' if good else 'FAIL'}  {k}: {v:.2e}")

    # format round trips
    W = torch.randn(64, 96) * 3
    w8, s8 = quantize_fp8(W)
    err8 = ((dequant_fp8(w8, s8) - W).abs() / W.abs().amax()).max().item()
    w4, s4 = quantize_fp4(W)
    d4 = dequant_fp4(w4, s4)
    again = dequant_fp4(*quantize_fp4(d4))
    unit = d4 / e8m0_value(s4).repeat_interleave(BLOCK, 1)
    on_grid = torch.isin(unit, FP4_TABLE).all().item()
    err4 = ((d4 - W).abs() / W.view(64, -1, BLOCK).abs().amax(-1).repeat_interleave(BLOCK, 1)).max().item()
    for name, good, v in (("fp8 32x32 round trip (rel. to tensor max)", err8 < 0.07, err8),
                          ("fp4 round trip (rel. to group max, bound 1/3)", err4 <= 1 / 3 + 1e-6, err4),
                          ("fp4 re-quantize is exact", torch.equal(again, d4), 0.0),
                          ("fp4 values on the e2m1 grid", on_grid, 0.0)):
        fails += not good
        print(f"  {'ok  ' if good else 'FAIL'}  {name}: {v:.2e}")
    return fails


GOLDEN_TEXT = "The capital of France is Paris. Café NAÏVE  tabs\tand\n newlines ✨ 東京"


def engram_golden(tok_dir, config_path, out):
    """The real model's Engram hash parameters, for the engine's JS port
    (web/engram.js): the compressed token map's class count and sha256 (u32
    LE; the map itself is rebuilt from tokenizer.json at runtime), the
    primes, offsets and PCG64 multipliers, and the rows of a sample prompt."""
    import hashlib
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_dir)
    cfg = json.load(open(config_path))
    cfg = cfg.get("text_config", cfg)
    token_map, n = build_compressed_token_map(tok)
    assert n == cfg["engram_compressed_vocab_size"], (n, cfg["engram_compressed_vocab_size"])
    eh = EngramHash(cfg, token_map)
    ids = tok(GOLDEN_TEXT, add_special_tokens=False).input_ids
    json.dump({
        "classes": n,
        "token_map_sha256": hashlib.sha256(np.asarray(token_map, dtype="<u4").tobytes()).hexdigest(),
        "token_map_samples": {str(i): token_map[i] for i in sorted(set(ids) | {0, 1, 2, 128799})},
        "pad_token_id": cfg["engram_pad_token_id"], "layer_ids": cfg["engram_layer_ids"],
        "primes": eh.primes, "offsets": eh.offsets,
        "multipliers": [[str(m) for m in row] for row in eh.mult],
        "text": GOLDEN_TEXT, "input_ids": ids, "rows": eh.ids(ids),
    }, open(out, "w"), ensure_ascii=False)
    print(f"{out}: {n} classes, {len(ids)} golden tokens")


def layer_check(hf_dir, dump_dir, tol=0.05):
    """Compare real blocks run on the GPU (tools/dsv41-layers.gpu.mjs --dump)
    with this reference from the same input stream. The GPU runs the dense
    weights requantized to q8, so the two differ by that rounding: the gate
    is on each block's update (out - in), relative to the reference's."""
    meta = json.load(open(os.path.join(dump_dir, "meta.json")))
    T, D, HC = meta["T"], meta["D"], 4
    load = lambda name, *shape: torch.from_numpy(
        np.fromfile(os.path.join(dump_dir, name), dtype=np.float32).reshape(*shape))
    x_in, x_gpu, mix_gpu = load("x_in.f32", T, HC, D), load("x_out.f32", T, HC, D), load("mix_out.f32", T, 24)
    ref = DeepseekV41Ref(json.load(open(os.path.join(hf_dir, "config.json"))), Weights(hf_dir))
    rec = {"topk": {}, "cand": {}, "experts": {}, "compressed": {},
           "route_gaps": [], "index_gaps": [], "cand_gaps": []}
    x, pre, shared = x_in, torch.zeros(T, HC), {}
    pre[:, 0] = 1.0
    for L in meta["layers"]:
        x, pre = ref.layer(L, x, pre, shared, rec)
    rel = lambda a, b: float((a - b).norm() / b.norm())
    upd = rel(x_gpu - x_in, x - x_in)
    print(f"blocks {meta['layers']}, {T} tokens:")
    print(f"  stream out    rel err {rel(x_gpu, x):.2e}")
    print(f"  block update  rel err {upd:.2e}  (gate {tol})")
    print(f"  pre mix       max abs {float((mix_gpu[:, :HC] - pre).abs().max()):.2e}")
    K = ref.c["num_experts_per_tok"]
    print(f"  routing margin (top-{K} vs next), min {min(rec['route_gaps']):.2e}")
    print("OK" if upd < tol else "MISMATCH")
    return upd < tol


if __name__ == "__main__":
    if "--layer-check" in sys.argv:
        i = sys.argv.index("--layer-check")
        sys.exit(0 if layer_check(*sys.argv[i + 1:i + 3]) else 1)
    if "--check" in sys.argv:
        sys.exit(1 if crosscheck() else 0)
    if "--engram-golden" in sys.argv:
        i = sys.argv.index("--engram-golden")
        engram_golden(*sys.argv[i + 1:i + 4])
        sys.exit(0)
    print(__doc__)
