# DeepSeek-V4.1-Flash (`deepseek_v41`): the spec ClusterChat implements

Source of truth: `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `8108c1f`, `inference/model.py`,
`kernel.py`, `engram.py`, `convert.py` (MIT). Shapes below are the released ones; the
safetensors headers were read directly (see "Checkpoint layout"). Text only: vision
(`vision.*`, `aligner.*`, `image_*`, `bias_vl`) and the DSpark/MTP head (`mtp.*`, config layers
40–42) are not implemented.

## Shapes

| | |
|---|---|
| hidden `D` | 5120, 40 layers, vocab 129280 (embed bf16, head bf16, untied) |
| attention | 64 q heads, 1 kv head (MQA), head_dim 512 = 448 nope + 64 rope |
| low-rank | `q_lora_rank` 1280, `o_lora_rank` 1024, `o_groups` 8 |
| window | 128 (every layer), compressed KV ratio: L0–1 none, L2–19 ×2, L20–39 ×1 |
| KV owners | 2, 8, 14, 20 (owner serves itself and every later layer up to the next owner; 20 serves 20–39) |
| indexer | sources 2, 8, 14, 20, 24, 28, 32, 36; 32 heads × 128; top-512; candidate source 20: top-2048 blocks of 8 |
| MoE | 384 routed (FP4) + 1 shared (FP8), top-6, inter 2304, sqrtsoftplus, bias for selection, renorm, ×1.5, SwiGLU clamp 10 |
| HC | 4 streams, Sinkhorn 20 iters, `hc_eps` 1e-6 |
| Engram | layers 1, 14; 384,006,168 / 384,016,682 rows × 256 fp8; 3 n-gram sizes (2,3,4) × 8 heads = 24 rows/token |
| norms | RMSNorm, `eps` = 1e-20 everywhere except Sinkhorn |
| RoPE | adjacent (interleaved) pairs over the last 64 dims. Window-only layers (0, 1): θ 10000, no YaRN. Compressed layers: θ 160000 + YaRN (factor 16, orig 65536, β 32/1) |

## Forward pass

Notation: `x` is the HC stream `[T, 4, D]`, `pre` is `[T, 4]`.

```
x   = embed(ids) repeated over 4 streams;  pre = [1,0,0,0]
for L in 0..39:
    if L in {1,14}: x = engram(x, hash_ids[L])
    # attention sub-block
    (a_pre, a_post, a_comb) = hc_mixes(x, hc_attn_*)
    h   = rmsnorm(Σ_s pre[s]·x[s], attn_norm)            # uses `pre` from the PREVIOUS sub-block
    o   = attention_L(h)
    x   = a_post[s]·o + Σ_r a_comb[r,s]·x[r]              # comb[r][s]: r = residual stream in, s = stream out
    # FFN sub-block
    (f_pre, f_post, f_comb) = hc_mixes(x, hc_ffn_*)
    h   = rmsnorm(Σ_s a_pre[s]·x[s], ffn_norm)
    x   = f_post[s]·moe_L(h) + Σ_r f_comb[r,s]·x[r]
    pre = f_pre
logits = head(rmsnorm(Σ_s pre[s]·x[s], norm))
```

The `pre` coefficients are one sub-block behind, so **4 floats per token cross every layer
boundary**: the mesh row is `4·D + 4` wide.

### hc_mixes (kernel.py `hc_split_sinkhorn`)
```
m    = (hc_fn[24, 4D] · flat(x)) · rsqrt(mean(flat(x)²) + 1e-20)     # one statistic over all 4D
pre  = sigmoid(m[0:4]·sc[0] + base[0:4]) + 1e-6
post = 2·sigmoid(m[4:8]·sc[1] + base[4:8])
C    = m[8:24]·sc[2] + base[8:24]   viewed [4,4] (row j = m[8+4j .. 8+4j+3])
C    = softmax_rows(C) + 1e-6;  C /= (colsum + 1e-6)
repeat 19×: C /= (rowsum + 1e-6); C /= (colsum + 1e-6)
```

### Attention (layer L, ratio r = compress_ratios[L])
```
qr = rmsnorm(wq_a·h, q_norm)                      # [1280]
q  = wq_b·qr → [64, 512];  rope(q[..., 448:], pos)
kv = rmsnorm(wkv·h, kv_norm) → [512];  rope(kv[448:], pos)   → window ring slot pos % 128
if r: compressed entries come from the owner's store (see Compressor), selected by top-k
o  = sparse_attn(q, [window kv ++ selected compressed kv], sink, scale 512^-0.5)
rope⁻¹(o[..., 448:], pos)                          # conjugate rotation, query position
o  = view [8 groups, 4096];  y_g = wo_a[g] (1024×4096) · o_g;  out = wo_b (5120×8192) · concat(y)
```
K and V are the same 512-vector (MQA latent). **Sink softmax**, per head `h`:
`p_j = exp(s_j − M) / (Σ_j exp(s_j − M) + exp(sink_h − M))`. `M` is the max over real scores
only, the sink adds probability mass to the denominator and has no value row. Invalid
indices (−1) are excluded.

Window selection: query at position `t` sees positions `max(0, t−127) .. t`.

### Compressor (owner layers only)
- `r = 2` (L2, 8, 14): `kv = wkv·h`, `g = wgate·h` (both bf16 weights, computed in f32, 5120→512). Group `j` = tokens
  `2j, 2j+1`: `latent_j = rmsnorm(Σ_i kv_i · softmax_i(g)_i, norm)`, elementwise softmax over
  the group, per channel. The group is emitted once complete; a partial group waits as decode state.
- `r = 1` (L20): `latent_t = rmsnorm(wkv·h, norm)`.
- Compressed KV row = `latent_j` with rope on `[448:]` at position `j·r` (compressed freqs).
- Index key row (owner's indexer) = `rope(rmsnorm(wk·latent_j, k_norm))` on `[64:]`, at
  position `j·r`. It uses the **pre-rope** latent, so it is computed before the KV rope.
- Entry `j` becomes visible to query `t` when `j < (t+1) // r`.

### Indexer (source layers)
```
qi = wq_b_idx·qr → [32, 128];  rope(qi[..., 64:], t)
w  = weights_proj·h · (128^-0.5 · 32^-0.5)                              # [32]
score_j = Σ_h relu(qi_h · k_j) · w_h      for visible j, else −inf
L20 (candidate source): blockscore_b = max_{j in block b of 8} score_j; the block with
    the query's newest entry ((len−1)//8) is pinned +inf; keep top-2048 finite blocks
L24/28/32/36: score_j = −inf outside the kept blocks of L20 for the same query
top-k = min(512, len) by score, unreachable → −1
```
Non-source layers reuse the indices of the most recent source layer (top-k is per query
token, not per layer). L3–7 use L2's, L9–13 use L8's, …, L37–39 use L36's.

### MoE
```
s   = sqrt(softplus(gate·h))     (f32, 384)
idx = top6(s + bias);  w = s[idx] / (Σ s[idx] + 1e-20) · 1.5
y   = shared(h) + Σ_k w_k · expert_idx_k(h)
expert(h) = w2 · (silu(min(w1·h, 10)) · clamp(w3·h, −10, 10))        # same clamp on shared
```

### Engram (L1, L14), applied to the stream before the block
- Token map: every vocab id → compressed id (99,092 classes). The tokenizer's decode of the id
  is normalized by NFKC → NFD → strip accents → lowercase → collapse `[ \t\r\n]+` to " " →
  strip, where a token that is exactly " " stays " ". Ids whose decode contains U+FFFD are keyed
  by their raw token string. Classes are numbered in first-seen id order. **Check:** the class
  count must equal `engram_compressed_vocab_size`.
- Hash: `tok[0..3]` = compressed ids at `t, t−1, t−2, t−3`, with `pad = map[2]` before the start.
  `mul[L][k] = 2·rng(10007·L).integers(0, (2^63−1)//99092//2, 4) + 1` (numpy PCG64). Roll with
  `v = tok0·mul0`, then for n = 2..4: `v ^= tok_{n−1}·mul_{n−1}` (int64) and
  `id[n][h] = v mod prime[L][n][h] + offset`.
- Primes: for each layer in order, for each n-gram size, for each head, take the next unused
  prime above 15,999,999 (one global "seen" set). Offsets are cumulative over the layer's 24
  primes, flattened in (n, h) order.
- Rows: `e = fp8row · 2^(scale_e8m0 − 127)` per 32. The 24 rows are concatenated (6144) and
  `kv = wkv·e` (6144 → 25600) splits into `key[4][5120]` and `value[5120]`. Then
  `dot_s = Σ_d x_s·(q_w·k_w)_s·key_s · rsqrt(mean x_s²+ε)·rsqrt(mean key_s²+ε) / √5120`,
  `gate_s = sigmoid(sign(dot)·sqrt(max(|dot|, 1e-6)))`, and `x_s += gate_s · value`.

## Numerics (ClusterChat vs the release)

The release fake-quantizes activations: FP8 before every FP8 GEMM, FP4 (block 16, e4m3 scale)
on compressed KV, FP4 (block 32) on index q/k, FP8 on the window KV. **We don't do this.**
Activations stay f32. KV goes into our int8 pages, dense FP8 weights are requantized to Q8
(group 64) at ingest, and routed experts stay MXFP4. The tiny oracle runs the reference with
fake-quant **off**. Expect small drift against the release. Spot-checking a real layer
(runbook) is the gate on whether that drift matters.

## Checkpoint layout (read from the headers)

- 48 shards. Shard 00002 holds `embed` (bf16), shards 00003–00042 hold one layer each
  (~7.4 GB: dense + all 384 experts), 00043 holds `head` + final `norm`, and 00044–00046
  hold the MTP/DSpark layers (unused). Shards 00047 and
  00048 are the **Engram tables** of L1 and L14 (~101.5 GB each). Shard 00001 is vision.
- Dense linears: `weight` F8_E4M3 `[out, in]` + `scale` F8_E8M0 `[out/32, in/32]`.
- Routed experts: `weight` "I8" `[out, in/2]` = packed e2m1, **low nibble = even element**,
  using the table `[0, .5, 1, 1.5, 2, 3, 4, 6, −0, −.5, …, −6]`. Each has a `scale` E8M0
  `[out, in/32]`, i.e. 18,800,640 B per expert (w1, w2, w3).
- Within a layer shard, the tensors are sorted by name. **All 1,152 expert scales come before
  all 1,152 expert weights**, so one expert is two ranges. A slice converter therefore streams
  the shard in large sequential pieces, not per tensor.
- Engram: `embed.weight` F8_E4M3 `[rows, 256]` at offset 0, then `embed.scale` E8M0
  `[rows, 8]`. A lookup is a 256 B read plus an 8 B read.
- f32: `attn_sink`, `gate.bias`, `hc_*`.
  bf16: norms, `gate.weight`, every compressor `wkv`/`wgate`, indexer `wk`/`weights_proj`, Engram
  `q_weight`/`k_weight`, `embed`, `head`. `wo_a` ships as FP8.

## Prompt format

`encoding/encoding.py` is authoritative (`chat_template.jinja` is reference only):
`<｜begin▁of▁sentence｜>`, `<｜User｜>…<｜Assistant｜>`, then `</think>` (non-thinking) or
`<think>` (thinking), with the turn ending `<｜end▁of▁sentence｜>`. Thinking mode adds a
reasoning-effort system line. bos 0, eos 1, pad 2.

## Reference and oracle

- `tools/dsv41_ref.py`: pure-torch CPU port of `inference/model.py` with the numerics above.
  `--check` cross-checks the components shared with transformers' `deepseek_v4` (Sinkhorn mHC,
  sqrtsoftplus + bias routing, clamped SwiGLU, sink softmax) and the FP8/FP4 format round trips.
  `--engram-golden` writes `oracle/dsv41-engram-golden.json` from the real tokenizer: 99,092
  classes, token-map sha256, primes, offsets, multipliers, and rows for a sample text. The
  primes sum to exactly `engram_num_embeddings`.
- `tools/dump_tiny_dsv41_oracle.py`: a 10-layer tiny model in the **release storage format**
  (`weights/.hf-tiny-dsv41/`, release key set + `quantization_config`, one layer per shard and
  the Engram tables in their own shards, as the release does) and `oracle/tiny-dsv41/`.
  Rows are `block_NN_out` `[T, 4·hidden]`, plus `block_NN_pre` `[T, 4]`, `compressed_NN`,
  `select.json` (top-k sets, candidate blocks, experts) and `engram_ids.json`.
  Seeds are searched until the routing, index top-k and candidate boundaries all clear their
  margins. The index has 8 heads because with 2, a quarter of entries tie at relu 0. Expert
  gate/up projections are loud enough that the SwiGLU clamp actually clips.
- `tools/dsv41_official_check.py`: runs the **release's own `model.py`** on that checkpoint, with
  only `kernel.py` swapped for torch, and diffs every block, `pre`, the logits, and 20 steps of
  its real incremental decode against the oracle. All agree to ≤ 3e-6. A mutation test
  (no candidate mask, no Engram, no sink, no router bias, no clamp, 1 Sinkhorn iteration, no
  YaRN) moves the logits by ≥ 4e-3 each. The one exception is clamping the gate from below,
  which is numerically inert (silu(−10) ≈ −4.5e-4).
- The engine's tiny verification should run on an **f32** conversion (FP8/FP4 dequantize into
  f32 exactly), like the other tiny oracles. Q8 requantization of the dense weights is a
  production setting, not part of this gate.

## Online conversion (`web/hf/`)

Each peer converts its own slice straight from the HF CDN; `tools/convert_hf.py` does not handle
this family. `web/hf/dsv41.js` holds the config checks, the per-layer tensor diff and the
manifest. `config.js` accepts `quantization_config` only for this family and only as the
release's exact `{fp8, dynamic, [32,32], ue8m0, fp4}`, and accepts this family's keys only for it.
`repo.js` treats the release as the original, not a re-quantized copy.

- **Files:** `client.bin` (`wte`, `norm`), `lm_head.bin`, `block_NN.bin` and
  `block_NN.experts.bin`. Dense FP8 linears are dequantized by their 32×32 blocks
  (`safetensors.js`) into the build's dtype: q8 requantizes them, f32 keeps them exact. A q8 build
  keeps `hc_*_fn`, `router`, `comp_wkv`/`comp_wgate`, `idx_wk`, `idx_weights` and
  `engram_q`/`engram_k` in f32. `gate.bias_vl` (image tokens only), the vision tower and the
  `mtp.*` layers are dropped.
- **Experts:** stored dtype `mxfp4` in every build. A record is gate (w1) | up (w3) | down (w2),
  each holding its packed nibbles (low nibble = even element, so a u32 holds 8 in order) followed
  by one e8m0 byte per 32 along K, copied unchanged. A record is 18,800,640 B, already 4 KiB
  aligned. The pieces a stretch of records needs are sorted by shard offset and merged into
  ≤ 32 MiB range requests, planned 128 MiB at a time and fetched one window ahead. A real layer
  takes 405 requests (17 MiB mean, ≤ 251 MiB in flight) instead of 2,304.
- **Engram:** not converted. `manifest.engram.tables[]` gives each table's shard, byte offset and
  size, for both its rows and its scales (shards 47/48, rows at offset ~670 B). The manifest also
  carries `primes`, `offsets` and `multipliers`. `web/engram-params.js` derives these with a port
  of numpy's SeedSequence + PCG64 + Lemire draw, checked against the golden, and the converter
  refuses a table whose bucket sum differs from its row count.
- **Checks:** `tools/dsv41_convert_check.py <hf dir> <converted dir>` rebuilds every tensor
  independently (dsv41_ref dequant, then convert_hf's `quantize_q8`). It requires byte equality,
  a raw copy for experts, and exact Engram positions; all 718 tensors of the tiny model match.
  `node tools/hf.test.mjs` converts a JS fixture with the release layout (24 experts in string
  order, every layer kind) against golden hashes. `node tools/hf.test.mjs --golden deepseek-v41`
  records those hashes only after the Python check passes. `node tools/hf-convert.mjs --model
  deepseek-ai/DeepSeek-V4.1-Flash-1214 --check` describes the real release from its headers:
  82 files, 298 GB as q8 (blocks 175–361 MiB resident).

## Kernels (`web/model/kernels-dsv41.js`)

Tests are in `web/dev/kernels-dsv41.test.js`. They are part of `runAllTests`, so every peer runs
them at startup and `tools/kernels.gpu.mjs` runs them headless. Each kernel is tested in every
build the device has (subgroups or workgroup memory, f32 or integer activations, f32 or f16
stores) against CPU references written from this spec. A batched row must equal a one-row call
bit for bit. The designs follow llama.cpp, which runs this model (`src/models/deepseek41.cpp`,
ggml-webgpu and ggml-vulkan shaders).

| kernel | design | RTX 3060 laptop, decode, GPU time |
|---|---|---|
| `moe_gus_fp4` / `moe_dnc_fp4` + `moe_combine` | ggml-webgpu `mul_mat_id_vec` (MXFP4): 64 threads, 2 per 32-value block, 4 / 8 rows per workgroup; down per slot, then a slot-ordered combine. Optional MMVQ build (`dot4I8Packed` on q8 activations), no faster here because the kernel is bandwidth-bound | 275 µs at 273 GB/s / 198 µs at 190 GB/s (peak ~336; the q8 GEMV reaches 227) |
| `moe_route_sqsp` | order-total keys (as `moe_route`), sqrt(softplus) + bias for selection | — |
| `hc_pre` (2 dispatches) | the mix projection, RMS scale and Sinkhorn (ggml-vulkan `dsv4_hc_comb`) fused with the collapse and its RMSNorm (`dsv4_hc_pre`), over 64-wide slices of D, then a per-token finish | 19.7 µs (`rmsnorm` 5120: 9.8) |
| `hc_post` | `dsv4_hc_post` | 1.3 µs |
| `index_scores` | one thread per key, a sum per head in registers, the query read as broadcasts. 11× faster than llama.cpp's tiled `lightning_indexer` for one query, level with it from 8 to 256 queries | 144 µs at 64K keys (f16) |
| `topk_radix` (+ `block_max`, `keep_bits`) | `topk_radix_select`: 8-bit radix passes, run-length-combined histograms, Hillis-Steele scans. Compaction by prefix sums, so indices come out ascending (llama.cpp argsorts afterwards) | 23 µs at 4K, 69 µs at 16K, 259 µs at 64K → 512 |
| `sparse_attn` (+ reduce) | flash decoding over the gathered rows (window ring, then the selected compressed rows, as llama.cpp's gather path). 4 heads per workgroup share every row (MQA), 4-row tiles, 64-row chunks folded in order. Split (decode) and fold (prefill) give the same bits | 61 µs for 64 heads × 512, 640 rows (f16 stores) |
| `grouped_gemv` | the q8 GEMV's lane layout with a group offset (O-LoRA `wo_a`) | 222 GB/s (q8 GEMV: 227) |
| `rope_pairs`, `comp_pool`, `engram_gate`, `store_rows`, `swiglu_clamp`, `quant_x32` | elementwise / one reduction; the RoPE table is built on the CPU in f64, checked against `dsv41_ref` angles | — |

Three findings on Dawn with Vulkan on NVIDIA (Linux, 2026-12). Each one cost a wrong result
before it was found:
- A `var` declared without an initializer inside a loop body kept its value across iterations.
  Accumulators are zeroed by hand.
- Shuffles of a dynamically indexed private array summed only within 16-lane halves. The
  attention tile is unrolled into named values.
- Arithmetic on infinities was not honoured: `exp(-inf - m)` came back nonzero. The softmax uses
  a finite floor (−3e38) and explicit zero weights. `-inf` is only stored and compared as bits.

Every build without subgroups stays within WebGPU's default 16 KiB of workgroup memory. Reductions
go through the tree 8 values at a time, and the indexer stages exactly 16 KiB at 32 × 128.
Subgroups and the adapter's full limit only select faster builds.

Also: one-workgroup kernels cost ~10 µs of GPU time on that laptop, so wall-clock timings of
small dependent dispatches mostly measure submission. Measure with timestamp queries. Chrome's
ANGLE/Vulkan there has no `shader-f16`, so browser peers keep f32 KV stores.

Not done yet: a token-grouped expert GEMM for prefill (llama.cpp's tiled `mul_mat_id`). Today a
prefill chunk runs the decode mat-vec once per (token, slot), reading each expert's weights once
per token that routes to it.
