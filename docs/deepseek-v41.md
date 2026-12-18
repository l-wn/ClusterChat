# DeepSeek-V4.1-Flash (`deepseek_v41`): the spec ClusterChat implements

Source of truth: `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `8108c1f`, `inference/model.py`,
`kernel.py`, `engram.py`, `convert.py` (MIT). Shapes below are the released ones; the
safetensors headers were read directly (see "Checkpoint layout"). Text only: vision
(`vision.*`, `aligner.*`, `image_*`, `bias_vl`) is not implemented. The DSpark/MTP head (`mtp.*`,
config layers 40–42) is converted (`mtp.bin`, see "Conversion") but not yet run
(HANDOFF-dsv41-mtp.md S2+).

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
  hold the DSpark stages `mtp.0`–`mtp.2`. Shards 00047 and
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
  It also carries a **DSpark drafter** (`mtp.0`–`mtp.2`, release names and dtypes, one shard
  each after head/norm): block 3, targets 7–9, 8 experts top-2, Markov rank 32, noise id 258,
  from its own RNG so every backbone file is unchanged. Its Markov head holds 3 in 4 of the
  greedy walk's bigrams, so drafts get accepted 0–3 deep. `dspark.json` + `dspark_*.npy` hold
  the drafts (ids, logits after the Markov bias, confidence, stage streams) for the prompt and
  each of the 20 walk steps, from `dsv41_ref.draft`; `dsv41_official_check.py` runs the
  release's `forward_spec` against them.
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
  `engram_q`/`engram_k` in f32. `gate.bias_vl` (image tokens only, also the stages') and the
  vision tower are dropped.
- **DSpark drafter** (when `dspark_block_size` > 0; optional: an incomplete one is skipped with a
  warning). `mtp.bin` holds every stage's dense tensors named `mtp.<s>.<name>`: a window-only
  block's names (`dsBlockShapes` without compressor, indexer or Engram; `router` [128, D]), plus
  `mtp.0.main_proj` [D, 3D] (q8) and `mtp.0.main_norm`, and on the last stage `norm`,
  `markov_embed` / `markov_head` [V, 256] (q8, like `wte`/`lm_head`) and `confidence`
  [1, D + 256] (f32 in every build). Each stage's 128 routed experts are `mtp.<s>.experts.bin`
  (`manifest.experts['mtp.<s>']`, block record layout). `manifest.mtp` = `{ file: 'mtp.bin',
  draft_vocab: V, dspark: { stages, block_size, noise_token_id, target_layers, markov_rank,
  n_routed_experts, top_k, window, prefix[], experts[] } }`; loader.js gives `d.mtp.dspark`. Real
  sizes: mtp.bin 658 MiB, 3 × 2,295 MiB of experts. Files convert on demand, so only the peer
  that loads the drafter (the head peer, which also holds the target layers 37–39) reads
  shards 44–46. split.js prices it on the head position (`mtpBytes`).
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
  a raw copy for experts, and exact Engram positions; all 860 tensors of the tiny model match
  (718 backbone, the rest DSpark).
  `node tools/hf.test.mjs` converts a JS fixture with the release layout (24 experts in string
  order, every layer kind) against golden hashes. `node tools/hf.test.mjs --golden deepseek-v41`
  records those hashes only after the Python check passes. `node tools/hf-convert.mjs --model
  deepseek-ai/DeepSeek-V4.1-Flash-1214 --check` describes the real release from its headers:
  86 files, 306 GB as q8 (blocks 175–361 MiB resident; 82 files and 298 GB without the drafter).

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

## The forward pass (`web/model/dsv41.js`), Engram host side, tokenizer and prompt

- **`dsv41.js`**:
  - Dims and block shapes come from the manifest (`loader.js` attaches them as `d.ds`; experts
    load as `mxfp4` tables).
  - Per session there are window rings, plus, for each owner layer, its compressed-KV and
    index-key stores and the ratio-2 compressor's carried rows.
  - Per pass, scratch holds the index top-k and the candidate mask; later layers reuse both.
  - `dsLayer` order: Engram, `hc_pre`, attention (compressor at owners, indexer at sources),
    `hc_post`, `hc_pre`, MoE (shared expert plus routed MXFP4), `hc_post`.
  - The FFN's mix rows are the next layer's `prev`, the 4 floats per token that will cross a mesh
    hop.
- **Oracle check:** `node tools/verify.gpu.mjs tiny-dsv41` (`web/dev/verify-dsv41.js`, f32
  conversion, f32 stores). Every block's stream and pre mixes agree to ≤ 4.1e-6, the logits to
  4.7e-6, and the next token matches. A prefill in chunks of 7, 6, 11 gives the one-pass logits
  exactly. Incremental greedy decode matches 20/20. Engram rows are read by HTTP range from the
  release-format shards.
- **q8 has no oracle target.** The tiny model's routing margins (3e-3) are below q8's noise.
  `dsv41.html?bisect=<q8 dir>` swaps layer 0's tensors one at a time: each moves it ~0.5%, and
  none is broken.
- **`web/engram.js`:** the compressed token map from `tokenizer.json` equals the reference's
  (99,092 classes, sha256), the hash equals the golden rows, and rows go through a reader and
  an LRU (`tools/engram.test.mjs`). Traps:
  - Raw-token keys share the key space with normalized texts (byte 0xB7's token "·").
  - `TextDecoder` must keep a leading BOM.
  - Lowercase one code point at a time, as Rust does.
- **Tokenizer:** chained `Split` steps are applied in turn and keep the text between matches.
  An empty normalizer `Sequence` is a no-op. 14 cases match HuggingFace exactly
  (`oracle/dsv41-tokenizer-cases.json`).
- **Prompt:** format `deepseek_v41` in `web/prompt.js`, detected from the chat template. It
  matches `encoding.py` + `tokenize_prompt` token for token for chat and thinking, with and
  without a system prompt, over two turns (`oracle/dsv41-prompt-cases.json`).

## The mesh (M5)

- **Peer boundaries:** any block boundary. A hop carries the state its blocks read from upstream
  in the side payload below, so placement, claims, growth and hop exits need no rule of their own.
  On 3090s (22 GiB usable), 14 peers of 3 blocks hold every expert in VRAM
  (`node tools/dsv41-budget.mjs --usable 22 --sessions 8 --peers 14`).
- **Side payload** (`web/model/dsv41-side.js`): what a hop carries besides the
  `[T, 4*D + 24]` f16 boundary rows (stream plus FFN mix row).
  - Upstream owners still read downstream: their new compressed-KV and indexer-key rows
    (`j0 .. j0 + n` for the job's tokens), as f16.
  - The candidate source's block mask, one row per token, when a later masked source reads the
    same owner's store.
  - The index top-k, `index.topk` ids per token, when the first compressed
    block after the hop reuses a source before it (`topkSourceAt`): u16 while every id fits
    (`topk16: true`, 1 KiB on the release; always below a 64k-row store), else i32.
  - `net.js` frames it 4-byte aligned after the rows. The header carries `side: { owners: [{ o,
    j0, n }], keepWords, topk, topk16? }` plus the byte lengths `pack` stamps. `PROTOCOL` is 8.
- **Bytes per hop at the release's dims** (D = 5120, ctx 16k; `split.js` `wireRowBytes`,
  `dsSideRowBytes`): a boundary row is 41008 B at f16 (4 × 5120 + 24 values), 21786 B as q8
  (opt-in `wire: 'q8'`, docs/architecture.md "Wire format"). The side adds up to 2560 B per row
  (owner 20's compressed row and indexer key 1280, the mask 256, the u16 top-k 1024; it was
  3584 with an i32 top-k). A 64-row prefill chunk is ~2.66 MiB at f16 and ~1.49 MiB at q8.
  The prefill window is sized in bytes (`route.js` `FILL_BYTES` = 6 MiB: 2 chunks at f16, 4 at
  q8), and a full link paces jobs instead of refusing them `busy` (net.js `send`'s `pace`). The
  S5 phase 2 outage (E21 on a link holding 6.3–7.3 MiB) had 4 chunks of ~2.7 MiB in flight.
  q8 stays opt-in: on tiny-dsv41 it is not greedy-identical to the one-peer reference (3x1: 6 of
  8 replies identical, the others diverge from token 2 and token 20; 8x1, seven quantized hops:
  0 of 8, prompt 0 diverging at token 12). f16 matches the reference in every row (3x1, 8x1;
  plain, `--spec`, `--spec --pipelined`). Pacing gate: `mesh.gpu.test.mjs --only 3x1 --long
  --high-water 65536` passes with 206 jobs paced; with `--no-pace` all 8 turns fail `busy`.
  - The boundary log keeps the side at absolute positions; `log.sliceSide(past, n)` gives a
    replay chunk's side, so local repair (`route.js` `replay`/`repair`/the `err` fix) rebuilds a
    replacement peer. Boundaries at or below the last Engram block rebuild from the enqueuer
    instead, since a replay carries no ids.
- **Tests:**
  - `tools/dsv41-side.test.mjs`: what crosses each boundary of the release, the wire round
    trip, refusals, and the log's re-chunking for replay.
  - `tools/net.test.mjs`: side framing through fragmentation.
  - `tools/stage.test.mjs` bucket 08: a hop into a consumer refuses a missing side; a decode
    hop ships one new row; and a replacement rebuilt from the log takes the next live job.
  - GPU: `node tools/mesh.gpu.test.mjs --weights weights/tiny-dsv41 --source
    raw:/weights/.hf-tiny-dsv41:f32 --only <row>`. 3x1 (`[0,4) [4,8) [8,12)`, top-k across the
    first hop), 8x1 (top-k across 4, 7 and 9), 10x2deep, drop and offloaddisk match the
    one-peer reference token for token.
  - On this model the matrix's "different prompts produce different replies" check fails: the
    random tiny model gives two prompts the same reply. "A different prefix changes the reply"
    passes.

## Speculation: verify and W-deep rollback (S3, `stage.js` `#ds*`)

- **Verify jobs** run on the DeepSeek path as on the others: a job with `drafts` (ids = the last
  token and the drafts, at most `SPEC_COLS` = 8 rows) has the head sample every row (`#finish`'s
  `head && verify`), and the session's next job starts at `past + kept`. There is no replay slot
  (`#specSlot` is never called) and no offload refusal: an offloading Runner verifies too
  (decision (b); `pickDepth` prices it).
- **Rollback is W-deep (W = `DS_SPEC_DEPTH` = 16, the Runner's `specDepth`).** Any job may start
  up to W rows below the session's frontier; its `past` is the rewind command, on every peer.
  Per-session state, audited against "the read set at P is a function of P":
  - window ring: slot `pos % ring`, read by positions `pos .. pos + window - 1`. The ring has
    `max(tMax, W)` slots past the window, so a restart's window was not overwritten by the
    rejected rows, and the restart rewrites theirs before anyone reads them. No snapshot.
  - compressed KV and indexer keys: row j is first read at `(j + 1) * ratio - 1`
    (`index_scores` visibility), the position that writes it. No snapshot, at any ratio and
    any depth.
  - the ratio > 1 compressor's carry (`pend`, `pendN`): not position-addressed. Every pass also
    stores its raw kv and gate rows at `pos % (W + ratio)` (`ck`, the checkpoints, f32, two
    small `store_rows` in the pass); a rewind to `start` sets `pendN = start % ratio` and copies
    the rows of `[start - pendN, start)` back (`dsSeek`, in the job's own pass, no readback).
  - per pass only (no carry): index scores and top-k, the candidate mask, `main_hidden`.
  - Engram rows come from the job's ids; the boundary and side logs are position-addressed and
    their `len` follows each job's `past + T` (a rewind truncates them).
  - The DSpark drafter's rings are written for committed rows only (`dsDraftAdvance` over the
    kept rows), so they need no rollback.
- **Refusals** change nothing and say so: a rewind deeper than W, or to or below the settled
  watermark, throws `deep` ("no longer cached", counted cold and in `counts.deepRewind`). A job
  carrying `cpos` settles positions `<= cpos`; one carrying an `epoch` older than the session's
  newest is refused `fenced` (+`stale`). A head-fed (`auto`) job behind the frontier is still a
  stale duplicate.
- **Gates** (`node tools/verify.gpu.mjs tiny-dsv41`, section 5; `tools/stage.test.mjs` bucket 08):
  - 111 one-row frames with 9 rewinds of 1–16 rows (6 onto the position that completes a
    ratio-2 group, the rest onto group starts; 16 > window 8) give the sequential decode's
    logits bit for bit, also with every slot the rejected frames wrote NaN-poisoned. Leaving
    any one restored region unrestored (kv carry, gate carry, carry count) or the window ring
    without its slack breaks it; a 17-deep rewind is refused.
  - A T-row verify's rows equal one-row decode bit for bit, T = 2..8, at index top-k 4, 16 and
    32 (`topk_radix` writes ascending index order in both paths, `sparse_attn` split and fold
    fold the same chunks in the same order). **Real weights (top-k 512) must be re-checked
    in S5**: the tiny model's stores hold at most ~90 rows.
  - Greedy with speculation equals plain greedy for 61 tokens: DSpark drafts (block 3 and 7),
    forced wrong drafts (zero accept) and the plain run's own tokens (full accept, 6.6 of 7).
- **Cost (tiny model, RTX 3060 laptop):** the checkpoint rows read ~36 µs per pass at
  kernel-level timing (two dispatches, each at its launch floor); a 16-deep seek's restore
  ~35 µs. Verify pass GPU time 3.8 ms at T = 1 to 4.9 ms at T = 8.

## Speculation: DSpark drafting on the head peer (S4, serial)

- **Placement rule** (`split.js dsparkSpan`): the drafter lives on the peer holding the head and
  every target layer, positions `[min(target) + 1, N)` (`[38, 42)` on the release, `[8, 12)` on
  the tiny model), so one pass computes `main_hidden` and samples. `engine.js #maybeDspark` loads
  it there (after the claim fills, after a reload, and once growth covers the span; a growing
  head holder short of the span grows left first, `#dsparkLeft`). Anywhere else, or past the VRAM
  limit, it says why and speculation drafts from the chat only (n-gram lookup). Upstream,
  `route.js plan()` prefers exits at or before the span over ones that hand the line's last
  peer a cursor inside it, when that costs no extra hop. The drafter's own embedding copy (the
  head peer rarely holds position 0) is priced in `mtpBytes(…, { wte: true })` (~660 MiB at q8)
  and `tools/dsv41-budget.mjs`; a per-draft row gather was not worth a round trip.
- **Runner** (`stage.js attachDspark`, `#dsAfter`): every job that crosses all the target layers
  and reaches the end of the line (prefill chunk, last chunk, plain decode, replay) advances the
  session's rings (`frame.dc`) in its own pass; a verify advances over its kept rows after
  sampling. A loop job with `loop.spec` then drafts one block (`loop.block`, else the Runner's
  `dsparkBlock`, the trained size; ≤ `SPEC_COLS - 1`) after the sampled token in a second
  submit, before the next pass. A session whose rows skipped this peer's target layers stops
  drafting until it restarts at 0 (`dc.fed`).
- **Reply:** the head's result carries `mtp` (draft ids) and `mtpConf` (confidence per position);
  both stay on the head peer. `route.js feed()` takes DSpark's block first (cut at the first
  position under `loop.conf`, default none), else n-gram lookup, capped by `pickDepth`. The
  `tok` answer to a verify carries `spec: { k, acc, src, conf }`; `profile.js specSummary` gives
  tokens per pass, acceptance by position, and `[position, confidence, accepted]` pairs (S5).
- **Knobs:** generate options `specConf`, `specBlock` (carried in `loop`); Engine `dspark`,
  `dsparkBlock` (`?mtp=1&dsblock=N` on the dev harness; the CLI loads the drafter).
- **Gate:** `node tools/mesh.gpu.test.mjs --weights weights/tiny-dsv41 --source
  raw:/weights/.hf-tiny-dsv41:f32 --only 3x1 --spec` (and 8x1): `--spec` keeps the span on the
  last peer of a chain and prints tokens per pass.

## Speculation: pipelined (S4b, `route.js` pipeStep, `stage.js` #dsPrepare / #dsPipeFinish)

Ported from leyten/shard's `coordinate_dspark_pipelined` (Apache-2.0; their
`docs/V4_PIPELINED_SPEC.md` §9). Opt-in: generate option `pipelined` with `spec`
(`--pipelined` on `clusterchat connect`, `--spec --pipelined` on
`tools/mesh.gpu.test.mjs`). Off, nothing changes: no `epoch` on any job, so every
check below is skipped and the serial S4 path runs as before.

- **Who is the coordinator.** The head peer: it holds the drafter (`dsparkSpan`) and
  closes the loop, so the coordinator, the accept rule and the drafter are one peer.
  The enqueuer receives the committed stream as a chain of plain one-token answers
  (`streams`/`accept()` unchanged). Only DeepSeek V4.1 runs it (W-deep rollback);
  with a penalty, on a PLE checkpoint or on another model the loop falls back to the
  serial path (`pipeOpen` → `{ serial: true }`).
- **The round.** The opener (the prompt's last chunk, carrying the loop's first epoch
  `loop.id * 2^20`) commits m at c0 and returns a block drafted after it. The head
  streams `[m] + block` as one-row frames at c0, c0+1, … (each its own job to the
  entry, `auto`, `ids: [t]`), without waiting, at most W in flight (W = block + 1 by
  construction, `pipeDepth` caps it, ≤ `DS_SPEC_DEPTH`). On the answer for the frame
  at `pos` (sample m, the token at c = pos+1): nothing streamed at c → stream
  `[m] + block`; the frame at c carries m → accepted, and only if in-flight has fallen
  to the refill floor (`pipeFloor`, default 1 = drain-only) does the block stream past
  the deepest frame; another token → cancel: epoch+1, forget everything past pos,
  stream `[m] + block` from c (its `past` is the rewind command on every peer). Every
  reply token is a committed frame's sample, so the reply is plain decoding's.
- **Accept rule on the head Runner** (`cache.pf = { cfront, mfront }`): the frame at q
  is committed iff `q == cfront + 1` and its id is `mfront`. A rejected frame does not
  move `cfront`, so everything behind it fails too. Only a committed frame advances the
  drafter (one row, in its own pass); the coordinator cross-checks the Runner's `acc`
  and hands the loop back (`nospec` err → the enqueuer re-sends plain) on a mismatch.
- **Lazy drafting** (shard's `_hints`): a frame whose reply provably cannot be the one
  the round refills from carries `dnxt` (the token streamed after it); the deepest frame
  of a floor-1 burst carries `dprev` (dereferenced on the head: the first draft of the
  block the frame before it returned). A hinted committed frame drafts only if its sample
  disagrees, in a second submit after sampling. An unhinted committed frame drafts in its
  own pass when greedy (`argmax_rows` → `dsDraft` with a GPU token, `dsDraftCopy` into the
  same submit, its readback mapped alongside the logits'); the block is used only if the
  token it was drafted after equals the sample. `pipeLazy: false` drafts on every
  committed frame.
- **Wire (PROTOCOL 7).** Frames carry `epoch`, `cpos` (= c − 1: positions ≤ cpos are
  settled; the deepest rewind possible is to c), their id to the end of the line, `dnxt`
  / `dprev`, and `loop.pipe` (`floor`, `depth`, `lazy`, `test`). A peer whose session has
  seen a newer epoch refuses the frame in `#dsSeekPlan` before touching anything; route.js
  passes it on along the session's cut with no payload, marked `fenced`, and every later
  peer passes a `fenced` frame on without running it; the head counts it (`stale`,
  `fenced`). A non-`auto` job opening a newer epoch also lifts the settled watermark. A
  pipelined frame may queue `specDepth + 1` deep per session (`MAX_SESSION_QUEUE` is 8).
- **Several frames of a session in flight.** The coordinator's state is per position
  (`sent`). A hop's ack wait and repair job follow the latest frame: on an ordered,
  reliable channel the latest frame's ack covers every earlier one, and a local repair
  replays the boundary log through the latest frame's `past` and re-sends it, covering
  earlier rows. Their answers never come; the coordinator sees an answer of the current
  epoch past its frontier and restarts from the frontier (`restarts`).
- **Block size.** Pipelined frames lift the serial `SPEC_COLS − 1` clamp: `attachDspark`
  sizes the drafter for `max(SPEC_COLS − 1, blockSize, trained)`, so `dsblock=8` runs.
- **Instrumentation** (each committed `tok` carries `pipe`; `profile.js pipeSummary`):
  `maxInflight`, `meanInflight`, `inflightTimeAvg`, `frames`, `framesPerToken`,
  `cancels`, `g` (tokens per cycle), `accepted`, `byDepth`, `stale`, `fenced`, `drafts`,
  `restarts`, `topups`, `draftMs` (second-submit drafts), per-peer ms. mesh.gpu prints them.
- **Test hooks** (`opts.pipeTest`, through `loop.pipe.test`; mesh.gpu flags):
  `oracle` (the reference reply) with `force: 'oracle' | 'wrong'` or `wrongMod: [k, j]`
  replaces drafts (full accept / zero accept / cancels at chosen positions); `eos: K`
  takes reply token K as end-of-text; `stale: K` injects a frame of an older epoch at the
  deepest position with a wrong token. `?nofence=1` (Engine `dsDebug.noFence`) is the
  mutation check.

## Speculation: S5 phase 1 results (2026-12-16, one rented RTX 3090)

Tool: `tools/dsv41-spec.gpu.mjs` (new, sibling of `dsv41-layers.gpu.mjs`; usable on any box of
the later fleet). Real weights for blocks 37–39, the drafter (`mtp.*`), `embed` and `head`,
converted online through `web/hf/` and kept by `cli/hf-cache.js` (`--cache`, plus
`--cache-alt DIR:REGEX` for a second root). Blocks 20 and 36 run upstream (dense weights only,
routed experts borrowed from block 37) so that 37–39 read a real-scale owner store (layer 20,
ratio 1) and index top-k (source 36, k = 512 of 2048 context rows), as the head peer receives
them in the side payload. The stream into 37 is not the model's, since blocks 0–19 and 21–35
are skipped. So routing, hit rates and drafted tokens are not realistic; the shapes, kernels and
selection sizes are. Dawn on this box exposes no `shader-f16`, so the KV stores are f32. Load
average was ~5–7 from the image's desktop services; the GPU was otherwise idle (P8, 1 MiB).
Keep-warm was on, its queued rounds drained before each timed step.

**1. Multi-row vs one-row at top-k 512: bit-equal.** A T-row pass through 20, 36, 37–39
and the head, with 38 and 39 offloaded (pool cuts), against T one-row passes at the same
positions, T = 2..9. 0 differing words in the logits, the stream after block 39, the index
top-k rows and `main_hidden`, at every T (`--tests bits`). No fix needed. `topk_radix` emits
ascending indices in both paths, and the q8 `rows` GEMV equals the one-row GEMV.

**2. Draft cost (GPU, timestamps, best/median of 20, position 2048):**

| | ms |
|---|--:|
| `dsDraft` block 5 | 6.29 / 6.36 |
| `dsDraft` block 8 | 8.13 / 8.19 |
| `dsDraftAdvance`, one row | 0.33 |

This is above S2's 4–5 / 7 ms estimate. Block 5 splits as: matmuls 3.3 ms (the head
5120→129280 alone 1.57), MoE 2.0, `grouped_gemv` 0.4, Markov 0.33. Block 8 adds 1.9 ms.

**3. Verify pass vs T, per layer.** Wall ms from submit to done, best/median of 20. Resident
layers also show GPU time. The offloaded layer has a 134-slot pool, experts in the RAM tier.

| T | resident (block 37) | offloaded, steady (misses/step) | offloaded, pool emptied each step (misses) |
|--:|--:|--:|--:|
| 1 | 1.35 / 1.38 (GPU 0.85) | 1.42 / 1.44 (0.1) | 6.03 / 6.11 (6.0) |
| 2 | 1.64 / 1.66 (GPU 1.18) | 1.72 / 1.74 (0.2) | 8.01 / 10.24 (10.6) |
| 4 | 2.39 / 2.42 (GPU 1.90) | 2.47 / 3.53 (1.3) | 13.80 / 16.72 (18.4) |
| 6 | 3.28 / 3.31 (GPU 2.82) | 3.34 / 5.33 (1.9) | 19.08 / 21.99 (24.3) |
| 8 | 3.69 / 3.74 (GPU 3.21) | 3.75 / 5.62 (1.9) | 19.54 / 25.33 (29.2) |
| 9 | 4.32 / 4.36 (GPU 3.87) | 4.43 / 6.95 (2.9) | 23.87 / 29.68 (32.8) |

A miss costs ~0.75 ms (an 18.8 MB record over PCIe at ~24 GB/s). The steady hit rate here
is optimistic: the stream is not the model's.

**4. The head peer's one-row frame:** blocks 37 (resident), 38 and 39 (offloaded, 134 slots),
plus advance, head, argmax and draft in one submit with the cuts. Wall ms from submit until
both readbacks are mapped, best/median of 20:

| draft | steady | pool emptied each frame (12 misses) |
|---|--:|--:|
| none | 6.07 / 6.12 | 15.22 / 15.52 |
| block 5 | 13.83 / 13.95 | 22.96 / 23.27 |
| block 8 | 15.79 / 15.87 | 24.95 / 25.31 |

The draft is ~55% of a steady frame, which is shard's "drafter is the bottleneck" finding.
Lazy drafting (S4b) already skips it on frames whose block is not consumed.

**5. Sanity.** The drafter on a real prompt over the partial stack gives in-range ids with
finite confidences: "\n+1–7. \n", confidences −1.7..0.04. It says nothing about acceptance;
that needs the full model.

**Decision (b):** verifying on offloading peers is acceptable while the pool hits: within
~0.1 ms of resident at T = 1–2, and ≤ +2.6 ms median at T = 9. With every expert missing it
is ~6 ms per layer at T = 1 and ~30 ms at T = 9. Pipelined frames are one row each, so the
per-frame worst case is T = 1's. Keep `pickDepth` pricing serial verifies. On the fleet,
measure the real hit rate (`store.counts`) before trusting the steady column.

**Block size to try first on 8 boxes: 8** (in-flight cap 9). A lap of 8 hops is ~250–300 ms,
so in-flight depth binds long before the head's ~16 ms frame does (~60 frames/s against
~30 frames/s of ring). Block 8's draft costs only 1.9 ms more than block 5's. Then sweep block 5.

**Next cost to cut, if the head becomes the binding stage:** the draft's head matmul (1.6 ms,
~420 GB/s on the q8 rows kernel), and the drafter MoE.

**On the box** (`ssh -p 42844 root@185.113.120.195`): code in `/root/cc`; converted files
under `/root/cc-cache/hf/<key>/` (24 GiB: client, lm_head, blocks 20/36/37/38/39 and their
37–39 experts, mtp.bin) and `/dev/shm/cc-cache/hf/<key>/` (6.8 GiB: `mtp.{0,1,2}.experts.bin`;
tmpfs, gone on a restart). The disk is 77% full. Logs are in `/root/cc/s5/`. Rerun with:

```
cd /root/cc && . /opt/nvm/nvm.sh
timeout 1800 node tools/dsv41-spec.gpu.mjs --cache /root/cc-cache \
  --cache-alt "/dev/shm/cc-cache:^mtp\.\d\.experts" --dspark --offload 38,39 \
  --ctx 2048 --tests bits,draft,frame,sanity [--evict]
timeout 1200 node tools/dsv41-spec.gpu.mjs --cache /root/cc-cache --offload 39 --tests verify [--evict]
```
