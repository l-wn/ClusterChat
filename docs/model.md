# The model math

What the WGSL kernels in `web/model/kernels.js` compute, and how
`web/model/model.js` strings them into a forward pass.

## Supported architectures

`tools/convert_hf.py` converts a Hugging Face checkpoint and rejects any
architecture the kernels do not implement:

- **Llama-style decoder blocks** (RMSNorm, GQA/MHA, RoPE including Llama 3.1
  scaling, SwiGLU, tied or untied LM head): SmolLM2 and Llama 3.x.
- **Qwen 3 / 3.5 / 3.8** (`qwen3`, `qwen3_moe`, `qwen3_next`, `qwen3_5`,
  `qwen3_5_moe`): QK-norm, MoE with shared expert, Gated DeltaNet
  linear-attention layers mixed with gated full-attention layers, partial RoPE,
  and MTP draft head. Text only.
- **Qwen 4** (`qwen4_moe`, `qwen4_exp`, including `Qwen/Qwen4-35B-A3B`): 3:1
  Gated DeltaNet / Qwen Sparse Attention (QSA) with an MQA block indexer (up to
  32K context), 4-stream hyper-connections, n-gram PLE table range-read from
  `ple.bin`, MoE with expert offloading to RAM/disk, and the Qwen4 chat
  encoding protocol. Text only.
- **DeepSeek-V4.1** (`deepseek_v41`, including `DeepSeek-V4.1-Flash-1214`):
  MQA with compressed KV and block indexer, 4-stream Sinkhorn hyper-connections,
  384 routed MXFP4 experts + shared FP8 expert with RAM/disk offloading, Engram
  n-gram lookup tables, and DSpark speculative drafter. Text only. See
  [`docs/deepseek-v41.md`](deepseek-v41.md).

Weights are stored as f32, f16, or q8 (plus MXFP4/FP8 for DeepSeek-V4.1). The
tokenizer must be byte-level BPE.

Every dimension comes from the checkpoint's manifest (`dimsFromManifest()` in
`web/model/loader.js`). `DIMS` in `kernels.js` holds SmolLM2-135M's values and
is used only by the tests and the smoke check.

## Conventions

- **Weights are `[out, in]`** (`nn.Linear`'s own layout), so nothing is
  transposed on export. Every projection is `Y[M,N] = X[M,K] @ W[N,K]^T`
  (`matmulNobias`), and so is the LM head, which reads `wte` directly when tied.
- **No biases**, with one exception: Qwen2's q, k and v projections have one
  (manifest `attn_bias`). q's and v's are added after the matmul (`add_bias`).
  k's is kept out of the int8 KV cache, where it would swamp the content it is
  added to, and its share of each score is added exactly (`k_bias_scores`).
- **Activations and every accumulator are f32.** Stored weights are f16 or
  q8, and the KV cache is int8 with f32 scales (see Paged KV cache). The
  shaders widen both on read.
- `T_new` is the number of tokens in this job, `T_past` how many the session
  already has cached, and `T_act = T_past + T_new`.

## Full-attention block

Pre-norm residual. `x` is `[T_new, H]`.

```
h      = rmsnorm(x, input_layernorm)
q      = h @ q_proj^T                      # [T, n_heads*D]
k, v   = h @ k_proj^T, h @ v_proj^T        # [T, n_kv*D] each
(q, k  = rmsnorm per head (q_norm, k_norm))               # Qwen only
Qh     = reshape_heads(q)                  # [n_heads, T, D]
store_kv(rope(k) → K cache, v → V cache) at T_past       # int8, paged, head-major
rope(Qh)                                                  # V is never rotated
scores = Qh @ K^T / sqrt(D)                # [n_heads, T, T_act], GQA
causal_softmax(scores)                     # mask j > T_past + i
ctx    = scores @ V                        # [n_heads, T, D], GQA
merged = merge_heads(ctx)                  # [T, n_heads*D]
(merged = sigmoid(h @ attn_gate^T) * merged)              # Qwen only
x     += merged @ o_proj^T

h      = rmsnorm(x, post_attention_layernorm)
x     += (silu(h @ gate_proj^T) * (h @ up_proj^T)) @ down_proj^T    # SwiGLU
```

Then, after the last block, `rmsnorm(x, norm)` and the LM head
(`lm_head`, or `wte` when tied) give `[T, vocab]` logits. Only the last row is
read back and sampled.

### RMSNorm

```
y[t,h] = x[t,h] / sqrt(mean_h(x[t,h]^2) + eps) * weight[h]
```

No mean subtraction, no bias, ε inside the sqrt, as in HF. ε varies by
checkpoint and is baked into the shader source.

Qwen's RMSNorm computes `norm(x) * (1 + weight)`. `tools/convert_hf.py` adds
the 1 at conversion time, so the same kernel serves both. The Gated DeltaNet
output norm (`gated_norm`) uses a plain weight and gets no +1.

### RoPE

Split-half pairing: channel `i` pairs with `i + rot_dim/2`, **not** the
interleaved `(2i, 2i+1)` of GPT-J. The wrong pairing still produces fluent
text, but not this model's output.

```
inv_freq[i] = theta ^ (-2i / rot_dim)            i in [0, rot_dim/2)
angle       = (T_past + t) * inv_freq[i]
out[i]          = x[i] * cos - x[i + half] * sin
out[i + half]   = x[i + half] * cos + x[i] * sin
```

- `rot_dim` is `head_dim` except on a partial-rotary checkpoint (Qwen3.8-27B:
  `head_dim / 4`), where channels `[rot_dim, head_dim)` pass through untouched.
- Llama 3.1's `rope_scaling` rescales `inv_freq` (NTK-aware: unchanged at
  short wavelengths, divided by `factor` at long ones, blended between).
- θ comes from the manifest. SmolLM2 uses 100000, not the Llama default of
  10000.
- cos/sin come from a table built on the CPU in f64 (`ropeTable()`), not from
  shader trig. GPU transcendental accuracy varies by vendor by more than the
  tolerance allows, and peers splitting a model must agree.

### GQA

Query head `h` reads KV head `h / group`, with `group = n_heads / n_kv_heads`.
Scores and outputs keep `n_heads` heads; the KV cache is only `n_kv_heads`
deep. The three attention kernels run over chunks of the job's rows
(`attnRows()` in model.js), so the scores buffer stays near 32 MiB at long
contexts. Every output element has the same bits in any chunking.

### Paged KV cache

A session's K and V live in fixed-size pages (`PAGE_TOKENS`, 64 tokens) drawn
from a pool that holds one buffer per full-attention layer per K/V. A
per-session page table maps a logical token position to a physical page:

```
row = (pages[t / page] * n_kv + head) * page + (t % page)
```

A row is one token of one KV head, `RW = D/4 + D/QB` u32 words: `D` int8
values packed four to a word, then one f32 scale per `QB = min(32, D)` values
(`scale = max|x| / 127` over the block, values rounded to nearest and clamped
to ±127, as llama.cpp's q8_0). On Qwen3.8-27B a token of K and V on one
full-attention layer is 2.25 KiB, against 8 KiB in f32. `split.js`'s
`kvRowBytes()` prices it, and the server and the peers use the same number.

`store_kv` applies RoPE to K before quantizing, so a stored row is never
rotated again. Scales never span tokens, so a row's bits depend only on that
row's input: a rewind, a speculative overwrite, a chunked prefill and a
different split all write the same bytes.

`store_kv`, `qk_scores_gqa` and `attn_av_gqa` all read the table. A
contiguous cache (`makeCache()`, used by the single-tab page and the dev tools)
is the one-page case: `page = N_max`, `pages = [0]`.

### Shared prefixes

Because a row's bits depend only on that row's input, a page's bytes are a pure
function of the tokens that produced it. So the pool keeps a content index,
`key -> page`, and a page a chat filled can be handed to a later chat with the
same prefix instead of being computed again. Four opencode sessions in
different directories share 95.7% of their first prompt, 112 whole pages of it.

A page's key names three things, all of which its bytes depend on
(`Runner.#pageKey`): the enqueuer's hash chain over the token ids up to that
page's end; where every cut above this peer fell and which peer ran it, since a
reply is only identical for the same path and bit-identity is guaranteed per
kernel rather than across GPU vendors; and whether the MTP draft head filled
its rows, because `#mtpCache` addresses them by this same page table.

The enqueuer sends one hash per prefill chunk, each over the context up to that
chunk's end — not one per page, because a peer's page size is its own and the
enqueuer knows none of them. A peer keys a page whose boundary is a chunk end,
which is every page when `PAGE_TOKENS` and `T_MAX` are both 64. Only a prompt
that starts a context carries hashes: a turn continuing a chat begins at an
arbitrary position, so its chunks straddle page boundaries. The peer running
position 0 is the only one with the ids, and it checks the hash against them
before anything is keyed — the enqueuer is not trusted, and a hash naming other
ids would have a later chat read KV for text it never sent.

Two counters hold the pool's own bookkeeping together. `refs` is how many
frames hold a page, and `free` lists the pages at zero, so a page a session
released keeps its content until something else needs it — which is how a chat
evicted for being idle gets its own pages back on a rebuild. `free` is a queue
rather than a stack for the same reason: a stack would hand out the page a chat
just let go of first, which is exactly the hot shared prefix. `byPage` is the
index the other way round, so every site that changes a page's bytes drops its
entry and the index holds only entries that are true. It holds no reference to
a page, so it costs host RAM only and can never compete with a live chat for
one. `?share=0` turns the whole thing off.

A page is keyed for every whole page a pass completes, with the logical page
index in the key, not only for the page the pass ends on: the hash names the
context up to the pass's end and the index says which page of it this is, so
the pair names the page's bytes exactly. Keying only the last would leave the
earlier pages unaddressable whenever a chunk is wider than a page
(`?pages=16`), which is a prefix that could never be adopted.

Reading them back is `Runner.probe()`: it walks the logical pages in order,
looking each up under the hash of the chunk that page's last row falls in, and
stops at the first miss, so the run it reports is contiguous from page 0. It
refuses outright for a range that crosses no block, one that crosses a
linear_attention block, or a session that already has a frame here — the same
rules that decide what is keyed, so the index is self-consistently adoptable.
The answer is in chunks rather than pages, because a page size is a peer's own
and the enqueuer knows none of them, so it is truncated to where a page
boundary and a chunk boundary meet. `adoptPages` then points a fresh frame's
first pages at them and `cache.fed` is seeded to where they reach, for the
blocks that job crosses alone. See architecture.md, *Sharing a prefix*, for the
probe, the lease that holds a page between the answer and the first chunk, and
why a rewind into a page two chats hold is refused.

**A hybrid checkpoint shares a snapshot, not pages.** A linear_attention block
has no position axis — its state folds in everything fed so far — so a prefix
cannot be paged out of it. What is shareable is the whole state at one
position: `S` and the three conv rings, per linear block, which is what
`makeRecurrentState` allocates and what `#snapSlot` keeps a few of
(`SNAP_SLOTS`, 50 MiB for the whole of Qwen3.5-4B against the
`recurrentStateBytes * SESSIONS` every peer already reserves for frames). A
page from a range crossing a linear block is still keyed, since its
full_attention rows are a pure function of the ids and the path either way;
what the snapshot adds is the other half, and `probe()` offers the prefix only
when it has both at the same position.

The position has to be where two prompts diverge, and the prompt that fills the
cache first cannot know it — only a probe carrying both prefixes' hashes does.
So a peer learns it from a miss: a probe that finds pages and no snapshot
records the key it wanted, and the next pass to end exactly there takes one.
The prompt that asked pays in full and the one after it adopts, which is also
the retry an agent makes when it abandons a slow request. Snapshots are ranked
by how often they are adopted, held while a probe has promised one, and dropped
with the page index when a claim grows, since both are indexed by a block
layout that just changed.

## MoE FFN (Qwen3-MoE / Qwen3-Next routed experts)

On a checkpoint with `moe_num_experts`, the blocks named in `moe_layers`
replace the dense SwiGLU with a routed mixture (both attention kinds call the
same FFN, so this composes with the hybrid layout):

```
h      = rmsnorm(x, post_attention_layernorm)
logits = h @ router^T                   # [T, nExp (+1 shared-gate column)]
sel, w = top-K of logits per row        # moe_route
hk     = silu(h @ gate_e^T) * (h @ up_e^T)      e = sel[k]     # moe_gus
x     += sum over k, in slot order, of w[k] * (hk @ down_e^T)  # moe_dnc
x     += sigmoid(logits[:, nExp]) * SwiGLU_shared(h)           # when shared
```

The expert tables are stacked ([nExp*inter, H] gate/up, [nExp*H, inter] down,
q8 like any projection) and indexed through `sel`, so the same compiled
kernels serve a resident model (sel holds expert ids) and an offloaded one
(sel holds pool slot ids): only the base address a copy wrote changes, never
the arithmetic. The router stays f32 (quantization noise near a routing tie
would change which experts run). The shared expert is a dense SwiGLU through
the ordinary matmul path, with its sigmoid gate read from the router's extra
column (the converter appends `shared_expert_gate` as the router's last row).

**Routing is order-total.** Ranking compares u32 sort keys (sign-flipped IEEE
bits; -0 keyed as +0; NaN keyed below everything), ties broken by the lower
expert id, so a tie resolves identically on every GPU at any batch width. The
combine weights are HF's `norm_topk_prob` semantics: `exp(l_k - l_top)` over
the picked sum (renormalised), or over the full softmax when false. Routing
is a pure function of the row, which is what keeps batching, speculation and
splitting bit-exact through a MoE layer (`moe row in batch == row alone` in
kernels.test.js).

**Exactness is per engine, not across engines.** Within the mesh, a row's
routing and combine are bit-identical however the work is split. Against
HuggingFace, routing is a discontinuous function of the logits: where a row's
K-th and (K+1)-th logits are within accumulated float drift (the int8 KV
cache contributes most of it), the two implementations can honestly pick
different experts. Trained checkpoints route with wide margins almost
everywhere; the tiny oracle fixtures enforce a margin
(tools/dump_tiny_moe_oracle.py) so their 20-step greedy decode must match HF
token for token, and tools/verify.gpu.mjs checks exactly that.

Weight-format detail: a MoE block's routed tables live in their own
`block_NN.experts.bin` — `nExp` records, 4 KiB-aligned, each
`gate|up|down` (q8: int8 data then f32 scales per slice) — described by the
manifest's `experts` section. The resident loader re-stacks records into the
kernels' tables; the offload tiers read one expert as one contiguous record.

## Qwen 4 (`qwen4_moe` and `qwen4_exp`): QSA, hyper-connections, PLE

Used by `Qwen/Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_moe_text`, 40 layers, hidden
2048, 256 experts, 8 active, sigmoid DeltaNet output gate) and
`Qwen/Qwen3.8-Flash-Next` (`qwen4_exp` / `qwen4_exp_text`). Three features on
top of the hybrid MoE layout, each keyed off manifest fields, never a model
name.

**QSA (`indexed_attention` layers, manifest `indexer`).** The gated
full-attention block plus a sparse selection: a tiny MQA indexer projects
each token to `n_heads` query heads and one raw key (`indexer_qk_proj`, one
matmul). Raw keys are cached per position (`rawK`, f16); each complete block
of `ratio` positions is pooled — f32 mean, k-norm, roped at the block's first
position (`qsa_pool`). A row's block score is `sum over heads of
relu(q · k) / sqrt(D)` (`qsa_score`), and the top `budget/ratio` blocks —
f32-bit keys, −0/NaN flushed to 0, ties to the lower block id (`qsa_select`,
streaming bitonic top-K in 512-block chunks up to `QSA_BLOCKS_MAX = 8192`,
covering 4K–32K contexts at `ratio = 4` in 8 KiB of workgroup storage) — plus
the incomplete tail become the row's selection list. Attention then runs the
same three kernels in their gather variants over the list. While
`past + T ≤ budget + ratio − 1` the selection would name everything and the
layer runs dense, which the gather-over-full-list bitwise test makes exact.
`rawK`/`pooled` are per-session but position-addressed: rewinds overwrite,
stale rows above the position are never read, speculation needs no replay;
adoption copies them from the same snapshots the recurrent state uses.

**Tokenizer and chat protocol (`qwen4`).** `Qwen/Qwen4-35B-A3B` ships its
reference `tiktoken` vocabulary at the repo root and a compatible HF
`tokenizer.json` + Jinja template under `tokenizer-compat/`. Both converters
and the HF-direct loader fall back to `tokenizer-compat/`, and
`web/model/tokenizer.js` implements `model.ignore_merges` (whole-piece vocab
lookup before BPE merges) so token IDs match `tiktoken` bit for bit. The
`qwen4` format (`web/prompt.js`, `cli/templates/qwen4.js`) follows
`encoding_qwen4.py`: leading `Reasoning effort is set to high.|off.` system
turn, tight `<think>` / `<think></think>` assistant prefill with no padding
newlines, dedicated `<|im_start|>tool\n` turns for tool results, and segmented
encoding so `<think>` inside user text stays ordinary text.

**Hyper-connections (manifest `hc`).** The residual stream is `hc.count`
parallel streams laid end to end: one row is `rowWidth = hidden × count`
values, on the wire too. There are no per-block norms; each block site runs

```
xn    = hc_norm(x)                       # grouped RMSNorm, one scale per stream
gate  = xn @ down^T → silu(·/C) → @ up^T # the lowrank sandwich
h     = mean over streams of sigmoid(gate) ⊙ xn      # hc_mix: the block input
inj   = xn @ inject^T                    # [T, C]
...the block on h...
x    += out ⊗ 2·sigmoid(inj/C)           # hc_write, into every stream
```

The embedding replicates into the streams (`hc_expand`); the collapse before
the head is the same site without inject (the manifest's mixer trio in
client.bin, in place of `norm`). `blockRound` rounds the whole wide row, so
the f16 boundary contract covers every stream.

**PLE (manifest `ple`).** The n-gram lookup embedding: each token's
`(ngram−1) × heads_per_ngram` table rows depend only on token ids, so the
peer holding the PLE block recomputes them from the job's ids (web/ple.js —
a u64 XOR-of-products hash in BigInt, predecessors cut at EOS) and fetches
them from `ple.bin` by row offset (HTTP ranges, or the CLI's fs reader). The
rows never cross the wire; indexed pages stay a pure function of the
hash-verified ids and the table the checkpoint names (both in the page key's
salt). A `plePrev` header field carries the two tokens before a hashless
job's ids (decode, adoption); a hash-verified chunk's come from the chain
itself. The injection, before the layer's attention site: a per-stream key
and shared value projection, the `ple_gate` dot-sigmoid, and a dilated
depthwise conv whose `(K−1)·dilation`-row ring is per-session recurrent
state beside the layer's GDN rings.

## Gated DeltaNet block (Qwen3.8-27B linear attention)

No KV cache: each session carries a fixed-size recurrent state per layer,
`S[heads, Dk, Dv]`, plus a short history ring for the causal convolution. Both
persist across jobs, so a job needs no `T_past`.

```
h    = rmsnorm(x, input_layernorm)
q, k = h @ in_proj_q^T, h @ in_proj_k^T      # [T, nK*Dk]
v, z = h @ in_proj_v^T, h @ in_proj_z^T      # [T, nV*Dv]
b, a = h @ in_proj_b^T, h @ in_proj_a^T      # [T, nV]

q, k, v = silu(causal_conv1d(·))             # depthwise, width K, reading the
                                             # history ring for rows before
                                             # this job
q, k = l2norm per head, repeated nV/nK times
out  = gated_delta_net_step(q, k, v, a, b)   # recurrence below, updates S
out  = rmsnorm per head (gated_norm) * silu(z)
x   += out @ out_proj^T
update the conv history rings from this job's pre-conv q, k, v

h    = rmsnorm(x, post_attention_layernorm)
x   += SwiGLU(h)                             # same MLP as full attention
```

The recurrence, per head and token (`torch_recurrent_gated_delta_rule`):

```
g      = exp(-exp(A_log) * softplus(a + dt_bias))
beta   = sigmoid(b)
S      = g * S
kv[v]  = Σ_k S[k][v] * k[k]
delta  = (v_in - kv) * beta
S     += k ⊗ delta
out[v] = (1/sqrt(Dk)) * Σ_k S[k][v] * q[k]
```

`gated_delta_net_step` runs a whole chunk of tokens in one dispatch, with each
thread's slice of `S` held in registers. `A_log` and `dt_bias` are packed into
one `gate_params` buffer so the kernel fits WebGPU's minimum of 8 storage
bindings per stage. The converter splits the fused `in_proj_qkv` and
`conv1d` weights into q/k/v parts and keeps `conv1d`, `gate_params` and
`gated_norm` in f32.

A reused session frame must have its recurrent state cleared, because the
state is accumulated, not overwritten (`Runner.#cacheFor` does it).

### Rollback after a speculative verify

A verify job of n rows (architecture.md, Speculative decoding) is followed by
a job that keeps k <= n of them. `linearBlock` takes the session's replay data
for the layer (`makeReplayLayer`):

```
verify job:  copy S, hist{Q,K,V} -> replay          (copy_f32, before the block)
             in_proj_{q,k,v,a,b} write into replay.lin{Q,K,V,A,B}
             the block runs on those buffers as usual
next job, k < n:
             copy replay S, hist -> S, hist
             causal_conv1d, l2norm, gated_delta_net_step, update_conv_history
             over replay.lin* rows [0, k)          (linearCore, as in the forward)
             then the job's own block
```

The restore runs the forward pass's kernels on the forward pass's inputs, so
the state it leaves has the bits k one-token jobs leave. k = 0 (a verify
refused further down the line) only copies the state back.

## Matching plain decoding row by row

A verify row must produce the logits a one-token job produces for the same
position, or a verified token could differ from plain decoding's. Each kernel
on the verify path gives row i the same arithmetic in the same order as a
one-row call:

- the batched GEMV (2 to 32 rows) reads each weight once and accumulates every
  row with the GEMV's lane split, expression and reduction tree. Past 8 rows,
  q8 weights use `matmulRowsQ8Src`, which stages each row's slice of X in
  workgroup memory instead of having every thread re-read it from memory
  (on a 1070 Ti at Qwen3.8-27B's shapes, 16 rows then cost what 8 do and 32
  rows twice that). Which thread does the work changes, the arithmetic per
  row and column does not;
- attention: a score is one dot product, softmax visits only unmasked columns
  with a fixed thread-to-column mapping, and the value sum adds exact zeros for
  masked columns;
- rmsnorm, RoPE and the elementwise kernels work per row, and
  `gated_delta_net_step` runs tokens in order with the state in registers.

`kernels.test.js` reports whether a GPU matches to the bit (it needs only the
usual tolerance to serve); `spec.test.js` requires it.

## Batching several sessions in one pass

A Runner can run several sessions' jobs as one pass (architecture.md,
Batching). `blockSegs` takes a list of segments, each one session's `n` rows
at row `rowOff` of the scratch, with its cache, `T_past` and speculative
state. Rows are packed in order from row 0.

```
every row at once:   rmsnorm, every projection, q/k norm, attn_gate,
                     o_proj, out_proj, gated norm, the MLP, round_f16
per segment:         copy its q/k/v (or DeltaNet projections) to row 0 of
                     the segment scratch (makeSegScratch); store_kv, rope,
                     attention over its own pages (or the restore, snapshot
                     and recurrence on its own state); copy the output back
```

With at most 32 rows the projections use the batched GEMV above, so each row
gets the bits a one-row call gives, and a batched session's rows, KV and
recurrent state are the ones it gets alone. `batch.test.js` checks this to
the bit for both block kinds, f32 and q8 weights, with a verify and a
rollback inside the batch. One segment runs exactly the dispatches of
`block()`, with no copies.

## Weight formats

| dtype | stored as | notes |
|---|---|---|
| f32 | 4 bytes | |
| f16 | 2 bytes | needs the `shader-f16` device feature |
| q8 | int8, four per u32, plus one f32 scale per 64 values along K | 1.0625 bytes per weight; no optional feature needed |

In a q8 build, 1-D tensors (norm weights) and the tensors named above stay f32;
each manifest entry carries its own dtype. The matmul, embedding gather and
rmsnorm kernels are the only ones that read weights, and each is built from one
source template per dtype.

## Kernels

All in `web/model/kernels.js`, each documented there with its bindings and
dispatch shape:

| kernel | does |
|---|---|
| `matmul` (GEMV, rows, tiled; f32/f16/q8) | `Y = X @ W^T`; GEMV for one row, the batched GEMV for 2 to 32 rows (q8 past 8: X staged in workgroup memory), 16×16 tiles otherwise |
| `gather_embed_nopos` | `out[t] = wte[ids[t]]` |
| `rmsnorm` | one workgroup per row |
| `reshape_heads`, `merge_heads` | row-major ↔ head-major |
| `store_kv` | projection → int8 paged cache, K rotated first |
| `rope` | in-place rotation of Q from the CPU table |
| `qk_scores_gqa`, `causal_softmax`, `attn_av_gqa` | attention |
| `silu_mul`, `sigmoid_mul`, `add_inplace` | elementwise |
| `causal_conv1d`, `update_conv_history` | Gated DeltaNet convolution |
| `l2norm_heads`, `gated_delta_net_step` | Gated DeltaNet recurrence |
| `copy_f32` | a buffer copy inside a compute pass (speculative snapshots, the MTP head's inputs) |
| `argmax_rows` | each row's argmax as an f32 token id (the MTP draft chain) |
| `topk_stage` | per-row top M (value, index), bitonic sort of 1024 per workgroup, staged (GPU sampling) |
| `moe_route` | per-row top-K experts + combine weights, order-total (MoE FFN above) |
| `moe_gus`, `moe_dnc` | the routed experts' SwiGLU, and down + weighted combine + residual add; f32 and q8 builds |
| `sigmoid_scale_add` | `out[t] += sigmoid(g[t]) * y[t]`: the shared expert's gate |
| `qsa_prep`, `qsa_pool`, `qsa_score`, `qsa_select` | the QSA indexer: roped queries + f16 raw keys, 4:1 pooled keys, relu-sum block scores, the order-total budgeted selection |
| `qk_scores_gqa`/`causal_softmax`/`attn_av_gqa` `sel` variants | the same attention over a row's selection list; a full list reproduces the dense bits |
| `hc_norm`, `silu_scale`, `hc_mix`, `hc_write`, `hc_expand` | hyper-connections: the grouped norm, lowrank gate, stream mix, gated stream write, embedding expand |
| `ple_gate` | the PLE per-stream gate times the shared value |
| `zero_f32` | an accumulator cleared inside a pass (the MoE combine under hc) |

## Verification

- `web/dev/kernels.test.js` checks every kernel against an independent CPU
  reference, with dimensions that are not multiples of the workgroup sizes. Every peer runs it before
  serving.
- `web/dev/verify.js` diffs a whole forward pass against a HuggingFace oracle
  dump in dependency order: embedding, block 0's sub-steps (norm, q/k/v, RoPE,
  attention, MLP), every block, final norm, logits, argmax, and a 20-step greedy
  decode that must match token for token.
- `web/dev/verify_qwen_spike.js` and `verify_qwen_dispatch.js` check one layer of
  each Qwen kind against `oracle/qwen3.8-27b-spike/`.

## Gotchas

- RoPE is split-half, applied to Q and K after projection and before K is
  cached. V is never rotated.
- GQA divides only the K/V head index by `group`.
- SwiGLU needs both the gate and up projections live at once.
- Qwen's full-attention `q_proj` interleaves query and gate rows per head;
  the converter splits them into `q_proj` and `attn_gate`.
- Qwen's full-attention layers have `n_heads * head_dim` (6144) ≠ `hidden`
  (5120), so `o_proj` is rectangular.
