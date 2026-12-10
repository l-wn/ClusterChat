# Runbook: Qwen 4 q8, live (Qwen4-35B-A3B & Flash-Next)

The disk choreography, serve parameters and success bar for bringing up a
Qwen 4 checkpoint on one peer with experts on OPFS disk:

- **Qwen4-35B-A3B** (`docs/qwen4moe-config.json`): 40 layers, 256-expert MoE,
  K=8, hidden 2048, QSA + hyper-connections + PLE (`57.4 GiB` total as q8:
  `31.9 GiB` experts, `21.5 GiB` `ple.bin`, `1.9 GiB` resident blocks,
  `1.0 GiB` embeddings + head, `1.1 GiB` MTP). **Fits a 6 GB card (`~5.3 GiB`
  usable)** at `ctx 4096, sessions 2, slots 2, snaps 2`: base `3828 MiB` +
  shared expert cache `1530 MiB` (`P = 12` slots/layer, floor `8`) = `5358 MiB`
  (`69 MiB` headroom). Check with
  `node tools/flashnext-budget.mjs --config docs/qwen4moe-config.json` and run
  with `node tools/liveflash.mjs` (default model `qwen4-35b-a3b`).
- **Qwen3.8-Flash-Next** (`docs/qwen4exp-config.json`): 48 layers, 512-expert
  MoE, K=10, QSA + hyper-connections + PLE (`node tools/liveflash.mjs --model qwen3.8-flash-next`).

## The card (read this first)

`node tools/flashnext-budget.mjs` prices the serve with the same split.js
accounting the engine's `#capacity` uses. Its verdict, from the real HF
config (`docs/qwen4exp-config.json`):

| rung | weights | states | scratch | ends | base | + experts | total |
|------|--------:|-------:|--------:|-----:|-----:|----------:|------:|
| ctx 4096, 2 sessions, slots 2, snaps 2 | 3685 MiB | 865 MiB | 516 MiB | 1288 MiB | 6355 MiB | 2630 MiB | 8985 MiB |
| ctx 2048, 1 session, slots 1, snaps 0 (austere) | 3685 MiB | 271 MiB | 516 MiB | 1288 MiB | 5760 MiB | 2630 MiB | 8390 MiB |

**The 6 GB RTX 3060 does not fit any rung** (~5.3 GiB usable): the resident
weights + both end tables alone are ~4.9 GiB, and the shared expert layout's
floor is another ~2.6 GiB (P ≥ max(K=10, ceil(512/48)=11) slots per layer).
The pre-decided fallbacks (ctx 2048 → slots 1 → fewer sessions/snaps) only
trim the states column — they cannot close a ~3 GiB gap.

- **Minimum usable VRAM ≈ 8.4 GiB; ~9 GiB serves the preferred ctx-4096
  rung.** A 12 GB card (RTX 3060 12 GB, 4070, …) fits either comfortably.
- A multi-peer split on ONE card does not help: every offloading peer pays
  the ~2.6 GiB shared-region floor (its store needs `P × nLayers ≥ 512`).
  A multi-GPU mesh works, each GPU paying that floor.
- Rerun the dry run after any knob change; it exits nonzero if its own math
  cross-checks fail, and prints the serve query for the chosen rung.

## E1: disk choreography (746 GB free; plan for the peaks)

1. Download the BF16 checkpoint, ≈ **335 GB**.
2. `tools/convert_hf.py --dtype q8 --stream --delete-shards` — peak
   ≈ **360–400 GB**, output ≈ **187 GB** (≈ 4 GB resident `.bin`s, ≈ 128 GB
   expert files, ≈ 54 GB `ple.bin`, ≈ 1 GB mtp). `--delete-shards` frees each
   BF16 shard as its last tensor is read — only after a sanity pass over the
   conversion log.
3. Ingest the expert files into OPFS (first `tools/liveflash.mjs` boot does
   this), peak ≈ **315 GB**, then delete the experts `.bin`s from `weights/`
   → steady ≈ 187 GB. **`ple.bin` STAYS in `weights/`** — the engine reads
   its rows at serve time (HTTP ranges, or `clusterchat --ple <path>` for a
   local fs reader).

This is also the first real exercise of D6's qwen4 **MTP conversion**:
`--mtp-only` reruns just that step, and the mtp-bearing shards survive
`--delete-shards`. Note the offload serve itself never runs the draft head —
speculation is refused while an expert store is attached (stage.js) — so MTP
verification is conversion-only here.

## Serve + measure

```
node tools/liveflash.mjs
```

Defaults (override via env `WEIGHTS` / `PROFILE` / `QUERY` / `MAX_TOKENS`):

- weights `weights/qwen3.8-flash-next`, profile
  `~/.cache/clusterchat-flashnext-profile` (persists the OPFS ingest; keep it
  on real disk, not /tmp).
- query `role=worker&at=0-50&sessions=2&ctx=4096&snapslots=2&share=0`
  `&experts=disk&expertram=4&expertvram=2.57` — the dry run's rung.
  `expertvram=2.57` GiB buys P=11 shared slots per layer; **`expertram ≤ 4`
  on the measured box** (the ~4.84 GiB pinned-upload-heap ceiling,
  HANDOFF-qwen4-DE.md). `share=0` keeps the pleRows ledger exact — with
  sharing on, a repeated prefix is answered from reused pages and its rows
  are legitimately never recomputed.
- The `'shared'` expert layout auto-selects (the plain layout's whole-layer
  region, 2.7 GB, cannot fit beside the pools); the counters dump prints
  `shared=true`.

The driver checks the E success bar itself:

- every turn completes; decode tok/s printed per turn (0.3–1 tok/s expected:
  slow but correct);
- `pleRows == 16 × fed tokens` (16 = (ngram 3 − 1) × 8 heads, read from the
  manifest; the ledger is Σ ctxLen over fresh turns — every fed token
  crosses the PLE block once, the final sampled one included);
- greedy token ids bit-stable across a tab reload (same profile, fresh boot);
- the store cut on every pass, with the counters dump
  (cuts, pool hit %, T1 hits, disk reads/wait, P, shared, vram/ram).

Offline smoke of the driver itself (no download needed):

```
WEIGHTS=weights/tiny-qwen4 MAX_TOKENS=16 \
QUERY='role=worker&at=0-10&sessions=2&share=0&experts=ram&expertram=0.01&expertvram=0.0006' \
node tools/liveflash.mjs
```

## Fallbacks (pre-decided order)

On the right-sized card, if a run OOMs or thrashes: ctx 4096 → 2048, then
slots 2 → 1, then sessions/snaps down (the dry run's ladder, same order).
`expertvram` above 2.57 GiB buys pool hit-rate (P 11 → 16 ≈ 3.7 GiB) and is
the first knob to raise when there is headroom.

## Gotchas (already paid for once)

- A hung GPU suite leaves headless Chromes squatting on VRAM. Run drivers
  under `timeout`, and check `ps -eo pid,etime,args | grep -E 'liveflash|mesh.gpu'`
  and `nvidia-smi` before blaming the code.
- The driver refuses non-nvidia adapters after boot (silent iGPU/SwiftShader
  fallback computes everything, slowly, on the CPU). Don't pin the Vulkan
  ICD instead — it destabilised Chrome's GPU process.
- The Chrome profile must be on real disk: the OPFS ingest lives inside it.
