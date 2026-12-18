// Assignment: who holds which positions.
//
// An `L`-block model has `L + 2` positions: the embedding, the blocks, and the
// head. A peer holds a half-open range `[lo, hi)` of them. `depth(x)` is how
// many peers hold position `x`, and `r` is the minimum depth.
//
// Everything here is pure: no WebGPU, WebRTC, DOM or `location`. The signaling
// server imports it to place peers, and the browsers import the same functions
// to read the roster.
//
// See docs/architecture.md (Positions, Claims, holdings and growth).

// The version of the messages peers exchange. The signaling server refuses a
// page with another, so one mesh never mixes two. 4: hyper-connection
// checkpoints hand boundary rows rowWidth() wide, position-0 jobs carry
// `plePrev` and keep their ids through the PLE block's holder (route.js) —
// rows a version-3 peer would mis-split, and jobs it would strip the ids
// from before the PLE block could hash them. 5: attn_av_gqa uses a 16-way
// cooperative reduction whose summation order differs from version 4, and
// PLE checkpoints replay rc.pleRing on speculative rejection. 6: DeepSeek
// V4.1 (d.ds) job messages frame a binary side payload after the boundary
// rows: upstream compressed-KV / indexer-K rows, candidate-block masks and
// index top-k rows (model/dsv41-side.js). 7: pipelined speculation (S4b)
// puts `epoch` (a frame of an older one is passed on uncomputed), `cpos` (the
// settled watermark) and `fenced` on DeepSeek V4.1 job headers, keeps a
// frame's ids to the head, which judges it by them, and hints its drafting
// (`dnxt`, `dprev`); a version-6 peer would compute a fenced frame and strip
// the ids the head needs (route.js pipeStep, stage.js #dsPrepare). 8: a job
// header with `q8: W` frames its rows as q8 (int8 per 32 values plus an f16
// scale per block, net.js quantQ8) instead of f16, opted into per request
// (`wire: 'q8'`, DeepSeek V4.1 only); a DeepSeek side payload frames its
// top-k rows as u16 when they fit (`side.topk16`, model/dsv41-side.js). 9:
// either peer may offer a WebRTC link (roles alternate on open failure, either
// side re-offers after a drop, and simultaneous offers resolve by polite/
// impolite glare handling in net.js); a version-8 peer drops offers from a
// higher id.
export const PROTOCOL = 9;

// --- The position line ---

// Only these helpers encode the meaning of a position.
export const positions = (L) => L + 2;

export const EMBED = 0;               // a prompt enters the mesh at position 0
export const headPos = (L) => L + 1;

// A claim `[lo, hi)` in positions, converted to `[lo, hi)` block indices.
// loader.js fetches by these, and Runner indexes layers and KV rows by them.
// Empty for a peer holding only the embedding or the head.
export const blockRange = (lo, hi, L) =>
    [Math.max(lo, 1) - 1, Math.max(Math.min(hi, L + 1) - 1, Math.max(lo, 1) - 1)];

// A range of positions as readable text, e.g. "the embedding + blocks 0–5".
export function describeRange(lo, hi, L) {
    const parts = [];
    if (lo === 0) parts.push('the embedding');
    const bLo = Math.max(lo, 1), bHi = Math.min(hi, L + 1);
    if (bHi > bLo) parts.push(bHi - bLo === 1 ? `block ${bLo - 1}` : `blocks ${bLo - 1}–${bHi - 2}`);
    if (hi === positions(L)) parts.push('the head');
    return parts.join(' + ');
}

// --- What a block costs, and the minimum range ---

// Defined here because the minimum range is computed from them, and the server
// and the peers must agree on it.

// Context windows a cluster may run, in tokens. The creator picks one and the
// welcome brings it (signal-server.js's MESH_CTX for the global mesh).
// blockBytes() charges KV for it against every peer's claim, so a bigger
// window means fewer blocks per tab. On a hybrid checkpoint only the
// full-attention layers keep KV (see kvShare()). Each is a multiple of
// PAGE_TOKENS. Add a length by appending it.
export const CONTEXTS = [4096, 8192, 16384, 32768];
export const DEFAULT_CTX = 16384;
export const MAX_CTX = CONTEXTS.at(-1);

// The context window a runner is sized for: the caller's (the dev harness's
// ?ctx=), else the mesh's from the welcome, else DEFAULT_CTX. Rounded down to
// a length in CONTEXTS and to the model's `nPos`, so it is always one the
// rope table and every peer agree on.
export function runnerCtx(asked, mesh, nPos = Infinity) {
    const maxPos = nPos > 0 ? nPos : Infinity;
    const want = Math.floor(asked ?? mesh ?? DEFAULT_CTX);
    const cap = Math.min(Number.isFinite(want) ? want : DEFAULT_CTX, maxPos);
    return CONTEXTS.filter((n) => n <= cap).at(-1) ?? Math.min(CONTEXTS[0], maxPos);
}

// Full-context KV caches a runner's page pool is sized for at the default
// SESSIONS: SLOTS * ctx tokens, shared by every session on the runner, not
// reserved per chat. A runner with another session count uses poolSlots().
export const SLOTS = 2;

// Tokens in one KV page (web/model/model.js's makePagePool). A session's KV is
// a list of pages, so a chat's cost follows the context it holds. A larger
// page wastes more at the tail (half a page per session on average); a smaller
// one means more page-table reads in attn_av_gqa.
export const PAGE_TOKENS = 64;

// Concurrent sessions a runner keeps frames for. A frame is a page table plus,
// on a hybrid checkpoint, the recurrent state, which has no token axis and is
// not paged. Independent of SLOTS: the sessions share the pool, and an
// arriving session is refused `busy` only when their pages together exceed it.
//
// Recurrent state is per session, so blockBytes() charges it SESSIONS times:
// ~3.3 MB per linear_attention layer per session on Qwen3.8-27B.
//
// The default. A mesh's creator can choose another number, which the welcome
// brings (signal-server.js's MESH_SESSIONS for the global mesh).
export const SESSIONS = 8;

// The most sessions a page will size a runner for, whatever the welcome says.
export const MAX_SESSIONS = 64;

// The KV pool keeps one full context per SESSIONS_PER_SLOT sessions, so a
// mesh that keeps more chats also has room for their history. poolSlots(SESSIONS)
// is SLOTS.
export const SESSIONS_PER_SLOT = SESSIONS / SLOTS;
export const poolSlots = (sessions) => Math.max(1, Math.ceil(sessions / SESSIONS_PER_SLOT));

// The sessions a runner is sized for: the caller's number (the dev harness's
// ?sessions=), else the mesh's from the welcome, else SESSIONS, clamped to
// [1, MAX_SESSIONS]. Returns the pool's slots with it.
export function runnerSessions(asked, mesh) {
    const n = Math.floor(asked ?? mesh ?? SESSIONS);
    const sessions = Number.isFinite(n) && n >= 1 ? Math.min(n, MAX_SESSIONS) : SESSIONS;
    return { sessions, slots: poolSlots(sessions) };
}

// How long a session must be unused before its frame or pages may be taken. A
// chat mid-reply is never evicted; the arriving session waits (WAIT_MS). An
// abandoned chat, including one whose tab closed without a `free`, is
// reclaimed after this long.
export const IDLE_MS = 2000;

// Shared prefix snapshots a runner keeps of its linear_attention blocks'
// recurrent state (stage.js's #snapSlot). A Gated DeltaNet layer has no
// position axis, so a prefix cannot be paged out of it the way KV can — what
// is shareable is the whole state at one position, and a snapshot is that.
//
// The state is also overwritten in place as a prompt feeds, so a copy has to
// be taken as it goes past, at a position chosen in advance. Taking one every
// SNAP_EVERY chunks makes those positions predictable — keyframes, as in a
// video — so a later prompt adopts the deepest keyframe at or below where it
// diverges and re-feeds at most SNAP_EVERY chunks. Nothing has to know in
// advance where any two prompts differ.
//
// 16 chunks is 1,024 tokens: about 6 s of prefill to re-feed on the 4B,
// against the 45 s the whole prefix costs. Smaller spacing buys little and
// costs a snapshot each time.
export const SNAP_EVERY = 16;

// How many a runner keeps. Not the number of keyframe positions a context has
// (a 16K context has 16 of them) but a cache bound, so the cost does not grow
// with the context: one costs `recurrentStateBytes` per linear block the peer
// holds — 50 MiB for the whole of Qwen3.5-4B, 150 MiB for Qwen3.8-27B, and a
// fraction of that for a peer holding a fraction of the model.
//
// The pool holds two classes and evicts the first before the second
// (stage.js's #snapSlot):
//
//   recent     every chunk, so a chunk another session is computing right now
//              can be served from one instead of run again. Only has to span
//              how far two sessions in lockstep drift, which the prefill
//              window bounds at a few chunks.
//   keyframes  every SNAP_EVERY chunks, kept, so a session starting minutes
//              later can still adopt a prefix.
export const SNAP_SLOTS = 12;

// The most a mesh's creator can ask for, whatever they choose. A slot is
// `recurrentStateBytes` per linear block the peer holds, which is the largest
// per-slot cost in the runner, so this is the one creation-time number that
// can price a peer out of holding a useful range.
export const MAX_PRIVATE_SNAPS = 48;

// The shared prefix slots a runner is sized for: the creator's number, else
// the mesh's from the welcome, else SNAP_SLOTS, clamped to
// [1, MAX_PRIVATE_SNAPS]. Shaped like runnerSessions(), and read in the same
// place.
//
// Worth more than it looks when several agents prompt at once: a chunk can
// only be served from a slot that still holds it, so the pool has to span how
// far the sessions drift apart, which is about `sessions * PREFILL_WINDOW`
// chunks. Too few and every session computes the same chunks again.
export function runnerSnaps(asked, mesh) {
    const n = Math.floor(asked ?? mesh ?? SNAP_SLOTS);
    return Number.isFinite(n) && n >= 1 ? Math.min(n, MAX_PRIVATE_SNAPS) : SNAP_SLOTS;
}

// How long a probe's page lease is held. A probe answers from the content
// index and takes a lease on the pages it named, so they still hold those
// bytes when the prompt's first job arrives; the adopt consumes it. Long
// enough for a path's round trip and the first chunk behind it, and short
// enough that a client that probes and never prompts costs nothing for long.
// A lease is also dropped the moment a live session needs its pages, so this
// is a ceiling rather than a reservation.
export const LEASE_MS = 10000;

// How long a new session waits at a peer with no frame for it before it is
// refused with `busy`. Waiting is first come, first served. If sessions were
// refused immediately and retried on their own timers, one could lose every
// time. Much shorter than the enqueuer's five-minute job timeout. 0 refuses
// immediately.
export const WAIT_MS = 30000;

// Stored bytes per weight, by manifest dtype. Defined here so the signaling
// server prices a block the same way the browsers do. q8 is int8 plus one f32
// scale per 64 values. Its 1-D norms stay f32, which is negligible.
export const DTYPE_BYTES = { f32: 4, f16: 2, q8: 1.0625 };

// KV is stored as int8 with one f32 scale per kvQB(d) values of a head's row
// (kernels.js's store_kv). A block is at most 32 values and must divide
// head_dim, so a model with a small head_dim gets one scale per row.
export const kvQB = (d) => Math.min(32, d.head_dim);

// Bytes of one token's K (or V) for one full-attention layer: every KV head's
// int8 row followed by its scales.
export const kvRowBytes = (d) => d.n_kv_heads * (d.head_dim + 4 * d.head_dim / kvQB(d));

// Values in one boundary row crossing peers: the residual stream, on an hc
// checkpoint its hc.count parallel streams laid end to end, or on DeepSeek
// V4.1 its 4 streams plus the 24-float FFN mix row.
export const rowWidth = (d) => (d.ds ? 4 * d.hidden + 24 : d.hidden * (d.hc?.count ?? 1));

// Boundary rows on the wire (net.js pack). f16 by default. `q8` (opt-in per
// request, DeepSeek V4.1 only): per row, values in blocks of Q8_BLOCK, each an
// f16 scale plus one int8 per value; the message pads each part to 4 bytes.
export const Q8_BLOCK = 32;
export const ROW_WIRES = ['f16', 'q8'];
export const wireRowBytes = (W, wire = 'f16') => (wire === 'q8' ? W + 2 * Math.ceil(W / Q8_BLOCK) : 2 * W);

// The most side-payload bytes one DeepSeek V4.1 row carries across any block
// boundary at a context of `ctx` tokens (model/dsv41-side.js): every upstream
// owner's new compressed-KV and indexer-key rows (f16, 1/ratio per token), the
// candidate mask's words, and the top-k (u16 while the compressed store has
// under 2^16 rows, else i32). The prefill window is sized from it (route.js).
export function dsSideRowBytes(d, ctx = DEFAULT_CTX) {
    const ds = d.ds;
    if (!ds) return 0;
    const n = d.n_layer, k = ds.index.topk;
    let worst = 0;
    for (let b = 1; b < n; b++) {
        let bytes = 0, maxComp = 0;
        for (const o of ds.owners) {
            if (o >= b || !ds.ownerOf.some((ow, L) => L >= b && ow === o)) continue;
            bytes += ((d.head_dim + ds.index.dim) * 2) / ds.ratios[o];
            maxComp = Math.max(maxComp, Math.ceil(ctx / ds.ratios[o]));
        }
        const src = ds.cand.source;
        if (src >= 0 && src < b && ds.sources.some((L) => L >= b && L > src && ds.ownerOf[L] === ds.ownerOf[src])) {
            bytes += Math.ceil(Math.floor(ctx / ds.ratios[src]) / (ds.cand.bs * 32)) * 4;
        }
        let topk = false;
        for (let L = b; L < n; L++) if (ds.ratios[L]) { topk = ds.sourceOf[L] < b && ds.sourceOf[L] >= 0; break; }
        if (topk) {
            for (const r of ds.ratios) if (r) maxComp = Math.max(maxComp, Math.ceil(ctx / r));
            bytes += k * (maxComp < 0xFFFF ? 2 : 4);
        }
        worst = Math.max(worst, bytes);
    }
    return Math.ceil(worst);
}

// Pure DeepSeek V4.1 cost dims (no WebGPU imports; matches dsv41.js dsDims).
function dsCostDims(m) {
    if (m.ds) return m.ds;
    const x = m.dsv41;
    if (!x) return undefined;
    const n = m.n_layer;
    const owners = x.kv_source_layers ?? [], sources = x.index_source_layers ?? [];
    const last = (list, L) => list.filter((v) => v <= L).at(-1) ?? -1;
    return {
        qLora: x.q_lora_rank, oLora: x.o_lora_rank, oGroups: x.o_groups, window: x.window,
        ratios: x.compress_ratios, compTheta: x.compress_rope_theta, yarn: x.yarn,
        owners, sources,
        ownerOf: Array.from({ length: n }, (_, L) => (x.compress_ratios?.[L] ? last(owners, L) : -1)),
        sourceOf: Array.from({ length: n }, (_, L) => (x.compress_ratios?.[L] ? last(sources, L) : -1)),
        index: { nh: x.index.n_heads, dim: x.index.head_dim, topk: x.index.topk },
        cand: { source: x.candidate.source, topk: x.candidate.topk_blocks, bs: x.candidate.block_size },
        hc: { iters: x.hc.sinkhorn_iters, eps: x.hc.eps },
        routeScale: x.router.route_scale, swigluLimit: x.swiglu_limit,
        engram: m.engram ? {
            layers: m.engram.layers,
            cols: (m.engram.max_ngram - 1) * m.engram.n_heads,
            width: m.engram.head_dim,
        } : null,
    };
}

// Dimensions under both spellings: the manifest's (`n_head`, `n_kv_head`) and
// loader.js's (`n_heads`, `n_kv_heads`). `bytes` is the size of one stored
// weight. It does not apply to KV, which is priced by kvRowBytes().
export const costDims = (m) => ({
    hidden:     m.hidden,
    n_layer:    m.n_layer,
    n_heads:    m.n_heads ?? m.n_head,
    n_kv_heads: m.n_kv_heads ?? m.n_kv_head,
    head_dim:   m.head_dim,
    ffn:        m.ffn,
    bytes:      m.bytes ?? DTYPE_BYTES[m.dtype ?? 'f32'] ?? 4,
    // Kept so this object and loader.js's dims give the same block cost.
    // Absent on non-hybrid checkpoints, where kvShare() is 1.
    layer_types: m.layer_types,
    // Gated DeltaNet's widths, for recurrentStateBytes(): loader.js's `linear`
    // or the manifest's `linear_*` fields. Absent when not hybrid.
    linear: m.linear ?? (m.linear_num_value_heads ? {
        nV:       m.linear_num_value_heads,
        Dk:       m.linear_key_head_dim,
        Dv:       m.linear_value_head_dim,
        K4:       m.linear_conv_kernel_dim,
        keyDim:   m.linear_num_key_heads * m.linear_key_head_dim,
        valueDim: m.linear_num_value_heads * m.linear_value_head_dim,
    } : undefined),
    // The MoE FFN's widths, for formulaWeightBytes(): loader.js's `moe` or
    // the manifest's moe_* fields. Absent on a dense checkpoint.
    moe: m.moe ?? (m.moe_num_experts ? {
        nExp:        m.moe_num_experts,
        K:           m.moe_top_k,
        inter:       m.moe_intermediate_size,
        sharedInter: m.moe_shared_expert_intermediate_size ?? 0,
        sharedGate:  !!m.moe_shared_gate,
        layers:      new Set(m.moe_layers
                         ?? Array.from({ length: m.n_layer }, (_, i) => i)),
    } : undefined),
    // The QSA indexer's widths, for qsaStateBytes() and the indexed_attention
    // weight formula: loader.js's `indexer` or the manifest's nested section.
    indexer: m.indexer ? {
        nHeads:  m.indexer.nHeads ?? m.indexer.n_heads,
        headDim: m.indexer.headDim ?? m.indexer.head_dim,
        budget:  m.indexer.budget,
        ratio:   m.indexer.ratio,
    } : undefined,
    // Hyper-connections, for rowWidth() and the hc weight term.
    hc: m.hc ? { count: m.hc.count, lowrank: m.hc.lowrank } : undefined,
    // The PLE section, for pleRingBytes() on its one layer.
    ple: m.ple,
    // Qwen2 projection biases, for formulaWeightBytes().
    attn_bias: m.attn_bias ?? m.attnBias,
    // The MTP draft head, for mtpBytes().
    mtp: m.mtp,
    // For endBytes(): the embedding and LM head tables.
    vocab:        m.vocab,
    tied_lm_head: m.tied_lm_head,
    rot_dim:      m.rot_dim,
    // DeepSeek V4.1 (dsv41.js): low-rank Q/O-LoRA, compressed MQA, MXFP4 experts.
    ds:           dsCostDims(m),
    // Actual file sizes, when the manifest lists its tensors.
    stored: m.stored ?? storedBytes(m),
});

// Sums tensor entries, including a q8 tensor's scales.
const sumEntries = (entries) =>
    (entries ?? []).reduce((n, e) => n + e.size + (e.scales_size ?? 0), 0);

// Stored bytes of one file, from the manifest's tensor entries. Undefined when
// the manifest does not list the file, so a caller can tell "not listed" from
// "empty". loader.js uses it to pick between a cacheable whole-file GET and the
// resumable ranged path.
export function fileBytes(m, fn) {
    const entries = m?.files?.[fn];
    return entries ? sumEntries(entries) : undefined;
}

// Stored bytes of every block and of the embedding and head tables, summed
// from the manifest's tensor entries (including a q8 tensor's scales). This is
// what loader.js uploads, so a claim is charged its real size. Undefined for a
// manifest with no file listing; the formulas below are used then.
export function storedBytes(m) {
    if (!m?.files || !(m.n_layer > 0)) return undefined;
    const tensor = (fn, name) =>
        sumEntries((m.files[fn] ?? []).filter((e) => e.name === name));
    const blocks = Array.from({ length: m.n_layer },
        (_, i) => fileBytes(m, `block_${String(i).padStart(2, '0')}.bin`));
    if (blocks.some((b) => !b)) return undefined;
    // A MoE block's routed expert tables live in their own file, priced
    // separately so an offloading peer can subtract them (0 elsewhere).
    const experts = Array.from({ length: m.n_layer },
        (_, i) => m.experts?.[`block_${String(i).padStart(2, '0')}`]?.size ?? 0);
    // DeepSeek V4.1's DSpark stages keep their routed experts in files of
    // their own (manifest.experts['mtp.<s>']), part of the draft head's cost.
    const mtpExperts = Object.entries(m.experts ?? {})
        .filter(([k]) => /^mtp\.\d+$/.test(k)).reduce((n, [, e]) => n + (e.size ?? 0), 0);
    return {
        blocks,
        experts,
        wte:     tensor('client.bin', 'wte'),
        // The final collapse: a lone `norm`, or an hc checkpoint's mixer trio.
        norm:    ['norm', 'mixer_norm', 'mixer_down', 'mixer_up']
                     .reduce((n, t) => n + tensor('client.bin', t), 0),
        // 0, not undefined: a tied checkpoint has no lm_head.bin.
        lm_head: fileBytes(m, 'lm_head.bin') ?? 0,
        // The MTP draft head's bundle, 0 without one (DSpark: with its
        // stages' expert files, which `mtpExperts` counts alone).
        mtp: m.mtp ? (fileBytes(m, m.mtp.file) ?? 0) + mtpExperts : 0,
        mtpExperts,
    };
}

// What one held block's weights cost on the GPU, by kind:
//
//   full_attention
//     input_layernorm   H                    q_proj   qDim × H
//     k_proj, v_proj    kv × H each          o_proj   H × qDim
//     post_attn_norm    H                    gate, up, down   ffn × H each
//     attn_gate         qDim × H             (hybrid checkpoints only)
//
//   linear_attention (Gated DeltaNet)
//     in_proj_q, _k     keyDim × H each      in_proj_v, _z   valueDim × H each
//     in_proj_a, _b     nV × H each          out_proj        H × valueDim
//     conv1d_q/k/v      (2·keyDim + valueDim) × K4           gate, up, down
//
// `qDim` is n_heads*head_dim, which equals H except on a hybrid checkpoint's
// full-attention layers (Qwen3.8-27B: 6144 vs 5120).
//
// A fallback: blockWeightBytes() prefers the file sizes from storedBytes()
// when the manifest lists them. The embedding table is a position of its own
// (endBytes()) and is not counted here.
// DeepSeek V4.1's per-expert MXFP4 record size (4 KiB-aligned gate|up|down),
// and fallback dense + routed block weight bytes when stored sizes are absent.
export function dsExpertRecordBytes(d) {
    const m = d.moe;
    if (!m) return 0;
    return Math.ceil(3 * m.inter * d.hidden * (0.5 + 1 / 32) / 4096) * 4096;
}

function dsFormulaResidentBytes(d, L) {
    const ds = d.ds, D = d.hidden, H = d.n_heads, HD = d.head_dim, m = d.moe;
    const isQ8 = (d.bytes ?? 4) < 2;
    const lin = (out, inn) => (isQ8 ? out * inn + out * Math.ceil(inn / 64) * 4 : out * inn * (d.bytes ?? 4));
    const f32 = (n) => n * 4;
    let b = lin(ds.qLora, D) + lin(H * HD, ds.qLora) + lin(HD, D)
        + lin(ds.oGroups * ds.oLora, (H * HD) / ds.oGroups) + lin(D, ds.oGroups * ds.oLora);
    b += lin(m.sharedInter, D) * 2 + lin(D, m.sharedInter);
    b += f32(2 * D + ds.qLora + HD + H);                     // norms + sinks
    b += f32(m.nExp * D + m.nExp);                           // router + router_bias (always f32)
    b += f32(2 * (24 * 4 * D + 24 + 3));                     // hc_attn_* + hc_ffn_* (always f32)
    if (ds.owners.includes(L)) {
        b += f32(HD * D) * (ds.ratios[L] > 1 ? 2 : 1) + f32(HD);
        b += f32(ds.index.dim * HD + ds.index.dim);
    }
    if (ds.sources.includes(L)) {
        b += lin(ds.index.nh * ds.index.dim, ds.qLora) + f32(ds.index.nh * D);
    }
    if (ds.engram?.layers.includes(L)) {
        b += lin(5 * D, ds.engram.cols * ds.engram.width) + f32(2 * 4 * D);
    }
    return b;
}

function formulaWeightBytes(d, kind, index = null) {
    if (d.ds) {
        const ex = expertFileBytes(d, index);
        if (index != null) return dsFormulaResidentBytes(d, index) + ex;
        let sum = 0;
        for (let i = 0; i < d.n_layer; i++) sum += dsFormulaResidentBytes(d, i);
        return sum / d.n_layer + ex;
    }
    const H = d.hidden, kv = d.n_kv_heads * d.head_dim, qDim = d.n_heads * d.head_dim;
    const ffn = ffnWeights(d, index);
    const hybrid = new Set(d.layer_types ?? []).size > 1;
    // Hyper-connections swap the two per-block norms (inside ffnWeights'
    // H*2) for two site blocks of norm + lowrank mix + inject rows.
    const W = rowWidth(d);
    const hc = d.hc ? 2 * (W + 2 * d.hc.lowrank * W + d.hc.count * W) - 2 * H : 0;
    if (kind === 'linear_attention' && d.linear) {
        const { nV, K4, keyDim, valueDim } = d.linear;
        return (keyDim * H * 2 + valueDim * H * 2 + nV * H * 2 + H * valueDim
            + (keyDim * 2 + valueDim) * K4 + ffn + hc) * (d.bytes ?? 4);
    }
    // indexed_attention is the gated full_attention block plus the indexer's
    // fused projection and two head-dim norms.
    const ix = kind === 'indexed_attention' && d.indexer
        ? (d.indexer.nHeads + 1) * d.indexer.headDim * H + 2 * d.indexer.headDim : 0;
    // Qwen2's three projection biases; a rounding error next to the matrices.
    const bias = d.attnBias || d.attn_bias ? qDim + 2 * kv : 0;
    return (qDim * H * (hybrid ? 3 : 2) + kv * H * 2 + ffn + hc + ix + bias) * (d.bytes ?? 4);
}

// The FFN's weights (in weight counts, not bytes): the dense SwiGLU, or on a
// MoE block the router, the shared expert and every routed expert's three
// tables. With no index, a MoE checkpoint prices the routed form — the mean a
// claim is sized by, and exact when every layer routes (moe_layers usually
// names them all).
function ffnWeights(d, index = null) {
    const H = d.hidden, m = d.moe;
    const moe = m && (index == null || m.layers?.has(index));
    if (!moe) return d.ffn * H * 3 + H * 2;
    const nExpS = m.nExp + (m.sharedGate ? 1 : 0);
    return nExpS * H + 3 * m.sharedInter * H + m.nExp * 3 * m.inter * H + H * 2;
}

// One block's weights. `index` selects a block, `kind` a kind of block. With
// neither, returns the mean over the model, used to price a claim before its
// blocks are known. `d.bytes` applies only to the weights, so f16 saves less
// on wide-KV models than the parameter count suggests.
export function blockWeightBytes(d, { index, kind } = {}) {
    const kinds = d.layer_types;
    const kindOf = (i) => kinds?.[i] ?? 'full_attention';
    const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
    const stored = d.stored?.blocks;
    if (stored) {
        // A MoE block's weights are its resident file plus its experts file.
        const ex = d.stored.experts;
        const total = (i) => stored[i] + (ex?.[i] ?? 0);
        if (index != null) return total(index);
        const idxs = stored.map((_, i) => i).filter((i) => !kind || kindOf(i) === kind);
        if (idxs.length) return mean(idxs.map(total));
    }
    if (index != null) return formulaWeightBytes(d, kindOf(index), index);
    if (kind || !kinds?.length) return formulaWeightBytes(d, kind ?? 'full_attention');
    return mean(kinds.map((k, i) => formulaWeightBytes(d, k, i)));
}

// The fraction of blocks that keep a KV cache. 1 unless the checkpoint is
// hybrid: Qwen3.8-27B runs Gated DeltaNet on 48 of its 64 layers, which hold a
// fixed-size recurrent state instead. qwen4's indexed_attention layers keep KV
// like full_attention (the indexer only masks what attention reads). Averaged
// over the model, because a claim is priced before its blocks are known.
export const kvShare = (d) => {
    const kinds = d.layer_types;
    if (!kinds?.length) return 1;
    return kinds.filter((k) => k !== 'linear_attention').length / kinds.length;
};

// One session's recurrent state on one linear_attention layer (model.js's
// makeRecurrentState): the DeltaNet state plus causal_conv1d's three history
// rings, all f32. 0 on a checkpoint with no linear layers.
export function recurrentStateBytes(d) {
    if (!d.linear) return 0;
    const { nV, Dk, Dv, K4, keyDim, valueDim } = d.linear;
    const Kh = K4 - 1;
    return (nV * Dk * Dv + Kh * keyDim * 2 + Kh * valueDim) * 4;
}

// The PLE layer's dilated-conv ring (model.js makeRecurrentState with
// ple = true): the (conv_kernel - 1) * dilation rows of gated-normed values
// before a job's row 0, each a full residual row wide. One linear_attention
// layer per model carries it, on top of its GDN state.
export function pleRingBytes(d) {
    if (!d.ple) return 0;
    return (d.ple.conv_kernel - 1) * d.ple.dilation * rowWidth(d) * 4;
}

// One session's QSA indexer state on one indexed_attention layer: the raw
// per-position indexer keys and the per-block pooled keys, both f16 sized to
// the frame's context. Position-addressed and rewindable, unlike the
// recurrent state, but per-session all the same — adoption copies it from a
// snapshot, so it is priced for sessions and snapshots alike.
export function qsaStateBytes(d, nMax = DEFAULT_CTX) {
    const ix = d.indexer;
    if (!ix) return 0;
    return (nMax + Math.ceil(nMax / ix.ratio)) * ix.headDim * 2;
}

// The widest speculative verify job, in tokens: the last sampled token plus
// up to SPEC_COLS - 1 drafts. At most kernels.js's GEMV_ROWS_MAX, so every
// verify row goes through the batched GEMV and gets plain decoding's bits.
export const SPEC_COLS = 8;

// DeepSeek V4.1's rollback depth W (stage.js #dsSeek): how far below a
// session's frontier a job may start. The window rings get max(tMax, W) slots
// past the window and each ratio > 1 compressor a checkpoint ring of W + ratio
// raw rows, so every rewind of at most W rows finds its state intact.
// Pipelined speculation keeps at most W frames in flight (route.js, S4b).
export const DS_SPEC_DEPTH = 16;

// One linear_attention block's replay data for one speculating session
// (model.js makeReplayLayer): the recurrent state and conv rings as they were
// before a verify job, and that job's per-token inputs, enough to re-run its
// first k tokens after a rejection.
export function replayLayerBytes(d, cols = SPEC_COLS, ple = false) {
    if (!d.linear) return 0;
    const { nV, keyDim, valueDim } = d.linear;
    const base = recurrentStateBytes(d) + cols * (keyDim * 2 + valueDim + nV * 2) * 4;
    return ple && d.ple ? base + pleRingBytes(d) + cols * rowWidth(d) * 4 : base;
}

// DeepSeek V4.1's unpaged per-session cache bytes (dsv41.js makeDsCache):
// window rings ((window + max(tMax, spec)) * head_dim) for every held layer,
// plus one compressed-KV + indexer-K store (+ ratio > 1 carry and its rollback
// checkpoints) per owner held or read by a consumer in [lo, hi). Stores are f16 on shader-f16 devices (CLI/Dawn),
// f32 otherwise.
export function dsRangeStateBytes(d, lo = 0, hi = d.n_layer,
                                  { nMax = DEFAULT_CTX, tMax = PAGE_TOKENS, f16 = true, spec = DS_SPEC_DEPTH } = {}) {
    const ds = d.ds;
    if (!ds || hi <= lo) return 0;
    const elem = f16 ? 2 : 4, HD = d.head_dim, ring = ds.window + Math.max(tMax, spec);
    let bytes = (hi - lo) * Math.max(16, ring * HD * elem);
    const owners = new Set();
    for (let L = lo; L < hi; L++) {
        if (ds.owners.includes(L)) owners.add(L);
        if (ds.ownerOf[L] >= 0) owners.add(ds.ownerOf[L]);
    }
    for (const o of owners) {
        const cap = Math.ceil(nMax / ds.ratios[o]);
        bytes += Math.max(16, cap * HD * elem) + Math.max(16, cap * ds.index.dim * elem);
        if (ds.ratios[o] > 1) bytes += 2 * Math.max(16, ds.ratios[o] * HD * 4) + dsCkptBytes(d, o, spec);
    }
    return bytes;
}

// A ratio > 1 owner's rollback checkpoints (dsv41.js makeDsCache): the raw
// kv and gate rows of the last spec + ratio positions, f32.
export const dsCkptBytes = (d, o, spec = DS_SPEC_DEPTH) =>
    (spec > 0 && d.ds.ratios[o] > 1 ? 2 * Math.max(16, (spec + d.ds.ratios[o]) * d.head_dim * 4) : 0);

export function dsBlockStateBytes(d, index,
                                  { nMax = DEFAULT_CTX, tMax = PAGE_TOKENS, f16 = true, spec = DS_SPEC_DEPTH } = {}) {
    const ds = d.ds;
    if (!ds) return 0;
    const elem = f16 ? 2 : 4, HD = d.head_dim, ring = ds.window + Math.max(tMax, spec);
    let bytes = Math.max(16, ring * HD * elem);
    if (ds.owners.includes(index)) {
        const cap = Math.ceil(nMax / ds.ratios[index]);
        bytes += Math.max(16, cap * HD * elem) + Math.max(16, cap * ds.index.dim * elem);
        if (ds.ratios[index] > 1) bytes += 2 * Math.max(16, ds.ratios[index] * HD * 4) + dsCkptBytes(d, index, spec);
    }
    return bytes;
}

// Everything one held block costs on the GPU: its weights, plus its share of
// the KV pool (full_attention) or a recurrent state in every session frame
// (linear_attention). `index` selects a block and is exact, `kind` a kind of
// block. With neither, returns the mean weighted by kvShare().
//
// A linear_attention block also reserves `spec` speculative replay slots
// (stage.js, one per session speculating through it at once), `slots` by
// default, as the Runner does, and `snaps` shared prefix snapshots (one
// recurrent state per block per snapshot, SNAP_SLOTS by default).
export function blockBytes(d, { nMax = DEFAULT_CTX, slots = SLOTS, sessions = SESSIONS, spec = slots,
                                snaps = SNAP_SLOTS, kind, index, f16 = true } = {}) {
    if (d.ds) {
        const weights = blockWeightBytes(d, { index, kind });
        const state = index != null
            ? dsBlockStateBytes(d, index, { nMax, f16 }) * sessions
            : (dsRangeStateBytes(d, 0, d.n_layer, { nMax, f16 }) * sessions) / d.n_layer;
        return weights + state;
    }
    if (index != null) kind = d.layer_types?.[index] ?? 'full_attention';
    // Per-kind state: a KV share of the pool, a recurrent state (+ replay
    // slots) per frame, or — indexed_attention — KV plus the indexer state
    // per frame and snapshot. Additive per kind, since indexed layers carry
    // both a position-addressed cache and per-session state.
    const stateBytes = (k, i = null) => {
        if (k === 'linear_attention') {
            // The PLE layer's conv ring rides on its recurrent state and its replay slot.
            const ple = i != null && d.ple?.layer === i;
            const ring = ple ? pleRingBytes(d) : 0;
            return (recurrentStateBytes(d) + ring) * (sessions + snaps)
                + replayLayerBytes(d, SPEC_COLS, ple) * spec;
        }
        const kv = kvRowBytes(d) * nMax * 2 * slots;
        if (k === 'indexed_attention')
            return kv + qsaStateBytes(d, nMax) * (sessions + snaps);
        return kv;
    };
    const weights = blockWeightBytes(d, { index, kind });
    if (index != null) return weights + stateBytes(kind, index);
    if (kind) return weights + stateBytes(kind);
    const kinds = d.layer_types;
    if (!kinds?.length) return weights + stateBytes('full_attention');
    return weights + kinds.reduce((a, k, i) => a + stateBytes(k, i), 0) / kinds.length;
}

// The expert-file bytes of one block (`index`), or the mean over the model
// (how a claim is priced before its blocks are known). This is the part of a
// MoE block an offloading peer moves out of VRAM. 0 on a dense model.
export function expertFileBytes(d, index = null) {
    const ex = d.stored?.experts;
    if (ex) {
        if (index != null) return ex[index] ?? 0;
        return ex.reduce((a, b) => a + b, 0) / ex.length;
    }
    const m = d.moe;
    if (!m) return 0;
    const per = d.ds ? m.nExp * dsExpertRecordBytes(d) : m.nExp * 3 * m.inter * d.hidden * (d.bytes ?? 4);
    if (index != null) return (m.layers?.has(index) ?? true) ? per : 0;
    return per * (m.layers?.size ?? d.n_layer) / d.n_layer;
}

// One held block's cost for a peer that offloads its routed experts
// (experts.js): the resident price minus the experts file the store parks in
// host RAM or disk. The slot pool and region the store allocates instead are
// a fixed reservation the capacity budget subtracts once, not a per-block
// term. Peer-local pricing only — the server keeps conservative resident
// pricing, so no protocol change.
export function offloadBlockBytes(d, opts = {}) {
    return blockBytes(d, opts) - expertFileBytes(d, opts.index ?? null);
}

// The least VRAM an offloading peer's expert store can work with when it
// holds `nLayers` MoE layers (experts.js build(), shared layout): P slots per
// layer with P >= K (one decode row's experts) and P * nLayers >= nExp (the
// region aliases the pools), so P = max(K, ceil(nExp / nLayers)), each slot
// one expert. A slot is priced at the
// expert file's bytes per expert, which its 4 KiB-aligned records make a
// little over the GPU slice: an upper bound. 0 on a dense model.
export function expertCacheBytes(d, nLayers = 1) {
    const m = d.moe;
    if (!m || nLayers <= 0) return 0;
    let file = 0;
    for (let i = 0; i < d.n_layer; i++) file = Math.max(file, expertFileBytes(d, i));
    const perExpert = file / m.nExp;
    return Math.max(m.K, Math.ceil(m.nExp / nLayers)) * nLayers * perExpert;
}

// The least an expert store's cache can be whatever number of layers a tab
// ends up holding: expertCacheBytes() at its worst. A cache set by hand (the
// create page's floor, the join screen's slider) must be at least this.
export function expertCacheFloor(d) {
    let floor = 0;
    for (let n = 1; n <= d.n_layer; n++) floor = Math.max(floor, expertCacheBytes(d, n));
    return floor;
}

// What an offloading tab with no VRAM limit set claims for. It cannot grow
// afterwards (engine.js #growClaim), so its first claim is its whole
// holding; a limit on the page or ?gb= replaces this.
export const OFFLOAD_DEFAULT_BYTES = 4 * 2 ** 30;

// The routed experts' share of the whole model: what an offloading cluster
// keeps in RAM or on disk instead of on its graphics cards.
export function expertsTotalBytes(d) {
    let n = 0;
    for (let i = 0; i < d.n_layer; i++) n += expertFileBytes(d, i);
    return n;
}

// What holding the MTP draft head costs, apart from its scratch: its file,
// and its layer's K and V laid out as one more KV pool layer.
//
// DeepSeek V4.1's DSpark drafter (held by the head peer): mtp.bin and its
// stages' expert files, plus each stage's window ring per session (its
// stages are window-only). `offload`: the stages' routed experts live in the
// expert store, priced as K slots per stage, as an offloaded block's are.
//
// `wte`: also the drafter's own copy of the embedding table (it embeds its
// block), which the head peer loads when it does not hold position 0. Chosen
// over a per-draft row gather: ~660 MiB at q8 on the release, about 9% of
// the drafter, and no round trip per draft.
export function mtpBytes(d, { nMax = DEFAULT_CTX, slots = SLOTS, sessions = SESSIONS, offload = false,
                              f16 = true, wte = false } = {}) {
    if (!d.mtp) return 0;
    if (d.mtp.dspark && d.ds) {
        const x = d.mtp.dspark, stages = x.stages, nExp = x.nExp ?? x.n_routed_experts, K = x.K ?? x.top_k;
        const ex = d.stored?.mtpExperts ?? 0;
        const weights = (d.stored?.mtp ?? 0) - (offload ? ex - stages * K * (ex / (stages * nExp)) : 0);
        const ring = d.ds.window + PAGE_TOKENS;
        const table = wte ? (d.stored?.wte ?? (d.vocab ?? 0) * d.hidden * (d.bytes ?? 4)) : 0;
        return weights + table + stages * Math.max(16, ring * d.head_dim * (f16 ? 2 : 4)) * sessions;
    }
    return (d.stored?.mtp ?? 0) + kvRowBytes(d) * nMax * 2 * slots;
}

// DeepSeek V4.1's DSpark placement rule: the positions one peer must hold
// for the drafter, [first target block's position, the end). That peer runs
// the target layers (main_hidden) and the head (the sampled token) in one
// pass. Null without a drafter.
export function dsparkSpan(d) {
    const p = d.mtp?.dspark;
    if (!d.ds || !p) return null;
    const t = p.targets ?? p.target_layers;
    return [Math.min(...t) + 1, positions(d.n_layer)];
}

// What a whole model costs at a context window, summed over every position
// (both end tables once each). For the create page's preview.
export function modelBytes(d, opts = {}) {
    let n = endBytes(d, 'embed') + endBytes(d, 'head');
    for (let i = 0; i < d.n_layer; i++) n += blockBytes(d, { ...opts, index: i });
    return n + mtpBytes(d, opts);
}

// What holding an end position costs. The embedding is `wte` (client.bin,
// which also holds the final norm). The head is `lm_head`, or `wte` on a tied
// checkpoint, where a peer holding both ends stores it once.
export function endBytes(d, end) {
    const table = (d.vocab ?? 0) * d.hidden * (d.bytes ?? 4);
    const s = d.stored;
    const client = s ? s.wte + s.norm : table;
    if (end === 'head' && d.tied_lm_head === false) return s ? s.lm_head + s.norm : table;
    return client;
}

// GPU bytes per position (the embedding, each block, the head): the weights
// plus each block's chat memory at the cluster's context window `nMax`,
// priced as the create page prices the whole model (modelBytes()). Null when
// the manifest has no stored sizes.
//
// `offload`: the cluster's peers keep a MoE model's routed experts in RAM or
// on disk (an `&experts=` link), so a MoE block is priced as the engine
// claims it: without its experts file, plus K slots of expert cache (the
// share engine.js #capacity reserves per block). Dense models are unchanged.
export function positionBytes(manifest, { nMax, sessions, snaps, offload = false } = {}) {
    const d = costDims(manifest);
    if (!d.stored) return null;
    d.n_pos = manifest.n_pos;
    const opts = { nMax, ...(sessions && { sessions, slots: poolSlots(sessions) }), ...(snaps && { snaps }) };
    const cachePer = offload && d.moe ? expertCacheBytes(d, 1) * d.moe.K / d.moe.nExp : 0;
    const block = (i) => (cachePer && d.moe.layers.has(i)
        ? offloadBlockBytes(d, { ...opts, index: i }) + cachePer : blockBytes(d, { ...opts, index: i }));
    return [endBytes(d, 'embed'),
        ...Array.from({ length: d.n_layer }, (_, i) => block(i)),
        endBytes(d, 'head') + mtpBytes(d, { ...opts, offload: !!cachePer, wte: true })];
}

// Bytes of the positions nobody ready holds (coverage()'s holes), or 0 when
// the sizes are unknown.
export function missingBytes(cov, posBytes) {
    if (!posBytes) return 0;
    let n = 0;
    for (const [lo, hi] of cov.holes) for (let x = lo; x < hi; x++) n += posBytes[x] ?? 0;
    return n;
}

// The smallest range the server hands out, in bytes of weights. In bytes so
// it works across model sizes. Weights only: the minimum balances fetch cost
// and extra hops against depth, and KV is local VRAM, which the engine's
// capacity budget counts. A default; place() does not depend on it.
export const MIN_BYTES = 135 * 2 ** 20;

// What a tab offers to hold by default. Too low costs depth. Too high makes a
// tab download its whole claim before allocation fails, so this is set low.
export const DEFAULT_BYTES = 1.5 * 2 ** 30;

// How many blocks fit in `bytes`, rounded down. 0 when one block does not fit.
export function budgetBlocks(d, L, bytes = DEFAULT_BYTES, opts) {
    return Math.min(L, Math.floor(bytes / blockBytes(d, opts)));
}

// How many of `N` positions fit in `vram` bytes given a budget.js claimCost()
// result. Caps at `N - 1` when `vram` covers `fixed + N * per` but falls short
// of the whole-model price `cost.whole` (both end tables on an untied model).
// Lives here so serve-client.js (main thread) and engine.js (worker) share one
// rule without pulling the model layer onto the main thread.
export function claimPositions(cost, vram, N) {
    const n = Math.max(0, Math.min(Math.floor((vram - cost.fixed) / cost.per) || 0, N));
    return n === N && cost.whole != null && vram < cost.whole ? Math.max(0, N - 1) : n;
}

// The minimum range in blocks, rounded up. At least one: if every block of a
// model exceeds MIN_BYTES, refusing single blocks would make it uncoverable.
export function floorBlocks(d, L) {
    return Math.min(L, Math.max(1, Math.ceil(MIN_BYTES / blockWeightBytes(d))));
}

// A holding is anything with numeric `lo`/`hi`, or null `lo` for a peer
// holding nothing. Roster entries have this shape.
export const holding = (p) => p?.lo != null && p.hi > p.lo;

export const holds = (p, x) => holding(p) && p.lo <= x && x < p.hi;

// --- The claim and the holding ---

// A peer serves each position as soon as it has downloaded it, so a roster
// entry carries two ranges:
//
//   [lo, hi)     the claim     reserved, not necessarily downloaded
//   [lo, have)   the holding   downloaded, warmed up, servable
//
// `have` starts at `lo` and only rises.
//
// `served()` returns the entry with its holding as the range. The browsers use
// it for routing, coverage, `r` and the block map, which all concern what can
// run now. The server places on the claims, so two peers downloading at once
// are not both sent to the same hole.
//
// A holding only grows, so a stale roster can only understate it, and a route
// computed from one is still valid.
export const served = (p) => (p?.have == null ? p : { ...p, hi: p.have });

// Whether a peer is still downloading part of its claim. Not used for routing.
// The block map uses it to show a position as loading, not unheld.
export const filling = (p) => holding(p) && (p.have ?? p.hi) < p.hi;

// Sorted, so every browser picks the same lowest id.
export const holders = (peers, x) =>
    peers.filter((p) => holds(p, x)).map((p) => p.id).sort((a, b) => a - b);

// depth[x] for every position, by a difference array and a prefix sum.
// O(n + L).
export function depths(peers, L) {
    const diff = new Int32Array(L + 1);
    for (const p of peers) {
        if (!holding(p)) continue;
        const lo = Math.min(L, Math.max(0, Math.floor(p.lo)));
        const hi = Math.min(L, Math.max(0, Math.floor(p.hi)));
        if (hi <= lo) continue;
        diff[lo]++;
        diff[hi]--;
    }
    const d = new Int32Array(L);
    let run = 0;
    for (let x = 0; x < L; x++) { run += diff[x]; d[x] = run; }
    return d;
}

// `r`: 0 means the model cannot run, 1 that any departure at the thinnest
// position breaks it, 2 that any single peer can leave mid-chat.
export function minDepth(peers, L) {
    const d = depths(peers, L);
    let r = Infinity;
    for (let x = 0; x < L; x++) r = Math.min(r, d[x]);
    return L === 0 ? 0 : r;
}

// A path from 0 to L exists exactly when the ranges cover every position.
export const covers = (peers, L) => minDepth(peers, L) >= 1;

// Uncovered runs of positions, for reporting.
export function gaps(peers, L) {
    const d = depths(peers, L);
    const out = [];
    for (let x = 0; x < L; x++) {
        if (d[x]) continue;
        const lo = x;
        while (x < L && !d[x]) x++;
        out.push([lo, x]);
    }
    return out;
}

// Coverage stats for the UI, in one pass over the roster.
export function coverage(peers, L) {
    const d = depths(peers, L);
    let covered = 0, r = L > 0 ? Infinity : 0;
    const holes = [];
    for (let x = 0; x < L; x++) {
        r = Math.min(r, d[x]);
        if (d[x] > 0) { covered++; continue; }
        const lo = x;
        while (x + 1 < L && !d[x + 1]) x++;
        holes.push([lo, x + 1]);
    }
    return { depths: d, covered, total: L, r: r === Infinity ? 0 : r, holes };
}

// How many blocks a peer claiming `cap` gets. Below `floor` it gets none: a
// range that small costs its holder a download and adds two hops per token for
// little depth.
//
// `floor` is a parameter because it depends on the model. The server computes
// it once and sends it in the welcome, so both sides use the same number.
export function size(cap, L, floor) {
    if (!(L > 0)) return 0;
    const f = Math.min(Math.max(1, Math.floor(floor) || 1), L);
    if (!Number.isFinite(cap) || cap < f) return 0;
    return Math.min(Math.floor(cap), L);
}

// --- Placement ---

// Where to put a new range of `n` positions: the window whose sorted depth
// profile is lexicographically lowest. In order of priority, that:
//
//   1. Fills holes. A window with three uncovered positions beats one with
//      two, whatever else is in either.
//   2. Raises `r`. Once nothing is uncovered, the window over the thinnest
//      positions wins.
//
// Sorted profiles are used instead of the sum of depths because a sum would
// trade one uncovered position for three shallow ones, and a network with one
// hole cannot run.
//
// Ties are broken by the widest run of tied `lo`s: a run touching position 0
// takes 0, else a run reaching the right end takes `L - n`, so the first two
// equal peers on an empty line take opposite ends and an auto-growing pair
// grows toward each other (engine.js's #growClaim()) instead of over each
// other. An interior run takes its middle when the claim grows (`spread`) or
// is one wide, so the next grower splits the widest gap. A fixed-size wider
// claim takes the lowest tied `lo` instead: splitting a gap with it can leave
// remainders that need one more peer to cover than filling from an edge
// would (tools/split.test.mjs checks this exhaustively).
//
// O(L · n log n).
export function place(peers, n, L, { spread = false } = {}) {
    n = Math.max(1, Math.min(n, L));
    const d = depths(peers, L);

    let bestProfile = null;
    const ties = [];
    for (let lo = 0; lo + n <= L; lo++) {
        const profile = Array.from(d.subarray(lo, lo + n)).sort((a, b) => a - b);
        if (bestProfile === null || lexLess(profile, bestProfile)) {
            bestProfile = profile;
            ties.length = 0;
            ties.push(lo);
        } else if (!lexLess(bestProfile, profile)) {
            ties.push(lo);
        }
    }
    if (ties.length === 1) return ties[0];

    let bestStart = ties[0], bestLen = 1, runStart = ties[0], runLen = 1;
    for (let i = 1; i < ties.length; i++) {
        if (ties[i] === ties[i - 1] + 1) {
            runLen++;
        } else {
            if (runLen > bestLen) { bestLen = runLen; bestStart = runStart; }
            runStart = ties[i];
            runLen = 1;
        }
    }
    if (runLen > bestLen) { bestLen = runLen; bestStart = runStart; }
    if (bestStart === 0) return 0;
    if (bestStart + bestLen - 1 === L - n) return L - n;
    if (spread || n === 1) return bestStart + Math.floor((bestLen - 1) / 2);
    return ties[0];
}

const lexLess = (a, b) => {
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] < b[i];
    return false;
};

// `peers` must not include the peer being assigned. Otherwise a peer being
// re-placed would avoid its own range.
export function assign(peers, cap, L, floor, opts) {
    const n = size(cap, L, floor);
    if (!n) return null;
    const lo = place(peers, n, L, opts);
    return { lo, hi: lo + n };
}
