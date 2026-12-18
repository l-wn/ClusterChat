// The forward pass for full-attention (Llama-style) and Gated DeltaNet blocks,
// built from kernels.js. The math is in docs/model.md. Weight loading is
// separate: everything here takes a weights object of GPUBuffers.
//
// Every buffer is allocated by the caller and reused across steps.
// makeScratch() and makeCache() are called once, and forward() allocates
// nothing.

import {
    F32, makeStorage, makeReadback, uploadF32, uploadU32,
    matmulNobias, gatherEmbedNoPos, rmsnorm, reshapeHeads, storeKV, rope, pleGate,
    qkScoresGQA, kBiasScores, causalSoftmax, attnAVGQA, mergeHeads, addInplace, addBias, siluMul,
    sigmoidMul, causalConv1d, updateConvHistory, l2NormalizeHeads, gatedDeltaNetStep,
    copyF32, argmaxRows, roundF16,
    moeRoute, moeGus, moeDnc, sigmoidScaleAdd, MOE_EXPERTS_MAX,
    qsaPrep, qsaPool, qsaScore, qsaSelect, QSA_BLOCKS_MAX,
    hcNorm, siluScale, hcMix, hcWrite, hcExpand, zeroF32, GEMV_ROWS_MAX,
} from './kernels.js';
import { recurrentStateBytes, replayLayerBytes, qsaStateBytes, pleRingBytes, kvRowBytes,
         kvQB, SPEC_COLS, rowWidth } from '../split.js';
import { dsScratchBytes } from './dsv41.js';

// --- Shapes ---

// Checks the invariants the kernels assume: the head dims tile the hidden dim,
// and `group` is the GQA sharing factor. Returns a list of problems.
export function checkDims(d) {
    const problems = [];
    // Hybrid full-attention layers have n_heads*head_dim != hidden
    // (Qwen3.8-27B: 24*256 = 6144 vs 5120). o_proj maps qDim back to hidden.
    // DeepSeek V4.1 uses low-rank Q/O-LoRA projections (wo_b maps back).
    if (!d.hybrid && !d.qkNorm && !d.ds && d.n_heads * d.head_dim !== d.hidden)
        problems.push(`n_heads*head_dim (${d.n_heads * d.head_dim}) != hidden (${d.hidden})`);
    if (d.linear && d.linear.nV % d.linear.nK !== 0)
        problems.push(`linear.nV (${d.linear.nV}) not divisible by linear.nK (${d.linear.nK})`);
    if (d.n_heads % d.n_kv_heads !== 0)
        problems.push(`n_heads (${d.n_heads}) not divisible by n_kv_heads (${d.n_kv_heads})`);
    if (d.n_heads / d.n_kv_heads !== d.group)
        problems.push(`group (${d.group}) != n_heads/n_kv_heads (${d.n_heads / d.n_kv_heads})`);
    if (d.head_dim % 2 !== 0)
        problems.push(`head_dim (${d.head_dim}) must be even for RoPE's split-half pairing`);
    // The int8 KV cache packs four values to a word, in blocks of kvQB().
    if (d.head_dim % 4 !== 0 || d.head_dim % kvQB(d) !== 0)
        problems.push(`head_dim (${d.head_dim}) must be a multiple of 4 and of ${kvQB(d)} for the KV cache`);
    if (d.moe) {
        // The MoE kernels read x and h as vec4 with no scalar fallback.
        if (d.hidden % 4 !== 0)
            problems.push(`hidden (${d.hidden}) must be a multiple of 4 for the MoE kernels' vec4 reads`);
        if (d.moe.inter % 4 !== 0)
            problems.push(`moe inter (${d.moe.inter}) must be a multiple of 4 for the MoE kernels' vec4 reads`);
        if (!(d.moe.K >= 1) || d.moe.K > d.moe.nExp)
            problems.push(`moe top-k (${d.moe.K}) must be in [1, ${d.moe.nExp}]`);
        if (d.moe.nExp > MOE_EXPERTS_MAX)
            problems.push(`moe nExp (${d.moe.nExp}) exceeds moe_route's ${MOE_EXPERTS_MAX}`);
    }
    if (d.ple) {
        const ring = (d.ple.conv_kernel - 1) * d.ple.dilation;
        if (ring > 63)
            problems.push(`ple conv ring (${ring} rows) exceeds update_conv_history's 63`);
        if (d.layer_types?.[d.ple.layer] !== 'linear_attention')
            problems.push(`ple.layer ${d.ple.layer} is not a linear_attention block`);
    }
    if (d.indexer) {
        const ix = d.indexer;
        if (d.attnBias)
            problems.push('attn_bias (k_bias) is not supported with QSA indexed_attention');
        if (ix.headDim % 2 !== 0)
            problems.push(`indexer head_dim (${ix.headDim}) must be even: raw keys are f16 pairs`);
        if (ix.budget % ix.ratio !== 0)
            problems.push(`indexer budget (${ix.budget}) must divide into blocks of ${ix.ratio}`);
        const rotDim = d.rot_dim ?? d.head_dim;
        if (rotDim > ix.headDim)
            problems.push(`rot_dim (${rotDim}) exceeds indexer head_dim (${ix.headDim})`);
    }
    return problems;
}

// Gated DeltaNet's per-session state for one linear_attention layer. `S` is
// the recurrence's state (fixed size, independent of context length), and
// `hist{Q,K,V}` are causal_conv1d's history rings. WebGPU zero-fills new
// buffers, so a new state starts at zero. stage.js clears a reused one.
export function makeRecurrentState(device, d, ple = false) {
    const { nV, Dk, Dv, K4, keyDim, valueDim } = d.linear;
    const Kh = K4 - 1;
    return {
        S:     makeStorage(device, nV * Dk * Dv * F32),
        histQ: makeStorage(device, Kh * keyDim * F32),
        histK: makeStorage(device, Kh * keyDim * F32),
        histV: makeStorage(device, Kh * valueDim * F32),
        // The PLE layer's dilated-conv ring: the (K-1)*dilation rows of
        // gated-normed values before this job's row 0. Recurrent like the
        // conv rings above — cleared on a restart, snapshotted for adoption.
        ...(ple && { pleRing: makeStorage(device,
            (d.ple.conv_kernel - 1) * d.ple.dilation * rowWidth(d) * F32) }),
    };
}

// Defined in split.js, because blockBytes() charges for it.
export { recurrentStateBytes, replayLayerBytes, qsaStateBytes };

// The QSA indexer's per-session state for one indexed_attention layer: the
// raw per-position indexer keys and the per-block pooled keys, f16 pairs in
// u32 words (kernels.js, QSA). Position-addressed like KV — a rewind just
// overwrites from the rewind point and stale higher rows are never read — so
// unlike the recurrent state it needs no clearing and no replay slots. It is
// per-session all the same: adoption copies it from a snapshot.
export function makeQsaState(device, d, N_max) {
    const ix = d.indexer;
    const nB = Math.ceil(N_max / ix.ratio);
    // qsa_select ranks blocks inside one workgroup's fixed-size sort.
    if (nB > QSA_BLOCKS_MAX)
        throw new Error(`QSA: ${N_max} positions is ${nB} blocks; the select kernel `
            + `ranks at most ${QSA_BLOCKS_MAX} (${QSA_BLOCKS_MAX * ix.ratio} positions)`);
    return {
        rawK:   makeStorage(device, N_max * (ix.headDim / 2) * 4),
        pooled: makeStorage(device, nB * (ix.headDim / 2) * 4),
    };
}

// One linear_attention layer's replay data for a speculating session. A
// verify job of n <= cols tokens records:
//   S, hist{Q,K,V}   the recurrent state and conv rings before the job
//   lin{Q,K,V,A,B}   the job's per-token projections (pre-conv q/k/v, a, b)
// A rejection keeping k < n tokens puts the state back and re-runs the same
// kernels over the first k rows (restoreSpec), so the restored state has the
// bits a k-token job would have left.
export function makeReplayLayer(device, d, cols = SPEC_COLS, ple = false) {
    const { nV, Dk, Dv, K4, keyDim, valueDim } = d.linear;
    const Kh = K4 - 1;
    return {
        cols,
        S:     makeStorage(device, nV * Dk * Dv * F32),
        histQ: makeStorage(device, Kh * keyDim * F32),
        histK: makeStorage(device, Kh * keyDim * F32),
        histV: makeStorage(device, Kh * valueDim * F32),
        linQ:  makeStorage(device, cols * keyDim * F32),
        linK:  makeStorage(device, cols * keyDim * F32),
        linV:  makeStorage(device, cols * valueDim * F32),
        linA:  makeStorage(device, cols * nV * F32),
        linB:  makeStorage(device, cols * nV * F32),
        ...(ple && d.ple && {
            pleRing: makeStorage(device,
                (d.ple.conv_kernel - 1) * d.ple.dilation * rowWidth(d) * F32),
            pleGn:   makeStorage(device, cols * rowWidth(d) * F32),
        }),
    };
}

// KV cache: one [n_kv, N_max] buffer of int8 rows per layer for K and one for
// V (the row format is kernels.js's store_kv).
// On a hybrid checkpoint, a linear_attention layer has a recurrent-state entry
// instead (K[i]=V[i]=null there, and recurrent[i]=null at every full_attention
// layer). `n_layer` defaults to the whole model. A peer holding part of the
// stack passes its own layer count: block() indexes the cache with the same
// local index it uses for w.layers.
//
// `layerLo` is the global index of local layer 0. Caches are allocated before
// any block's weights are loaded, so layer kinds come from `d.layer_types` by
// global index, not from the weights' `.kind`.
export function makeCache(device, d, N_max, n_layer = d.n_layer, layerLo = 0) {
    const bytes = kvRowBytes(d) * N_max;
    const K = [], V = [], recurrent = [], qsa = [];
    let total = 0;
    for (let i = 0; i < n_layer; i++) {
        const kind = d.layer_types?.[layerLo + i] ?? 'full_attention';
        if (kind === 'linear_attention') {
            const ple = d.ple?.layer === layerLo + i;
            K.push(null);
            V.push(null);
            recurrent.push(makeRecurrentState(device, d, ple));
            qsa.push(null);
            total += recurrentStateBytes(d) + (ple ? pleRingBytes(d) : 0);
        } else {
            K.push(makeStorage(device, bytes));
            V.push(makeStorage(device, bytes));
            recurrent.push(null);
            // An indexed_attention layer keeps KV like full_attention — the
            // indexer only masks what attention reads — plus its own
            // per-session indexer state.
            if (kind === 'indexed_attention') {
                qsa.push(makeQsaState(device, d, N_max));
                total += qsaStateBytes(d, N_max);
            } else {
                qsa.push(null);
            }
            // makeStorage allocates at least 16 bytes, which a one-token
            // cache of small heads can be under.
            total += Math.max(bytes, 16) * 2;
        }
    }
    return { N_max, K, V, recurrent, qsa, bytes: total };
}

// Zero every recurrent GPU buffer (`S`, `hist{Q,K,V}`, `pleRing`) in a
// linear_attention cache. Unlike KV caches, DeltaNet recurrent states ignore
// `T_past` and accumulate across passes, so starting a new chat or rebuilding
// after a rewind must clear them explicitly.
export function clearRecurrent(device, cache) {
    if (!device || !cache?.recurrent) return;
    let enc = null;
    for (const rc of cache.recurrent) {
        if (!rc) continue;
        for (const buf of Object.values(rc)) {
            if (typeof buf?.destroy === 'function') {
                enc ??= device.createCommandEncoder({ label: 'clear-recurrent' });
                enc.clearBuffer(buf);
            }
        }
    }
    if (enc) device.queue.submit([enc.finish()]);
}

// --- Paged KV ---
//
// makeCache() reserves a contiguous `[n_kv, N_max]` run of rows per layer per
// session. The pool allocates by tokens in use: one buffer per layer, divided
// into fixed-size pages, plus a per-session table mapping logical position to
// physical page. Smaller pages waste less at the tail of each session and cost
// more `pages` reads in attn_av_gqa.
//
// Only full_attention layers are paged. A linear_attention layer's recurrent
// state has no token axis, so it is a fixed cost per session and is stored on
// the session frame.
//
// A page's bytes are a pure function of the tokens that produced it (store_kv
// in kernels.js: a row's bits depend only on that row's input). So the pool
// also keeps a content index, `key -> page`, letting a later session be handed
// a page instead of computing it again (docs/model.md, Shared prefixes).
//
// A page holds one content, so at most one key can name it. `byPage` is that
// map the other way round, and the two move together through putIndex() and
// dropIndex(): every site that changes a page's bytes drops its entry, so the
// index holds only entries that are true. There is no generation number and
// no staleness check, because nothing stale is ever in there.
//
// The index holds no reference to a page: it costs host RAM only and can never
// compete with a live chat for one. `refs` counts the frames holding a page,
// and `free` lists the pages at zero — so a page a session released keeps its
// content, and stays reusable, until something else actually needs it. That is
// what lets a chat evicted for being idle get its own pages back on a rebuild
// instead of re-feeding its whole context.
//
// `free` is a queue, not a stack. A stack would hand out the most recently
// freed page first, which is exactly the hot shared prefix a chat just let go
// of, and the index would be destroyed as fast as it was filled. Taking the
// oldest instead gives the content index an approximate LRU for nothing.

// `nPages` pages of `pageTokens` each, per full_attention layer in [layerLo,
// layerLo + n_layer). `free` is a queue of free physical page indices (see the
// note above on why a queue).
export function makePagePool(device, d, { pageTokens, nPages, n_layer = d.n_layer,
                                          layerLo = 0 } = {}) {
    const perPage = kvRowBytes(d) * pageTokens;
    const K = [], V = [];
    let bytes = 0;
    for (let i = 0; i < n_layer; i++) {
        const kind = d.layer_types?.[layerLo + i] ?? 'full_attention';
        if (kind === 'linear_attention') { K.push(null); V.push(null); continue; }
        K.push(makeStorage(device, perPage * nPages));
        V.push(makeStorage(device, perPage * nPages));
        bytes += perPage * nPages * 2;
    }
    const free = [];
    for (let i = 0; i < nPages; i++) free.push(i);        // takes lowest index first
    return {
        pageTokens, nPages, K, V, free, bytes,
        // Frames holding each page. A page is on `free` exactly while this is
        // 0, which is the whole invariant: nothing else records where a page is.
        refs: new Uint16Array(nPages),
        // The content index, both ways round (see the note above). Bounded by
        // nPages, since only one key can name a page.
        index: new Map(),
        byPage: new Array(nPages).fill(null),
    };
}

// Forget what a page held. Called wherever its bytes change: when a frame takes
// it, when a job rewrites rows already in it, and when a claim grows and the
// page gains a layer it holds nothing for.
export function dropIndex(pool, phys) {
    const key = pool.byPage[phys];
    if (key === null) return false;
    pool.index.delete(key);
    pool.byPage[phys] = null;
    return true;
}

// Record what a page holds, replacing whatever it held before.
export function putIndex(pool, key, phys) {
    dropIndex(pool, phys);
    const old = pool.index.get(key);
    if (old !== undefined) pool.byPage[old] = null;      // the same content moved
    pool.index.set(key, phys);
    pool.byPage[phys] = key;
}

// One session's view of the pool. It has the fields of a makeCache() result
// (`K`/`V`/`recurrent`/`N_max`) plus `pages` and `pageTokens`. `K`/`V` are the
// pool's shared buffers, and `pages` limits a session to the pages it owns.
//
// Frames are preallocated and reused, so an arriving job causes no GPU
// allocation.
export function makeSessionFrame(device, d, pool, maxPages, n_layer = d.n_layer,
                                 layerLo = 0) {
    const recurrent = [], qsa = [];
    const N_max = maxPages * pool.pageTokens;
    let bytes = 0;
    for (let i = 0; i < n_layer; i++) {
        const kind = d.layer_types?.[layerLo + i] ?? 'full_attention';
        if (kind === 'linear_attention') {
            const ple = d.ple?.layer === layerLo + i;
            recurrent.push(makeRecurrentState(device, d, ple));
            qsa.push(null);
            bytes += recurrentStateBytes(d) + (ple ? pleRingBytes(d) : 0);
        } else if (kind === 'indexed_attention') {
            // The indexer state has a token axis but is per-session (KV
            // stays in the shared pool; see makeQsaState).
            recurrent.push(null);
            qsa.push(makeQsaState(device, d, N_max));
            bytes += qsaStateBytes(d, N_max);
        } else {
            recurrent.push(null);
            qsa.push(null);
        }
    }
    return {
        N_max,
        pageTokens: pool.pageTokens,
        K: pool.K,
        V: pool.V,
        recurrent,
        qsa,
        // The table the kernels bind: logical page -> physical page. Sized for
        // the largest context a session can reach. One entry is written each
        // time a page is taken.
        pages: uploadU32(device, new Uint32Array(maxPages)),
        // Physical pages this frame holds, in logical order. The JS copy of
        // the table, used to return the pages.
        owned: [],
        maxPages,
        // Bytes this frame allocates itself: the recurrent state and the page
        // table. The pages belong to the pool.
        bytes: bytes + Math.max(maxPages * 4, 16),
    };
}

// Ensure this frame owns enough pages for `tokens` logical positions, taking
// more from the pool as needed. Returns false when the pool is empty; the
// caller then evicts or refuses.
//
// Table entries are written with queue.writeBuffer as pages are taken, so they
// are applied before any later dispatch reads them.
//
// Taking a page forgets what it held: this session is about to overwrite it.
// Returning false can leave pages already taken, as it always could — that
// costs index entries and a job, never a wrong answer.
export function ensurePages(device, pool, frame, tokens) {
    const need = Math.ceil(tokens / pool.pageTokens);
    if (need > frame.maxPages) return false;
    while (frame.owned.length < need) {
        const phys = pool.free.shift();
        if (phys === undefined) return false;
        const logical = frame.owned.length;
        frame.owned.push(phys);
        pool.refs[phys]++;
        dropIndex(pool, phys);
        device.queue.writeBuffer(frame.pages, logical * 4, new Uint32Array([phys]));
    }
    return true;
}

// Append a page this frame did not fill as its next logical page, so a chunk
// whose rows another session already computed costs no pass at all.
//
// ensurePages' mid-frame sibling: that one takes whatever the pool offers and
// forgets what it held, this one takes a named page and keeps its content and
// its index entry, because that content is the whole point. Both frames hold
// it afterwards, which is what `refs` is for.
export function takePage(device, pool, frame, phys) {
    if (frame.owned.length >= frame.maxPages) return false;
    if (!Number.isInteger(phys) || phys < 0 || phys >= pool.nPages) return false;
    const logical = frame.owned.length;
    refPages(pool, [phys]);
    frame.owned.push(phys);
    device.queue.writeBuffer(frame.pages, logical * 4, new Uint32Array([phys]));
    return true;
}

// The physical page behind this frame's logical page `j`, or undefined, so a
// caller can name a page without knowing how the table is laid out.
export function pageAt(frame, j) {
    return frame.owned[j];
}

// Point a fresh frame's first `pages.length` logical pages at pages another
// session already filled, so this session reads rows it did not compute.
// ensurePages() then appends from there as usual.
//
// Nothing is copied and no index entry moves: the bytes are what they were, and
// both frames now hold the page. A page nobody held comes off `free`, which is
// what keeps `refs > 0` and "not on `free`" the same statement.
//
// All or nothing, unlike ensurePages: a frame left holding half a prefix would
// be admitted with a cache that does not match the `past` it was admitted at.
// Checked before anything is held, so a refusal leaves the pool untouched.
export function adoptPages(device, pool, frame, pages) {
    if (frame.owned.length || pages.length > frame.maxPages) return false;
    for (const phys of pages) {
        if (!Number.isInteger(phys) || phys < 0 || phys >= pool.nPages) return false;
    }
    refPages(pool, pages);
    frame.owned.push(...pages);
    device.queue.writeBuffer(frame.pages, 0, new Uint32Array(pages));
    return true;
}

// Hold pages without a frame, and let them go again. A probe answers from the
// content index and the pages it named must still hold those bytes when the
// prompt's first job arrives, so the probe takes a lease on them: `refs > 0`
// keeps them off `free`, which is what stops #pagesFor reclaiming them and
// ensurePages handing them out. Adopting then bumps `refs` once more and the
// lease is dropped, leaving the frame as the only holder.
export function refPages(pool, pages) {
    for (const phys of pages) {
        if (pool.refs[phys]++ === 0) {
            const at = pool.free.indexOf(phys);
            if (at >= 0) pool.free.splice(at, 1);
        }
    }
}

export function unrefPages(pool, pages) {
    for (const phys of pages) {
        if (pool.refs[phys] > 0 && --pool.refs[phys] === 0) pool.free.push(phys);
    }
}

// Let go of every page this frame holds. The table is not cleared: entries are
// only read for positions the session has written, and the next session to use
// the frame overwrites each entry before reading it.
//
// A page another frame still holds stays held. A page nobody holds goes to the
// back of `free` with its bytes and its index entry untouched, so the next
// session with that prefix can have it back rather than recompute it.
export function freePages(pool, frame) {
    const n = frame.owned.length;
    while (frame.owned.length) {
        const phys = frame.owned.pop();
        if (pool.refs[phys] > 0 && --pool.refs[phys] === 0) pool.free.push(phys);
    }
    return n;
}

const newStorage = makeStorage, newReadback = makeReadback;

// The bytes makeScratch() would allocate, computed by running it on a stub
// device that allocates nothing, so the two always agree.
export const scratchBytes = (d, T_max, N_max) =>
    d.ds ? dsScratchBytes(d, T_max, N_max)
         : makeScratch({ createBuffer: () => ({}) }, d, T_max, N_max).bytes;

// The most bytes of attention scores one dispatch writes. fullBlock runs
// attention over the job's rows in chunks of attnRows(), so the scores buffer
// does not grow with T_max times the context window.
const SCORES_BYTES = 32 * 2 ** 20;
export const attnRows = (d, T_max, N_max) =>
    Math.max(1, Math.min(T_max, Math.floor(SCORES_BYTES / (d.n_heads * N_max * F32))));

// Intermediate buffers, sized for the widest step (T_max rows). Data is packed
// at the current T, not T_max, so every kernel takes the live T_new/T_act.
// T_max only sets the allocation size.
export function makeScratch(device, d, T_max, N_max) {
    const rows = attnRows(d, T_max, N_max);
    const H = d.hidden, D = d.head_dim, nH = d.n_heads;
    const kvDim = d.n_kv_heads * D;
    // n_heads*head_dim. Equal to H except on hybrid full-attention layers, so
    // every merged-heads buffer is sized from this, not H.
    const qDim = nH * D;
    // Summed as each buffer is allocated, so `bytes` matches the allocations.
    let bytes = 0;
    const size = (n) => { bytes += Math.max(n, 16); return n; };
    const makeStorage = (dev, n) => newStorage(dev, size(n));
    const makeReadback = (dev, n) => newReadback(dev, size(n));
    // The residual stream's row: H, or the hc streams laid end to end.
    const RW = rowWidth(d);
    const s = {
        x:       makeStorage(device, T_max * RW * F32),         // residual stream [T, rowWidth]
        h:       makeStorage(device, T_max * H * F32),          // normed (hc: mixed) input [T, H]
        q:       makeStorage(device, T_max * qDim * F32),       // [T, n_heads*D]
        k:       makeStorage(device, T_max * kvDim * F32),      // [T, n_kv*D]
        v:       makeStorage(device, T_max * kvDim * F32),      // [T, n_kv*D]
        qh:      makeStorage(device, nH * T_max * D * F32),     // [n_heads, T, D]
        scores:  makeStorage(device, nH * rows * N_max * F32),  // [n_heads, rows, T_act]
        ctx:     makeStorage(device, nH * T_max * D * F32),     // [n_heads, T, D]
        merged:  makeStorage(device, T_max * qDim * F32),       // [T, qDim]
        // Scratch for attn_gate/q_norm/k_norm, used only by blocks that have
        // those tensors. Separate from q/k/merged so no kernel reads and
        // writes the same buffer.
        gateRaw: makeStorage(device, T_max * qDim * F32),
        gated:   makeStorage(device, T_max * qDim * F32),
        qNormed: makeStorage(device, T_max * qDim * F32),
        kNormed: makeStorage(device, T_max * kvDim * F32),
        attn:    makeStorage(device, T_max * H * F32),
        // Wide enough for the dense MLP and, on a MoE checkpoint, the shared
        // expert, which reuses these buffers at its own width.
        gate:    makeStorage(device, T_max * ffnW(d) * F32),
        up:      makeStorage(device, T_max * ffnW(d) * F32),
        act:     makeStorage(device, T_max * ffnW(d) * F32),
        down:    makeStorage(device, T_max * H * F32),
        logits:  makeStorage(device, T_max * d.vocab * F32),    // [T, vocab]

        // Token ids for the embedding gather, written each step. A new buffer
        // per token would leak and would miss the bind-group cache, which keys
        // on buffer identity.
        ids:    makeStorage(device, T_max * F32),

        // One mappable buffer for each step's readback: one logits row or T
        // rows of the residual stream, whichever is larger.
        readback: makeReadback(device, Math.max(d.vocab, T_max * RW) * F32),
    };

    // Hyper-connection scratch: the normed streams, the lowrank gate
    // sandwich, the inject logits, a single-stream accumulator for the MoE
    // combine (whose kernels add in place), and a staging buffer for the
    // head's sampled rows (stage.js gathers them before the final collapse).
    if (d.hc) {
        const C = d.hc.count, R = d.hc.lowrank;
        Object.assign(s, {
            xn:       makeStorage(device, T_max * RW * F32),
            hcLow:    makeStorage(device, T_max * R * F32),
            hcGate:   makeStorage(device, T_max * RW * F32),
            hcInj:    makeStorage(device, T_max * C * F32),
            blockOut: makeStorage(device, T_max * H * F32),
            hcHead:   makeStorage(device, Math.max(SPEC_COLS, GEMV_ROWS_MAX) * RW * F32),
        });
    }

    // MoE scratch, shared by every MoE layer: the router's logits, the top-K
    // selection and weights, and every routed expert's intermediate rows.
    // moeSel holds u32s; makeStorage sizes in bytes either way.
    if (d.moe) {
        const m = d.moe;
        Object.assign(s, {
            moeLogits: makeStorage(device, T_max * m.nExpS * F32),
            moeSel:    makeStorage(device, T_max * m.K * F32),
            moeW:      makeStorage(device, T_max * m.K * F32),
            moeH:      makeStorage(device, T_max * m.K * m.inter * F32),
        });
    }

    // QSA indexer scratch, shared by every indexed_attention layer: the
    // fused projection's output, the roped queries, the per-(row, block)
    // scores and the per-row selection lists (kernels.js, QSA).
    if (d.indexer) {
        const ix = d.indexer;
        // The scores row stride. qsaIndex uses this, not a cache's N_max: a
        // frame's capacity is rounded up to whole pages, and a stride wider
        // than the allocation would write past it.
        const bCap = Math.ceil(N_max / ix.ratio);
        Object.assign(s, {
            qsaBcap:   bCap,
            qsaProj:   makeStorage(device, T_max * (ix.nHeads + 1) * ix.headDim * F32),
            qsaQ:      makeStorage(device, T_max * ix.nHeads * ix.headDim * F32),
            qsaScores: makeStorage(device, T_max * bCap * F32),
            qsaSel:    makeStorage(device, T_max * (ix.budget + ix.ratio) * 4),
        });
    }

    // PLE scratch: the injected rows (uploaded from the job by stage.js) and
    // the gate/conv chain's intermediates (pleInject below).
    if (d.ple) {
        const pd = d.ple.embed_dim;
        Object.assign(s, {
            pleRows: makeStorage(device, T_max * pd * F32),
            pleK:    makeStorage(device, T_max * RW * F32),
            pleKn:   makeStorage(device, T_max * RW * F32),
            pleV:    makeStorage(device, T_max * H * F32),
            pleQn:   makeStorage(device, T_max * RW * F32),
            pleG:    makeStorage(device, T_max * RW * F32),
            pleGn:   makeStorage(device, T_max * RW * F32),
            pleConv: makeStorage(device, T_max * RW * F32),
        });
    }

    // Gated DeltaNet scratch, shared by every linear_attention layer.
    // Allocated only when `d.linear` is set.
    if (d.linear) {
        const { keyDim, valueDim, nV, Dk, Dv } = d.linear;
        Object.assign(s, {
            linQ: makeStorage(device, T_max * keyDim * F32),
            linK: makeStorage(device, T_max * keyDim * F32),
            linV: makeStorage(device, T_max * valueDim * F32),
            linZ: makeStorage(device, T_max * valueDim * F32),
            linA: makeStorage(device, T_max * nV * F32),
            linB: makeStorage(device, T_max * nV * F32),
            convQ: makeStorage(device, T_max * keyDim * F32),
            convK: makeStorage(device, T_max * keyDim * F32),
            convV: makeStorage(device, T_max * valueDim * F32),
            qL2: makeStorage(device, T_max * nV * Dk * F32),
            kL2: makeStorage(device, T_max * nV * Dk * F32),
            coreOut: makeStorage(device, T_max * nV * Dv * F32),
            gatedNorm: makeStorage(device, T_max * nV * Dv * F32),
            gatedFinal: makeStorage(device, T_max * nV * Dv * F32),
            linAttnOut: makeStorage(device, T_max * H * F32),
        });
    }

    s.attnRows = rows;
    s.bytes = bytes;
    return s;
}

// The widest row the gate/up/act scratch must hold: the dense MLP's, or the
// shared expert's on a MoE checkpoint whose shared expert is wider.
const ffnW = (d) => Math.max(d.ffn ?? 0, d.moe?.sharedInter ?? 0);

// --- Forward pass ---

// One hyper-connection site's entry: norm the streams of `src` (s.x, or the
// head's staged rows), run the lowrank gate sandwich, mix into the block's
// single-stream input s.h, and — with an inject matrix — leave the inject
// logits in s.hcInj for hcWrite after the block. The hc replacement for a
// block's entry rmsnorm (there are no per-block norm tensors on an hc
// checkpoint); `inject` null is the pre-head collapse.
function hcSite(device, pass, d, s, T, norm, down, up, inject, src = s.x) {
    const H = d.hidden, C = d.hc.count, W = H * C, R = d.hc.lowrank;
    hcNorm(device, pass, src, norm, s.xn, T, H, C, d.rms_eps);
    matmulNobias(device, pass, s.xn, down, s.hcLow, T, W, R);
    siluScale(device, pass, s.hcLow, T * R, 1 / C);
    matmulNobias(device, pass, s.hcLow, up, s.hcGate, T, R, W);
    hcMix(device, pass, s.hcGate, s.xn, s.h, T, H, C);
    if (inject) matmulNobias(device, pass, s.xn, inject, s.hcInj, T, W, C);
}

// A block's write-back of `out` [T, H] into the residual stream: the plain
// residual add, or under hyper-connections the gated write into every stream
// (reading the inject logits the site's hcSite left in s.hcInj).
function residualAdd(device, pass, d, s, out, T) {
    if (d.hc) hcWrite(device, pass, s.x, out, s.hcInj, T, d.hidden, d.hc.count);
    else addInplace(device, pass, s.x, out, T * d.hidden);
}

// A block site's entry: the per-block RMSNorm into s.h, or the
// hyper-connection site that replaces it. `site` is 'attn' or 'mlp'.
function siteEntry(device, pass, d, L, s, T, site, norm) {
    if (!d.hc) {
        rmsnorm(device, pass, s.x, norm, s.h, T, d.hidden, d.rms_eps);
        return;
    }
    hcSite(device, pass, d, s, T, L[`hc_${site}_norm`], L[`hc_${site}_down`],
           L[`hc_${site}_up`], L[`hc_${site}_inject`]);
}

// The FFN half of a block, for both attention kinds: the dense SwiGLU, or the
// routed mixture-of-experts on a layer that carries a router.
function ffnBlock(device, pass, d, L, s, T_new) {
    if (L.router) {
        moeFfnRoute(device, pass, d, L, s, T_new);
        moeFfnExperts(device, pass, d, L, s, T_new);
        return;
    }
    const H = d.hidden;
    siteEntry(device, pass, d, L, s, T_new, 'mlp', L.post_attention_layernorm);

    matmulNobias(device, pass, s.h, L.gate_proj, s.gate, T_new, H, d.ffn);
    matmulNobias(device, pass, s.h, L.up_proj,   s.up,   T_new, H, d.ffn);
    siluMul(device, pass, s.gate, s.up, s.act, T_new * d.ffn);
    matmulNobias(device, pass, s.act, L.down_proj, s.down, T_new, d.ffn, H);
    residualAdd(device, pass, d, s, s.down, T_new);
}

// The routing half of a MoE FFN: the post-attention norm, the router matmul
// and the top-K pick. Exported separately from the experts half so a Runner
// offloading a layer's experts can end its pass here, read the selection
// back, and resume with moeFfnExperts on pool buffers and remapped slot ids.
//
// The router's output is [T, nExpS]: nExp expert logits, plus one trailing
// shared-gate column when the checkpoint gates its shared expert (the
// converter appends that row to the router, so one matmul produces both).
export function moeFfnRoute(device, pass, d, L, s, T_new) {
    const H = d.hidden, m = d.moe;
    siteEntry(device, pass, d, L, s, T_new, 'mlp', L.post_attention_layernorm);
    matmulNobias(device, pass, s.h, L.router, s.moeLogits, T_new, H, m.nExpS);
    moeRoute(device, pass, s.moeLogits, s.moeSel, s.moeW, T_new, m.nExp, m.K, m.nExpS, m.normTopk);
}

// The experts half: the routed experts' SwiGLU and weighted combine into s.x,
// then the shared expert — a dense SwiGLU over the same normed input, scaled
// by its sigmoid gate (a column of the router's logits) when the checkpoint
// has one. `experts`/`sel` default to the resident tables and the routed
// expert ids; an offloading Runner passes a pool's buffers and slot ids,
// which run the identical arithmetic (see kernels.js, MoE FFN).
export function moeFfnExperts(device, pass, d, L, s, T_new,
                              experts = L.experts, sel = s.moeSel) {
    const H = d.hidden, m = d.moe;
    // The combine kernels add in place. Without hc that target is the
    // residual stream itself; under hc it is a zeroed single-stream
    // accumulator that hcWrite then writes into every stream. The write-back
    // happens here, not in ffnBlock, so the offload cut's resume path
    // (stage.js: moeFfnExperts + blockRound) stays complete.
    const out = d.hc ? s.blockOut : s.x;
    if (d.hc) zeroF32(device, pass, s.blockOut, T_new * H);
    moeGus(device, pass, s.h, experts.gate, experts.up, sel, s.moeH, T_new, m.K, H, m.inter);
    moeDnc(device, pass, s.moeH, experts.down, sel, s.moeW, out, T_new, m.K, m.inter, H);
    if (L.shared_gate_proj) {
        matmulNobias(device, pass, s.h, L.shared_gate_proj, s.gate, T_new, H, m.sharedInter);
        matmulNobias(device, pass, s.h, L.shared_up_proj,   s.up,   T_new, H, m.sharedInter);
        siluMul(device, pass, s.gate, s.up, s.act, T_new * m.sharedInter);
        matmulNobias(device, pass, s.act, L.shared_down_proj, s.down, T_new, m.sharedInter, H);
        if (m.sharedGate) {
            sigmoidScaleAdd(device, pass, s.moeLogits, s.down, out, T_new, H, m.nExpS, m.nExp);
        } else {
            addInplace(device, pass, out, s.down, T_new * H);
        }
    }
    if (d.hc) hcWrite(device, pass, s.x, s.blockOut, s.hcInj, T_new, H, d.hc.count);
}

// One session's attention for T_new rows of q/k/v (rows from 0): store K/V
// in its cache at T_past, then attend over everything up to T_past + T_new.
// Writes the merged heads to `out`. `s` gives qh, scores, ctx and attnRows.
//
// `sel` is QSA's per-row selection list (an indexed_attention layer past its
// budget, from qsaIndex below): the same kernels run their gather variants
// over each row's list instead of the whole window.
//
// `kBias` is a k_proj bias (Qwen2). `k` comes in without it: the cache holds
// the content alone, and the bias's share of each score is added exactly
// (kernels.js k_bias_scores says why).
function attend(device, pass, d, layer, cache, s, q, k, v, out, T_new, T_past,
                sel = null, kBias = null) {
    if (kBias && sel) {
        throw new Error('attend: k_bias is not supported with QSA sparse selection (sel)');
    }
    const D = d.head_dim, nH = d.n_heads, nKV = d.n_kv_heads;
    const stride = sel ? d.indexer.budget + d.indexer.ratio : 0;
    const T_act = sel ? stride - 1 : T_past + T_new;
    const K = cache.K[layer], V = cache.V[layer];
    // A contiguous cache is the one-page case: `pageTokens` is its whole
    // window and `pages` is null (see scatter_kv in kernels.js).
    const P = cache.pageTokens ?? cache.N_max;
    const pages = cache.pages ?? null;

    // Q is reshaped head-major. K/V are quantized into the cache at T_past,
    // K rotated first. V is not rotated.
    const ropeOf = { theta: d.rope_theta, scaling: d.rope_scaling, rotDim: d.rot_dim ?? D };
    reshapeHeads(device, pass, q, s.qh, T_new, nH, D);
    storeKV(device, pass, k, K, T_new, T_past, P, nKV, D, ropeOf, pages);
    storeKV(device, pass, v, V, T_new, T_past, P, nKV, D, null, pages);

    // RoPE on Q after projection, before the scores. Q is dense: one page of
    // T_new rows starting at 0.
    rope(device, pass, s.qh, nH, T_new, D, T_past, T_new, 0, d.rope_theta, d.rope_scaling, d.rot_dim);

    // Attention in chunks of s.attnRows query rows, so the scores buffer is
    // bounded. Each output element is computed the same way in any chunking.
    // In the gather case the softmax's T_past slot carries r0, the chunk's
    // first row in the list buffer.
    for (let r0 = 0; r0 < T_new; r0 += s.attnRows) {
        const R = Math.min(s.attnRows, T_new - r0);
        qkScoresGQA(device, pass, s.qh, K, s.scores, R, T_act, P, D, nH, d.group, pages,
                    r0, T_new, sel, stride);
        if (kBias) kBiasScores(device, pass, s.qh, kBias, s.scores, R, T_act, D, nH, d.group, ropeOf, r0, T_new);
        causalSoftmax(device, pass, s.scores, R, T_act, sel ? r0 : T_past + r0, nH,
                      sel, stride);
        attnAVGQA(device, pass, s.scores, V, s.ctx, R, T_act, P, D, nH, d.group, pages,
                  r0, T_new, sel, stride);
    }

    mergeHeads(device, pass, s.ctx, out, T_new, nH, D);
}

// The QSA indexer for one segment of an indexed_attention layer: write the
// rows' raw keys into the session's state, (re)pool the blocks this segment
// completes, and — once the window exceeds what the budget would select
// anyway — score the visible blocks and write the per-row selection lists.
// Returns the list buffer for attend(), or null for the dense path, which is
// bit-identical by construction (the lists would name every visible row; the
// gather-over-full-list == dense test in kernels.test.js pins it).
//
// The projection (s.qsaProj) is computed for the whole batch before the
// segment loop; `rowOff` is this segment's first row in it.
function qsaIndex(device, pass, d, L, layer, cache, s, T_new, T_past, rowOff) {
    const ix = d.indexer;
    const st = cache.qsa[layer];
    const end = T_past + T_new;

    // Raw keys and roped queries for this segment's rows, then the blocks
    // whose last member falls inside it — a chunk ending mid-block leaves
    // that block to the pass that completes it.
    const rotDim = d.rot_dim ?? d.head_dim;
    qsaPrep(device, pass, s.qsaProj, L.indexer_q_norm, s.qsaQ, st.rawK,
            T_new, T_past, ix.nHeads, ix.headDim, rotDim, d.rms_eps,
            d.rope_theta, d.rope_scaling, rowOff);
    const b0 = Math.floor(T_past / ix.ratio);
    qsaPool(device, pass, st.rawK, L.indexer_k_norm, st.pooled,
            b0, Math.floor(end / ix.ratio) - b0, ix.headDim, ix.ratio,
            rotDim, d.rms_eps, d.rope_theta, d.rope_scaling);

    // While every row's visible complete blocks fit the budget, selection
    // would name everything: stay dense (a qsaSparse gate).
    if (end <= ix.budget + ix.ratio - 1) return null;

    qsaScore(device, pass, s.qsaQ, st.pooled, s.qsaScores, T_new, T_past,
             ix.nHeads, ix.headDim, ix.ratio, Math.floor(end / ix.ratio), s.qsaBcap, rowOff);
    qsaSelect(device, pass, s.qsaScores, s.qsaSel, T_new, T_past, ix.ratio,
              ix.blockTopk, s.qsaBcap, ix.budget + ix.ratio);
    return s.qsaSel;
}

// One pre-norm transformer block: attention with GQA and a KV cache, then
// SwiGLU. Updates s.x in place (both residual adds) and extends the cache by
// T_new rows.
//
// Also runs Qwen3.8-27B's hybrid full-attention layers, when the loaded block
// has the extra tensors (see loader.js's fullAttnBlockShapes): an attn_gate
// sigmoid gate on the merged attention output before o_proj, q_norm/k_norm on
// Q/K after projection, and partial rotary via d.rot_dim. o_proj's input width
// is qDim (n_heads*head_dim), which is larger than H on those layers.
export function fullBlock(device, pass, d, w, layer, cache, s, T_new, T_past) {
    const segs = [{ cache, T_past, n: T_new, rowOff: 0 }];
    fullBlockSegs(device, pass, d, w, layer, segs, s, null);
    ffnBlock(device, pass, d, w.layers[layer], s, T_new);
}

// fullBlock over a batch (see blockSegs). Attention reads each session's own
// KV, so it runs per segment.
function fullBlockSegs(device, pass, d, w, layer, segs, s, g) {
    const H = d.hidden, D = d.head_dim, nH = d.n_heads, nKV = d.n_kv_heads;
    const kvDim = nKV * D, qDim = nH * D;
    const T_new = rowsOf(segs);
    const L = w.layers[layer];

    // --- attention ---
    siteEntry(device, pass, d, L, s, T_new, 'attn', L.input_layernorm);

    matmulNobias(device, pass, s.h, L.q_proj, s.q, T_new, H, qDim);
    matmulNobias(device, pass, s.h, L.k_proj, s.k, T_new, H, kvDim);
    matmulNobias(device, pass, s.h, L.v_proj, s.v, T_new, H, kvDim);
    if (L.attn_gate) matmulNobias(device, pass, s.h, L.attn_gate, s.gateRaw, T_new, H, qDim);
    // Qwen2's projections have a bias (manifest attn_bias); it belongs to the
    // projection, so it is added before QK-norm, RoPE and the KV store.
    // k's is not added here: attend() keeps it out of the int8 cache.
    if (L.q_bias) {
        addBias(device, pass, s.q, L.q_bias, T_new, qDim);
        addBias(device, pass, s.v, L.v_bias, T_new, kvDim);
    }

    // q_norm/k_norm normalize over head_dim only. [T,heads,D] has the same
    // layout as [T*heads,D], so this is the rmsnorm kernel with T*heads rows.
    // The output goes to separate buffers, so no kernel reads and writes the
    // same buffer.
    let qBuf = s.q, kBuf = s.k;
    if (L.q_norm) { rmsnorm(device, pass, s.q, L.q_norm, s.qNormed, T_new * nH,  D, d.rms_eps); qBuf = s.qNormed; }
    if (L.k_norm) { rmsnorm(device, pass, s.k, L.k_norm, s.kNormed, T_new * nKV, D, d.rms_eps); kBuf = s.kNormed; }

    // The QSA indexer's projection, for every segment's rows at once; the
    // per-segment chain runs inside the loop at its own row offset, since
    // each session has its own rawK/pooled state.
    const ixD = d.indexer ? (d.indexer.nHeads + 1) * d.indexer.headDim : 0;
    if (L.indexer_qk_proj)
        matmulNobias(device, pass, s.h, L.indexer_qk_proj, s.qsaProj, T_new, H, ixD);

    if (segs.length === 1) {
        const sel = L.indexer_qk_proj
            ? qsaIndex(device, pass, d, L, layer, segs[0].cache, s, T_new, segs[0].T_past, 0)
            : null;
        attend(device, pass, d, layer, segs[0].cache, s, qBuf, kBuf, s.v, s.merged,
               T_new, segs[0].T_past, sel, L.k_bias ?? null);
    } else {
        for (const { cache, T_past, n, rowOff } of segs) {
            copyF32(device, pass, qBuf, g.q, n * qDim, rowOff * qDim, 0);
            copyF32(device, pass, kBuf, g.k, n * kvDim, rowOff * kvDim, 0);
            copyF32(device, pass, s.v, g.v, n * kvDim, rowOff * kvDim, 0);
            const sel = L.indexer_qk_proj
                ? qsaIndex(device, pass, d, L, layer, cache, s, n, T_past, rowOff)
                : null;
            attend(device, pass, d, layer, cache, g, g.q, g.k, g.v, g.merged, n, T_past, sel, L.k_bias ?? null);
            copyF32(device, pass, g.merged, s.merged, n * qDim, 0, rowOff * qDim);
        }
    }
    let attnIn = s.merged;
    if (L.attn_gate) { sigmoidMul(device, pass, s.gateRaw, s.merged, s.gated, T_new * qDim); attnIn = s.gated; }

    matmulNobias(device, pass, attnIn, L.o_proj, s.attn, T_new, qDim, H);
    residualAdd(device, pass, d, s, s.attn, T_new);
}

// One Gated DeltaNet (linear_attention) block, Qwen3.8-27B's other layer kind.
//
// Takes no T_past: the recurrent state (`rc.S`) and the causal conv's history
// (`rc.hist{Q,K,V}`) hold the effect of all earlier jobs.
// The recurrence and conv-ring update for `T` rows of projections, shared by
// the forward pass and a speculative restore so both run the same kernels in
// the same order. Writes the core output to s.coreOut.
function linearCore(device, pass, d, L, rc, s, lin, T) {
    const { nK, nV, Dk, Dv, K4, keyDim, valueDim, group } = d.linear;

    // Rows before this job come from the history ring, so T_past is 0 here.
    causalConv1d(device, pass, lin.q, L.conv1d_q, s.convQ, T, keyDim,   K4, 0, rc.histQ);
    causalConv1d(device, pass, lin.k, L.conv1d_k, s.convK, T, keyDim,   K4, 0, rc.histK);
    causalConv1d(device, pass, lin.v, L.conv1d_v, s.convV, T, valueDim, K4, 0, rc.histV);

    // `group` applies Gated DeltaNet's repeat_interleave (query/key have fewer
    // heads than value/gate) in the same pass.
    l2NormalizeHeads(device, pass, s.convQ, s.qL2, T, nK, Dk, group);
    l2NormalizeHeads(device, pass, s.convK, s.kL2, T, nK, Dk, group);

    // One dispatch runs the recurrence through all T tokens on the persistent
    // state `rc.S`, keeping each head's state in registers for the whole chunk
    // (see gated_delta_net_step in kernels.js). Decode is the T = 1 case.
    gatedDeltaNetStep(device, pass, s.qL2, s.kL2, s.convV, lin.a, lin.b, L.gate_params,
        rc.S, s.coreOut, 0, nV, Dk, Dv, T);

    // Advance the ring with the raw (pre-conv) projections. This must come
    // after causalConv1d above, which reads the ring's previous contents.
    updateConvHistory(device, pass, rc.histQ, lin.q, T, keyDim,   K4);
    updateConvHistory(device, pass, rc.histK, lin.k, T, keyDim,   K4);
    updateConvHistory(device, pass, rc.histV, lin.v, T, valueDim, K4);
}

// Put a session's recurrent state back to before its last verify job, then
// re-run that job's first `keep` rows from the replay data. `sc` is the
// scratch linearCore runs in.
function restoreSpec(device, pass, d, L, rc, rp, keep, sc) {
    copyF32(device, pass, rp.S, rc.S, rc.S.size / F32);
    copyF32(device, pass, rp.histQ, rc.histQ, rc.histQ.size / F32);
    copyF32(device, pass, rp.histK, rc.histK, rc.histK.size / F32);
    copyF32(device, pass, rp.histV, rc.histV, rc.histV.size / F32);
    if (keep > 0) linearCore(device, pass, d, L, rc, sc, replayLin(rp), keep);
}

// Record the state a verify job starts from, for a later restoreSpec.
function snapSpec(device, pass, rc, rp) {
    copyF32(device, pass, rc.S, rp.S, rc.S.size / F32);
    copyF32(device, pass, rc.histQ, rp.histQ, rc.histQ.size / F32);
    copyF32(device, pass, rc.histK, rp.histK, rc.histK.size / F32);
    copyF32(device, pass, rc.histV, rp.histV, rc.histV.size / F32);
}

const replayLin = (rp) => ({ q: rp.linQ, k: rp.linK, v: rp.linV, a: rp.linA, b: rp.linB });

// One Gated DeltaNet block over a batch (see blockSegs). Each segment's `spec` (optional)
// is its session's speculative state at this Runner:
//   replay[layer]  its replay data (makeReplayLayer), or none
//   keep           not null: the last verify job left too many tokens; put
//                  the state back and re-run its first `keep` rows (0: none)
//   snap           this job is a verify: record what a later `keep` needs
// The recurrence reads each session's own state, so it runs per segment.
function linearBlockSegs(device, pass, d, w, layer, segs, s, g) {
    const H = d.hidden;
    const { nV, Dv, keyDim, valueDim } = d.linear;
    const L = w.layers[layer];
    const T_new = rowsOf(segs);
    const one = segs.length === 1;

    // A lone verify job's projections go straight into the replay buffers,
    // which then serve as its inputs too. In a batch they are copied there.
    let lin = { q: s.linQ, k: s.linK, v: s.linV, a: s.linA, b: s.linB };
    if (one) {
        const { cache, spec } = segs[0];
        const rc = cache.recurrent[layer];
        const rp = spec?.replay?.[layer] ?? null;
        if (rp && spec.keep != null) restoreSpec(device, pass, d, L, rc, rp, spec.keep, s);
        if (rp && spec.snap) { snapSpec(device, pass, rc, rp); lin = replayLin(rp); }
    }

    siteEntry(device, pass, d, L, s, T_new, 'attn', L.input_layernorm);

    matmulNobias(device, pass, s.h, L.in_proj_q, lin.q, T_new, H, keyDim);
    matmulNobias(device, pass, s.h, L.in_proj_k, lin.k, T_new, H, keyDim);
    matmulNobias(device, pass, s.h, L.in_proj_v, lin.v, T_new, H, valueDim);
    matmulNobias(device, pass, s.h, L.in_proj_z, s.linZ, T_new, H, valueDim);
    matmulNobias(device, pass, s.h, L.in_proj_b, lin.b, T_new, H, nV);
    matmulNobias(device, pass, s.h, L.in_proj_a, lin.a, T_new, H, nV);

    if (one) {
        linearCore(device, pass, d, L, segs[0].cache.recurrent[layer], s, lin, T_new);
    } else {
        for (const { cache, n, rowOff, spec } of segs) {
            const rc = cache.recurrent[layer];
            const rp = spec?.replay?.[layer] ?? null;
            // The restore reads the replay buffers, so it runs before this
            // job's rows are copied into them.
            if (rp && spec.keep != null) restoreSpec(device, pass, d, L, rc, rp, spec.keep, g);
            const snap = rp && spec.snap;
            if (snap) snapSpec(device, pass, rc, rp);
            const dst = snap ? replayLin(rp) : { q: g.linQ, k: g.linK, v: g.linV, a: g.linA, b: g.linB };
            copyF32(device, pass, lin.q, dst.q, n * keyDim, rowOff * keyDim, 0);
            copyF32(device, pass, lin.k, dst.k, n * keyDim, rowOff * keyDim, 0);
            copyF32(device, pass, lin.v, dst.v, n * valueDim, rowOff * valueDim, 0);
            copyF32(device, pass, lin.a, dst.a, n * nV, rowOff * nV, 0);
            copyF32(device, pass, lin.b, dst.b, n * nV, rowOff * nV, 0);
            linearCore(device, pass, d, L, rc, g, dst, n);
            copyF32(device, pass, g.coreOut, s.coreOut, n * nV * Dv, 0, rowOff * nV * Dv);
        }
    }

    rmsnorm(device, pass, s.coreOut, L.gated_norm, s.gatedNorm, T_new * nV, Dv, d.rms_eps);
    // The gated norm's gate: norm(x) * act(z). SiLU in every family but
    // qwen4_exp, whose config chooses (output_gate_type), and whose published
    // checkpoint chose sigmoid. The manifest's gated_norm_act says which.
    if (d.gatedNormAct === 'sigmoid') sigmoidMul(device, pass, s.linZ, s.gatedNorm, s.gatedFinal, T_new * nV * Dv);
    else siluMul(device, pass, s.linZ, s.gatedNorm, s.gatedFinal, T_new * nV * Dv);
    matmulNobias(device, pass, s.gatedFinal, L.out_proj, s.linAttnOut, T_new, valueDim, H);
    residualAdd(device, pass, d, s, s.linAttnOut, T_new);
}

// --- The MTP draft head (Qwen3.8 multi-token prediction) ---
//
// The head drafts the token after next from the trunk's last hidden state h
// (before the final norm) and the embedding e of the next token:
//
//     x      = fc_e · enorm(e) + fc_h · hnorm(h)
//     x      = one full-attention layer (x)            its own KV, per session
//     logits = head_draft · mtp_norm(x)                 the first draftVocab rows
//
// `m` is loader.js loadMtp()'s weights, `mc` the session's cache view for the
// layer (its K/V pool buffers and the frame's page table), `ms` its scratch
// (makeMtpScratch). Row r pairs hIn[r] (the hidden state of position past + r
// - 1) with ids[r] (the token at past + r) and writes the KV row at past + r.
// The layer's output is left in ms.x.
export function mtpBlock(device, pass, d, m, mc, ms, hIn, ids, T, past) {
    const H = d.hidden;
    gatherEmbedNoPos(device, pass, ids, m.embed_draft, ms.mtpEmb, T, H);
    rmsnorm(device, pass, ms.mtpEmb, m.enorm, ms.mtpEn, T, H, d.rms_eps);
    rmsnorm(device, pass, hIn, m.hnorm, ms.mtpHn, T, H, d.rms_eps);
    matmulNobias(device, pass, ms.mtpEn, m.fc_e, ms.x, T, H, H);
    matmulNobias(device, pass, ms.mtpHn, m.fc_h, ms.mtpFc, T, H, H);
    addInplace(device, pass, ms.x, ms.mtpFc, T * H);
    fullBlock(device, pass, d, { layers: [m] }, 0, mc, ms, T, past);
}

// The draft for each of T rows of ms.x: mtp_norm, the draft head, argmax. The
// ids are written as f32 into `ids` from `idOff`.
export function mtpDraft(device, pass, d, m, ms, ids, T, idOff) {
    const H = d.hidden, V = m.draftVocab;
    rmsnorm(device, pass, ms.x, m.mtp_norm, ms.h, T, H, d.rms_eps);
    matmulNobias(device, pass, ms.h, m.head_draft, ms.logits, T, H, V);
    argmaxRows(device, pass, ms.logits, ids, T, V, idOff);
}

// Chain K drafts after token `ids[0]` at position `pos`, from `h`, the trunk's
// hidden state at pos - 1 ([1, H]). Step k feeds the previous step's output
// and draft back in. The drafts land in ids[1..K]; the layer's KV rows
// pos..pos+K-1 are speculative and are rewritten by the next job's fill.
export function mtpChain(device, pass, d, m, mc, ms, h, ids, pos, K) {
    const H = d.hidden;
    copyF32(device, pass, h, ms.mtpH, H);
    for (let k = 0; k < K; k++) {
        copyF32(device, pass, ids, ms.mtpId, 1, k, 0);
        mtpBlock(device, pass, d, m, mc, ms, ms.mtpH, ms.mtpId, 1, pos + k);
        mtpDraft(device, pass, d, m, ms, ids, 1, k + 1);
        if (k + 1 < K) copyF32(device, pass, ms.x, ms.mtpH, H);
    }
}

// The MTP head's scratch: a block's (for `fullBlock`), with the logits sized
// for the draft vocabulary, plus its own inputs.
export function makeMtpScratch(device, d, draftVocab, T_max, N_max) {
    const s = makeScratch(device, { ...d, linear: undefined, vocab: draftVocab }, T_max, N_max);
    const H = d.hidden;
    const extra = {
        mtpEmb: T_max * H, mtpEn: T_max * H, mtpHn: T_max * H, mtpFc: T_max * H,
        mtpIn: T_max * H, mtpH: H, mtpId: 4, mtpIds: T_max + 8,
    };
    for (const [name, n] of Object.entries(extra)) {
        s[name] = makeStorage(device, n * F32);
        s.bytes += Math.max(n * F32, 16);
    }
    return s;
}

// Dispatches on the block's `kind`, set by loader.js's loadBlock()
// (randomWeights() sets 'full_attention').
// `spec` is the session's speculative state, read by linear_attention blocks
// only: a full-attention block's KV is overwritten by position, so a rejected
// row needs no undo.
//
// The residual stream leaves every block rounded to f16 values (round_f16 in
// kernels.js). Peers hand rows on as f16 (net.js), and are only ever cut
// between blocks, so with the rounding in the same places on every peer a
// reply is the same however the model is split.
export function block(device, pass, d, w, layer, cache, s, T_new, T_past, spec = null) {
    blockSegs(device, pass, d, w, layer, [{ cache, T_past, n: T_new, rowOff: 0, spec }], s, null);
}

// One block over a batch: several sessions' rows in one pass. Segment i is
// one session's `n` rows at row `rowOff` of the scratch `s`, with its
// `cache`, `T_past` and `spec`. Segments are packed in order from row 0.
//
// Row-wise work (norms, projections, the MLP) runs once over every row. Work
// that reads a session's own state (attention, the recurrence) runs per
// segment in `g` (makeSegScratch): its rows are copied in at row 0, the
// one-session kernels run, and the output is copied back. With up to
// GEMV_ROWS_MAX rows the projections use the rows kernel, which gives each
// row the bits of a one-row call, so every row is the one its session gets
// alone. One segment runs exactly block()'s dispatches and needs no `g`.
export function blockSegs(device, pass, d, w, layer, segs, s, g) {
    blockAttnSegs(device, pass, d, w, layer, segs, s, g);
    ffnBlock(device, pass, d, w.layers[layer], s, rowsOf(segs));
    blockRound(device, pass, d, s, rowsOf(segs));
}

// The attention half of one block over a batch — everything before the FFN.
// Split out so a Runner offloading a MoE layer's experts can record this and
// moeFfnRoute, end its pass to read the selection back, and resume with
// moeFfnExperts and blockRound: this module stays the only place that knows a
// block's dispatch order.
export function blockAttnSegs(device, pass, d, w, layer, segs, s, g) {
    const L = w.layers[layer];
    if (L.ple_key) pleInject(device, pass, d, L, layer, segs, s, g);
    const kind = L.kind ?? 'full_attention';
    if (kind === 'linear_attention') linearBlockSegs(device, pass, d, w, layer, segs, s, g);
    else fullBlockSegs(device, pass, d, w, layer, segs, s, g);
}

// The PLE layer's injection, before its attention site: the rows stage.js
// uploaded to s.pleRows (one n-gram embedding per token, from the job) are
// projected to a per-stream key and a shared value; each stream's gate is the
// key–residual dot (ple_gate); and the gated value re-enters the residual
// stream twice — directly, and through a dilated depthwise causal conv over
// its grouped-normed values, whose (K-1)*dilation-row ring is per-session
// recurrent state beside the layer's GDN rings (makeRecurrentState). Both
// adds are row-pure; only the conv reads a session's own state, so it runs
// per segment, as the recurrence does.
// Put the PLE layer's dilated-conv ring back to before its last verify job,
// then replay the first `keep` rows of gated-normed values from the replay slot.
function restorePleSpec(device, pass, d, rc, rp, keep) {
    copyF32(device, pass, rp.pleRing, rc.pleRing, rc.pleRing.size / F32);
    if (keep > 0) {
        updateConvHistory(device, pass, rc.pleRing, rp.pleGn, keep, rowWidth(d),
                          d.ple.conv_kernel, d.ple.dilation);
    }
}

// Record the PLE dilated-conv ring and this verify job's gated-normed rows for
// a later restorePleSpec.
function snapPleSpec(device, pass, rc, rp, gnSrc, n, rowOff, W) {
    copyF32(device, pass, rc.pleRing, rp.pleRing, rc.pleRing.size / F32);
    copyF32(device, pass, gnSrc, rp.pleGn, n * W, rowOff * W, 0);
}

function pleInject(device, pass, d, L, layer, segs, s, g) {
    const H = d.hidden, W = rowWidth(d), C = W / H;
    const { conv_kernel: K, dilation: dil, embed_dim: pd } = d.ple;
    const T = rowsOf(segs);

    matmulNobias(device, pass, s.pleRows, L.ple_key, s.pleK, T, pd, W);
    hcNorm(device, pass, s.pleK, L.ple_norm_key, s.pleKn, T, H, C, d.rms_eps);
    matmulNobias(device, pass, s.pleRows, L.ple_value, s.pleV, T, pd, H);
    hcNorm(device, pass, s.x, L.ple_norm_query, s.pleQn, T, H, C, d.rms_eps);
    pleGate(device, pass, s.pleKn, s.pleQn, s.pleV, s.pleG, T, H, C);
    hcNorm(device, pass, s.pleG, L.ple_norm_conv, s.pleGn, T, H, C, d.rms_eps);

    if (segs.length === 1) {
        const { cache, spec } = segs[0];
        const rc = cache.recurrent[layer];
        const rp = spec?.replay?.[layer] ?? null;
        if (rp && (spec.keep != null || spec.snap) && !rp.pleRing) {
            throw new Error(`PLE replay layer ${layer} missing pleRing/pleGn buffers`);
        }
        if (rp && spec.keep != null) restorePleSpec(device, pass, d, rc, rp, spec.keep);
        if (rp && spec.snap) snapPleSpec(device, pass, rc, rp, s.pleGn, T, 0, W);
        causalConv1d(device, pass, s.pleGn, L.ple_conv, s.pleConv, T, W, K, 0, rc.pleRing, dil);
        updateConvHistory(device, pass, rc.pleRing, s.pleGn, T, W, K, dil);
    } else {
        for (const { cache, n, rowOff, spec } of segs) {
            const rc = cache.recurrent[layer];
            const rp = spec?.replay?.[layer] ?? null;
            if (rp && (spec.keep != null || spec.snap) && !rp.pleRing) {
                throw new Error(`PLE replay layer ${layer} missing pleRing/pleGn buffers`);
            }
            if (rp && spec.keep != null) restorePleSpec(device, pass, d, rc, rp, spec.keep);
            if (rp && spec.snap) snapPleSpec(device, pass, rc, rp, s.pleGn, n, rowOff, W);
            copyF32(device, pass, s.pleGn, g.pleGn, n * W, rowOff * W, 0);
            causalConv1d(device, pass, g.pleGn, L.ple_conv, g.pleConv, n, W, K, 0, rc.pleRing, dil);
            updateConvHistory(device, pass, rc.pleRing, g.pleGn, n, W, K, dil);
            copyF32(device, pass, g.pleConv, s.pleConv, n * W, 0, rowOff * W);
        }
    }
    addInplace(device, pass, s.x, s.pleG, T * W);
    addInplace(device, pass, s.x, s.pleConv, T * W);
}

// The f16 rounding every block exits through (see block()). Under
// hyper-connections the boundary row is every stream, rounded in one call —
// hc_write has already run, so the f16 contract covers the whole row.
export function blockRound(device, pass, d, s, T) {
    roundF16(device, pass, s.x, T * rowWidth(d));
}

// The embedding into the residual stream: the gathered rows, replicated into
// the hc streams when the checkpoint has them, rounded as block() leaves its
// output. The embedding end of every pass (stage.js, forward()).
export function embedExpand(device, pass, d, w, s, ids, T) {
    if (d.hc) {
        gatherEmbedNoPos(device, pass, ids, w.wte, s.h, T, d.hidden);
        hcExpand(device, pass, s.h, s.x, T, d.hidden, d.hc.count);
    } else {
        gatherEmbedNoPos(device, pass, ids, w.wte, s.x, T, d.hidden);
    }
    roundF16(device, pass, s.x, T * rowWidth(d));
}

// The pre-head collapse of `rows` rows of `src` into s.h: the final RMSNorm,
// or on an hc checkpoint the top-level hyper-connection mixer (the same site
// shape with no inject), which replaces it — there is no model.norm there.
export function endNorm(device, pass, d, w, s, src, rows) {
    if (!d.hc) {
        rmsnorm(device, pass, src, w.norm, s.h, rows, d.hidden, d.rms_eps);
        return;
    }
    hcSite(device, pass, d, s, rows, w.mixer_norm, w.mixer_down, w.mixer_up, null, src);
}

const rowsOf = (segs) => segs.reduce((n, seg) => n + seg.n, 0);

// The bytes makeSegScratch() would allocate, without allocating.
export const segScratchBytes = (d, rows) =>
    d.ds ? 0 : makeSegScratch({ createBuffer: () => ({}) }, d, rows, {}).bytes;

// The per-segment scratch blockSegs() needs, for segments of up to `rows`
// rows. The attention scores are shared with `s`, since segments run one
// after another.
export function makeSegScratch(device, d, rows, s) {
    const D = d.head_dim, nH = d.n_heads;
    const kvDim = d.n_kv_heads * D, qDim = nH * D;
    let bytes = 0;
    const buf = (n) => { bytes += Math.max(n * F32, 16); return makeStorage(device, n * F32); };
    const g = {
        q: buf(rows * qDim), k: buf(rows * kvDim), v: buf(rows * kvDim),
        qh: buf(nH * rows * D), ctx: buf(nH * rows * D), merged: buf(rows * qDim),
        scores: s.scores, attnRows: s.attnRows,
    };
    if (d.linear) {
        const { keyDim, valueDim, nV, Dk, Dv } = d.linear;
        Object.assign(g, {
            linQ: buf(rows * keyDim), linK: buf(rows * keyDim), linV: buf(rows * valueDim),
            linA: buf(rows * nV), linB: buf(rows * nV),
            convQ: buf(rows * keyDim), convK: buf(rows * keyDim), convV: buf(rows * valueDim),
            qL2: buf(rows * nV * Dk), kL2: buf(rows * nV * Dk), coreOut: buf(rows * nV * Dv),
        });
    }
    if (d.ple) {
        const W = rowWidth(d);
        Object.assign(g, { pleGn: buf(rows * W), pleConv: buf(rows * W) });
    }
    g.bytes = bytes;
    return g;
}

// Records the whole stack on `pass`, an open compute pass. `ids` is an f32
// buffer of T_new token ids (gather_embed_nopos casts them). Returns the
// logits buffer, [T_new, vocab].
//
// T_past = 0 with T_new = prompt length is a prefill. T_past = n with
// T_new = 1 is a decode step. The caller advances T_past by T_new afterwards.
export function forward(device, pass, d, w, cache, s, ids, T_new, T_past) {
    embedExpand(device, pass, d, w, s, ids, T_new);

    for (let layer = 0; layer < d.n_layer; layer++) {
        block(device, pass, d, w, layer, cache, s, T_new, T_past);
    }

    endNorm(device, pass, d, w, s, s.x, T_new);
    // LM head: [vocab, hidden] read as [N, K]. Usually the embedding table
    // (tied). A checkpoint with a separate lm_head.weight has it in w.lm_head,
    // which takes precedence.
    matmulNobias(device, pass, s.h, w.lm_head ?? w.wte, s.logits, T_new, d.hidden, d.vocab);

    return s.logits;
}

// --- Placeholder weights ---

// Random full-attention weights with real shapes, for the smoke check. Names
// match the HF state dict, as the loader's do.
//
// Projections are small uniform values and norm weights are 1.0, which keeps
// the residual stream finite so the smoke check's finiteness test is
// meaningful.
export function randomWeights(device, d, seed = 1234) {
    let st = seed >>> 0;
    const rand = () => { st = (Math.imul(st, 1664525) + 1013904223) >>> 0; return st / 4294967296; };
    const mat = (rows, cols, scale = 0.05) => {
        const a = new Float32Array(rows * cols);
        for (let i = 0; i < a.length; i++) a[i] = (rand() * 2 - 1) * scale;
        return uploadF32(device, a);
    };
    const ones = (n) => uploadF32(device, new Float32Array(n).fill(1));

    const H = d.hidden, D = d.head_dim;
    const kvDim = d.n_kv_heads * D;

    return {
        // Weight layout is [out, in] everywhere, as exported.
        wte:  mat(d.vocab, H, 0.02),   // model.embed_tokens.weight, tied to lm_head
        norm: ones(H),                 // model.norm.weight
        layers: Array.from({ length: d.n_layer }, () => ({
            input_layernorm:          ones(H),
            q_proj:                   mat(d.n_heads * D, H),
            k_proj:                   mat(kvDim, H),
            v_proj:                   mat(kvDim, H),
            o_proj:                   mat(H, d.n_heads * D),
            post_attention_layernorm: ones(H),
            gate_proj:                mat(d.ffn, H),
            up_proj:                  mat(d.ffn, H),
            down_proj:                mat(H, d.ffn),
            kind: 'full_attention',
        })),
    };
}

// Parameter count and stored byte size of a full-attention config, without
// allocating anything.
export function weightBudget(d) {
    const H = d.hidden, D = d.head_dim, kvDim = d.n_kv_heads * D, qDim = d.n_heads * D;
    const perLayer = 2 * H                       // the two RMSNorm weights
        + 2 * qDim * H + 2 * kvDim * H           // q, k, v, o
        + 3 * d.ffn * H;                         // gate, up, down
    // The embedding table counts twice when the LM head is not tied to it.
    const embeddings = d.vocab * H * (d.tied_lm_head === false ? 2 : 1);
    const params = embeddings + H + d.n_layer * perLayer;
    // `d.bytes` is the stored size per weight, from loader.js: 4 for f32, 2
    // for f16, 1.0625 for q8 (an int8 plus its share of one scale per 64).
    return { params, bytes: params * (d.bytes ?? F32) };
}
