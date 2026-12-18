// DeepSeek V4.1's forward pass (docs/deepseek-v41.md), built from
// kernels-dsv41.js and the shared kernels. The reference is
// tools/dsv41_ref.py; web/dev/verify-dsv41.js holds this to its oracle.
//
// The residual stream is 4 hyper-connection streams, [T, 4, D]. Every
// sub-block starts with hc_pre (the collapse by the PREVIOUS sub-block's pre
// coefficients, RMSNorm, and this sub-block's mixes) and ends with hc_post.
// The mix rows ([T, 24]: pre, post, comb) of the last FFN therefore cross
// into the next layer with the stream (M5 carries them across a mesh hop).
//
// Per session (makeDsCache):
//   win[L]    the window ring of layer L: its last W keys at slot pos % ring
//   comp[o]   the compressed KV of each owner layer o (kv_source_layers), one
//             row per `ratio` tokens; the layers after o read o's store
//   idxK[o]   the owner's indexer keys, one per compressed row
//   pend[o]   ratio-2 owners: the raw kv / gate rows of an unfinished group,
//             carried into the next pass (pendN rows)
//   ck[o]     with `spec` (a rollback depth W): ratio > 1 owners' raw kv / gate
//             rows of the last W + ratio positions, at slot pos % rows. The
//             rollback checkpoints: dsSeek rebuilds pend from them.
//
// Rollback (stage.js #dsSeek). A job may start below the session's frontier
// (a rejected verify, a cancelled pipelined frame) by at most W rows. What a
// rejected row wrote must be either rewritten before it is read or put back:
//   win       slot pos % ring, read by positions pos .. pos + window - 1 only.
//             The ring has max(T_max, W) slots past the window, so the rows a
//             restart reads (the window before it) were not overwritten by
//             the W rejected ones, and the restart rewrites theirs before any
//             later position reads them.
//   comp/idxK row j is first read at position (j + 1) * ratio - 1, the
//             position that writes it (index_scores' visibility), so a row a
//             rejected position formed is rewritten before it is read.
//   pend      NOT position-addressed: the carry after the frontier's pass.
//             dsSeek(start) sets pendN = start % ratio and copies the raw rows
//             of positions [start - pendN, start) back from ck.
//   pendN     a function of the position: start % ratio.
// Per pass only (scratch): the indexer's scores and top-k, the candidate
// mask, main_hidden. So pend is the only state a seek restores.
// Per pass (makeDsScratch): the index top-k of the last index source and the
// candidate mask of the candidate source, which the following layers reuse.
// A mesh hop carries both, and the owners' new rows, in its side payload
// (dsv41-side.js), so a peer may start at any block.

import {
    F32, makeStorage, makeStorageF16, makeReadback, uploadF32, matmulNobias, gatherEmbedNoPos, rmsnorm, copyF32, hcExpand,
} from './kernels.js';
import {
    dsCaps, hcPre, hcPost, ropePairs, ropePairsTable, compPool, engramGate, storeRows, groupedGemv,
    indexScores, blockMax, keepBits, topkRadix, sparseAttn, sparseAttnPartBytes, moeRouteSqsp,
    moeGusFp4, moeDncFp4, swigluClamp, scaleInplace, streamMean, dsparkMarkov, dsparkPartWords, dsparkConf,
} from './kernels-dsv41.js';

// --- dims ---

// The manifest's dsv41 section as the pass reads it. Attached to the dims
// object as `d.ds` by loader.js dimsFromManifest.
export function dsDims(manifest) {
    const m = manifest.dsv41;
    if (!m) return undefined;
    const n = manifest.n_layer;
    const owners = m.kv_source_layers, sources = m.index_source_layers;
    const last = (list, L) => list.filter((x) => x <= L).at(-1) ?? -1;
    return {
        qLora: m.q_lora_rank, oLora: m.o_lora_rank, oGroups: m.o_groups, window: m.window,
        ratios: m.compress_ratios, compTheta: m.compress_rope_theta, yarn: m.yarn,
        owners, sources, ownerOf: Array.from({ length: n }, (_, L) => (m.compress_ratios[L] ? last(owners, L) : -1)),
        sourceOf: Array.from({ length: n }, (_, L) => (m.compress_ratios[L] ? last(sources, L) : -1)),
        index: { nh: m.index.n_heads, dim: m.index.head_dim, topk: m.index.topk },
        cand: { source: m.candidate.source, topk: m.candidate.topk_blocks, bs: m.candidate.block_size },
        hc: { iters: m.hc.sinkhorn_iters, eps: m.hc.eps },
        routeScale: m.router.route_scale, swigluLimit: m.swiglu_limit,
        engram: manifest.engram ? {
            layers: manifest.engram.layers,
            cols: (manifest.engram.max_ngram - 1) * manifest.engram.n_heads,
            width: manifest.engram.head_dim,
        } : null,
    };
}

// What block L's file holds (dsv41.js describeDsv41's names and shapes).
export function dsBlockShapes(d, L) {
    const ds = d.ds, D = d.hidden, H = d.n_heads, HD = d.head_dim, m = d.moe;
    const s = {
        attn_norm: [D], ffn_norm: [D],
        hc_attn_fn: [24, 4 * D], hc_attn_base: [24], hc_attn_scale: [3],
        hc_ffn_fn: [24, 4 * D], hc_ffn_base: [24], hc_ffn_scale: [3],
        wq_a: [ds.qLora, D], q_norm: [ds.qLora], wq_b: [H * HD, ds.qLora],
        wkv: [HD, D], kv_norm: [HD],
        wo_a: [ds.oGroups * ds.oLora, (H * HD) / ds.oGroups], wo_b: [D, ds.oGroups * ds.oLora], attn_sink: [H],
        router: [m.nExp, D], router_bias: [m.nExp],
        shared_gate: [m.sharedInter, D], shared_up: [m.sharedInter, D], shared_down: [D, m.sharedInter],
    };
    if (ds.owners.includes(L)) {
        s.comp_wkv = [HD, D];
        if (ds.ratios[L] > 1) s.comp_wgate = [HD, D];
        s.comp_norm = [HD];
        s.idx_wk = [ds.index.dim, HD];
        s.idx_k_norm = [ds.index.dim];
    }
    if (ds.sources.includes(L)) {
        s.idx_wq_b = [ds.index.nh * ds.index.dim, ds.qLora];
        s.idx_weights = [ds.index.nh, D];
    }
    if (ds.engram?.layers.includes(L)) {
        s.engram_wkv = [5 * D, ds.engram.cols * ds.engram.width];
        s.engram_q = [4, D];
        s.engram_k = [4, D];
    }
    return s;
}

// --- state ---

// Window slots: W keys before a chunk's first query, plus the chunk itself.
export const dsRing = (d, T_max) => d.ds.window + T_max;

// Ensure compressed-KV and indexer stores exist for every owner held directly
// or referenced by a held consumer layer, and drop any no longer needed.
function syncDsOwners(device, d, c) {
    const ds = d.ds, HD = d.head_dim, elem = c.f16 ? 2 : F32;
    const allocStore = (rows, width) => {
        const sz = Math.max(16, rows * width * elem);
        c.bytes += sz;
        return c.f16 ? makeStorageF16(device, rows * width) : makeStorage(device, sz);
    };
    const allocF32 = (n) => {
        const sz = Math.max(16, n * F32);
        c.bytes += sz;
        return makeStorage(device, sz);
    };
    const wanted = new Set();
    for (const L of c.held) {
        if (ds.owners.includes(L)) wanted.add(L);
        if (ds.ownerOf[L] >= 0) wanted.add(ds.ownerOf[L]);
    }
    for (const o of wanted) {
        if (c.comp[o]) continue;
        const cap = Math.ceil(c.N_max / ds.ratios[o]);
        c.cap[o] = cap;
        c.comp[o] = allocStore(cap, HD);
        c.idxK[o] = allocStore(cap, ds.index.dim);
        if (ds.ratios[o] > 1) {
            c.pend[o] = { kv: allocF32(ds.ratios[o] * HD), g: allocF32(ds.ratios[o] * HD) };
            c.pendN[o] = 0;
            if (c.spec > 0) {
                const rows = c.spec + ds.ratios[o];
                c.ck[o] = { rows, kv: allocF32(rows * HD), g: allocF32(rows * HD) };
            }
        }
    }
    for (const key of Object.keys(c.comp)) {
        const o = Number(key);
        if (wanted.has(o)) continue;
        const cap = c.cap[o];
        c.comp[o].destroy();
        c.idxK[o].destroy();
        c.bytes -= Math.max(16, cap * HD * elem) + Math.max(16, cap * ds.index.dim * elem);
        delete c.comp[o];
        delete c.idxK[o];
        delete c.cap[o];
        if (c.pend[o]) {
            c.pend[o].kv.destroy();
            c.pend[o].g.destroy();
            c.bytes -= 2 * Math.max(16, ds.ratios[o] * HD * F32);
            delete c.pend[o];
            delete c.pendN[o];
        }
        if (c.ck[o]) {
            c.ck[o].kv.destroy();
            c.ck[o].g.destroy();
            c.bytes -= 2 * Math.max(16, c.ck[o].rows * HD * F32);
            delete c.ck[o];
        }
    }
}

export function dsAllocLayer(device, d, c, L) {
    if (c.held.has(L)) return;
    const HD = d.head_dim, elem = c.f16 ? 2 : F32;
    const sz = Math.max(16, c.ring * HD * elem);
    c.held.add(L);
    c.win[L] = c.f16 ? makeStorageF16(device, c.ring * HD) : makeStorage(device, sz);
    c.bytes += sz;
    syncDsOwners(device, d, c);
}

export function dsFreeLayer(device, d, c, L) {
    if (!c.held.has(L)) return;
    const HD = d.head_dim, elem = c.f16 ? 2 : F32;
    c.held.delete(L);
    c.win[L]?.destroy();
    delete c.win[L];
    c.bytes -= Math.max(16, c.ring * HD * elem);
    syncDsOwners(device, d, c);
}

export function dsDestroyCache(c) {
    if (!c) return;
    for (const b of Object.values(c.win ?? {})) b?.destroy?.();
    for (const b of Object.values(c.comp ?? {})) b?.destroy?.();
    for (const b of Object.values(c.idxK ?? {})) b?.destroy?.();
    for (const p of Object.values(c.pend ?? {})) { p?.kv?.destroy?.(); p?.g?.destroy?.(); }
    for (const p of Object.values(c.ck ?? {})) { p?.kv?.destroy?.(); p?.g?.destroy?.(); }
    c.win = {}; c.comp = {}; c.idxK = {}; c.pend = {}; c.pendN = {}; c.cap = {}; c.ck = {};
    c.held?.clear?.();
    c.bytes = 0;
}

// One session's KV for layers [lo, hi): window rings, and the compressed and
// indexer stores of the owners in range (or referenced by consumers in range).
// f16 stores where the device has shader-f16, unless `f32` (the oracle check
// runs exact). `spec`: the rollback depth W (0: no rollback; see the header).
// `ringSlack` overrides the ring's slots past the window (a test's mutation).
export function makeDsCache(device, d, N_max, T_max, { lo = 0, hi = d.n_layer, f32 = false, spec = 0, ringSlack } = {}) {
    const f16 = !f32 && dsCaps(device).f16;
    const ring = d.ds.window + (ringSlack ?? Math.max(T_max, spec));
    const c = { N_max, ring, spec, win: {}, comp: {}, idxK: {}, pend: {}, pendN: {}, cap: {}, ck: {},
                held: new Set(), f16, bytes: 0 };
    for (let L = lo; L < hi; L++) dsAllocLayer(device, d, c, L);
    return c;
}

// Per-pass buffers for T_max rows over N_max positions.
export function makeDsScratch(device, d, T_max, N_max) {
    const ds = d.ds, D = d.hidden, H = d.n_heads, HD = d.head_dim, m = d.moe;
    const maxR = Math.max(...ds.ratios.filter(Boolean), 1);
    const minR = Math.min(...ds.ratios.filter(Boolean), 1);
    const nComp = Math.ceil(N_max / minR);                   // most compressed rows a store holds
    const nB = Math.ceil(nComp / ds.cand.bs);
    const ix = ds.index;
    const keepWordsMax = Math.ceil(nB / 32);
    // An outgoing side (dsv41-side.js): owner rows, mask rows, top-k rows.
    const sideWordsMax = ds.owners.length * T_max * (HD + ix.dim) + T_max * (keepWordsMax + ix.topk);
    let bytes = 0;
    const alloc = (byteLen) => { const sz = Math.max(16, byteLen); bytes += sz; return makeStorage(device, sz); };
    const buf = (n) => alloc(n * F32);
    const rb = (byteLen) => { const sz = Math.max(16, byteLen); bytes += sz; return makeReadback(device, sz); };
    const s = {
        T_max, nComp, nB,
        ids: buf(T_max), emb: buf(T_max * D), x: buf(T_max * 4 * D), h: buf(T_max * D),
        mixA: buf(T_max * 24), mixF: buf(T_max * 24), mixIn: buf(T_max * 24),
        xHead: buf(4 * D), mixHead: buf(24),
        qa: buf(T_max * ds.qLora), qr: buf(T_max * ds.qLora), q: buf(T_max * H * HD),
        kvRaw: buf(T_max * HD), kv: buf(T_max * HD), o: buf(T_max * H * HD),
        oa: buf(T_max * ds.oGroups * ds.oLora), attn: buf(T_max * D),
        cKV: buf((T_max + maxR) * HD), cG: buf((T_max + maxR) * HD),
        lat: buf((T_max + maxR) * HD), latN: buf((T_max + maxR) * HD),
        ik: buf((T_max + maxR) * ix.dim), ikN: buf((T_max + maxR) * ix.dim),
        iq: buf(T_max * ix.nh * ix.dim), iw: buf(T_max * ix.nh),
        scores: buf(T_max * nComp), topk: buf(T_max * ix.topk),
        bmax: buf(T_max * nB), bidx: buf(T_max * ds.cand.topk), keep: buf(T_max * Math.ceil(nB / 32)),
        part: alloc(sparseAttnPartBytes(Math.min(T_max, 2), H, HD, ds.window, ix.topk)),
        logitsR: buf(T_max * m.nExp), sel: buf(T_max * m.K), selw: buf(T_max * m.K),
        sg: buf(T_max * m.sharedInter), su: buf(T_max * m.sharedInter), sa: buf(T_max * m.sharedInter),
        y: buf(T_max * D), moeH: buf(T_max * m.K * m.inter),
        engKV: buf(T_max * 5 * D),
        engRows: ds.engram ? ds.engram.layers.map(() => buf(T_max * ds.engram.cols * ds.engram.width)) : [],
        logits: buf(T_max * d.vocab),
        readback: rb(Math.max(d.vocab, T_max * (4 * D + 24) + sideWordsMax) * F32),
    };
    s.moeSel = s.sel;
    // The first sub-block's "previous" pre: stream 0 alone.
    const init = new Float32Array(T_max * 24);
    for (let t = 0; t < T_max; t++) init[t * 24] = 1;
    bytes += Math.max(16, init.byteLength);
    s.mixInit = uploadF32(device, init);
    s.bytes = bytes;
    return s;
}

export const dsScratchBytes = (d, T_max, N_max) =>
    makeDsScratch({ createBuffer: () => ({}), queue: { writeBuffer() {} } }, d, T_max, N_max).bytes;

// --- the pass ---

// Layer L's angles: YaRN over compress_rope_theta on a compressed layer,
// plain rope_theta on a window-only one (dsv41_ref freqs).
const ropeTableOf = (device, d, L, need) => (d.ds.ratios[L]
    ? ropePairsTable(device, d.rot_dim, d.ds.compTheta, need,
        { factor: d.ds.yarn.factor, orig: d.ds.yarn.original_max_position_embeddings,
          betaFast: d.ds.yarn.beta_fast, betaSlow: d.ds.yarn.beta_slow })
    : ropePairsTable(device, d.rot_dim, d.rope_theta, need));

// The compressor of owner L over this pass's rows: new compressed rows j0..
// with their indexer keys, into the session's stores.
function compress(device, pass, d, w, L, c, s, T, T_past) {
    const ds = d.ds, D = d.hidden, HD = d.head_dim, r = ds.ratios[L], ix = ds.index, rd = d.rot_dim;
    let n, j0;
    if (r === 1) {
        matmulNobias(device, pass, s.h, w.comp_wkv, s.cKV, T, D, HD);
        rmsnorm(device, pass, s.cKV, w.comp_norm, s.lat, T, HD, d.rms_eps);
        n = T;
        j0 = T_past;
    } else {
        // The unfinished group's rows first, then this pass's.
        const pend = c.pendN[L];
        if (pend) {
            copyF32(device, pass, c.pend[L].kv, s.cKV, pend * HD, 0, 0);
            copyF32(device, pass, c.pend[L].g, s.cG, pend * HD, 0, 0);
        }
        matmulNobias(device, pass, s.h, w.comp_wkv, s.kvRaw, T, D, HD);
        copyF32(device, pass, s.kvRaw, s.cKV, T * HD, 0, pend * HD);
        matmulNobias(device, pass, s.h, w.comp_wgate, s.kvRaw, T, D, HD);
        copyF32(device, pass, s.kvRaw, s.cG, T * HD, 0, pend * HD);
        // The rollback checkpoints: this pass's raw rows at their positions
        // (the last ck.rows of them; the earlier ones are past any rewind).
        const ck = c.ck[L];
        if (ck) {
            const m = Math.min(T, ck.rows);
            storeRows(device, pass, s.cKV, ck.kv, m, HD, T_past + T - m, ck.rows, pend + T - m, 'ckpt_rows');
            storeRows(device, pass, s.cG, ck.g, m, HD, T_past + T - m, ck.rows, pend + T - m, 'ckpt_rows');
        }
        const rows = pend + T;
        n = Math.floor(rows / r);
        j0 = (T_past - pend) / r;
        const left = rows - n * r;
        if (left) {
            copyF32(device, pass, s.cKV, c.pend[L].kv, left * HD, n * r * HD, 0);
            copyF32(device, pass, s.cG, c.pend[L].g, left * HD, n * r * HD, 0);
        }
        c.pendN[L] = left;
        if (!n) return;
        compPool(device, pass, s.cKV, s.cG, s.latN, n, HD, r);
        rmsnorm(device, pass, s.latN, w.comp_norm, s.lat, n, HD, d.rms_eps);
    }
    if (j0 + n > c.cap[L]) throw new Error(`layer ${L}: compressed store full (${c.cap[L]} rows)`);
    const tbl = ropeTableOf(device, d, L, (j0 + n) * r + 1);
    // The indexer key from the latent before its RoPE, then both rotated at
    // the group's first position.
    matmulNobias(device, pass, s.lat, w.idx_wk, s.ik, n, HD, ix.dim);
    rmsnorm(device, pass, s.ik, w.idx_k_norm, s.ikN, n, ix.dim, d.rms_eps);
    ropePairs(device, pass, s.ikN, n, 1, ix.dim, rd, ix.dim, j0 * r, r, tbl);
    storeRows(device, pass, s.ikN, c.idxK[L], n, ix.dim, j0, c.cap[L]);
    ropePairs(device, pass, s.lat, n, 1, HD, rd, HD, j0 * r, r, tbl);
    storeRows(device, pass, s.lat, c.comp[L], n, HD, j0, c.cap[L]);
}

// A rewind of session cache c to `start` (below its frontier by at most
// c.spec rows): each ratio > 1 owner in `owners` gets back the carry it had
// before position `start`, from the checkpoints. Recorded in the pass ahead of
// the job's layers, so it costs a few small copies and no readback.
// `skip` (a test's mutation): 'kv', 'g' or 'pendN' left unrestored.
export function dsSeek(device, pass, d, c, start, owners, { skip = null } = {}) {
    const HD = d.head_dim;
    for (const o of owners) {
        const r = d.ds.ratios[o];
        if (!(r > 1) || !c.pend[o]) continue;
        const ck = c.ck[o];
        if (!ck) throw new Error(`layer ${o}: no rollback checkpoints (the cache was made without spec)`);
        const k = start % r;
        if (!skip?.has('pendN')) c.pendN[o] = k;
        // Positions [start - k, start) at slots pos % rows: one or two runs.
        const a = (start - k) % ck.rows, n1 = Math.min(k, ck.rows - a);
        for (const [slot, dst, m] of [[a, 0, n1], [0, n1, k - n1]]) {
            if (!m) continue;
            if (!skip?.has('kv')) copyF32(device, pass, ck.kv, c.pend[o].kv, m * HD, slot * HD, dst * HD);
            if (!skip?.has('g')) copyF32(device, pass, ck.g, c.pend[o].g, m * HD, slot * HD, dst * HD);
        }
    }
}

// A test's proof that a rewind reads nothing a rejected row wrote: NaN into
// every slot positions [start, end) wrote (window rows, compressed and
// indexer rows from group floor(start / ratio), checkpoints). Slot 0 of each
// store is spared: sparse_attn reads it, at zero weight, for empty slots.
export function dsPoison(device, d, c, start, end) {
    const HD = d.head_dim, ID = d.ds.index.dim, elem = c.f16 ? 2 : F32;
    const nan = (n, f16 = c.f16) => (f16 ? new Uint16Array(n).fill(0x7e00) : new Float32Array(n).fill(NaN));
    for (const buf of Object.values(c.win)) {
        for (let q = start; q < end; q++) {
            const slot = q % c.ring;
            if (slot) device.queue.writeBuffer(buf, slot * HD * elem, nan(HD));
        }
    }
    for (const key of Object.keys(c.comp)) {
        const o = Number(key), r = d.ds.ratios[o];
        for (let j = Math.max(1, Math.floor(start / r)); j < Math.min(c.cap[o], Math.ceil(end / r)); j++) {
            device.queue.writeBuffer(c.comp[o], j * HD * elem, nan(HD));
            device.queue.writeBuffer(c.idxK[o], j * ID * elem, nan(ID));
        }
        const ck = c.ck[o];
        if (!ck) continue;
        for (let q = start; q < end; q++) {
            const slot = q % ck.rows;
            device.queue.writeBuffer(ck.kv, slot * HD * F32, nan(HD, false));
            device.queue.writeBuffer(ck.g, slot * HD * F32, nan(HD, false));
        }
    }
}

// The lightning indexer of source L: this pass's top-k into s.topk (and, at
// the candidate source, the kept blocks into s.keep).
function indexer(device, pass, d, w, L, c, s, T, T_past) {
    const ds = d.ds, D = d.hidden, ix = ds.index, r = ds.ratios[L], o = ds.ownerOf[L];
    const N = Math.floor((T_past + T) / r);
    matmulNobias(device, pass, s.qr, w.idx_wq_b, s.iq, T, ds.qLora, ix.nh * ix.dim);
    ropePairs(device, pass, s.iq, T, ix.nh, ix.dim, d.rot_dim, ix.nh * ix.dim, T_past, 1, ropeTableOf(device, d, L, T_past + T + 1));
    matmulNobias(device, pass, s.h, w.idx_weights, s.iw, T, D, ix.nh);
    scaleInplace(device, pass, s.iw, T * ix.nh, ix.dim ** -0.5 * ix.nh ** -0.5);
    const cand = ds.cand;
    const masked = L > cand.source && ds.ownerOf[cand.source] === o;
    indexScores(device, pass, s.iq, s.iw, c.idxK[o], masked ? s.keep : null, s.scores, T, ix.nh, ix.dim,
                N, s.nComp, T_past, r, cand.bs);
    if (L === cand.source) {
        const nB = Math.ceil(N / cand.bs);
        blockMax(device, pass, s.scores, s.bmax, T, N, s.nComp, cand.bs, T_past, r, s.nB);
        topkRadix(device, pass, s.bmax, s.bidx, T, nB, s.nB, cand.topk);
        keepBits(device, pass, s.bidx, s.keep, T, cand.topk, Math.ceil(N / (cand.bs * 32)));
    }
    topkRadix(device, pass, s.scores, s.topk, T, N, s.nComp, ix.topk);
}

// `draft` ({ win, ring }): a DSpark stage's block (dsDraft): window-only at
// plain rope_theta, its keys into the stage's ring, no causal mask inside
// the block.
function attention(device, pass, d, w, L, c, s, T, T_past, draft = null) {
    const ds = d.ds, D = d.hidden, H = d.n_heads, HD = d.head_dim, rd = d.rot_dim, r = draft ? 0 : ds.ratios[L];
    const win = draft ? draft.win : c.win[L], ring = draft ? draft.ring : c.ring;
    const tbl = draft ? ropePairsTable(device, rd, d.rope_theta, T_past + T + 1) : ropeTableOf(device, d, L, T_past + T + 1);
    matmulNobias(device, pass, s.h, w.wq_a, s.qa, T, D, ds.qLora);
    rmsnorm(device, pass, s.qa, w.q_norm, s.qr, T, ds.qLora, d.rms_eps);
    matmulNobias(device, pass, s.qr, w.wq_b, s.q, T, ds.qLora, H * HD);
    ropePairs(device, pass, s.q, T, H, HD, rd, H * HD, T_past, 1, tbl);
    matmulNobias(device, pass, s.h, w.wkv, s.kvRaw, T, D, HD);
    rmsnorm(device, pass, s.kvRaw, w.kv_norm, s.kv, T, HD, d.rms_eps);
    ropePairs(device, pass, s.kv, T, 1, HD, rd, HD, T_past, 1, tbl);
    storeRows(device, pass, s.kv, win, T, HD, T_past, ring);
    let comp = null;
    if (r) {
        if (ds.owners.includes(L)) compress(device, pass, d, w, L, c, s, T, T_past);
        if (ds.sources.includes(L)) indexer(device, pass, d, w, L, c, s, T, T_past);
        comp = c.comp[ds.ownerOf[L]];
    }
    const split = T <= 2 && !draft;
    sparseAttn(device, pass, s.q, win, comp, comp ? s.topk : null, w.attn_sink, s.o, T, H, HD, ring, ds.window,
               T_past, comp ? ds.index.topk : 0, HD ** -0.5, { split, part: s.part, blk: !!draft });
    ropePairs(device, pass, s.o, T, H, HD, rd, H * HD, T_past, 1, tbl, true);
    groupedGemv(device, pass, s.o, w.wo_a, s.oa, T, ds.oGroups, (H * HD) / ds.oGroups, ds.oLora);
    matmulNobias(device, pass, s.oa, w.wo_b, s.attn, T, ds.oGroups * ds.oLora, D);
}

// Pre-cut half of layer L: Engram (when present), attention sub-block, FFN
// hc_pre, and MoE routing into s.sel / s.selw. Split at the router so an
// offloading Runner can read s.sel back and resume with dsLayerExperts.
// `draft`: a DSpark stage instead of block L (see attention()); `d` then
// carries the drafter's expert count (dsDraftDims).
export function dsLayerRoute(device, pass, d, w, L, c, s, T, T_past, prev, draft = null) {
    const ds = d.ds, D = d.hidden, m = d.moe;
    if (!draft && ds.engram?.layers.includes(L)) {
        const li = ds.engram.layers.indexOf(L);
        matmulNobias(device, pass, s.engRows[li], w.engram_wkv, s.engKV, T, ds.engram.cols * ds.engram.width, 5 * D);
        engramGate(device, pass, s.x, s.engKV, w.engram_q, w.engram_k, T, D, d.rms_eps);
    }
    // The drafter's main_hidden: a target layer's input (after Engram),
    // averaged over the streams, into its D-wide slice of s.mainHidden
    // [T, n_targets * D]. Only where the drafter lives (dsAttachMainHidden).
    const ti = s.mainHidden && !draft ? d.mtp.dspark.targets.indexOf(L) : -1;
    if (ti >= 0) streamMean(device, pass, s.x, s.mainHidden, T, D, d.mtp.dspark.targets.length * D, ti * D);
    const hc = (pre) => ({ fn: w[`hc_${pre}_fn`], base: w[`hc_${pre}_base`], scale: w[`hc_${pre}_scale`],
                           iters: ds.hc.iters, hcEps: ds.hc.eps });
    hcPre(device, pass, s.x, prev, w.attn_norm, s.h, T, D, d.rms_eps, { ...hc('attn'), mix: s.mixA });
    attention(device, pass, d, w, L, c, s, T, T_past, draft);
    hcPost(device, pass, s.x, s.attn, s.mixA, T, D);
    hcPre(device, pass, s.x, s.mixA, w.ffn_norm, s.h, T, D, d.rms_eps, { ...hc('ffn'), mix: s.mixF });
    matmulNobias(device, pass, s.h, w.router, s.logitsR, T, D, m.nExp);
    moeRouteSqsp(device, pass, s.logitsR, w.router_bias, s.sel, s.selw, T, m.nExp, m.K, m.nExp, ds.routeScale);
}

// Post-cut half of layer L: shared expert + routed MXFP4 experts + FFN hc_post.
// `experts` and `sel` default to resident tables and s.sel; an offloading
// Runner supplies pool/region tables and remapped slot ids.
export function dsLayerExperts(device, pass, d, w, s, T, experts = w.experts, sel = s.sel) {
    const ds = d.ds, D = d.hidden, m = d.moe, lim = ds.swigluLimit;
    matmulNobias(device, pass, s.h, w.shared_gate, s.sg, T, D, m.sharedInter);
    matmulNobias(device, pass, s.h, w.shared_up, s.su, T, D, m.sharedInter);
    swigluClamp(device, pass, s.sg, s.su, s.sa, T * m.sharedInter, lim);
    matmulNobias(device, pass, s.sa, w.shared_down, s.y, T, m.sharedInter, D);
    moeGusFp4(device, pass, s.h, experts.gate, experts.up, sel, s.moeH, T, m.K, D, m.inter, lim);
    moeDncFp4(device, pass, s.moeH, experts.down, sel, s.selw, s.y, T, m.K, m.inter, D);
    hcPost(device, pass, s.x, s.y, s.mixF, T, D);
    return s.mixF;
}

// Layer L over the stream s.x. `prev` is the mix rows whose pre collapses
// into this layer's attention input (the last FFN's, or s.mixInit); returns
// the FFN's mix rows, the next layer's `prev`.
export function dsLayer(device, pass, d, w, L, c, s, T, T_past, prev, draft = null) {
    dsLayerRoute(device, pass, d, w, L, c, s, T, T_past, prev, draft);
    return dsLayerExperts(device, pass, d, w, s, T);
}

// The embedding into four equal streams.
export function dsEmbed(device, pass, d, w, s, T) {
    gatherEmbedNoPos(device, pass, s.ids, w.wte, s.emb, T, d.hidden);
    hcExpand(device, pass, s.emb, s.x, T, d.hidden, 4);
}

// The final collapse, norm and head: logits [T, vocab] in s.logits.
export function dsHead(device, pass, d, w, s, T, prev, x = s.x) {
    hcPre(device, pass, x, prev, w.norm, s.h, T, d.hidden, d.rms_eps);
    matmulNobias(device, pass, s.h, w.lm_head ?? w.wte, s.logits, T, d.hidden, d.vocab);
}

// The whole model over T new rows at T_past, one session with every layer
// (a single peer; the oracle check). s.ids holds the ids and s.engRows the
// Engram rows. Only the caches carry between passes. `prev` may be s.mixF:
// a layer's attention-side hc_pre reads it before its FFN side rewrites it.
export function dsForward(device, pass, d, w, c, s, T, T_past, { onLayer } = {}) {
    dsEmbed(device, pass, d, w, s, T);
    let prev = s.mixInit;
    for (let L = 0; L < d.n_layer; L++) {
        prev = dsLayer(device, pass, d, w.layers[L], L, c, s, T, T_past, prev);
        onLayer?.(L, pass);
    }
    dsHead(device, pass, d, w, s, T, prev);
}

// --- the DSpark drafter (mtp.0 .. mtp.N-1) ---
//
// The release's block-parallel draft head (tools/dsv41_ref.py draft(),
// model.py DSparkBlock / forward_spec). Its input is main_hidden: for each
// committed position, the mean over the 4 streams of the input of each target
// layer (dsv41_ref layer()), [n_targets * D] per row. dsLayerRoute writes it
// into s.mainHidden when that slot exists (dsAttachMainHidden: only on the
// peer that holds the drafter, which must also hold the target layers).
//
// Two operations, so a caller drafts lazily:
//   dsDraftAdvance  the committed rows: main_x = main_norm(main_proj(
//                   main_hidden)), then each stage's window key
//                   rope(kv_norm(wkv(main_x))) into its ring, one row per
//                   committed position. Cheap; run it on every committed frame.
//   dsDraft         one block of B rows at position P = the committed count:
//                   ids [token, noise x (B-1)], every stage as a window-only
//                   dsLayer (the same attention, hc and multi-row MoE kernels
//                   as the backbone, the drafter's expert count) whose block
//                   rows see the ring's last W rows and the whole block; then
//                   the last stage's norm, the main head, and on the GPU the
//                   sequential Markov choice (temperature 0) and the
//                   confidence. One small readback: dsDraftRead.
//
// Peer-wide (makeDsDrafter): the weights and the pass scratch. Per session
// (makeDsDraftCache): each stage's ring and the committed count `fed`.

// The drafter's dims: the backbone's, with its expert count.
export function dsDraftDims(d) {
    const p = d.mtp.dspark;
    return { ...d, moe: { ...d.moe, nExp: p.nExp, K: p.K } };
}

// What stage s of mtp.bin holds, without its `prefix[s]` (web/hf/dsv41.js
// describeDspark): a window-only block, main_proj/main_norm on the first
// stage, and the head side on the last.
export function dsDraftShapes(d, s) {
    const p = d.mtp.dspark, D = d.hidden, V = d.vocab;
    const out = dsBlockShapes(dsDraftDims(d), -1);
    if (s === 0) Object.assign(out, { main_proj: [D, p.targets.length * D], main_norm: [D] });
    if (s === p.stages - 1) {
        Object.assign(out, { norm: [D], markov_embed: [V, p.rank], markov_head: [V, p.rank], confidence: [1, D + p.rank] });
    }
    return out;
}

// The slot dsLayerRoute fills for the drafter: [T_max, n_targets * D].
export function dsAttachMainHidden(device, d, s) {
    if (s.mainHidden) return s.mainHidden;
    const sz = s.T_max * d.mtp.dspark.targets.length * d.hidden * F32;
    s.mainHidden = makeStorage(device, sz);
    s.bytes += sz;
    return s.mainHidden;
}

// The drafter on one peer. `m` is loader.js loadDspark()'s { stages }, `wte`
// and `head` the backbone's embedding and LM head (shared). `blockMax`: the
// largest block a draft may ask for (the trained size is d.mtp.dspark
// .blockSize; any size runs, the extra slots being noise ids). `tMax`: the
// most rows one dsDraftAdvance takes (the backbone's pass rows).
export function makeDsDrafter(device, d, m, { wte, head, blockMax = d.mtp.dspark.blockSize, tMax }) {
    const p = d.mtp.dspark, dd = dsDraftDims(d), D = d.hidden, HD = d.head_dim;
    if (m.stages.length !== p.stages) throw new Error(`DSpark: ${m.stages.length} stages loaded, ${p.stages} expected`);
    if (!(blockMax >= 1)) throw new Error(`DSpark: block ${blockMax}`);
    const s = makeDsScratch(device, dd, blockMax, 1);
    let bytes = s.bytes;
    const buf = (n) => { const sz = Math.max(16, n * F32); bytes += sz; return makeStorage(device, sz); };
    const ids = new Float32Array(blockMax).fill(p.noise);
    device.queue.writeBuffer(s.ids, 0, ids);
    const resWords = 1 + 2 * blockMax;
    const dr = {
        d, dd, p, m, s, wte, head, blockMax, tMax,
        // [tok, drafts x B, confidence x B]: the Markov chain's ids (f32)
        // and the readback's source.
        res: buf(resWords),
        me: buf(blockMax * p.rank), hraw: buf(blockMax * D),
        // The head's greedy token as an f32 id, for a draft encoded in the
        // same pass as the forward that chose it (stage.js, pipelined frames).
        tok: buf(4),
        part: buf(dsparkPartWords(d.vocab)),
        mainXr: buf(tMax * D), mainX: buf(tMax * D), kvRaw: buf(tMax * HD), kv: buf(tMax * HD),
        readback: makeReadback(device, resWords * F32),
    };
    bytes += resWords * F32;
    dr.bytes = bytes;
    return dr;
}

// One session's drafter state: each stage's window ring (W + max(blockMax,
// tMax) slots: a block's keys and an advance's rows never overwrite the W
// rows a draft reads), and `fed`, the committed rows the rings hold.
export function makeDsDraftCache(device, dr, { f32 = false } = {}) {
    const d = dr.d, HD = d.head_dim;
    const f16 = !f32 && dsCaps(device).f16;
    const ring = d.ds.window + Math.max(dr.blockMax, dr.tMax);
    const win = [];
    for (let i = 0; i < dr.p.stages; i++) win.push(f16 ? makeStorageF16(device, ring * HD) : makeStorage(device, ring * HD * F32));
    return { ring, win, f16, fed: 0, bytes: dr.p.stages * ring * HD * (f16 ? 2 : F32) };
}

export function dsDestroyDraftCache(dc) {
    for (const b of dc?.win ?? []) b.destroy();
    if (dc) dc.win = [];
}

// The committed rows P0 .. P0+n-1 into the rings: rows 0..n-1 of `src`
// ([n, n_targets * D], the backbone's s.mainHidden after the pass that
// computed them; a verify pass's kept rows are its first rows). Encode it in
// the same pass as (after) that forward, before the next one overwrites the
// slot. P0 must be dc.fed: the rings advance over committed rows only, in
// order (a rewind is a P0 below fed, which re-writes those rows).
export function dsDraftAdvance(device, pass, dr, dc, src, n, P0) {
    if (!n) return;
    const d = dr.d, D = d.hidden, HD = d.head_dim, rd = d.rot_dim, p = dr.p;
    if (n > dr.tMax) throw new Error(`dsDraftAdvance: ${n} rows, the drafter takes ${dr.tMax}`);
    if (P0 > dc.fed) throw new Error(`dsDraftAdvance: rows from ${P0}, the rings hold ${dc.fed}`);
    const w0 = dr.m.stages[0];
    matmulNobias(device, pass, src, w0.main_proj, dr.mainXr, n, p.targets.length * D, D);
    rmsnorm(device, pass, dr.mainXr, w0.main_norm, dr.mainX, n, D, d.rms_eps);
    const tbl = ropePairsTable(device, rd, d.rope_theta, P0 + n + 1);
    for (let i = 0; i < p.stages; i++) {
        const w = dr.m.stages[i];
        matmulNobias(device, pass, dr.mainX, w.wkv, dr.kvRaw, n, D, HD);
        rmsnorm(device, pass, dr.kvRaw, w.kv_norm, dr.kv, n, HD, d.rms_eps);
        ropePairs(device, pass, dr.kv, n, 1, HD, rd, HD, P0, 1, tbl);
        storeRows(device, pass, dr.kv, dc.win[i], n, HD, P0, dc.ring);
    }
    dc.fed = P0 + n;
}

// One draft: the B tokens after `token`, which sits at position P = dc.fed
// (the main model's choice from row P-1). `token` is a number (written by
// queue.writeBuffer: one draft per submit) or { buf, off }, an f32 id already
// on the GPU (copied in the pass, e.g. the head's argmax). Leaves in dr.res
// [token, ids x B, confidence x B] (dsDraftRead) and in dr.s.logits the B
// rows the ids were chosen from, Markov bias included.
// TODO(sampling): temperature 0 only. A sampled draft would replace
// dspark_pick with a draw from softmax(logits[i] / temp) on the GPU.
export function dsDraft(device, pass, dr, dc, token, P, { blockSize = dr.p.blockSize, prof } = {}) {
    const d = dr.d, dd = dr.dd, s = dr.s, p = dr.p, B = blockSize, D = d.hidden;
    if (!(B >= 1 && B <= dr.blockMax)) throw new Error(`dsDraft: block ${B}, the drafter allows 1..${dr.blockMax}`);
    if (P !== dc.fed) throw new Error(`dsDraft: at ${P}, the rings hold ${dc.fed} rows`);
    if (B > dc.ring - d.ds.window) throw new Error(`dsDraft: block ${B} overruns the ring`);
    if (typeof token === 'number') {
        const t = new Float32Array([token]);
        device.queue.writeBuffer(s.ids, 0, t);
        device.queue.writeBuffer(dr.res, 0, t);
    } else {
        copyF32(device, pass, token.buf, s.ids, 1, token.off ?? 0, 0);
        copyF32(device, pass, token.buf, dr.res, 1, token.off ?? 0, 0);
    }
    prof?.at('draft');
    dsEmbed(device, pass, dd, { wte: dr.wte }, s, B);
    let prev = s.mixInit;
    for (let i = 0; i < p.stages; i++) {
        prev = dsLayer(device, pass, dd, dr.m.stages[i], null, null, s, B, P, prev, { win: dc.win[i], ring: dc.ring });
    }
    const last = dr.m.stages[p.stages - 1];
    hcPre(device, pass, s.x, prev, last.norm, s.h, B, D, d.rms_eps, null, { v: dr.hraw });
    matmulNobias(device, pass, s.h, dr.head, s.logits, B, D, d.vocab);
    dsparkMarkov(device, pass, s.logits, dr.res, last.markov_head, last.markov_embed, dr.me, dr.part, B, d.vocab, p.rank);
    dsparkConf(device, pass, dr.hraw, dr.me, last.confidence, dr.res, B, D, p.rank, 1 + B);
}

// dsDraft's result, after the submit that ran it: { ids [B], confidence [B] }.
// dsDraftCopy records the copy on the caller's encoder (after its pass), so
// a draft costs the forward's submit and this one map.
export function dsDraftCopy(enc, dr, B = dr.p.blockSize) {
    enc.copyBufferToBuffer(dr.res, 0, dr.readback, 0, (1 + 2 * B) * F32);
}
// dsDraftCopy's readback, already mapped (the caller awaited mapAsync with
// its own): { token, ids [B], confidence [B] }, where `token` is the id the
// block was drafted after (res[0]). Unmaps.
export function dsDraftTake(dr, B = dr.p.blockSize) {
    const n = (1 + 2 * B) * F32;
    let a;
    try {
        a = new Float32Array(dr.readback.getMappedRange(0, n).slice(0));
    } finally {
        dr.readback.unmap();
    }
    return { token: Math.round(a[0]), ids: Array.from(a.subarray(1, 1 + B), Math.round),
             confidence: Array.from(a.subarray(1 + B, 1 + 2 * B)) };
}
export async function dsDraftRead(device, dr, B = dr.p.blockSize, { copied = false } = {}) {
    if (!copied) {
        const enc = device.createCommandEncoder();
        dsDraftCopy(enc, dr, B);
        device.queue.submit([enc.finish()]);
    }
    const n = (1 + 2 * B) * F32;
    await dr.readback.mapAsync(GPUMapMode.READ, 0, n);
    const a = new Float32Array(dr.readback.getMappedRange(0, n).slice(0));
    dr.readback.unmap();
    return { ids: Array.from(a.subarray(1, 1 + B), Math.round), confidence: Array.from(a.subarray(1 + B, 1 + 2 * B)) };
}
