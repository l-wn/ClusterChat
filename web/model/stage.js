// One peer's range of the model.
//
// A Runner owns the positions it loaded (`[lo, hi)` of the model's `L + 2`), a
// KV page pool with per-session frames, and one set of scratch buffers. The
// scratch is shared, so jobs run one at a time and run() queues.
//
//     0            1 .. L              L+1
//     embedding    blocks 0 .. L-1     final norm + LM head + sample
//
// A job enters at its cursor, anywhere in the range, and runs to the session's
// cut (#exit()). The Runner also keeps the residual stream it hands downstream
// (the boundary log), so route.js can replay it into another holder when the
// next peer leaves.
//
// See docs/architecture.md (KV cache and admission, Routing, Failures).

import { F32, makeStorage, makeReadback, readF32, gatherEmbedNoPos, rmsnorm, matmulNobias,
         withPass, counters, copyF32, topkRows, topkPairs, argmaxRows, roundF16, GEMV_ROWS_MAX } from './kernels.js';
import { destroyTensors } from './loader.js';
import { blockSegs, blockAttnSegs, blockRound, moeFfnRoute, moeFfnExperts,
         makeSegScratch, makeCache, makeScratch, makeRecurrentState, recurrentStateBytes,
         makeQsaState, qsaStateBytes, embedExpand, endNorm,
         makePagePool, makeSessionFrame, ensurePages, freePages, pageAt,
         dropIndex, putIndex, adoptPages, refPages, unrefPages, takePage, makeReplayLayer,
         replayLayerBytes, mtpBlock, mtpChain, makeMtpScratch } from './model.js';
import { makeGpuProf } from './gpuprof.js';
import { makeWarmKernel, warmLanes } from './keepwarm.js';
import { makeDsCache, makeDsScratch, dsAllocLayer, dsFreeLayer, dsDestroyCache,
         dsEmbed, dsLayer, dsLayerRoute, dsLayerExperts, dsHead, makeDsDrafter, dsAttachMainHidden,
         makeDsDraftCache, dsDestroyDraftCache, dsDraftAdvance, dsDraft, dsDraftCopy, dsDraftRead, dsDraftTake,
         dsSeek, dsPoison } from './dsv41.js';
import { sideNeed, hasSide, parseSide, packSide, writeSideIn, copySideOut, readSideOut,
         logSide } from './dsv41-side.js';
import { mapRead, KICK_DEFAULT } from './mapkick.js';
import { sampleFromLogitsRow } from './generate.js';
import { sampleFromCandidates, candidatesFor, TOPK_MAX } from './sampling.js';
import { toF16, fromF16 } from '../f16.js';
import { positions, blockRange, kvRowBytes, rowWidth, pleRingBytes, PAGE_TOKENS, IDLE_MS,
         WAIT_MS, LEASE_MS, SNAP_SLOTS, SNAP_EVERY, SPEC_COLS, DS_SPEC_DEPTH } from '../split.js';

// The session id a warm-up pass runs under. Peer-minted ids are
// `${peerId}-${base36}`, so it cannot collide with a chat.
const WARMUP = '\0warmup';

// Initial row capacity of a boundary log: four prefill chunks.
const LOG_CHUNK = 256;

// Sessions run() holds jobs queued for before it refuses another with `busy`,
// and jobs it holds for one session. A session has one decode job in flight,
// or a prompt's prefill chunks (route.js PREFILL_WINDOW) and its last chunk.
// So the first is several times `sessions` and the second a few more than a
// prompt sends. Together they bound the GPU time and payload memory a flood
// can take.
export const MAX_QUEUE = 32;
export const MAX_SESSION_QUEUE = 8;
// A pipelined-speculation session (route.js S4b) streams up to W one-row
// frames without waiting, W <= the Runner's rollback depth (`specDepth`), so
// a frame carrying an `epoch` may queue that many deep (on a one-peer line
// every frame of the burst lands on the same Runner at once).

// How long a capacity refusal is remembered for its session (see #cold()).
const REFUSED_MS = 60_000;

// How recently a session must have run here to count towards `load`. Covers
// the gap between a reply's tokens and a short pause between turns.
export const ACTIVE_MS = 5000;

// Keep-warm (keepwarm.js): while jobs are arriving, the GPU runs small
// rounds so the driver does not drop the clocks between tokens. It stops
// KEEP_WARM_MS after the last job. The rounds go on while a job runs: the
// queue runs in order, so a round submitted after a job's pass runs after it,
// and stopping would leave the GPU idle around each job, which keeps the
// clocks down. They hold off only while a job waits at an offload cut (#cut),
// when a round would run ahead of the job's second half.
export const KEEP_WARM_MS = 3000;

// How many of a session's chaining prefill chunks one pass may carry under
// expert offload (#coalesce). Matches route.js's PREFILL_WINDOW: more would
// never be queued at once anyway. The scratch must hold the window's rows —
// engine.js sizes tMax for it when a store is attached.
export const COALESCE_WINDOW = 4;

// Destroy every GPU buffer belonging to a replay layer (model.js
// makeReplayLayer: S, hist{Q,K,V}, lin{Q,K,V,A,B}, plus optional PLE buffers).
const destroyReplayLayer = (rp) => { for (const k of stateBufs(rp)) rp[k].destroy(); };

// The buffer names of one per-session state entry — a linear_attention
// block's recurrent state (model.js makeRecurrentState: S + the conv rings,
// plus the PLE layer's dilated-conv ring), or an indexed_attention block's
// QSA state (makeQsaState: rawK + pooled). The copy/clear/destroy loops below
// take the list from the entry itself, so a new state buffer joins them by
// existing.
const stateBufs = (st) => Object.keys(st).filter((k) => typeof st[k]?.destroy === 'function');


// Thrown by #cacheFor for a job that must wait for a frame. The queue catches
// it and parks the job. Never leaves this file.
const WAIT = new Error('waiting for a session frame');

export class Runner {
    // `lo`/`hi` are the half-open position range this peer was assigned.
    // `w.layers` must hold the blocks inside it, indexed from 0. `have` is how
    // much of `[lo, hi)` is downloaded: `lo` for a Runner filled one position
    // at a time by append(), `hi` (the default) for one given a whole range.
    constructor(device, d, w, { lo, hi, have = hi, nMax, tMax, chunkTokens = tMax, slots = 5,
                                sessions = slots, pageTokens = PAGE_TOKENS,
                                idleMs = IDLE_MS, waitMs = WAIT_MS, leaseMs = LEASE_MS,
                                specSlots = slots, snapSlots = SNAP_SLOTS,
                                snapEvery = SNAP_EVERY,
                                keepWarmMs = 0, batchRows = GEMV_ROWS_MAX, share = true,
                                peerId = '', f32Cache = false, specDepth = DS_SPEC_DEPTH,
                                dsDebug = null }) {
        const [blockLo, blockHi] = blockRange(lo, hi, d.n_layer);
        const held = blockRange(lo, have, d.n_layer)[1] - blockLo;
        if (held !== w.layers.length) {
            throw new Error(`positions ${lo}–${have - 1} contain ${held} blocks `
                + `but ${w.layers.length} loaded`);
        }
        this.device = device;
        this.d = d;
        this.w = w;
        this.lo = lo;
        this.hi = hi;
        // The end of what is downloaded and warmed up; `hi` is the end of the
        // claim. append() moves it. holds() checks `have`, not `hi`.
        this.have = have;
        // The model index of `w.layers[0]`. Converts a cursor to an index into
        // the loaded blocks and their KV rows.
        this.blockLo = blockLo;
        this.nMax = nMax;
        // Pass/scratch row capacity (widened to COALESCE_WINDOW * T_MAX under
        // expert offload). `chunkTokens` is the protocol prefill chunk size
        // (T_MAX), which prefix hashing, probing, adoption and keyframe spacing
        // operate on regardless of offload coalescing.
        this.tMax = tMax;
        this.chunkTokens = chunkTokens;
        this.f32Cache = !!f32Cache;
        // DeepSeek V4.1's rollback depth W (#dsSeek), and a test's mutations
        // of it: { skip: Set of 'kv' | 'g' | 'pendN', poison, ringSlack }.
        this.specDepth = d.ds ? specDepth : 0;
        this.dsDebug = dsDebug;
        this.scratch = d.ds ? makeDsScratch(device, d, tMax, nMax)
                            : makeScratch(device, d, tMax, nMax);
        // Batching (see #batchWith): the most rows one pass carries for
        // several jobs. 1 turns it off. Capped where the projections stop
        // giving each row a one-row call's bits (kernels.js GEMV_ROWS_MAX).
        // DeepSeek V4.1 runs one session per pass.
        this.batchRows = d.ds ? 1 : Math.max(1, Math.min(batchRows, GEMV_ROWS_MAX, tMax));
        // Rows the head may sample in one pass: a verify job's, or a batch's.
        this.sampleRows = d.ds ? Math.min(SPEC_COLS, tMax) : Math.max(SPEC_COLS, this.batchRows);
        this.seg = this.batchRows > 1 ? makeSegScratch(device, d, this.batchRows, this.scratch) : null;
        this.ids = d.ds ? null : makeStorage(device, tMax * F32);          // token ids, for the embedding
        // The expert store, when this Runner's MoE layers are offloaded
        // (attachExperts). selReadback is the cut's selection readback,
        // allocated on first use.
        this.experts = null;
        this.selReadback = null;
        // Bytes of weights uploaded for this Runner, as measured by loader.js
        // (`weights.bytes`). Used by vramBytes.
        this.weightBytes = w.layers.reduce((n, l) => n + (l.bytes ?? 0), 0) + (w.bytes ?? 0);
        // KV is allocated for the whole claim, so the VRAM is committed up
        // front and an appended block has a cache to index.
        this.blocks = blockHi - blockLo;
        // Incremented whenever blockLo/blocks changes (growth or rollback), so
        // async allocations (#specSlot, #snapSlot) detect a concurrent shift.
        this.layoutGen = 0;

        // The KV pool holds `slots` full contexts' worth of pages, and
        // `sessions` frames draw from it. A chat uses pages for the tokens it
        // holds, not for `nMax`, so the pool fits more than `slots` short
        // chats. A page is at most the whole window.
        this.pageTokens = Math.min(pageTokens, nMax);
        // Pages per session. The pool has `slots` times that.
        this.maxPages = Math.ceil(nMax / this.pageTokens);
        this.slots = slots;
        this.sessions = sessions;
        if (d.ds) {
            this.pool = { bytes: 0, free: [], nPages: 0, pageTokens: this.pageTokens,
                          index: new Map(), byPage: [], K: [], V: [] };
            this.free = Array.from({ length: sessions },
                () => makeDsCache(device, d, nMax, tMax,
                                  { lo: this.blockLo, hi: blockHi, f32: this.f32Cache,
                                    spec: this.specDepth, ringSlack: dsDebug?.ringSlack }));
        } else {
            // A layer's K pool buffer is bound whole, so it must fit the device's
            // binding limit.
            const poolBuffer = kvRowBytes(d) * this.pageTokens * slots * this.maxPages;
            const bindMax = device.limits?.maxStorageBufferBindingSize;
            if (bindMax && poolBuffer > bindMax) {
                throw new Error(`this GPU can bind at most ${(bindMax / 2 ** 20).toFixed(0)} MiB, and a ` +
                    `${nMax}-token context for ${sessions} chats needs a ${(poolBuffer / 2 ** 20).toFixed(0)} ` +
                    `MiB KV buffer per layer. A cluster with a shorter context or fewer chats in memory fits.`);
            }
            this.pool = makePagePool(device, d, {
                pageTokens: this.pageTokens,
                nPages: slots * this.maxPages,
                n_layer: this.blocks,
                layerLo: this.blockLo,
            });
            this.free = Array.from({ length: sessions },
                () => makeSessionFrame(device, d, this.pool, this.maxPages,
                                       this.blocks, this.blockLo));
        }
        this.live = new Map();                               // session -> frame, LRU order
        // session -> (entry cursor -> exit position): the cut, fixed when the
        // session first runs here. See #exit().
        this.cuts = new Map();
        // session -> (exit cursor -> the residual stream handed over there):
        // the boundary log, replayed into another holder when the peer it was
        // handed to leaves. route.js keys that boundary by the same exit
        // cursor. See #log().
        this.logs = new Map();
        // Work waiting to run, one task at a time: jobs, and the functions
        // schedule() adds (releases, the waiting list's barrier). #next()
        // picks the task.
        this.tasks = [];
        this.draining = false;
        // session -> when a job of it was last refused for capacity here.
        this.refused = new Map();
        this.backlog = 0;                                   // jobs queued or running
        // Jobs run() has accepted and not yet settled, by session. A session
        // with any is not idle, however long its job waits in the queue.
        this.pending = new Map();
        // Milliseconds per position for one token, averaged. Seeded from the
        // warm-up passes, then measured on real decode tokens. Null until
        // either has run. route.js compares peers' speeds with it.
        this.msPerPos = null;
        this.warmups = 0;           // warm-up passes run; the first compiles shaders
        this.decoded = false;       // whether msPerPos comes from decode tokens
        // The part of a decode job that does not scale with positions:
        // reading back, sampling at the head, logging the hand-off. Averaged,
        // null until the first decode. With msPerPos it gives a job's cost.
        this.overheadMs = null;
        // How long jobs have waited in this runner's queue lately, averaged.
        this.queueAvgMs = 0;
        // When the last non-warm-up job ran. 0 until the first one.
        this.lastJobAt = 0;

        // How long a session must be idle before it can be evicted, counted
        // from the end of its last job (0: evictable as soon as none of its
        // jobs is queued or running). See split.js's IDLE_MS.
        this.idleMs = idleMs;
        // How long a new session waits for a frame before it is refused (0:
        // refused immediately). See split.js's WAIT_MS.
        this.waitMs = waitMs;
        // Jobs of sessions waiting for a frame, in arrival order. See #park().
        this.waiting = [];
        // The waiting session whose jobs are back on the queue to be admitted.
        this.turn = null;
        this.counts = { admitted: 0, evicted: 0, cold: 0, released: 0, refused: 0, waited: 0,
                        nospec: 0, batched: 0, batchedJobs: 0,
                        // Prefill passes that carried several chunks of one
                        // session, and the chunks they carried (#coalesce;
                        // expert offload only).
                        coalesced: 0, coalescedChunks: 0,
                        // Pages content-addressed, and entries dropped because
                        // the page's bytes changed (#indexPages).
                        indexed: 0, indexDropped: 0,
                        // The read side: probes answered, pages handed to a
                        // chat that did not compute them, and adopts refused
                        // because the lease was gone by the time the job came
                        // (#probe, #cacheFor).
                        probed: 0, adopted: 0, adoptRefused: 0,
                        // Recurrent snapshots taken for a prefix a probe asked
                        // for, and sessions started from one (#snapIfWanted).
                        snapped: 0, snapAdopted: 0,
                        // Prefill chunks answered from a recent result instead
                        // of a pass, and the pages that came with them
                        // (#reused). In lockstep `indexed` is one prompt's
                        // worth and `reused` is every other session's.
                        reused: 0, reusedPages: 0,
                        // n-gram rows injected at the PLE / Engram blocks.
                        pleRows: 0, engramRows: 0 };

        // Speculative decoding's replay slots (see #specSlot()): at most
        // `specSlots` sessions speculate through this Runner's linear_attention
        // blocks at once. A slot is made on first use and kept for reuse.
        // split.js's blockBytes() reserves room for all of them.
        this.specSlots = specSlots;
        this.specFree = [];
        this.specLive = new Map();                           // session -> slot
        this.specReadback = null;                            // the head's verify rows
        this.topk = null;                                    // GPU sampling's buffers

        // Content-address the pages a prompt fills, so a later chat with the
        // same prefix can be handed them (#indexPages). Off with ?share=0.
        this.share = share;
        // This peer's id, which goes in a page's key: see #pageKey().
        this.peerId = peerId;
        // Pages a probe has promised a session but no frame holds yet:
        // session -> { pages, snap, at }, one per session. See probe() and
        // split.js's LEASE_MS.
        this.leases = new Map();
        this.leaseMs = leaseMs;

        // Shared prefix keyframes: the linear_attention blocks' recurrent
        // state as it stood at a position, key -> { layers, at, bytes, hits,
        // leased }. A Gated DeltaNet layer has no position axis, so a prefix
        // cannot be paged out of it the way KV can, and the state is
        // overwritten as a prompt feeds — so a copy is taken on the way past,
        // every SNAP_EVERY chunks. See #keyframe() and split.js.
        this.snapSlots = snapSlots;
        // Chunks between keyframes (split.js's SNAP_EVERY).
        this.snapEvery = snapEvery;
        this.snaps = new Map();

        // Keep-warm (see KEEP_WARM_MS). 0 turns it off.
        this.keepWarmMs = keepWarmMs;
        this.warmKernel = null;
        this.warming = false;
        this.activeAt = 0;                                   // when run() last took or settled a job
        this.warmHeld = false;                               // keep-warm held off by an offload cut
        this.warmWake = [];                                  // its lanes, waiting for the release
    }

    // `embed` needs `w.wte`. `head` needs `w.norm` and `w.lm_head` (or `w.wte`
    // on a tied checkpoint). Getters, because growth moves `lo`/`hi`.
    get embed() { return this.lo === 0; }
    get head() { return this.hi === positions(this.d.n_layer); }

    // Bytes this Runner holds on the GPU: weights, the KV page pool, every
    // session frame, the warm-up cache and the scratch. Summed from actual
    // allocations, so it can be checked against a VRAM limit.
    get vramBytes() {
        let bytes = this.weightBytes + this.pool.bytes + this.scratch.bytes
            + (this.ids ? Math.max(this.tMax * F32, 16) : 0) + (this.seg?.bytes ?? 0);
        for (const frame of this.free) bytes += frame.bytes;
        for (const frame of this.live.values()) bytes += frame.bytes;
        if (this.warm) bytes += this.warm.bytes;
        for (const slot of [...this.specFree, ...this.specLive.values()]) bytes += slot.bytes;
        for (const snap of this.snaps.values()) bytes += snap.bytes;
        if (this.specReadback) bytes += this.specReadback.size;
        if (this.topk) bytes += this.topk.bytes;
        if (this.warmKernel) bytes += this.warmKernel.bytes;
        if (this.selReadback) bytes += this.selReadback.size;
        return bytes + (this.mtpBytes ?? 0) + (this.experts?.bytes.vram ?? 0);
    }

    // Explicitly destroy every GPU buffer owned by this Runner so VRAM is
    // reclaimed promptly on device loss, reclaim loss, or teardown instead of
    // waiting for GC. Idempotent and safe to call on an already-lost device.
    destroy() {
        if (this.destroyed) return;
        this.destroyed = true;
        if (this.warmKernel) this.warmKernel.lost = true;

        const seen = new Set();
        const drop = (buf) => {
            if (!buf || typeof buf.destroy !== 'function' || seen.has(buf)) return;
            seen.add(buf);
            try { destroyTensors(buf); } catch { /* already destroyed or device lost */ }
        };
        const dropObj = (obj) => {
            if (!obj || typeof obj !== 'object') return;
            for (const v of Object.values(obj)) {
                if (Array.isArray(v)) {
                    for (const item of v) {
                        if (typeof item?.destroy === 'function') drop(item);
                        else dropObj(item);
                    }
                } else if (typeof v?.destroy === 'function') {
                    drop(v);
                }
            }
        };

        // Weights (ends + every block + resident experts).
        if (this.w) {
            for (const [k, v] of Object.entries(this.w)) {
                if (k === 'layers' && Array.isArray(v)) {
                    for (const layer of v) {
                        if (!layer) continue;
                        if (layer.experts) dropObj(layer.experts);
                        dropObj(layer);
                    }
                } else {
                    drop(v);
                }
            }
        }
        // KV pool, session frames, scratch, segment scratch, token ids.
        dropObj(this.pool);
        if (this.d.ds) {
            for (const frame of [...this.free, ...this.live.values()]) dsDestroyCache(frame);
        } else {
            for (const frame of [...this.free, ...this.live.values()]) {
                if (!frame) continue;
                drop(frame.pageTable);
                drop(frame.mtpH);
                for (const rc of frame.recurrent ?? []) dropObj(rc);
                for (const qs of frame.qsa ?? []) dropObj(qs);
            }
        }
        dropObj(this.scratch);
        dropObj(this.seg);
        drop(this.ids);

        // Warm-up cache, speculative replay slots, shared-prefix snapshots,
        // readbacks, sampling buffers, keep-warm kernel, MTP head, expert store.
        try { this.#dropWarm(); } catch { /* ignore */ }
        for (const slot of [...this.specFree, ...this.specLive.values()]) {
            for (const rp of slot?.layers ?? []) {
                if (rp) try { destroyReplayLayer(rp); } catch { /* ignore */ }
            }
        }
        for (const snap of this.snaps.values()) {
            for (const rc of snap?.layers ?? []) dropObj(rc);
        }
        this.snaps.clear();
        drop(this.specReadback);
        drop(this.selReadback);
        dropObj(this.topk);
        dropObj(this.warmKernel);
        dropObj(this.mtp);
        if (this.dspark) {
            for (const st of this.dspark.m.stages) { dropObj(st); dropObj(st.experts); }
            dropObj(this.dspark.s);
            dropObj(this.dspark);
            drop(this.scratch?.mainHidden);
            drop(this.dsparkWte);
            for (const frame of [...this.free, ...this.live.values()]) dsDestroyDraftCache(frame?.dc);
        }
        drop(this.mtpK);
        drop(this.mtpV);
        dropObj(this.mtpScratch);
        drop(this.mtpReadback);
        drop(this.mtpBatchIds);
        try { this.experts?.destroy?.(); } catch { /* ignore */ }
    }

    // --- The MTP draft head ---
    //
    // A Runner holding the head can also hold the MTP head (loader.js
    // loadMtp()). For a job flagged `mtp` that reaches the head, the layer's
    // KV is filled from the job's rows (each row's token with the trunk's
    // hidden state one position earlier), in the same submit. After sampling,
    // a second submit keeps the hidden state the sample came from (per session,
    // `frame.mtpH`) and, for a loop job with speculation on, chains up to
    // SPEC_COLS - 1 drafts after the sampled token. They come back as `mtp`
    // and route.js may send them as the next verify job's drafts.
    //
    // The layer's K/V buffers are laid out as a pool layer, so each session's
    // page table addresses them too.
    attachMtp(m) {
        if (this.d.ds) throw new Error('MTP draft head is not supported on DeepSeek V4.1');
        const { device, d } = this;
        const kv = this.#poolBufferBytes();
        this.mtp = m;
        this.mtpK = makeStorage(device, kv);
        this.mtpV = makeStorage(device, kv);
        this.mtpScratch = makeMtpScratch(device, d, m.draftVocab, this.tMax, this.nMax);
        this.mtpReadback = makeReadback(device, SPEC_COLS * F32);
        this.mtpBatchIds = makeStorage(device, this.tMax * F32);          // a batch/coalesced pass's ids, by row
        const row = d.hidden * F32;
        const frames = [...this.free, ...this.live.values()];
        for (const frame of frames) frame.mtpH = makeStorage(device, row);
        this.weightBytes += m.bytes ?? 0;
        this.mtpBytes = 2 * kv + this.mtpScratch.bytes + (SPEC_COLS + this.tMax) * F32
            + frames.length * row;
    }

    // DeepSeek V4.1's DSpark drafter (loader.js loadDspark, dsv41.js
    // makeDsDrafter), on the peer holding the head and the target layers
    // (dsparkHolds). dsLayerRoute fills s.mainHidden for the target layers;
    // each session's frame keeps its drafter rings (`frame.dc`,
    // makeDsDraftCache, made on first use and reused with the frame).
    //   - Every job that crosses all the target layers and reaches the end of
    //     the line (the last prompt chunk, a prefill chunk, a plain decode
    //     job, a replay) advances the rings over its rows in its own pass
    //     (#dsPass). A verify advances over its kept rows only, after
    //     sampling (#dsAfter).
    //   - After sampling, a loop job with speculation on (`h.loop.spec`) is
    //     drafted from: one block of `h.loop.block` (else `dsparkBlock`, the
    //     trained size) after the sampled token, in a second submit before
    //     the next pass overwrites s.mainHidden. The ids and the confidence
    //     come back as `mtp` / `mtpConf` (route.js feed()).
    // `wte`: the embedding, when this peer does not hold position 0 (the
    // drafter embeds its block; engine.js loads client.bin's table for it).
    // `blockMax` sizes the drafter's scratch: the largest block a draft may
    // ask for (default the larger of SPEC_COLS - 1, the most a serial verify
    // carries, and `blockSize`: pipelined one-row frames (S4b) are not capped
    // by SPEC_COLS, so block 8 runs).
    attachDspark(m, { blockMax = null, wte = null, wteBytes = 0, blockSize = null } = {}) {
        const { device, d } = this;
        if (!d.ds || !d.mtp?.dspark) throw new Error('attachDspark: not a DeepSeek V4.1 checkpoint with a DSpark drafter');
        if (!this.dsparkHolds()) {
            throw new Error(`attachDspark: the drafter needs blocks ${d.mtp.dspark.targets.join(', ')} and the head `
                + `on this peer (it holds positions ${this.lo}–${this.hi - 1})`);
        }
        const table = wte ?? this.w.wte;
        const head = this.w.lm_head ?? table;
        if (!table || !head) throw new Error('attachDspark: the drafter needs the embedding and the head on this peer');
        const trained = d.mtp.dspark.blockSize;
        blockMax = Math.max(1, blockMax ?? Math.max(SPEC_COLS - 1, blockSize ?? 0), trained);
        this.dspark = makeDsDrafter(device, d, m, { wte: table, head, blockMax, tMax: this.tMax });
        this.dsparkWte = wte && wte !== this.w.wte ? wte : null;
        this.dsparkBlock = Math.max(1, Math.min(blockSize ?? trained, blockMax));
        const mh = this.scratch.mainHidden ? 0 : this.tMax * d.mtp.dspark.targets.length * d.hidden * F32;
        dsAttachMainHidden(device, d, this.scratch);
        this.scratch.bytes -= mh;                    // counted in mtpBytes below, not twice
        this.weightBytes += (m.bytes ?? 0) + (this.dsparkWte ? wteBytes : 0);
        this.#dsparkBytes(mh);
    }

    // Whether this Runner's claim covers the drafter's inputs: every target
    // layer and the head, so one pass computes main_hidden and samples.
    dsparkHolds() {
        const p = this.d.mtp?.dspark;
        if (!this.d.ds || !p) return false;
        return this.head && this.lo <= Math.min(...p.targets) + 1;
    }

    #dsparkBytes(mh = this.mtpMainHidden ?? 0) {
        this.mtpMainHidden = mh;
        let rings = 0;
        for (const f of this.#dsFrames()) rings += f.dc?.bytes ?? 0;
        this.mtpBytes = this.dspark.bytes + mh + rings;
    }

    // The session frame's drafter rings, made on first use.
    #dsDc(cache) {
        if (!cache.dc) {
            cache.dc = makeDsDraftCache(this.device, this.dspark, { f32: this.f32Cache });
            this.#dsparkBytes();
        }
        return cache.dc;
    }

    #mtpCache(frame) {
        return { K: [this.mtpK], V: [this.mtpV], pages: frame.pages, pageTokens: frame.pageTokens,
                 N_max: frame.N_max };
    }

    // --- The expert store (MoE offload) ---
    //
    // A Runner whose MoE layers' routed experts are offloaded (experts.js)
    // carries the store here. A held layer skips blockSegs: #pass runs its
    // attention and routing, then #cut reads the selection back and resumes
    // on the store's buffers — the same kernels, the same bytes at another
    // base address, so an offloaded peer computes the resident peer's bits.
    // Speculative verify is refused while a store is attached (#specSlot).
    attachExperts(store) {
        for (let i = 0; i < this.w.layers.length; i++) {
            const L = this.w.layers[i];
            if (L.router && !L.experts && !store.held(i)) {
                throw new Error(`layer ${i} has a router but neither resident `
                    + `expert tables nor a slot in the store`);
            }
        }
        this.experts = store;
    }

    // After sampling `t` from row `a` of a job: keep that row's hidden state
    // and, when asked, chain drafts after `t`. Returns the drafts, or null.
    // `rowOff` is the job's first row in the pass that ran it.
    async #mtpAfter(h, frame, a, t, rowOff = 0) {
        const { device, d } = this;
        const ms = this.mtpScratch, H = d.hidden;
        const pos = h.past + a + 1;
        const K = h.loop?.spec && t < this.mtp.draftVocab
            ? Math.max(0, Math.min(SPEC_COLS - 1, this.nMax - pos - 1)) : 0;
        device.queue.writeBuffer(ms.mtpIds, 0, new Float32Array([t]));
        const enc = device.createCommandEncoder({ label: 'mtp draft' });
        withPass(enc, (pass) => {
            copyF32(device, pass, this.scratch.x, frame.mtpH, H, (rowOff + a) * H, 0);
            if (K > 0) mtpChain(device, pass, d, this.mtp, this.#mtpCache(frame), ms, frame.mtpH,
                                ms.mtpIds, pos, K);
        }, 'mtp draft');
        if (K === 0) { device.queue.submit([enc.finish()]); return null; }
        enc.copyBufferToBuffer(ms.mtpIds, F32, this.mtpReadback, 0, K * F32);
        device.queue.submit([enc.finish()]);
        await this.mtpReadback.mapAsync(GPUMapMode.READ, 0, K * F32);
        const ids = Array.from(new Float32Array(this.mtpReadback.getMappedRange(0, K * F32)), Math.round);
        this.mtpReadback.unmap();
        return ids;
    }

    // --- Speculative decoding ---
    //
    // A verify job carries `drafts`: the job's ids are the last sampled token
    // and the drafts after it, and the head samples every row. The next job of
    // the session starts at `past + kept`, so each block tells from `past`
    // alone how many of the verify's tokens survived. Full-attention KV is
    // addressed by position and needs nothing. A linear_attention block's
    // recurrent state folded every row in, so it is put back from the
    // session's replay slot and the kept rows re-run (model.js restoreSpec).
    //
    // Every piece of this is per session: the markers live on the session's
    // frame and the replay data in its own slot, so chats interleaving on one
    // Runner never touch each other's.

    // The session's replay slot, leased on its first verify job here and held
    // until its frame goes (release, eviction). Throws `nospec` when all
    // `specSlots` are leased, or the GPU has no memory for a new one: nothing
    // has changed yet, so the sender re-sends the job as a plain one.
    async #specSlot(session) {
        for (;;) {
            const live = this.specLive.get(session);
            if (live) return live;
            const refuse = (why) => {
                this.counts.nospec++;
                return Object.assign(new Error(`no speculative replay slot here (${why})`), { nospec: true });
            };
            // An offloading Runner never verifies: a verify pass routes several
            // times a plain token's distinct experts and would thrash the expert
            // pool (measurement showed it dead). The nospec refusal reaches the
            // enqueuer, which re-sends plain and decodes the rest of the turn
            // without speculation — no new flag, no protocol change.
            // DeepSeek V4.1 never leases one: its rollback lives in the
            // session's frame (#dsSeek), and it verifies on an offloading
            // Runner too (short verifies; route.js pickDepth prices them).
            if (this.d.ds) throw new Error('#specSlot: DeepSeek V4.1 has no replay slots');
            if (this.experts) throw refuse('expert offload');
            let slot = this.specFree.pop() ?? this.#specSteal();
            if (!slot) {
                if (this.specLive.size >= this.specSlots) throw refuse(`${this.specSlots} in use`);
                const { device } = this;
                const gen = this.layoutGen;
                device.pushErrorScope?.('out-of-memory');
                const layers = [];
                let bytes = 0;
                for (let i = 0; i < this.blocks; i++) {
                    const kind = this.d.layer_types?.[this.blockLo + i] ?? 'full_attention';
                    if (kind !== 'linear_attention') { layers.push(null); continue; }
                    const ple = this.d.ple?.layer === this.blockLo + i;
                    layers.push(makeReplayLayer(device, this.d, SPEC_COLS, ple));
                    bytes += replayLayerBytes(this.d, SPEC_COLS, ple);
                }
                const oom = await device.popErrorScope?.();
                if (oom) {
                    for (const rp of layers) if (rp) destroyReplayLayer(rp);
                    throw refuse('out of GPU memory');
                }
                if (this.layoutGen !== gen) {
                    for (const rp of layers) if (rp) destroyReplayLayer(rp);
                    continue;
                }
                slot = { layers, bytes };
            }
            this.specLive.set(session, slot);
            return slot;
        }
    }

    // The slot of the least recently used session that has been idle for
    // `idleMs` with no job queued here, or null. That session loses its
    // rollback: if its next job starts inside its last verify, the block
    // refuses it as no longer cached, and the enqueuer rebuilds the chat.
    #specSteal() {
        const now = performance.now();
        for (const [id, frame] of this.live) {
            const slot = this.specLive.get(id);
            if (!slot || this.pending.has(id) || now - (frame.lastUse ?? 0) < this.idleMs) continue;
            this.specLive.delete(id);
            frame.specAt?.clear();
            frame.specLost = true;
            return slot;
        }
        return null;
    }

    // The session's frame is gone: its slot goes back for reuse.
    #specRelease(session) {
        const slot = this.specLive.get(session);
        if (!slot) return;
        this.specLive.delete(session);
        this.specFree.push(slot);
    }

    // Growth changes the block layout. Free slots are dropped (the next lease
    // makes one with the new layout). A live session never crosses a new block,
    // since its cut is pinned, so its slot only needs the index kept aligned.
    #specGrow(atStart) {
        for (const slot of this.specFree) {
            for (const rp of slot.layers) if (rp) destroyReplayLayer(rp);
        }
        this.specFree = [];
        for (const slot of this.specLive.values()) {
            if (atStart) slot.layers.unshift(null); else slot.layers.push(null);
        }
    }

    // Undo a block addition during growth rollback: drop free slots and trim
    // the rolled-back position from every live replay slot.
    #specShrink(atStart) {
        for (const slot of this.specFree) {
            for (const rp of slot.layers) if (rp) destroyReplayLayer(rp);
        }
        this.specFree = [];
        for (const slot of this.specLive.values()) {
            const rp = atStart ? slot.layers.shift() : slot.layers.pop();
            if (rp) {
                destroyReplayLayer(rp);
                slot.bytes -= replayLayerBytes(this.d, SPEC_COLS, !!rp.pleRing);
            }
        }
    }

    // GPU sampling's buffers (kernels.js topkRows): the two it ping-pongs
    // between, and the readback of the candidates, sized for `sampleRows` rows
    // of TOPK_MAX. Made the first time this Runner samples.
    #topkBuffers() {
        if (this.topk) return this.topk;
        const pairs = topkPairs(this.sampleRows, this.d.vocab, TOPK_MAX) * 8;
        const readback = this.sampleRows * TOPK_MAX * 8;
        return this.topk = {
            a: makeStorage(this.device, pairs), b: makeStorage(this.device, pairs),
            readback: makeReadback(this.device, readback), bytes: 2 * pairs + readback,
        };
    }

    // The buffer the head reads whole logits rows back into, `sampleRows` of
    // them (a verify job's, or a batch's). Made the first time it is needed.
    #verifyReadback() {
        return this.specReadback ??= makeReadback(this.device, this.sampleRows * this.d.vocab * F32);
    }

    // The warm-up cache is sized for the blocks held, so growth replaces it.
    // The buffers are destroyed explicitly: an unreferenced GPUBuffer keeps
    // its memory until garbage collection.
    #dropWarm() {
        const warm = this.warm;
        this.warm = null;
        if (!warm) return;
        if (this.d.ds) { dsDestroyCache(warm); return; }
        for (const buf of [...warm.K, ...warm.V]) buf?.destroy();
        for (const rc of warm.recurrent) {
            if (rc) for (const b of stateBufs(rc)) rc[b].destroy();
        }
        for (const qs of warm.qsa ?? []) {
            if (qs) for (const b of stateBufs(qs)) qs[b].destroy();
        }
    }

    // Load the next position, `have`. The holding is always the contiguous
    // prefix `[lo, have)` of the claim.
    //
    // `weights` depends on the position: the embedding needs client.bin's
    // `wte`, the head needs its `norm` (and `lm_head` if untied), and every
    // other position is one block.
    append(weights) {
        if (this.d.ds) return this.#dsAppend(weights);
        const p = this.have;
        if (p >= this.hi) throw new Error(`nothing left to append: ${this.lo}–${this.hi - 1} is full`);
        // The pre-head collapse: `norm`, or an hc checkpoint's mixer trio.
        const endNames = this.d.hc ? ['mixer_norm', 'mixer_down', 'mixer_up'] : ['norm'];
        if (p === 0) {
            if (!weights?.wte) throw new Error('position 0 is the embedding and needs wte');
            this.w.wte = weights.wte;
            // client.bin also has the final norm. Keep it so the head need
            // not fetch it.
            for (const n of endNames) this.w[n] ??= weights[n];
        } else if (p === positions(this.d.n_layer) - 1) {
            if (endNames.some((n) => !weights?.[n]))
                throw new Error('the last position is the head and needs the final norm');
            for (const n of endNames) this.w[n] = weights[n];
            this.w.lm_head = weights.lm_head ?? weights.wte ?? this.w.wte;
        } else {
            // A full_attention block has q_proj, a linear_attention block has
            // in_proj_q. uploadTensors() has checked the exact names.
            if (!weights?.q_proj && !weights?.in_proj_q)
                throw new Error(`position ${p} is a block and needs its tensors`);
            this.w.layers.push(weights);
        }
        this.weightBytes += weights.bytes ?? 0;
        this.have = p + 1;
        return this.have;
    }

    // Load the position just below `lo`. Applies a left-growth step (the KV
    // that growLeft() reserved, the weights and the indices) synchronously,
    // with no `await`.
    //
    // `block()` converts a position to an index with `p - 1 - blockLo`, for
    // both `w.layers` and every cache's `K`/`V`, so `blockLo` and the arrays
    // must change together. growLeft() spans a network fetch and changes
    // neither. This method changes `blockLo`, `lo` and the arrays in one
    // synchronous step, so no running job sees them out of sync.
    prepend(weights, reserved) {
        if (this.d.ds) return this.#dsPrepend(weights, reserved);
        const p = this.lo - 1;
        if (p < 0) throw new Error('nothing left to prepend: position 0 is already the lowest');
        if (p === 0) {
            if (!weights?.wte) throw new Error('position 0 is the embedding and needs wte');
            this.w.wte = weights.wte;
            const endNames = this.d.hc ? ['mixer_norm', 'mixer_down', 'mixer_up'] : ['norm'];
            for (const n of endNames) this.w[n] ??= weights[n];
        } else {
            if (!weights?.q_proj && !weights?.in_proj_q)
                throw new Error(`position ${p} is a block and needs its tensors`);
            this.w.layers.unshift(weights);
            if (reserved.kind === 'linear_attention') {
                this.pool.K.unshift(null);
                this.pool.V.unshift(null);
                const frameBytes = reserved.frameBytes ?? recurrentStateBytes(this.d);
                for (const { frame, recurrent } of reserved.frames) {
                    frame.recurrent.unshift(recurrent);
                    frame.qsa.unshift(null);
                    frame.bytes += frameBytes;
                }
            } else {
                this.pool.K.unshift(reserved.K);
                this.pool.V.unshift(reserved.V);
                this.pool.bytes += reserved.bytes * 2;
                if (reserved.kind === 'indexed_attention') {
                    for (const { frame, qsa } of reserved.frames) {
                        frame.recurrent.unshift(null);
                        frame.qsa.unshift(qsa);
                        frame.bytes += reserved.frameBytes;
                    }
                } else {
                    for (const frame of [...this.free, ...this.live.values()]) {
                        frame.recurrent.unshift(null);
                        frame.qsa.unshift(null);
                    }
                }
            }
            // The next warmup() recreates it at the new size.
            this.#dropWarm();
            this.#specGrow(true);
            // Every page now has a layer it holds nothing for.
            this.#indexClear();
            this.#snapClear();
            this.blocks++;
            this.blockLo--;
            this.layoutGen++;
        }
        this.weightBytes += weights.bytes ?? 0;
        this.lo = p;
        return this.lo;
    }

    // Reserve the KV (or, for a linear_attention block, the recurrent state)
    // that the position below `lo` needs, before it is downloaded. Returns the
    // buffers unattached; prepend() attaches them. Position 0, the embedding,
    // needs none.
    //
    // The new position is `this.lo - 1`, so its global block index (the key
    // into `d.layer_types`) is `this.lo - 2`.
    growLeft() {
        if (this.d.ds) return this.#dsGrowLeft();
        if (this.lo <= 0) throw new Error('nothing left to grow: already at position 0');
        if (this.lo <= 1) return null;
        const idx = this.lo - 2;
        const kind = this.d.layer_types?.[idx] ?? 'full_attention';
        // Recurrent state is per session: one per frame. KV is one pair of
        // pool buffers per peer.
        if (kind === 'linear_attention') {
            const ple = this.d.ple?.layer === idx;
            const frameBytes = recurrentStateBytes(this.d) + (ple ? pleRingBytes(this.d) : 0);
            return {
                kind,
                frameBytes,
                frames: [...this.free, ...this.live.values()].map((frame) => ({
                    frame, recurrent: makeRecurrentState(this.device, this.d, ple),
                })),
            };
        }
        const bytes = this.#poolBufferBytes();
        const out = {
            kind,
            bytes,
            K: makeStorage(this.device, bytes),
            V: makeStorage(this.device, bytes),
        };
        if (kind === 'indexed_attention') {
            const frameMax = this.maxPages * this.pageTokens;
            out.frameBytes = qsaStateBytes(this.d, frameMax);
            out.frames = [...this.free, ...this.live.values()].map((frame) => ({
                frame, qsa: makeQsaState(this.device, this.d, frameMax),
            }));
        }
        return out;
    }

    // Destroy GPU buffers reserved by growLeft() that were never committed by
    // prepend() (e.g., on OOM, download failure, or runner replacement).
    cancelGrowLeft(reserved) {
        if (this.d.ds) return this.#dsCancelGrowLeft(reserved);
        if (!reserved) return;
        reserved.K?.destroy();
        reserved.V?.destroy();
        for (const entry of reserved.frames ?? []) {
            if (entry.recurrent) for (const b of stateBufs(entry.recurrent)) entry.recurrent[b].destroy();
            if (entry.qsa) for (const b of stateBufs(entry.qsa)) entry.qsa[b].destroy();
        }
    }

    // Bytes of one layer's K (or V) pool buffer.
    #poolBufferBytes() {
        return kvRowBytes(this.d) * this.pool.pageTokens * this.pool.nPages;
    }

    // Per-frame state bytes for one block at global index `idx`.
    #frameLayerBytes(idx, kind) {
        if (kind === 'linear_attention') {
            return recurrentStateBytes(this.d) + (this.d.ple?.layer === idx ? pleRingBytes(this.d) : 0);
        }
        if (kind === 'indexed_attention') {
            return qsaStateBytes(this.d, this.maxPages * this.pageTokens);
        }
        return 0;
    }

    // Reserve and attach the state for the position at `hi`, then raise `hi`.
    // Appending to the arrays changes no existing index, and the new position
    // is not served until append() advances `have`. The head position needs no
    // state.
    //
    // The new position is `this.hi` before the increment, so its global block
    // index is `this.hi - 1`.
    growRight() {
        if (this.d.ds) return this.#dsGrowRight();
        const N = positions(this.d.n_layer);
        if (this.hi >= N) throw new Error('nothing left to grow: already at the last position');
        if (this.hi < N - 1) {
            const idx = this.hi - 1;
            const kind = this.d.layer_types?.[idx] ?? 'full_attention';
            if (kind === 'linear_attention') {
                const ple = this.d.ple?.layer === idx;
                const frameBytes = this.#frameLayerBytes(idx, kind);
                this.pool.K.push(null);
                this.pool.V.push(null);
                for (const frame of [...this.free, ...this.live.values()]) {
                    frame.recurrent.push(makeRecurrentState(this.device, this.d, ple));
                    frame.qsa.push(null);
                    frame.bytes += frameBytes;
                }
            } else {
                const bytes = this.#poolBufferBytes();
                this.pool.K.push(makeStorage(this.device, bytes));
                this.pool.V.push(makeStorage(this.device, bytes));
                this.pool.bytes += bytes * 2;
                if (kind === 'indexed_attention') {
                    const frameMax = this.maxPages * this.pageTokens;
                    const qBytes = this.#frameLayerBytes(idx, kind);
                    for (const frame of [...this.free, ...this.live.values()]) {
                        frame.recurrent.push(null);
                        frame.qsa.push(makeQsaState(this.device, this.d, frameMax));
                        frame.bytes += qBytes;
                    }
                } else {
                    for (const frame of [...this.free, ...this.live.values()]) {
                        frame.recurrent.push(null);
                        frame.qsa.push(null);
                    }
                }
            }
            this.#dropWarm();
            this.#specGrow(false);
            // Every page now has a layer it holds nothing for.
            this.#indexClear();
            this.#snapClear();
            this.blocks++;
            this.layoutGen++;
        }
        this.hi++;
    }

    // Roll back an uncommitted growRight() step: destroy the newly allocated
    // pool/frame buffers and decrement blocks and hi.
    cancelGrowRight() {
        if (this.d.ds) return this.#dsCancelGrowRight();
        if (this.hi <= this.have) {
            throw new Error(`nothing to cancel: hi (${this.hi}) <= have (${this.have})`);
        }
        const p = this.hi - 1;
        const N = positions(this.d.n_layer);
        if (p < N - 1) {
            const idx = p - 1;
            const kind = this.d.layer_types?.[idx] ?? 'full_attention';
            this.pool.K.pop()?.destroy();
            this.pool.V.pop()?.destroy();
            if (kind !== 'linear_attention') {
                this.pool.bytes -= this.#poolBufferBytes() * 2;
            }
            const frameBytes = this.#frameLayerBytes(idx, kind);
            for (const frame of [...this.free, ...this.live.values()]) {
                const rc = frame.recurrent.pop();
                if (rc) for (const b of stateBufs(rc)) rc[b].destroy();
                const qs = frame.qsa.pop();
                if (qs) for (const b of stateBufs(qs)) qs[b].destroy();
                frame.bytes -= frameBytes;
            }
            this.#dropWarm();
            this.#specShrink(false);
            this.#indexClear();
            this.#snapClear();
            this.blocks--;
            this.layoutGen++;
        }
        this.hi--;
    }

    // Roll back a committed prepend() when the warm-up check fails without
    // losing the device, keeping local state aligned with the mesh roster.
    undoPrepend(weights, prevEnd = null) {
        if (this.d.ds) return this.#dsUndoPrepend(weights, prevEnd);
        const p = this.lo;
        if (p >= this.have) throw new Error('nothing to undo: range is empty');
        if (p === 0) {
            const endNames = this.d.hc ? ['mixer_norm', 'mixer_down', 'mixer_up'] : ['norm'];
            if (prevEnd) {
                if (prevEnd.wte === undefined) delete this.w.wte; else this.w.wte = prevEnd.wte;
                for (const n of endNames) {
                    if (prevEnd[n] === undefined) delete this.w[n]; else this.w[n] = prevEnd[n];
                }
            } else {
                delete this.w.wte;
            }
        } else {
            const idx = p - 1;
            const kind = this.d.layer_types?.[idx] ?? 'full_attention';
            this.w.layers.shift();
            this.pool.K.shift()?.destroy();
            this.pool.V.shift()?.destroy();
            if (kind !== 'linear_attention') {
                this.pool.bytes -= this.#poolBufferBytes() * 2;
            }
            const frameBytes = this.#frameLayerBytes(idx, kind);
            for (const frame of [...this.free, ...this.live.values()]) {
                const rc = frame.recurrent.shift();
                if (rc) for (const b of stateBufs(rc)) rc[b].destroy();
                const qs = frame.qsa.shift();
                if (qs) for (const b of stateBufs(qs)) qs[b].destroy();
                frame.bytes -= frameBytes;
            }
            this.#dropWarm();
            this.#specShrink(true);
            this.#indexClear();
            this.#snapClear();
            this.blocks--;
            this.blockLo++;
            this.layoutGen++;
        }
        this.weightBytes -= weights?.bytes ?? 0;
        this.lo = p + 1;
        return this.lo;
    }

    // Roll back a committed append() (and its preceding growRight()) when the
    // warm-up check fails without losing the device.
    undoAppend(weights, prevEnd = null) {
        if (this.d.ds) return this.#dsUndoAppend(weights, prevEnd);
        const p = this.have - 1;
        if (p < this.lo) throw new Error('nothing to undo: range is empty');
        const N = positions(this.d.n_layer);
        if (p === N - 1) {
            const endNames = this.d.hc ? ['mixer_norm', 'mixer_down', 'mixer_up'] : ['norm'];
            if (prevEnd) {
                if (prevEnd.lm_head === undefined) delete this.w.lm_head; else this.w.lm_head = prevEnd.lm_head;
                for (const n of endNames) {
                    if (prevEnd[n] === undefined) delete this.w[n]; else this.w[n] = prevEnd[n];
                }
            } else {
                delete this.w.lm_head;
            }
        } else if (p > 0) {
            this.w.layers.pop();
        }
        this.weightBytes -= weights?.bytes ?? 0;
        this.have = p;
        if (this.hi > this.have) this.cancelGrowRight();
        return this.have;
    }

    // Whether this Runner can run a job whose cursor is at `pos`. Several
    // peers may hold the same position; choosing between them is routing.
    holds(pos) { return pos >= this.lo && pos < this.have; }

    // Jobs run in arrival order. A failed job does not block the ones after
    // it. `want` is where the router would like this job to leave (route.js's
    // plan()). #exit() clamps it to what this peer holds, and ignores it for a
    // session that already has a cut here.
    //
    // `queuedAt` is taken on arrival, so time spent queued is reported
    // separately from GPU time.
    //
    // Refused with `busy` once MAX_QUEUE sessions have jobs queued, or its
    // session has MAX_SESSION_QUEUE. A job waiting for a frame counts.
    run(h, hidden, want, ple = null, side = null) {
        const s = h.s;
        const mine = this.pending.get(s) ?? 0;
        const cap = h.epoch != null && this.specDepth ? Math.max(MAX_SESSION_QUEUE, this.specDepth + 1)
            : MAX_SESSION_QUEUE;
        if (mine >= cap || (!mine && this.pending.size >= MAX_QUEUE)) {
            return Promise.reject(this.#atCapacity('queue slot', s));
        }
        this.backlog++;
        this.pending.set(s, (this.pending.get(s) ?? 0) + 1);
        this.#keepWarm();
        return new Promise((resolve, reject) => {
            this.#submit({ h, hidden, want, ple, side, queuedAt: performance.now(), resolve, reject });
        }).finally(() => {
            this.activeAt = performance.now();
            this.backlog--;
            const n = this.pending.get(s) - 1;
            if (n > 0) this.pending.set(s, n);
            else this.pending.delete(s);
            // Idle time counts from the end of the session's last job.
            const frame = this.live.get(s);
            if (frame) frame.lastUse = performance.now();
        });
    }

    // Queue one job. A job that finds no frame for its session is parked, so
    // the jobs behind it, which belong to other chats, are not delayed.
    #submit(job) {
        this.#enqueue({ s: job.h.s, fill: !!job.h.fill, job });
    }

    // Run `fn` on the queue, after the work queued ahead of it. Resolves with
    // its result.
    schedule(fn) {
        return new Promise((resolve, reject) => {
            this.#enqueue({ s: null, fill: false,
                            run: async () => { try { resolve(await fn()); } catch (e) { reject(e); } } });
        });
    }

    #enqueue(task) {
        this.tasks.push(task);
        if (this.draining) return;
        this.draining = true;
        // Started on a microtask, so run() returns before its job starts.
        queueMicrotask(() => this.#drain());
    }

    async #drain() {
        while (this.tasks.length) {
            const [task] = this.tasks.splice(this.#next(), 1);
            // #coalesce and #batchWith are exclusive by construction: one
            // takes only the lead's own prefill chunks, the other never takes
            // a prefill lead.
            const run = task.job
                ? this.#runJobs([task.job, ...this.#batchWith(task.job), ...this.#coalesce(task.job)])
                : task.run();
            try { await run; } catch { /* a task reports its own failure */ }
            this.#releaseWarm();
        }
        this.draining = false;
    }

    // Start the keep-warm loop, unless it is off or already running.
    #keepWarm() {
        this.activeAt = performance.now();
        if (!this.keepWarmMs || this.warming) return;
        this.warming = true;
        this.#warmLoop().catch(() => { /* a lost device: the next job reports it */ })
            .finally(() => { this.warming = false; });
    }

    // Warm rounds while jobs keep arriving (see KEEP_WARM_MS).
    async #warmLoop() {
        const k = this.warmKernel ??= makeWarmKernel(this.device);
        await warmLanes(this.device, k, {
            active: () => performance.now() - this.activeAt < this.keepWarmMs,
            paused: () => (this.warmHeld ? new Promise((wake) => this.warmWake.push(wake)) : null),
        });
    }

    // An offload cut submits a pass's first half and waits on the CPU for the
    // second: hold the keep-warm rounds off until the job's task ends, so none
    // runs ahead of the second half.
    #holdWarm() { this.warmHeld = true; }

    #releaseWarm() {
        if (!this.warmHeld) return;
        this.warmHeld = false;
        for (const wake of this.warmWake.splice(0)) wake();
    }

    // Which queued task runs next: the oldest. A task carries its session and
    // whether it is a prefill chunk (`fill`), so a policy that runs other
    // chats' decode jobs ahead of a long prefill can be added here. It must
    // keep each session's tasks, and every task with no session, in order.
    #next() {
        return 0;
    }

    // Batching: the queued jobs that run in one pass with `lead`, taken off
    // the queue. Decode is bound by reading the weights, which a pass does
    // once for all its rows, so several chats' tokens cost about what one
    // does. A job joins if it enters at the same cursor and fits in
    // `batchRows` with the others. Replays, prefill chunks, warm-ups and
    // profiled jobs run alone. Order is kept: a session's later jobs never
    // pass its earlier ones, and nothing passes a task with no session.
    // Nothing waits for a batch to fill: jobs that arrive while a pass runs
    // make the next one.
    // Coalescing (offload only): the queued prefill chunks of `lead`'s own
    // session that chain exactly after it (each starts where the one before
    // ends), taken off the queue to run as one pass. #pass collapses them
    // into one segment of the session's rows: attention stores every row's
    // KV before it reads any, so a later chunk's rows see the earlier ones',
    // the recurrence folds in order, and every row leaves through the same
    // roundF16 — bit-identical to running them one at a time. The point is
    // the cut: an offloaded layer's experts are fetched once per window
    // instead of once per chunk. Resident scheduling is untouched.
    #coalesce(lead) {
        if (this.d.ds) return [];
        if (!this.experts || !lead.h.fill || lead.h.s === WARMUP || lead.h.replay) return [];
        const jobs = [];
        let end = lead.h.past + lead.h.n, rows = lead.h.n;
        // On hybrid/QSA checkpoints, #pass only snapshots per-session state at
        // the end of a coalesced pass, so stop right after a chunk that lands
        // on a keyframe boundary to keep keyframes captured at exact positions.
        const kf = this.share && this.snapEvery > 0 && this.#hasState()
            ? this.snapEvery * this.chunkTokens : 0;
        if (kf && end % kf === 0) return [];
        for (let i = 0; i < this.tasks.length && jobs.length < COALESCE_WINDOW - 1; i++) {
            const task = this.tasks[i];
            if (task.s === null) break;              // nothing passes a barrier
            if (task.s !== lead.h.s) continue;
            if (!task.fill) break;                   // keep the session's order
            const h = task.job.h;
            if (h.replay || h.prof || h.past !== end || h.pos !== lead.h.pos
                || rows + h.n > this.tMax) break;
            jobs.push(task.job);
            end += h.n;
            rows += h.n;
            this.tasks.splice(i--, 1);
            if (kf && end % kf === 0) break;
        }
        if (jobs.length) {
            this.counts.coalesced++;
            this.counts.coalescedChunks += jobs.length + 1;
        }
        return jobs;
    }

    // Whether any block this Runner holds carries per-session state that cannot
    // be paged by position (linear_attention recurrent state, or
    // indexed_attention QSA state), so keyframes must land at exact boundaries.
    #hasState() {
        for (let i = 0; i < this.blocks; i++) {
            if ((this.d.layer_types?.[this.blockLo + i] ?? 'full_attention') !== 'full_attention') {
                return true;
            }
        }
        return false;
    }

    #batchWith(lead) {
        if (this.batchRows < 2 || !this.#batchable(lead.h)) return [];
        const seen = new Set([lead.h.s]);
        const jobs = [];
        let rows = lead.h.n;
        for (let i = 0; i < this.tasks.length && rows < this.batchRows; i++) {
            const task = this.tasks[i];
            if (task.s === null) break;
            const fits = !seen.has(task.s) && this.#batchable(task.job.h)
                && task.job.h.pos === lead.h.pos && rows + task.job.h.n <= this.batchRows;
            seen.add(task.s);
            if (!fits) continue;
            jobs.push(task.job);
            rows += task.job.h.n;
            this.tasks.splice(i--, 1);
        }
        return jobs;
    }

    #batchable(h) {
        if (this.d.ds) return false;
        return h.s !== WARMUP && !h.replay && !h.fill && !h.prof
            && Number.isInteger(h.n) && h.n >= 1 && h.n <= this.batchRows;
    }

    // The waiting list: jobs whose session has no frame yet, in arrival order.
    // A session keeps the place of its first job. A job that was let through
    // and found the frame gone goes to the front, after any jobs of its own
    // session already there.
    #park(job) {
        if (job.deadline === undefined) {
            job.deadline = performance.now() + this.waitMs;
            this.counts.waited++;
            this.waiting.push(job);
        } else {
            let i = 0;
            while (i < this.waiting.length && this.waiting[i].h.s === job.h.s) i++;
            this.waiting.splice(i, 0, job);
        }
        // No event signals a session going idle, so the list is polled on a
        // timer while it is non-empty, at a quarter of the idle time.
        this.waitTimer ??= setInterval(() => this.#pump(),
            Math.max(5, Math.min(250, this.idleMs / 4)));
    }

    // Refuse the jobs that have waited past their deadline. Then, if a frame
    // is available, put every job of the first waiting session back on the
    // queue, in order. One session at a time: `turn` lets that session through
    // #cacheFor and is held until its jobs have run.
    #pump() {
        const now = performance.now();
        const late = this.waiting.filter((j) => now >= j.deadline);
        if (late.length) {
            this.waiting = this.waiting.filter((j) => now < j.deadline);
            for (const j of late) {
                const s = j.h.s;
                if (!this.live.has(s) && !this.leases.has(s)
                    && !this.waiting.some((w) => w.h.s === s)) {
                    this.cuts.delete(s);
                }
                j.reject(this.#atCapacity('session', s));
            }
        }
        if (!this.waiting.length) {
            clearInterval(this.waitTimer);
            this.waitTimer = undefined;
            return;
        }
        if (this.turn !== null) return;
        if (!this.free.length && this.#evictable() == null) return;

        const s = this.waiting[0].h.s;
        const jobs = this.waiting.filter((j) => j.h.s === s);
        this.waiting = this.waiting.filter((j) => j.h.s !== s);
        this.turn = s;
        for (const job of jobs) this.#submit(job);
        this.schedule(() => { this.turn = null; });
    }

    // Run one job through newly loaded positions before they are announced.
    // Catches a GPU that produces NaN on them (usually reduced-precision
    // accumulators) and compiles the shaders.
    //
    // Runs from `from` to `want` (default: everything held). A left-growth
    // step passes `want` to cover only the new position.
    //
    // Returns { blocks, ms, blocksPerSec }, including shader compilation. Run
    // it twice for a steady-state figure.
    async warmup(from = this.lo, want = this.have) {
        const s = WARMUP;
        const hidden = from === 0 ? null : new Float32Array(rowWidth(this.d));
        const t0 = performance.now();
        try {
            const r = await this.run(
                { k: 'job', s, pos: from, past: 0, n: 1, ids: [0], opts: { temp: 0, topK: 0 } },
                hidden, want);

            // Check the values, not the sampled id: argmax over an all-NaN row
            // returns id 0, which is also a valid token.
            const out = r.at === positions(this.d.n_layer)
                ? await readF32(this.device, this.scratch.logits, this.d.vocab * F32)
                : r.f32;
            if (!out.every(Number.isFinite)) {
                throw new Error(`a warm-up pass through positions ${from}–${r.at - 1} produced ` +
                    'non-finite output. This GPU cannot run them ' +
                    '(reduced-precision accumulators?)');
            }

            const ms = performance.now() - t0;
            const blocks = r.at - from;
            // A speed estimate for routing before any real token. The first
            // pass compiles the shaders, so it is skipped.
            if (this.warmups++ > 0 && !this.decoded && blocks > 0) {
                const per = ms / blocks;
                this.msPerPos = this.msPerPos == null ? per : 0.8 * this.msPerPos + 0.2 * per;
            }
            return { blocks, ms, blocksPerSec: ms > 0 ? (blocks * 1000) / ms : 0 };
        } finally {
            this.cuts.delete(s);
        }
    }

    // How far this session runs here. Fixed the first time the session enters
    // at `at` and never changed, because this peer holds the session's KV for
    // exactly those positions.
    //
    // Example: a peer holding 10-13 takes a session at 10, then grows to
    // 10-15. If the next job ran to 15, attention at 14 and 15 would read
    // cache rows that were never written, and the peer holding the real KV
    // from 14 would not get the job. So new positions serve only new sessions.
    // Keyed by entry cursor too, because overlapping ranges let one session
    // enter the same peer at two cursors.
    // Compute where `session` would leave without mutating `this.cuts`, so
    // probes that miss or jobs that fail validation/admission never leak cuts.
    #planExit(session, at, want) {
        const pinned = this.cuts.get(session)?.get(at);
        if (pinned !== undefined) return pinned;
        return Math.min(Math.max(want ?? this.have, at + 1), this.have);
    }

    #exit(session, at, want) {
        let cuts = this.cuts.get(session);
        if (!cuts) this.cuts.set(session, cuts = new Map());
        const pinned = cuts.get(at);
        if (pinned !== undefined) return pinned;
        // Clamp to what is downloaded, and to at least one position. holds(at)
        // has already confirmed this peer can advance the cursor.
        const to = Math.min(Math.max(want ?? this.have, at + 1), this.have);
        cuts.set(at, to);
        return to;
    }

    // The session is over: return its frame.
    //
    // Runs on the queue. Releasing while a job of that session is running
    // would give its buffers to another chat mid-job, so queued jobs finish
    // first.
    release(session) {
        return this.schedule(() => this.#release(session));
    }

    // Idempotent: a `free` often arrives for a session this peer evicted or
    // never held. Drops the frame, cut and boundary log, as eviction does.
    #release(session) {
        const cache = this.live.get(session);
        if (cache) {
            this.live.delete(session);
            if (!this.d.ds) freePages(this.pool, cache);
            this.free.push(cache);
            this.counts.released++;
        }
        this.#specRelease(session);
        this.cuts.delete(session);
        this.logs.delete(session);
        this.refused.delete(session);
        this.#unlease(session);
        // Also remove its jobs from the waiting list.
        const mine = this.waiting.filter((j) => j.h.s === session);
        if (mine.length) {
            this.waiting = this.waiting.filter((j) => j.h.s !== session);
            for (const j of mine) j.reject(new Error(`session ${session} ended while it waited for a frame`));
        }
        // A frame is free: admit the first waiting session without waiting for
        // the timer.
        if (this.waiting.length) this.#pump();
    }

    // This peer's active work: the positions it runs per token, summed over
    // sessions with a job here or one within ACTIVE_MS. route.js reports it
    // in acks, so the peers handing work here can balance new sessions.
    get load() { return this.#activity().w; }

    // How many sessions `load` counts: each costs one job's overhead per
    // token, whatever its width.
    get active() { return this.#activity().n; }

    // How long a job arriving now would wait, by recent jobs. Zero once the
    // runner has been quiet for ACTIVE_MS.
    get queueMs() { return performance.now() - this.lastJobAt < ACTIVE_MS ? this.queueAvgMs : 0; }

    // Where this runner's active sessions that entered at `pos` leave, and
    // how many leave at each: cut -> count. Sessions with the same entry and
    // cut can share a pass (#batchWith), so route.js puts a new session on
    // the cut most of them use.
    groups(pos) {
        const now = performance.now();
        const out = new Map();
        for (const [s, frame] of this.live) {
            if (!this.pending.has(s) && now - (frame.lastUse ?? 0) >= ACTIVE_MS) continue;
            const to = this.cuts.get(s)?.get(pos);
            if (to !== undefined) out.set(to, (out.get(to) ?? 0) + 1);
        }
        return out;
    }

    #activity() {
        const now = performance.now();
        let n = 0, w = 0;
        for (const [s, frame] of this.live) {
            if (!this.pending.has(s) && now - (frame.lastUse ?? 0) >= ACTIVE_MS) continue;
            n++;
            for (const [at, to] of this.cuts.get(s) ?? []) w += to - at;
        }
        return { n, w };
    }

    // The first live session idle for at least `idleMs`, or null if none is.
    // A session with a job queued or running here is never idle: under load a
    // job can wait in the queue longer than `idleMs`. `live` is in LRU order,
    // so the first match is the least recently used.
    #evictable() {
        const now = performance.now();
        for (const [id, frame] of this.live) {
            if (this.pending.has(id)) continue;
            if (now - (frame.lastUse ?? 0) >= this.idleMs) return id;
        }
        return null;
    }

    // A capacity refusal. route.js passes it back to the enqueuer without
    // repairing, since no hand-off is broken.
    #atCapacity(what, session = null) {
        const err = new Error(`this peer is serving ${this.live.size} chats and has no ` +
            `${what} free for another right now; try again in a moment`);
        err.busy = true;
        this.counts.refused++;
        if (session != null) {
            const now = performance.now();
            for (const [s, at] of this.refused) if (now - at >= REFUSED_MS) this.refused.delete(s);
            this.refused.set(session, now);
        }
        return err;
    }

    // A job that finds its session's cache behind it: cold, which route.js
    // repairs. But after a job of the session was refused here for capacity,
    // it is the next chunk of that prompt, sent before the refusal came back.
    // It is refused for capacity too. A repair would run a prompt, and open a
    // decode loop, that the enqueuer has already given up on.
    #cold(session, msg) {
        const at = this.refused.get(session);
        if (at !== undefined && performance.now() - at < REFUSED_MS) {
            const err = new Error(`an earlier job of this chat was refused here for capacity; ` +
                `try again in a moment`);
            err.busy = true;
            return err;
        }
        this.counts.cold++;
        return new Error(msg);
    }

    #cacheFor(session, past, adopt = null) {
        if (this.d.ds) return this.#dsCacheFor(session, past);
        // Warm-up has its own one-row cache, so warming a new position while
        // serving never evicts a live chat.
        if (session === WARMUP) {
            return this.warm ??= makeCache(this.device, this.d, 1, this.blocks, this.blockLo);
        }

        const live = this.live.get(session);
        if (live) {                                  // move to the end: Map keeps insertion order
            this.live.delete(session);
            this.live.set(session, live);
            live.lastUse = performance.now();
            return live;
        }
        // The session already has a job waiting. This one waits behind it,
        // whatever its `past`, so the session's jobs run in arrival order.
        if (this.waiting.some((j) => j.h.s === session)) throw WAIT;
        // A session adopting a prefix arrives at `past = chunks * chunkTokens` with no
        // frame here, which is otherwise exactly the shape of a cache that is
        // gone. It takes a frame as a session at position 0 does, and the pages
        // its own probe leased come with it. #prepare has already checked the
        // lease; nothing is swept here, since a frame is not a page.
        if (past > 0 && !adopt) {
            throw this.#cold(session, `session ${session} is no longer cached here`);
        }
        // First come, first served: a new session does not take a frame while
        // other sessions are waiting for one.
        if (this.waiting.length && this.turn !== session) throw WAIT;

        let cache = this.free.pop();
        if (!cache) {
            const oldest = this.#evictable();
            if (oldest == null) throw this.waitMs > 0 ? WAIT : this.#atCapacity('session', session);
            this.counts.evicted++;
            cache = this.live.get(oldest);
            this.live.delete(oldest);
            // Its pages, cut and boundary log are dropped too. An evicted
            // session cannot resume (its next job throws). Dropping the logs
            // here bounds them to `sessions`.
            freePages(this.pool, cache);
            this.cuts.delete(oldest);
            this.logs.delete(oldest);
            this.#specRelease(oldest);
            this.#unlease(oldest);
        }
        // A reused frame holds the previous session's state. For KV that is
        // harmless: scatter_kv overwrites every row before attention reads it.
        // Recurrent state is accumulated, not overwritten, so it is cleared
        // before a new session uses the frame — or, for a session adopting a
        // prefix, replaced by the snapshot of that prefix's state, which is
        // the recurrent half of what a page gives the full_attention blocks.
        const stale = cache.recurrent.some(Boolean) && cache.used;
        if (adopt?.snap) {
            this.#copyRecurrent(adopt.snap.layers, this.#stateLayers(cache), 'adopt recurrent state');
            this.counts.snapAdopted++;
        } else if (stale) {
            const enc = this.device.createCommandEncoder({ label: 'clear recurrent state' });
            for (const rc of cache.recurrent) {
                if (!rc) continue;
                for (const buf of stateBufs(rc)) enc.clearBuffer(rc[buf]);
            }
            this.device.queue.submit([enc.finish()]);
        }
        // The trunk row the MTP draft head pairs with this session's first
        // position. A reused frame inherits the previous tenant's, which is
        // meaningless either way, but an adopting session's first fill reads
        // it, so start it from zero rather than from another chat.
        if (adopt && cache.mtpH) {
            const enc = this.device.createCommandEncoder({ label: 'clear mtp row' });
            enc.clearBuffer(cache.mtpH);
            this.device.queue.submit([enc.finish()]);
        }
        cache.used = true;
        // Point the frame's first pages at the ones the probe named, before it
        // is live: a frame left holding half a prefix would be admitted with a
        // cache that does not match the `past` it was admitted at.
        //
        // The lease and the frame both hold the pages for a moment, so the
        // count goes 1 -> 2 -> 1 and the page is never momentarily free.
        if (adopt) {
            if (!adoptPages(this.device, this.pool, cache, adopt.pages)) {
                this.#unlease(session);
                this.free.push(cache);
                this.counts.adoptRefused++;
                // Not a cold cache: nothing repairs or rebuilds a capacity
                // refusal, and a rebuild here would re-feed the whole prefix
                // the adopt exists to skip.
                throw this.#atCapacity('adopted pages', session);
            }
            this.#unlease(session);
            this.counts.adopted += adopt.pages.length;
        } else {
            // Probed, then admitted at position 0 anyway (the answer was 0, or
            // another peer's was). The lease is dead weight.
            this.#unlease(session);
        }
        // Rows each block holds for this session, and the last verify job each
        // block ran if the session has not moved on since. See #checkFed().
        cache.fed = new Map();
        cache.specAt = new Map();
        cache.specLost = false;
        // Rows this frame's pages hold, as one number for the whole frame.
        // `fed` is per block and a session can enter an overlapping peer at two
        // cursors, so it has no single answer; the pages do, because every
        // block in the pool shares one page table. See #indexPages().
        cache.hi = adopt ? past : 0;

        cache.lastUse = performance.now();
        this.live.set(session, cache);
        this.counts.admitted++;
        return cache;
    }

    // Check that this session's state at every block the job crosses matches
    // `past`.
    //
    // A full_attention block addresses its KV by position, so a job may start
    // at or below the rows it holds (a rewind overwrites the tail) but not
    // above, where no rows were written. A linear_attention block has no
    // position axis: its recurrent state and conv ring fold in everything fed
    // so far. A job must continue where the last one ended. It cannot be
    // rewound, only restarted: `past` 0 clears the state. The buffers to clear
    // are returned, and the caller encodes the clear before the pass.
    //
    // The one exception is a verify job (see Speculative decoding above). If
    // the block's last job was a verify of n rows from `base`, the next job
    // may start anywhere in (base, base + n]: it keeps `past - base` of those
    // rows, and `keep` says so. With `rb` (a verify refused further down the
    // line, re-sent as a plain job) it may also start at `base`, keeping none.
    //
    // Keyed by global block index, so growth on either side does not shift it.
    // A mismatch throws the same error as an evicted cache and is handled the
    // same way: passed back, repaired locally, or rebuilt by the enqueuer.
    //
    // A job the head fed (`auto`, route.js's closed loop) must continue every
    // block exactly, since only the enqueuer rewinds. If it is behind, it is a
    // duplicate from a repair re-sending a hand-off that had arrived. It
    // throws `stale`, which route.js drops without answering.
    //
    // Returns { reset, keep }: keep is null when nothing is rolled back.
    #checkFed(session, cache, at, last, past, exact = false, rb = false, chainFrom = null) {
        const reset = [];
        let keep = null;
        for (let p = Math.max(at, 1); p < last; p++) {
            const b = p - 1;
            // A coalesced prefill chunk (#coalesce) runs in the same pass as
            // the chunks before it, whose rows end at `chainFrom`: by the time
            // its dispatches run they are fed, so the check counts them.
            const fed = Math.max(cache.fed.get(b) ?? 0, chainFrom ?? 0);
            const rc = cache.recurrent[b - this.blockLo];
            const sp = cache.specAt?.get(b);
            let k = null;
            if (sp && fed === sp.base + sp.n && past < fed
                && (past > sp.base || (rb && past === sp.base))) {
                k = past - sp.base;
            } else if (past === 0 && !exact) {
                if (rc && fed > 0) reset.push(rc);
                continue;
            } else if (rc || exact ? past === fed : past <= fed) {
                continue;
            } else if (exact && past < fed && !cache.specLost) {
                // A frame whose replay slot was taken (#specSteal) cannot tell
                // a duplicate from a job that needed the rollback, so it
                // refuses as cold instead, which reaches the enqueuer.
                throw Object.assign(new Error(`a duplicate of session ${session}'s job at ${past} ` +
                    `(block ${b} is already at ${fed})`), { stale: true });
            } else if (past > fed) {
                throw this.#cold(session, `session ${session} is no longer cached here ` +
                    `(block ${b} holds ${fed} rows, the job continues from ${past})`);
            } else {
                this.counts.cold++;
                throw new Error(`session ${session} is no longer cached here ` +
                    `(block ${b} holds ${fed} rows, the job continues from ${past})`);
            }
            // Every block a session crosses here ran the same jobs, so they
            // agree on what to keep.
            if (keep !== null && keep !== k) {
                this.counts.cold++;
                throw new Error(`session ${session}'s blocks disagree on a rollback ` +
                    `(${keep} and ${k} rows)`);
            }
            keep = k;
        }
        return { reset, keep };
    }

    // Get enough pages for `tokens` logical positions from the pool, evicting
    // idle sessions whole if needed. A session that is not idle is never
    // evicted; the job is refused.
    #pagesFor(session, frame, tokens) {
        if (ensurePages(this.device, this.pool, frame, tokens)) return;
        // Leases first: an expired one is pages nobody came back for, and it
        // costs nothing to give them up, where evicting a live session costs a
        // whole conversation.
        if (this.#sweepLeases() && ensurePages(this.device, this.pool, frame, tokens)) return;
        for (;;) {
            const id = this.#evictable();
            if (id == null || id === session) break;
            const victim = this.live.get(id);
            this.live.delete(id);
            this.free.push(victim);
            freePages(this.pool, victim);
            this.cuts.delete(id);
            this.logs.delete(id);
            this.#specRelease(id);
            this.#unlease(id);
            this.counts.evicted++;
            if (ensurePages(this.device, this.pool, frame, tokens)) return;
        }
        // Nothing left to reclaim. If this context is larger than the pool, it
        // is a configuration error and waiting will not help. Otherwise every
        // live chat is active and the job is refused for capacity.
        // Last: every lease, however new. A session that cannot run beats a
        // probe that may never turn into a prompt, and the probe's enqueuer
        // falls back to sending the prefix in full.
        if (this.#sweepLeases(true) && ensurePages(this.device, this.pool, frame, tokens)) return;
        if (Math.ceil(tokens / this.pool.pageTokens) > frame.maxPages
            || this.pool.nPages < Math.ceil(tokens / this.pool.pageTokens)) {
            throw new Error(`the KV pool cannot fit ${tokens} tokens for session ` +
                `${session} (${this.pool.nPages} pages of ${this.pool.pageTokens})`);
        }
        throw this.#atCapacity('KV page', session);
    }

    // What makes two pages the same page, from the job header.
    //
    // `hash` fixes the token ids: it is the enqueuer's chain value for the
    // context up to this chunk's end, checked against the ids by the peer that
    // ran position 0 (route.js's verifyHash). The cursors fix where every cut
    // above this peer fell, and `to` fixes this peer's own block range —
    // together they are what the rows' f16 rounding points depend on
    // (docs/architecture.md, Wire format: a reply is identical for the same
    // path). Each cursor carries the peer that ran it, because bit-identity is
    // guaranteed per kernel, not across GPU vendors, so two holders of one
    // range need not agree byte for byte.
    //
    // `mtp` is in it because #mtpCache() addresses the draft head's rows by
    // this same page table, so a page filled without it holds nothing there. It
    // is a hit-rate filter, not a correctness one: row 0's draft reads
    // `cache.mtpH`, which a reused frame inherits, and a wrong draft costs a
    // rejected verify rather than a wrong token.
    #pageKey(h, to) {
        const mine = `${to}@${this.peerId}`;
        const mtp = this.mtp && h.mtp ? 'm' : '-';
        return `${h.hash}:${[...(h.path ?? []), mine].join(',')}:${mtp}`;
    }

    // Keep the pool's content index honest about what this pass did, and
    // content-address a page it completed.
    //
    // `was` is the frame's high-water mark before this pass. Every page from
    // where the pass started is dropped from the index, unconditionally: a
    // rewind, a replay, the job after a rejected verify and a re-sent chunk all
    // write rows that are already there, and the MTP draft chain writes rows of
    // its own from a second submit. Dropping a superset of what any of them
    // could have touched is a few array reads, and it stays right when a new
    // kernel writes somewhere this method has never heard of.
    //
    // A page is indexed only when the pass appended exactly at the mark and
    // ended on a page boundary, so `hash` names exactly the ids the context
    // holds up to that point. Never from a replay, a verify or a rollback, and
    // never from a range that crosses no block at all (a head-only or
    // embedding-only hop writes no KV).
    //
    // A range crossing a linear_attention block *is* keyed. The page holds
    // the full_attention rows, which are a pure function of the ids and the
    // path either way; what a linear block cannot give back is handled on the
    // read side, where an adopt needs a recurrent snapshot at the same
    // position before probe() will offer the prefix at all.
    //
    // Every whole page the pass completed is keyed, not only its last, with the
    // logical page index in the key. `hash` names the context up to the pass's
    // end, and page `j` within it is the rows at `[j*P, (j+1)*P)` of that
    // context, so the pair names the page's bytes exactly. Keying only the last
    // page would leave the earlier ones unaddressable whenever a chunk is wider
    // than a page (`?pages=16`), which is a prefix that can never be adopted.
    //
    // The rules are deliberately lopsided: a page not indexed costs a
    // recompute, a page indexed wrongly costs wrong tokens and no error.
    #indexPages(plan, was) {
        const { h, T: n, cache, first, last, to } = plan;
        const P = this.pool.pageTokens;
        for (let j = Math.floor(h.past / P); j < cache.owned.length; j++) {
            if (dropIndex(this.pool, pageAt(cache, j))) this.counts.indexDropped++;
        }
        if (!this.share || was !== h.past || first >= last) return undefined;
        if (h.hash === undefined || h.replay || h.rb || h.drafts != null) return undefined;
        const end = h.past + n;
        if (end % P !== 0) return undefined;
        const key = this.#pageKey(h, to);
        // From where the pass started to the last page it completed. Pages
        // below that were completed by an earlier pass and keyed by it; the
        // drop loop above has just cleared every one from here up, so nothing
        // is keyed twice. A pass narrower than a page still completes the page
        // it ends on, which is why this starts where the drop loop does.
        for (let j = Math.floor(h.past / P); j < end / P; j++) {
            const page = pageAt(cache, j);
            if (page === undefined) return undefined;
            putIndex(this.pool, `${key}#${j}`, page);
            this.counts.indexed++;
        }
        // The key this pass keyed its pages under, so a recurrent snapshot of
        // the same prefix is taken under the same one.
        return key;
    }

    // The chunk whose pass keys logical page `j`, and so which of a prompt's
    // hashes names it: the chunk this page's last row falls in. A pass is
    // indexed only when it ends on a page boundary, so with a page wider than
    // a chunk that is the chunk ending at `(j+1)*P`, and with a page narrower
    // than a chunk it is the one chunk the whole page lies inside.
    //
    // Both only mean anything when one of the two divides the other. A page
    // and a chunk that share no boundary never key anything at all, since
    // #indexPages needs `(h.past + n) % P === 0`, so #probe refuses outright.
    #chunkFor(j) {
        return Math.ceil((j + 1) * this.pool.pageTokens / this.chunkTokens) - 1;
    }

    // --- The read side: how far a prefix is held, and the lease on it ---

    // How much of a prompt's prefix this peer already holds, in chunks of
    // `chunkTokens`. The answer is a chunk count and not a page count because peers
    // need not agree on a page size, and the enqueuer knows none of them.
    //
    // Synchronous and not on the GPU queue: a probe that waited behind a
    // prefill would defeat its own purpose, and everything it reads is a Map.
    //
    // The pages it reports are leased — `refs` bumped, so #pagesFor cannot
    // reclaim them and ensurePages will not hand them out — until the adopt
    // consumes the lease or it expires. That is what makes the window between
    // the answer and the prompt's first job safe, instead of a mid-prompt
    // rebuild when an entry is reclaimed inside it.
    probe(h, want) {
        if (this.d.ds) return 0;
        this.#sweepLeases();
        // Resolve the candidate cut without pinning it yet: `to` is part of
        // the page key, and we only pin it in `this.cuts` if this probe
        // actually leases pages.
        const to = this.#planExit(h.s, h.pos, want);
        if (!this.share || !Array.isArray(h.hashes) || !h.hashes.length) return 0;
        // A session with a frame here cannot adopt: adoptPages needs an empty
        // one, and this session already has rows of its own.
        if (this.live.has(h.s)) return 0;
        const first = Math.max(h.pos, 1), last = Math.min(to, this.d.n_layer + 1);
        // A hop that crosses no block writes no KV, so there is nothing to
        // hand over. Mirrors #indexPages, so the index stays self-consistently
        // adoptable.
        if (first >= last) return 0;
        // Whether this hop crosses a block with per-session state: a
        // linear_attention block's recurrent state has no position axis and
        // cannot be paged, and an indexed_attention block's QSA indexer state
        // is per-session beside its paged KV. Either needs a snapshot of the
        // whole state at the answer's position, or the adopting session would
        // run with its full_attention layers warm and the rest empty — wrong
        // tokens and no error.
        let recur = false;
        for (let p = first; p < last && !recur; p++) {
            const kind = this.d.layer_types?.[p - 1] ?? 'full_attention';
            if (kind !== 'full_attention') recur = true;
        }
        const P = this.pool.pageTokens, T = this.chunkTokens;
        if (P % T && T % P) return 0;         // no page boundary is a chunk boundary
        // One lease per session, so a client cannot hold the index down by
        // probing repeatedly, and the pool is never short of frames' worth of
        // leases.
        if (!this.leases.has(h.s) && this.leases.size >= this.sessions) return 0;

        // The longest run of pages from page 0, contiguous: a gap cannot be
        // skipped, because the prompt resumes at one position.
        const pages = [];
        for (let j = 0; ; j++) {
            const i = this.#chunkFor(j);
            if (i >= h.hashes.length) break;
            const key = `${this.#pageKey({ ...h, hash: h.hashes[i] }, to)}#${j}`;
            const phys = this.pool.index.get(key);
            if (phys === undefined) break;
            pages.push(phys);
        }
        // Answer only where a page boundary and a chunk boundary coincide, so
        // the number means the same on this peer and on the enqueuer.
        const span = Math.max(P, T);
        let n = Math.floor(pages.length * P / span) * span / P;

        // With a linear block in range the answer is capped at the deepest
        // position a snapshot exists for, searched down from the pages' own
        // reach: a shallower snapshot is still usable, a deeper one is not.
        // A keyframe is keyed exactly as this prefix's pages are, without the
        // page index: #chunkFor(m - 1)'s hash names the context up to m pages,
        // so the key fixes the position and the two sides cannot drift.
        const snapKey = (m) => this.#pageKey({ ...h, hash: h.hashes[this.#chunkFor(m - 1)] }, to);
        // With a linear block in range the pages are only half the state, and
        // the other half exists as a copy only at a keyframe. So the answer is
        // the deepest keyframe at or below what the pages reach — the prompt
        // re-feeds the chunks above it, at most SNAP_EVERY of them.
        //
        // Every keyframe found is leased, not only the deepest: the enqueuer
        // acts on the minimum over the whole path, so another peer may cut this
        // prefix shorter, and the adopting job carries no hashes to look a
        // shallower one up with later.
        const snaps = new Map();
        if (recur) {
            const KF = this.snapEvery * T;           // tokens between keyframes
            let deepest = 0;
            for (let at = Math.floor(n * P / KF) * KF; at >= KF; at -= KF) {
                if (at % P !== 0) continue;          // not a page boundary here
                const m = at / P;
                const snap = this.#snapFor(snapKey(m));
                if (!snap) continue;
                snaps.set(m, snap);
                deepest ||= m;
            }
            if (!deepest) return 0;
            n = deepest;
        }
        if (!n) return 0;

        this.#exit(h.s, h.pos, to);
        this.#lease(h.s, pages.slice(0, n), snaps, recur);
        this.counts.probed++;
        return n * P / T;
    }

    // Whether this peer already holds a prompt's first page behind the cut
    // `to`. route.js's plan() reads it so prefix affinity is an input to the
    // Join rule it already has, rather than a second rule beside it.
    hasPrefix(h, to) {
        if (this.d.ds) return false;
        if (!this.share || !Array.isArray(h.hashes) || !h.hashes.length) return false;
        const i = this.#chunkFor(0);
        if (i >= h.hashes.length) return false;
        return this.pool.index.has(`${this.#pageKey({ ...h, hash: h.hashes[i] }, to)}#0`);
    }

    // --- Shared prefix snapshots of the recurrent state ---

    // The snapshot a prefix key names, counting the hit, or undefined.
    #snapFor(key) {
        const snap = this.snaps.get(key);
        if (snap) { snap.hits++; snap.at = performance.now(); }
        return snap;
    }

    // A set of per-linear-block recurrent buffers to snapshot into: a free
    // one, or the lowest-ranked snapshot nothing holds, or a new allocation.
    // Null when there is no room, which is not an error — the prefix simply
    // stays unshared and the next prompt feeds it in full.
    //
    // Ranked by hits, like a cache: a prefix used often outranks one used once.
    // `leased` holds an entry a probe has already promised.
    //
    // A recent entry is dropped before a keyframe, however well ranked. The two
    // classes answer different questions — recent ones serve a session running
    // right now, keyframes one that starts minutes later — and writing an entry
    // per chunk would otherwise evict every keyframe within a few chunks and
    // leave a late session nothing to adopt.
    async #snapSlot() {
        if (this.snaps.size >= this.snapSlots) {
            const pick = (keyframe) => {
                let worst = null, low = null;
                for (const [k, snap] of this.snaps) {
                    if (snap.leased || !!snap.keyframe !== keyframe) continue;
                    if (!low || snap.hits < low.hits
                        || (snap.hits === low.hits && snap.at < low.at)) { worst = k; low = snap; }
                }
                return [worst, low];
            };
            let [worst, low] = pick(false);
            if (!low) [worst, low] = pick(true);
            if (!low) return null;
            this.snaps.delete(worst);
            low.hits = 0;
            low.rows = null;
            low.keyframe = false;
            low.ready = false;
            return low;
        }
        const { device } = this;
        const gen = this.layoutGen;
        device.pushErrorScope?.('out-of-memory');
        const layers = [];
        let bytes = 0;
        // Sized like a session frame's, so #copyRecurrent's whole-buffer
        // copies line up.
        const frameMax = this.maxPages * this.pageTokens;
        for (let i = 0; i < this.blocks; i++) {
            const kind = this.d.layer_types?.[this.blockLo + i] ?? 'full_attention';
            if (kind === 'linear_attention') {
                const ple = this.d.ple?.layer === this.blockLo + i;
                layers.push(makeRecurrentState(device, this.d, ple));
                bytes += recurrentStateBytes(this.d) + (ple ? pleRingBytes(this.d) : 0);
            } else if (kind === 'indexed_attention') {
                layers.push(makeQsaState(device, this.d, frameMax));
                bytes += qsaStateBytes(this.d, frameMax);
            } else {
                layers.push(null);
            }
        }
        const oom = await device.popErrorScope?.();
        if (oom || this.layoutGen !== gen) {
            for (const rc of layers) if (rc) for (const b of stateBufs(rc)) rc[b].destroy();
            return null;
        }
        return { layers, bytes, hits: 0, at: 0, leased: 0, keyframe: false,
                 rows: null, ready: false };
    }

    // Copy a session's per-session state (recurrent and QSA indexer entries
    // alike) into a snapshot, or a snapshot back into a session's. Whole
    // buffers, whose sizes are read off the buffers themselves, so there is
    // no geometry to get wrong — the same shape as model.js's
    // snapSpec/restoreSpec, outside a pass because nothing else of this
    // session runs until its next job.
    #copyRecurrent(from, to, label) {
        const enc = this.device.createCommandEncoder({ label });
        for (let i = 0; i < to.length; i++) {
            const src = from[i], dst = to[i];
            if (!src || !dst) continue;
            for (const b of stateBufs(dst)) enc.copyBufferToBuffer(src[b], 0, dst[b], 0, dst[b].size);
        }
        this.device.queue.submit([enc.finish()]);
    }

    // A frame's per-session state entries by local block: the recurrent state
    // of a linear_attention block, or the QSA indexer state of an
    // indexed_attention one. What snapshots copy and adoption restores.
    #stateLayers(cache) {
        return cache.recurrent.map((rc, i) => rc ?? cache.qsa?.[i] ?? null);
    }

    // Keep what this pass produced, under the key its pages were keyed by, so a
    // chunk of the same prefix costs no pass at all. Called where a page is
    // keyed, so every rule #indexPages applies to a page applies here too.
    //
    // Written at every chunk, not only where a probe asked: the recurrent state
    // is overwritten as the prompt feeds, so a copy has to be taken on the way
    // past. An entry on a SNAP_EVERY boundary is a keyframe and is kept for a
    // session that starts later; the rest are a recent window, which is what
    // lets sessions running at the same time serve each other.
    //
    // The rows are filled in by #finish, which is where the f16 bits exist. A
    // dense checkpoint keeps no state and still serves.
    async #remember(cache, key, end) {
        const have = this.snaps.get(key);
        if (have) { have.at = performance.now(); return have; }
        const slot = await this.#snapSlot();
        if (!slot) return undefined;
        slot.keyframe = end % (this.snapEvery * this.chunkTokens) === 0;
        slot.at = performance.now();
        const state = this.#stateLayers(cache);
        if (state.some(Boolean)) {
            this.#copyRecurrent(state, slot.layers, `prefix state ${key}`);
            this.counts.snapped++;
        }
        this.snaps.set(key, slot);
        return slot;
    }

    // Everything the snapshots held. Called where the block layout changes: a
    // snapshot's layers are indexed by local block, so none of them lines up
    // any more. Leases are swept first so no adopting job can read a destroyed
    // snapshot buffer.
    #snapClear() {
        this.#sweepLeases(true);
        for (const snap of this.snaps.values()) {
            for (const rc of snap.layers) if (rc) for (const b of stateBufs(rc)) rc[b].destroy();
        }
        this.snaps.clear();
    }

    // Everything this chunk needs to be answered without a pass: the pages its
    // rows are in, the recurrent state as it stood after it, and the rows it
    // handed on. Undefined when any of the three is missing, which is the
    // ordinary case and not an error.
    //
    // The key is a chain hash over the whole prefix, not this chunk alone
    // (#pageKey), so an entry under it was produced by a job fed identical ids
    // through identical cuts: its pages, its state and its rows are the ones
    // this job would have computed.
    #reused(h, cache, to, T) {
        if (!this.share || h.hash === undefined || !h.fill) return undefined;
        if (h.replay || h.rb || h.drafts != null) return undefined;
        const P = this.pool.pageTokens;
        const end = h.past + T;
        if ((cache.hi ?? 0) !== h.past) return undefined;
        // The chunk has to cover whole pages, start included: a chunk narrower
        // than a page shares one with its neighbours, and this session has
        // already written its own rows into that page. In production
        // PAGE_TOKENS and T_MAX are both 64, so every chunk is exactly a page.
        if (h.past % P !== 0 || end % P !== 0) return undefined;
        // Those pages must be exactly the ones the frame is about to append, or
        // the table would end up out of order — and they must all fit, so
        // taking them cannot fail halfway and leave the frame holding half a
        // chunk.
        if (cache.owned.length !== h.past / P) return undefined;
        if (end / P > cache.maxPages) return undefined;
        const key = this.#pageKey(h, to);
        const entry = this.snaps.get(key);
        // `ready` is set once #finish has put this chunk's rows in, or settled
        // that it hands none on. An entry written this pass but not yet
        // finished cannot answer another job.
        if (!entry?.ready) return undefined;
        // A checkpoint with linear blocks needs the state; a dense one has none
        // to need.
        if (cache.recurrent.some(Boolean) && !entry.layers.some(Boolean)) return undefined;
        const pages = [];
        for (let j = h.past / P; j < end / P; j++) {
            const phys = this.pool.index.get(`${key}#${j}`);
            if (phys === undefined) return undefined;
            pages.push(phys);
        }
        return { entry, pages };
    }

    // The pages this job may adopt, or null if it may not.
    //
    // `h.adopt` is the minimum over the whole path, which can be shorter than
    // what this peer's own probe found, so only the first `adopt` chunks of the
    // lease are taken. The header names no pages at all: a count larger than
    // the lease, or one with no lease behind it, is refused rather than reused
    // from pages nobody promised.
    #adoptable(h) {
        const lease = this.leases.get(h.s);
        if (!lease || performance.now() - lease.at >= this.leaseMs) return null;
        const want = h.adopt * this.chunkTokens / this.pool.pageTokens;
        if (!Number.isInteger(want) || want < 1 || want > lease.pages.length) return null;
        if (h.past !== h.adopt * this.chunkTokens) return null;
        // With a linear block in range the pages are only half the state: the
        // recurrent side has to come from a snapshot at exactly this position,
        // or the session would run with its full_attention layers warm and its
        // recurrent ones empty.
        const snap = lease.snaps?.get(want);
        if (lease.recur && !snap) return null;
        return { pages: lease.pages.slice(0, want), snap };
    }

    #lease(session, pages, snaps = new Map(), recur = false) {
        this.#unlease(session);
        refPages(this.pool, pages);
        // A snapshot under lease is not reclaimed by #snapSlot, for the same
        // reason a leased page is not reclaimed by #pagesFor: the probe has
        // already promised it.
        for (const snap of snaps.values()) snap.leased++;
        this.leases.set(session, { pages, snaps, recur, at: performance.now() });
    }

    // Drop one session's lease, if it has one. Returns whether it did.
    #unlease(session) {
        const lease = this.leases.get(session);
        if (!lease) return false;
        this.leases.delete(session);
        unrefPages(this.pool, lease.pages);
        for (const snap of lease.snaps?.values() ?? []) snap.leased--;
        if (!this.live.has(session) && !this.waiting.some((j) => j.h.s === session)) {
            this.cuts.delete(session);
        }
        return true;
    }

    // Drop cut entries with no live frame, active lease, pending job, or
    // waiting job so `this.cuts` stays bounded.
    #sweepCuts() {
        if (!this.cuts.size) return;
        for (const s of this.cuts.keys()) {
            if (s === WARMUP || this.live.has(s) || this.leases.has(s)
                || this.pending.has(s) || this.waiting.some((j) => j.h.s === s)) continue;
            this.cuts.delete(s);
        }
    }

    // Leases nobody came back for. Swept where pages are wanted rather than on
    // a timer, since that is the only place an unconsumed one costs anything.
    // `all` drops every lease however new: a live session that cannot get a
    // page beats a probe that may never turn into a prompt.
    #sweepLeases(all = false) {
        let freed = false;
        if (this.leases.size) {
            const now = performance.now();
            for (const [session, lease] of [...this.leases]) {
                if (all || now - lease.at >= this.leaseMs) freed = this.#unlease(session) || freed;
            }
        }
        this.#sweepCuts();
        return freed;
    }

    // Everything the index held. Called where a claim grows: the page gains a
    // layer it holds nothing for, so no page is what its key says any more.
    #indexClear() {
        this.counts.indexDropped += this.pool.index.size;
        this.pool.index.clear();
        this.pool.byPage.fill(null);
    }

    // The rows handed downstream at `at`, kept for a replay. Rows are stored
    // at their absolute position, so a job at a lower `past` (after a rewind)
    // overwrites the same rows it overwrites in the downstream KV caches, and
    // `len` is set to match.
    //
    // Allocated on first use and doubled from LOG_CHUNK up to `nMax`, so a
    // short chat uses little host RAM. Rows are half bits, as sent.
    #log(s, at, past, rows) {
        if (s === WARMUP) return;              // a warm-up hands its rows to nobody
        const H = rowWidth(this.d);            // the boundary row: every hc stream
        let boundaries = this.logs.get(s);
        let log = boundaries?.get(at);
        // A boundary log must be contiguous from position 0: route.js replays
        // rows [0, upto) to a replacement peer. A prefix-adopted session starts
        // at past > 0 with no prior rows here; recording past log.len would
        // leave [0, past) zero-filled and replay zeros on local repair.
        if (past > (log?.len ?? 0)) return;
        if (!boundaries) this.logs.set(s, boundaries = new Map());
        if (!log) {
            const cap = Math.min(LOG_CHUNK, this.nMax);
            boundaries.set(at, log = { rows: new Uint16Array(cap * H), len: 0 });
        }

        const need = past + rows.length / H;
        if (need * H > log.rows.length) {
            let cap = log.rows.length / H;
            while (cap < need) cap = Math.min(this.nMax, cap * 2);
            const grown = new Uint16Array(cap * H);
            grown.set(log.rows);               // rows are at absolute positions
            log.rows = grown;
        }
        log.rows.set(rows, past * H);
        log.len = need;
    }

    // Run queued jobs, as one pass where they can share one. Each is prepared
    // in turn. One that cannot run (no frame yet, a cold cache, a bad header)
    // leaves the batch the way it would fail a pass of its own, and the rest
    // run. Jobs that leave at different positions run as separate passes.
    async #runJobs(jobs) {
        let t0 = performance.now(), c0 = counters();
        const groups = new Map();
        // Coalesced prefill chunks (#coalesce) chain: chunk c+1's rows start
        // where chunk c's end, and both run in one pass, so #checkFed must
        // count c's rows as fed when it checks c+1. `ends` tracks each
        // session's chain through this jobs list; a chunk that fails #prepare
        // breaks its session's chain, so the ones behind it refuse as cold
        // instead of running over missing rows.
        const ends = new Map();
        let fillGroup = 0;
        for (const job of jobs) {
            const h = job.h;
            const chainFrom = h.fill && ends.get(h.s) === h.past ? h.past : null;
            let plan;
            try { plan = await this.#prepare(job.h, job.hidden, job.want, chainFrom, job.ple, job.side); } catch (err) {
                this.#failed(job, err);
                ends.delete(h.s);
                continue;
            }
            if (h.fill) ends.set(h.s, h.past + h.n);
            // A chunk another session already computed is answered here: it
            // joins no pass, and #timed never sees it, since a service time of
            // nothing would have this peer report itself as faster than it is
            // and route.js balances on that.
            if (plan.reused) {
                const { at, to, T, h } = plan;
                // `reused: true` so the enqueuer can report the tokens it did
                // not have to pay for. It asked for them and sent the job, so
                // nothing it already counts can show this: `cached` and
                // `shared` are both work it decided not to send, and this is
                // work this peer decided not to run. route.js ands it down the
                // path and reports it next to `shared`.
                if (plan.filling) {
                    job.resolve({ at: to, filled: true, reused: true, phases: {} });
                } else {
                    const rows = plan.reused.rows;
                    this.#log(h.s, to, h.past, rows);
                    job.resolve({ at: to, hidden: rows, reused: true, phases: {} });
                }
                void at; void T;
                continue;
            }
            // Non-chaining fill chunks must not share a pass (each chunk may
            // exceed `batchRows` or run with `this.seg === null`).
            const tag = plan.h.fill ? `:f${chainFrom === null ? ++fillGroup : fillGroup}` : '';
            const key = `${plan.to}:${plan.head}:${plan.filling}:${plan.spent}${tag}`;
            if (!groups.has(key)) groups.set(key, []);
            groups.get(key).push({ job, plan });
        }
        for (const group of groups.values()) {
            let results;
            try {
                results = await this.#pass(group.map((g) => g.plan), group.map((g) => g.job.queuedAt), t0, c0);
            } catch (err) {
                for (const { job } of group) this.#failed(job, err);
                continue;
            } finally {
                t0 = performance.now();
                c0 = counters();
            }
            group.forEach(({ job }, i) => {
                if ('err' in results[i]) this.#failed(job, results[i].err);
                else job.resolve(results[i].value);
            });
        }
    }

    #failed(job, err) {
        if (err === WAIT) this.#park(job);
        else job.reject(err);
    }

    // Check a job and get its session ready to run: the cut, the frame, the
    // rows each block holds, the replay slot, the KV pages. Throws before
    // anything changes if the job cannot run. Returns what #pass needs.
    async #prepare(h, hidden, want, chainFrom = null, ple = null, side = null) {
        if (this.d.ds) return this.#dsPrepare(h, hidden, want, ple, side);
        const { d } = this;
        const T = h.n, H = rowWidth(d);

        // When this peer last ran a non-warm-up job. engine.js's #growClaim()
        // backs off while jobs are arriving.
        if (h.s !== WARMUP) this.lastJobAt = performance.now();

        // Routing should not send a job to a peer that cannot advance it. This
        // check stops a stale route being answered from the wrong part of the
        // KV cache.
        const at = h.pos;
        if (!this.holds(at)) {
            throw new Error(`position ${at} is not held here ` +
                `(this peer has ${this.lo}–${this.have - 1})`);
        }
        // Where this job leaves. Resolved without mutating `this.cuts` until
        // header validation and frame admission succeed.
        const to = this.#planExit(h.s, at, want);
        const end = to === positions(d.n_layer);
        // A replay only rewrites KV rows; its output is not used. At the end
        // of the line it runs no LM head, reads nothing back and samples
        // nothing. Before the end it is an ordinary job, handed on with the
        // flag set so it rebuilds the caches down the line.
        // A prefill chunk other than the prompt's last (`fill`) only fills
        // caches too. At the end of the line it runs no LM head and samples
        // nothing, but keeps the MTP head's state, and route.js answers it.
        const filling = end && !h.replay && !!h.fill;
        const head = end && !h.replay && !h.fill;
        const spent = end && !!h.replay;
        if (h.fill && h.drafts != null) throw new Error('a prefill chunk cannot carry drafts');
        // The header came from another peer. `n` sizes every scratch write and
        // `ids` goes into the embedding gather, so a job that does not fit the
        // buffers is refused before it reaches the GPU.
        if (!Number.isInteger(T) || T < 1 || T > this.tMax) {
            throw new Error(`a job of ${T} tokens is outside 1–${this.tMax}`);
        }
        if (!Number.isInteger(h.past) || h.past < 0) throw new Error(`past ${h.past} is not a position`);
        if (h.past + T > this.nMax) throw new Error(`context ${h.past + T} exceeds ${this.nMax}`);

        // Only a job entering at position 0 carries ids, since position 0 is
        // the embedding gather. A job entering anywhere else carries the
        // residual stream. That includes the embedding's holder, when an
        // overlapping peer upstream handed off inside this range.
        const gather = at === 0;
        // Only the count and type are checked. WebGPU clamps the gather's
        // reads, so an id past the vocabulary gives a wrong answer, not an
        // out-of-bounds read.
        if (gather && !(Array.isArray(h.ids) && h.ids.length === T &&
                        h.ids.every((id) => Number.isInteger(id) && id >= 0))) {
            throw new Error(`a job at position 0 needs ${T} token ids`);
        }
        if (!gather && hidden?.length !== T * H) {
            throw new Error(`payload is ${hidden?.length ?? 0} floats, expected ${T * H}`);
        }
        // Rows from another peer or a boundary log are half bits (f16.js).
        if (hidden instanceof Uint16Array) hidden = fromF16(hidden);
        // A verify job: its ids are the last sampled token and the drafts.
        const drafts = h.drafts ?? null;
        const verify = drafts !== null && h.s !== WARMUP && !h.replay;
        if (drafts !== null && !(Array.isArray(drafts) && drafts.length >= 1
                && drafts.length === T - 1 && T <= SPEC_COLS
                && drafts.every((id) => Number.isInteger(id) && id >= 0))) {
            throw new Error(`a verify job needs 1–${SPEC_COLS - 1} draft ids, one fewer than its ${T} tokens`);
        }
        // `adopt` is the chunk count a probe answered for this session, taken
        // from the lease that probe left here. A session that already has a
        // frame ignores it: that is a first chunk re-sent by a repair, and the
        // cache it continues is its own.
        let adopting = null;
        if (h.adopt > 0 && h.s !== WARMUP && !this.live.has(h.s)) {
            adopting = this.#adoptable(h);
            if (!adopting) {
                // Refused for capacity, not as a cold cache: nothing repairs or
                // rebuilds a `busy`, where a cold refusal here would have the
                // enqueuer rebuild the very prefix the adopt was skipping.
                this.counts.adoptRefused++;
                throw this.#atCapacity('adopted pages', h.s);
            }
        }
        const cache = this.#cacheFor(h.s, h.past, adopting);
        // The block positions this job runs: from the cursor (or position 1,
        // if the cursor is the embedding) up to the session's cut or the head,
        // whichever is first.
        const first = Math.max(at, 1), last = Math.min(to, d.n_layer + 1);
        // An adopted prefix is rows, not a fed count: seed one so #checkFed
        // sees a cache that reaches this job's `past`. Only the blocks this job
        // crosses, not every block — a session can enter an overlapping peer at
        // two cursors whose ranges advance independently, which is why
        // `cache.hi` exists at all.
        if (adopting) for (let p = first; p < last; p++) cache.fed.set(p - 1, h.past);
        // Once a page can be held by two frames, a rewrite below the frame's
        // high-water mark would scribble on rows another chat is reading, and
        // #checkFed's full-attention branch permits exactly that. A replay
        // re-feeds rows from the boundary log, which are the same bytes by
        // construction (docs/architecture.md, Wire format), so only a rewind or
        // a rollback can do harm. Refused as cold, which rebuilds: copying the
        // page instead is much more code, and a rewind only trims a stop
        // sequence off the end of a reply, far above any shared prefix.
        if (h.s !== WARMUP && !h.replay && h.past < (cache.hi ?? 0)) {
            const P = this.pool.pageTokens;
            for (let j = Math.floor(h.past / P); j < cache.owned.length; j++) {
                if (this.pool.refs[pageAt(cache, j)] > 1) {
                    throw this.#cold(h.s, `session ${h.s} would rewrite page ${j}, which ` +
                        'another chat holds');
                }
            }
        }
        const { reset, keep } = h.s === WARMUP ? { reset: [], keep: null }
            : this.#checkFed(h.s, cache, at, last, h.past, !!h.auto, !!h.rb, chainFrom);
        // The replay slot, when a linear_attention block here snapshots (a
        // verify) or rolls back (the job after one). Leased before anything
        // changes, so a `nospec` refusal leaves the session as it was.
        let linear = false;
        for (let p = first; p < last; p++) {
            if (cache.recurrent[p - 1 - this.blockLo]) { linear = true; break; }
        }
        let slot = null;
        if (linear && keep !== null) {
            slot = this.specLive.get(h.s);
            if (!slot) {
                this.counts.cold++;
                throw new Error(`session ${h.s} has no replay data here to roll back`);
            }
        }
        if (linear && verify) slot = await this.#specSlot(h.s);
        const spec = slot ? { replay: slot.layers, snap: verify, keep } : null;
        // Before any dispatch: scatter_kv writes rows h.past .. h.past+T-1, so
        // their pages must be allocated and in the table. The warm-up cache is
        // contiguous and not pooled.
        // The MTP head writes its own rows past the job's: the drafts it
        // chains after the sample.
        const mtp = (head || filling) && !!this.mtp && !!h.mtp && h.s !== WARMUP;
        // Another session has already computed this exact chunk: take its
        // pages, its recurrent state and its rows, and run no pass. Decided
        // here because #pagesFor below would otherwise take a fresh page for
        // rows that already exist, and then this one would have to give it
        // back.
        const reuse = h.s === WARMUP ? undefined : this.#reused(h, cache, to, T);
        if (reuse) {
            // #reused checked the table has room for all of them, so none of
            // these can fail partway and leave the frame holding half a chunk.
            for (const phys of reuse.pages) takePage(this.device, this.pool, cache, phys);
            for (let p = first; p < last; p++) cache.fed.set(p - 1, h.past + T);
            cache.hi = h.past + T;
            if (reuse.entry.layers.some(Boolean)) {
                this.#copyRecurrent(reuse.entry.layers, this.#stateLayers(cache), `reused state ${h.s}`);
            }
            reuse.entry.hits++;
            reuse.entry.at = performance.now();
            this.counts.reused++;
            this.counts.reusedPages += reuse.pages.length;
            this.#exit(h.s, at, to);
            return { h, at, to, T, cache, reused: reuse.entry, filling };
        }
        if (h.s !== WARMUP) {
            this.#pagesFor(h.s, cache, mtp && head ? Math.min(this.nMax, h.past + T + SPEC_COLS) : h.past + T);
        }
        const fill = mtp && Array.isArray(h.ids) && h.ids.length === T;

        // The rows the head samples (the last, or every row of a verify) and
        // the sampler settings of each. The GPU selects each row's raw top M
        // logits (sampling.js candidatesFor), and only those are read back.
        // null M: some row needs the whole row (temp > 0 with no top-k).
        const sampled = head && !spent ? (verify ? T : 1) : 0;
        const optsOf = (i) => (i === 0 ? h.opts : (h.rowOpts?.[i - 1] ?? h.opts));
        let M = sampled ? 0 : null;
        for (let i = 0; i < sampled && M !== null; i++) {
            const m = candidatesFor(optsOf(i), d.vocab);
            M = m === null ? null : Math.max(M, m);
        }
        // The PLE block's injection needs one n-gram embedding per row
        // (model.js pleInject), fetched by route.js from the ids. A warm-up
        // runs on zeros; a replay cannot reach here (route.js refuses a
        // replay entering below the PLE block, and the enqueuer rebuilds).
        const pleAt = d.ple ? d.ple.layer + 1 : -1;
        const needPle = pleAt >= 0 && at <= pleAt && pleAt < to;
        if (needPle && h.s !== WARMUP && ple?.length !== T * d.ple.embed_dim) {
            throw new Error(`the PLE block at ${pleAt} needs ${T} n-gram rows `
                + `(got ${ple?.length ?? 0} values)`);
        }
        this.#exit(h.s, at, to);
        return { h, hidden, T, at, to, first, last, head, filling, spent, gather, verify, drafts,
                 cache, reset, spec, mtp, fill, sampled, optsOf, M,
                 ple: needPle ? (h.s === WARMUP ? new Float32Array(T * d.ple.embed_dim) : ple)
                              : null };
    }

    // Encode, submit and read back one pass for prepared jobs that enter at
    // the same cursor and leave at the same cut. Their rows are packed in
    // order from row 0 (see model.js blockSegs). Returns one { value } or
    // { err } per job.
    async #pass(plans, queued, t0, c0) {
        if (this.d.ds) return this.#dsPass(plans, queued, t0, c0);
        const { device, d, scratch: s } = this;
        const H = d.hidden, RW = rowWidth(d);
        const one = plans.length === 1;
        const { h: h0, at, to, first, last, head, filling, spent, gather } = plans[0];
        let T = 0, sampled = 0;
        for (const p of plans) {
            p.rowOff = T;
            p.sampledOff = sampled;
            T += p.T;
            sampled += p.sampled;
        }
        // Rows sampled in one pass share a top-M: the largest any row needs,
        // or the whole row if any needs it.
        let M = sampled ? 0 : null;
        for (const p of plans) {
            if (!p.sampled) continue;
            M = M === null || p.M === null ? null : Math.max(M, p.M);
        }
        const topk = M ? this.#topkBuffers() : null;
        let picked = null;
        const ms = this.mtpScratch;
        if (one && plans[0].fill) device.queue.writeBuffer(ms.mtpIds, 0, Float32Array.from(h0.ids));
        else if (plans.some((p) => p.fill)) {
            for (const p of plans) {
                if (p.fill) device.queue.writeBuffer(this.mtpBatchIds, p.rowOff * F32, Float32Array.from(p.h.ids));
            }
        }

        // writeBuffer is ordered on the queue, so these are applied before the
        // command buffer below runs.
        if (gather) device.queue.writeBuffer(this.ids, 0, Float32Array.from(plans.flatMap((p) => p.h.ids)));
        else for (const p of plans) device.queue.writeBuffer(s.x, p.rowOff * RW * F32, p.hidden);
        for (const p of plans) {
            if (!p.ple) continue;
            device.queue.writeBuffer(s.pleRows, p.rowOff * d.ple.embed_dim * F32, p.ple);
            if (p.h.s !== WARMUP) this.counts.pleRows += p.T * (d.ple.ngram_size - 1)
                * d.ple.heads_per_ngram;
        }

        // GPU timing requested by the enqueuer (gpuprof.js). Not for a replay
        // or a warm-up: neither produces a token. A job asking for it runs
        // alone. Not under expert offload either: a cut splits the pass
        // across encoders and the profiler spans one.
        const prof = !one || h0.replay || h0.s === WARMUP || this.experts
            ? null : makeGpuProf(device, h0.prof);

        // Collapse consecutive chaining segments of the same session (coalesced
        // prefill chunks) into one segment so attention, recurrence and PLE
        // stay on the zero-copy single-segment path in `this.scratch` (sized to
        // `tMax`), rather than copying through `this.seg` (sized to `batchRows`,
        // or null when batching is disabled).
        const segs = [];
        for (const p of plans) {
            const prev = segs[segs.length - 1];
            if (prev && prev.cache === p.cache && p.h.past === prev.T_past + prev.n
                && !p.spec && !prev.spec) {
                prev.n += p.T;
            } else {
                segs.push({ cache: p.cache, T_past: p.h.past, n: p.T, rowOff: p.rowOff, spec: p.spec });
            }
        }
        const lbl = `positions ${at}–${to - 1}`;
        let enc = device.createCommandEncoder({ label: lbl });
        // Clear recurrent state that holds rows when the job restarts from
        // `past` 0 (see #checkFed), before the pass that reads it.
        for (const p of plans) {
            for (const rc of p.reset) {
                for (const buf of stateBufs(rc)) enc.clearBuffer(rc[buf]);
            }
        }
        // One compute pass for the whole hop — except at a layer whose
        // experts are offloaded, where #cut ends the pass, submits, reads the
        // routing back and resumes on a fresh encoder, so `enc`/`pass` rotate
        // mid-loop. Without a store this is withPass() unrolled: the same one
        // encoder, one pass, one submit as ever.
        let pass = prof ? prof.pass(enc, lbl) : enc.beginComputePass({ label: lbl });
        try {
            prof?.at('embed');
            if (gather) {
                // Gathered, hc-expanded when the checkpoint has streams, and
                // rounded as block() rounds its output, so the embedding's
                // rows are the same f16 values whoever holds the next block.
                embedExpand(device, pass, d, this.w, s, this.ids, T);
            }

            // `w.layers` and the cache are both indexed from `blockLo`:
            // position `p` is block `p - 1`, which is layer `p - 1 - blockLo`.
            for (let p = first; p < last; p++) {
                const layer = p - 1 - this.blockLo;
                if (this.experts?.held(layer)) {
                    // The cut: attention and routing on the current pass, then
                    // read the selection back and resume with the experts half
                    // on the store's buffers. blockAttnSegs + moeFfnRoute +
                    // moeFfnExperts + blockRound is exactly blockSegs for a
                    // MoE layer (model.js).
                    blockAttnSegs(device, pass, d, this.w, layer, segs, s, this.seg);
                    moeFfnRoute(device, pass, d, this.w.layers[layer], s, T);
                    pass.end();
                    pass = null;
                    ({ enc, pass } = await this.#cut(enc, layer, T, plans, lbl));
                    blockRound(device, pass, d, s, T);
                    continue;
                }
                prof?.at(this.w.layers[layer].kind === 'linear_attention' ? 'linear' : 'full');
                blockSegs(device, pass, d, this.w, layer, segs, s, this.seg);
            }

            // Sample when the cut reaches the end of the line. A peer that
            // holds the head can stop before it for a session whose cut is
            // earlier.
            //
            // A verify samples every row. Any other job samples only its last,
            // so the head runs on that row alone. `s.down` is free once the
            // blocks have run. A batch gathers every job's sampled rows there.
            if (head) {
                prof?.at('head');
                // The sampled rows are gathered at full boundary width;
                // under hc they land in the staging buffer the collapse
                // reads (s.down is single-stream).
                const stagebuf = d.hc ? s.hcHead : s.down;
                let src = s.x;
                if (one) {
                    if (!plans[0].verify && T > 1) {
                        copyF32(device, pass, s.x, stagebuf, RW, (T - 1) * RW, 0);
                        src = stagebuf;
                    }
                } else {
                    for (const p of plans) {
                        copyF32(device, pass, s.x, stagebuf, p.sampled * RW,
                                (p.rowOff + p.T - p.sampled) * RW, p.sampledOff * RW);
                    }
                    src = stagebuf;
                }
                endNorm(device, pass, d, this.w, s, src, sampled);
                matmulNobias(device, pass, s.h, this.w.lm_head ?? this.w.wte,
                             s.logits, sampled, H, d.vocab);
                if (topk) picked = topkRows(device, pass, s.logits, sampled, d.vocab, M,
                                            topk.a, topk.b, 0);
            }
            // The MTP layer's KV for this job's positions. Row r pairs the
            // token at past + r with the trunk's hidden state at past + r - 1:
            // the session's kept row for r = 0, this job's rows after.
            for (const p of plans) {
                if (!p.fill) continue;
                const off = p.rowOff * H;
                if (!one) copyF32(device, pass, this.mtpBatchIds, ms.mtpIds, p.T, p.rowOff, 0);
                copyF32(device, pass, p.cache.mtpH, ms.mtpIn, H);
                if (p.T > 1) copyF32(device, pass, s.x, ms.mtpIn, (p.T - 1) * H, off, H);
                mtpBlock(device, pass, d, this.mtp, this.#mtpCache(p.cache), ms, ms.mtpIn,
                         ms.mtpIds, p.T, p.h.past);
                // A prefill chunk samples nothing, so #mtpAfter does not run.
                // Its last row is the next job's row 0.
                if (filling) copyF32(device, pass, s.x, p.cache.mtpH, H, off + (p.T - 1) * H, 0);
            }
        } finally {
            pass?.end();
        }

        // The readback copy is on the same encoder, outside the pass, in the
        // same submit. A job that ends at the head reads back the logits rows
        // it sampled (or their top M). A prefill chunk at the end reads back
        // nothing. Any other job reads back the hidden state.
        const rowBytes = d.vocab * F32;
        const bytes = topk ? sampled * M * 8 : head ? sampled * rowBytes : T * RW * F32;
        const readback = topk ? topk.readback : head && sampled > 1 ? this.#verifyReadback() : s.readback;
        if (topk) {
            enc.copyBufferToBuffer(picked, 0, readback, 0, bytes);
        } else if (!spent && !filling) {
            enc.copyBufferToBuffer(head ? s.logits : s.x, 0, readback, 0, bytes);
        }
        prof?.finish(enc);
        const cmd = enc.finish();
        const t1 = performance.now();
        device.queue.submit([cmd]);
        const t2 = performance.now();
        if (!one) {
            this.counts.batched++;
            this.counts.batchedJobs += plans.length;
        }
        // Prefixes to snapshot once the readback below has confirmed the pass.
        // For a session with per-session state (recurrent/QSA), only the last
        // plan of that session in this pass sees the cache's state at its own
        // `h.past + n`; earlier coalesced chunks would snapshot future state
        // from the end of the pass. Their KV pages are still indexed above.
        const lastOf = new Map();
        for (const plan of plans) if (plan.h.s !== WARMUP) lastOf.set(plan.cache, plan);
        const toSnap = [];
        for (const plan of plans) {
            const { h, T: n, cache, verify, first: f, last: l } = plan;
            if (h.s === WARMUP) continue;
            const was = cache.hi ?? 0;
            cache.hi = h.past + n;
            for (let p = f; p < l; p++) {
                cache.fed.set(p - 1, h.past + n);
                if (verify) cache.specAt.set(p - 1, { base: h.past, n });
                else cache.specAt.delete(p - 1);
            }
            const key = this.#indexPages(plan, was);
            if (key !== undefined && (plan === lastOf.get(cache) || !this.#stateLayers(cache).some(Boolean))) {
                toSnap.push([plan, key, h.past + n]);
            }
        }

        // A replay that reached the end returns neither a token nor a hidden
        // state. route.js uses that to tell the three cases apart.
        if (spent) return plans.map(() => ({ value: { at: to } }));

        // The timestamps are mapped in parallel with the readback, so
        // profiling adds no latency. The readback is read first. A prefill
        // chunk at the end waits for the GPU instead, so jobs still run one
        // at a time.
        const [rbRes, profRes] = await Promise.allSettled([
            filling ? device.queue.onSubmittedWorkDone()
                    : readback.mapAsync(GPUMapMode.READ, 0, bytes),
            prof?.map(),
        ]);
        const rbMapped = !filling && rbRes.status === 'fulfilled';
        if (rbRes.status === 'rejected' || profRes.status === 'rejected') {
            if (rbMapped) readback.unmap();
            throw rbRes.status === 'rejected' ? rbRes.reason : profRes.reason;
        }
        const t3 = performance.now();
        let out = null;
        if (!filling) {
            try {
                out = new Float32Array(readback.getMappedRange(0, bytes).slice(0));
            } finally {
                readback.unmap();
            }
        }
        // A linear_attention block cannot give a prefix back the way a page
        // can, so what a later chat needs is the whole state at a position —
        // copied aside every SNAP_EVERY chunks as this prompt goes past.
        //
        // After the readback, not before it: the pass is settled, the copy is
        // off the path of this job's own answer, and a model of the buffers'
        // contents (tools/mesh.test.mjs) sees the pass's rows in them by now.
        for (const [plan, key, end] of toSnap) {
            plan.remember = await this.#remember(plan.cache, key, end);
        }
        const t4 = performance.now();
        const gpu = prof?.collect();
        const c1 = counters();
        const done = { out, M, topk, t0, t1, t2, t3, t4, c0, c1, gpu, batch: plans.length };
        const results = [];
        for (let i = 0; i < plans.length; i++) {
            try { results.push({ value: await this.#finish(plans[i], queued[i], done) }); }
            catch (err) { results.push({ err }); }
        }
        return results;
    }

    // The cut at one offloaded MoE layer: everything encoded so far —
    // including this layer's attention and routing — is submitted, the
    // routed selection is read back (map-kicked in Chrome), the store reads
    // what the plan will miss (prepare: disk reads; also where T1 evicts and
    // the ring recycles, on the everything-is-submitted contract), and a
    // fresh encoder gets the slot fills (plan), the remap and the expert
    // kernels. The remap's writeBuffer lands in queue order: after the
    // submitted cut, before the fresh encoder's kernels.
    //
    // One GPU round trip per offloaded layer per pass. A failure here (a
    // disk read lost) leaves the step half run — earlier layers wrote their
    // KV rows and folded their recurrent state, but the job did not finish —
    // so the affected sessions' frames are released: their next job arrives
    // cold and the enqueuer rebuilds through the usual repair path.
    async #cut(enc, layer, T, plans, lbl) {
        const { device, d, scratch: s } = this;
        const store = this.experts, K = d.moe.K;
        const bytes = T * K * 4;
        const t0 = performance.now();
        const rb = this.selReadback ??= makeReadback(device, this.tMax * K * 4);
        enc.copyBufferToBuffer(s.moeSel, 0, rb, 0, bytes);
        this.#holdWarm();
        device.queue.submit([enc.finish()]);
        try {
            await mapRead(device, rb, 0, bytes, KICK_DEFAULT);
            let sel;
            try {
                sel = new Uint32Array(rb.getMappedRange(0, bytes).slice(0));
            } finally {
                rb.unmap();
            }
            await store.prepare(layer, sel, T, K);
            const e2 = device.createCommandEncoder({ label: lbl });
            // A warm-up's dummy token must not seed the RAM cache.
            const r = store.plan(e2, layer, sel, T, K,
                { admit: plans.some((p) => p.h.s !== WARMUP) });
            let selBuf = s.moeSel, tables;
            if (r.remap) {
                device.queue.writeBuffer(store.selSlots, 0, r.remap);
                selBuf = store.selSlots;
                tables = store.pools(layer);
            } else {
                tables = store.regionTables();
            }
            const pass = e2.beginComputePass({ label: lbl });
            moeFfnExperts(device, pass, d, this.w.layers[layer], s, T, tables, selBuf);
            store.counts.moeCuts++;
            store.counts.cutMs += performance.now() - t0;
            return { enc: e2, pass };
        } catch (err) {
            for (const p of plans) if (p.h.s !== WARMUP) this.#release(p.h.s);
            throw Object.assign(new Error(`the expert cut at layer ${layer} failed `
                + `(${err?.message ?? err})`), { cause: err });
        }
    }

    // One job's part of a pass, after its readback: sample at the head, or
    // log and hand on the rows it leaves with.
    async #finish(p, queuedAt, { out, M, topk, t0, t1, t2, t3, t4, c0, c1, gpu, batch }) {
        const { d } = this;
        const H = rowWidth(d);                 // the boundary row's width
        const { h, T, at, to, head, filling, verify, drafts, cache, mtp, optsOf } = p;
        const tf = performance.now();

        // Where this job's time went, on this machine's clock. `encode` is the
        // CPU cost of launching the work (cache lookup, uploads, recording
        // dispatches). `wait` is from submit until the readback mapped. The
        // counters are dispatches recorded and bind-group cache misses. In a
        // batch these are the pass's, shared by its jobs.
        const ms = (a, b) => Math.round((b - a) * 100) / 100;
        const phases = {
            queue: ms(queuedAt, t0), encode: ms(t0, t1), submit: ms(t1, t2),
            wait: ms(t2, t3), copy: ms(t3, t4),
            dispatches: c1.dispatches - c0.dispatches,
            bindGroups: c1.bindGroupsBuilt - c0.bindGroupsBuilt,
            ...(batch > 1 && { batch }),
        };
        const timed = () => this.#timed(h, queuedAt, t0, t3, to - at, batch);
        if (filling) {
            // Nothing is handed on from the end of the line, so the entry is
            // complete as it stands and can answer another job now.
            if (p.remember) p.remember.ready = true;
            timed();
            return { at: to, filled: true, phases, ...(gpu && { gpu }) };
        }

        // Sample row i of this job's sampled rows: from its candidates, or
        // from the whole logits row.
        const ids = topk ? new Uint32Array(out.buffer, out.byteOffset, out.length) : null;
        const sampleRow = (i) => {
            const r = p.sampledOff + i;
            if (!topk) return sampleFromLogitsRow(out.subarray(r * d.vocab, (r + 1) * d.vocab), optsOf(i));
            const c = [], v = [];
            for (let m = 0; m < M; m++) { v.push(out[(r * M + m) * 2]); c.push(ids[(r * M + m) * 2 + 1]); }
            return sampleFromCandidates(c, v, optsOf(i), d.vocab);
        };

        // `at` is the cursor's new position. The caller routes on it.
        if (head && verify) {
            // Row i predicts the token after ids[i]. Each is sampled exactly as
            // plain decoding would sample it: with the repetition summary for
            // the context up to it (`rowOpts[i - 1]`, built assuming the drafts
            // before it were accepted). The draft is accepted while the sample
            // matches it. The first mismatch is the next token, and so is the
            // sample after the last draft when every draft is accepted.
            const tokens = [];
            for (let i = 0; i < T; i++) {
                const t = sampleRow(i);
                tokens.push(t);
                if (i === T - 1 || t !== drafts[i]) break;
            }
            phases.sample = ms(tf, performance.now());
            const next = mtp ? await this.#mtpAfter(h, cache, tokens.length - 1, tokens.at(-1), p.rowOff)
                : p.dsp ? await this.#dsAfter(p, tokens.length, tokens.at(-1)) : null;
            if (mtp || p.dsp) phases.mtp = ms(tf, performance.now()) - phases.sample;
            timed();
            return { at: to, token: tokens[tokens.length - 1], tokens, phases, ...(gpu && { gpu }),
                     ...(next && (p.dsp ? { mtp: next.ids, mtpConf: next.confidence } : { mtp: next })) };
        }
        if (head && p.pipe) return this.#dsPipeFinish(p, sampleRow(0), tf, phases, gpu, to, timed);
        if (head) {
            // h.opts already holds the repetition summary, computed from the
            // token history by the enqueuer or by the head in a closed loop
            // (route.js's jobOpts()).
            const token = sampleRow(0);
            phases.sample = ms(tf, performance.now());
            if (h.s !== WARMUP && cache?.pf) cache.pf = null;
            const next = mtp ? await this.#mtpAfter(h, cache, T - 1, token, p.rowOff)
                : p.dsp ? await this.#dsAfter(p, T, token) : null;
            if (mtp || p.dsp) phases.mtp = ms(tf, performance.now()) - phases.sample;
            timed();
            return { at: to, token, phases, ...(gpu && { gpu }),
                     ...(next && (p.dsp ? { mtp: next.ids, mtpConf: next.confidence } : { mtp: next })) };
        }
        // The rows leave as half bits, rounded once here: the next peer, the
        // boundary log and any replay of it all see the same values.
        const rows = batch > 1 ? out.subarray(p.rowOff * H, (p.rowOff + T) * H) : out;
        const bits = toF16(rows);
        // Kept so a chunk of the same prefix can hand the same rows on without
        // a pass. A copy, because `bits` goes to the next peer and into the
        // boundary log, and the entry outlives both.
        if (p.remember) {
            p.remember.rows = bits.slice();
            p.remember.ready = true;
        }
        this.#log(h.s, to, h.past, bits);
        if (p.outSideData && h.s !== WARMUP) {
            const log = this.logs.get(h.s)?.get(to);
            if (log && log.len >= h.past + T) {
                logSide(log, d, p.outSideData.need, p.outSideData, h.past, T,
                        { nMax: this.nMax, chunk: LOG_CHUNK });
            }
        }
        phases.log = ms(tf, performance.now());
        timed();
        return { at: to, hidden: bits, ...(p.outSide && { side: p.outSide }),
                 phases, ...(gpu && { gpu }), ...(h.s === WARMUP && { f32: out }) };
    }

    // Update the timings route.js balances on, after a job. `t0` is when it
    // left the queue and `t3` when its readback mapped; what follows is the
    // part that does not scale with positions.
    // A batch's pass time is shared by its jobs, so only a pass of one job
    // updates the speed.
    #timed(h, queuedAt, t0, t3, positions, batch = 1) {
        if (h.s === WARMUP || h.replay) return;
        this.queueAvgMs = 0.8 * this.queueAvgMs + 0.2 * (t0 - queuedAt);
        if (h.n !== 1 || positions < 1 || batch > 1) return;
        const per = (t3 - t0) / positions;
        const over = performance.now() - t3;
        // The first decode token replaces the warm-up estimate.
        this.msPerPos = this.decoded ? 0.9 * this.msPerPos + 0.1 * per : per;
        this.overheadMs = this.overheadMs == null ? over : 0.9 * this.overheadMs + 0.1 * over;
        this.decoded = true;
    }

    // --- DeepSeek V4.1 isolated single-session path ---

    #dsFrames() {
        return [...this.free, ...this.live.values()];
    }

    #dsAppend(weights) {
        const p = this.have;
        if (p >= this.hi) throw new Error(`nothing left to append: ${this.lo}–${this.hi - 1} is full`);
        if (p === 0) {
            if (!weights?.wte) throw new Error('position 0 is the embedding and needs wte');
            this.w.wte = weights.wte;
            this.w.norm ??= weights.norm;
        } else if (p === positions(this.d.n_layer) - 1) {
            if (!weights?.norm) throw new Error('the last position is the head and needs the final norm');
            this.w.norm = weights.norm;
            this.w.lm_head = weights.lm_head ?? weights.wte ?? this.w.wte;
        } else {
            if (!weights?.wq_a) throw new Error(`position ${p} is a block and needs its tensors`);
            this.w.layers.push(weights);
        }
        this.weightBytes += weights.bytes ?? 0;
        this.have = p + 1;
        return this.have;
    }

    #dsGrowLeft() {
        if (this.lo <= 0) throw new Error('nothing left to grow: already at position 0');
        if (this.lo <= 1) return null;
        const idx = this.lo - 2;
        for (const frame of this.#dsFrames()) dsAllocLayer(this.device, this.d, frame, idx);
        return { idx };
    }

    #dsCancelGrowLeft(reserved) {
        if (!reserved) return;
        for (const frame of this.#dsFrames()) dsFreeLayer(this.device, this.d, frame, reserved.idx);
    }

    #dsPrepend(weights, reserved) {
        const p = this.lo - 1;
        if (p < 0) throw new Error('nothing left to prepend: position 0 is already the lowest');
        if (p === 0) {
            if (!weights?.wte) throw new Error('position 0 is the embedding and needs wte');
            this.w.wte = weights.wte;
            this.w.norm ??= weights.norm;
        } else {
            if (!weights?.wq_a) throw new Error(`position ${p} is a block and needs its tensors`);
            const idx = reserved?.idx ?? (p - 1);
            for (const frame of this.#dsFrames()) dsAllocLayer(this.device, this.d, frame, idx);
            this.w.layers.unshift(weights);
            this.#dropWarm();
            this.blocks++;
            this.blockLo--;
            this.layoutGen++;
        }
        this.weightBytes += weights.bytes ?? 0;
        this.lo = p;
        return this.lo;
    }

    #dsGrowRight() {
        const N = positions(this.d.n_layer);
        if (this.hi >= N) throw new Error('nothing left to grow: already at the last position');
        if (this.hi < N - 1) {
            const idx = this.hi - 1;
            for (const frame of this.#dsFrames()) dsAllocLayer(this.device, this.d, frame, idx);
            this.#dropWarm();
            this.blocks++;
            this.layoutGen++;
        }
        this.hi++;
    }

    #dsCancelGrowRight() {
        if (this.hi <= this.have) {
            throw new Error(`nothing to cancel: hi (${this.hi}) <= have (${this.have})`);
        }
        const p = this.hi - 1;
        const N = positions(this.d.n_layer);
        if (p < N - 1) {
            const idx = p - 1;
            for (const frame of this.#dsFrames()) dsFreeLayer(this.device, this.d, frame, idx);
            this.#dropWarm();
            this.blocks--;
            this.layoutGen++;
        }
        this.hi--;
    }

    #dsUndoPrepend(weights, prevEnd = null) {
        const p = this.lo;
        if (p >= this.have) throw new Error('nothing to undo: range is empty');
        if (p === 0) {
            if (prevEnd) {
                if (prevEnd.wte === undefined) delete this.w.wte; else this.w.wte = prevEnd.wte;
                if (prevEnd.norm === undefined) delete this.w.norm; else this.w.norm = prevEnd.norm;
            } else {
                delete this.w.wte;
            }
        } else {
            const idx = p - 1;
            this.w.layers.shift();
            for (const frame of this.#dsFrames()) dsFreeLayer(this.device, this.d, frame, idx);
            this.#dropWarm();
            this.blocks--;
            this.blockLo++;
            this.layoutGen++;
        }
        this.weightBytes -= weights?.bytes ?? 0;
        this.lo = p + 1;
        return this.lo;
    }

    #dsUndoAppend(weights, prevEnd = null) {
        const p = this.have - 1;
        if (p < this.lo) throw new Error('nothing to undo: range is empty');
        const N = positions(this.d.n_layer);
        if (p === N - 1) {
            if (prevEnd) {
                if (prevEnd.lm_head === undefined) delete this.w.lm_head; else this.w.lm_head = prevEnd.lm_head;
                if (prevEnd.norm === undefined) delete this.w.norm; else this.w.norm = prevEnd.norm;
            } else {
                delete this.w.lm_head;
            }
        } else if (p > 0) {
            this.w.layers.pop();
        }
        this.weightBytes -= weights?.bytes ?? 0;
        this.have = p;
        if (this.hi > this.have) this.#dsCancelGrowRight();
        return this.have;
    }

    #dsCacheFor(session, past) {
        if (session === WARMUP) {
            return this.warm ??= makeDsCache(this.device, this.d, 1, 1,
                { lo: this.blockLo, hi: this.blockLo + this.blocks, f32: this.f32Cache });
        }
        const live = this.live.get(session);
        if (live) {
            this.live.delete(session);
            this.live.set(session, live);
            live.lastUse = performance.now();
            return live;
        }
        if (this.waiting.some((j) => j.h.s === session)) throw WAIT;
        if (past > 0) throw this.#cold(session, `session ${session} is no longer cached here`);
        if (this.waiting.length && this.turn !== session) throw WAIT;

        let cache = this.free.pop();
        if (!cache) {
            const oldest = this.#evictable();
            if (oldest == null) throw this.waitMs > 0 ? WAIT : this.#atCapacity('session', session);
            this.counts.evicted++;
            cache = this.live.get(oldest);
            this.live.delete(oldest);
            this.cuts.delete(oldest);
            this.logs.delete(oldest);
            this.#unlease(oldest);
        }
        for (const k of Object.keys(cache.pendN)) cache.pendN[k] = 0;
        cache.fed = new Map();
        cache.dsVerify = new Map();
        cache.hi = 0;
        cache.floor = 0;
        cache.epoch = null;
        cache.pf = null;
        if (cache.dc) cache.dc.fed = 0;
        cache.lastUse = performance.now();
        this.live.set(session, cache);
        this.counts.admitted++;
        return cache;
    }

    // --- DeepSeek V4.1 rollback (W-deep, pipelined-speculation ready) ---
    //
    // A job's start position is the rewind command: a job at `past` below
    // the rows its blocks hold (a verify's rejected rows, or W one-row frames
    // streamed past a draft the head then rejected) restarts there. Window
    // rows and compressed rows are addressed by position and rewritten before
    // they are read; the ratio > 1 compressors' carry is put back from the
    // session's checkpoints (dsv41.js header, dsSeek). Every job leaves one
    // checkpoint per position it ran, so any start within `specDepth` (W) rows
    // of the frontier is reachable, on every peer, driven by `past` alone.
    //
    // Two optional header fields (pipelined speculation, route.js S4b):
    //   cpos   the settled watermark: positions <= cpos are committed, so no
    //          later job of the session may start at or below it. A rewind
    //          there is refused, loudly, as is one deeper than W.
    //   epoch  the speculation generation, bumped on each cancel. A job of an
    //          older epoch than the session has seen is refused `fenced`
    //          before it touches anything (route.js passes it on, computing
    //          nothing, marked `fenced`, so every later peer does the same).
    //          This is the fence a head-fed (`auto`) job behind the frontier
    //          goes through when it carries an epoch: within its epoch it is
    //          a rewind (a correction frame), in an older one it is fenced.
    //          Without an epoch the S3/S4 duplicate rule below applies. A job
    //          from the enqueuer (not `auto`) opening a newer epoch also
    //          lifts the watermark: it starts a new pipelined generation.

    // Which blocks this job rewinds and the owners whose carry it restores.
    // Throws (changing nothing) for a start it cannot reach.
    #dsSeekPlan(h, cache, first, last, reset) {
        const ds = this.d.ds;
        if (h.epoch != null && cache.epoch != null && h.epoch < cache.epoch && !this.dsDebug?.noFence) {
            throw Object.assign(new Error(`session ${h.s}'s job at ${h.past} is from epoch ${h.epoch}, `
                + `fenced by epoch ${cache.epoch}`), { fenced: true, stale: true });
        }
        let seek = null;
        for (let p = first; p < last; p++) {
            const b = p - 1;
            const fed = cache.fed.get(b) ?? 0;
            if (reset || h.past === fed) continue;
            // A head-fed job behind the frontier is a stale duplicate, unless
            // it is the closed loop's next job after a verify whose drafts
            // were rejected: it starts inside that verify's rows (`dsVerify`,
            // the block's last job), as stage.js #checkFed allows on the
            // other paths. (Pipelined frames, S4b, fence with `epoch`.)
            const lv = cache.dsVerify?.get(b);
            const inVerify = lv && h.past > lv.base && h.past < lv.base + lv.n && fed === lv.base + lv.n;
            if (h.epoch == null && h.auto && h.past < fed && !inVerify) {
                throw Object.assign(new Error(`a duplicate of session ${h.s}'s job at ${h.past} `
                    + `(block ${b} is already at ${fed})`), { stale: true });
            }
            if (h.past > fed) {
                throw this.#cold(h.s, `session ${h.s} is no longer cached here `
                    + `(block ${b} holds ${fed} rows, the job continues from ${h.past})`);
            }
            const depth = fed - h.past;
            const opens = !h.auto && h.epoch != null && (cache.epoch == null || h.epoch > cache.epoch);
            const floor = opens ? 0 : cache.floor ?? 0;
            if (depth > this.specDepth || h.past < floor) {
                this.counts.cold++;
                this.counts.deepRewind = (this.counts.deepRewind ?? 0) + 1;
                const why = depth > this.specDepth ? `${depth} rows back, past the rollback depth ${this.specDepth}`
                    : `at or below the settled watermark ${floor - 1}`;
                console.warn(`DeepSeek rollback refused: session ${h.s}, block ${b}, rewind to ${h.past} (${why})`);
                throw Object.assign(new Error(`session ${h.s} is no longer cached here `
                    + `(block ${b} holds ${fed} rows; a rewind to ${h.past} is ${why})`), { deep: true });
            }
            seek ??= { start: h.past, end: h.past, owners: [] };
            seek.end = Math.max(seek.end, fed);
            if (ds.owners.includes(b) && ds.ratios[b] > 1) seek.owners.push(b);
        }
        return seek;
    }

    // The job is accepted: note its epoch and settled watermark.
    #dsCommit(h, cache, reset) {
        if (reset || (!h.auto && h.epoch != null && (cache.epoch == null || h.epoch > cache.epoch))) cache.floor = 0;
        if (h.epoch != null) cache.epoch = Math.max(cache.epoch ?? h.epoch, h.epoch);
        if (Number.isInteger(h.cpos)) cache.floor = Math.max(cache.floor ?? 0, h.cpos + 1);
    }

    async #dsPrepare(h, hidden, want, eng = null, side = null) {
        const { d } = this;
        const T = h.n, RW = rowWidth(d);
        if (h.s !== WARMUP) this.lastJobAt = performance.now();

        const at = h.pos;
        if (!this.holds(at)) {
            throw new Error(`position ${at} is not held here `
                + `(this peer has ${this.lo}–${this.have - 1})`);
        }
        const to = this.#planExit(h.s, at, want);
        const end = to === positions(d.n_layer);
        const filling = end && !h.replay && !!h.fill;
        const head = end && !h.replay && !h.fill;
        const spent = end && !!h.replay;
        if (h.fill && h.drafts != null) throw new Error('a prefill chunk cannot carry drafts');
        if (!Number.isInteger(T) || T < 1 || T > this.tMax) {
            throw new Error(`a job of ${T} tokens is outside 1–${this.tMax}`);
        }
        if (!Number.isInteger(h.past) || h.past < 0) throw new Error(`past ${h.past} is not a position`);
        if (h.past + T > this.nMax) throw new Error(`context ${h.past + T} exceeds ${this.nMax}`);

        const gather = at === 0;
        if (gather && !(Array.isArray(h.ids) && h.ids.length === T &&
                        h.ids.every((id) => Number.isInteger(id) && id >= 0))) {
            throw new Error(`a job at position 0 needs ${T} token ids`);
        }
        if (!gather && hidden?.length !== T * RW) {
            throw new Error(`payload is ${hidden?.length ?? 0} floats, expected ${T * RW}`);
        }
        if (hidden instanceof Uint16Array) hidden = fromF16(hidden);

        const drafts = h.drafts ?? null;
        const verify = drafts !== null && h.s !== WARMUP && !h.replay;
        if (drafts !== null && !(Array.isArray(drafts) && drafts.length >= 1
                && drafts.length === T - 1 && T <= SPEC_COLS
                && drafts.every((id) => Number.isInteger(id) && id >= 0))) {
            throw new Error(`a verify job needs 1–${SPEC_COLS - 1} draft ids, one fewer than its ${T} tokens`);
        }
        // No replay slot to lease (#specSlot): the rollback state is the
        // session frame's own checkpoints (#dsSeek).

        if (h.adopt > 0 && h.s !== WARMUP && !this.live.has(h.s)) {
            this.counts.adoptRefused++;
            throw this.#atCapacity('adopted pages', h.s);
        }

        const cache = this.#dsCacheFor(h.s, h.past);
        const first = Math.max(at, 1), last = Math.min(to, d.n_layer + 1);
        const reset = h.past === 0 && !h.auto;
        const seek = h.s !== WARMUP ? this.#dsSeekPlan(h, cache, first, last, reset) : null;

        let engRows = null;
        if (d.ds.engram) {
            const engDim = d.ds.engram.cols * d.ds.engram.width;
            engRows = d.ds.engram.layers.map((L, li) => {
                if (L + 1 < first || L + 1 >= last) return null;
                if (h.s === WARMUP) return new Float32Array(T * engDim);
                const got = Array.isArray(eng) ? eng[li] : null;
                if (!(got instanceof Float32Array) || got.length !== T * engDim) {
                    throw new Error(`the Engram block at ${L + 1} needs ${T} n-gram rows `
                        + `(got ${got?.length ?? 0} values, expected ${T * engDim})`);
                }
                return got;
            });
        }

        const inSide = h.s === WARMUP ? null : parseSide(d, h, side, T, sideNeed(d, first));

        // A verify samples every row (#finish's `head && verify`), row i with
        // `rowOpts[i - 1]` when the enqueuer sent them, as #prepare does.
        const sampled = head && !spent ? (verify ? T : 1) : 0;
        const optsOf = (i) => (i === 0 ? h.opts : (h.rowOpts?.[i - 1] ?? h.opts));
        const M = sampled ? candidatesFor(h.opts, d.vocab) : null;
        // The DSpark drafter (attachDspark): a job reaching the end of the
        // line that ran every target layer here feeds its rings, from a row
        // they already hold or the next one (dc.fed; a session whose rows
        // skipped this peer's target layers stops drafting until it restarts
        // at 0). A head job of a loop with speculation on drafts after it.
        //
        // Pipelined speculation (route.js S4b, a loop with `pipe` whose jobs
        // carry an `epoch`): the head runs the accept rule on two scalars
        // per session, `cache.pf` = { cfront, mfront }: the last frame it
        // judged committed and the token it sampled there. The one-row frame
        // at q is on the committed path iff q == cfront + 1 and its token
        // (frames keep their ids to the end of the line) is mfront; a
        // rejected frame does not move cfront, so every frame behind it fails
        // too. The opener (the enqueuer's prompt job of the loop) seeds them.
        // Only a committed frame advances the drafter, by its one row, and
        // drafts after its sample — lazily: `dnxt` (the token the coordinator
        // has already streamed at q + 1) or `dprev` (the head of the block the
        // frame at q - 1 returned) says the block is consumed only if the
        // sample disagrees. An unhinted committed frame drafts in its own
        // pass when greedy (the GPU's argmax is the sample), one submit and
        // one readback with the forward.
        let pipe = null;
        if (head && h.epoch != null && h.s !== WARMUP && h.loop?.pipe) {
            const pf = cache.pf;
            if (!h.auto) {
                pipe = { opener: true, acc: true, nxt: null };
            } else {
                const acc = !!pf && T === 1 && h.past === pf.cfront + 1 && h.ids?.[0] === pf.mfront;
                let nxt = Number.isInteger(h.dnxt) ? h.dnxt : null;
                if (nxt == null && h.dprev && pf?.last?.at === h.past - 1 && pf.last.ids.length) {
                    nxt = pf.last.ids[0];
                }
                pipe = { opener: false, acc, nxt };
            }
        }
        let dsp = null;
        if (this.dspark && end && h.s !== WARMUP && (!pipe || pipe.acc)) {
            const tg = d.mtp.dspark.targets;
            const dc = this.#dsDc(cache);
            const fed = reset ? 0 : dc.fed;
            if (first <= Math.min(...tg) + 1 && last > Math.max(...tg) + 1 && h.past <= fed) {
                // A serial verify carries at most SPEC_COLS - 1 drafts; a
                // pipelined block streams as one-row frames, capped by the
                // drafter's scratch only.
                const want = h.loop?.block ?? this.dsparkBlock;
                dsp = { dc, draft: head && (!!pipe || !!h.loop?.spec),
                        block: Math.max(1, pipe ? Math.min(want, this.dspark.blockMax)
                            : Math.min(want, this.dspark.blockMax, SPEC_COLS - 1)) };
            }
        }
        if (pipe && dsp && pipe.nxt == null && M === 1 && h.past + T + dsp.block <= this.nMax) pipe.inPass = true;
        this.#exit(h.s, at, to);
        // Nothing above changed the session: a refused job leaves it as it
        // was. The commit (cpos, epoch) is the job's last check.
        if (h.s !== WARMUP) this.#dsCommit(h, cache, reset);
        return { h, hidden, T, at, to, first, last, head, filling, spent, gather,
                 verify, drafts: verify ? drafts : null, cache, reset, seek, mtp: false, dsp, pipe,
                 sampled, sampledOff: 0, rowOff: 0, optsOf, M, engRows, inSide };
    }

    async #dsPass(plans, queued, t0, c0) {
        const { device, d, scratch: s } = this;
        const plan = plans[0];
        const { h, T, at, to, first, last, head, filling, spent, gather, cache, reset, seek,
                sampled, M, engRows, inSide } = plan;
        const D = d.hidden, S4 = 4 * D, RW = rowWidth(d);

        if (reset && h.s !== WARMUP) {
            for (const o of Object.keys(cache.pendN)) cache.pendN[o] = 0;
            if (cache.dc) cache.dc.fed = 0;
            cache.pf = null;
        }
        const dbg = this.dsDebug;
        if (seek && dbg?.poison) dsPoison(device, d, cache, seek.start, seek.end);
        if (gather) {
            device.queue.writeBuffer(s.ids, 0, Float32Array.from(h.ids));
        } else {
            const xIn = new Float32Array(T * S4);
            const mixIn = new Float32Array(T * 24);
            for (let t = 0; t < T; t++) {
                const base = t * RW;
                xIn.set(plan.hidden.subarray(base, base + S4), t * S4);
                mixIn.set(plan.hidden.subarray(base + S4, base + RW), t * 24);
            }
            device.queue.writeBuffer(s.x, 0, xIn);
            device.queue.writeBuffer(s.mixIn, 0, mixIn);
        }
        writeSideIn(device, d, cache, s, inSide, T);
        if (engRows) {
            engRows.forEach((rows, li) => {
                if (!rows) return;
                device.queue.writeBuffer(s.engRows[li], 0, rows);
                if (h.s !== WARMUP) this.counts.engramRows += T * d.ds.engram.cols;
            });
        }

        const prof = h.replay || h.s === WARMUP || this.experts ? null : makeGpuProf(device, h.prof);
        const topk = M ? this.#topkBuffers() : null;
        let picked = null;
        const lbl = `positions ${at}–${to - 1}`;
        let enc = device.createCommandEncoder({ label: lbl });
        let pass = prof ? prof.pass(enc, lbl) : enc.beginComputePass({ label: lbl });
        let prev = gather ? s.mixInit : s.mixIn;
        try {
            if (seek) {
                prof?.at('seek');
                dsSeek(device, pass, d, cache, seek.start, seek.owners, { skip: dbg?.skip });
                this.counts.seeks = (this.counts.seeks ?? 0) + 1;
            }
            if (gather) {
                prof?.at('embed');
                dsEmbed(device, pass, d, this.w, s, T);
            }
            for (let p = first; p < last; p++) {
                const L = p - 1, layer = L - this.blockLo;
                if (this.experts?.held(layer)) {
                    dsLayerRoute(device, pass, d, this.w.layers[layer], L, cache, s, T, h.past, prev);
                    pass.end();
                    pass = null;
                    ({ enc, pass, prev } = await this.#dsCut(enc, layer, T, plan, lbl));
                    continue;
                }
                prof?.at('ds');
                prev = dsLayer(device, pass, d, this.w.layers[layer], L, cache, s, T, h.past, prev);
            }
            // The drafter's rings over this job's rows (a verify's: its kept
            // rows, once sampled; #dsAfter).
            if (plan.dsp && !plan.verify) {
                prof?.at('dspark');
                dsDraftAdvance(device, pass, this.dspark, plan.dsp.dc, s.mainHidden, T, h.past);
            }
            if (head) {
                prof?.at('head');
                // A verify's every row; otherwise the last row alone.
                let xSrc = s.x, prevSrc = prev;
                if (T > 1 && sampled === 1) {
                    copyF32(device, pass, s.x, s.xHead, S4, (T - 1) * S4, 0);
                    copyF32(device, pass, prev, s.mixHead, 24, (T - 1) * 24, 0);
                    xSrc = s.xHead;
                    prevSrc = s.mixHead;
                }
                dsHead(device, pass, d, this.w, s, sampled, prevSrc, xSrc);
                if (topk) picked = topkRows(device, pass, s.logits, sampled, d.vocab, M,
                                            topk.a, topk.b, 0);
                // A pipelined committed frame's block, drafted after the
                // greedy token in this same pass (#dsPrepare); #finish checks
                // the token it was drafted after against the sample.
                if (plan.pipe?.inPass) {
                    prof?.at('dspark');
                    const dr = this.dspark;
                    argmaxRows(device, pass, s.logits, dr.tok, 1, d.vocab);
                    dsDraft(device, pass, dr, plan.dsp.dc, { buf: dr.tok, off: 0 }, h.past + T,
                            { blockSize: plan.dsp.block });
                }
            }
        } finally {
            pass?.end();
        }

        const xBytes = T * S4 * F32, mixBytes = T * 24 * F32;
        const baseBytes = topk ? sampled * M * 8 : head ? sampled * d.vocab * F32 : xBytes + mixBytes;
        const outNeed = !head && !filling && !spent && h.s !== WARMUP ? sideNeed(d, to) : null;
        const hasOut = hasSide(outNeed);
        let bytes = baseBytes, sideCopies = null;
        const readback = topk ? topk.readback : head && sampled > 1 ? this.#verifyReadback() : s.readback;
        if (topk) {
            enc.copyBufferToBuffer(picked, 0, readback, 0, bytes);
        } else if (!spent && !filling) {
            if (head) {
                enc.copyBufferToBuffer(s.logits, 0, readback, 0, bytes);
            } else {
                enc.copyBufferToBuffer(s.x, 0, readback, 0, xBytes);
                enc.copyBufferToBuffer(prev, 0, readback, xBytes, mixBytes);
                if (hasOut) {
                    ({ copies: sideCopies, end: bytes } = copySideOut(enc, d, cache, s, readback, bytes,
                        outNeed, h.past, T, first - 1, last - 1));
                }
            }
        }
        if (plan.pipe?.inPass) dsDraftCopy(enc, this.dspark, plan.dsp.block);
        prof?.finish(enc);
        const cmd = enc.finish();
        const t1 = performance.now();
        device.queue.submit([cmd]);
        const t2 = performance.now();

        if (h.s !== WARMUP) {
            cache.hi = h.past + T;
            cache.dsVerify ??= new Map();
            for (let p = first; p < last; p++) {
                cache.fed.set(p - 1, h.past + T);
                if (plan.verify) cache.dsVerify.set(p - 1, { base: h.past, n: T });
                else cache.dsVerify.delete(p - 1);
            }
        }
        if (spent) return [{ value: { at: to } }];

        const drBytes = plan.pipe?.inPass ? (1 + 2 * plan.dsp.block) * F32 : 0;
        const [rbRes, profRes, drRes] = await Promise.allSettled([
            filling ? device.queue.onSubmittedWorkDone()
                    : readback.mapAsync(GPUMapMode.READ, 0, bytes),
            prof?.map(),
            drBytes ? this.dspark.readback.mapAsync(GPUMapMode.READ, 0, drBytes) : null,
        ]);
        const rbMapped = !filling && rbRes.status === 'fulfilled';
        if (drBytes && drRes.status === 'fulfilled') {
            plan.pipe.block = dsDraftTake(this.dspark, plan.dsp.block);
            this.counts.dsparkInPass = (this.counts.dsparkInPass ?? 0) + 1;
        }
        if (rbRes.status === 'rejected' || profRes.status === 'rejected' || drRes.status === 'rejected') {
            if (rbMapped) readback.unmap();
            throw rbRes.status === 'rejected' ? rbRes.reason
                : profRes.status === 'rejected' ? profRes.reason : drRes.reason;
        }
        const t3 = performance.now();
        let out = null;
        if (!filling) {
            let mappedBuf;
            try {
                mappedBuf = readback.getMappedRange(0, bytes).slice(0);
            } finally {
                readback.unmap();
            }
            const raw = new Float32Array(mappedBuf, 0, baseBytes / F32);
            if (head || topk) {
                out = raw;
            } else {
                out = new Float32Array(T * RW);
                for (let t = 0; t < T; t++) {
                    out.set(raw.subarray(t * S4, (t + 1) * S4), t * RW);
                    out.set(raw.subarray(T * S4 + t * 24, T * S4 + (t + 1) * 24), t * RW + S4);
                }
                if (hasOut) {
                    const sideOut = readSideOut(d, cache, mappedBuf, sideCopies, outNeed, inSide, T);
                    plan.outSide = packSide(T, sideOut.owners, sideOut.keep, sideOut.topk);
                    plan.outSideData = { ...sideOut, need: outNeed };
                }
            }
        }
        const t4 = performance.now();
        const gpu = prof?.collect();
        const c1 = counters();
        const done = { out, M, topk, t0, t1, t2, t3, t4, c0, c1, gpu, batch: 1 };
        try {
            return [{ value: await this.#finish(plan, queued[0], done) }];
        } catch (err) {
            return [{ err }];
        }
    }

    // A pipelined head job's answer (#dsPrepare's accept rule): the opener
    // seeds the frontier, a committed frame moves it, and either takes its
    // block from its own pass or, when the block is consumed only on a
    // disagreement (`nxt`) and the sample disagrees, from a second submit.
    // `acc` is the head's judgment, which route.js's coordinator checks
    // against its own.
    async #dsPipeFinish(p, token, tf, phases, gpu, to, timed) {
        const { h, T, cache, pipe } = p;
        const ms = (a, b) => Math.round((b - a) * 100) / 100;
        phases.sample = ms(tf, performance.now());
        if (pipe.opener) cache.pf = { cfront: h.past + T - 1, mfront: token, last: null };
        else if (pipe.acc) Object.assign(cache.pf, { cfront: h.past, mfront: token });
        let next = null;
        if (pipe.acc && p.dsp) {
            if (pipe.block && pipe.block.token === token) {
                next = pipe.block;
            } else if (pipe.nxt == null || pipe.nxt !== token) {
                next = await this.#dsAfter(p, T, token);
                if (next) this.counts.dsparkLate = (this.counts.dsparkLate ?? 0) + 1;
            }
            phases.mtp = ms(tf, performance.now()) - phases.sample;
        }
        if (next) cache.pf.last = { at: h.past + T - 1, ids: next.ids };
        timed();
        return { at: to, token, acc: pipe.acc, phases, ...(gpu && { gpu }),
                 ...(next && { mtp: next.ids, mtpConf: next.confidence }) };
    }

    // After the head sampled `token` from row `kept - 1` of a job: a
    // verify's kept rows into the drafter's rings, then, when the job asks
    // for drafts, one block after `token` at past + kept. One submit and one
    // small readback; it runs before this Runner's next pass, which would
    // overwrite s.mainHidden. Returns { ids, confidence } or null.
    async #dsAfter(p, kept, token) {
        const { device } = this;
        const dr = this.dspark, { dc, block: B } = p.dsp, h = p.h;
        const P = h.past + kept;
        const want = p.dsp.draft && P + B <= this.nMax && token < this.d.vocab;
        if (!p.verify && !want) return null;
        const enc = device.createCommandEncoder({ label: 'dspark' });
        let drafted = false;
        withPass(enc, (pass) => {
            if (p.verify) dsDraftAdvance(device, pass, dr, dc, this.scratch.mainHidden, kept, h.past);
            if (want && dc.fed === P) {
                dsDraft(device, pass, dr, dc, token, P, { blockSize: B });
                drafted = true;
            }
        }, 'dspark');
        if (drafted) dsDraftCopy(enc, dr, B);
        device.queue.submit([enc.finish()]);
        if (!drafted) return null;
        this.counts.dsparkDrafts = (this.counts.dsparkDrafts ?? 0) + 1;
        return dsDraftRead(device, dr, B, { copied: true });
    }

    async #dsCut(enc, layer, T, plan, lbl) {
        const { device, d, scratch: s } = this;
        const store = this.experts, K = d.moe.K;
        const bytes = T * K * 4;
        const t0 = performance.now();
        const rb = this.selReadback ??= makeReadback(device, this.tMax * K * 4);
        enc.copyBufferToBuffer(s.sel, 0, rb, 0, bytes);
        this.#holdWarm();
        device.queue.submit([enc.finish()]);
        try {
            await mapRead(device, rb, 0, bytes, KICK_DEFAULT);
            let sel;
            try {
                sel = new Uint32Array(rb.getMappedRange(0, bytes).slice(0));
            } finally {
                rb.unmap();
            }
            await store.prepare(layer, sel, T, K);
            const e2 = device.createCommandEncoder({ label: lbl });
            const r = store.plan(e2, layer, sel, T, K, { admit: plan.h.s !== WARMUP });
            let selBuf = s.sel, tables;
            if (r.remap) {
                device.queue.writeBuffer(store.selSlots, 0, r.remap);
                selBuf = store.selSlots;
                tables = store.pools(layer);
            } else {
                tables = store.regionTables();
            }
            const pass = e2.beginComputePass({ label: lbl });
            const prev = dsLayerExperts(device, pass, d, this.w.layers[layer], s, T, tables, selBuf);
            store.counts.moeCuts++;
            store.counts.cutMs += performance.now() - t0;
            return { enc: e2, pass, prev };
        } catch (err) {
            if (plan.h.s !== WARMUP) this.#release(plan.h.s);
            throw Object.assign(new Error(`the expert cut at layer ${layer} failed `
                + `(${err?.message ?? err})`), { cause: err });
        }
    }
}
