// The router: one peer's share of the protocol. One router per peer, so a test
// can run several in one process over a shared roster (tools/mesh.test.mjs).
//
// A job carries a cursor (`pos`). A peer that holds the cursor runs the job to
// its cut and hands it on, and the peer holding the head samples a `tok` and
// sends it back. Two rules hold throughout: the cursor only moves forward, and
// the peer a session is pinned to at a boundary is never re-picked, because it
// holds that session's KV.
//
// The message headers, the answer checks (`key`, Mesh.mayAnswer), repairs, the
// closed decode loop and conversations are described in docs/architecture.md
// (Routing, Wire format, Sessions and generation, Chats, Failures).

import { penaltyState } from './model/sampling.js';
import { lookup, makeDepth, pickDepth, noteDepth, MIN_DRAFTS } from './draft.js';
import { SPEC_COLS, DEFAULT_CTX, DS_SPEC_DEPTH, rowWidth, dsparkSpan, wireRowBytes, dsSideRowBytes }
    from './split.js';
import { SEND_HIGH_WATER } from './net.js';
import { pleRowIds, fetchPleRows, plePrevOf } from './ple.js';
import { engramInputs } from './engram.js';
import { fromF16 } from './f16.js';

// Longest run of tokens in one job. Chosen for latency: net.js fragments a
// message too big for one datachannel send.
export const T_MAX = 64;

// Prefill chunks of one prompt in flight at once, before the last chunk. The
// peers on a path then work on different chunks at the same time. Each chunk
// can sit in a runner's queue ahead of other chats' jobs, so this stays small.
export const PREFILL_WINDOW = 4;

// DeepSeek V4.1's prefill window is also sized in bytes: the chunks of one
// prompt in flight, at the request's row wire (f16 or q8) plus the most side
// payload a row carries, stay under this. One link can then hold a whole
// window with room for other sessions' jobs, below net.js's SEND_HIGH_WATER.
// At the release's dims a 64-row chunk is ~2.7 MiB at f16 (2 in flight) and
// ~1.5 MiB at q8 (4).
export const FILL_BYTES = Math.floor(SEND_HIGH_WATER * 3 / 4);

// Halvings of `prefillWindow` that observed loss may force: 4 -> 2 -> 1 chunks
// in flight. The response to loss has to be to send less; nothing else in the
// mesh does that (PLAN-mesh-resilience.md §2c).
const MAX_BACKOFF = 2;

// Consecutive acks with no re-arm that win a halving back.
const ACK_RECOVER = 16;

// A peer's load, as reported in its acks, is used for this long.
const LOAD_TTL_MS = 10_000;

// Positions just routed to a peer count towards its load for this long, or
// until its next ack, so a burst of new sessions does not all go one way.
const ASSIGN_TTL_MS = 2000;

// plan() never hands more work to a peer whose queue is this much longer than
// its own, whatever the cost model says. The queue is what is measured; the
// model is an estimate.
const QUEUE_SLACK_MS = 20;

const ROUTES = 128;        // (session, boundary) pairs a peer pins a hop for

// The enqueuer's timeout for one job, end to end. Per-hop acks detect most
// failures, so this is sized for the slowest valid job (a long prefill on a
// loaded mesh).
const JOB_TIMEOUT = 300_000;

// How long a peer waits for the next hop to ack a job before suspecting the
// hop. The receiver acks before any GPU work, so this covers network RTT plus
// the time the job takes to cross. It is a *suspicion*, not a verdict: while
// the channel is open the wait is re-armed (see armAck).
const ACK_TIMEOUT = 1500;

// Slowest transfer rate, in bytes per second, that a hop's wait allows for on
// top of ACK_TIMEOUT. A prefill chunk is ~1.3 MB on the 27B model and can take
// several seconds to cross the TURN relay (policed at 1.25 MB/s per address).
// `bufferedAmount` empties once SCTP has the bytes, before they arrive, so the
// wait is sized from the payload. A decode job is a few KB and adds almost
// nothing.
const ACK_RATE = 256 * 1024;

// Longest an ack may be waited for in total, across every re-arm, before an
// open-but-silent hop is treated as dead after all. A client on Wi-Fi stalls
// a link 1-2s on a lost packet and an SCTP retransmit timeout can eat a whole
// ACK_TIMEOUT, so the old flat 1500ms declared live peers dead and re-fed the
// whole context over the link that was already losing packets. JOB_TIMEOUT
// still bounds a job that genuinely never lands.
const ACK_CAP = 30_000;

// Longest single step between re-arms. The step doubles from ACK_TIMEOUT, so
// a long wait costs a handful of timers rather than one every 1.5s.
const ACK_STEP_MAX = 5000;

// Consecutive local repairs one boundary may make before passing the error
// back. Reset when a job crosses the boundary. Bounds replays into a peer that
// answers every job with an error.
const MAX_FIXES = 2;

// Longest boundary log a local repair will replay. A replay costs as much as a
// prefill of the same length. Longer ones go to the enqueuer's recover(),
// which reports progress and can be cancelled.
const MAX_LOCAL_REPLAY = 256;

// Context rebuilds one turn may make before the failure reaches the user.
const MAX_REPAIRS = 2;

// Pause before a rebuild that follows a failed one, multiplied by how many the
// turn has spent. The first rebuild is immediate; the second does not stack on
// a link that is still congested.
const REBUILD_BACKOFF_MS = 500;

// Longest a prompt waits for its prefix probe before starting in full. One
// round trip of the whole path with no GPU work behind it, so this is generous;
// a prompt that waits longer than this has lost more than the probe could save.
const PROBE_TIMEOUT_MS = 3000;

// Probes that go completely unanswered before this tab stops asking, and how
// long it then waits before trying again.
//
// A peer that never answers is a peer that does not know what a probe is — an
// older build, on a mesh this tab is newer than. Without this, every new chat
// on such a mesh pays PROBE_TIMEOUT_MS for an answer that cannot come. Giving
// up for a while rather than for good, because the roster changes: the peer
// that cannot answer may be replaced by one that can.
//
// Silence is not the same as a `held` carrying 0. That answer means the peers
// do support sharing and simply hold nothing of this prefix, which is the
// ordinary case for a prompt nobody has sent before, so it resets the count.
const PROBE_GIVEUP = 3;
const PROBE_RETRY_MS = 60000;

// Hop budget for an answer, on top of the length of the line. Bounds an answer
// whose addressee nobody links to.
const TTL = 8;

// How far back the repetition summary looks, and how many ids it carries. It
// adds a few hundred bytes of JSON to each job.
const PEN_WINDOW = 256;
const PEN_TOP = 32;

// Out-of-order answers a stream holds while waiting for an earlier one. They
// arrive out of order only when two routes home interleave (direct and via the
// hub).
const EARLY = 8;

// Monotonic, so two recover() calls in one millisecond get distinct session
// ids.
let minted = 0;

// Pipelined speculation (S4b): a loop's epochs are `loop.id * EPOCH_SPAN`
// plus its cancels, so every later loop of a session (loop ids only grow, per
// enqueuer) fences every frame of an earlier one on every peer, and a cancel
// within a loop fences the frames streamed before it.
const EPOCH_SPAN = 2 ** 20;
export const epochBase = (loopId) => (loopId ?? 0) * EPOCH_SPAN;

// Whether any repetition setting needs the token history.
export const penalized = (opts) =>
    (opts.rep ?? 1) !== 1 || opts.freq > 0 || opts.pres > 0 || (opts.ngram ?? 0) >= 2;

// A job's sampler settings: the user's, plus the repetition summary for the
// token it will sample. The summary is computed from `ctx`: every token fed so
// far, including this job's ids. The enqueuer builds it for the jobs it sends,
// the head for the jobs a loop feeds. With every penalty off there is no
// summary.
//
// `eos` is skipped: after the first turn the end-of-turn id is in the history,
// and penalizing it would make a long reply less likely to stop.
export function jobOpts(opts, ctx, eos) {
    const base = { temp: opts.temp, topK: opts.topK, ...(opts.topP != null && { topP: opts.topP }),
                   rep: opts.rep, freq: opts.freq, pres: opts.pres };
    if (!penalized(opts)) return base;
    const scored = (opts.rep ?? 1) !== 1 || opts.freq > 0 || opts.pres > 0;
    return { ...base, ...penaltyState(ctx, {
        window: PEN_WINDOW, top: scored ? PEN_TOP : 0, ngram: opts.ngram ?? 0, skip: [eos],
    }) };
}

// One chat as the router sees it.
//   history   every token id the peers hold for `session`. A rebuild re-feeds
//             it. A chat loaded from storage has a history and no session.
//   session, key   minted on the first job.
//   parked    the chat was switched away from and back. A failure on the next
//             job is reported as a resume, not a departure.
//   stale     the peers' state cannot be continued from `history` (a rewind
//             through recurrent layers, or an edit in another tab). The next
//             job rebuilds.
export function makeConversation({ mesh = 'global', history = [] } = {}) {
    return { mesh, history: Array.from(history), session: null, key: null,
             parked: false, stale: false,
             // Tokens of the last prompt the peers already held, so it was
             // never sent (sendPrompt()/send()); and whether to stop probing
             // for them, set when a prompt that adopted failed anyway.
             shared: 0, noProbe: false,
             // Tokens of the last prompt that were sent and then answered from
             // another session's result rather than computed (stage.js's
             // #reused). Kept apart from `shared` because that one is a control
             // signal too — a prompt that adopted must not probe again on a
             // retry, since the entry peer no longer has its ids, and a prompt
             // whose chunks were merely reused still has all of them. They are
             // added together only where the turn is reported (`lastShared`).
             reused: 0 };
}

// `runner` is a getter: there is no Runner until the download starts, and
// never one for a spectator. `onRepair(err, tokens, reason)` may return a
// function, called when the rebuild finishes. `reason` is 'repair' (a peer
// failed, `err` says how), 'resume' (a parked or stored chat with no caches)
// or 'rewind' (see rewind()).
//
// `mesh` is the scope conversations are made in and checked against (room.js's
// historyTag). `hybrid` says the checkpoint has linear_attention blocks, whose
// state rewind() cannot trim. `hybrid` and `eos` come from the manifest and
// can be set after construction.
export function makeRouter({
    net,
    mesh = 'global',
    hybrid = false,
    runner = () => null,
    onChange = () => {},
    onRepair = () => {},
    onFix = () => {},
    onProgress = () => {},
    isCancelled = () => false,
    gpu = () => null,              // this tab's adapter name, for a profiled hop
    // qwen4's PLE: () => { cfg, reader } (web/ple.js) once the engine loaded
    // a manifest with an n-gram table; () => null otherwise.
    ple = () => null,
    // DeepSeek-V4.1's Engram: () => { cfg, hasher, tables, reader } once loaded.
    engram = () => null,
    ctxMax = () => DEFAULT_CTX,    // the mesh's context window, in tokens
    jobTimeout = JOB_TIMEOUT,
    ackTimeout = ACK_TIMEOUT,
    ackRate = ACK_RATE,
    ackCap = ACK_CAP,
    maxRepairs = MAX_REPAIRS,
    maxFixes = MAX_FIXES,
    maxLocalReplay = MAX_LOCAL_REPLAY,
    prefillWindow = PREFILL_WINDOW,
    probeTimeout = PROBE_TIMEOUT_MS,
    // Content-address pages and ask the path for a prefix it may already hold
    // (?share=0 turns both off, here and in the Runner).
    share = true,
    maxBackoff = MAX_BACKOFF,
    ackRecover = ACK_RECOVER,
    rebuildBackoff = REBUILD_BACKOFF_MS,
    // Whether this peer, as the head, runs the closed loop. When off, it
    // answers loop jobs without feeding. Tests use this.
    closedLoop = true,
} = {}) {
    const routes = new Map();      // `${session}|${cursor}` -> who picks it up there
    const upstream = new Map();    // `${session}|${cursor}` -> who handed it over
    const outbound = new Map();    // `${session}|${cursor}` -> the job in flight there
    const fixes = new Map();       // `${session}|${cursor}` -> repairs since a success
    const acks = new Map();        // `${session}|${cursor}` -> { timer, to }: the hop
                                    // that has not yet acked a job
    const pending = new Map();     // session -> { resolve, reject, timer }
    const fills = new Map();       // session -> a prompt's prefill chunks in flight
                                    // (sendFills())
    const links = new Map();       // `${session}|${cursor}` -> { rtt, send }: timing of
                                    // the last hand-off across that boundary
    const loads = new Map();       // peer -> { w, p, at }: its active work in positions,
                                    // its ms per position, when it last acked
    const assigned = new Map();    // peer -> { n, at }: positions routed to it since
                                    // its last ack
    const rtts = new Map();        // peer -> averaged ack round trip, ms
    const rttvars = new Map();     // peer -> mean deviation of its ack round trip, ms
    const planned = new Map();     // session -> { n, at }: positions I chose to run for
                                    // it, until its cut exists here
    const senders = new Map();     // session -> Set of peers that handed me a job
    const chains = new Map();      // session -> a promise of { acc, at }: the content
                                   // hash chain this peer has verified (verifyHash)
    const probes = new Map();      // session -> { settle, cancel, key }: a prefix probe
                                   // out on the path, waiting for its `held`
    // What the probes have said, for the dev harness and the GPU suite: how
    // many were answered, how many found the whole offered prefix, how many
    // found part of it, and of those how many were the head alone holding more
    // than the path's minimum. The last is what says whether a partial hit is
    // worth handling asymmetrically.
    const shared = { probes: 0, full: 0, partial: 0, headOnly: 0, silent: 0 };
    // Consecutive probes nothing answered, and when to try again once that
    // ran out of patience. See PROBE_GIVEUP.
    let probeSilence = 0, probeMuteUntil = 0;
                                    // of it. They may `free` it here.

    // The head's side of the closed loop, per session: the key its loop jobs
    // carry (a `halt` must match it), the context its penalties are computed
    // from, whether a halt has arrived, and how far it has fed. Kept after the
    // loop ends, so a duplicate job cannot restart it.
    const heading = new Map();     // session -> { key, id, ctx|null, halt, fedTo, ended }
    let loops = 0;                 // the id of the last loop this tab opened
    // The entry's side: the loop the enqueuer opened last, per session. Only
    // that loop may feed the session (runJob()).
    const current = new Map();     // session -> loop id
    // session -> a promise that settles once that session's latest PLE-row
    // job has been handed to the runner (see runJob).
    const pleOrder = new Map();
    // The enqueuer's side: a reply being streamed, per session (decode()).
    const streams = new Map();     // session -> stream state

    // The active conversation, and every session this tab has minted. Answers
    // and errors for a parked chat are also handled here.
    let conv = makeConversation({ mesh });
    const own = new Map();         // session -> conversation

    let repairs = 0;               // rebuilds spent on the turn in flight
    let repaired = 0;              // hand-offs this peer fixed for somebody else
    let ran = 0;                   // token positions this peer has run, all sessions
    let eos = 0;                   // end-of-text id, from the manifest

    let extended = 0;              // ack waits re-armed on an open channel
    let dead = 0;                  // ack waits that reached ackCap anyway

    let backoff = 0;               // halvings of prefillWindow in force
    let clean = 0;                 // consecutive acks with no re-arm
    // DeepSeek V4.1's dims, from the manifest (the `ds` setter), else null.
    // Their jobs are paced on a full link instead of refused (net.js send()'s
    // `pace`), their prefill window is sized in bytes (FILL_BYTES), and only
    // they may ask for q8 rows (`wire`).
    let dsDims = null;
    const paced = (h) => ({ pace: !!dsDims && h?.k === 'job' });

    // Bytes of one T_MAX prefill chunk on the wire, for DeepSeek V4.1 at row
    // wire `wire`; 0 for any other model.
    const chunkBytes = (wire) => (dsDims
        ? T_MAX * (wireRowBytes(rowWidth(dsDims), wire) + dsSideRowBytes(dsDims, ctxMax())) : 0);

    // Chunks of one prompt in flight, after any backoff. Read per chunk, so a
    // window that shrinks mid-prompt takes effect on the next one.
    const window = (wire = 'f16') => {
        const bytes = chunkBytes(wire);
        const cap = bytes > 0 ? Math.max(1, Math.floor(FILL_BYTES / bytes)) : prefillWindow;
        return Math.max(1, Math.min(prefillWindow, cap) >> backoff);
    };
    // The row wire a request asks for: q8 only on DeepSeek V4.1.
    const wireOf = (opts) => (dsDims && opts?.wire === 'q8' ? 'q8' : null);

    // An ack wait was re-armed on an open link: the link is losing packets.
    function stalling() {
        clean = 0;
        if (backoff >= maxBackoff) return;
        backoff++;
        console.warn(`backing off to ${window()} prefill chunks in flight, from ${prefillWindow}`);
        onChange();
    }

    // An ack arrived. One that needed no re-arm counts towards recovery.
    function acked(wasExtended) {
        if (wasExtended || backoff === 0) return;
        if (++clean < ackRecover) return;
        clean = 0;
        backoff--;
        onChange();
    }

    // Mint a session and key for `c`. The id says who asked and roughly when,
    // so it is guessable. The key is the secret.
    const newSession = (c) => {
        minted = Math.max(minted + 1, Date.now());
        const bytes = crypto.getRandomValues(new Uint8Array(16));
        c.key = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
        c.session = `${net?.id ?? 'x'}-${minted.toString(36)}`;
        own.set(c.session, c);
    };

    // --- Routing ---

    // Also checks readiness: submitJob() calls route() locally, which skips
    // hops()'s ready filter, and a peer that is still downloading must not
    // take its own job.
    function iCanRun(pos) {
        return !!runner()?.holds(pos) && !!net.me?.ready;
    }

    // `raw` is the buffer a message arrived in, forwarded as-is. `from` is the
    // peer on the other end of the channel it arrived on, or null for a message
    // this tab produced. `from` comes from the connection, not the header, so
    // the reverse path is authenticated.
    function route(h, payload, raw = null, from = null, side = null) {
        // A probe routes by cursor, as a job does, so it measures and pins the
        // path the jobs will take. Everything else is addressed.
        const mine = h.k === 'job' || h.k === 'probe' ? iCanRun(h.pos) : h.to === net.id;
        if (mine) return deliver(h, payload, from, side);
        if (h.to != null && !net.has(h.to)) return;   // its addressee left

        // Relay an answer only from a peer that could have produced or carried it.
        if ((h.k === 'tok' || h.k === 'filled') && from != null && !net.mayAnswer(from)) {
            console.warn(`dropped a ${h.k} for peer ${h.to} from peer ${from}, which cannot answer`);
            return;
        }

        if (h.k === 'job') {
            if (from != null) {
                const ttl = (h.ttl ?? (TTL + (net.positions || 0))) - 1;
                if (ttl <= 0) {
                    console.warn(`dropped a job for session ${h.s} at ${h.pos}: hop budget spent`);
                    remember(h.s, h.pos, from);
                    return fail(h, null);
                }
                return forward({ ...h, ttl }, payload, null, from, from, undefined, side);
            }
            return forward(h, payload, raw, from, null, undefined, side);
        }
        // A peer that cannot run the probe's cursor relays it, exactly as it
        // relays a job it cannot run: it computes nothing, so it adds nothing
        // to `each` and lowers no count.
        if (h.k === 'probe') {
            const ttl = (h.ttl ?? (TTL + (net.positions || 0))) - 1;
            if (ttl <= 0) {
                console.warn(`dropped a probe for session ${h.s} at ${h.pos}: hop budget spent`);
                return answerHeld(h, 0, h.each ?? []);
            }
            return forwardProbe({ ...h, ttl }, from);
        }

        // An answer can circle when its addressee is in the roster but nobody
        // has an open link to it yet. Answers are ~60 bytes, so repacking with
        // a decremented ttl is cheap.
        const ttl = (h.ttl ?? (TTL + (net.positions || 0))) - 1;
        if (ttl <= 0) {
            console.warn(`dropped a ${h.k} for peer ${h.to}: hop budget spent`);
            return;
        }
        h = { ...h, ttl };

        // Anything I cannot reach goes to the hub, which links to everyone.
        const to = net.linked(h.to) ? h.to : net.hub;
        if (!net.send(to, h, payload)) fail(h, to);
    }

    // Hand a probe on, and nothing more. Deliberately not forward(): that
    // writes `outbound` and arms an ack, which would make the boundary
    // repairable and have a probe that is simply slow look like a dead peer,
    // and it clears `fixes`, which would let a probe reset another chat's
    // repair budget. A probe carries no rows, so there is nothing to replay
    // and nothing to repair — a probe that does not come back is a miss, which
    // costs the prompt the prefix it would have skipped and nothing else.
    //
    // The pin it leaves is the pin a first job would have left, by the same
    // hops() call, so there is nothing to release when it fails.
    function forwardProbe(h, skip = null) {
        for (const to of hops(h.s, h.pos)) {
            if (skip != null && to === skip) continue;
            if (!net.send(to, h, null)) continue;
            return pin(h.s, h.pos, to);
        }
        // Nowhere to ask. Answering 0 rather than leaving the enqueuer on its
        // timeout, so the prompt starts now and in full.
        return answerHeld(h, 0, h.each ?? []);
    }

    // The probe's answer, addressed home like a `filled`.
    function answerHeld(h, chunks, each) {
        const msg = { k: 'held', s: h.s, key: h.key, to: h.from, chunks, each,
                      ttl: TTL + (net.positions || 0) };
        if (h.from === net.id) return route(msg, null);
        const to = net.linked(h.from) ? h.from : net.hub;
        if (to != null) net.send(to, msg, null);
    }

    // Separate from route() because runJob() must not go back through iCanRun:
    // a peer stops early when another holder reaches further. Returns true when
    // the job was sent (or repaired), false when no send succeeded. With
    // `notify: false`, immediate send failures do not trigger repair() or
    // fail() — used by feed() so the enqueuer receives `fed: false` instead of
    // an `err` + rebuild.
    function forward(h, payload, raw = null, from = null, skip = null, { notify = true } = {}, side = null) {
        // Keyed by the cursor the job leaves at (runJob() already moved it), so
        // `upstream` and `routes` share keys and fail() can look it up.
        // Recorded before the send so it is set even when the send fails.
        if (from != null) remember(h.s, h.pos, from);

        // Try every candidate. A pinned boundary has at most one (see hops()).
        const key = `${h.s}|${h.pos}`;
        const all = hops(h.s, h.pos);
        const cands = skip != null ? all.filter((id) => id !== skip) : all;
        for (const to of cands) {
            if (!net.send(to, raw ?? h, payload, side, paced(h))) continue;
            // `outbound` keeps the latest job, to re-send if this boundary
            // breaks. A successful crossing resets the repair budget. A replay
            // does neither: it is part of a repair, and counting it would let
            // two peers reset each other's budget indefinitely.
            if (!h.replay) { put(outbound, key, h); fixes.delete(key); armAck(key, h, payload, raw, to, side); }
            pin(h.s, h.pos, to);
            return true;
        }

        if (!notify) return false;

        // A hop that is present but backed up refuses the job. The session's
        // caches are intact, and a repair would add a replay to the load.
        const full = cands.find((id) => net.backedUp?.(id));
        if (full !== undefined) { fail(h, full, true); return false; }

        // Only a pinned boundary is repaired. Unpinned, the loop above already
        // tried every candidate.
        if (routes.has(key) && repair(h, payload, raw, cands[0] ?? skip ?? null, side)) return true;
        fail(h, cands[0] ?? null);
        return false;
    }

    // Who this session's cursor may be handed to at `pos`, best first. A pinned
    // boundary returns only its pin, or nothing if that peer is not a ready
    // holder of `pos`. Nothing means an error to repair; the pin is not
    // re-picked here.
    //
    // Keyed by boundary and session: a tab holding 10-19 that also prompts
    // pins a hop at 0 for its own jobs and another at 20 for the work it ran.
    function hops(s, pos) {
        const pinned = routes.get(`${s}|${pos}`);
        if (pinned !== undefined) {
            return net.next(pos).includes(pinned) ? [pinned] : [];
        }

        return rankAt(pos);
    }

    // Ready holders of `pos`, best first: an open link (ICE costs a second),
    // then the least loaded, then the one that reaches furthest. With every
    // speed known, "least loaded" is in ms and includes the link's measured
    // round trip, which a token pays on every hop. With no load reported
    // anywhere, that is reach alone. Never me: I either declined this job in
    // route() or chose to stop here.
    function rankAt(pos) {
        const ids = net.next(pos).filter((id) => id !== net.id);
        const ls = new Map(ids.map((id) => [id, loadOf(id)]));
        const timed = ids.every((id) => ls.get(id).p != null);
        const busy = (id) => cost(ls.get(id), 0, 0, timed) + (timed ? rtts.get(id) ?? 0 : 0);
        const rank = (id) => [net.linked(id) ? 0 : 1, busy(id), -net.reach(id, pos), id];
        return ids.sort((a, b) => {
            const [x, y] = [rank(a), rank(b)];
            return (x[0] - y[0]) || (x[1] - y[1]) || (x[2] - y[2]) || (x[3] - y[3]);
        });
    }

    // A peer's load: active sessions (`n`) and the positions they run there
    // (`w`), its ms per position (`p`, null if unknown), its fixed ms per job
    // (`o`) and how long jobs wait in its queue (`q`). Mine from my runner;
    // another's from its last ack, plus what I routed to it in the last
    // ASSIGN_TTL_MS, which its report may not include yet. A report older
    // than LOAD_TTL_MS, or none (an older page), counts as idle.
    function loadOf(id) {
        const now = performance.now();
        if (id === net.id) {
            const r = runner();
            // Sessions planned here but not yet run count too, so a burst of
            // new chats does not all see an idle peer.
            let n = r?.active ?? 0, w = r?.load ?? 0;
            for (const [s, x] of planned) {
                if (now - x.at >= ASSIGN_TTL_MS || r?.cuts?.has(s)) planned.delete(s);
                else { n++; w += x.n; }
            }
            return { n, w, p: r?.msPerPos ?? null, o: r?.overheadMs ?? 0, q: r?.queueMs ?? 0 };
        }
        const l = loads.get(id);
        const fresh = l && now - l.at < LOAD_TTL_MS;
        if (l && !fresh) loads.delete(id);
        const a = assigned.get(id);
        const recent = a && now - a.at < ASSIGN_TTL_MS;
        if (a && !recent) assigned.delete(id);
        return {
            n: (fresh ? l.n : 0) + (recent ? a.n : 0),
            w: (fresh ? l.w : 0) + (recent ? a.w : 0),
            p: fresh ? l.p : null, o: fresh ? l.o : 0, q: fresh ? l.q : 0,
        };
    }

    // Drop telemetry for peers that have left the roster so long-lived peers
    // do not accumulate entries keyed by monotonically increasing peer ids.
    // Gated on roster changes so steady-state per-token acks pay only O(1)
    // comparisons instead of scanning all maps and calling net.has().
    let lastPeers = null, lastPeerLen = -1, lastPeerTail = null;
    function prunePeers() {
        const peers = net.peers;
        if (!Array.isArray(peers)) return;
        const tail = peers.length ? peers[peers.length - 1]?.id : null;
        if (peers === lastPeers && peers.length === lastPeerLen && tail === lastPeerTail) return;
        lastPeers = peers;
        lastPeerLen = peers.length;
        lastPeerTail = tail;
        const alive = new Set(peers.map((p) => p.id));
        for (const map of [loads, assigned, rtts, rttvars]) {
            for (const id of map.keys()) {
                if (!alive.has(id)) map.delete(id);
            }
        }
    }

    // Per-peer telemetry maps are capped at ROUTES with LRU eviction.
    function putPeer(map, key, value) {
        if (map.has(key)) map.delete(key);
        else if (map.size >= ROUTES) map.delete(map.keys().next().value);
        map.set(key, value);
    }

    // A peer's busy time per token round if it takes `more` positions in
    // `extra` more sessions: each session costs the fixed per-job part, and
    // each position the per-position part. So a path through fewer peers
    // pays fewer fixed parts. In positions when a speed is unknown.
    const cost = (l, more, extra, timed) => timed
        ? (l.n + extra) * l.o + (l.w + more) * l.p
        : l.w + more;

    // Count a session of `w` positions as on its way to `id`. Kept for
    // ASSIGN_TTL_MS, past its next ack: the ack is sent before the job runs,
    // so it does not include the new session yet.
    function assign(id, w) {
        prunePeers();
        const now = performance.now();
        const a = assigned.get(id);
        const prior = a && now - a.at < ASSIGN_TTL_MS ? a : { n: 0, w: 0 };
        putPeer(assigned, id, { n: prior.n + 1, w: prior.w + w, at: now });
    }

    // Every per-boundary map is capped at ROUTES, oldest out first.
    function put(map, key, value) {
        if (!map.has(key) && map.size >= ROUTES) map.delete(map.keys().next().value);
        map.set(key, value);
    }

    // Pinned on send success only. A failed send allocated no KV cache.
    function pin(s, pos, to) {
        const key = `${s}|${pos}`;
        if (routes.has(key)) return;
        put(routes, key, to);
    }

    // Record who handed this session's cursor over at `pos`. The first sender
    // is kept: a session enters a peer from one place only.
    function remember(s, pos, id) {
        const key = `${s}|${pos}`;
        if (upstream.has(key)) return;
        put(upstream, key, id);
    }

    // The wait for one hop's ack, before the message's size is allowed for.
    // `ackTimeout` is the floor, so a near peer is unaffected. Above it the
    // estimate is the peer's smoothed round trip plus four mean deviations,
    // as TCP sizes its retransmit timeout, so a far or relayed peer is not
    // suspected for being far. Bounded by ackCap, which bounds the wait anyway.
    function ackRto(to) {
        const srtt = rtts.get(to);
        if (srtt == null) return ackTimeout;
        const v = rttvars.get(to) ?? srtt / 2;
        return Math.min(Math.max(ackTimeout, srtt + 4 * v), ackCap);
    }

    // Wait for the next hop to ack the job just sent. Not armed for a replay,
    // which is never acked.
    //
    // The far end acks once the whole message has arrived, but send() returns
    // when it is queued. A prefill's residual stream is half a megabyte or
    // more and can take seconds to cross a relayed link. So if the link's send
    // queue is still shrinking at expiry, the wait is extended: that is
    // positive evidence the bytes are still leaving, and it is not capped.
    //
    // An expiry on a channel that is still open is NOT a death. A lost packet
    // on a visitor's Wi-Fi stalls the link for a second or two, and an SCTP
    // retransmit timeout alone can consume a whole ackTimeout. Declaring the
    // hop dead there drops the session and re-feeds the entire context over
    // the same degraded link, which causes more loss: that is the meltdown in
    // PLAN-mesh-resilience.md §2. So while net.alive() holds, the wait is
    // re-armed with a doubling step until `ackCap` has passed since the send.
    // Repair and failure are for a channel that is closed or marked dead
    // (#linkFailed), for a send that failed outright (forward() never arms a
    // wait then), or for the cap.
    //
    // The first wait is this peer's retransmit estimate (ackRto) plus the
    // message's size at ACK_RATE, since the queue empties into SCTP before the
    // bytes arrive.
    function armAck(key, h, payload, raw, to, side = null) {
        clearAck(key);   // a new send at this boundary replaces any earlier wait
        const wait = { to, past: h.past, sentAt: performance.now(),
                       queued: net.buffered?.(to) ?? 0, step: 0, waits: 0 };
        const bytes = raw?.byteLength ?? ((payload?.byteLength ?? 0) + (side?.byteLength ?? 0));
        const first = ackRto(to) + bytes / ackRate * 1000;
        const expire = () => {
            const queued = net.buffered?.(to) ?? 0;
            if (wait.queued > 0 && queued < wait.queued) {
                wait.queued = queued;
                wait.timer = setTimeout(expire, ackTimeout);
                return;
            }
            const waited = performance.now() - wait.sentAt;
            const left = ackCap - waited;
            if (left > 0 && (net.alive?.(to) ?? net.linked?.(to) ?? false)) {
                if (wait.waits === 0) {
                    console.warn(`peer ${to} has not acked ${h.s} at ${h.pos} after `
                        + `${Math.round(waited)}ms, but the link is open. Waiting up to `
                        + `${(ackCap / 1000).toFixed(1)}s before repairing.`);
                }
                wait.waits++;
                wait.step = Math.min(wait.step ? wait.step * 2 : ackTimeout, ACK_STEP_MAX);
                wait.timer = setTimeout(expire, Math.min(wait.step, left));
                extended++;
                stalling();
                return;
            }
            if (wait.waits > 0) {
                dead++;
                console.warn(`peer ${to} did not ack ${h.s} at ${h.pos} within `
                    + `${(ackCap / 1000).toFixed(1)}s on an open link. Treating it as dead.`);
            }
            acks.delete(key);
            // Whatever of this session still waits to be paced onto the link
            // goes no further: the session is failed or repaired from here.
            net.unpace?.(to, h.s);
            // Backed up and not draining: a busy refusal.
            if (net.backedUp?.(to)) return fail(h, to, true);
            if (routes.has(key) && repair(h, payload, raw, to, side)) return;
            fail(h, to);
        };
        wait.timer = setTimeout(expire, first);
        // `sentAt` is taken after the send returned, so the round trip
        // excludes packing, which the caller times separately.
        acks.set(key, wait);
    }

    function clearAck(key) {
        const w = acks.get(key);
        if (!w) return;
        clearTimeout(w.timer);
        acks.delete(key);
    }

    // An `err` header carries no cursor, so the previous hop is looked up by
    // session alone. A peer that is not the enqueuer sees a session enter at
    // one place, so there is at most one match.
    function backwards(s) {
        for (const [key, id] of upstream) if (key.startsWith(`${s}|`)) return id;
        return null;
    }

    // The boundary this peer hands `s` over at. Not called for the enqueuer's
    // own sessions.
    function outgoing(s) {
        for (const key of outbound.keys()) if (key.startsWith(`${s}|`)) return key;
        return null;
    }

    // Everything this tab remembers about a session's routing. Separate from
    // forget() because a `free` for another tab's session needs only this and
    // not `pending`, which belongs to the enqueuer.
    function drop(s) {
        for (const key of routes.keys()) {
            if (key.startsWith(`${s}|`)) routes.delete(key);
        }
        for (const key of upstream.keys()) {
            if (key.startsWith(`${s}|`)) upstream.delete(key);
        }
        for (const key of outbound.keys()) {
            if (key.startsWith(`${s}|`)) { outbound.delete(key); fixes.delete(key); }
        }
        // clearAck, not delete: the value holds a running timer.
        for (const key of acks.keys()) {
            if (key.startsWith(`${s}|`)) clearAck(key);
        }
        for (const key of links.keys()) {
            if (key.startsWith(`${s}|`)) links.delete(key);
        }
        planned.delete(s);
        senders.delete(s);
        heading.delete(s);
        current.delete(s);
        chains.delete(s);
        dropProbe(s);
    }

    // Tell every peer this tab handed `s` to that the session is over, so its
    // KV goes back to the pool. Each receiver passes it on along its own pins.
    //
    // Advisory: no ack, no retry. An evicted pin, a repair or a dropped message
    // can stop it early, and the runner's idle eviction reclaims the frame
    // anyway.
    //
    // It cannot loop: #exit() puts every cut past the entry cursor, so pins
    // only point further along the line.
    function freeSession(s) {
        for (const key of routes.keys()) {
            if (!key.startsWith(`${s}|`)) continue;
            route({ k: 'free', s, to: routes.get(key) });
        }
    }

    // A clean end of a session: release its cache here (a tab that holds blocks
    // and prompts runs its own first stretch), free it along the chain, then
    // forget it locally. The order matters: freeSession() reads the pins that
    // forget() deletes.
    //
    // Not used by recover(). A failed session's repair traffic (an `err`
    // travelling back, a replay travelling forward) may be in flight and needs
    // the caches and boundary logs. Those are left to idle eviction.
    function retire(s) {
        runner()?.release(s);
        freeSession(s);
        forget(s);
    }

    // Local only: no release, no message. Safe to call during a failure.
    function forget(s) {
        drop(s);
        own.delete(s);
        fills.get(s)?.fail(Object.assign(new Error('the chat was closed'), { cancelled: true }));
        const job = pending.get(s);
        if (!job) return;
        clearTimeout(job.timer);
        pending.delete(s);
    }

    // --- Local repair: fix the hand-off at the peer that made it ---

    // Send a boundary's rows to `to`, chunked at T_MAX, each chunk with its own
    // `past`.
    //
    // Starts from row 0 and is forwarded by the ordinary rule. The replacement
    // picks its own cut, so later peers may take the session at different
    // cursors. Rewriting the whole path with the same inputs is idempotent.
    //
    // `upto` is the failed job's `past`, not the log's length: the log also
    // holds the job's own rows, which the re-sent job carries.
    //
    // Refuses when the log is shorter than `upto`. A log restarted after its
    // session was released or evicted here can be shorter than the job, and
    // replaying past its end would send rows of zeros as the residual stream.
    function replay(s, key, at, upto, to, wire = null) {
        const log = runner()?.logs.get(s)?.get(at);
        if (!log || log.len < upto) return false;
        // A replayed job carries no ids, so a new holder below the PLE or
        // Engram blocks could not recompute their injection rows. Only a
        // sub-minimum claim puts a boundary there; the enqueuer rebuilds instead.
        if (ple() && at <= ple().cfg.layer + 1) return false;
        if (engram() && at <= engMaxPos()) return false;
        const H = rowWidth(runner().d);   // the boundary row: every hc stream
        for (let i = 0; i < upto; i += T_MAX) {
            const n = Math.min(T_MAX, upto - i);
            const sideSlice = log.sliceSide?.(i, n) ?? null;
            // The failed job's row wire: q8 is a function of each row alone,
            // so the replay frames the bytes the next peer first received.
            const h = { k: 'job', s, key, from: net.id, pos: at, past: i, n, replay: true,
                        ...(wire && { wire }),
                        ...(sideSlice?.meta && { side: sideSlice.meta }) };
            if (!net.send(to, h, log.rows.subarray(i * H, (i + n) * H), sideSlice?.bytes ?? null, paced(h))) {
                return false;
            }
        }
        return true;
    }

    // The peer that detects a dead next hop holds the log for that boundary,
    // so it repairs locally: drop the pin, pick another holder, replay what
    // this boundary already handed over, and send the job again.
    //
    // `failed` is excluded only when the send failed, since that link is down.
    // A peer that answered with an `err` is reachable and may be the only
    // holder of the position. An evicted cache there needs the replay, so the
    // err path passes null.
    //
    // Links are ordered and Runner.run queues, so the chunks and the job after
    // them execute in order at every hop.
    function repair(h, payload, raw, failed, side = null) {
        if (h.past > maxLocalReplay) return false;

        const key = `${h.s}|${h.pos}`;
        if ((fixes.get(key) ?? 0) >= maxFixes) return false;

        const pinned = routes.get(key);
        routes.delete(key);                      // so hops() ranks every holder
        for (const to of hops(h.s, h.pos)) {
            if (to === failed) continue;
            if (!replay(h.s, h.key, h.pos, h.past, to, h.wire ?? null)) continue;
            if (!net.send(to, raw ?? h, payload, side, paced(h))) continue;
            put(fixes, key, (fixes.get(key) ?? 0) + 1);
            pin(h.s, h.pos, to);
            if (!h.replay) armAck(key, h, payload, raw, to, side);   // the replacement may be dead too
            repaired++;
            onChange();
            // Tell the enqueuer (`h.from`). This is not an answer.
            route({ k: 'fix', s: h.s, key: h.key, to: h.from, from: net.id, at: h.pos, rows: h.past });
            return true;
        }
        // Nothing took it. Restore the pin, so the boundary is not re-picked
        // onto a cold cache.
        if (pinned !== undefined) routes.set(key, pinned);
        return false;
    }

    // The error an `err` answer reports.
    function errOf(h) {
        const err = new Error(`peer ${h.from ?? ''}: ${h.msg}`);
        if (h.busy) err.busy = true;
        return err;
    }

    // This message cannot be sent on. For a job, answer the sender with an
    // `err` now so it does not wait for the timeout. An undeliverable answer
    // is dropped.
    //
    // `busy` means the hop is present but its link is backed up. It is a
    // capacity refusal like a runner's and is not repaired or rebuilt, since
    // either would send more over the full link.
    function fail(h, to, busy = false) {
        const why = busy ? `the link to peer ${to} is backed up; try again in a moment`
            : to == null ? `no peer that can run position ${h.pos} is reachable`
            : `peer ${to} is unreachable`;
        if (h.k !== 'job') return console.warn('dropped a message:', why);

        // Back one hop, to the peer that handed the job over. `h.from` covers
        // the enqueuer's own job.
        const back = upstream.get(`${h.s}|${h.pos}`) ?? h.from;
        route({ k: 'err', s: h.s, key: h.key, to: back, from: net.id, past: h.past, msg: why,
                busy: busy || undefined });
    }

    function deliver(h, payload, from = null, side = null) {
        if (h.k === 'job') {
            // A set: a repair can hand the same session in from another peer,
            // and either may free it.
            if (from != null) put(senders, h.s, (senders.get(h.s) ?? new Set()).add(from));
            // Ack before any GPU work. Not for a job this tab handed itself
            // (`from == null`) or a replay; nobody waits on those.
            if (from != null && !h.replay) {
                const r = runner();
                const round = (x) => Math.round(x * 100) / 100;
                net.send(from, { k: 'ack', s: h.s, to: from, at: h.pos, past: h.past,
                                 ...(Number.isFinite(r?.load) && {
                                     w: r.load, n: r.active, q: round(r.queueMs),
                                     ...(r.msPerPos != null && { p: round(r.msPerPos) }),
                                     ...(r.overheadMs != null && { o: round(r.overheadMs) }),
                                 }) });
            }
            return runJob(h, payload, from, side);
        }

        // A probe this peer can run. Never acked and never answered with an
        // `err`: see forwardProbe().
        if (h.k === 'probe') return runProbe(h);

        if (h.k === 'ack') {
            const key = `${h.s}|${h.at}`;
            const w = acks.get(key);
            // Ignore an ack from a peer other than the one being waited on
            // (the wait can be re-armed for another peer after a repair), or
            // for an earlier prefill chunk than the one being waited on.
            if (w && w.to === from && (h.past === undefined || h.past === w.past)) {
                prunePeers();
                // The receiver's load, which plan() and rankAt() balance on.
                if (from != null && Number.isFinite(h.w)) {
                    const nonNeg = (x, d) => (Number.isFinite(x) && x >= 0 ? x : d);
                    const p = Number.isFinite(h.p) && h.p > 0 ? h.p : null;
                    putPeer(loads, from, {
                        w: Math.max(0, h.w), n: nonNeg(h.n, 0), p,
                        o: nonNeg(h.o, 0), q: nonNeg(h.q, 0), at: performance.now(),
                    });
                }
                // The receiver acks before any GPU work, so this is the hop's
                // network round trip. It is reported on the next job across
                // this boundary (runJob), since this job's trace has left.
                const rtt = Math.round((performance.now() - w.sentAt) * 100) / 100;
                put(links, key, { ...links.get(key), rtt });
                const prev = rtts.get(from);
                if (prev == null) {
                    putPeer(rtts, from, rtt);
                    putPeer(rttvars, from, rtt / 2);
                } else {
                    // Deviation first, against the old mean, as Jacobson/Karels
                    // specifies. `rtts` keeps its 0.8/0.2 weighting: plan() and
                    // rankAt() read it as a cost, and this must not move
                    // routing decisions.
                    putPeer(rttvars, from, 0.75 * (rttvars.get(from) ?? rtt / 2) + 0.25 * Math.abs(rtt - prev));
                    putPeer(rtts, from, 0.8 * prev + 0.2 * rtt);
                }
                acked(w.waits > 0);
                clearAck(key);
            }
            return;
        }

        // The session is over: release it here and pass the `free` along this
        // peer's own pins. Never acked or answered (see freeSession()).
        // Accepted only from a peer that handed the session over, so other
        // peers cannot drop a live chat's cache.
        if (h.k === 'free') {
            if (from != null && !senders.get(h.s)?.has(from)) {
                // No senders is normal for a tab that prompts and also holds
                // the end of the line: its own free comes back along the pins
                // after it has forgotten the session.
                if (senders.has(h.s)) {
                    console.warn(`ignored a free for ${h.s} from peer ${from}, which did not hand it over`);
                }
                return;
            }
            retire(h.s);
            return;
        }

        // Stop feeding a loop. Requires the key the loop's jobs carried, since
        // session ids are guessable.
        if (h.k === 'halt') {
            const loop = heading.get(h.s);
            if (loop && loop.key === h.key && !loop.ended) loop.halt = true;
            return;
        }

        // Another peer repaired a hand-off for this chat. Handled before the
        // lookup below because the job is still in flight.
        if (h.k === 'fix') {
            const f = fills.get(h.s);
            if (f && h.key === f.key) f.fixed(h);
            if (h.s === conv.session && h.key === conv.key) onFix(h);
            return;
        }

        if ((h.k === 'tok' || h.k === 'filled') && from != null && !net.mayAnswer(from)) {
            return console.warn(`dropped a ${h.k} from peer ${from}, which cannot answer`);
        }

        // A prefill chunk reached the end of the line.
        if (h.k === 'filled') {
            const f = fills.get(h.s);
            if (f && h.key === f.key) f.answer(h);
            return;
        }

        // How far the path holds this prompt's prefix. Not gated by
        // mayAnswer(), as `err` and `fix` are not: a `held` cannot produce a
        // wrong token, because the adopt names no pages — it consumes the lease
        // each peer's own probe left. A count that is too large is refused
        // `busy` by the first peer, and the prompt runs in full.
        if (h.k === 'held') {
            const p = probes.get(h.s);
            if (p && h.key === p.key) p.settle(h);
            return;
        }

        // An `err` for a job below where the current prompt started is late:
        // a prefill chunk of an earlier turn of this chat, still in flight
        // when that turn failed. It is not about the jobs now waiting.
        const late = (from) => h.k === 'err' && h.past < from;

        // An error stops the prompt's remaining prefill chunks. The job or
        // stream it belongs to handles it below.
        if (h.k === 'err') {
            const f = fills.get(h.s);
            if (f && h.key === f.key && !late(f.from)) f.fail(errOf(h));
        }

        // An answer in a reply this tab is streaming. Handled synchronously
        // because the next one may follow immediately.
        const stream = streams.get(h.s);
        if (stream && (h.k === 'tok' || h.k === 'err')) {
            if (h.key !== stream.key) {
                return console.warn(`dropped a ${h.k} for ${h.s} with the wrong key`);
            }
            if (late(stream.from)) return console.warn(`dropped a late err for ${h.s} at ${h.past}: ${h.msg}`);
            return h.k === 'tok' ? accept(stream, h) : failed(stream, h);
        }

        const job = pending.get(h.s);
        // Drop an answer with the wrong key. The job stays pending.
        if (job && h.key !== job.key) {
            return console.warn(`dropped a ${h.k} for ${h.s} with the wrong key`);
        }
        // Drop a token sampled for an earlier job of this session (one a hop
        // gave up on that ran anyway). Accepting it would shift every later
        // token by one. A `tok` without `past` is accepted.
        if (job && h.k === 'tok' && h.past !== undefined && h.past !== job.past) {
            return console.warn(`dropped a late tok for ${h.s} (past ${h.past}, waiting on ${job.past})`);
        }
        if (job && late(job.from)) return console.warn(`dropped a late err for ${h.s} at ${h.past}: ${h.msg}`);
        if (job) {
            pending.delete(h.s);
            clearTimeout(job.timer);
            if (h.k === 'err') job.reject(errOf(h));
            else job.resolve(h);
            return;
        }

        if (h.k !== 'err') return;                     // a stale tok, e.g. after New chat

        // An `err` about a hand-off this peer made downstream: a dead next hop
        // or an evicted cache. This peer holds the log for that boundary, so
        // it tries a local repair. `outbound` names the boundary and the last
        // job sent across it, which is re-sent with the log's tail as its
        // payload. The replay before it covers any earlier prefill chunks
        // still in flight.
        //
        // Skipped for this tab's own sessions: either the timeout fired and
        // recover() is rebuilding, or the chat is parked and left to idle
        // eviction. Skipped for `busy`: the peer has no room, and a replay
        // would take capacity from another chat. Skipped for `nospec`: nothing
        // is broken, the enqueuer re-sends the job plain. All are passed back.
        const out = h.busy || h.nospec || own.has(h.s) ? null : outgoing(h.s);
        const sent = out && outbound.get(out);
        // The err must carry the key of the job this peer handed on.
        if (sent && h.key !== sent.key) {
            return console.warn(`dropped an err for ${h.s} with the wrong key`);
        }
        const log = sent && runner()?.logs.get(h.s)?.get(sent.pos);
        // The log must hold the job's own rows too (see replay()).
        if (log && log.len >= sent.past + sent.n) {
            const H = rowWidth(runner().d);   // the boundary row: every hc stream
            const rows = log.rows.subarray(sent.past * H, (sent.past + sent.n) * H);
            const hasSideLog = typeof log.sliceSide === 'function';
            const sideSlice = hasSideLog ? log.sliceSide(sent.past, sent.n) : null;
            const sentH = hasSideLog ? { ...sent, side: sideSlice?.meta ?? undefined } : sent;
            if (repair(sentH, rows, null, null, sideSlice?.bytes ?? null)) return;
        }

        // Otherwise one more hop back, through route() so the ttl is spent.
        const back = backwards(h.s);
        if (back == null || back === net.id) return;   // stale
        route({ ...h, to: back });
    }

    // How far to run a job that entered at `pos`. This is a proposal:
    // Runner.#exit decides, since a session that ran here before keeps the
    // boundary it started on.
    //
    // Where to hand the session on. Decided on its first job here and pinned
    // (Runner.#exit), so a session keeps its path.
    //
    // Only exits whose next peer reaches as far as the furthest exit's are
    // considered, so the choice never adds a hop. Among them:
    // - If sessions running here from `pos` already leave somewhere, the
    //   exit most of them use. Sessions with the same entry and exit share
    //   GPU passes here and at the next peer (stage.js batching), so joining
    //   them costs almost nothing, and a split would halve every pass.
    // - Otherwise the exit that evens out my work per token and the next
    //   peer's, so a pipeline of peers is not held up by one of them. A lone
    //   chat crosses the same positions in the same hops whatever the exit.
    // - With a speed unknown, the furthest exit.
    // Stopping short of my last position also routes around a hole at my
    // boundary.
    function plan(h) {
        const pos = h.pos;
        const r = runner();

        // The model ends inside this peer: run to the end and sample. Nobody
        // holds `positions`, so the loop below never returns it.
        if (r.have >= net.positions) return net.positions;

        // A session that ran here before keeps its cut.
        const cut = r.cuts?.get(h.s)?.get(pos);
        if (cut !== undefined) return cut;
        // So does a later prefill chunk of a session whose first is still
        // queued here — provided the plan has not expired and its exit still
        // has a live linked holder.
        const now = performance.now();
        const prior = planned.get(h.s);
        if (prior) {
            if (now - prior.at >= ASSIGN_TTL_MS) {
                planned.delete(h.s);
            } else if (prior.pos === pos) {
                if (prior.cut <= r.have
                    && net.next(prior.cut).some((id) => id !== net.id && net.linked(id))) {
                    return prior.cut;
                }
                planned.delete(h.s);
            }
        }

        // Every position I could stop at and who can pick it up there, e.g.
        // `{ 11: [c], 12: [d], 13: [q, f], 15: [] }`. Walk back from the
        // furthest. Only exits with an open link are candidates: the choice
        // is pinned for the session, and an extra hop is better than a
        // failed send.
        const exits = net.exits(pos, r.have);
        const cands = [];              // { at, who }, furthest first
        let reachable = null;
        for (let at = r.have; at > pos; at--) {
            const who = (exits.get(at) ?? []).filter((id) => id !== net.id);
            if (!who.length) continue;
            if (who.some((id) => net.linked(id))) cands.push({ at, who: rankAt(at)[0] });
            reachable ??= at;
        }
        // Nobody reachable can take it. Run as far as I can; route() reports
        // the failure.
        if (!cands.length) return reachable ?? r.have;

        const far = cands[0];
        const end = (c) => c.at + net.reach(c.who, c.at);
        let ok = cands.filter((c) => end(c) >= end(far));
        // DeepSeek V4.1's DSpark drafter runs where one pass crosses its
        // target layers and the head (split.js dsparkSpan): never hand a
        // session to a peer that would finish the line from inside that
        // span when an exit at or before it costs no extra hop.
        const span = dsparkSpan(r.d ?? {});
        if (span) {
            const keep = ok.filter((c) => c.at <= span[0] || end(c) < net.positions);
            if (keep.length) ok = keep;
        }
        const me = loadOf(net.id);
        const them = ok.map((c) => loadOf(c.who));
        const take = (c) => {
            put(planned, h.s, { n: c.at - pos, at: performance.now(), pos, cut: c.at });
            assign(c.who, net.reach(c.who, c.at));
            return c.at;
        };
        // Join the exit the sessions running here from `pos` use, including
        // ones planned and not yet run. Ties go to the further exit.
        const groups = r.groups?.(pos) ?? new Map();
        for (const [s, x] of planned) {
            if (now - x.at >= ASSIGN_TTL_MS) { planned.delete(s); continue; }
            if (x.pos === pos) groups.set(x.cut, (groups.get(x.cut) ?? 0) + 1);
        }
        // Prefix affinity, as an input to Join rather than a rule beside it, so
        // one place decides where a session goes and it already knows about
        // batching. A cut this peer already holds the prompt's prefix behind is
        // worth about as much as a session to join: adopting it skips the whole
        // prefill, where Balance spreading two sessions with one prefix across
        // two exits is the commonest way a symmetric hit becomes a partial one.
        if (h.k === 'probe') {
            for (const c of ok) {
                if (r.hasPrefix?.(h, c.at)) groups.set(c.at, (groups.get(c.at) ?? 0) + 1);
            }
        }
        let join = null;
        for (const c of ok) if ((groups.get(c.at) ?? 0) > (groups.get(join?.at) ?? 0)) join = c;
        if (join) return take(join);

        // Balancing needs every peer's measured speed. Counted in positions,
        // a slow peer looks as fast as a quick one, so until then the path is
        // the furthest.
        const timed = me.p != null && them.every((l) => l.p != null);
        if (!timed) return take(ok[0]);

        // The exit after which the busier of the two carries least. Ties go
        // to the further exit, which `ok` lists first. An earlier exit hands
        // the next peer more, so it is skipped when that peer's queue is
        // already longer than mine.
        let best = 0, score = Infinity;
        ok.forEach((c, i) => {
            if (c !== far && them[i].q > me.q + QUEUE_SLACK_MS) return;
            const x = Math.max(cost(me, c.at - pos, 1, true),
                               cost(them[i], net.reach(c.who, c.at), 1, true));
            if (x < score) { best = i; score = x; }
        });
        return take(ok[best]);
    }

    // Measure the prefix this peer holds, append it to the picture the answer
    // carries, and hand the probe on. Synchronous throughout: plan() and the
    // Runner's index are Map reads, and a probe behind a prefill in the GPU
    // queue would cost what it is there to save.
    //
    // `chunks` is the running minimum over the path and the only field the
    // enqueuer acts on, because a peer can skip a prefix only if nothing
    // downstream needs the rows it would have produced for it — which is to
    // say only if every peer after it skips too. `each` is every peer's own
    // extent, which costs a few bytes and is the only way to see whether a
    // partial hit is the head's or an upstream peer's.
    function runProbe(h) {
        const r = runner();
        const want = plan(h);
        let mine = 0;
        try {
            mine = r.probe?.(h, want) ?? 0;
        } catch (e) {
            console.warn(`probe for session ${h.s} failed here: ${e.message}`);
        }
        const chunks = Math.min(h.chunks ?? Infinity, mine);
        const each = [...(h.each ?? []), { id: net.id, chunks: mine }];
        if (want >= net.positions) return answerHeld(h, chunks, each);
        // The same stamp runJob() makes, byte for byte, or the next peer keys
        // the same page differently and holds nothing the probe can find.
        return forwardProbe({ ...h, pos: want, chunks, each,
                              path: [...(h.path ?? []), `${want}@${net.id}`] });
    }

    async function runJob(h, hidden, from = null, side = null) {
        // At the entry, only the loop the enqueuer opened last may feed the
        // session. A head-fed job of any other loop is dropped. Such a job can
        // arrive when a late repair revives a loop after its reply ended or
        // after a new turn started, and it would write the same rows as the
        // live loop. Every turn, resend and rebuild opens a new loop. Any job
        // from the enqueuer ends the previous loop, including plain prefill
        // chunks, which carry no loop.
        if (h.pos === 0 && !h.replay) {
            if (!h.auto) put(current, h.s, h.loop?.id ?? null);
            else if (current.has(h.s) && current.get(h.s) !== h.loop?.id) {
                return console.warn(`dropped a job of loop ${h.loop?.id} of ${h.s}, which is no longer its loop`);
            }
        }
        // A frame an earlier peer fenced: pass it on, computing nothing.
        if (h.fenced) return passFenced(h);
        try {
            const t0 = performance.now();
            // At position 0 this peer has the ids, so it is the only one that
            // can tell whether the enqueuer's content hash describes them.
            if (h.pos === 0 && h.hash !== undefined) h = await verifyHash(h);
            const want = plan(h);
            // The PLE block's injection rows, recomputed here from the job's
            // ids — never shipped — so indexed pages stay a pure function of
            // the hash-covered ids (verifyHash rewrites plePrev from its
            // chain) and the table the checkpoint names (in the salt).
            //
            // The fetch is asynchronous and a session's prefill chunks must
            // reach the runner in arrival order (#checkFed), so the runner
            // call waits for the chunk before it to have made ITS call —
            // fetches overlap, submissions do not reorder (the verifyHash
            // chain's shape). The cursor settles as soon as run() is invoked,
            // not when it finishes, so the pipeline stays full.
            const pl = ple();
            const eng = engram();
            const rCur = runner();
            const stopAt = rCur ? Math.max(h.pos + 1, Math.min(want, rCur.have)) : want;
            const engWanted = eng && rCur && Array.isArray(h.ids) && !h.replay
                ? eng.cfg.layers.map((L, li) =>
                    (h.pos <= L + 1 && L + 1 < stopAt && rCur.holds(L + 1) ? li : -1)).filter((li) => li >= 0)
                : [];
            const t1 = performance.now();
            let r;
            if (pl && Array.isArray(h.ids) && !h.replay
                && h.pos <= pl.cfg.layer + 1 && runner().holds(pl.cfg.layer + 1)) {
                const rowsP = (async () => {
                    const [p1, p2] = plePrevOf(pl.cfg, ...(h.plePrev ?? []));
                    const { rows } = pleRowIds(pl.cfg, h.ids, p1, p2);
                    return fromF16(await fetchPleRows(pl.cfg, pl.reader, rows));
                })();
                const prior = pleOrder.get(h.s);
                let settle;
                put(pleOrder, h.s, new Promise((res) => { settle = res; }));
                let running;
                try {
                    const pleRows = await rowsP;
                    await prior;
                    running = runner().run(h, hidden, want, pleRows, side);
                } finally {
                    settle();
                }
                r = await running;
            } else if (engWanted.length) {
                const rowsP = engramInputs(
                    eng.hasher,
                    eng.tables.map((t, li) => (engWanted.includes(li) ? t : null)),
                    h.ids,
                    h.engPrev ?? [],
                );
                const prior = pleOrder.get(h.s);
                let settle;
                put(pleOrder, h.s, new Promise((res) => { settle = res; }));
                let running;
                try {
                    const engRows = await rowsP;
                    await prior;
                    running = runner().run(h, hidden, want, engRows, side);
                } finally {
                    settle();
                }
                r = await running;
            } else {
                r = await runner().run(h, hidden, want, null, side);
            }
            const t2 = performance.now();
            ran += h.n;            // token positions, so every peer counts the same work
            onChange();            // a DOM refresh on a real tab, timed as `ui`
            const t3 = performance.now();
            // Trace of where this hop's time went, read at the enqueuer by
            // web/profile.js. `ms` is the whole hop; the phases (stage.js)
            // break it down. `link` is the previous hand-off across the
            // boundary this job leaves at, because this job's ack arrives
            // after its trace has left.
            const round = (x) => Math.round(x * 100) / 100;
            // True only while every peer that has run rows for this chunk
            // answered it from another session's result instead of a pass
            // (stage.js's #reused). Anded down the path, as `adopt` is taken as
            // the minimum over it: a chunk one peer still had to compute cost
            // the mesh a pass. Every peer reaching here runs rows — a relay
            // never does — so an absent `r.reused` is a pass, not a relay.
            const reused = (h.reused ?? true) && !!r.reused;
            const hop = { id: net.id, ms: round(t3 - t0), blocks: r.at - h.pos };
            if (r.phases) {
                Object.assign(hop, { from: h.pos, to: r.at, plan: round(t1 - t0),
                                     ...r.phases, ui: round(t3 - t2) });
            }
            if (r.gpu) hop.gpu = r.gpu;
            if (h.prof) hop.label = gpu() ?? undefined;
            const out = `${h.s}|${r.at}`;
            if (links.has(out)) hop.link = links.get(out);
            const trace = [...(h.trace ?? []), hop];
            if (r.token !== undefined && h.loop?.pipe && h.epoch != null && closedLoop) {
                // Pipelined speculation: this head is the coordinator. Only a
                // committed frame (or the opener) is answered, after the next
                // frames are on their way.
                const a = pipeStep(h, r);
                if (a?.serial == null) {
                    if (a) {
                        route({ k: 'tok', s: h.s, key: h.key, to: h.from, past: h.past, token: r.token,
                                eos: a.eos, trace, fed: a.fed, head: net.id, pipe: a.stats,
                                ...(links.has(`${h.s}|0`) && { link: links.get(`${h.s}|0`) }) });
                    }
                    return;
                }
            }
            if (r.token !== undefined) {
                // A verify job answers with every token it kept: the accepted
                // drafts and the sample after them. Nothing after end-of-text
                // is part of the reply.
                let tokens = r.tokens ?? null;
                const cut = tokens ? tokens.indexOf(eos) : -1;
                if (cut >= 0) tokens = tokens.slice(0, cut + 1);
                const token = tokens ? tokens[tokens.length - 1] : r.token;
                // Send the next job first: it is on the critical path.
                const looping = h.loop && closedLoop;
                // What this verify's drafts were and how they did, for the
                // profile (S5 calibrates the DSpark confidence from it).
                const spec = h.drafts ? specStats(h, tokens ?? [token]) : null;
                const fed = looping ? feed(h, token, tokens ?? [token], r.mtp, r.mtpConf) : false;
                route({ k: 'tok', s: h.s, key: h.key, to: h.from, past: h.past, token,
                        ...(tokens && { tokens }), ...(spec && { spec }),
                        eos: token === eos, trace,
                        ...(looping && { fed, head: net.id,
                                         ...(links.has(`${h.s}|0`) && { link: links.get(`${h.s}|0`) }) }) });
            } else if (r.hidden !== undefined) {
                // Leaves at `r.at`, the session's cut. ids are read only at
                // position 0, and kept after it only for the MTP head (`mtp`),
                // which fills its KV from them. `replay` is copied by the
                // spread, so a replay rebuilds caches to the end of the line.
                // The peer that ran position 0 stamps `entry` for the head.
                // A pipelined frame (`epoch`) keeps its one id to the head,
                // which judges the frame by it (stage.js #dsPrepare).
                const keepIds = h.mtp || h.epoch != null
                    || (ple() && r.at <= ple().cfg.layer + 1)
                    || (engram() && r.at <= engMaxPos());
                forward({ ...h, pos: r.at,
                          side: r.side?.meta ?? undefined,
                          ...(h.ttl !== undefined && { ttl: undefined }),
                          // ids are dropped at the first hand-off — except
                          // for the MTP head, and below the PLE / Engram blocks,
                          // whose holders recompute their rows from them.
                          ...(!keepIds && { ids: undefined, engPrev: undefined }), trace,
                          ...(h.pos === 0 && { entry: net.id }),
                          // Where every cut so far fell and who ran it, for the
                          // page index's key (model/stage.js's #pageKey). Only
                          // on a job carrying a hash: a decode job would pay
                          // the bytes for nothing. A job this peer only relayed
                          // goes on as the bytes it arrived in, so it gains
                          // nothing here, which is right — a relay computes no
                          // rows.
                          ...(h.hash !== undefined
                              && { path: [...(h.path ?? []), `${r.at}@${net.id}`],
                                   reused }) },
                        r.hidden, null, from, null, undefined, r.side?.bytes ?? null);
                // Packing and sending time on this tab, stored with the RTT.
                if (!h.replay) put(links, out, { ...links.get(out), send: round(performance.now() - t3) });
            }
            else if (r.filled) {
                // A prefill chunk reached the end of the line. The answer only
                // paces the enqueuer: the prompt's last chunk is what commits it.
                route({ k: 'filled', s: h.s, key: h.key, to: h.from, past: h.past, n: h.n,
                        ...(reused && { reused: true }), trace });
            }
            // Neither: a replay reached the end of the line. Nobody is waiting.
        } catch (err) {
            // A pipelined frame of an older epoch than this peer's session
            // (stage.js #dsSeekPlan): nothing was computed. It goes on marked
            // `fenced`, so every later peer makes the same decision, and the
            // head counts it (pipeFenced()).
            if (err.fenced && h.epoch != null) return passFenced(h);
            // A duplicate of a loop job the session is already past. Nobody is
            // waiting on it, so no `err` is sent.
            if (err.stale) return console.warn(`dropped ${err.message}`);
            // Back one hop like fail(), but to the channel the job arrived on:
            // the cursor has not moved, so there is no exit cursor to key by.
            // A refused or evicted cache (Runner.#cacheFor) ends up here.
            // A `nospec` goes straight to the enqueuer, which re-sends the job:
            // nothing on the way can repair it, and in the closed loop the
            // entry's upstream is the head, so walking back would loop.
            route({ k: 'err', s: h.s, key: h.key, to: err.nospec ? h.from : from ?? h.from, from: net.id,
                    past: h.past, msg: err.message, busy: err.busy || undefined,
                    nospec: err.nospec || undefined });
        }
    }

    // --- The head's side of the closed loop ---

    // Feed the token this job sampled back in as the session's next job, if
    // the loop should continue. Returns true if it did.
    //
    // The loop stops on end-of-text (which is not fed), when `left` runs out,
    // on a halt, and when the enqueuer has left the mesh.
    //
    // The next job goes to `entry`, the peer holding this session's KV at
    // position 0, through forward(), so it is acked like any hand-off. With no
    // open link to the entry, the head declines. There is no boundary log at
    // position 0 (it takes ids, which only the enqueuer keeps), so a broken
    // hand-off here sends an `err` to the enqueuer, which rebuilds.
    //
    // With penalties on, the next job's summary needs the whole context (the
    // n-gram ban scans all of it). The job that starts a loop carries it once
    // and the head keeps it up to date. A head without it (a repair moved the
    // end of the line to another peer) declines, and the enqueuer starts a new
    // loop.
    //
    // Each position is fed once per loop, and every loop is numbered
    // (`loop.id`). A job of an older loop than the one this head knows, or of
    // the same loop at a position already fed, is a duplicate from a repair
    // re-sending a hand-off. It feeds nothing, whether or not the loop has
    // ended. A newer loop starts fresh, even at a lower position (after a
    // rewind).
    //
    // With speculation on (`loop.spec`), the head also drafts: it looks the
    // context up for what followed its last few tokens (draft.js), and sends
    // the sample and up to K drafts as one verify job (`drafts`). The answer
    // to a verify job carries `tokens`, the drafts it accepted and the sample
    // after them. The session keeps those rows, so the next job's `past` is
    // the verify's plus their count, and each peer rolls back the rest (see
    // stage.js). `rowOpts` carries the repetition summary for each draft's
    // row, as plain decoding would have computed it.
    // The drafts of verify job `h` (sent by this head's feed()), how many the
    // head accepted, where they came from and, for DSpark's, the confidence
    // of each draft position.
    function specStats(h, tokens) {
        const st = heading.get(h.s);
        const mine = st?.key === h.key && st.fedTo === h.past ? st : null;
        return { k: h.drafts.length, acc: Math.min(tokens.length - 1, h.drafts.length),
                 ...(mine?.src && { src: mine.src }), ...(mine?.conf && { conf: mine.conf }) };
    }

    // `mtp`: draft ids the head's own draft head produced after `token` (the
    // Qwen MTP head; DeepSeek V4.1's DSpark drafter, with `mtpConf`, its
    // confidence per position).
    function feed(h, token, tokens = [token], mtp = null, mtpConf = null) {
        const { s, key, loop } = h;
        // The rows of this job the session keeps.
        const at = h.past + (h.drafts ? tokens.length : h.n);
        const id = loop.id ?? 0;
        const known = heading.get(s)?.key === key ? heading.get(s) : null;
        if (known && (id < known.id || (id === known.id && at <= known.fedTo))) return false;
        const state = known?.id === id ? known : null;
        const end = () => { put(heading, s, { key, id, ctx: null, halt: false, fedTo: at, ended: true }); return false; };
        const owner = h.from === net.id || net.has(h.from);
        // Accepted drafts were fed in this job, so they spend the budget too.
        const left = loop.left - (tokens.length - 1);
        if (token === eos || state?.halt || !(left > 0) || !owner) return end();
        // The head must have an open link to the entry. Every peer links to
        // every holder of position 0, but a link can still be opening (a new
        // peer's ICE). A failed hand-off here cannot be repaired, so decline.
        // The enqueuer feeds this token itself and opens a new loop.
        const entry = h.pos === 0 ? net.id : h.entry;
        if (entry == null || (entry !== net.id && !net.linked(entry))) return end();

        const settings = { ...h.opts, ngram: loop.ngram };
        const spec = !!loop.spec;
        // qwen4 PLE: the entry recomputes each job's n-gram rows from its ids
        // and the two tokens before them. The head tracks that tail across
        // feeds — kept rows are the previous sample plus the accepted drafts —
        // seeded by the loop's opener (loopFor's `ple`). Without a seed the
        // loop cannot continue (a head change mid-loop); the enqueuer feeds
        // the token itself.
        let pleTail = null;
        if (ple()) {
            const cfg = ple().cfg;
            if (state && state.pleTail) {
                const kept = [state.lastToken, ...tokens.slice(0, -1)];
                const seq = [state.pleTail[1], state.pleTail[0], ...kept];
                pleTail = plePrevOf(cfg, seq[seq.length - 1], seq[seq.length - 2]);
            } else if (!state && h.loop.ple) {
                pleTail = plePrevOf(cfg, ...h.loop.ple);
            } else {
                return end();
            }
        }
        let engTail = null;
        if (engram()) {
            const need = Math.max(0, (engram().cfg.max_ngram ?? 1) - 1);
            if (state && state.engTail) {
                const kept = [state.lastToken, ...tokens.slice(0, -1)];
                engTail = need ? [...state.engTail, ...kept].slice(-need) : [];
            } else if (!state && Array.isArray(h.loop.eng)) {
                engTail = need ? h.loop.eng.slice(-need) : [];
            } else {
                return end();
            }
        }
        // The context through this job's kept rows: carried by the loop's
        // first job, then kept here.
        let ctx = null;
        if (penalized(settings) || spec) {
            const through = h.past + (h.drafts ? 1 : h.n);
            if (loop.ctx) ctx = [...loop.ctx];
            else if (state && !state.ended && state.ctx?.length === through) ctx = state.ctx;
            else if (penalized(settings)) return end();
            // Without penalties the context only feeds the drafter: decode
            // plain from here.
            if (ctx) ctx.push(...tokens);
        }

        // How the last step went, for the depth picker, then this step's drafts.
        const now = performance.now();
        const depth = spec ? (state?.depth ?? makeDepth()) : null;
        if (depth && state?.stepAt != null) noteDepth(depth, state.k, tokens.length, now - state.stepAt);
        const opts = jobOpts(settings, ctx ?? [], eos);
        let drafts = [], chosen = 0, rowOpts = null, src = null, conf = null;
        if (depth && ctx) {
            const nMax = runner()?.nMax ?? ctxMax();
            chosen = pickDepth(depth);
            const K = Math.min(chosen, left - 1, SPEC_COLS - 1, nMax - at - 1);
            if (K >= MIN_DRAFTS) {
                // DeepSeek V4.1's DSpark drafter first (a trained drafter
                // beats a repeat): its block, cut at the first position whose
                // confidence is under the loop's threshold (`loop.conf`).
                if (mtpConf && mtp) {
                    let n = Math.min(K, mtp.length);
                    const cut = Number.isFinite(loop.conf) ? loop.conf : -Infinity;
                    for (let i = 0; i < n; i++) if (!(mtpConf[i] >= cut)) { n = i; break; }
                    if (n >= MIN_DRAFTS) {
                        drafts = mtp.slice(0, n);
                        conf = mtpConf.slice(0, n).map((c) => Math.round(c * 1e4) / 1e4);
                        src = 'dspark';
                    }
                }
                if (drafts.length < MIN_DRAFTS) {
                    drafts = lookup(ctx, K);
                    src = 'ngram';
                    conf = null;
                }
                // The MTP head's drafts, when lookup finds no repeat.
                if (drafts.length < MIN_DRAFTS && mtp && !mtpConf) { drafts = mtp.slice(0, K); src = 'mtp'; }
            }
        }
        if (drafts.length && penalized(settings)) {
            // Each row's summary, as plain decoding would build it with the
            // drafts before it accepted. A draft its own row bans (the
            // no-repeat n-gram block, which forbids exactly the copies lookup
            // proposes) could never be accepted, so the drafts stop there.
            const rows = [opts];
            for (let i = 0; i < drafts.length; i++) {
                if (rows[i].ban?.includes(drafts[i])) { drafts = drafts.slice(0, i); conf = conf?.slice(0, i) ?? null; break; }
                rows.push(jobOpts(settings, [...ctx, ...drafts.slice(0, i + 1)], eos));
            }
            rowOpts = rows.slice(1, drafts.length + 1);
        }
        if (drafts.length < MIN_DRAFTS) { drafts = []; rowOpts = null; src = null; conf = null; }
        // A step without drafts is measured as a plain one, whatever depth
        // was picked.
        put(heading, s, { key, id, ctx, halt: false, fedTo: at, ended: false,
                          depth, k: drafts.length ? chosen : 0, stepAt: now,
                          ...(src && { src }), ...(conf && { conf }),
                          ...((pleTail || engTail) && { lastToken: token }),
                          ...(pleTail && { pleTail }),
                          ...(engTail && { engTail }) });

        const next = {
            k: 'job', s, key, from: h.from, pos: 0, past: at, n: 1 + drafts.length,
            ids: [token, ...drafts],
            opts,
            ...(drafts.length && { drafts, ...(rowOpts && { rowOpts }) }),
            loop: { id, left: left - 1, ...(loop.ngram && { ngram: loop.ngram }), ...(spec && { spec }),
                    ...(spec && loop.conf != null && { conf: loop.conf }),
                    ...(spec && loop.block != null && { block: loop.block }) },
            ...(pleTail && { plePrev: pleTail }),
            ...(engTail && { engPrev: engTail }),
            auto: true,
            prof: h.prof,
            ...(h.wire && { wire: h.wire }),
            ...(h.mtp && { mtp: true }),
        };
        if (entry === net.id) {
            runJob(next, null, null);
        } else {
            const hadPin = routes.has(`${s}|0`);
            pin(s, 0, entry);
            if (!forward(next, null, null, null, null, { notify: false })) {
                if (!hadPin) routes.delete(`${s}|0`);
                return end();
            }
        }
        return true;
    }

    // --- Pipelined speculation (S4b): the head as the coordinator ---
    //
    // Ported from leyten/shard's coordinate_dspark_pipelined (Apache-2.0;
    // docs/deepseek-v41.md "Speculation: pipelined"). The head peer holds the
    // drafter and closes the loop, so the coordinator, the accept rule
    // (stage.js #dsPrepare) and the drafter live on one peer, and the
    // enqueuer receives the committed stream as a chain of plain answers.
    //
    // The round. The opener (the prompt's last chunk, epoch E0) commits m at
    // c0 and carries a block drafted after it. The head streams [m] + block
    // as one-row frames at c0, c0 + 1, ..., each its own job to the entry,
    // without waiting for answers, at most W in flight. Each committed
    // frame's answer is the head's token for the next position plus, when
    // the round will consume it, a block drafted from that frame's own
    // main_hidden. On the answer for the frame at `pos` (m, the token at
    // c = pos + 1):
    //   - nothing streamed at c: stream [m] + block from c;
    //   - the frame at c carries m: accepted. Nothing to send, unless the
    //     in-flight level has fallen to the refill floor (default 1, drain
    //     only: the frame at c is the deepest), when the block streams past
    //     the deepest frame in flight;
    //   - it carries another token: cancel. The epoch goes up, everything
    //     streamed past pos is forgotten, and [m] + block streams from c. Its
    //     `past` is the rewind command on every peer (W-deep rollback); the
    //     frames already in the ring still run, and their answers come back
    //     from a dead epoch and are dropped (`stale`).
    // Every token the reply gains is a committed frame's sample, so the
    // reply is plain decoding's whatever the drafts were.
    //
    // A frame carries `epoch` (older ones are fenced on every peer: passed on
    // uncomputed, marked `fenced`), `cpos` = c - 1 (the settled watermark: the
    // deepest rewind still possible is to c itself), its id to the end of
    // the line, and the lazy-drafting hints `dnxt`/`dprev` (pipeCommit()).
    //
    // Several frames of a session in flight against the per-hop maps: a hop's
    // ack wait (`acks`) and its repair job (`outbound`) follow the latest
    // frame. On an ordered, reliable channel that is sound: the latest
    // frame's ack means every earlier one arrived, and a local repair replays
    // the boundary log through the latest frame's `past` and re-sends it,
    // which covers every earlier frame's rows. Those frames' answers never
    // come back: the coordinator sees the latest one land past its frontier
    // and restarts from the frontier (the gap in pipeStep()). The
    // coordinator's own state is per position (`sent`), and the enqueuer's is
    // unchanged: it only ever sees one answer per committed position, in
    // order.

    // The head's answer to a pipelined job. Returns null (nothing for the
    // enqueuer: a dead or duplicate frame), `{ serial: true }` (run the loop
    // serially after all: feed()), or the `tok` fields for a commit.
    function pipeStep(h, r) {
        const { s, key } = h;
        const id = h.loop.id ?? 0;
        const hs = heading.get(s)?.key === key ? heading.get(s) : null;
        if (!h.auto) {
            if (hs && id <= hs.id) return null;              // a re-sent opener
            return pipeOpen(h, r);
        }
        const st = hs?.id === id ? hs.pipe : null;
        if (!st) return null;                                // not this head's loop, or replaced
        if (r.mtp) st.drafts++;
        if (st.ended || h.epoch !== st.epoch || h.past < st.c) { st.stale++; return null; }
        if (h.past > st.c) {
            // Frames before this one were lost (a repaired hop re-sent only
            // its latest): restart from the frontier, whose token is
            // committed and was fed.
            st.restarts++;
            pipeCancel(st, st.c - 1);
            if (!pipeSend(st, st.c, st.ctx[st.c], null, 0)) pipeAbort(st, hs, 'could not restart');
            return null;
        }
        if (r.acc === false) {
            // The Runner's accept rule disagrees with this coordinator about
            // a frame both should judge committed: the drafter would follow a
            // history the line is not taking. Hand back to the enqueuer, which
            // re-sends the frontier's token without speculation.
            pipeAbort(st, hs, `the head judged the frame at ${h.past} off the committed path`);
            return null;
        }
        return pipeCommit(st, hs, h.past, r.token, r);
    }

    // The opener's answer: the loop's state, then its first commit.
    function pipeOpen(h, r) {
        const { s, key, loop } = h;
        const settings = { ...h.opts, ngram: loop.ngram };
        const entry = h.pos === 0 ? net.id : h.entry;
        const c0 = h.past + h.n;
        // W-deep rollback is DeepSeek V4.1's (stage.js #ds*); anything else
        // speculates serially.
        if (!runner()?.d?.ds || penalized(settings) || ple() || entry == null
            || !Array.isArray(loop.ctx) || loop.ctx.length !== c0) return { serial: true };
        const pp = loop.pipe ?? {};
        const id = loop.id ?? 0;
        const st = {
            s, key, id, from: h.from, entry, prof: h.prof, mtp: !!h.mtp, wire: h.wire ?? null,
            opts: jobOpts(settings, [], eos),
            loop: { id, spec: true, pipe: pp, ...(loop.conf != null && { conf: loop.conf }),
                    ...(loop.block != null && { block: loop.block }) },
            epoch: h.epoch, c: c0 - 1, ctx: loop.ctx.slice(), sent: new Map(), horizon: c0 - 1, c0,
            maxPos: Math.min(c0 + (loop.left ?? 0) - 1, (runner()?.nMax ?? ctxMax()) - 1),
            F: pp.floor ?? 1, W: Math.min(DS_SPEC_DEPTH, pp.depth ?? DS_SPEC_DEPTH), lazy: pp.lazy !== false,
            test: pp.test ?? null, engNeed: engram() ? Math.max(0, (engram().cfg.max_ngram ?? 1) - 1) : 0,
            ended: false, injected: false, last: null,
            frames: 0, stale: 0, fenced: 0, drafts: r.mtp ? 1 : 0, accepted: 0, cancels: 0,
            restarts: 0, topups: 0, emitted: 0, area: 0, span: 0, at: null,
        };
        const hs = { key, id, ctx: null, halt: false, fedTo: c0, ended: false, pipe: st };
        put(heading, s, hs);
        return pipeCommit(st, hs, c0 - 1, r.token, r);
    }

    // Commit `m` at pos + 1 and stream what the round needs next.
    function pipeCommit(st, hs, pos, m, r) {
        pipeMark(st);
        const c = pos + 1;
        const prior = st.sent.get(c);                       // what was streamed at c
        for (const p of [...st.sent.keys()]) if (p <= pos) st.sent.delete(p);
        st.c = c;
        st.ctx.push(m);
        st.emitted++;
        const dep = prior?.dep ?? 0;
        const hit = prior !== undefined && prior.t === m;
        if (hit) st.accepted++;
        const t = st.test;
        // `test.eos`: the reply's token of that index is taken as end-of-text
        // (tools/mesh.gpu.test.mjs: an EOS landing mid-block).
        const eosHit = m === eos || (Number.isInteger(t?.eos) && st.emitted - 1 === t.eos);
        const owner = st.from === net.id || net.has(st.from);
        const reach = st.entry === net.id || net.linked(st.entry);
        if (eosHit || hs.halt || c > st.maxPos || !owner || !reach) {
            pipeEnd(st, hs);
            return { fed: false, eos: eosHit, stats: pipeStats(st, dep, hit) };
        }
        // The span this burst leaves in flight: m at c, then the block.
        let blk = pipeBlock(st, pos, r);
        blk = blk.slice(0, Math.max(0, Math.min(blk.length, st.W - 1, st.maxPos - c)));
        // Lazy drafting (shard's _hints). The frame at c + i is told the token
        // already streamed after it (`dnxt`) when its reply provably cannot be
        // the one the round refills from: the span is contiguous, so its
        // successor is decided, and in-flight at its reply is above the
        // floor. Its block is then consumed only on a disagreement, which the
        // head sees for itself. The last F + 1 positions draft unhinted; the
        // deepest at floor 1 gets `dprev` (its successor is the head of the
        // block the frame before it returns), which the head dereferences.
        const span = [m, ...blk], F = st.F;
        const hint = (i) => (st.lazy && i <= span.length - F - 2 ? span[i + 1] : null);
        if (prior === undefined || !hit) {
            if (prior !== undefined) { st.cancels++; pipeCancel(st, pos); }
            if (!pipeSend(st, c, m, hint(0), 0)) {
                pipeEnd(st, hs);
                return { fed: false, eos: false, stats: pipeStats(st, dep, hit) };
            }
        }
        if (blk.length && st.horizon - c + 1 <= F) {
            const base = st.horizon;                        // the deepest frame in flight
            if (base > c) st.topups++;
            for (let i = 0; i < blk.length; i++) {
                const p = c + 1 + i;
                if (p <= base) continue;
                const prev = st.lazy && F === 1 && !t?.oracle && i === blk.length - 1 && blk.length >= 2;
                if (!pipeSend(st, p, blk[i], hint(i + 1), p - c, prev)) break;
            }
        }
        // `test.stale`: once the reply has that many tokens, a frame of an
        // older epoch at the deepest position, with a wrong token, right
        // behind the real one. Fenced, it changes nothing; believed, it
        // rewrites that position.
        if (Number.isInteger(t?.stale) && !st.injected && st.emitted - 1 >= t.stale && st.last) pipeInject(st);
        return { fed: true, eos: false, stats: pipeStats(st, dep, hit) };
    }

    // The block a reply carries, as the round will stream it. `test.oracle`
    // (the reply plain decoding gives, by index from c0) replaces each draft
    // with the right token (full accept), or with a wrong one where `force`
    // is 'wrong' (zero accept) or the position p has p % k === j for
    // `wrongMod` [k, j] (cancels landing on chosen positions).
    function pipeBlock(st, pos, r) {
        const blk = Array.isArray(r.mtp) ? r.mtp.slice() : [];
        const t = st.test;
        if (!t?.oracle || !blk.length) return blk;
        const V = runner()?.d?.vocab ?? 2 ** 16;
        const [k, j] = Array.isArray(t.wrongMod) ? t.wrongMod : [0, 0];
        return blk.map((d, i) => {
            const p = pos + 2 + i, want = t.oracle[p - st.c0];
            if (!Number.isInteger(want)) return d;
            return t.force === 'wrong' || (k > 0 && p % k === j) ? (want + 1) % V : want;
        });
    }

    // Stream one frame. False when it could not be sent; nothing is recorded.
    function pipeSend(st, p, tok, dnxt, dep, prev = false) {
        const next = {
            k: 'job', s: st.s, key: st.key, from: st.from, pos: 0, past: p, n: 1, ids: [tok],
            opts: st.opts, epoch: st.epoch, cpos: st.c - 1, loop: st.loop, auto: true,
            prof: st.prof, ...(st.mtp && { mtp: true }), ...(st.wire && { wire: st.wire }),
            ...(st.engNeed && { engPrev: pipeTail(st, p, st.engNeed) }),
            ...(dnxt != null && { dnxt }), ...(prev && { dprev: true }),
        };
        if (!pipeRoute(st, next)) return false;
        pipeMark(st);
        st.sent.set(p, { t: tok, dep });
        st.horizon = Math.max(st.horizon, p);
        st.frames++;
        st.last = next;
        return true;
    }

    // Hand a frame to the entry, as feed() hands a job: acked like any
    // hand-off, and a send that fails sends nothing.
    function pipeRoute(st, next) {
        if (st.entry === net.id) { runJob(next, null, null); return true; }
        const hadPin = routes.has(`${st.s}|0`);
        pin(st.s, 0, st.entry);
        if (forward(next, null, null, null, null, { notify: false })) return true;
        if (!hadPin) routes.delete(`${st.s}|0`);
        return false;
    }

    // The `need` tokens before position p, committed or streamed in this
    // epoch (the frame's Engram n-gram predecessors).
    function pipeTail(st, p, need) {
        const out = [];
        for (let x = Math.max(0, p - need); x < p; x++) {
            const v = x < st.ctx.length ? st.ctx[x] : st.sent.get(x)?.t;
            if (v !== undefined) out.push(v);
        }
        return out;
    }

    // A cancel: a new epoch, and nothing past `pos` is in flight any more.
    function pipeCancel(st, pos) {
        st.epoch++;
        for (const p of [...st.sent.keys()]) if (p > pos) st.sent.delete(p);
        pipeMark(st);
        st.horizon = Math.min(st.horizon, pos);
    }

    function pipeEnd(st, hs) {
        pipeMark(st);
        st.ended = true;
        st.epoch++;                                         // nothing in flight is judged any more
        hs.ended = true;
    }

    // Give the loop back to the enqueuer: a `nospec` err makes it re-send
    // the frontier's token itself, without speculation (route.js failed()).
    function pipeAbort(st, hs, why) {
        console.warn(`pipelined speculation for ${st.s} stopped at ${st.c}: ${why}`);
        pipeEnd(st, hs);
        route({ k: 'err', s: st.s, key: st.key, to: st.from, from: net.id, past: st.c,
                msg: `pipelined speculation stopped: ${why}`, nospec: true });
    }

    // The in-flight level held since the last change, integrated over time
    // (Little's law wants the time average; the per-answer mean overstates).
    function pipeMark(st) {
        const now = performance.now();
        if (st.at != null && st.frames > 0 && !st.ended) {
            const dt = now - st.at;
            st.area += Math.max(0, st.horizon - st.c + 1) * dt;
            st.span += dt;
        }
        st.at = now;
    }

    // What a commit's `tok` carries for the profile (profile.js
    // pipeSummary): in flight after it (`i`; absent on the last), the depth
    // the judged draft was streamed at (`d`, 0: none) and whether it was
    // accepted (`a`), and running totals: frames streamed (`f`), dead answers
    // dropped (`x`, of which `z` fenced), blocks drafted (`n`), cancels
    // (`k`), restarts after a lost frame (`r`), mid-run refills (`u`), and
    // the time-weighted in-flight integral (`ta` frame-ms over `ts` ms).
    function pipeStats(st, dep, hit) {
        const round = (x) => Math.round(x * 100) / 100;
        return { ...(!st.ended && { i: Math.max(0, st.horizon - st.c + 1) }), d: dep, a: hit ? 1 : 0,
                 f: st.frames, x: st.stale, z: st.fenced, n: st.drafts, k: st.cancels,
                 ...(st.restarts && { r: st.restarts }), ...(st.topups && { u: st.topups }),
                 ta: round(st.area), ts: round(st.span) };
    }

    // The stale-epoch test frame (pipeCommit's `test.stale`).
    function pipeInject(st) {
        const f = st.last;
        const V = runner()?.d?.vocab ?? 2 ** 16;
        const { dnxt: _n, dprev: _p, ...rest } = f;
        st.injected = true;
        console.warn(`test: injecting a frame of epoch ${st.epoch - 1} at ${f.past} for ${st.s}`);
        pipeRoute(st, { ...rest, ids: [(f.ids[0] + 1) % V], epoch: st.epoch - 1 });
    }

    // A fenced frame reached the end of the line: count it.
    function pipeFenced(h) {
        const hs = heading.get(h.s);
        if (hs?.key !== h.key || !hs.pipe || hs.id !== (h.loop?.id ?? 0)) return;
        hs.pipe.stale++;
        hs.pipe.fenced++;
    }

    // Pass a fenced frame on along the session's own cut, computing nothing:
    // no payload, no ack wait, no boundary log, no repair job (it is not
    // `outbound`). At the end of the line the coordinator counts it.
    function passFenced(h) {
        const cut = runner()?.cuts?.get(h.s)?.get(h.pos);
        if (cut == null) return console.warn(`dropped a fenced frame of ${h.s} at ${h.past}: not run here`);
        if (cut >= net.positions) { if (h.loop && closedLoop) pipeFenced(h); return; }
        const out = { ...h, pos: cut, fenced: true, ttl: undefined, side: undefined,
                      ...(h.pos === 0 && { entry: net.id }) };
        for (const to of hops(h.s, cut)) if (net.send(to, out, null)) return;
        console.warn(`dropped a fenced frame of ${h.s} at ${h.past}: no next hop`);
    }

    // --- Content addressing a prompt's pages ---
    //
    // A peer's KV for a run of positions is a pure function of the ids that
    // produced it, so a chat with the same prefix can be handed another's pages
    // instead of computing them again (model/model.js's page index). The ids
    // are what identifies them, and only the enqueuer and the peer at position
    // 0 ever see ids — route() strips them on the hand-off — so the enqueuer
    // sends a hash and the peer at position 0 checks it.
    //
    // One hash per chunk, each over the whole context up to that chunk's end.
    // Not one per page: a peer's page size is its own (stage.js clamps it to
    // the context), peers need not agree on it, and the enqueuer knows none of
    // them. A peer keys a page whose boundary is a chunk end, which is every
    // page when PAGE_TOKENS and T_MAX are both 64.
    //
    // The salt ties a hash to this mesh and this checkpoint, so one cannot be
    // replayed into another cluster or against other weights. Every peer in a
    // mesh derives the same salt from the same two mesh-wide values, or two
    // enqueuers would never agree on a hash; either may be absent, and the
    // empty string is as good a salt as any when nobody has anything else.
    const sha256 = async (...parts) => {
        let n = 0;
        for (const part of parts) n += part.byteLength;
        const buf = new Uint8Array(n);
        let at = 0;
        for (const part of parts) { buf.set(new Uint8Array(part.buffer ?? part, part.byteOffset ?? 0,
                                                           part.byteLength), at); at += part.byteLength; }
        return new Uint8Array(await crypto.subtle.digest('SHA-256', buf));
    };
    const hex = (bytes, n = bytes.length) => Array.from(bytes.subarray(0, n),
        (b) => b.toString(16).padStart(2, '0')).join('');
    const idBytes = (ids) => new Uint8Array(Uint32Array.from(ids).buffer);

    let salted = null;
    const salt = () => (salted ??= sha256(
        new TextEncoder().encode(`${mesh}\0${net.weightsUrl ?? ''}`)));

    // Whether a prompt's pages could ever match another chat's, which decides
    // whether to hash it at all. Synchronous, and checked before anything is
    // awaited: every decode token goes through here, and a job that gains
    // nothing from sharing must not even pay a microtask for it — route.js
    // registers a job as pending in the same turn its caller submits it.
    //
    // A turn continuing a chat starts at an arbitrary position, so its chunks
    // straddle page boundaries and could never line up with another chat's. A
    // prompt shorter than one chunk fills no whole page anywhere.
    const worthHashing = (past, ids) => past === 0 && ids.length >= T_MAX;

    // The hash for every chunk of `ids`, one per chunk sendFills() will send,
    // each over the context from position 0 to that chunk's end. 128 bits of
    // SHA-256 per chunk: a collision would have to be found, not stumbled on.
    async function promptHashes(ids) {
        const out = [];
        let acc = await salt();
        for (let i = 0; i < ids.length; i += T_MAX) {
            acc = await sha256(acc, idBytes(ids.slice(i, i + T_MAX)));
            out.push(hex(acc, 16));
        }
        return out;
    }

    // At position 0 only, where the ids are: check the enqueuer's hash against
    // them before any peer indexes a page under it. The enqueuer is not trusted
    // — anyone can run a client — and a hash that named other ids would have a
    // later chat read KV for text it never sent, which is wrong tokens and no
    // error.
    //
    // The chain is a cursor, so the checks must happen in the order the chunks
    // arrived. Links are ordered and route() hands jobs on in order, but
    // digesting is asynchronous, so two chunks' checks would otherwise
    // interleave and the second would find the cursor still at the first.
    // Each check therefore waits for the one before it on the same session.
    //
    // Returns the header to run: the same one, or one with the hash stripped,
    // which costs the sharing and nothing else.
    function verifyHash(h) {
        const prior = chains.get(h.s);
        let settle;
        put(chains, h.s, new Promise((res) => { settle = res; }));
        return (async () => {
            let state = null;
            try {
                state = await prior ?? null;
            } catch { /* a broken chain is a null one */ }
            try {
                // Only a job at position 0 of a prompt that started the context
                // carries a hash, so there is a cursor to continue and ids to
                // check it against.
                const acc = h.past === 0 ? await salt()
                    : state?.at === h.past ? state.acc : null;
                const next = acc && h.path === undefined && Array.isArray(h.ids)
                    ? await sha256(acc, idBytes(h.ids)) : null;
                if (!next || hex(next, 16) !== h.hash) {
                    console.warn(`dropped the content hash of ${h.s}'s job at ${h.past}: `
                        + 'it does not match its ids');
                    state = null;          // the chain is broken; later chunks fail too
                    return { ...h, hash: undefined };
                }
                const prior = state;
                const tail = [...(prior?.tail ?? []), ...h.ids].slice(-16);
                state = { acc: next, at: h.past + h.ids.length,
                          p1: h.ids[h.ids.length - 1],
                          p2: h.ids.length > 1 ? h.ids[h.ids.length - 2] : prior?.p1,
                          tail };
                // A verified chunk's PLE / Engram predecessors come from the
                // chain the hash covers, never the header: indexed pages must
                // be a pure function of verified ids.
                let out = h;
                if (ple()) {
                    out = { ...out, plePrev: h.past === 0 ? undefined : [prior?.p1, prior?.p2] };
                }
                if (engram()) {
                    const need = Math.max(0, (engram().cfg.max_ngram ?? 1) - 1);
                    out = { ...out, engPrev: h.past === 0 || !need ? [] : (prior?.tail ?? []).slice(-need) };
                }
                return out;
            } finally {
                settle(state);
            }
        })();
    }

    // --- Asking the path how much of a prefix it holds ---
    //
    // A KV page holds the rows a later position attends back to; it does not
    // hold the row *at* its end, which is the only thing a peer hands
    // downstream. So a peer can skip a prefix only if nothing below it needs
    // the rows it would have produced there — which is to say only if every
    // peer after it skips too. The answer the enqueuer acts on is therefore the
    // minimum over the path, and a hit at one peer alone is worth nothing.
    //
    // Answers a count of T_MAX chunks, and 0 for every failure: a timeout, no
    // path, a peer that holds nothing, prefix sharing off. 0 is today's
    // behaviour exactly, so there is nothing to recover from.
    //
    // `probes` is written before the send, synchronously, so a `held` that
    // arrives in the same turn is not dropped.
    function probePrefix(c, hashes, mtp) {
        if (!share || !hashes.length) return 0;
        // Nothing on this mesh answers a probe. Start the prompt now.
        if (probeMuteUntil && performance.now() < probeMuteUntil) return 0;
        const s = c.session, key = c.key;
        return new Promise((resolve) => {
            let timer = null;
            const finish = (chunks) => {
                if (probes.get(s)?.key !== key) return;
                probes.delete(s);
                clearTimeout(timer);
                resolve(Math.max(0, Math.min(chunks | 0, hashes.length)));
            };
            // Timed out, which is the only evidence this tab gets that the
            // peers do not speak this. A session dropped from under the probe
            // (`cancel`) is not evidence and does not count.
            timer = setTimeout(() => {
                if (probes.get(s)?.key === key) {
                    shared.silent++;
                    if (++probeSilence >= PROBE_GIVEUP) {
                        probeMuteUntil = performance.now() + PROBE_RETRY_MS;
                        console.warn(`no peer answered ${probeSilence} prefix probes; not asking `
                            + `again for ${PROBE_RETRY_MS / 1000}s`);
                    }
                }
                finish(0);
            }, probeTimeout);
            probes.set(s, {
                key,
                // Nothing can answer any more: resolve without counting, since
                // no probe was answered.
                cancel: () => finish(0),
                settle(h) {
                    // One answer, however many hops relayed it.
                    if (probes.get(s)?.key !== key) return;
                    probeSilence = 0;
                    probeMuteUntil = 0;
                    shared.probes++;
                    const full = h.chunks >= hashes.length;
                    if (full) shared.full++;
                    else if (h.chunks > 0) shared.partial++;
                    // Who held it when the minimum did not. The head is the one
                    // peer whose own hit could be used without the others', so
                    // its share of the misses says whether the asymmetric
                    // "skip and offer" path is worth building.
                    const each = Array.isArray(h.each) ? h.each : [];
                    if (!full && each.length && each[each.length - 1].chunks > h.chunks) {
                        shared.headOnly++;
                    }
                    finish(h.chunks);
                },
            });
            // `mtp` because the draft head's rows live at the same page
            // slots, so a page filled with it holds something a page without
            // it does not: Runner.#pageKey keys the two apart. The probe has
            // to carry whatever its prompt's jobs will, or it looks up a key
            // nothing ever wrote.
            route({ k: 'probe', s, key, from: net.id, pos: 0, hashes,
                    ...(mtp && { mtp: true }),
                    ttl: TTL + (net.positions || 0) }, null);
        });
    }

    // Give up on a probe for `s`, so nothing waits on an answer that can no
    // longer come (the session was abandoned, freed or rebuilt).
    function dropProbe(s) {
        probes.get(s)?.cancel();
    }

    // --- The enqueuer's session ---

    // The job header's sampler settings for `ids`, from the chat's history.
    const optsFor = (ids, opts, c = conv) => jobOpts(opts, [...c.history, ...ids], eos);

    // DeepSeek V4.1's DSpark knobs, carried by the loop to the head:
    // `conf`, the confidence below which a draft position and the ones after
    // it are cut (opts.specConf; unset cuts nothing: the score's meaning is
    // still to be measured, S5), and `block`, the drafter's block size per
    // draft (opts.specBlock; unset: the head's setting, the trained size).
    function specKnobs(opts) {
        return { ...(Number.isFinite(opts.specConf) && { conf: opts.specConf }),
                 ...(Number.isInteger(opts.specBlock) && opts.specBlock > 0 && { block: opts.specBlock }) };
    }

    // Pipelined speculation's knobs (S4b), carried by the loop to the head:
    // `floor`, the in-flight level at or below which a reply's fresh block is
    // streamed (opts.pipeFloor; default 1, drain-only); `depth`, the most
    // frames in flight (opts.pipeDepth; default the block + 1, at most
    // DS_SPEC_DEPTH); `lazy: false` drafts on every committed frame
    // (opts.pipeLazy). `test` is a test hook (tools/mesh.gpu.test.mjs): see
    // pipeBlock() and pipeCommit().
    function pipeKnobs(opts) {
        return { ...(Number.isInteger(opts.pipeFloor) && opts.pipeFloor >= 1 && { floor: opts.pipeFloor }),
                 ...(Number.isInteger(opts.pipeDepth) && opts.pipeDepth >= 2 && { depth: opts.pipeDepth }),
                 ...(opts.pipeLazy === false && { lazy: false }),
                 ...(opts.pipeTest && { test: opts.pipeTest }) };
    }

    // What a job asks of the loop: `left` more tokens and, when a penalty
    // needs them, the n-gram setting and the context the head computes its
    // summaries from. Each call opens a loop with the next id.
    // `spec` asks the head to draft (see feed()), which needs the context too.
    function loopFor(ids, opts, left, c = conv) {
        const id = ++loops;
        const spec = !!opts.spec;
        const base = { id, left,
                       // Where the head's closed loop starts hashing PLE /
                       // Engram rows from: the predecessor tokens before the
                       // position after this prompt (feed() carries the tail on).
                       ...(ple() && { ple: pleBefore(c, ids, ids.length) }),
                       ...(engram() && { eng: engBefore(c, ids, ids.length) }) };
        if (!penalized(opts) && !spec) return base;
        // `pipe`: stream the drafts as one-row frames, several in flight
        // (pipeStep()). Greedy-or-sampled alike, but not with a penalty (each
        // frame would need its own summary) nor on a PLE checkpoint.
        const pipe = spec && opts.pipelined && !penalized(opts) && !ple();
        return { ...base, ...(opts.ngram && { ngram: opts.ngram }), ...(spec && { spec }),
                 ...(spec && specKnobs(opts)),
                 ...(pipe && { pipe: pipeKnobs(opts) }),
                 ctx: [...c.history, ...ids] };
    }

    // Highest position (1-indexed) holding an Engram block, or -1 when none.
    const engMaxPos = () => {
        const e = engram();
        return e?.cfg?.layers?.length ? Math.max(...e.cfg.layers) + 1 : -1;
    };

    // Chronological last `max_ngram - 1` token IDs before prompt-relative
    // position `k` of `ids` (reaching back into `c.history`), for EngramHasher.
    function engBefore(c, ids, k) {
        const e = engram();
        if (!e) return null;
        const need = Math.max(0, (e.cfg.max_ngram ?? 1) - 1);
        if (!need) return [];
        const out = [];
        for (let j = k - need; j < k; j++) {
            const id = j >= 0 ? ids[j] : c.history[c.history.length + j];
            if (id !== undefined) out.push(id);
        }
        return out;
    }

    // The two tokens before prompt-relative position k of `ids`, reaching
    // into the history when k is at the prompt's start: what the PLE block's
    // holder needs to hash a chunk's first rows (`plePrev` on a position-0
    // job; web/ple.js).
    function pleBefore(c, ids, k) {
        const cfg = ple().cfg;
        const at = (j) => (j >= 0 ? ids[j] : c.history[c.history.length + j]);
        return plePrevOf(cfg, at(k - 1), at(k - 2));
    }

    // One answered job per session is in flight at a time, so the session id
    // matches the answer to the request. A prompt's prefill chunks before it
    // are tracked by sendFills().
    //
    // The answer comes back with `rt`, the time from submit to answer on this
    // tab's clock, and `link`, the timing of this tab's own hand-off at
    // position 0. `prof` asks every peer on the path to time the job on its
    // GPU (model/gpuprof.js).
    // `prompt`: the whole prompt `ids` ends, for the repetition summary when
    // its earlier chunks are not yet in the history. `from`: where that
    // prompt starts; an `err` below it is late (see deliver()).
    function submitJob(ids, past, opts, loop = null, prompt = ids, from = past, hash = null,
                       { adopt = 0, plePrev = null, engPrev = null } = {}) {
        const s = conv.session, k = conv.key;
        return new Promise((resolve, reject) => {
            const timer = setTimeout(() => {
                pending.delete(s);
                reject(new Error(`no answer from the cluster after ${jobTimeout / 1000}s` +
                    '. A peer probably left.'));
            }, jobTimeout);
            const t0 = performance.now();
            const answer = (h) => resolve({
                ...h,
                rt: Math.round((performance.now() - t0) * 100) / 100,
                ...(links.has(`${s}|0`) && { link: links.get(`${s}|0`) }),
            });
            pending.set(s, { resolve: answer, reject, timer, key: k, past, from });
            route({
                k: 'job', s, key: k, from: net.id, pos: 0, past, n: ids.length, ids,
                opts: optsFor(prompt, opts),
                prof: opts.prof || undefined,
                ...(wireOf(opts) && { wire: wireOf(opts) }),
                ...(loop && { loop }),
                // The MTP head fills its KV from every job, prefill included.
                ...(opts.spec && { mtp: true }),
                ...(hash && { hash }),
                // This prompt starts at a prefix the path already holds. The
                // number names no pages: each peer serves it from the lease its
                // own probe left, so one that is too large is refused rather
                // than answered from pages nobody promised.
                ...(adopt > 0 && { adopt }),
                ...(plePrev && { plePrev }),
                ...(engPrev && { engPrev }),
            });
        });
    }

    // ids are appended once the job comes back, so `history` holds only what
    // the runners have cached.
    //
    // A conversation with a history and no live session (loaded from storage,
    // or `stale`) is rebuilt first, since a job at its `past` would find no
    // cache.
    //
    // A job that fails for good abandons its session (abandon()). Jobs of it
    // may be running, so the session is not used again.
    //
    // `ids` may be a whole prompt of any length (see sendPrompt()). `onChunk`
    // gets the answer to each of its prefill chunks.
    async function submit(ids, opts, { onChunk = null } = {}) {
        const c = conv;
        if (c.history.length && (c.session == null || c.stale)) {
            return settle(c, rebuild(ids, opts, c.stale ? 'rewind' : 'resume'));
        }
        if (c.session == null) newSession(c);
        let r;
        try {
            r = await sendPrompt(c, ids, opts, { onChunk, probe: !c.noProbe });
        } catch (err) {
            // A prompt that adopted a prefix and failed anyway does not probe
            // again: the rebuild would ask for the same pages, and a loop of
            // adopt-and-fail is worse than one full prefill.
            //
            // It also rebuilds rather than reporting the refusal, capacity or
            // not. A peer refuses an adopt it cannot serve as `busy`, because
            // nothing may repair or rebuild into a cache that is not there —
            // but to this enqueuer it means only that the lease lapsed, and the
            // prompt it was skipping is a prompt it still has. If the peer is
            // really full the rebuild is refused too, and that is what the
            // caller is told.
            if (c.shared) {
                c.noProbe = true;
                return settle(c, recover(ids, opts, err));
            }
            // A capacity refusal is thrown to the caller. The context is still
            // cached and a rebuild would need more capacity. The caller waits
            // and retries.
            if (err.busy) throw err;
            return settle(c, recover(ids, opts, err));
        }
        c.history.push(...ids);
        c.parked = false;
        c.noProbe = false;
        return r;
    }

    // --- Prefill: a prompt longer than one job ---
    //
    // A prompt is sent in T_MAX chunks. Every chunk but the last is a prefill
    // chunk (`fill`): the head samples nothing and answers `filled`, and up
    // to `prefillWindow` of them are in flight at once. The last chunk is an
    // ordinary job, sent right after the last prefill chunk. Links are
    // ordered and runners run a session's jobs in order, so its answer means
    // every chunk before it ran. A lost chunk makes the next one fail
    // Runner.#checkFed, which comes back as an `err`. So `history` gains the
    // whole prompt with that answer, and a failure rebuilds with all of it.

    // Where a prompt of `n` tokens starts its last chunk.
    const commitAt = (n) => Math.floor((n - 1) / T_MAX) * T_MAX;

    // Send `ids` as prefill chunks at `past0`, holding at most
    // `prefillWindow` unanswered. `sent` resolves once the last is sent, and
    // rejects on an `err` for the session, a chunk's timeout, cancellation,
    // or the session being forgotten. Those after the last is sent set
    // `error`. Call `close()` once the last chunk is answered or has failed.
    //
    // `cancellable`: a rebuild checks isCancelled() before each chunk.
    function sendFills(c, ids, past0, opts, { onChunk = null, cancellable = false,
                                              hashes = null, adopt = 0, plePrev = null,
                                              engPrev = null } = {}) {
        const s = c.session, key = c.key;
        const waiting = new Map();     // past -> { n, t0, timer }
        let wake = null, error = null, closed = false;
        const poke = () => { const w = wake; wake = null; w?.(); };
        const close = () => {
            if (closed) return;
            closed = true;
            for (const w of waiting.values()) clearTimeout(w.timer);
            waiting.clear();
            if (fills.get(s) === f) fills.delete(s);
            poke();
        };
        const done = (past) => {
            const w = waiting.get(past);
            if (!w) return null;
            clearTimeout(w.timer);
            waiting.delete(past);
            return w;
        };
        const f = {
            key,
            from: past0,
            answer(h) {
                const w = done(h.past);
                if (!w) return;
                // Sent, but no peer on the path ran a pass for it.
                if (h.reused) c.reused += w.n;
                onChunk?.({ n: w.n, rt: Math.round((performance.now() - w.t0) * 100) / 100,
                            trace: h.trace ?? [],
                            ...(links.has(`${s}|0`) && { link: links.get(`${s}|0`) }) });
                poke();
            },
            // A local repair replayed every row before `rows`. A replay is
            // not answered, so those chunks are no longer awaited.
            fixed(h) {
                for (const past of [...waiting.keys()]) if (past < h.rows) done(past);
                poke();
            },
            fail(err) {
                if (closed) return;
                error = err;
                close();
            },
        };
        fills.set(s, f);

        const sent = (async () => {
            for (let i = 0; i < ids.length; i += T_MAX) {
                while (!closed && waiting.size >= window(wireOf(opts) ?? 'f16')) {
                    await new Promise((res) => { wake = res; });
                }
                if (!closed && cancellable && isCancelled()) {
                    f.fail(Object.assign(new Error('rebuild cancelled'), { cancelled: true }));
                }
                if (closed) throw error ?? new Error('the prompt was stopped');
                const chunk = ids.slice(i, i + T_MAX);
                const past = past0 + i;
                const timer = setTimeout(() => f.fail(new Error(
                    `no answer from the cluster after ${jobTimeout / 1000}s. A peer probably left.`)), jobTimeout);
                waiting.set(past, { n: chunk.length, t0: performance.now(), timer });
                // No sampler settings: nothing is sampled. `ids` reach the
                // head only for the MTP head (`mtp`).
                route({
                    k: 'job', s, key, from: net.id, pos: 0, past, n: chunk.length, ids: chunk,
                    fill: true,
                    prof: opts.prof || undefined,
                    ...(wireOf(opts) && { wire: wireOf(opts) }),
                    ...(opts.spec && { mtp: true }),
                    // What this chunk's ids are, for the peers' page index.
                    ...(hashes?.[i / T_MAX] && { hash: hashes[i / T_MAX] }),
                    // The two tokens before this chunk, for its PLE rows.
                    ...(plePrev && { plePrev: i === 0 ? plePrev
                        : [ids[i - 1], i >= 2 ? ids[i - 2] : plePrev[0]] }),
                    ...(engPrev && (() => {
                        const need = Math.max(0, (engram()?.cfg?.max_ngram ?? 1) - 1);
                        return { engPrev: need ? [...engPrev, ...ids.slice(Math.max(0, i - need), i)].slice(-need) : [] };
                    })()),
                    // Only the first chunk adopts: it is the one that takes the
                    // frame, and every chunk after it continues in it.
                    ...(adopt > 0 && i === 0 && { adopt }),
                });
            }
            if (closed) throw error ?? new Error('the prompt was stopped');
        })();
        // `error`: why the chunks failed, which may be after the last was sent.
        return { sent, close, get error() { return error; } };
    }

    // Send a prompt at the end of `c`'s history: its prefill chunks, then the
    // last chunk as the job that answers. Resolves with that answer. The
    // caller adds `ids` to the history.
    async function sendPrompt(c, ids, opts, { onChunk = null, cancellable = false,
                                              probe = true } = {}) {
        const past = c.history.length, cut = commitAt(ids.length);
        // One hash per chunk, so each peer can content-address the pages it
        // fills (see Content addressing above). The last chunk gets one too: it
        // completes a page whenever the prompt is a whole number of chunks.
        const hashes = worthHashing(past, ids) ? await promptHashes(ids) : null;
        // How much of the prefix the path already holds. Only the chunks before
        // the last are offered: a turn with nothing left to send produces no
        // token, so the prompt must always keep its last chunk. That is also
        // what keeps the answer on a chunk boundary the peers can start from
        // with no further clamping.
        const adopt = probe && hashes && cut
            ? await probePrefix(c, hashes.slice(0, cut / T_MAX), !!opts.spec) : 0;
        const skip = adopt * T_MAX;
        c.shared = skip;
        c.reused = 0;
        // A prompt that adopts carries no hashes. verifyHash() checks a chunk
        // against the chain through every chunk before it, and the entry peer
        // has none of the adopted ids, so the chain cannot be continued and
        // every hash would be stripped with a warning. The cost is that an
        // adopting prompt adds nothing to the index — which is only its own
        // divergent tail, since everything it shares it has already adopted.
        const keys = skip ? null : hashes;
        const pleAt = ple() ? (k) => pleBefore(c, ids, k) : () => null;
        const engAt = engram() ? (k) => engBefore(c, ids, k) : () => null;
        if (!cut) return submitJob(ids, past, opts, null, ids, past, keys?.[0] ?? null,
                                   { plePrev: pleAt(0), engPrev: engAt(0) });
        // The whole offered prefix was held: there are no prefill chunks left
        // to send, and the last chunk both adopts and commits.
        if (skip === cut) {
            return await submitJob(ids.slice(cut), past + cut, opts, null, ids, past,
                                   null, { adopt, plePrev: pleAt(cut), engPrev: engAt(cut) });
        }
        const pre = sendFills(c, ids.slice(skip, cut), past + skip, opts,
                              { onChunk, cancellable, hashes: keys, adopt,
                                plePrev: pleAt(skip), engPrev: engAt(skip) });
        try {
            await pre.sent;
            if (pre.error) throw pre.error;
            return await submitJob(ids.slice(cut), past + cut, opts, null, ids, past,
                                   keys?.[cut / T_MAX] ?? null, { plePrev: pleAt(cut), engPrev: engAt(cut) });
        } finally {
            pre.close();
        }
    }

    // Await a rebuild. If it fails, abandon what it left behind.
    async function settle(c, rebuilding) {
        const before = [...c.history];
        try {
            return await rebuilding;
        } catch (err) {
            abandon(c, err.history ?? before);
            throw err;
        }
    }

    // Stop using this conversation's session. Its jobs may be in flight, and
    // their answers are dropped. Local only: the caches are left to idle
    // eviction because that traffic may need them. `history` is restored in
    // full (a failed rebuild had truncated it), so the next turn rebuilds all
    // of it under a new session.
    function abandon(c, history) {
        if (c.session != null) forget(c.session);
        c.session = c.key = null;
        c.history.length = 0;
        c.history.push(...history);
    }

    // A peer holding part of this session failed, or the caches of a parked
    // chat were evicted. Rebuild the context and answer the failed job. Each
    // attempt counts against the turn's repair budget, and a rebuild that
    // fails is retried while the budget lasts.
    async function recover(ids, opts, err) {
        const c = conv;
        let reason = c.parked ? 'resume' : 'repair';
        for (;;) {
            if (repairs >= maxRepairs) throw err;
            repairs++;
            try {
                return await rebuild(ids, opts, reason, err);
            } catch (e) {
                if (!retryable(e)) throw e;
                c.history.length = 0;
                c.history.push(...e.history);
                err = e;
                reason = 'repair';
            }
        }
    }

    // A failed rebuild is retried unless it was cancelled or refused for
    // capacity (except a lapsed adopt lease, which is retried without probing).
    const retryable = (e) => (!e.busy || e.adopted) && !e.cancelled && Array.isArray(e.history);

    // Re-feed the active conversation's whole history under a new session id.
    //
    // A new id means new KV caches, cuts and hops() over the current roster,
    // so nothing from the previous session is reused. After a failure (`err`)
    // the old caches are left to idle eviction, since repair traffic may need
    // them. Without a failure the old session is retired.
    //
    // `ids` go on the end of the history, so the last chunk samples the token
    // the failed job owed. This costs a full prefill, so onRepair and
    // onProgress report it.
    //
    // `finish`, from a stream, sends the context itself, its last chunk as the
    // job that reopens the loop. It resolves once the stream has taken that
    // answer and added the context to the history.
    async function rebuild(ids, opts, reason, err = null, finish = null) {
        // Only for a rebuild after a failure, and only from the second one on:
        // `reason` 'resume' and 'rewind' are not failures, and the first
        // attempt must stay prompt. `repairs` was incremented by the caller.
        if (err && repairs > 1 && rebuildBackoff > 0) {
            await new Promise((res) => setTimeout(res, rebuildBackoff * (repairs - 1)));
            if (isCancelled()) {
                throw Object.assign(new Error('rebuild cancelled'), { cancelled: true });
            }
        }

        const c = conv;
        const ctx = [...c.history, ...ids];
        const done = onRepair(err, ctx.length, reason);

        // Retire the old id before the first new job goes out, so route()
        // cannot send a rebuild job to a pin of the old session.
        if (c.session != null) (err ? forget : retire)(c.session);
        newSession(c);
        c.parked = c.stale = false;
        // The history is empty until the context's last chunk is answered,
        // so after a failure it matches what the new session's runners hold.
        c.history.length = 0;

        // Progress counts the prefill chunks answered so far.
        let fed = 0;
        const onChunk = (a) => { fed += a.n; onProgress(fed, ctx.length); onChange(); };
        let r = null;
        try {
            if (isCancelled()) throw Object.assign(new Error('rebuild cancelled'), { cancelled: true });
            if (finish) {
                r = await finish(ctx, onChunk);
            } else {
                r = await sendPrompt(c, ctx, opts, { onChunk, cancellable: true,
                                                     probe: !c.noProbe });
                c.history.push(...ctx);
            }
            onProgress(c.history.length, ctx.length);
            onChange();
            c.noProbe = false;
        } catch (e) {
            if (c.shared) { c.noProbe = true; e.adopted = true; }
            // The chat's history before this turn, for abandon() to restore.
            e.history = ctx.slice(0, ctx.length - ids.length);
            throw e;
        }
        done?.();
        return r;
    }

    // --- Streaming a reply: the enqueuer's side of the closed loop ---
    //
    // decode() sends a prompt's last chunk with `loop` set and returns the
    // answers as an async iterator, one per token. Answers are handled
    // synchronously in deliver(). `history` gains ids as the peers confirm
    // caching them: the prompt with the first answer, and each fed token with
    // the answer after it.
    //
    // An answer is `{ token, eos, fed, closed, trace, rt, link }`. The fed
    // answers are the reply. The last answer ends the stream and is not fed
    // (end-of-text, the budget or a halt ended it); its token is not part of
    // the reply.
    //
    // On an `err` or the job timeout, the stream rebuilds the context under a
    // new session and reopens the loop with the remaining budget. The old loop
    // is sent a halt in case it is running. A head that does not close the
    // loop answers with `fed` unset, and the stream feeds that token itself.

    //
    // `ids` may be a whole prompt of any length (see sendPrompt()). `onChunk`
    // gets the answer to each of its prefill chunks.
    function decode(ids, opts, { budget, onChunk = null }) {
        const st = {
            c: conv, opts, budget, onChunk,
            s: null, key: null,
            sent: 0,              // generated tokens handed to the mesh to feed
            feeding: null,        // the ids of the job whose answer is awaited
            expect: 0,            // and its `past`
            early: new Map(),     // answers that overtook it, by `past`
            head: null,           // who is closing the loop, from its answers
            halted: false, done: false, reason: null, error: null, thrown: false,
            queue: [], waiters: [], timer: null,
            at: performance.now(),
            first: null,          // rebuild()'s wait on the chunk that reopens the loop
            fills: null,          // the prompt's prefill chunks in flight (sendFills())
            adopted: false,       // the in-flight prompt adopted a prefix lease
            from: 0,              // the history's length at the last send(); an
                                  // `err` below it is late (see deliver())
        };
        begin(st, ids);
        return streamOf(st);
    }

    // A chat with a history and no session is rebuilt first, as in submit().
    // Otherwise the job is sent directly.
    function begin(st, ids) {
        const c = st.c;
        if (c.history.length && (c.session == null || c.stale)) {
            return restart(st, ids, c.stale ? 'rewind' : 'resume', null);
        }
        if (c.session == null) newSession(c);
        send(st, ids, false, { onChunk: st.onChunk, prompt: true });
    }

    // A failed rebuild is retried while the turn's repair budget lasts.
    // settle() has dropped the partial session and restored the history.
    function restart(st, ids, reason, err) {
        const reopen = (ctx, onChunk) => new Promise((resolve, reject) => {
            st.first = { resolve, reject };
            send(st, ctx, false, { onChunk, cancellable: true, prompt: true });
        });
        settle(st.c, rebuild(ids, st.opts, reason, err, reopen)).catch((e) => {
            if (st.done) return;
            if (!retryable(e) || repairs >= maxRepairs) return finish(st, null, e);
            repairs++;
            restart(st, ids, 'repair', e);
        });
    }

    // One job of the stream: the prompt, or a token the head did not feed.
    // A prompt longer than T_MAX goes as prefill chunks first, and its last
    // chunk is the job (see sendFills()). `left` is how many tokens the head
    // may feed after it.
    // `rb`: re-sending a token whose verify job was refused (`nospec`), so
    // the peers that ran the verify roll it back.
    // `prompt`: true when starting or rebuilding a turn's prompt (resets the
    // per-turn shared-token counters); false for decode token re-sends.
    function send(st, ids, rb = false, { onChunk = null, cancellable = false, prompt = false } = {}) {
        const c = st.c;
        if (prompt) {
            c.shared = 0;
            c.reused = 0;
        }
        st.adopted = false;
        st.s = c.session;
        st.key = c.key;
        st.feeding = ids;
        const past = c.history.length, cut = commitAt(ids.length);
        st.expect = past + cut;
        st.from = past;
        streams.set(st.s, st);
        const opts = st.nospec ? { ...st.opts, spec: false } : st.opts;
        const job = (hash = null, adopt = 0) => {
            arm(st);
            const loop = loopFor(ids, opts, st.budget - st.sent, c);
            // The summary and the loop's context cover the whole prompt. A
            // pipelined loop's opener carries its first epoch, which fences
            // every frame of an earlier loop of this session on every peer.
            route({
                k: 'job', s: st.s, key: st.key, from: net.id, pos: 0, past: st.expect,
                n: ids.length - cut, ids: ids.slice(cut), opts: optsFor(ids, opts, c),
                prof: opts.prof || undefined,
                ...(wireOf(opts) && { wire: wireOf(opts) }),
                loop,
                ...(loop.pipe && { epoch: epochBase(loop.id) }),
                ...(rb && { rb }),
                ...(st.opts.spec && { mtp: true }),
                ...(hash && { hash }),
                ...(adopt > 0 && { adopt }),
                ...(ple() && { plePrev: pleBefore(c, ids, cut) }),
                ...(engram() && { engPrev: engBefore(c, ids, cut) }),
            });
        };
        // `hashes` content-addresses the pages each chunk fills, and `adopt`
        // is how many chunks of them the path already holds, so they are never
        // sent. Both as in sendPrompt(), which is the round-trip path's
        // equivalent of this function.
        const chunks = (hashes, adopt) => {
            const skip = adopt * T_MAX;
            c.shared = skip;
            c.reused = 0;
            st.adopted = skip > 0;
            if (skip === cut) return job(null, adopt);
            const pre = sendFills(c, ids.slice(skip, cut), past + skip, opts,
                                  { onChunk, cancellable, hashes, adopt,
                                    plePrev: ple() ? pleBefore(c, ids, skip) : null,
                                    engPrev: engram() ? engBefore(c, ids, skip) : null });
            st.fills = pre;
            // Either may come after the stream has failed and moved on.
            const fail = (e) => { if (st.fills === pre && !st.done) failed(st, e); };
            pre.sent.then(() => (pre.error ? fail(pre.error)
                : st.fills === pre && !st.done && job(hashes?.[cut / T_MAX] ?? null)), fail);
        };
        // A continuation turn or sub-chunk prompt carries no hashes and cannot
        // adopt, so it takes the synchronous path: nothing to await, and an
        // extra turn of the loop here would reorder it against an answer.
        if (!worthHashing(past, ids)) return cut ? chunks(null, 0) : job();
        // The stream is registered above, synchronously, so an answer or an
        // `err` that arrives while the probe is out still finds it.
        (async () => {
            const hashes = await promptHashes(ids);
            // st.opts.spec, not opts.spec: that is what the job below will
            // carry, even when this send has speculation off (`nospec`).
            const adopt = c.noProbe || !cut ? 0
                : await probePrefix(c, hashes.slice(0, cut / T_MAX), !!st.opts.spec);
            if (st.done || st.s !== c.session) return;
            if (!cut) return job(hashes[0] ?? null);
            // An adopting prompt carries no hashes: see sendPrompt().
            chunks(adopt ? null : hashes, adopt);
        })().catch((e) => { if (!st.done) failed(st, e); });
    }

    // The prompt's prefill chunks are no longer awaited.
    function settleFills(st) {
        st.fills?.close();
        st.fills = null;
    }

    // Per-answer timeout. Acks and errors detect most failures first.
    function arm(st) {
        clearTimeout(st.timer);
        st.timer = setTimeout(() => failed(st, new Error(
            `no answer from the cluster after ${jobTimeout / 1000}s. A peer probably left.`)), jobTimeout);
    }

    function accept(st, h) {
        if (st.done || h.s !== st.s) return;
        if (h.past !== st.expect) {
            // Behind: an answer to a job this stream gave up on. Ahead: an
            // answer that arrived early, held until the awaited one arrives.
            if (h.past > st.expect && st.early.size < EARLY) st.early.set(h.past, h);
            return;
        }
        clearTimeout(st.timer);
        settleFills(st);
        const c = st.c;
        // A verify job's answer: the drafts it accepted are part of the
        // context (and of the reply) as well as the job's own first id.
        const toks = Array.isArray(h.tokens) && h.tokens.length ? h.tokens : [h.token];
        const accepted = toks.slice(0, -1);
        c.history.push(...st.feeding, ...accepted);
        c.parked = false;
        c.noProbe = false;
        st.adopted = false;
        st.sent += accepted.length;
        for (const t of accepted) {
            st.queue.push({ token: t, eos: false, fed: true, closed: true, draft: true, trace: [], rt: 0 });
        }

        const now = performance.now();
        // `closed`: the head fed the token, so this tab did not have to.
        const answer = {
            token: h.token, eos: !!h.eos, fed: !!h.fed, closed: !!h.fed, trace: h.trace ?? [],
            rt: Math.round((now - st.at) * 100) / 100,
            // A verify's drafts and how many were accepted (specStats).
            ...(h.spec && { spec: h.spec }),
            // Pipelined speculation's counters at this commit (pipeStats).
            ...(h.pipe && { pipe: h.pipe }),
            ...(h.link && { link: h.link }),
        };
        st.at = now;
        if (h.head != null) st.head = h.head;

        // Not fed and the reply is not over: the head does not close the loop
        // or declined, so this tab feeds the token and opens a new loop.
        const resend = !h.fed && !h.eos && !st.halted && st.sent < st.budget;
        if (h.fed) {
            // The head has sent it as the next job. The next answer confirms it.
            st.sent++;
            st.feeding = [h.token];
            st.expect = c.history.length;
            arm(st);
            // A halt requested before the head was known.
            if (st.halted) sendHalt(st);
        } else if (resend) {
            st.sent++;
            answer.fed = true;
        }
        st.queue.push(answer);
        if (st.first) { st.first.resolve(answer); st.first = null; }
        if (!h.fed && !resend) return finish(st, h.eos ? 'eos' : st.halted ? 'stopped' : 'budget');
        wake(st);

        // Must be the last statement. A send can fail synchronously, with the
        // error coming back through deliver() and restarting the stream under
        // a new session.
        if (resend) return send(st, [h.token]);
        const next = st.early.get(st.expect);
        if (next) { st.early.delete(st.expect); accept(st, next); }
    }

    function failed(st, h) {
        if (st.done) return;
        clearTimeout(st.timer);
        settleFills(st);
        // A peer had no room to verify drafts. Nothing broke: re-send the
        // token the head fed, plain, and decode the rest of the turn plain.
        if (h.nospec && !st.first) {
            st.nospec = true;
            st.early.clear();
            sendHalt(st);
            return send(st, st.feeding, true);
        }
        const err = h instanceof Error ? h : new Error(`peer ${h.from ?? ''}: ${h.msg}`);
        if (h.busy) err.busy = true;
        if (streams.get(st.s) === st) streams.delete(st.s);
        st.early.clear();

        const adopted = st.adopted;
        st.adopted = false;
        // The chunk reopening the loop failed. rebuild() handles that.
        if (st.first) { st.first.reject(err); st.first = null; return; }
        // A prompt that adopted a prefix and failed anyway does not probe
        // again, and rebuilds even on `busy` (a lapsed adopt lease): see submit().
        if (adopted) {
            st.c.noProbe = true;
        } else if (err.busy) {
            // A capacity refusal is thrown to the caller, as in submit(), and the
            // session is kept. The job was refused, so no loop is running and the
            // context is still cached.
            return finish(st, null, err);
        }

        // Stop everything running under this session. The halt reaches the
        // head this tab knows of. A repair in progress can hand the loop to a
        // new head that never receives the halt, so the session is also freed
        // along its pins. That includes the entry, which every loop job passes
        // through and which then has no cache for it.
        // submit() only forgets a failed session, since its repair traffic may
        // need the caches. A stream that has given up on a session has no use
        // for that traffic.
        sendHalt(st);
        st.head = null;
        if (repairs >= maxRepairs) {
            // The session is freed, so the next turn rebuilds.
            if (st.s != null) retire(st.s);
            abandon(st.c, [...st.c.history]);
            return finish(st, null, err);
        }
        if (st.s != null) retire(st.s);
        repairs++;
        restart(st, st.feeding, st.c.parked ? 'resume' : 'repair', err);
    }

    function sendHalt(st) {
        if (st.head == null || st.s == null) return;
        if (st.head === net.id) {
            const loop = heading.get(st.s);
            if (loop?.key === st.key) loop.halt = true;
        } else {
            route({ k: 'halt', s: st.s, key: st.key, to: st.head });
        }
    }

    function finish(st, reason, error = null) {
        if (st.done) return;
        st.done = true;
        settleFills(st);
        st.reason = reason;
        st.error = error;
        clearTimeout(st.timer);
        if (streams.get(st.s) === st) streams.delete(st.s);
        if (st.first) { st.first.reject(error ?? new Error('the reply ended')); st.first = null; }
        wake(st);
    }

    function wake(st) {
        const waiters = st.waiters;
        st.waiters = [];
        for (const w of waiters) w();
    }
    const woken = (st) => new Promise((res) => st.waiters.push(res));

    // The consumer's handle on a stream.
    function streamOf(st) {
        return {
            [Symbol.asyncIterator]() { return this; },
            async next() {
                for (;;) {
                    if (st.queue.length) return { value: st.queue.shift(), done: false };
                    if (st.error && !st.thrown) { st.thrown = true; throw st.error; }
                    if (st.done) return { value: undefined, done: true };
                    await woken(st);
                }
            },
            // A consumer that stops pulling (a `break`) halts the loop and
            // waits for every fed token, so the history matches the peers.
            async return() {
                this.halt();
                await this.drain();
                return { value: undefined, done: true };
            },
            // Ask the loop to stop. Tokens already fed arrive as part of the
            // reply.
            halt() {
                if (st.done || st.halted) return;
                st.halted = true;
                sendHalt(st);
            },
            // Resolves when the stream has ended, with or without an error.
            // `history` then holds everything the peers do.
            async drain() {
                while (!st.done) await woken(st);
            },
            get done() { return st.done; },
            get reason() { return st.reason; },
            get sent() { return st.sent; },
            // The error the stream ended on, if next() has not thrown it. That
            // happens when the consumer stopped pulling before the failure. A
            // caller that drains must check it.
            get error() { return st.thrown ? null : st.error; },
        };
    }

    // Whether a reply is being generated in this conversation.
    const busy = (c) => (c.session != null && (pending.has(c.session) || fills.has(c.session)
                                              || probes.has(c.session)))
        || [...streams.values()].some((st) => st.c === c && !st.done);

    // Make `c` the active conversation. Nothing is freed or forgotten. The
    // previous one keeps its pins, so switching back reaches the same caches
    // if they have not been evicted.
    function switchTo(c) {
        if (c?.mesh !== mesh) {
            throw new Error(`that chat belongs to another cluster (${c?.mesh ?? 'none'}), ` +
                `not this one (${mesh})`);
        }
        if (c === conv) return;
        if (busy(conv)) {
            throw new Error('a reply is still being generated. Stop it before switching chats.');
        }
        c.parked = c.session != null;
        if (c.session != null) own.set(c.session, c);
        conv = c;
    }

    return {
        route,
        submit,
        decode,
        switchTo,

        // Make a new conversation in this mesh and activate it. The previous
        // one is parked, not freed.
        newChat() {
            const c = makeConversation({ mesh });
            switchTo(c);
            return c;
        },

        // The clean end of a chat, and the only place a session is freed on
        // purpose. Nothing for it is in flight. Discarding the active
        // conversation starts a new one.
        discard(c = conv) {
            if (c === conv && busy(c)) {
                throw new Error('a reply is still being generated. Stop it first.');
            }
            if (c.session != null) retire(c.session);
            c.session = c.key = null;
            if (c === conv) conv = makeConversation({ mesh });
        },

        // Text cut from the display must leave the context too, or the next
        // turn is conditioned on text the user cannot see. Every job carries
        // T_past, so for KV a rewind drops the tail and later jobs overwrite
        // the stale rows. Recurrent (linear_attention) state has already
        // folded the cut tokens in and cannot be trimmed. The peers would
        // refuse to continue it (stage.js's #checkFed), so on a hybrid
        // checkpoint the next job rebuilds.
        rewind(n) {
            if (n <= 0) return;
            conv.history.length = Math.max(0, conv.history.length - n);
            if (hybrid) conv.stale = true;
        },

        resetRepairs() { repairs = 0; },   // per turn, not per session

        // Live maps, for tests and diagnostics.
        plan, hops, routes, upstream, outbound, fixes, acks, pending, fills, links, heading, streams,
        rtts, rttvars,

        get session() { return conv.session; },
        get conversation() { return conv; },
        get mesh() { return mesh; },
        get ctxLen() { return conv.history.length; },
        get history() { return conv.history; },
        get ran() { return ran; },
        // The last load each peer reported in its acks (see plan()).
        get loads() { return new Map(loads); },
        get repairs() { return repairs; },
        get repaired() { return repaired; },   // hand-offs fixed for other peers
        // How much the ack wait has had to absorb. `extended`: waits re-armed
        // because the channel was open but silent — packet loss, or a far
        // relayed link. `dead`: waits that reached ackCap and were treated as
        // a failure anyway. `backoff`/`window`: the prefill window in force.
        // `rows`: jobs with rows this tab sent, their rows and bytes (net.js
        // rowStats). `paced`: messages queued on a full link instead of
        // refused, and ones dropped from a queue (net.js pacing).
        get congestion() {
            return { extended, dead, backoff, window: window(),
                     ...(net.rowStats && { rows: { ...net.rowStats } }),
                     ...(net.pacing && { paced: { ...net.pacing } }) };
        },
        // What the prefix probes have found. `probes` is how many were
        // answered, `full` how many found the whole offered prefix, `partial`
        // how many found some of it, and `headOnly` how many of those partials
        // were the head holding more than the path's minimum — the number that
        // says whether an asymmetric hit is worth handling. `silent` is probes
        // nothing answered at all, which is a mesh older than this tab.
        get shared() { return { ...shared }; },
        // Tokens of the last prompt the mesh did not compute: the prefix it
        // already held, so this tab never sent it, plus the chunks it did send
        // that a peer answered from another session's result (stage.js's
        // #reused). One number, because the difference is in how the saving was
        // found and not in what it is worth. cli/ui.js prints it next to
        // `cached`.
        get lastShared() { return (conv.shared ?? 0) + (conv.reused ?? 0); },
        get eos() { return eos; },
        set eos(v) { eos = v; },
        get hybrid() { return hybrid; },
        set hybrid(v) { hybrid = !!v; },
        // DeepSeek V4.1's dims (dimsFromManifest), or null: see dsDims.
        get ds() { return dsDims; },
        set ds(d) { dsDims = d?.ds ? d : null; },
        // The prefill window a request at row wire `wire` gets now.
        fillWindow: (wire = 'f16') => window(wire),
    };
}
