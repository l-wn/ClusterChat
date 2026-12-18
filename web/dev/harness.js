// One peer of the GPU harness: an Engine with an API in place of a chat
// window.
//
// tools/mesh.gpu.test.mjs opens one tab of this per peer and drives them all
// from node. Under the API is the production code: web/engine.js,
// web/route.js, web/net.js, web/model/stage.js, web/turn.js, the real kernels
// on a real GPU, the real signaling server, and (unless --wire=bc) real
// datachannels. This file adds a way to set what the peer holds, a way to send
// prompts, and a way to read back what happened.
//
// All of that runs in a worker, through web/serve-client.js, exactly as
// web/peer.js runs it — so the rows here exercise the thread boundary a real
// tab has, and the token-exact replay assertions catch any reordering it
// introduces. runTurn() stays on this side, as it does on the page.
//
// Query parameters
// ----------------
//   role=worker|spectator   serve blocks, or only prompt
//   at=lo-hi                hold exactly this range (engine.serve's `at`, which
//                           peer.html exposes as ?at=). Fixed placement makes
//                           a topology reproducible.
//   blocks=N                offer this capacity and let the server place it
//   vramlimit=bytes         set the VRAM limit before serving, as the welcome
//                           popup does on peer.html. 0 pauses background growth
//                           at its first step whatever the model's size. Raise
//                           it again with harness.setVramLimit.
//   wire=bc                 use a BroadcastChannel in place of the datachannel
//   label=name              this peer's name in the report
//   mesh=<secret>           join this private mesh (web/room.js). Passed in
//                           the query, not the fragment, since the harness URL
//                           is not a real invite.
//   relay=1                 link through TURN only, as peer.html does by
//                           default. Off by default here, since a local run
//                           has no TURN.
//   meshToken=<token>       test only: join with this join token but the link
//                           key of `mesh`. Simulates an intruder that knows
//                           the join token (as the server does) but not the
//                           secret.
//
// A spectator does not call serve(). serve() opens a GPUDevice and runs every
// kernel check before downloading anything, which a hundred spectators would
// each repeat, and a spectator never runs a block. A spectator here is a tab
// that only prompts, as in the mesh.

import { EngineClient } from '../serve-client.js';
import { ContextFullError } from '../errors.js';
import { chatFormat, stopRe } from '../prompt.js';
import { runTurn } from '../turn.js';
import { specSummary, pipeSummary } from '../profile.js';

// Assigned in boot(). Nothing in this module may use `location`, the DOM or
// the GPU at import time: tools/parse.test.mjs imports every browser module
// under Node to check that it evaluates.
let q, ROLE, LABEL, WIRE, wire, log;

const lines = [];
const say = (s, err = false) => {
    lines.push(s);
    if (lines.length > 200) lines.shift();
    if (log) {
        log.textContent = lines.join('\n');
        log.className = err ? 'err' : '';
    }
    console.log(`[${LABEL}] ${s}`);
};

// Every background event the engine reports, recorded so the harness can count
// them. 'repair' is the enqueuer rebuilding its context. 'fix' is a local
// replay another peer did for this chat.
const events = [];
let engine = null;

// Tasks over 50ms on the main thread, which is where a missed signaling ping
// comes from: the socket's message listener, the ack timers and WebRTC's
// callbacks all wait behind whatever is running. Counted here rather than in
// web/net.js so a real tab carries nothing. `stats().longtasks` is null where
// the entry type is unsupported, which is not the same as "none seen".
let longtasks = null;
function watchLongTasks() {
    if (typeof PerformanceObserver !== 'function') return;
    const seen = { count: 0, totalMs: 0, maxMs: 0 };
    try {
        new PerformanceObserver((list) => {
            for (const e of list.getEntries()) {
                seen.count++;
                seen.totalMs += e.duration;
                seen.maxMs = Math.max(seen.maxMs, e.duration);
            }
        }).observe({ type: 'longtask', buffered: true });
    } catch {
        return;              // not supported here; stays null
    }
    longtasks = seen;
}

let CHAT = 'transcript';
let TURN_RE = stopRe(CHAT);
let booted = null;
const progress = { done: 0, total: 0, errors: 0, running: false };

// --- Boot ---

// `?at=lo-hi`, in the format peer.js accepts, places a peer at an exact range.
function placement() {
    const raw = q.get('at');
    if (!raw) return null;
    const m = /^(\d+)[-:](\d+)$/.exec(raw.trim());
    if (!m) throw new Error(`?at=${raw} is not a range. Write it as ?at=lo-hi.`);
    const [lo, hi] = [Number(m[1]), Number(m[2])];
    if (lo >= hi) throw new Error(`?at=${raw} is empty`);
    return [lo, hi];
}

export async function boot() {
    q = new URLSearchParams(location.search);
    ROLE = q.get('role') === 'spectator' ? 'spectator' : 'worker';
    LABEL = q.get('label') ?? ROLE;
    WIRE = q.get('wire') === 'bc' ? 'bc' : 'rtc';
    log = document.getElementById('log');
    watchLongTasks();

    engine = new EngineClient({
        // `--wire bc` swaps the datachannel for a BroadcastChannel inside the
        // worker, before the Engine there is built, so no link is negotiated
        // over the real WebRTC API first.
        wire: WIRE,
        onEvent: (type, detail) => {
            if (type === 'change' || type === 'progress') return;   // fire per token
            events.push({ at: performance.now(), type, ...detail });
            if (type === 'status') say(`status: ${detail.text}`);
            if (type === 'repair') say(`repair (${detail.reason}): ${detail.message ?? ''}`);
        },
        batch: q.get('batch') !== '0',
        share: q.get('share') !== '0',
        // `?mtp=1`: the head holder loads its draft head (Qwen MTP, or
        // DeepSeek V4.1's DSpark drafter); `?dsblock=N` its block size.
        mtp: q.get('mtp') === '1',
        ...(q.has('dsblock') && { dsparkBlock: Number(q.get('dsblock')) }),
        // `?nofence=1`: the Runner believes stale-epoch frames (pipelined
        // speculation's mutation check, tools/mesh.gpu.test.mjs --no-fence).
        ...(q.get('nofence') === '1' && { dsDebug: { noFence: true } }),
        // `?highwater=N`: a link's high-water mark in bytes (net.js), so a
        // test can back a link up; `?nopace=1`: refuse on a full link instead
        // of pacing (tools/mesh.gpu.test.mjs --high-water, --no-pace).
        ...((q.has('highwater') || q.get('nopace') === '1') && { netDebug: {
            ...(q.has('highwater') && { highWater: Number(q.get('highwater')) }),
            ...(q.get('nopace') === '1' && { pace: false }) } }),
    });
    wire = { wire: WIRE };

    booted = (async () => {
        // The invite is derived in the worker: openRoom() closes over a
        // non-extractable CryptoKey, so the room object cannot be cloned.
        const { manifest, canPrompt } = await engine.connect({
            invite: { secret: q.get('mesh') || null,
                      overrideToken: q.get('meshToken') || null },
            relayOnly: q.get('relay') === '1' });
        CHAT = chatFormat(manifest);
        TURN_RE = stopRe(CHAT);
        say(`joined as peer ${engine.net.id}: ${manifest.model}, chat ${CHAT}, ` +
            `tokenizer ${canPrompt ? 'ok' : 'MISSING'}`);

        const out = { id: engine.net.id, label: LABEL, role: ROLE, wire: wire.wire,
                      model: manifest.model, canPrompt, eos: manifest.eos_token_id,
                      held: null, note: null, error: false, gpu: null };

        if (ROLE === 'spectator') {
            say('spectator: no GPU, no blocks, prompts only');
            return out;
        }

        const blocks = q.has('blocks') ? Number(q.get('blocks')) : null;
        // `?sessions=N`: how many concurrent chats this peer keeps frames for.
        // KV is a shared page pool (model.js's makePagePool), so raising this
        // does not multiply KV. On a hybrid checkpoint it does multiply the
        // recurrent state.
        const sessions = q.has('sessions') ? Number(q.get('sessions')) : undefined;
        // `?pages=N`: tokens per KV page. The output must not depend on it,
        // which checks the paging arithmetic: the same prompts at 16, 64 and a
        // page as wide as the whole window must give the same token ids.
        const pageTokens = q.has('pages') ? Number(q.get('pages')) : undefined;
        // Chunks between recurrent keyframes (split.js's SNAP_EVERY). The
        // default spacing is wider than a short test prompt, so a hybrid
        // sharing row sets it small.
        const snapEvery = q.has('snapevery') ? Number(q.get('snapevery')) : undefined;
        // Shared prefix slots this peer keeps (split.js's SNAP_SLOTS), which a
        // private mesh's creator chooses on the create page. It is the binding
        // constraint when several agents prompt at once: each chunk in flight
        // holds a slot, so four sessions a PREFILL_WINDOW deep need ~32.
        const snapSlots = q.has('snapslots') ? Number(q.get('snapslots')) : undefined;
        // `?floor=N`: claim this many positions initially, then grow as usual.
        // Unlike `?blocks=`, growth stays on (see engine.serve).
        const floor = q.has('floor') ? Number(q.get('floor')) : null;
        // `?wait=ms`: how long a new chat waits here for a frame before it is
        // refused (split.js's WAIT_MS). Set to 0 by the scenarios that test
        // the refusal.
        const waitMs = q.has('wait') ? Number(q.get('wait')) : undefined;
        // `?ctx=N`: the context window this peer sizes its KV for. Needed for
        // a big checkpoint whose manifest n_pos (the fallback) would not fit.
        const ctx = q.has('ctx') ? Number(q.get('ctx')) : undefined;
        // Set before serve(), as peer.js does with the welcome popup's answer.
        // It has to be in place before #growClaim starts: a Runner that has run
        // no job counts as idle, so the first growth step is taken with no
        // GROWTH_QUIET_MS wait, and a limit set after boot() resolves races it.
        if (q.has('vramlimit')) await engine.setVramLimit(Number(q.get('vramlimit')));
        // `?experts=ram|disk` + `?expertram=GiB` / `?expertvram=GiB`: offload
        // a MoE model's routed experts (experts.js). Per-peer, like ?gb=.
        const experts = q.get('experts') ? {
            mode: q.get('experts'),
            ramBytes: q.has('expertram') ? Number(q.get('expertram')) * 2 ** 30 : undefined,
            vramBytes: q.has('expertvram') ? Number(q.get('expertvram')) * 2 ** 30 : undefined,
            readers: q.has('expertreaders') ? Number(q.get('expertreaders')) : undefined,
        } : null;
        const r = await engine.serve({ at: placement(), blocks, sessions, pageTokens, snapEvery,
                                       snapSlots, floor, waitMs, ctx, experts });
        Object.assign(out, { role: r.role, held: r.held, note: r.note, error: r.error });
        // The adapter this tab got. A headless Chrome without the Vulkan flags
        // falls back to SwiftShader and everything still passes, on the CPU.
        // The driver asserts on this.
        out.gpu = await adapterName();
        say(`${r.role}: ${r.note}`, r.error);
        return out;
    })();
    try {
        await booted;
    } catch (err) {
        say(`boot failed: ${err.message}`, true);
        booted = Promise.resolve({ label: LABEL, role: ROLE, error: true, note: err.message });
    }
    return booted;
}

async function adapterName() {
    try {
        const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        const i = a?.info ?? {};
        return `${i.vendor ?? '?'}/${i.architecture ?? '?'}${i.description ? ` ${i.description}` : ''}`;
    } catch {
        return null;
    }
}

// --- Prompting ---

// Greedy, with every penalty off. `temp 0` makes the sampler an argmax, so the
// same context must give the same token however the work was split.
// `rep`/`freq`/`pres`/`ngram` change the answer if two sides disagree about
// them, so all four are set explicitly.
const GREEDY = { temp: 0, topK: 0, rep: 1, freq: 0, pres: 0, ngram: 0,
                 chat: true, thinking: false, prof: 0 };

// Classifies a failure message into one of the error kinds the mesh produces.
// They are counted separately because the kind identifies the cause.
//
// `busy` is a peer refusing a new chat because every frame or page is held by
// an active one. `evicted` is a session whose idle cache was reclaimed: its
// next job arrives with past > 0 and no cache (stage.js's #cacheFor).
function classify(message) {
    if (/try again in a moment/.test(message)) return 'busy';
    if (/no longer cached here/.test(message)) return 'evicted';
    if (/no answer from the cluster/.test(message)) return 'timeout';
    if (/is unreachable|is reachable/.test(message)) return 'unreachable';
    if (/rebuild cancelled/.test(message)) return 'cancelled';
    if (/context/.test(message) && /full/.test(message)) return 'context-full';
    return 'other';
}

// One turn through the mesh, using web/turn.js, the function peer.js calls, so
// the production code decides where the reply ends.
// `retryBusy` retries after a capacity refusal, which is the correct response:
// the context is still cached, so asking again after a short wait works. Each
// retry resets first, because a prompt longer than one T_MAX chunk may have
// had some chunks accepted before the refusal. Those are in the history, and
// feeding them again would change the prompt.
async function attempt(text, opts, { retryBusy = 0, backoffMs = 200, fresh = true } = {}) {
    let waited = 0;
    for (let n = 0; ; n++) {
        const r = await one(text, opts);
        if (r.ok || r.why !== 'busy' || n >= retryBusy) {
            return { ...r, busyWaits: waited };
        }
        waited++;
        if (fresh) await engine.reset();
        await new Promise((res) => setTimeout(res, backoffMs));
    }
}

// `opts.stopAfter` calls stop() once that many tokens have arrived. With the
// closed loop, tokens already fed still arrive afterwards.
async function one(text, { stopAfter = 0, ...opts } = {}) {
    const t0 = performance.now();
    const before = events.length;
    try {
        const turn = await runTurn(engine, text, { ...GREEDY, ...opts }, {
            chat: CHAT, turnRe: TURN_RE,
            onToken: stopAfter ? ({ n }) => { if (n >= stopAfter) engine.stop(); } : null,
        });
        return {
            ok: true, prompt: text, ids: turn.ids, text: turn.text,
            stopped: turn.stopped, rewound: turn.rewound, lastFed: engine.lastFed,
            // Of the tokens this reply fed back in, how many the head fed (the
            // closed loop) and not this tab.
            closed: (engine.lastProfile?.samples ?? []).filter((x) => x.loop && x.closed).length,
            promptTokens: turn.promptTokens, ctxLen: engine.ctxLen,
            ms: Math.round(performance.now() - t0),
            // The peers this token crossed, from the profile the router
            // returns. Reported so a wrong answer can be traced to its path.
            path: hops(),
            // Speculative decoding: accepted tokens per pass (profile.js).
            spec: specSummary(engine.lastProfile?.samples ?? []),
            // Pipelined speculation: in-flight depth, frames per token, g.
            pipe: pipeSummary(engine.lastProfile?.samples ?? []),
            events: events.slice(before).map((e) => e.type),
        };
    } catch (err) {
        return {
            ok: false, prompt: text, ids: [], text: '',
            why: err instanceof ContextFullError ? 'context-full'
                : err.busy ? 'busy' : classify(err.message),
            error: err.message,
            ms: Math.round(performance.now() - t0),
            events: events.slice(before).map((e) => e.type),
        };
    }
}

// The peer ids on the last decode job's path, in order.
function hops() {
    const s = engine.lastProfile?.samples ?? [];
    const last = s.filter((x) => x.kind === 'decode').at(-1) ?? s.at(-1);
    return (last?.trace ?? []).map((h) => h.id);
}

export const api = {
    // Everything the driver needs to know about this peer once it is up.
    // Starts the boot if it has not started, so the driver's first call does
    // not depend on module evaluation order.
    boot: () => booted ?? boot(),

    // `prompts` is a list of strings, run sequentially because one Engine is
    // one chat. Concurrency in this harness is across tabs.
    //
    // `fresh` starts a new chat before each prompt, giving independent turns
    // that spread sessions across the peers' KV slots. Without it the turns
    // form one conversation and the context grows.
    //
    // `perTurn`, if given, is merged into `opts` for each turn. A reference
    // run uses it to replay a conversation whose turns were cut at different
    // lengths.
    async run({ prompts, opts = {}, fresh = true, retryBusy = 0, backoffMs = 200,
                gapMs = 0, perTurn = null } = {}) {
        // One call is one conversation. With `fresh` each prompt resets below.
        // Without it the whole list is one chat, reset here so it does not
        // continue the previous call's context.
        if (!fresh) await engine.reset();
        progress.running = true;
        progress.done = 0;
        progress.total = prompts.length;
        progress.errors = 0;
        const out = [];
        for (const [i, text] of prompts.entries()) {
            // A pause between turns. Background growth backs off while a peer
            // is serving (engine.js's GROWTH_QUIET_MS), so a run with no gaps
            // never grows a claim.
            if (gapMs && i) await new Promise((res) => setTimeout(res, gapMs));
            if (fresh) await engine.reset();
            const r = await attempt(text, { ...opts, ...perTurn?.[i] }, { retryBusy, backoffMs, fresh });
            if (!r.ok) progress.errors++;
            out.push(r);
            progress.done++;
        }
        progress.running = false;
        say(`ran ${out.length} turns, ${progress.errors} failed`);
        return out;
    },

    // Polled by the driver during a long run, so a stalled soak is noticed
    // before the timeout.
    progress: () => ({ ...progress, label: LABEL, id: engine.net?.id ?? null }),

    // The VRAM limit, as peer.html's field sets it. `null` is the blank field:
    // no limit. JSON has no Infinity, so the driver sends null. Returns what
    // this peer holds, in MiB, so a caller can compare it against a later read.
    async setVramLimit(bytes = null) {
        return Math.round((await engine.setVramLimit(bytes ?? Infinity)) / 2 ** 20);
    },

    // This peer's state at the end. The runner numbers show whether there was
    // KV pressure: `live` is how many sessions hold frames and `slots` is how
    // many frames exist.
    //
    // Async now, because the engine runs in a worker: everything below `label`
    // is its snapshot (web/serve-host.js), built there from the same getters
    // this function used to read directly. tools/harness/cdp.mjs evaluates with
    // awaitPromise, so the driver's calls are unchanged.
    async stats() {
        const s = await engine.stats();
        const cov = s.net?.coverage ?? null;
        return {
            label: LABEL, id: s.net?.id ?? null, role: s.role,
            ctxLen: s.ctxLen, ran: s.ran,
            peers: s.net?.peers?.length ?? 0,
            covered: cov ? `${cov.covered}/${cov.total}` : null,
            r: cov?.r ?? null,
            // The stretches no ready peer holds, as half-open position ranges.
            holes: cov?.holes ?? [],
            staffed: s.net?.staffed ?? false,
            online: s.net?.online ?? false,
            connected: s.net?.connected ?? false,
            links: s.net?.links ?? [],
            // What ICE settled on per link (net.js's `transports`): whether a
            // GPU-to-GPU link went direct or fell back to the TURN relay.
            transports: s.net?.transports ?? [],
            // `open`: the peers with an open channel, the only ones a message
            // can reach. `roster`: every peer id this tab knows of.
            open: s.net?.open ?? [],
            roster: s.net?.peers?.map((p) => p.id) ?? [],
            private: s.net?.room?.private ?? false,
            authFailures: s.net?.authFailures ?? 0,
            refused: s.net?.refused ?? null,
            // Links a held ready/have announcement is waiting on (net.js).
            linking: s.net?.linking ?? null,
            runner: s.runner,
            events: events.map((e) => ({ type: e.type, at: Math.round(e.at) })),
            nMax: s.ctxMax,
            // Tasks over 50ms on *this* thread. Near zero is now the point:
            // the work moved to the worker. null where the browser has no
            // longtask entries, not zero.
            longtasks: longtasks && { count: longtasks.count,
                                      totalMs: Math.round(longtasks.totalMs),
                                      maxMs: Math.round(longtasks.maxMs) },
            // The same measure on the worker's side, where the work now is.
            // `longtask` entries are per-realm, so the observer above cannot
            // see them; this is the drift of a timer in there.
            lag: s.lag ?? null,
            // How often an ack wait had to be re-armed because the link was
            // open but silent, and how often that still ended in a failure
            // (route.js's armAck). `extended > 0` with `dead === 0` is the fix
            // doing its job.
            congestion: s.congestion ?? null,
            // What this tab's prefix probes found: how many were answered, how
            // many found the whole offered prefix, and of the partial ones how
            // many were the head alone holding more than the path's minimum
            // (route.js's shared).
            share: s.share ?? null,
        };
    },

    // This tab's log lines, for reading a failure in detail.
    lines: () => lines.slice(),
};
