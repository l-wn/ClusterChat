// The page's view of the serving peer, which runs in a worker.
//
// `EngineClient` has the shape of web/engine.js's `Engine`, so web/peer.js and
// web/dev/harness.js drive it the same way they drove the Engine directly, and
// web/turn.js's runTurn() works against it unchanged. What it does not have is
// the Engine: that, the signaling socket, the router and the GPU all live in
// web/serve-host.js, on the other side of a postMessage.
//
// The getters are synchronous because the worker pushes a snapshot of
// everything the page reads with every event it sends — which is already how
// the UI got its data (onChange → re-render). The methods are async because
// they are calls across a thread. Three things need more than that:
//
//   generate()        an async generator whose consumer stops it by breaking
//                     out of the loop (web/turn.js), so a break has to reach
//                     the worker and finalize the generator there
//   conversations     route.js's objects stay in the worker; the page holds ids
//   capacityFor()     web/welcome.js calls it synchronously while it renders,
//                     so the answers come over as a table
//
// `new Worker` happens in start(), never at module scope and never in
// web/engine.js: cli/ bundles the Engine for Node, where there is no Worker,
// and never serves.

import { makeBufferedArray, unpackError } from './serve-protocol.js';
import { installRtcHost } from './rtc-host.js';
import { source as tokenizerSource } from './model/tokenizer.js';
import { OFFLOAD_DEFAULT_BYTES, claimPositions } from './split.js';

// A snapshot before the worker has sent one. Every field reads as "nothing
// yet", which is what the page showed before connect() resolved anyway.
const EMPTY = {
    net: null, role: 'spectator', canPrompt: null, dims: null, ctxLen: 0, ctxMax: 0,
    ran: 0, vramBytes: 0, expertHostBytes: 0, vramLimit: Infinity, ceilingBytes: Infinity, gpuKey: null, blocksPerSec: null, lastStopReason: null,
    lastPromptTokens: 0, lastFed: 0, lastShared: 0, lastProfile: null, hybrid: false, meshTag: null,
    manifest: null, conversation: null, history: new Uint32Array(0), runner: null,
    congestion: null, share: null, capacity: null, offloadCost: null, claimCost: null,
};

// The `net` the page reads. Its roster and scalars are the snapshot's; its
// three methods ask the worker, because each one is a request to the signaling
// server and the page already awaits them.
class NetView {
    constructor(client) { this.c = client; }

    seat() { return this.c.call('seat'); }
    unseat() { return this.c.call('unseat'); }
    enter(lend) { return this.c.call('enter', { lend }); }
}

for (const k of ['id', 'peers', 'people', 'maxPeople', 'positions', 'blocks', 'minBlocks',
                 'sessions', 'maxChats', 'snaps', 'ctx', 'online', 'connected', 'trouble',
                 'refused', 'idled', 'full', 'staffed', 'redundancy', 'authFailures', 'relay',
                 'relayOnly', 'weightsUrl', 'linking', 'me', 'readyPeers', 'coverage',
                 'transports', 'links', 'open', 'room']) {
    Object.defineProperty(NetView.prototype, k, {
        get() { return this.c.snap.net?.[k] ?? null; },
    });
}

export class EngineClient {
    #worker = null;
    #rtc = null;
    #buffered = null;
    #onPageHide = null;
    #onEvent;
    #opts;
    #seq = 0;
    #waiting = new Map();
    #gens = new Map();
    #net = new NetView(this);
    #started = null;
    #ready = false;
    #dropped = false;
    #convSeq = 0;

    snap = EMPTY;

    // The same options Engine takes, plus `wire`: 'bc' swaps the datachannel
    // for a BroadcastChannel inside the worker (tools/mesh.gpu.test.mjs's
    // --wire bc), in which case no RTC crosses the boundary at all.
    constructor({ onEvent = () => {}, mtp = false, dspark = mtp, dsparkBlock = null, warm = true, batch = true,
                  share = true, wire = 'rtc', dsDebug = null, netDebug = null } = {}) {
        this.#onEvent = onEvent;
        this.#opts = { mtp, dspark, dsparkBlock, warm, batch, share, wire, dsDebug, netDebug };
    }

    // Lazy, and the only place a Worker is constructed.
    start() {
        if (this.#dropped) return Promise.reject(new Error('engine dropped'));
        if (this.#started) return this.#started;
        this.#worker = new Worker(new URL('./serve-worker.js', import.meta.url),
                                  { type: 'module', name: 'clusterchat-serve' });
        this.#worker.addEventListener('message', (e) => this.#receive(e.data));
        this.#worker.addEventListener('error', (e) => this.#onWorkerError(e));
        if (this.#opts.wire !== 'bc') {
            this.#buffered = makeBufferedArray();
            this.#rtc = installRtcHost({
                post: (m, transfer) => this.#worker.postMessage(m, transfer ?? []),
                buffered: this.#buffered,
            });
        }
        // net.js reports the tokens this GPU ran as the tab goes. A worker
        // never gets pagehide, so the page forwards it.
        this.#onPageHide = () => {
            try { this.#worker?.postMessage({ t: 'cmd', id: 0, name: 'pagehide' }); } catch { /* going */ }
        };
        globalThis.addEventListener?.('pagehide', this.#onPageHide);
        this.#started = this.call('init', { ...this.#opts, buffered: this.#buffered })
            .then((v) => { this.#ready = true; return v; });
        return this.#started;
    }

    #emit(type, detail) {
        try { this.#onEvent(type, detail); }
        catch (err) { console.error(`onEvent(${type}) threw; the page carried on:`, err); }
    }

    #onWorkerError(e) {
        console.error('the serving worker failed:', e?.message ?? e);
        const err = new Error(e?.message || 'the serving worker failed');
        // Terminate the worker and mark this client dead so an uncaught worker
        // exception cannot leave the worker still generating while the client
        // has ended its waiters.
        this.#dropped = true;
        this.#ready = false;
        if (this.#onPageHide) {
            globalThis.removeEventListener?.('pagehide', this.#onPageHide);
            this.#onPageHide = null;
        }
        const worker = this.#worker;
        this.#worker = null;
        this.#started = null;
        this.#rtc?.stop();
        this.#rtc = null;
        worker?.terminate?.();
        for (const w of this.#waiting.values()) w.reject(err);
        this.#waiting.clear();
        for (const q of this.#gens.values()) {
            q.push({ t: 'gend', ok: false, fatal: true,
                     err: { name: err.name, message: err.message } });
        }
        this.#gens.clear();
        this.snap = {
            ...this.snap,
            role: 'spectator',
            canPrompt: false,
            runner: null,
            vramBytes: 0,
            expertHostBytes: 0,
            net: this.snap.net && {
                ...this.snap.net,
                online: false,
                connected: false,
                links: [],
                open: [],
            },
        };
        if (this.snap.net) this.#emit('change', {});
        this.#emit('status', {
            code: 'worker-failed',
            cause: err,
            text: `The serving worker stopped (${err.message}). Reload the page.`,
            error: true,
            pill: 'engine stopped',
        });
    }

    // --- The bridge ---

    call(name, args = {}) {
        if (this.#dropped) return Promise.reject(new Error('engine dropped'));
        if (name !== 'init' && !this.#ready) {
            let p;
            try { p = this.start(); } catch (err) { return Promise.reject(err); }
            return p.then(() => this.call(name, args));
        }
        const id = ++this.#seq;
        return new Promise((resolve, reject) => {
            this.#waiting.set(id, { resolve, reject });
            this.#worker.postMessage({ t: 'cmd', id, name, args });
        });
    }

    #receive(m) {
        if (m.t === 'rtc') { this.#rtc?.handle(m); return; }
        // Applied before anything resumes on it, so a caller reading
        // `lastFed` the line after its generator ended sees the new value.
        if (m.snap) this.snap = m.snap;
        switch (m.t) {
        case 'ev':
            this.#emit(m.type, m.detail);
            return;
        case 'res': {
            const w = this.#waiting.get(m.id);
            if (!w) return;
            this.#waiting.delete(m.id);
            if (m.ok) w.resolve(m.value);
            else w.reject(unpackError(m.err));
            return;
        }
        case 'tok': {
            // ctxLen rides along with each token rather than forcing a whole
            // snapshot: the page counts tokens against the context as they
            // arrive.
            if (m.ctxLen != null) this.snap = { ...this.snap, ctxLen: m.ctxLen };
            this.#gens.get(m.id)?.push(m);
            return;
        }
        case 'gend':
        case 'returned':
            this.#gens.get(m.id)?.push(m);
            return;
        default:
            return;
        }
    }

    // --- Joining and serving ---

    // `invite` is { secret, model, overrideToken }, not a room. openRoom()
    // returns a frozen object whose seal/verify close over a non-extractable
    // CryptoKey, so it cannot be cloned; the worker derives it instead, and
    // the page keeps its tag and historyTag from the snapshot.
    async connect({ invite = null, relayOnly = true, chats = null, sessions = null,
                    snaps = null, ctx = null, server = null, source = null } = {}) {
        await this.start();
        const r = await this.call('connect',
            { invite, relayOnly, chats, sessions, snaps, ctx, server, source });
        // The page tokenizes as well as the worker: web/turn.js decodes here to
        // find where a stop sequence cut the reply, so it can rewind the
        // context by the right number of tokens. web/model/tokenizer.js is a
        // module, so this realm has its own copy with its own source, and the
        // Engine's tokenizerSource() call happened in the other one. Unset, it
        // falls back to whatever /checkpoint.json names — the production
        // checkpoint, not the cluster's — so a private cluster on another model
        // would cut its replies with the wrong vocabulary, and a turn that hit
        // a stop sequence would fail outright wherever that host is
        // unreachable.
        if (r?.weightsUrl) {
            try { tokenizerSource(r.weightsUrl); }
            catch (err) { console.warn('tokenizer source:', err.message); }
        }
        return {
            manifest: r.manifest,
            canPrompt: r.canPrompt,
            notice: r.notice ?? null,
            warnings: r.warnings ?? [],
            chatTemplate: r.chatTemplate ?? null,
        };
    }

    serve(args = {}) { return this.call('serve', args); }

    async setVramLimit(bytes) {
        const r = await this.call('setVramLimit', { bytes: bytes === Infinity ? null : bytes });
        return r?.vramBytes ?? 0;
    }

    clearCeiling() { return this.call('clearCeiling'); }

    cacheUsage() { return this.call('cacheUsage'); }
    clearCache() { return this.call('clearCache'); }

    // Fire and forget: the worker's generate() polls the flag this sets, and
    // with the closed loop the tokens already fed still arrive.
    stop() { if (this.#worker) this.call('stop').catch(() => {}); }

    rewind(n) { return this.#tell('rewind', { n }); }
    drop() {
        this.#dropped = true;
        this.#ready = false;
        if (this.#onPageHide) {
            globalThis.removeEventListener?.('pagehide', this.#onPageHide);
            this.#onPageHide = null;
        }
        const worker = this.#worker;
        this.#worker = null;
        this.#started = null;
        if (!worker) {
            this.#rtc?.stop();
            this.#rtc = null;
            return;
        }
        let cleaned = false;
        const finish = () => {
            if (cleaned) return;
            cleaned = true;
            clearTimeout(timer);
            this.#rtc?.stop();
            this.#rtc = null;
            worker.terminate?.();
            for (const w of this.#waiting.values()) w.reject(new Error('engine dropped'));
            this.#waiting.clear();
            for (const q of this.#gens.values()) {
                q.push({ t: 'gend', ok: false, fatal: true, err: { message: 'engine dropped' } });
            }
            this.#gens.clear();
        };
        const timer = setTimeout(finish, 250);
        timer.unref?.();
        try {
            const id = ++this.#seq;
            this.#waiting.set(id, { resolve: finish, reject: finish });
            worker.postMessage({ t: 'cmd', id, name: 'drop', args: {} });
        } catch {
            finish();
        }
    }

    // --- Chats ---
    //
    // A conversation is route.js's object, which stays in the worker. The id
    // standing for it is minted here, so these two can answer synchronously:
    // web/peer.js builds a conversation inside attach() while it renders, and
    // making that path async would open a window where the chat on screen is
    // not yet the chat the engine would answer for. postMessage is ordered, so
    // the worker has filed the conversation before any switchTo, discard or
    // generate names it.
    newConversation(history = []) {
        const conv = ++this.#convSeq;
        this.#tell('newConversation', { conv, history: Array.from(history) });
        return conv;
    }

    newChat() {
        const conv = ++this.#convSeq;
        this.#tell('newChat', { conv });
        return conv;
    }

    switchTo(conv) { return this.#tell('switchTo', { conv }); }
    discard(conv = null) { return this.#tell('discard', { conv }); }
    reset() { return this.#tell('reset'); }

    // A call whose result nobody waits for, but whose failure must not be
    // swallowed: the Engine refuses to change chats while a reply is
    // generating, and that is worth seeing.
    #tell(name, args) {
        const p = this.call(name, args);
        p.catch((err) => console.warn(`${name}:`, err));
        return p;
    }

    // --- Generating ---

    // The worker streams tokens as they come. Breaking out of this loop — how
    // web/turn.js ends a turn at a stop sequence — runs the `finally`, which
    // tells the worker to finalize its generator exactly as a local break
    // would have, and waits for it to say it has.
    //
    // That wait matters. Against the Engine directly, a `break` awaits the
    // generator's own `finally`, which halts the closed loop and drains the
    // tokens already fed before the next line runs — and the next lines read
    // `lastFed` and rewind the context by it. Without waiting here, that read
    // would come off a snapshot taken before the drain and rewind the wrong
    // number of tokens, leaving the next turn conditioned on text nobody saw.
    async *generate(text, opts = {}) {
        if (this.#dropped) throw new Error('engine dropped');
        if (!this.#worker) throw new Error('engine not started');
        if (!this.#ready && this.#started) await this.#started;
        if (this.#dropped || !this.#worker) throw new Error('engine dropped');
        const id = ++this.#seq;
        const q = makeQueue();
        this.#gens.set(id, q);
        this.#worker.postMessage({ t: 'gen', id, text, opts });
        let ended = false;
        let accum = '';
        try {
            for (;;) {
                const m = await q.next();
                if (m.t === 'tok') {
                    const delta = m.delta ?? '';
                    accum += delta;
                    yield { text: accum, delta, tokenId: m.tokenId, trace: m.trace };
                    continue;
                }
                ended = true;
                if (!m.ok) throw unpackError(m.err);
                return;
            }
        } finally {
            try {
                if (!ended && this.#worker) {
                    this.#worker.postMessage({ t: 'genreturn', id });
                    // Wait specifically for 'returned' so the worker's
                    // generator finally (drain, lastFed, #generating) has
                    // settled and #receive has applied its snapshot.
                    let gendErr = null;
                    for (;;) {
                        const m = await q.next();
                        if (m.t === 'returned') {
                            if (m.ok === false) throw unpackError(m.err);
                            if (gendErr) throw unpackError(gendErr);
                            break;
                        }
                        if (m.t === 'gend') {
                            if (m.fatal) throw unpackError(m.err);
                            if (!m.ok) gendErr = m.err;
                        }
                    }
                }
            } finally {
                this.#gens.delete(id);
            }
        }
    }

    // --- Read-only state, for the page's rendering ---

    get net() { return this.snap.net ? this.#net : null; }
    get runner() { return this.snap.runner; }
    get role() { return this.snap.role; }
    get canPrompt() { return this.snap.canPrompt; }
    get dims() { return this.snap.dims; }
    get ctxLen() { return this.snap.ctxLen; }
    get ctxMax() { return this.snap.ctxMax; }
    get hybrid() { return !!this.snap.hybrid; }
    get ran() { return this.snap.ran; }
    get congestion() { return this.snap.congestion ?? null; }
    get share() { return this.snap.share ?? null; }
    get vramBytes() { return this.snap.vramBytes; }
    get expertHostBytes() { return this.snap.expertHostBytes ?? 0; }
    get vramLimit() { return this.snap.vramLimit; }
    get ceilingBytes() { return this.snap.ceilingBytes ?? Infinity; }
    get gpuKey() { return this.snap.gpuKey ?? null; }
    get blocksPerSec() { return this.snap.blocksPerSec; }
    get lastStopReason() { return this.snap.lastStopReason; }
    get lastPromptTokens() { return this.snap.lastPromptTokens; }
    get lastFed() { return this.snap.lastFed; }
    get lastShared() { return this.snap.lastShared ?? 0; }
    get lastProfile() { return this.snap.lastProfile; }
    get meshTag() { return this.snap.meshTag; }
    get manifest() { return this.snap.manifest; }
    get conversation() { return this.snap.conversation; }
    get history() { return this.snap.history; }

    // web/welcome.js calls this while it renders, so it answers from the table
    // the worker sent. The lending slider offers whole gigabytes and one stop
    // past them meaning no limit (web/lend.js, whose `value` reads Infinity
    // there), which is every value this is ever asked for; the last entry is
    // that stop.
    //
    // `experts` is what serve() will be given. A tab that offloads a MoE
    // model's experts claims once, for its whole limit, by another sum than
    // the table's (which prices the experts on the GPU), so that case is
    // worked out here from the two sums the worker sent (engine.js
    // offloadCosts), as engine.js #capacity does.
    capacityFor(bytes, experts = undefined) {
        const cost = this.#offloadCostFor(experts);
        if (cost) {
            const net = this.snap.net;
            if (!net?.positions || !(bytes > 0)) return 0;
            const budget = Number.isFinite(bytes) ? bytes : OFFLOAD_DEFAULT_BYTES;
            const n = claimPositions(cost, budget, net.positions);
            return n >= Math.max(1, net.minBlocks || 1) ? n : 0;
        }
        const table = this.snap.capacity;
        if (!table) return 0;
        if (!Number.isFinite(bytes)) return table[table.length - 1] ?? 0;
        const gb = Math.round(bytes / 2 ** 30);
        return table[Math.min(Math.max(gb, 0), table.length - 2)] ?? 0;
    }

    #offloadCostFor(experts) {
        const c = this.snap.offloadCost;
        if (!c || !experts?.mode || experts.mode === 'resident') return null;
        return experts.vramBytes != null
            ? { fixed: c.set.fixed + experts.vramBytes, per: c.set.per,
                ...(c.set.whole != null && { whole: c.set.whole + experts.vramBytes }) }
            : c.auto;
    }

    // What a claim costs a tab given `experts`: `fixed` bytes whatever it
    // holds plus `per` bytes a position. Matches Engine.claimCostFor() for
    // both offloaded and dense/resident models; null before connect().
    claimCostFor(experts = undefined) {
        return this.#offloadCostFor(experts) ?? this.snap.claimCost ?? null;
    }

    // The worker's own state, for web/dev/harness.js. Includes `lag`, the
    // event-loop stalls on that side: the page's longtask observer cannot see
    // them, because `longtask` entries are per-realm.
    stats() { return this.call('stats'); }
}

// A one-reader queue over the messages of one generate().
function makeQueue() {
    const items = [];
    let wake = null;
    return {
        push(m) {
            items.push(m);
            const w = wake;
            wake = null;
            w?.();
        },
        async next() {
            while (!items.length) await new Promise((res) => { wake = res; });
            return items.shift();
        },
    };
}
