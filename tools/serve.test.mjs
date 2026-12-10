// Tests the worker boundary in web/serve-client.js: that every room-shaping
// choice a page makes reaches the worker's join, and that every scalar the
// worker mirrors in its snapshot is readable through `engine.net`.
//
// This is the seam a creator's choices cross. `snaps` was added to the join on
// both sides of it and dropped in the middle, so a private mesh opened with
// the server's default no matter what the create page chose, and nothing
// caught it: no test touched this file, and the dev harness asks for slots
// through serve() instead.
//
//   node tools/serve.test.mjs

import { EngineClient } from '../web/serve-client.js';
import { install as installServeHost } from '../web/serve-host.js';
import { installRtcProxy } from '../web/rtc-proxy.js';
import { installRtcHost } from '../web/rtc-host.js';
import { LINK_SLOTS, SLOT_STRIDE } from '../web/serve-protocol.js';
import { Engine } from '../web/engine.js';
import { runTurn } from '../web/turn.js';

globalThis.crypto ??= (await import('node:crypto')).webcrypto;

let pass = 0, fail = 0;
const eq = (name, got, want) => {
    if (got === want) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`); }
};
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};

// The least Worker the client needs: it records what the page posts and
// answers each command with an empty result. `wire: 'bc'` keeps installRtcHost
// (and the rest of the browser) out of it.
function stubWorker() {
    const sent = [];
    globalThis.Worker = class {
        constructor() { this.on = null; }
        addEventListener(type, fn) { if (type === 'message') this.on = fn; }
        postMessage(m) {
            sent.push(m);
            if (m.t !== 'cmd' || !m.id) return;
            queueMicrotask(() => this.on?.({ data: { t: 'res', id: m.id, ok: true, value: {} } }));
        }
    };
    return { sent, cmd: (name) => sent.find((m) => m.t === 'cmd' && m.name === name)?.args };
}

console.log('\nconnect() carries the creator\'s choices to the worker');
{
    const { cmd } = stubWorker();
    const engine = new EngineClient({ wire: 'bc' });
    await engine.connect({ invite: { secret: 'a'.repeat(22), model: 'qwen3.5-4b' },
                           chats: 3, sessions: 20, snaps: 48, ctx: 32768, relayOnly: false });
    const args = cmd('connect');
    eq('the invite', args.invite.secret, 'a'.repeat(22));
    eq('its model', args.invite.model, 'qwen3.5-4b');
    eq('chats at once', args.chats, 3);
    eq('chats in memory', args.sessions, 20);
    eq('shared prefixes', args.snaps, 48);
    eq('the context window', args.ctx, 32768);
    eq('relayOnly', args.relayOnly, false);
}

console.log('\nand defaults every one it is not given');
{
    const { cmd } = stubWorker();
    const engine = new EngineClient({ wire: 'bc' });
    await engine.connect({});
    const args = cmd('connect');
    eq('no invite: the global mesh', args.invite, null);
    eq('no chat limit asked', args.chats, null);
    eq('no session count asked', args.sessions, null);
    eq('no prefix count asked', args.snaps, null);
    eq('no context asked', args.ctx, null);
    eq('relayed by default', args.relayOnly, true);
}

console.log('\nserve() forwards the expert-offload knob to the worker whole');
{
    const { cmd } = stubWorker();
    const engine = new EngineClient({ wire: 'bc' });
    const experts = { mode: 'disk', ramBytes: 8 * 2 ** 30, vramBytes: 2 ** 30 };
    await engine.connect({});
    await engine.serve({ blocks: 2, experts });
    const args = cmd('serve');
    eq('blocks', args.blocks, 2);
    eq('the offload mode', args.experts.mode, 'disk');
    eq('its RAM pledge', args.experts.ramBytes, 8 * 2 ** 30);
    eq('its VRAM budget', args.experts.vramBytes, 2 ** 30);
}

console.log('\nevery scalar the worker mirrors is readable through engine.net');
{
    stubWorker();
    const engine = new EngineClient({ wire: 'bc' });
    // The shape serve-host.js's snapshot() builds, as the page receives it.
    const net = { id: 2, sessions: 16, maxChats: 4, snaps: 48, ctx: 16384, online: 3 };
    engine.snap = { ...engine.snap, net };
    for (const [k, want] of Object.entries(net)) eq(`net.${k}`, engine.net[k], want);
    eq('and a field the worker did not send reads null', engine.net.coverage, null);
}

console.log('\ndrop() cleans up worker, RTC host, and pagehide listener');
{
    let terminated = false;
    let postedDrop = false;
    const prevAdd = globalThis.addEventListener;
    const prevRem = globalThis.removeEventListener;
    const pagehide = new Set();
    globalThis.addEventListener = (t, fn) => { if (t === 'pagehide') pagehide.add(fn); };
    globalThis.removeEventListener = (t, fn) => { if (t === 'pagehide') pagehide.delete(fn); };
    globalThis.Worker = class {
        constructor() { this.on = null; }
        addEventListener(type, fn) { if (type === 'message') this.on = fn; }
        postMessage(m) {
            if (m.t === 'cmd' && m.name === 'drop') postedDrop = true;
            if (m.t !== 'cmd' || !m.id) return;
            queueMicrotask(() => this.on?.({ data: { t: 'res', id: m.id, ok: true, value: {} } }));
        }
        terminate() { terminated = true; }
    };
    const engine = new EngineClient({ wire: 'bc' });
    await engine.connect({});
    eq('pagehide listener was installed on start()', pagehide.size, 1);
    engine.drop();
    eq('drop() removes pagehide listener immediately', pagehide.size, 0);
    await new Promise((r) => setTimeout(r, 20));
    eq('drop() forwards drop command to worker', postedDrop, true);
    eq('drop() terminates the worker', terminated, true);
    globalThis.addEventListener = prevAdd;
    globalThis.removeEventListener = prevRem;
}

console.log('\nIssue #12 & #40: ChannelProxy.bufferedAmount with SAB and bridge.chans cleanup');
{
    const shared = new Int32Array(new SharedArrayBuffer(LINK_SLOTS * SLOT_STRIDE * 4));
    const realChans = [];
    class FakeChannel extends EventTarget {
        constructor(label) {
            super();
            this.label = label;
            this.binaryType = 'arraybuffer';
            this.readyState = 'connecting';
            this.bufferedAmount = 0;
            this.closed = false;
            realChans.push(this);
        }
        send(buf) { this.bufferedAmount += buf.byteLength; }
        close() { this.closed = true; this.readyState = 'closed'; }
        open() { this.readyState = 'open'; this.dispatchEvent(new Event('open')); }
        drainBytes(n) { this.bufferedAmount = Math.max(0, this.bufferedAmount - n); }
    }
    class FakePC extends EventTarget {
        constructor() {
            super();
            this.iceGatheringState = 'complete';
            this.connectionState = 'connected';
            this.iceConnectionState = 'connected';
            this.localDescription = null;
            this.sctp = { maxMessageSize: 256 * 1024 };
        }
        createDataChannel(label) { return new FakeChannel(label); }
        close() { this.connectionState = 'closed'; }
    }
    const prevRTC = globalThis.RTCPeerConnection;
    globalThis.RTCPeerConnection = FakePC;
    try {
        const hostQueue = [];
        const proxyQueue = [];
        let proxy, host;
        proxy = installRtcProxy({
            post: (m) => hostQueue.push(m),
            buffered: shared,
        });
        host = installRtcHost({
            post: (m) => proxyQueue.push(m),
            buffered: shared,
        });
        const flushHost = () => { while (hostQueue.length) host.handle(hostQueue.shift()); };
        const flushProxy = () => { while (proxyQueue.length) proxy.handle(proxyQueue.shift()); };
        const flushAll = () => { while (hostQueue.length || proxyQueue.length) { flushHost(); flushProxy(); } };

        const pc = new proxy.RTCPeerConnection({});
        const ch = pc.createDataChannel('mesh');
        flushHost();
        const realCh = realChans[realChans.length - 1];
        realCh.open();
        flushProxy();
        eq('channel opened through proxy', ch.readyState, 'open');

        // Send 1 MiB: queued in postMessage (not yet processed by host).
        const frame = new Uint8Array(1024 * 1024);
        ch.send(frame);
        eq('before host handles send, bufferedAmount equals posted frame size', ch.bufferedAmount, 1024 * 1024);

        // Host sends frame to SCTP (SCTP holds 1 MiB). Must NOT double-count to 2 MiB!
        flushHost();
        eq('after host sends to SCTP, bufferedAmount is 1 MiB (no double-count)', ch.bufferedAmount, 1024 * 1024);

        // SCTP drains to 0 without any incoming chev message.
        realCh.drainBytes(1024 * 1024);
        await new Promise((r) => setTimeout(r, 35));
        eq('after SCTP drains with zero chev messages, bufferedAmount returns to 0', ch.bufferedAmount, 0);

        // Unacked burst of 16 MiB (above 12 MiB SEND_CEILING) with zero incoming chev messages.
        for (let i = 0; i < 16; i++) {
            ch.send(frame);
            flushHost();
            realCh.drainBytes(1024 * 1024);
        }
        await new Promise((r) => setTimeout(r, 35));
        eq('16 MiB unacked burst drains cleanly to 0 without wedging', ch.bufferedAmount, 0);

        // 32-bit wraparound across signed/unsigned boundary (0x7fffffff -> 0x80000000 -> 0).
        const slot = pc.slot;
        ch.postedTotal = 0xffffff00;
        Atomics.store(shared, slot * SLOT_STRIDE + 1, 0xffffff00 | 0);
        Atomics.store(shared, slot * SLOT_STRIDE, 0);
        const small = new Uint8Array(512);
        ch.send(small);
        eq('across uint32 wraparound, in-flight bytes stay exact before host send', ch.bufferedAmount, 512);
        flushHost();
        eq('across uint32 wraparound, bufferedAmount stays exact after host send', ch.bufferedAmount, 512);
        realCh.drainBytes(512);
        await new Promise((r) => setTimeout(r, 35));
        eq('across uint32 wraparound, bufferedAmount drains to 0', ch.bufferedAmount, 0);

        // Issue #40: ChannelProxy.close() and bridge.release() remove closed/unopened channels from bridge.chans.
        const pcUnopened = new proxy.RTCPeerConnection({});
        const chUnopened = pcUnopened.createDataChannel('unopened');
        flushAll();
        ok('unopened channel is tracked in bridge.chans before close', chUnopened.bridge.chans.has(chUnopened.chId));
        chUnopened.close();
        eq('ChannelProxy.close() deletes unopened channel from bridge.chans',
            chUnopened.bridge.chans.has(chUnopened.chId), false);
        pcUnopened.close();
        pc.close();
        flushAll();
        eq('closing all PCs leaves bridge.chans empty', ch.bridge.chans.size, 0);
        host.stop();
    } finally {
        globalThis.RTCPeerConnection = prevRTC;
    }
}

console.log('\nIssue #39: Worker error event rejects pending #waiting and active #gens and terminates worker');
{
    const listeners = { message: [], error: [] };
    let terminated = false;
    globalThis.Worker = class {
        addEventListener(type, fn) { listeners[type]?.push(fn); }
        postMessage(m) {
            if (m.t === 'cmd' && m.name === 'init') {
                queueMicrotask(() => {
                    for (const fn of listeners.message) fn({ data: { t: 'res', id: m.id, ok: true, value: {} } });
                });
            }
        }
        terminate() { terminated = true; }
    };
    const events = [];
    const engine = new EngineClient({ wire: 'bc', onEvent: (type, detail) => events.push({ type, detail }) });
    await engine.start();
    engine.snap = {
        ...engine.snap,
        role: 'worker', canPrompt: true, vramBytes: 2 ** 30, runner: { lo: 0, hi: 4 },
        net: { id: 1, online: true, connected: true, links: [2], open: [2] },
    };
    const pendingCall = engine.call('connect', {});
    const gen = engine.generate('hello');
    const pendingGen = gen.next();
    for (const fn of listeners.error) fn({ message: 'worker OOM crash' });

    let callErr = null, genErr = null, afterErr = null;
    try { await pendingCall; } catch (e) { callErr = e; }
    try { await pendingGen; } catch (e) { genErr = e; }
    try { await engine.call('stats'); } catch (e) { afterErr = e; }
    ok('worker error rejects pending call()', /worker OOM crash/.test(callErr?.message ?? ''), callErr?.message);
    ok('worker error rejects active generate()', /worker OOM crash/.test(genErr?.message ?? ''), genErr?.message);
    eq('worker error terminates worker to prevent state divergence', terminated, true);
    ok('subsequent call() after worker error rejects cleanly as dropped',
        /dropped/.test(afterErr?.message ?? ''), afterErr?.message);
    eq('worker error clears serving snapshot state',
        JSON.stringify([engine.role, engine.canPrompt, engine.runner, engine.vramBytes, engine.net.online, engine.net.connected]),
        JSON.stringify(['spectator', false, null, 0, false, false]));
    eq('worker error emits change then status(worker-failed) to onEvent',
        events.map((ev) => `${ev.type}:${ev.detail?.code ?? ''}`).join(','),
        'change:,status:worker-failed');
}

console.log('\nIssue #51: generate() after start() waits for init before posting');
{
    const posted = [];
    let resolveInit = null;
    globalThis.Worker = class {
        constructor() { this.on = null; }
        addEventListener(type, fn) { if (type === 'message') this.on = fn; }
        postMessage(m) {
            posted.push(m.t === 'cmd' ? m.name : m.t);
            if (m.t === 'cmd' && m.name === 'init') {
                resolveInit = () => this.on?.({ data: { t: 'res', id: m.id, ok: true, value: {} } });
            } else if (m.t === 'gen') {
                queueMicrotask(() => this.on?.({ data: { t: 'gend', id: m.id, ok: true } }));
            }
        }
        terminate() {}
    };
    const engine = new EngineClient({ wire: 'bc' });
    const started = engine.start();
    const genDone = (async () => {
        for await (const _ of engine.generate('hi')) void _;
    })();
    await new Promise((r) => setTimeout(r, 10));
    eq('generate() does not post before init resolves', posted.join(','), 'init');
    resolveInit();
    await started;
    await genDone;
    eq('generate() posts only after init resolves', posted.join(','), 'init,gen');
    engine.drop();
}

console.log('\nIssue #51: Auto-start failed init does not emit unhandledRejection');
{
    const unhandled = [];
    const onUnhandled = (reason) => unhandled.push(reason);
    process.on('unhandledRejection', onUnhandled);
    globalThis.Worker = class {
        constructor() { this.on = null; }
        addEventListener(type, fn) { if (type === 'message') this.on = fn; }
        postMessage(m) {
            if (m.t === 'cmd' && m.name === 'init') {
                queueMicrotask(() => this.on?.({
                    data: { t: 'res', id: m.id, ok: false, err: { message: 'init boom' } },
                }));
            }
        }
        terminate() {}
    };
    try {
        const engine = new EngineClient({ wire: 'bc' });
        let callerErr = null;
        try { await engine.setVramLimit(2 ** 30); } catch (e) { callerErr = e; }
        await new Promise((r) => setTimeout(r, 20));
        ok('failed auto-start init rejects caller promise', /init boom/.test(callerErr?.message ?? ''),
            callerErr?.message);
        eq('failed auto-start init produces zero unhandled rejections', unhandled.length, 0);
        engine.drop();
    } finally {
        process.off('unhandledRejection', onUnhandled);
    }
}

console.log('\nIssue #11: serve-client waits for returned (ignoring premature gend) and awaits rewind()');
{
    const prevFetch = globalThis.fetch;
    globalThis.fetch = async (url) => {
        if (String(url).endsWith('/tokenizer/tokenizer.json')) {
            return {
                ok: true, status: 200,
                json: async () => ({
                    model: {
                        type: 'BPE',
                        vocab: { a: 0, b: 1, c: 2, d: 3, e: 4, w: 5, r: 6, m: 7 },
                        merges: [],
                    },
                    pre_tokenizer: { type: 'ByteLevel', add_prefix_space: false, use_regex: true },
                    added_tokens: [],
                }),
            };
        }
        return prevFetch(url);
    };
    const { source: tokenizerSource } = await import('../web/model/tokenizer.js');
    tokenizerSource('http://stub-tok-1/w');
    try {
        let onMsg = null;
        globalThis.Worker = class {
            addEventListener(type, fn) { if (type === 'message') onMsg = fn; }
            postMessage(m) {
                if (m.t === 'cmd' && m.name === 'init') {
                    queueMicrotask(() => onMsg?.({ data: { t: 'res', id: m.id, ok: true, value: {} } }));
                } else if (m.t === 'cmd' && m.name === 'rewind') {
                    // Delay rewind completion to verify runTurn() awaits it before returning.
                    setTimeout(() => onMsg?.({
                        data: {
                            t: 'res', id: m.id, ok: true, value: null,
                            snap: { ...engine.snap, history: new Uint32Array([10, 0, 1, 2]), ctxLen: 4 },
                        },
                    }), 20);
                } else if (m.t === 'gen') {
                    queueMicrotask(() => {
                        onMsg?.({ data: { t: 'tok', id: m.id, delta: 'a', tokenId: 0, trace: [], ctxLen: 2 } });
                        onMsg?.({ data: { t: 'tok', id: m.id, delta: 'b', tokenId: 1, trace: [], ctxLen: 3 } });
                        onMsg?.({ data: { t: 'tok', id: m.id, delta: 'c', tokenId: 2, trace: [], ctxLen: 4 } });
                        onMsg?.({ data: { t: 'tok', id: m.id, delta: 'd', tokenId: 3, trace: [], ctxLen: 5 } });
                        onMsg?.({ data: { t: 'tok', id: m.id, delta: 'e', tokenId: 4, trace: [], ctxLen: 6 } });
                    });
                } else if (m.t === 'genreturn') {
                    // Simulate a raced/premature gend with stale lastFed: 0 before settled returned.
                    queueMicrotask(() => {
                        onMsg?.({ data: { t: 'gend', id: m.id, ok: true, snap: { ...engine.snap, lastFed: 0 } } });
                    });
                    setTimeout(() => {
                        onMsg?.({
                            data: {
                                t: 'returned', id: m.id, ok: true,
                                snap: {
                                    ...engine.snap, lastFed: 6, lastPromptTokens: 1,
                                    history: new Uint32Array([10, 0, 1, 2, 3, 4, 5]), ctxLen: 7,
                                },
                            },
                        });
                    }, 15);
                }
            }
            terminate() {}
        };
        const engine = new EngineClient({ wire: 'bc' });
        await engine.start();
        const turnRe = { exec: (text) => (text.length >= 5 ? { index: 3 } : null) };
        const turn = await runTurn(engine, 'a', { chat: true, maxTokens: 10 },
            { chat: 'transcript', turnRe, prompt: 'a' });
        eq('runTurn saw settled lastFed from returned (not premature gend)', turn.inCache, 6);
        eq('runTurn computed exact rewind count past cut', turn.rewound, 3);
        eq('after runTurn resolves, engine.history already reflects awaited rewind()',
            Array.from(engine.history).join(','), '10,0,1,2');
        engine.drop();
    } finally {
        globalThis.fetch = prevFetch;
    }
}

console.log('\nIssues #11, #39, #51: Real serve-host + EngineClient integration');
{
    const prevWS = globalThis.WebSocket;
    const prevFetch = globalThis.fetch;
    const prevLoc = globalThis.location;
    globalThis.location = { origin: 'http://localhost:8000', protocol: 'http:', host: 'localhost:8000' };
    let lastWS = null;
    globalThis.WebSocket = class {
        constructor() {
            lastWS = this;
            this.readyState = 1;
            this._ls = {};
            queueMicrotask(() => {
                for (const fn of this._ls.open ?? []) fn({});
            });
        }
        addEventListener(type, fn) { (this._ls[type] ??= []).push(fn); }
        send(raw) {
            const m = JSON.parse(raw);
            if (m.type === 'join') {
                queueMicrotask(() => {
                    const data = JSON.stringify({
                        type: 'welcome', id: 1,
                        peers: [{ id: 1, lo: 0, hi: 4, have: 4, ready: true }],
                        positions: 4, blocks: 2, minBlocks: 1,
                        sessions: 8, snaps: 4, ctx: 256, maxChats: 2,
                        weightsUrl: 'http://stub-tok-1/w',
                    });
                    for (const fn of this._ls.message ?? []) fn({ data });
                });
            }
        }
        close() { this.readyState = 3; }
    };
    const TINY_MANIFEST = {
        model: 'tiny-dense',
        n_layer: 2, n_head: 2, n_kv_head: 2, head_dim: 4,
        hidden: 8, ffn: 16, vocab: 32, n_pos: 256,
        rms_eps: 1e-5, rope_theta: 10000, eos_token_id: 31,
        weight_layout: 'out_in', dtype: 'f16',
    };
    globalThis.fetch = async (url) => {
        const s = String(url);
        if (s.endsWith('/manifest.json')) {
            return new Response(JSON.stringify(TINY_MANIFEST),
                { status: 200, headers: { 'content-type': 'application/json' } });
        }
        if (s.endsWith('/tokenizer/tokenizer.json')) {
            const tok = {
                model: {
                    type: 'BPE',
                    vocab: { a: 0, b: 1, c: 2, w: 3, r: 4, m: 5 },
                    merges: [],
                },
                pre_tokenizer: { type: 'ByteLevel', add_prefix_space: false, use_regex: true },
                added_tokens: [],
            };
            return new Response(JSON.stringify(tok),
                { status: 200, headers: { 'content-type': 'application/json' } });
        }
        throw new Error(`unexpected fetch: ${s}`);
    };

    // Wire real serve-host.js to EngineClient through an in-memory Worker shim.
    let workerCreated = 0;
    const hostPosts = [];
    globalThis.Worker = class {
        constructor() {
            workerCreated++;
            this._ls = { message: [], error: [] };
            this._host = installServeHost((msg) => {
                hostPosts.push(msg);
                queueMicrotask(() => {
                    for (const fn of this._ls.message) fn({ data: msg });
                });
            });
        }
        addEventListener(type, fn) { this._ls[type]?.push(fn); }
        postMessage(m) {
            queueMicrotask(() => this._host.handle(m));
        }
        terminate() {}
    };

    try {
        // Issue #51: pre-connect() calls on EngineClient must not dereference null #worker.
        const pre = new EngineClient({ wire: 'bc' });
        pre.stop();
        eq('Issue #51: stop() before connect() is a no-op and spawns no worker', workerCreated, 0);
        let preGenErr = null;
        try { for await (const _ of pre.generate('hi')) void _; } catch (e) { preGenErr = e; }
        ok('Issue #51: generate() before start() throws cleanly instead of TypeError',
            /not started/.test(preGenErr?.message ?? ''), preGenErr?.message);
        await pre.setVramLimit(4 * 2 ** 30);
        eq('Issue #51: setVramLimit() before connect() auto-starts worker and succeeds',
            pre.vramLimit, 4 * 2 ** 30);
        const preConv = pre.newConversation([1, 2]);
        ok('Issue #51: newConversation() before connect() returns a valid id', preConv > 0);
        pre.drop();
        let postDropErr = null;
        try { await pre.setVramLimit(2 ** 30); } catch (e) { postDropErr = e; }
        ok('Issue #51: calls after drop() reject with engine dropped and do not respawn',
            /dropped/.test(postDropErr?.message ?? '') && workerCreated === 1,
            `${postDropErr?.message}, workers=${workerCreated}`);

        // Issue #39: conversation tracking, cleanup on discard()/reset(), and Engine parity getters.
        const client = new EngineClient({ wire: 'bc' });
        await client.connect({ server: 'ws://stub' });
        const initConv = client.conversation;
        ok('Issue #39: connect() registers initial conversation with non-null id', initConv != null && initConv !== 0,
            `got ${initConv}`);
        eq('Issue #39: hybrid getter mirrors Engine', client.hybrid, false);
        eq('Issue #39: lastShared getter mirrors Engine', client.lastShared, 0);
        ok('Issue #39: congestion getter mirrors snapshot', client.congestion != null && 'window' in client.congestion);
        ok('Issue #39: share getter mirrors snapshot', client.share != null && 'probes' in client.share);
        const cost = client.claimCostFor();
        ok('Issue #39: claimCostFor() returns { fixed, per } on dense/resident model',
            cost != null && Number.isFinite(cost.fixed) && Number.isFinite(cost.per),
            JSON.stringify(cost));
        eq('Issue #39: capacityFor(Infinity) on dense model still uses unlimited table entry',
            client.capacityFor(Infinity), 4);

        // Discard active conversation -> replacement must be non-null and addressable by switchTo().
        await client.discard();
        const afterDiscard = client.conversation;
        ok('Issue #39: discard() of active chat keeps engine.conversation non-null and fresh',
            afterDiscard != null && afterDiscard !== initConv, `init=${initConv} after=${afterDiscard}`);
        const c2 = client.newChat();
        await client.switchTo(afterDiscard);
        eq('Issue #39: replacement conversation after discard() is addressable by switchTo()',
            client.conversation, afterDiscard);
        // Discarding c2 deletes it from worker convs map, so switching back to it must fail.
        await client.discard(c2);
        let staleSwitchErr = null;
        try { await client.switchTo(c2); } catch (e) { staleSwitchErr = e; }
        ok('Issue #39: discarded conversation is removed from worker convs map',
            staleSwitchErr !== null, 'expected switchTo(discarded) to fail');

        // reset() deletes old active conversation and registers the new one.
        const beforeReset = client.conversation;
        await client.reset();
        const afterReset = client.conversation;
        ok('Issue #39: reset() keeps engine.conversation non-null and fresh',
            afterReset != null && afterReset !== beforeReset, `before=${beforeReset} after=${afterReset}`);
        let staleResetErr = null;
        try { await client.switchTo(beforeReset); } catch (e) { staleResetErr = e; }
        ok('Issue #39: reset() removes previous active conversation from worker convs map',
            staleResetErr !== null, 'expected switchTo(pre-reset) to fail');

        // Repeated discard() -> newConversation() -> switchTo() (peer.js deleteChat flow)
        // must reclaim earlier empty untouched replacement conversations.
        const firstReplacement = client.conversation;
        const userChat1 = client.newConversation([]);
        await client.switchTo(userChat1);
        await client.discard(userChat1);
        let leakedReplacementErr = null;
        try { await client.switchTo(firstReplacement); } catch (e) { leakedReplacementErr = e; }
        ok('Issue #39: empty untouched replacement conversation is reclaimed on subsequent replacement',
            leakedReplacementErr !== null, 'expected old empty replacement to be reclaimed');

        // Issue #11: real serve-host genreturn waits for generator finally (no premature gend)
        // and propagates drain errors.
        const origGenerate = Engine.prototype.generate;
        const origStop = Engine.prototype.stop;
        try {
            let drainShouldThrow = false;
            let hostLastFed = 0;
            let hostGenerating = false;
            const origLastFedDesc = Object.getOwnPropertyDescriptor(Engine.prototype, 'lastFed');
            Object.defineProperty(Engine.prototype, 'lastFed', {
                configurable: true,
                get() { return hostLastFed; },
            });
            let releaseNext = null;
            Engine.prototype.stop = function () {
                const r = releaseNext;
                releaseNext = null;
                r?.();
            };
            Engine.prototype.generate = async function* () {
                hostGenerating = true;
                hostLastFed = 0;
                try {
                    yield { text: 'a', delta: 'a', tokenId: 0, trace: [] };
                    // Suspend in-flight it.next() until stop() wakes it (simulating closed loop).
                    await new Promise((r) => { releaseNext = r; });
                    yield { text: 'ab', delta: 'b', tokenId: 1, trace: [] };
                } finally {
                    // Simulate async stream.drain() before settling lastFed and #generating.
                    await new Promise((r) => setTimeout(r, 20));
                    hostLastFed = 5;
                    hostGenerating = false;
                    if (drainShouldThrow) throw new Error('drain failed on cut');
                }
            };

            hostPosts.length = 0;
            for await (const c of client.generate('a')) {
                if (c.tokenId === 0) break;
            }
            eq('Issue #11: genreturn suppresses premature gend from serve-host',
                hostPosts.some((m) => m.t === 'gend'), false);
            eq('Issue #11: serve-host posts returned only after finally settles lastFed',
                client.lastFed, 5);
            eq('Issue #11: engine is no longer generating when break resumes',
                hostGenerating, false);

            // Drain error during genreturn must be propagated, not swallowed.
            drainShouldThrow = true;
            let drainErr = null;
            try {
                for await (const c of client.generate('a')) {
                    if (c.tokenId === 0) break;
                }
            } catch (e) { drainErr = e; }
            ok('Issue #11: drain error during genreturn is rethrown to consumer',
                /drain failed on cut/.test(drainErr?.message ?? ''), drainErr?.message);

            Object.defineProperty(Engine.prototype, 'lastFed', origLastFedDesc);

            // Issue #41: serve-host sends O(1) text deltas (not O(N) cumulative strings)
            // over postMessage, and serve-client accumulates them back into chunk.text.
            Engine.prototype.generate = async function* () {
                const words = ['Alpha ', 'beta ', 'gamma ', 'delta ', 'epsilon'];
                let full = '';
                for (let i = 0; i < words.length; i++) {
                    full += words[i];
                    yield { text: full, delta: words[i], tokenId: i, trace: [] };
                }
            };
            hostPosts.length = 0;
            const gotChunks = [];
            for await (const c of client.generate('hi')) gotChunks.push(c);
            const tokMsgs = hostPosts.filter((m) => m.t === 'tok');
            eq('Issue #41: serve-host posts delta-only tok messages (no cumulative chunk)',
                tokMsgs.every((m) => typeof m.delta === 'string' && m.chunk === undefined), true);
            eq('Issue #41: IPC bytes stay O(N) (sum of deltas equals final reply length)',
                tokMsgs.reduce((s, m) => s + m.delta.length, 0), gotChunks.at(-1).text.length);
            eq('Issue #41: serve-client reassembles exact cumulative text from deltas',
                JSON.stringify(gotChunks.map((c) => c.text)),
                JSON.stringify(['Alpha ', 'Alpha beta ', 'Alpha beta gamma ', 'Alpha beta gamma delta ', 'Alpha beta gamma delta epsilon']));

            // Issue #47: connect() forwards notice, warnings, and chatTemplate from worker.
            const origConnect = Engine.prototype.connect;
            Engine.prototype.connect = async function () {
                return {
                    manifest: { model: 'org/demo', n_layer: 2 },
                    canPrompt: true,
                    notice: 'Loaded original repo',
                    warnings: ['unverified family'],
                    chatTemplate: '<|im_start|>',
                };
            };
            try {
                const conn = await client.connect({});
                eq('Issue #47: EngineClient.connect returns source notice', conn.notice, 'Loaded original repo');
                eq('Issue #47: EngineClient.connect returns source warnings', JSON.stringify(conn.warnings), JSON.stringify(['unverified family']));
                eq('Issue #47: EngineClient.connect returns source chatTemplate', conn.chatTemplate, '<|im_start|>');
            } finally {
                Engine.prototype.connect = origConnect;
            }
        } finally {
            Engine.prototype.generate = origGenerate;
            Engine.prototype.stop = origStop;
        }

        // Issue #53: Engine.drop() destroys its attached GPUDevice without triggering gpu-lost.
        {
            let destroyed = 0;
            let lostEvents = 0;
            let resolveLost;
            const fakeDev = {
                lost: new Promise((r) => { resolveLost = r; }),
                destroy() { destroyed++; resolveLost({ reason: 'destroyed', message: '' }); },
            };
            const fakeNet = { stop() {} };
            const e = Engine.forTest({
                net: fakeNet,
                device: fakeDev,
                onEvent: (t, d) => { if (t === 'status' && d.code === 'gpu-lost') lostEvents++; },
            });
            e.drop();
            await new Promise((r) => setTimeout(r, 10));
            eq('Issue #53: Engine.drop() destroys GPUDevice', destroyed, 1);
            eq('Issue #53: Engine.drop() does not emit spurious gpu-lost status', lostEvents, 0);
        }

        // Regression: a non-change event (e.g. progress or status:covered)
        // must never suppress or cancel a pending coalesced `change` event.
        {
            const prevNav = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
            Object.defineProperty(globalThis, 'navigator', {
                value: { gpu: { requestAdapter: () => new Promise(() => {}) } },
                configurable: true,
            });
            try {
                const seen = [];
                const c = new EngineClient({
                    wire: 'bc',
                    onEvent: (type) => seen.push({ type, covered: c.net?.coverage?.covered ?? null }),
                });
                await c.connect({ server: 'ws://stub' });
                const ws = lastWS;
                // Wait past CHANGE_MS so the next roster triggers an immediate change.
                await new Promise((r) => setTimeout(r, 130));
                seen.length = 0;
                const pushRoster = (peers) => {
                    const data = JSON.stringify({ type: 'roster', peers });
                    for (const fn of ws._ls.message ?? []) fn({ data });
                };
                // 1. Immediate change (3/4 covered).
                pushRoster([{ id: 1, lo: 0, hi: 3, have: 3, ready: true }]);
                await new Promise((r) => setTimeout(r, 10));
                // 2. Second change within CHANGE_MS (4/4 covered) -> coalesced.
                pushRoster([{ id: 1, lo: 0, hi: 4, have: 4, ready: true }]);
                // 3. Intervening non-change event (`progress` emitted by serve()) within CHANGE_MS.
                // requestAdapter hangs so serve() never reaches its `finally` change emit.
                const serveP = c.serve();
                serveP.catch(() => {});
                await new Promise((r) => setTimeout(r, 160));
                const changes = seen.filter((e) => e.type === 'change');
                const progress = seen.filter((e) => e.type === 'progress');
                ok('non-change event does not cancel pending coalesced change',
                    progress.length >= 1 && changes.length === 2 && changes[1].covered === 4,
                    JSON.stringify(seen));
                c.drop();
            } finally {
                if (prevNav) Object.defineProperty(globalThis, 'navigator', prevNav);
                else delete globalThis.navigator;
            }
        }

        // Ceilings forwarding, snapshot fields, and OPFS cacheUsage/clearCache bridge commands.
        {
            const { cmd } = stubWorker();
            const c = new EngineClient({ wire: 'bc' });
            const ceilings = { 'nvidia · ampere': { safeBytes: 8 * 2 ** 30, at: Date.now() } };
            await c.connect({});
            await c.serve({ ceilings });
            eq('serve() forwards persisted ceilings map to worker',
                cmd('serve').ceilings?.['nvidia · ampere']?.safeBytes, 8 * 2 ** 30);
            c.snap = { ...c.snap, ceilingBytes: 8 * 2 ** 30, gpuKey: 'nvidia · ampere' };
            eq('ceilingBytes mirrors in EngineClient snapshot', c.ceilingBytes, 8 * 2 ** 30);
            eq('gpuKey mirrors in EngineClient snapshot', c.gpuKey, 'nvidia · ampere');
            await c.cacheUsage();
            eq('cacheUsage() sends cacheUsage command', Boolean(cmd('cacheUsage')), true);
            await c.clearCache();
            eq('clearCache() sends clearCache command', Boolean(cmd('clearCache')), true);
        }

        client.drop();
    } finally {
        globalThis.WebSocket = prevWS;
        globalThis.fetch = prevFetch;
        globalThis.location = prevLoc;
    }
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
