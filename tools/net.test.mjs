// Node tests for the parts of the mesh that need no browser: the Mesh getters
// that decide where a message goes and who links to whom, and the signaling
// server's roster and placement. Everything below the datachannel is stubbed.
// The tests cover membership rules, not WebRTC.
//
// The assignment rule is tested in tools/split.test.mjs.
//
//   node tools/net.test.mjs

import { WebSocket as WS } from 'ws';
import { webcrypto, createHmac } from 'node:crypto';
// In a Node 18 module, WebCrypto is not a global as it is in a browser.
globalThis.crypto ??= webcrypto;
const { openRoom, newSecret } = await import('../web/room.js');
const { PROTOCOL } = await import('../web/split.js');
const { toF16, fromF16 } = await import('../web/f16.js');

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};
const eq = (name, got, want) => ok(name, JSON.stringify(got) === JSON.stringify(want),
    `got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);

// --- Mesh getters ---
//
// net.js reads `location` and `WebSocket` in the constructor (as defaults) and
// nothing else until a message arrives, so stubs are enough to reach the getters.

globalThis.location = { origin: 'http://localhost:8000' };
globalThis.WebSocket = class { addEventListener() {} send() {} close() {} readyState = 1; };

const { Mesh, hasTurn, relayOnlySdp, pack, unpack, fragment, reassemble, wireLimit,
        FRAG_HEAD, WIRE_DEFAULT, MAX_MESSAGE, MIN_FRAG_BODY, MAX_FRAGMENTS, bucket,
        SEND_HIGH_WATER, SEND_CEILING, quantQ8, dequantQ8, q8Bytes, PACE_MAX, PACE_POLL_MS }
    = await import('../web/net.js');
const { wireRowBytes } = await import('../web/split.js');

// --- Framing and fragmentation ---
//
// A T_MAX prefill chunk at hidden 2048 is 512 KiB, more than the 256 KiB a
// datachannel negotiates, so it must be fragmented and reassembled.

{
    const H = 2048, T_MAX = 64;
    const hidden = (t) => Float32Array.from({ length: t * H }, (_, i) => Math.sin(i) * 1e3);
    const job = { k: 'job', s: 'sess-1', from: 3, pos: 7, past: 0, n: T_MAX };

    // A full prefill chunk is larger than one datachannel message.
    const whole = pack(job, hidden(T_MAX));
    ok('a T_MAX chunk at hidden 2048 exceeds the datachannel limit',
        whole.byteLength > WIRE_DEFAULT, `${whole.byteLength} B`);

    // A decode token fits, and is sent unfragmented.
    const one = pack({ ...job, n: 1 }, hidden(1));
    eq('one decode token is a single fragment', fragment(one, WIRE_DEFAULT).length, 1);
    ok('and is passed through by identity, not copied',
        fragment(one, WIRE_DEFAULT)[0] === one);
    ok('an unfragmented buffer reassembles to itself',
        reassemble({}, one) === one);

    const parts = fragment(whole, WIRE_DEFAULT, 1);
    ok('a T_MAX chunk splits', parts.length > 1, `${parts.length} parts`);
    ok('and every part fits the wire',
        parts.every((b) => b.byteLength <= WIRE_DEFAULT),
        `max ${Math.max(...parts.map((b) => b.byteLength))} B`);
    ok('and each part carries the fragment prefix',
        parts.every((b) => b.byteLength > FRAG_HEAD));

    // Reassembly returns nothing until the last fragment arrives.
    const st = {};
    const got = parts.map((b) => reassemble(st, b));
    eq('reassembly is null until the final fragment',
        got.slice(0, -1).map((x) => x === null), got.slice(0, -1).map(() => true));
    ok('the final fragment completes the message', got.at(-1) instanceof ArrayBuffer);

    eq('and the reassembled message is byte-identical in length',
        got.at(-1).byteLength, whole.byteLength);
    const a = new Uint8Array(whole), b = new Uint8Array(got.at(-1));
    ok('and byte-identical in content', a.every((v, i) => v === b[i]));

    // An hc checkpoint's boundary rows are rowWidth wide (hidden times the
    // stream count). The framing is length-agnostic: a 4x row means more
    // fragments of the same shape, and the round trip stays byte-exact.
    {
        const RW = H * 4;
        const wide = pack(job, Float32Array.from({ length: T_MAX * RW },
            (_, i) => Math.cos(i) * 2e3));
        const wparts = fragment(wide, WIRE_DEFAULT, 9);
        ok('a 4x-wide chunk splits into about 4x the fragments',
            wparts.length >= 4 * (parts.length - 1) && wparts.length <= 4 * (parts.length + 1),
            `${wparts.length} vs ${parts.length}`);
        ok('every wide part fits the wire',
            wparts.every((b) => b.byteLength <= WIRE_DEFAULT));
        const wst = {};
        const back = wparts.map((b) => reassemble(wst, b)).at(-1);
        const wa = new Uint8Array(wide), wb = new Uint8Array(back);
        ok('and the wide message reassembles byte-identically',
            back.byteLength === wide.byteLength && wa.every((v, i) => v === wb[i]));
        ok('a T_MAX chunk of Flash-Next-wide rows stays under MAX_MESSAGE',
            4 + 300 + T_MAX * 2560 * 4 * 2 + T_MAX * 2560 * 2 < MAX_MESSAGE);
    }

    // The payload goes as half bits (f16.js): the next peer reads the sent
    // rows rounded to f16 once, bit for bit, in half the bytes.
    const src = hidden(T_MAX);
    const stRt = {};
    const rt = unpack(fragment(pack(job, src), WIRE_DEFAULT, 2)
        .map((f) => reassemble(stRt, f)).at(-1));
    eq('the header survives the round trip', rt.header, job);
    eq('the payload survives it too, in full', rt.payload.length, src.length);
    const sent = fromF16(toF16(src)), got16 = fromF16(rt.payload);
    ok('with every value its f16 rounding',
        sent.every((v, i) => Object.is(v, got16[i])));
    ok('and each within half an f16 step of the f32 sent',
        src.every((v, i) => Math.abs(got16[i] - v) <= Math.abs(v) * 2 ** -11 + 2 ** -25));
    eq('in two bytes a value', pack(job, src).byteLength - pack(job).byteLength, src.length * 2);
    eq('and rows already in half bits pass through unchanged',
        [...unpack(pack(job, rt.payload)).payload], [...rt.payload]);

    // A side payload (DeepSeek V4.1's upstream owner rows and candidate
    // masks) rides after the rows, 4-byte aligned, through fragmentation.
    {
        const odd = Float32Array.from({ length: 3 }, (_, i) => i + 0.5);   // 6 B: pads to 8
        const sideIn = Uint8Array.from({ length: 4099 }, (_, i) => (i * 7) % 251);
        const meta = { owners: [{ o: 5, j0: 2, n: 1 }], keepWords: 1 };
        const st = {};
        const r = unpack(fragment(pack({ ...job, side: meta }, odd, sideIn), FRAG_HEAD + 1024, 4)
            .map((f) => reassemble(st, f)).at(-1));
        eq('a side payload keeps its meta and gains its lengths',
            r.header.side, { ...meta, pBytes: 6, sBytes: 4099 });
        eq('and the rows before it are untouched', [...fromF16(r.payload)], [...odd]);
        ok('and its bytes come back exactly',
            r.side?.byteLength === sideIn.length && r.side.every((v, i) => v === sideIn[i]));
        const bare = unpack(pack(r.header, r.payload));
        eq('re-packed without its bytes, it promises none', [bare.side, bare.header.side], [null, meta]);
        eq('and its rows still read whole', bare.payload.length, 3);
    }

    // Pipelined speculation (PROTOCOL 7, route.js pipeStep): a frame carries
    // its epoch, the settled watermark, its id to the head and the lazy
    // drafting hints, with its row and side payload, through fragmentation;
    // a fenced frame goes on with no payload at all.
    {
        ok('the protocol is version 7 or later (epoch / cpos / fenced on the wire)', PROTOCOL >= 7);
        const frame = { k: 'job', s: 'p-1', key: 'k', from: 3, pos: 4, past: 41, n: 1, ids: [17],
                        epoch: 7 * 2 ** 20 + 3, cpos: 39, auto: true, dnxt: 23, dprev: true,
                        loop: { id: 7, spec: true, pipe: { floor: 1 } } };
        const row = Float32Array.from({ length: 5 }, (_, i) => i - 2);
        const sideIn = Uint8Array.from({ length: 300 }, (_, i) => i & 0xff);
        const st = {};
        const r = unpack(fragment(pack({ ...frame, side: { owners: [], keepWords: 0 } }, row, sideIn),
                                  FRAG_HEAD + 64, 9).map((f) => reassemble(st, f)).at(-1));
        eq('a frame\'s epoch, cpos, ids and hints survive fragmentation',
            [r.header.epoch, r.header.cpos, r.header.ids, r.header.dnxt, r.header.dprev, r.header.loop.pipe],
            [frame.epoch, 39, [17], 23, true, { floor: 1 }]);
        eq('with its row and side payload', [r.payload.length, r.side?.byteLength], [5, 300]);
        const fenced = unpack(pack({ ...frame, fenced: true }));
        eq('a fenced frame travels header-only', [fenced.header.fenced, fenced.payload, fenced.side],
            [true, null, null]);
    }

    // q8 rows (PROTOCOL 8, `wire: 'q8'`, DeepSeek V4.1): per row, an f16
    // scale per 32 values and one int8 per value; pack stamps `q8: W`.
    {
        ok('the protocol is version 8 or later (q8 rows, u16 top-k)', PROTOCOL >= 8);
        ok('the protocol is version 9 or later (symmetric offer fallback and glare)', PROTOCOL >= 9);
        const W = 20504, n = 3;   // the release's boundary row: 4 x 5120 + 24
        eq('bytes per row: f16 41008, q8 21786 at the release\'s width',
            [wireRowBytes(W), wireRowBytes(W, 'q8')], [41008, 21786]);
        const rows = Float32Array.from({ length: n * W }, (_, i) => Math.sin(i * 0.37) * (i % 97 === 0 ? 300 : 2));
        const bits = toF16(rows);
        const job = { k: 'job', s: 'q-1', key: 'k', from: 3, pos: 22, past: 64, n, wire: 'q8',
                      side: { owners: [], keepWords: 0, topk: 0 } };
        const sideIn = Uint8Array.from({ length: 1234 }, (_, i) => (i * 7) & 0xff);
        const buf = pack(job, bits, sideIn);
        const st = {};
        const r = unpack(fragment(buf, FRAG_HEAD + 4096, 4).map((f) => reassemble(st, f)).at(-1));
        eq('pack stamps the row width and frames q8Bytes', [r.header.q8, r.header.side.pBytes], [W, q8Bytes(n, W)]);
        ok('about half of the f16 message', buf.byteLength < pack({ ...job, wire: undefined }, bits, sideIn).byteLength * 0.54,
            `${buf.byteLength}`);
        ok('rows come back as f32', r.payload instanceof Float32Array && r.payload.length === n * W);
        eq('and the side after them exactly', [...r.side], [...sideIn]);
        const x = fromF16(bits);
        let worst = 0;
        for (let row = 0; row < n; row++) {
            for (let b = row * W; b < (row + 1) * W; b += 32) {
                const end = Math.min(b + 32, (row + 1) * W), blk = x.subarray(b, end);
                const amax = blk.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
                for (let i = 0; i < blk.length; i++) {
                    worst = Math.max(worst, Math.abs(r.payload[b + i] - blk[i]) / (amax || 1));
                }
            }
        }
        ok('every value within half a step of its block\'s scale (amax / 254, plus the scale\'s rounding)',
            worst <= 0.5 / 127 * 1.002, `${worst}`);
        const again = unpack(pack({ ...r.header, pos: 30 }, r.payload, sideIn));
        ok('rows that arrived as q8 re-pack to the same bytes (a relay re-packing its header)',
            again.payload.every((v, i) => v === r.payload[i]));
        const requant = dequantQ8(quantQ8(r.payload, n, W), n, W);
        ok('and q8 of dequantized rows is the same rows: quantizing twice changes nothing',
            requant.every((v, i) => v === r.payload[i]));
        // A replay re-chunks the boundary log's f16 rows: q8 is per row, so
        // any chunking frames the same bytes for the same row.
        const one = unpack(pack({ ...job, n: 1, past: 65 }, bits.subarray(W, 2 * W)));
        ok('a row framed alone (a replay chunk) equals the same row framed with others',
            one.payload.every((v, i) => v === r.payload[W + i]));
        const plain = unpack(pack({ ...r.header, wire: undefined }, bits));
        eq('re-packed as f16, the stamp goes', [plain.header.q8, plain.payload instanceof Uint16Array], [undefined, true]);
        const zero = unpack(pack({ ...job, n: 1 }, new Float32Array(W)));
        ok('an all-zero row stays zero', zero.payload.every((v) => v === 0));
        const notJob = unpack(pack({ k: 'tok', wire: 'q8', n: 1 }, bits.subarray(0, W)));
        eq('only a job\'s rows are q8', notJob.header.q8, undefined);
        let threw = null;
        try { unpack(pack({ ...job, n: 1 }, bits.subarray(0, W)).slice(0, -8)); } catch (e) { threw = e.message; }
        ok('truncated q8 rows are refused', /q8|truncated/.test(threw ?? ''), threw);
    }

    // A tiny limit: many fragments, with a short last one.
    const tiny = fragment(whole, FRAG_HEAD + 4096, 3);
    ok('a small limit splits further', tiny.length > parts.length);
    const st2 = {};
    const back = tiny.map((f) => reassemble(st2, f)).at(-1);
    ok('and still reassembles exactly',
        new Uint8Array(back).every((v, i) => v === a[i]) && back.byteLength === whole.byteLength);

    // Cannot happen with ordered delivery, and must throw if it does.
    let threw = false;
    try { reassemble({}, tiny[1]); } catch { threw = true; }
    ok('a fragment arriving out of order throws rather than corrupting', threw);

    // A channel that enforces its negotiated limit as Chrome does, by throwing
    // synchronously, with a full T_MAX prefill chunk sent through it.
    {
        const chrome = { sent: [], send(b) {
            if (b.byteLength > WIRE_DEFAULT) {
                throw new Error("Failed to execute 'send' on 'RTCDataChannel': " +
                    'Trying to send message larger than max-message-size');
            }
            this.sent.push(b);
        } };

        let threw = false;
        try { chrome.send(whole); } catch { threw = true; }
        ok('sending a T_MAX chunk unsplit is what threw in the browser', threw);

        threw = false;
        try { for (const f of fragment(whole, WIRE_DEFAULT, 7)) chrome.send(f); }
        catch { threw = true; }
        ok('sending it fragmented does not', !threw);

        const st3 = {};
        const back = chrome.sent.map((f) => reassemble(st3, f)).filter(Boolean);
        eq('and the far end sees exactly one message', back.length, 1);
        const { header, payload } = unpack(back[0]);
        eq('carrying the job it started as', header.n, T_MAX);
        eq('with the whole residual stream', payload.length, T_MAX * H);
    }

    eq('wireLimit falls back when sctp says nothing', wireLimit(undefined), WIRE_DEFAULT);
    eq('wireLimit falls back on a nonsense value',
        wireLimit({ sctp: { maxMessageSize: 0 } }), WIRE_DEFAULT);
    eq('wireLimit takes a smaller negotiated limit',
        wireLimit({ sctp: { maxMessageSize: 65536 } }), 65536);
    eq('wireLimit never believes a larger one',
        wireLimit({ sctp: { maxMessageSize: 2 ** 30 } }), WIRE_DEFAULT);
}


// 30 blocks is 32 positions: the embedding at 0, blocks 0–29 at 1–30, the head
// at 31. Peers are placed on that line, so a covering chain must reach 32. A
// peer stopping at 30 leaves the head unheld, and nothing can sample.
const L = 30;
const N = 32;
const P = (id, lo, hi, ready = true) => ({ id, lo, hi, ready });
const client = (id, ready = false) => ({ id, lo: null, hi: null, ready });

// `me` is this tab's own roster entry. `links` are the ids it has an open
// channel to, and `gathering` the ones still doing ICE.
function mesh(me, peers, { links = [], gathering = [] } = {}) {
    const m = new Mesh({});
    // This Mesh is never welcomed, so stop it. Otherwise it would keep
    // reconnecting (READY_TIMEOUT_MS) through any WebSocket stub a later
    // section installs.
    m.stop();
    Object.assign(m, {
        id: me.id, blocks: L, positions: N, minBlocks: 10,
        range: me.lo == null ? null : [me.lo, me.hi],
        peers: [me, ...peers.filter((p) => p.id !== me.id)],
    });
    for (const id of links) m.links.set(id, { pc: {}, ch: { readyState: 'open' } });
    for (const id of gathering) m.links.set(id, { pc: {}, ch: { readyState: 'connecting' } });
    return m;
}

// A chain that covers the line end to end, used throughout. The last peer
// holds two more positions than the others, because it includes the head.
const thirds = [P(0, 0, 10), P(1, 10, 20), P(2, 20, 32)];

console.log('\nMesh.next(x): ready holders of a position, lowest id first');
{
    eq('a cursor at 0 goes to the holder of the embedding',
        mesh(P(2, 20, 32), thirds).next(0), [0]);
    eq('a cursor at 10 goes to the holder of position 10',
        mesh(P(0, 0, 10), thirds).next(10), [1]);
    eq('skips a holder that is still loading',
        mesh(P(0, 0, 10), [P(1, 10, 20, false), P(4, 10, 20)]).next(10), [4]);
    // The list includes me if I hold the position. route() checks whether it
    // can run a job before asking who else could, so this list is only used by
    // a peer that has declined the work.
    eq('overlapping holders are all candidates, sorted',
        mesh(P(9, 0, 10), [P(3, 5, 20), P(1, 8, 25)]).next(9), [1, 3, 9]);
    eq('nobody holds a position past the line', mesh(P(0, 0, 10), thirds).next(32), []);
    eq('the head is a position like any other', mesh(P(0, 0, 10), thirds).next(31), [2]);
    eq('a peer holding nothing is never a candidate',
        mesh(P(0, 0, 32), [client(7, true)]).next(0), [0]);
}

console.log('\nMesh: a peer serves what it has, not what it claimed');
{
    // `have` is how far a download has got. A peer claiming [10,20) that has
    // loaded four positions is a four-position peer to everyone else. No extra
    // message is needed: every browser computes it from the same roster.
    const partial = (id, lo, hi, have) => ({ id, lo, hi, have, ready: true });
    const chain = [P(0, 0, 10), partial(1, 10, 20, 14), P(2, 20, 32)];

    eq('a job goes to the holder of a position it has actually filled',
        mesh(P(0, 0, 10), chain).next(13), [1]);
    eq('and not to one whose claim covers it but whose download has not',
        mesh(P(0, 0, 10), chain).next(14), []);
    ok('a half-filled chain does not cover the model',
        mesh(P(0, 0, 10), chain).staffed === false);

    const full = [P(0, 0, 10), partial(1, 10, 20, 20), P(2, 20, 32)];
    ok('and covers it once the range is filled', mesh(P(0, 0, 10), full).staffed);

    const cov = mesh(P(0, 0, 10), chain).coverage;
    eq('coverage counts positions, not peers', [cov.covered, cov.total], [26, 32]);
    eq('and names the holes', cov.holes, [[14, 20]]);
    eq('r is 0 while one exists', cov.r, 0);

    // An entry with no `have` holds its whole claim (a peer that loaded its
    // range in one step).
    eq('an entry without a have is its claim', mesh(P(0, 0, 10), thirds).coverage.covered, 32);
}

console.log('\nMesh.exits / reach: every position a peer can hand off at');
{
    // A peer holding [10,20) can hand off at any position in (10,20]: at the
    // end of its holding, at the end of its claim once full, or earlier when
    // nobody covers the next position. The map is keyed by position, and an
    // empty entry is a position it must not stop at.
    const m = mesh(P(0, 10, 20), [P(0, 10, 20), P(1, 14, 24), P(2, 18, 32)]);
    const e = m.exits(10, 20);
    eq('a position only its own holder covers has no taker', e.get(12), [0]);
    eq('one an overlapping peer covers names them', e.get(14), [0, 1]);
    eq('and both, where two overlap', e.get(18), [0, 1, 2]);
    eq('the map runs from lo+1 to hi', [...e.keys()].at(0), 11);
    eq('and stops at hi', [...e.keys()].at(-1), 20);
    eq('a position nobody holds is empty, not missing: that is the hole plan() walks back from',
        mesh(P(0, 0, 10), [P(0, 0, 10), P(2, 12, 32)]).exits(0, 10).get(10), []);

    // Which of two holders runs furthest. hops() prefers it, since it can save
    // several hops.
    eq('reach is how far a candidate carries the cursor', m.reach(1, 14), 10);
    eq('a peer that reaches further wins', m.reach(2, 14) > m.reach(1, 14), true);
    eq('and a partial holding reaches only as far as it has filled',
        mesh(P(0, 0, 10), [P(1, 10, 20, true)].map((p) => ({ ...p, have: 14 }))).reach(1, 10), 4);
}

console.log('\nMesh.wants: the link set spans the claim, and only grows');
{
    // The forward links span the whole claim. Peer 2 below holds 16–19 and
    // ends where peer 1 ends, so neither `holders(1.hi)` nor `holders(2.hi)`
    // includes the other. Peer 1 still hands off at 16 while it is loading,
    // and whenever nobody covers 20.
    const roster = [P(0, 0, 10), P(1, 10, 20), P(2, 16, 20), P(3, 20, 32)];
    const w = mesh(P(1, 10, 20), roster).wants;
    eq('a peer links to the holders of every position it could exit at, not just hi',
        w, [0, 2, 3]);

    // Peer 1 is halfway through its claim here. The set is the same: links
    // follow the claim, which does not change, so a hand-off boundary moving
    // from 16 to 20 as blocks load never prunes the link under a session
    // pinned at 16.
    const half = mesh({ ...P(1, 10, 20), have: 16 }, roster).wants;
    eq('and a peer half way through its claim already holds them all', half, [0, 2, 3]);

    // The hub rule also applies: everyone links to the entry point.
    eq('a client links to the entry point and nothing else',
        mesh(client(9), roster).wants, [0]);
}

console.log('\nMesh.staffed / redundancy: coverage is runnability');
{
    ok('a chain reaching the head covers the model', mesh(P(0, 0, 10), thirds).staffed);
    ok('the same chain stopping one short of the head does not',
        mesh(P(0, 0, 10), [P(0, 0, 10), P(1, 10, 20), P(2, 20, 31)]).staffed === false);
    eq('at r = 1', mesh(P(0, 0, 10), thirds).redundancy, 1);

    ok('a gap is not staffed',
        mesh(P(0, 0, 10), [P(0, 0, 10), P(2, 20, 32)]).staffed === false);
    eq('and r = 0', mesh(P(0, 0, 10), [P(0, 0, 10), P(2, 20, 32)]).redundancy, 0);

    ok('a holder still downloading does not staff its positions',
        mesh(P(0, 0, 10), [P(0, 0, 10), P(1, 10, 20, false), P(2, 20, 32)]).staffed === false);

    ok('one peer holding the whole model is staffed on its own',
        mesh(P(5, 0, 32), []).staffed);

    eq('doubled-up peers raise r rather than coverage',
        mesh(P(0, 0, 10), [...thirds, P(3, 0, 10), P(4, 10, 20), P(5, 20, 32)]).redundancy, 2);

    ok('clients must not disguise a missing stretch',
        mesh(P(0, 0, 10), [P(0, 0, 10), P(1, 10, 20), client(9, true)]).staffed === false);
}

console.log('\nMesh.wants: forward edges plus the entry hub, symmetrically closed');
{
    // Rule 1: a holder links to whoever can pick up its cursor. Rule 2:
    // everyone links to the holders of position 0.
    eq('a middle peer wants its successor and the entry point',
        mesh(P(1, 10, 20), thirds).wants, [0, 2]);
    eq('the entry point wants its own successor, and everyone who wants it',
        mesh(P(0, 0, 10), thirds).wants, [1, 2]);
    // A terminal peer has no forward links, only rule 2, which is why an
    // answer takes at most two hops. Peer 1 appears through the symmetric
    // closure: 1's cursor is handed to 2.
    eq('a terminal peer wants the entry point, and is wanted by its predecessor',
        mesh(P(2, 20, 32), thirds).wants, [0, 1]);

    // A tab holding nothing must still be linked, or the answer to its own
    // prompt could not reach it.
    eq('a client wants the entry point', mesh(client(9), thirds).wants, [0]);
    ok('and the entry point wants it back: the closure, not a special case',
        mesh(P(0, 0, 10), [...thirds, client(9)]).wants.includes(9));
    ok('while a peer in the middle does not owe a client anything',
        mesh(P(1, 10, 20), [...thirds, client(9)]).wants.includes(9) === false);

    // Two peers splitting the model each want a link to the other, so the
    // offerer is chosen by id.
    const pair = [P(0, 0, 16), P(1, 16, 32)];
    eq('two peers splitting the model each want the other, exactly once',
        [mesh(pair[0], pair).wants, mesh(pair[1], pair).wants], [[1], [0]]);

    eq('a peer holding the whole model wants nobody', mesh(P(5, 0, 32), []).wants, []);

    // A peer can hold the embedding and no blocks, and is linked like any
    // other peer.
    const embedOnly = [P(0, 0, 1), P(1, 1, 32)];
    eq('an embedding-only peer wants its successor, and is the hub for everyone',
        [mesh(embedOnly[0], embedOnly).wants, mesh(embedOnly[1], embedOnly).wants],
        [[1], [0]]);
    ok('and it covers the line with one other peer', mesh(embedOnly[0], embedOnly).staffed);

    // Readiness does not filter links: a peer needs an open channel before it
    // can announce anything.
    eq('a holder still downloading is still owed a link',
        mesh(P(0, 0, 10), [P(0, 0, 10), P(1, 10, 20, false)]).wants, [1]);
}

console.log('\nMesh.entry / hub: where jobs go in and answers come back');
{
    eq('entry is the ready holders of the embedding', mesh(P(2, 20, 32), thirds).entry, [0]);
    eq('hub is the first holder of the embedding I can actually reach',
        mesh(P(2, 20, 32), thirds, { links: [0] }).hub, 0);
    eq('a hub still gathering ICE is not a hub',
        mesh(P(2, 20, 32), thirds, { gathering: [0] }).hub, null);
    eq('an unready holder of the embedding can still relay an answer',
        mesh(P(2, 20, 32), [P(0, 0, 10, false), P(1, 10, 20), P(2, 20, 32)],
            { links: [0] }).hub, 0);
}

console.log('\nMesh.reachable: an answer can find its way home');
{
    ok('a middle peer is reached through the entry point it links to',
        mesh(P(1, 10, 20), thirds, { links: [0] }).reachable);
    ok('with no link to the entry point, nothing can answer me',
        mesh(P(1, 10, 20), thirds).reachable === false);
    ok('a client is reached the same way',
        mesh(client(9), thirds, { links: [0] }).reachable);

    // For the entry point, the answer arrives from the peer that sampled it,
    // the holder of the head.
    ok('the entry point is reached from the holder of the head',
        mesh(P(0, 0, 10), thirds, { links: [2] }).reachable);
    ok('the entry point with no link from the head is not reachable',
        mesh(P(0, 0, 10), thirds, { links: [1] }).reachable === false);
    ok('a peer holding the whole model answers itself', mesh(P(5, 0, 32), []).reachable);
    ok('nobody holds the embedding at all',
        mesh(client(9), [P(1, 10, 32)]).reachable === false);
}

console.log('\nMesh.connected: covered, a way in, a way home, and my own hand-off open');
{
    ok('a middle peer with both links up', mesh(P(1, 10, 20), thirds, { links: [0, 2] }).connected);
    ok('my hand-off is not open yet',
        mesh(P(1, 10, 20), thirds, { links: [0] }).connected === false);
    ok('nothing can answer me',
        mesh(P(1, 10, 20), thirds, { links: [2] }).connected === false);
    ok('a stretch of the model is still loading',
        mesh(P(1, 10, 20), [P(0, 0, 10, false), P(1, 10, 20), P(2, 20, 32)],
            { links: [0, 2] }).connected === false);
    ok('a client only needs the entry point',
        mesh(client(9), thirds, { links: [0] }).connected);
    ok('a client with no link to the entry point cannot send',
        mesh(client(9), thirds).connected === false);
    ok('one peer holding the whole model needs no links at all',
        mesh(P(5, 0, 32), []).connected);

    // The hand-off can be at any position in `(lo, have]`, not only `hi`. Peer
    // 1 below has no link to the holder of 20 but has one to a peer holding
    // 16–19. A job it runs is handed over at 19, so `connected` is true.
    ok('a hand-off short of my own end still counts',
        mesh(P(1, 10, 20), [P(0, 0, 10), P(1, 10, 20), P(2, 16, 20), P(3, 20, 32)],
            { links: [0, 2] }).connected);
    ok('but no reachable exit at all does not',
        mesh(P(1, 10, 20), [P(0, 0, 10), P(1, 10, 20), P(2, 16, 20), P(3, 20, 32)],
            { links: [0] }).connected === false);

    // A peer that holds blocks but is not ready runs no jobs, so its hand-off
    // is not checked. It can still prompt the mesh like any client.
    ok('an unready holder can still prompt through the entry point',
        mesh(P(3, 10, 20, false), [...thirds, P(3, 10, 20, false)], { links: [0] }).connected);
}

console.log('\nMesh.linked: an open channel, not merely a pending connection');
{
    const m = mesh(P(0, 0, 10), thirds, { links: [1], gathering: [2] });
    ok('open link', m.linked(1));
    ok('a gathering link is not linked', m.linked(2) === false);
    ok('unknown peer', m.linked(99) === false);

    ok('an open link is alive', m.alive(1));
    ok('a gathering link is not alive', m.alive(2) === false);
    ok('an unknown peer is not alive', m.alive(99) === false);

    m.links.set(3, { pc: {}, ch: { readyState: 'open' }, dead: true });
    eq('a link already marked dead is open but not alive', [m.linked(3), m.alive(3)], [true, false]);
}

console.log('\nMesh.transports: what ICE settled on, per link');
{
    const m = mesh(P(0, 0, 10), thirds, { links: [1], gathering: [2] });
    // #readTransport() fills this in when a channel opens; a link that never
    // opened has none.
    m.links.get(1).transport = { local: 'host', remote: 'host', protocol: 'udp', relayed: false };
    const by = Object.fromEntries(m.transports.map((t) => [t.id, t]));
    ok('one entry per link, keyed by peer id',
        JSON.stringify(Object.keys(by).map(Number).sort()) === '[1,2]',
        JSON.stringify(m.transports));
    ok('an open link reports what it negotiated',
        by[1].open === true && by[1].local === 'host' && by[1].relayed === false);
    // Null, not absent: a caller distinguishing "direct" from "not read yet"
    // must not have to test for a missing key.
    ok('a link that has not opened reports nulls, with the same keys',
        by[2].open === false && by[2].local === null && by[2].remote === null
            && by[2].protocol === null && by[2].relayed === null,
        JSON.stringify(by[2]));
    ok('a relayed link says so', (() => {
        m.links.get(1).transport = { local: 'relay', remote: 'host', protocol: 'udp', relayed: true };
        return m.transports.find((t) => t.id === 1).relayed === true;
    })());
}

console.log('\nMesh.send: a backed-up link takes no more work, and still carries the news');
{
    // What one hop sends the next: a job with its residual stream, and
    // header-only messages.
    const job = [{ k: 'job', s: 'a', pos: 10, past: 0, n: 64 }, new Float32Array(64 * 64)];
    const err = [{ k: 'err', s: 'a', to: 0, from: 1, msg: 'refused', busy: true }];
    const at = (queued) => {
        const m = mesh(P(0, 0, 10), thirds, { links: [1] });
        const sent = [];
        m.links.set(1, { pc: {}, ch: { readyState: 'open', bufferedAmount: queued,
                                         send: (part) => sent.push(part) } });
        return { m, sent };
    };

    let t = at(0);
    eq('an idle link takes a job', [t.m.send(1, ...job), t.sent.length > 0], [true, true]);
    eq('and is not backed up', t.m.backedUp(1), false);

    t = at(SEND_HIGH_WATER + 1);
    eq('past the mark a job is refused, and nothing is queued', [t.m.send(1, ...job), t.sent.length], [false, 0]);
    eq('the link says it is backed up, not down', [t.m.backedUp(1), t.m.linked(1)], [true, true]);
    eq('a header on its own still goes', [t.m.send(1, ...err), t.sent.length], [true, 1]);
    eq('and so does one being forwarded as bytes', t.m.send(1, pack(...err)), true);
    eq('a job being forwarded as bytes does not', t.m.send(1, pack(...job)), false);

    t = at(SEND_CEILING + 1);
    eq('past the ceiling nothing goes', [t.m.send(1, ...err), t.sent.length], [false, 0]);

    eq('a link that is not there is not backed up', mesh(P(0, 0, 10), thirds).backedUp(1), false);
    eq('nor one still opening', mesh(P(0, 0, 10), thirds, { gathering: [1] }).backedUp(1), false);
}

console.log('\nMesh.ready: retries a failed or hung first connect, never gives up on it');
{
    // A WebSocket stub that records listeners, so a test can fire
    // 'error'/'close'/'message' directly. Installed for this section only.
    // Mesh reads the global `WebSocket` at construction time, so reassigning
    // it here does not affect earlier sections.
    class FakeWS {
        static made = 0;
        // readyState 1 = OPEN. Mesh does not send in any other state: a real
        // WebSocket throws once it is CLOSING or CLOSED.
        constructor(url) { this.url = url; this.listeners = {}; this.sent = []; this.readyState = 1; FakeWS.made++; }
        addEventListener(type, fn) { (this.listeners[type] ??= []).push(fn); }
        send(m) { this.sent.push(JSON.parse(m)); }
        close() { this.readyState = 3; }
        emit(type, ev = {}) { for (const fn of this.listeners[type] ?? []) fn(ev); }
    }
    globalThis.WebSocket = FakeWS;

    const welcome = { type: 'welcome', id: 1, blocks: 30, minBlocks: 10, peers: [] };

    {
        const m = new Mesh({});
        m.ws.emit('message', { data: JSON.stringify(welcome) });
        ok('resolves on welcome', await m.ready.then(() => true, () => false));
        eq('and carries the model depth the server is splitting', m.blocks, 30);
        eq('a peer holds nothing until it is placed', m.range, null);
    }
    {
        // Outside a page: the server and the WebSocket are passed in.
        class OtherWS extends FakeWS {}
        const m = new Mesh({ server: 'https://example.test', WebSocket: OtherWS });
        ok('an injected WebSocket is used', m.ws instanceof OtherWS);
        eq('on the given server', m.ws.url, 'wss://example.test/ws');
        m.ws.emit('message', { data: JSON.stringify({ ...welcome, weightsUrl: '/weights/tiny' }) });
        await m.ready;
        eq('a relative weights URL is on that server', m.weightsUrl, 'https://example.test/weights/tiny');
        m.stop();
    }
    // Whether a promise has settled, checked without waiting for it.
    const settled = async (p) => {
        let s = 'pending';
        p.then(() => { s = 'resolved'; }, () => { s = 'rejected'; });
        await new Promise((r) => setTimeout(r, 0));
        return s;
    };
    const later = (ms) => new Promise((r) => setTimeout(r, ms));

    // A first socket that fails must be retried and `ready` must stay pending.
    // If `ready` rejected, the page would report "cannot reach the mesh" while
    // the Mesh reconnected and joined as a peer nothing could prompt from.
    for (const [what, fail, why] of [
        ['a WebSocket error', (ws) => ws.emit('error'), /could not open a connection/],
        ['a close before the welcome', (ws) => ws.emit('close', { code: 1006 }), /closed \(code 1006\)/],
    ]) {
        const m = new Mesh({});
        const first = m.ws;
        fail(first);
        eq(`${what} does not reject ready`, await settled(m.ready), 'pending');
        ok('it says why, and that it is retrying', why.test(m.trouble ?? '') && /retrying/.test(m.trouble),
            `${m.trouble}`);
        ok('and is offline meanwhile', m.online === false);
        await later(1200);
        ok('a new socket is opened on its own', m.ws !== first);
        m.ws.emit('message', { data: JSON.stringify(welcome) });
        eq('whose welcome resolves ready', await settled(m.ready), 'resolved');
        eq('and clears the trouble', m.trouble, null);
        m.stop();
    }
    {
        // A socket that neither opens nor fails. Only the timer moves it on.
        const before = FakeWS.made;
        const m = new Mesh({ readyTimeout: 300 });
        const first = m.ws;
        await later(350);
        ok('a socket with no welcome by readyTimeout is given up on',
            /no response from the signaling server/.test(m.trouble ?? ''), `${m.trouble}`);
        eq('without rejecting ready', await settled(m.ready), 'pending');
        // Its close event arrives after it was dropped and must not open a
        // second replacement, which would join as an extra peer.
        first.emit('close', { code: 1006 });
        await later(1100);
        eq('and exactly one replacement is opened', FakeWS.made - before, 2);
        m.ws.emit('message', { data: JSON.stringify(welcome) });
        eq('which can still join', await settled(m.ready), 'resolved');
        m.stop();
    }
    {
        // Resolve, then close: a later disconnect must leave `ready` resolved.
        const m = new Mesh({});
        m.ws.emit('message', { data: JSON.stringify(welcome) });
        m.ws.emit('close', { code: 1006 });
        ok('a later close does not retroactively reject',
            await m.ready.then(() => true, () => false));
        m.stop();
    }

    console.log('\nMesh: the signalling socket dropping, and coming back');
    {
        const m = new Mesh({});
        m.ws.emit('message', { data: JSON.stringify(welcome) });
        await m.ready;
        ok('online once welcomed', m.online === true);

        // A server ping is answered. The traffic stops a proxy closing the
        // connection as idle, which Cloudflare does after about 100s.
        m.ws.emit('message', { data: JSON.stringify({ type: 'ping' }) });
        eq('a ping is answered with a pong', m.ws.sent.at(-1), { type: 'pong' });

        // Claim a range, so there is something to reclaim after the reconnect.
        const p = m.claim(9);
        m.ws.emit('message', { data: JSON.stringify({ type: 'assign', lo: 0, hi: 9 }) });
        await p;
        m.announceReady();

        const first = m.ws;
        first.readyState = 3;
        m.ws.emit('close', { code: 1006 });
        ok('a drop is visible rather than silent', m.online === false);
        ok('but the roster is kept: datachannels are unaffected by it',
            Array.isArray(m.peers));
        eq('and nothing is sent down the dead socket',
            first.sent.filter((x) => x.type === 'capacity').length, 1);

        // After the reconnect the server sees a new id with no range, but this
        // tab still has its blocks in VRAM.
        await new Promise((r) => setTimeout(r, 1200));
        ok('it reconnects on its own', m.ws !== first);
        m.ws.emit('message', { data: JSON.stringify({ ...welcome, id: 7 }) });
        const reclaim = m.ws.sent.find((x) => x.type === 'capacity');
        eq('and reclaims the blocks it already holds', reclaim,
            { type: 'capacity', cap: 9, lo: 0, hi: 9 });
        ok('does not re-announce readiness before assign confirms the reclaim',
            !m.ws.sent.some((x) => x.type === 'ready'));
        m.ws.emit('message', { data: JSON.stringify({ type: 'assign', lo: 0, hi: 9 }) });
        ok('re-announcing readiness once assign confirms it',
            m.ws.sent.some((x) => x.type === 'ready'));
        ok('online again', m.online === true);
        m.stop();
    }

    console.log('\nMesh: a reconnect to a server running another model');
    {
        // The weights in this tab's VRAM belong to the first welcome's
        // checkpoint. Reclaiming them under another one would serve another
        // model's layers to everyone downstream.
        const m = new Mesh({ server: 'https://example.test' });
        m.ws.emit('message', { data: JSON.stringify({ ...welcome, weightsUrl: '/weights/a' }) });
        await m.ready;
        const p = m.claim(9);
        m.ws.emit('message', { data: JSON.stringify({ type: 'assign', lo: 0, hi: 9 }) });
        await p;
        m.announceReady();

        const first = m.ws;
        first.readyState = 3;
        first.emit('close', { code: 1006 });
        await later(1200);
        ok('it reconnects', m.ws !== first);
        m.ws.emit('message', { data: JSON.stringify({ ...welcome, id: 7, weightsUrl: '/weights/b' }) });
        ok('a welcome with other weights stops the tab', /model changed/.test(m.refused ?? ''), `${m.refused}`);
        eq('without reclaiming its blocks', m.ws.sent.filter((x) => x.type === 'capacity').length, 0);
        eq('and keeps the weights it loaded', m.weightsUrl, 'https://example.test/weights/a');
        m.stop();
    }
    {
        // The same weights after a reconnect: reclaimed as before.
        const m = new Mesh({ server: 'https://example.test' });
        m.ws.emit('message', { data: JSON.stringify({ ...welcome, weightsUrl: '/weights/a' }) });
        await m.ready;
        const p = m.claim(9);
        m.ws.emit('message', { data: JSON.stringify({ type: 'assign', lo: 0, hi: 9 }) });
        await p;
        const first = m.ws;
        first.readyState = 3;
        first.emit('close', { code: 1006 });
        await later(1200);
        m.ws.emit('message', { data: JSON.stringify({ ...welcome, id: 8, weightsUrl: '/weights/a' }) });
        ok('the same weights are reclaimed', !m.refused
            && m.ws.sent.some((x) => x.type === 'capacity' && x.lo === 0 && x.hi === 9));
        m.stop();
    }
    {
        // A first connect that failed has loaded nothing, so its first
        // welcome is not compared with anything.
        const m = new Mesh({});
        m.ws.emit('close', { code: 1006 });
        await later(1200);
        m.ws.emit('message', { data: JSON.stringify({ ...welcome, weightsUrl: '/weights/a' }) });
        ok('a retried first connect is not taken for a model change', !m.refused
            && await settled(m.ready) === 'resolved');
        m.stop();
    }

    console.log('\nMesh: a message carries the id of the link it arrived on');
    {
        // Covers #attach. The other tests here call the framing functions
        // directly, and mesh.test.mjs passes the router its own `from`. The
        // error path back one hop depends on the peer id being passed from the
        // link to onMessage.
        //
        // `from` is not a header field. The link knows its far end, so the
        // reverse path adds nothing to the message, works with the zero-copy
        // `raw` forward path, and is authenticated by the connection.
        const chans = [];
        const channel = () => {
            const l = {};
            const ch = {
                readyState: 'open',
                addEventListener(t, fn) { (l[t] ??= []).push(fn); },
                emit(t, ev) { for (const fn of l[t] ?? []) fn(ev); },
            };
            chans.push(ch);
            return ch;
        };
        globalThis.RTCPeerConnection = class {
            constructor() { this.iceGatheringState = 'complete'; this.connectionState = 'new'; }
            createDataChannel() { return channel(); }
            addEventListener() {}
            async createOffer() { return { type: 'offer', sdp: '' }; }
            async setLocalDescription(d) { this.localDescription = d; }
            async setRemoteDescription() {}
            close() {}
        };

        const seen = [];
        const m = new Mesh({ onMessage: (...a) => seen.push(a) });
        // Peer 2 holds position 0, so this tab links to it (the entry point).
        // This tab's id is lower, so it offers.
        m.ws.emit('message', { data: JSON.stringify({
            ...welcome,
            peers: [{ id: 1, lo: null, hi: null, have: null, ready: false },
                    { id: 2, lo: 0, hi: 10, have: 10, ready: true }],
        }) });
        await m.ready;
        eq('the offer opened one link', [...m.links.keys()], [2]);

        const job = { k: 'job', s: 'x-1', from: 9, pos: 0, past: 0, n: 1, ids: [7] };
        const whole = pack(job, new Float32Array([1.5, 2.5]));
        for (const f of fragment(whole, FRAG_HEAD + 32, 4)) {
            chans[0].emit('message', { data: f });
        }

        eq('one whole message came out of the fragments', seen.length, 1);
        eq('with its header', seen[0][0], job);
        eq('and its payload', [...fromF16(seen[0][1])], [1.5, 2.5]);
        eq('and the id of the peer that sent it, which is on no wire', seen[0][3], 2);
        m.stop();

        // The same link on a tab with a tiny budget: a flooding peer's
        // messages are dropped above the rate, and the link keeps working.
        console.log('\nMesh: a flooding link is dropped at the rate, not routed');
        chans.length = 0;
        const got = [];
        const slow = new Mesh({ onMessage: (...a) => got.push(a),
                                rate: { bytes: [1e9, 1e9], msgs: [10, 5] } });
        slow.ws.emit('message', { data: JSON.stringify({
            ...welcome,
            peers: [{ id: 1, lo: null, hi: null, have: null, ready: false },
                    { id: 2, lo: 0, hi: 10, have: 10, ready: true }],
        }) });
        await slow.ready;
        const tok = pack({ k: 'tok', s: 'x-1', to: 1, token: 3 });
        for (let i = 0; i < 1000; i++) chans[0].emit('message', { data: tok.slice(0) });
        ok(`1000 messages at once deliver about the burst (${got.length})`, got.length >= 5 && got.length <= 6);
        eq('and the rest are counted as dropped', slow.links.get(2).dropped, 1000 - got.length);
        await new Promise((res) => setTimeout(res, 250));
        chans[0].emit('message', { data: tok.slice(0) });
        eq('once the budget refills, the link delivers again', got.length >= 6 && got.at(-1)[0].token, 3);

        // A string, or a header that is not an object, is not routed.
        const before = got.length;
        chans[0].emit('message', { data: 'hello' });
        chans[0].emit('message', { data: pack(7) });
        eq('garbage on the channel is dropped, not thrown', got.length, before);
        slow.stop();

        // Bytes are charged per frame, before reassembly.
        chans.length = 0;
        const got2 = [];
        const thin = new Mesh({ onMessage: (...a) => got2.push(a),
                                rate: { bytes: [1, 4096], msgs: [1e9, 1e9] } });
        thin.ws.emit('message', { data: JSON.stringify({
            ...welcome,
            peers: [{ id: 1, lo: null, hi: null, have: null, ready: false },
                    { id: 2, lo: 0, hi: 10, have: 10, ready: true }],
        }) });
        await thin.ready;
        chans[0].emit('message', { data: pack(job, new Float32Array(2048)) });
        eq('a message over the byte budget is dropped', got2.length, 0);
        chans[0].emit('message', { data: pack(job, new Float32Array(2)) });
        eq('while a small one still fits', got2.length, 1);
        thin.stop();
        delete globalThis.RTCPeerConnection;
    }

    console.log('\nreassemble: a claimed fragment count buys nothing');
    {
        // count = 2^32 - 1 with endless 256 KiB fragments: refused at
        // MAX_MESSAGE, not buffered.
        const st = {};
        const frame = (i) => {
            const b = new ArrayBuffer(WIRE_DEFAULT);
            const dv = new DataView(b);
            dv.setUint32(0, 0xFFFFFFFF, true);
            dv.setUint32(4, 1, true);
            dv.setUint32(8, i, true);
            dv.setUint32(12, 0xFFFFFFFF, true);
            return b;
        };
        let threw = null, i = 0;
        try { for (; i < 1e6; i++) reassemble(st, frame(i)); } catch (e) { threw = e; }
        ok('an endless message throws', threw !== null);
        ok(`at MAX_MESSAGE, not later (${i} fragments)`,
            i * (WIRE_DEFAULT - FRAG_HEAD) <= MAX_MESSAGE + WIRE_DEFAULT);
        eq('and holds nothing afterwards', st.parts, null);
    }

    console.log('\nbucket: a token bucket');
    {
        const take = bucket(10, 3, 0);
        eq('starts full', [take(1, 0), take(1, 0), take(1, 0), take(1, 0)], [true, true, true, false]);
        eq('refills at the rate', [take(1, 100), take(1, 100)], [true, false]);
        eq('never past the burst', [take(3, 10_000), take(1, 10_000)], [true, false]);
        eq('a charge bigger than the burst never passes', take(4, 1e9), false);
    }

    console.log('\nMesh.claim: states a capacity, resolves with the range');
    {
        const m = new Mesh({});
        m.ws.emit('message', { data: JSON.stringify(welcome) });
        await m.ready;

        const p = m.claim(12);
        eq('the capacity goes out on the wire', m.ws.sent.at(-1), { type: 'capacity', cap: 12 });
        m.ws.emit('message', { data: JSON.stringify({ type: 'assign', lo: 10, hi: 22 }) });
        eq('and the range comes back', await p, [10, 22]);
        eq('and is remembered', m.range, [10, 22]);

        // grows: false goes out too. Left out, the server would guess a fixed
        // claim of exactly the floor was a growing one.
        for (const grows of [false, true]) {
            const q = m.claim(12, null, { grows });
            eq(`a claim says grows: ${grows}`, m.ws.sent.at(-1), { type: 'capacity', cap: 12, grows });
            m.ws.emit('message', { data: JSON.stringify({ type: 'assign', lo: 10, hi: 22 }) });
            await q;
        }
    }
    {
        const m = new Mesh({});
        m.ws.emit('message', { data: JSON.stringify(welcome) });
        await m.ready;

        const p = m.claim(3);
        m.ws.emit('message', { data: JSON.stringify({ type: 'assign', lo: null, hi: null }) });
        eq('a capacity below the floor resolves to no range at all', await p, null);
    }

    console.log('\nMesh.grow: widens an already-held range, fire-and-forget');
    {
        const m = new Mesh({});
        m.ws.emit('message', { data: JSON.stringify(welcome) });
        await m.ready;

        const p = m.claim(10);
        m.ws.emit('message', { data: JSON.stringify({ type: 'assign', lo: 5, hi: 15 }) });
        await p;
        m.announceReady();

        // Unlike claim(), grow() awaits nothing. The server accepts a widening
        // request from a ready peer and sends no reply.
        m.grow(4, 16);
        eq('the wider range goes out on the wire', m.ws.sent.at(-1),
            { type: 'grow', lo: 4, hi: 16 });
        eq('and is remembered locally, the same way claim() remembers assign()',
            m.range, [4, 16]);
        m.stop();
    }

    console.log('\nMesh: the ready gate: a peer counts once it can pass a job on');
    {
        // A roster over a ten-position line. The peer under test has the
        // highest id, so it never offers a link (the lower id offers, and
        // offering needs an RTCPeerConnection). Its links are set directly to
        // 'connecting', then 'open', and a roster message makes it re-check,
        // as a link opening does in a browser.
        const TEN = { type: 'welcome', blocks: 8, positions: 10, minBlocks: 1 };
        const R = (id, lo, hi, ready = true) => ({ id, lo, hi, have: hi, ready });
        async function gated(range, peers, { open = [], linkWait = 60_000 } = {}) {
            const m = new Mesh({ linkWait });
            m.ws.emit('message', { data: JSON.stringify({ ...TEN, id: 99, peers }) });
            await m.ready;
            const placed = m.claim(range[1] - range[0]);
            m.ws.emit('message', { data: JSON.stringify({ type: 'assign', lo: range[0], hi: range[1] }) });
            await placed;
            for (const p of peers) {
                m.links.set(p.id, { pc: {}, ch: { readyState: open.includes(p.id) ? 'open' : 'connecting' } });
            }
            return m;
        }
        const told = (m) => m.ws.sent.filter((x) => x.type === 'have' || x.type === 'ready')
            .map((x) => (x.type === 'have' ? `have ${x.have}` : 'ready'));
        const linkOpens = (m, id, peers) => {
            m.links.get(id).ch.readyState = 'open';
            m.ws.emit('message', { data: JSON.stringify({ type: 'roster', peers: [...peers, R(99, 0, 0, false)] }) });
        };

        // The hub and the peer below are the same peer here.
        {
            const peers = [R(1, 0, 3)];
            const m = await gated([3, 6], peers);
            m.announceHave(4);
            m.announceReady();
            eq('nothing is announced while the only way in is still linking', told(m), []);
            eq('and the peer it waits on is named', m.linking, [1]);
            linkOpens(m, 1, peers);
            eq('the link opening lets it out, holding first and then readiness',
                told(m), ['have 4', 'ready']);
            eq('and it is no longer waiting on anyone', m.linking, null);
            m.stop();
        }

        // In the middle, with two holders on each side: one open link per side
        // is enough.
        {
            const peers = [R(1, 0, 3), R(2, 0, 3), R(3, 6, 10), R(4, 6, 10)];
            const m = await gated([3, 6], peers, { open: [2, 4] });
            m.announceHave(6);
            m.announceReady();
            eq('one linked holder below and one above is enough, whoever they are',
                told(m), ['have 6', 'ready']);
            m.stop();
        }
        {
            const peers = [R(1, 0, 3), R(3, 6, 10)];
            const m = await gated([3, 6], peers, { open: [1] });
            m.announceHave(6);
            m.announceReady();
            eq('but a side with no open link holds back what needs it: and only that',
                told(m), ['have 5', 'ready']);
            eq('naming that side', m.linking, [3]);
            m.stop();
        }

        // No ready peer to link to: nothing to wait for.
        {
            const m = await gated([3, 6], [R(1, 0, 3, false)]);
            m.announceHave(4);
            m.announceReady();
            eq('with no ready neighbours it announces at once', told(m), ['have 4', 'ready']);
            m.stop();
        }
        {
            const m = await gated([0, 4], []);
            m.announceHave(1);
            m.announceReady();
            eq('as does the first peer of a mesh', told(m), ['have 1', 'ready']);
            m.stop();
        }

        // The holding is announced in steps: the reachable part is sent and
        // the rest waits.
        {
            const peers = [R(1, 0, 3), R(3, 6, 10)];
            const m = await gated([3, 6], peers, { open: [1] });
            m.announceHave(4);
            m.announceHave(5);
            m.announceHave(6);
            m.announceReady();
            eq('the steps with nobody above go out; the one handing to an unlinked peer waits',
                told(m), ['have 4', 'have 5', 'ready']);
            linkOpens(m, 3, peers);
            eq('and goes out when its link opens', told(m), ['have 4', 'have 5', 'ready', 'have 6']);

            m.announceHave(5);
            eq('a lower holding asked for later is ignored, as ever', told(m).length, 4);
            m.stop();
        }

        // `ready` is not sent before a requested holding.
        {
            const peers = [R(1, 0, 3)];
            const m = await gated([3, 6], peers);
            m.announceHave(4);
            m.announceReady();
            eq('readiness waits with the holding it would otherwise credit wrongly', told(m), []);
            m.stop();
        }
        {
            // A peer that requests no holding is checked for its whole claim.
            // Here that means the peer above the claim.
            const peers = [R(1, 0, 3), R(3, 6, 10)];
            const m = await gated([3, 6], peers, { open: [1] });
            m.announceReady();
            eq('readiness with no holding is checked against the whole claim', told(m), []);
            linkOpens(m, 3, peers);
            eq('and goes out when that is linked', told(m), ['ready']);
            m.stop();
        }

        // A link that never opens: the announcement is sent anyway, with a
        // warning.
        {
            const warned = [];
            const warn = console.warn;
            console.warn = (...a) => warned.push(a.join(' '));
            const m = await gated([3, 6], [R(1, 0, 3)], { linkWait: 40 });
            m.announceHave(4);
            m.announceReady();
            eq('held at first', told(m), []);
            await new Promise((r) => setTimeout(r, 90));
            console.warn = warn;
            eq('announced anyway once the wait is up', told(m), ['have 4', 'ready']);
            ok('with a warning naming who it could not reach',
                warned.some((w) => /no open link to peer 1/.test(w)), JSON.stringify(warned));
            m.stop();
        }

        // A reconnect: every link is new, so the announcements wait for links
        // again.
        {
            const peers = [R(1, 0, 3)];
            const m = await gated([3, 6], peers, { open: [1] });
            m.announceHave(4);
            m.announceReady();
            eq('announced while linked', told(m), ['have 4', 'ready']);
            const first = m.ws;
            first.readyState = 3;
            m.ws.emit('close', { code: 1006 });
            await new Promise((r) => setTimeout(r, 1200));
            ok('it reconnects', m.ws !== first);
            m.ws.emit('message', { data: JSON.stringify({ ...TEN, id: 99, peers }) });
            eq('stale links from before the reconnect are closed and cleared', m.links.size, 0);
            eq('it claims its range back at once', m.ws.sent.filter((x) => x.type === 'capacity').length, 1);
            m.ws.emit('message', { data: JSON.stringify({ type: 'assign', lo: 3, hi: 6 }) });
            eq('but re-announces nothing until the link to the hub is open again', told(m), []);
            m.links.set(1, { pc: {}, ch: { readyState: 'connecting' } });
            linkOpens(m, 1, peers);
            eq('and then the holding and readiness, as before', told(m), ['have 4', 'ready']);
            m.stop();
        }

        // A reconnect after growth. The server resets `have` to `lo` on a
        // reclaim, so the peer must re-announce its grown holding. Announcing
        // only the top of its initial claim would leave the grown positions
        // unserved.
        {
            const m = await gated([4, 5], []);
            m.announceHave(5);
            m.announceReady();
            m.grow(3, 5);
            m.grow(3, 6);
            m.grow(0, 10);
            eq('growth is announced as growth, not as a holding', told(m), ['have 5', 'ready']);
            const first = m.ws;
            first.readyState = 3;
            m.ws.emit('close', { code: 1006 });
            await new Promise((r) => setTimeout(r, 1200));
            ok('it reconnects', m.ws !== first);
            m.ws.emit('message', { data: JSON.stringify({ ...TEN, id: 99, peers: [] }) });
            eq('it claims the grown range back',
                m.ws.sent.find((x) => x.type === 'capacity'), { type: 'capacity', cap: 10, lo: 0, hi: 10 });
            m.ws.emit('message', { data: JSON.stringify({ type: 'assign', lo: 0, hi: 10 }) });
            eq('and re-states all of it as held', told(m), ['have 10', 'ready']);
            m.stop();
        }
    }

    globalThis.WebSocket = class { addEventListener() {} send() {} close() {} readyState = 1; };  // restore
}

console.log('\nfetchRetry: survives a transient failure, gives up on a real one');
{
    const { fetchRetry } = await import('../web/model/loader.js');
    const realFetch = globalThis.fetch;
    const opts = { retries: 3, delayMs: 1 };   // 1ms, to keep the test fast

    // A thrown fetch (DNS failure, connection reset, "NetworkError when
    // attempting to fetch resource") succeeds once the network recovers, and
    // the caller does not see the earlier failures.
    {
        let calls = 0;
        globalThis.fetch = async () => {
            calls++;
            if (calls < 3) throw new Error('NetworkError when attempting to fetch resource');
            return { ok: true, status: 200 };
        };
        const r = await fetchRetry('https://example.test/x', opts);
        ok('recovers from two thrown failures then succeeds', r.ok && calls === 3);
    }

    // A 5xx is treated like a thrown error.
    {
        let calls = 0;
        globalThis.fetch = async () => {
            calls++;
            return calls < 2 ? { ok: false, status: 503 } : { ok: true, status: 200 };
        };
        const r = await fetchRetry('https://example.test/x', opts);
        ok('retries a 5xx', r.ok && calls === 2);
    }

    // A 4xx means the request is wrong. It is returned immediately and not
    // retried.
    {
        let calls = 0;
        globalThis.fetch = async () => { calls++; return { ok: false, status: 404 }; };
        const r = await fetchRetry('https://example.test/x', opts);
        ok('does not retry a 4xx', !r.ok && r.status === 404 && calls === 1,
            `called ${calls} times`);
    }

    // A persistent failure must throw after the last retry.
    {
        let calls = 0;
        globalThis.fetch = async () => { calls++; throw new Error('still down'); };
        let threw = null;
        try { await fetchRetry('https://example.test/x', opts); } catch (e) { threw = e; }
        ok('gives up after retries+1 attempts and throws the last error',
            threw?.message === 'still down' && calls === opts.retries + 1,
            `called ${calls} times, threw ${threw}`);
    }

    globalThis.fetch = realFetch;
}

// --- Signaling server, over real WebSockets ---

console.log('\nsignal-server: placement, roster and readiness');

process.env.PORT = '8099';
process.env.N_LAYER = '30';
// Set the floor as well as the depth. Otherwise the server derives it from the
// checkpoint `checkpoint.json` names, and this suite's result would depend on
// the deployed checkpoint (smaller blocks give a lower floor).
process.env.MIN_BLOCKS = '10';
// Small enough for the rooms section below to reach both caps and the join
// timeout quickly. The global mesh here never holds more than a dozen peers.
process.env.MAX_ROOMS = '3';
process.env.MAX_PEERS_PER_ROOM = '20';
process.env.JOIN_TIMEOUT_MS = '400';
// The limits on replies at once: two in the global mesh, at most three in a
// private one, and a lease short enough to expire within the test.
process.env.MAX_CHATS = '2';
process.env.MAX_PRIVATE_CHATS = '3';
process.env.MESH_SESSIONS = '6';
process.env.MAX_PRIVATE_SESSIONS = '12';
// Shared prefix slots, small enough that the section below reaches the cap.
process.env.MESH_SNAPS = '5';
process.env.MAX_PRIVATE_SNAPS = '9';
process.env.CHAT_LEASE_MS = '300';
// The limit on people chatting in the global mesh, and an idle time short
// enough to see a spot freed within the test.
process.env.MAX_PEOPLE = '3';
process.env.PEOPLE_IDLE_MS = '400';
// Our own TURN server, so every welcome carries a per-peer credential.
process.env.TURN_SECRET = 'testsecret';
process.env.TURN_URLS = 'turn:turn.example:3478?transport=udp, turn:turn.example:3478?transport=tcp';
// Every server log line, so the rooms section can check that none contains a
// token.
const logged = [];
{
    const log = console.log;
    console.log = (...a) => { logged.push(a.join(' ')); log(...a); };
}
// A checkpoint file of the suite's own, so it neither reads the deployed one
// nor fetches manifests: the global mesh, and two models private clusters can
// run. A private link with no model (LEGACY_MODEL, not listed here) runs the
// global mesh's.
{
    const { mkdtempSync, mkdirSync, writeFileSync } = await import('node:fs');
    const { tmpdir } = await import('node:os');
    const { join } = await import('node:path');
    const dir = mkdtempSync(join(tmpdir(), 'clusterchat-net-'));
    const manifest = (model, n_layer) => ({ model, n_layer, hidden: 256, n_head: 4, n_kv_head: 2,
        head_dim: 64, ffn: 512, vocab: 1000, n_pos: 262144, dtype: 'f16' });
    for (const [d, m] of [['global', manifest('test-global', 30)], ['small', manifest('test-small', 6)],
                          ['big', manifest('test-big', 40)]]) {
        mkdirSync(join(dir, 'weights', d), { recursive: true });
        writeFileSync(join(dir, 'weights', d, 'manifest.json'), JSON.stringify(m));
    }
    writeFileSync(join(dir, 'checkpoint.json'), JSON.stringify({ url: '/weights/global', models: [
        { id: 'test-small', name: 'Small', url: '/weights/small' },
        { id: 'test-big', name: 'Big', url: '/weights/big' },
    ] }));
    process.env.CHECKPOINT = join(dir, 'checkpoint.json');
}
const { coturnCredential } = await import('../signal-server.js');
await new Promise((r) => setTimeout(r, 200));

// `room` is the join token to send first (null: the global mesh), or `false`
// to send nothing. The server sends nothing to a socket until it has joined.
// `extra` adds fields to the join, e.g. `{ chats: 2 }`.
function connect(room = null, extra = {}) {
    const ws = new WS('ws://localhost:8099');
    const msgs = [];
    const waiters = [];
    // The close code, or 'open' if the server has not closed the socket
    // within 2 s. A server that fails to refuse then fails an assertion and
    // does not hang the suite.
    const closed = new Promise((r) => {
        const t = setTimeout(() => r('open'), 2000);
        ws.on('close', (code) => { clearTimeout(t); r(code); });
    });
    if (room !== false) ws.on('open', () => ws.send(JSON.stringify({ type: 'join', v: PROTOCOL, room, ...extra })));
    ws.on('message', (d) => {
        const m = JSON.parse(d);
        msgs.push(m);
        for (let i = waiters.length - 1; i >= 0; i--) {
            if (waiters[i].match(m)) waiters.splice(i, 1)[0].resolve(m);
        }
    });
    return {
        msgs,
        next: (match) => new Promise((resolve, reject) => {
            const hit = msgs.find(match);
            if (hit) return resolve(hit);
            const t = setTimeout(() => reject(new Error('timed out waiting for a message')), 3000);
            waiters.push({ match, resolve: (m) => { clearTimeout(t); resolve(m); } });
        }),
        send: (m) => ws.send(JSON.stringify(m)),
        close: () => ws.close(),
        closed,
        ws,
    };
}

const isAssign = (m) => m.type === 'assign';
const range = (m) => [m.lo, m.hi];

// A 30-block model has 32 positions: the embedding, blocks 0–29, and the head.
// Peers are placed on that line, so a claim of ten at the start is the
// embedding plus blocks 0–8, one block fewer than its width. `wte` is
// budgeted as a position.
const a = connect();
const wa = await a.next((m) => m.type === 'welcome');
eq('the welcome carries the model depth, not a slot', wa.blocks, 30);
eq('and the line peers are actually placed on', wa.positions, 32);
eq('and the floor a peer has to clear', wa.minBlocks, 10);
eq('a peer holds nothing until it says what it can hold',
    [wa.peers.find((p) => p.id === wa.id).lo, wa.peers.find((p) => p.id === wa.id).ready],
    [null, false]);

a.send({ type: 'capacity', cap: 10 });
eq('the first peer takes the embedding and the blocks behind it',
    range(await a.next(isAssign)), [0, 10]);

const b = connect();
const wb = await b.next((m) => m.type === 'welcome');
b.send({ type: 'capacity', cap: 10 });
eq('the second takes the far end, even though the first is still unready',
    range(await b.next(isAssign)), [22, 32]);

// Twelve, not ten: the line is two longer than the model, and the gap left
// between the two ends is twelve positions wide.
const c = connect();
const wc = await c.next((m) => m.type === 'welcome');
c.send({ type: 'capacity', cap: 12 });
eq('and the third covers the gap between them',
    range(await c.next(isAssign)), [10, 22]);

// A peer under the floor is a client. It is in the roster and is linked, but
// holds nothing.
const spectator = connect();
await spectator.next((m) => m.type === 'welcome');
spectator.send({ type: 'capacity', cap: 4 });
eq('a peer below the floor holds nothing', range(await spectator.next(isAssign)), [null, null]);

// The fourth capable peer has no uncovered position to take, so it overlaps an
// existing range and raises r.
const d = connect();
await d.next((m) => m.type === 'welcome');
d.send({ type: 'capacity', cap: 10 });
{
    const r = range(await d.next(isAssign));
    ok('a fourth peer on a covered network doubles up to raise r',
        r[1] - r[0] === 10 && r[0] >= 0 && r[1] <= 32, `got ${JSON.stringify(r)}`);
}

// A bigger peer takes more positions. Ranges need not be equal.
const big = connect();
await big.next((m) => m.type === 'welcome');
big.send({ type: 'capacity', cap: 25 });
{
    const r = range(await big.next(isAssign));
    eq('a 25-position peer gets 25 positions', r[1] - r[0], 25);
}

// Readiness is broadcast to the other peers.
a.send({ type: 'ready' });
const seen = await b.next((m) => m.type === 'roster' && m.peers.some((p) => p.id === wa.id && p.ready));
ok('readiness reaches the other peers', true);
eq('and only that peer is ready', seen.peers.filter((p) => p.ready).map((p) => p.id), [wa.id]);
eq('the roster carries ranges, not slots',
    seen.peers.find((p) => p.id === wa.id).lo, 0);

// `ready` is never unset: a repeat, or a message trying to clear it, does
// nothing.
b.msgs.length = 0;
a.send({ type: 'ready' });
a.send({ type: 'ready', ready: false });
await new Promise((r) => setTimeout(r, 300));
eq('a repeat announcement does not re-broadcast',
    b.msgs.filter((m) => m.type === 'roster').length, 0);

// Other peers route on a ready peer's range, so it cannot be re-placed.
a.msgs.length = 0;
a.send({ type: 'capacity', cap: 30 });
await new Promise((r) => setTimeout(r, 300));
eq('a ready peer cannot be re-placed', a.msgs.filter(isAssign).length, 0);

// An unready peer can be re-placed. A tab that failed to load uses this to
// give its blocks back.
d.msgs.length = 0;                       // otherwise `next` would return its first assign
d.send({ type: 'capacity', cap: 0 });
eq('an unready peer can hand its range back', range(await d.next(isAssign)), [null, null]);

// Restores a[0,10) c[10,22) b[22,32), so the hole below is the only one.
big.msgs.length = 0;
big.send({ type: 'capacity', cap: 0 });
await big.next(isAssign);

// A departure leaves a hole and moves nobody. The next peer fills it.
b.close();
await new Promise((r) => setTimeout(r, 300));
const e = connect();
const we = await e.next((m) => m.type === 'welcome');
e.msgs.length = 0;
e.send({ type: 'capacity', cap: 10 });
eq("a departed peer's positions are the first place the next peer goes",
    range(await e.next(isAssign)), [22, 32]);
{
    const seen = (await e.next((m) => m.type === 'roster' && m.peers.some((p) => p.id === we.id && p.lo === 22)))
        .peers.find((p) => p.id === we.id);
    eq('the roster shows it holding them, unready', [seen.lo, seen.hi, seen.ready], [22, 32, false]);
}

// --- `have`: the holding, relayed ---
//
// Placement counts the claim, and routing counts the holding. The server does
// not infer the holding, since only the peer knows what has loaded. It relays
// the peer's value, clamped to the claim and never decreasing. A `have` that
// fell would break every session routed through those positions.
console.log('\nsignal-server: have, the holding inside the claim');
{
    const g = connect();
    const wg = await g.next((m) => m.type === 'welcome');
    g.send({ type: 'capacity', cap: 10 });
    // `have` is a position on the line, not an offset into the claim, so the
    // numbers here are relative to where this peer was placed. That depends on
    // the peers earlier sections left on the server.
    const gc = await g.next(isAssign);
    const mine = (m) => m.peers.find((p) => p.id === wg.id);

    g.send({ type: 'have', have: gc.lo + 3 });
    eq('a partial holding reaches the roster',
        mine(await g.next((m) => m.type === 'roster' && mine(m)?.have === gc.lo + 3)).have,
        gc.lo + 3);

    g.msgs.length = 0;
    g.send({ type: 'have', have: gc.lo + 2 });
    await new Promise((r) => setTimeout(r, 200));
    eq('a holding never falls', g.msgs.filter((m) => m.type === 'roster').length, 0);

    g.send({ type: 'have', have: gc.hi + 99 });
    eq('and never exceeds the claim',
        mine(await g.next((m) => m.type === 'roster' && mine(m)?.have === gc.hi)).have, gc.hi);

    // A peer that never sends `have` is counted as holding its whole claim
    // when it sends `ready`.
    const h = connect();
    const wh = await h.next((m) => m.type === 'welcome');
    h.send({ type: 'capacity', cap: 10 });
    const asg = await h.next(isAssign);
    h.send({ type: 'ready' });
    const his = (m) => m.peers.find((p) => p.id === wh.id);
    eq('a peer that never states one is credited with the whole claim at ready',
        his(await h.next((m) => m.type === 'roster' && his(m)?.ready)).have, asg.hi);

    // Giving back the unfilled tail is the only way a ready peer's range
    // shrinks, and only to a boundary it has announced.
    const k = connect();
    const wk = await k.next((m) => m.type === 'welcome');
    k.send({ type: 'capacity', cap: 12 });
    const claim = await k.next(isAssign);
    k.send({ type: 'have', have: claim.lo + 4 });
    k.send({ type: 'ready' });
    const kis = (m) => m.peers.find((p) => p.id === wk.id);
    await k.next((m) => m.type === 'roster' && kis(m)?.ready);

    k.send({ type: 'shrink' });
    {
        const me = kis(await k.next((m) => m.type === 'roster' && kis(m)?.hi === claim.lo + 4));
        eq('a peer that stopped growing gives back what it never downloaded',
            [me.lo, me.hi, me.have], [claim.lo, claim.lo + 4, claim.lo + 4]);
    }

    // With nothing left to give, a second shrink does nothing.
    k.msgs.length = 0;
    k.send({ type: 'shrink' });
    await new Promise((r) => setTimeout(r, 200));
    eq('and shrinking a full range changes nothing',
        k.msgs.filter((m) => m.type === 'roster').length, 0);

    // Non-integer `have` values must be ignored so they cannot corrupt `depths()`
    // or promote a fractional `hi`/`cap` via `shrink`.
    const f = connect();
    const wf = await f.next((m) => m.type === 'welcome');
    f.send({ type: 'capacity', cap: 10, lo: 0, hi: 10 });
    await f.next(isAssign);
    f.msgs.length = 0;
    for (const badHave of [5.5, '5.5', null, true, NaN, Infinity]) {
        f.send({ type: 'have', have: badHave });
    }
    f.send({ type: 'shrink' });
    await new Promise((r) => setTimeout(r, 200));
    eq('non-integer have values are ignored and cannot shrink to a fraction',
        f.msgs.filter((m) => m.type === 'roster').length, 0);
    f.send({ type: 'have', have: 4 });
    const fis = (m) => m.peers.find((p) => p.id === wf.id);
    eq('a subsequent integer have still works cleanly',
        fis(await f.next((m) => m.type === 'roster' && fis(m)?.have === 4)).have, 4);

    g.close(); h.close(); k.close(); f.close();
}

console.log('\nsignal-server: grow, a claim widening in either direction');
{
    // An explicit range (holdClaim(), tested below), not a placed one, so it
    // has room to grow on both edges wherever placement would have put it on
    // the shared server.
    const g = connect();
    const wg = await g.next((m) => m.type === 'welcome');
    g.send({ type: 'capacity', cap: 10, lo: 10, hi: 20 });
    const claim = await g.next(isAssign);
    eq('lands exactly where asked, with room on both sides', [claim.lo, claim.hi], [10, 20]);
    g.send({ type: 'ready' });
    const mine = (m) => m.peers.find((p) => p.id === wg.id);
    await g.next((m) => m.type === 'roster' && mine(m)?.ready);

    // Growing right: `have` rises with `hi`, since the new position is already
    // served when the message is sent. The reclaim path of `capacity` resets
    // `have`; this does not.
    g.msgs.length = 0;
    g.send({ type: 'grow', lo: claim.lo, hi: claim.hi + 1 });
    {
        const me = mine(await g.next((m) => m.type === 'roster' && mine(m)?.hi === claim.hi + 1));
        eq('growing right widens hi and have together',
            [me.lo, me.hi, me.have], [claim.lo, claim.hi + 1, claim.hi + 1]);
    }

    // Growing left: `have` is unchanged. It marks the right edge, which a new
    // low position does not move.
    g.msgs.length = 0;
    g.send({ type: 'grow', lo: claim.lo - 1, hi: claim.hi + 1 });
    {
        const me = mine(await g.next((m) => m.type === 'roster' && mine(m)?.lo === claim.lo - 1));
        eq('growing left widens lo and leaves have alone',
            [me.lo, me.hi, me.have], [claim.lo - 1, claim.hi + 1, claim.hi + 1]);
    }

    // Shrinking either edge through `grow` is refused. `shrink` lowers `hi`,
    // and `lo` never moves inward.
    g.msgs.length = 0;
    g.send({ type: 'grow', lo: claim.lo, hi: claim.hi });
    await new Promise((r) => setTimeout(r, 200));
    eq('a grow that would shrink either edge changes nothing',
        g.msgs.filter((m) => m.type === 'roster').length, 0);

    // A range past the model's bounds is refused too.
    g.msgs.length = 0;
    g.send({ type: 'grow', lo: claim.lo - 1, hi: wa.positions + 1 });
    await new Promise((r) => setTimeout(r, 200));
    eq('growing past the model bounds changes nothing',
        g.msgs.filter((m) => m.type === 'roster').length, 0);

    g.close();
}

console.log('\nsignal-server: release, a ready peer giving back everything');
{
    // A peer whose GPU was lost releases its range and stays connected as a
    // client, then claims a smaller range again.
    const g = connect();
    const wg = await g.next((m) => m.type === 'welcome');
    g.send({ type: 'capacity', cap: 10, lo: 10, hi: 20 });
    await g.next(isAssign);
    g.send({ type: 'ready' });
    const mine = (m) => m.peers.find((p) => p.id === wg.id);
    await g.next((m) => m.type === 'roster' && mine(m)?.ready);

    g.msgs.length = 0;
    g.send({ type: 'release' });
    {
        const me = mine(await g.next((m) => m.type === 'roster' && mine(m)?.lo == null));
        eq('a released peer holds nothing and is not ready',
            [me.lo, me.hi, me.have, me.ready], [null, null, null, false]);
    }

    g.msgs.length = 0;
    g.send({ type: 'capacity', cap: 9, lo: 10, hi: 19 });
    const again = await g.next(isAssign);
    eq('and can claim a smaller range again', [again.lo, again.hi], [10, 19]);
    g.send({ type: 'ready' });
    {
        const me = mine(await g.next((m) => m.type === 'roster' && mine(m)?.ready));
        eq('which becomes ready again', [me.lo, me.hi], [10, 19]);
    }

    // A client has nothing to release.
    const s = connect();
    await s.next((m) => m.type === 'welcome');
    s.msgs.length = 0;
    s.send({ type: 'release' });
    await new Promise((r) => setTimeout(r, 200));
    eq('a release with no claim changes nothing', s.msgs.filter((m) => m.type === 'roster').length, 0);

    g.close(); s.close();
}

console.log('\nsignal-server: grow is refused before a peer is placed or ready');
{
    // Not ready: `grow` is ignored, as `have` must not be credited for a
    // position the peer has not announced it can serve.
    const p = connect();
    await p.next((m) => m.type === 'welcome');
    p.send({ type: 'capacity', cap: 10 });
    const claim = await p.next(isAssign);
    p.msgs.length = 0;
    p.send({ type: 'grow', lo: claim.lo, hi: claim.hi + 1 });
    await new Promise((r) => setTimeout(r, 200));
    eq('a grow before ready is ignored', p.msgs.filter((m) => m.type === 'roster').length, 0);
    p.close();

    // No range: a spectator has nothing to grow.
    const s = connect();
    await s.next((m) => m.type === 'welcome');
    s.msgs.length = 0;
    s.send({ type: 'grow', lo: 0, hi: 1 });
    await new Promise((r) => setTimeout(r, 200));
    eq('a grow with no claim at all is ignored', s.msgs.filter((m) => m.type === 'roster').length, 0);
    s.close();
}

// --- An explicit claim ---
//
// `holdClaim` is used by a reconnecting peer to keep the range in its VRAM,
// and by `?at=lo-hi` in peer.js on a first join, to build arrangements
// placement would not produce.
console.log('\nsignal-server: a claim that names its own range');
{
    const m1 = connect();
    await m1.next((w) => w.type === 'welcome');
    m1.send({ type: 'capacity', cap: 6, lo: 4, hi: 10 });
    eq('a coherent explicit range is honoured exactly',
        range(await m1.next(isAssign)), [4, 10]);

    // Granted below the floor: `holdClaim` runs before `place()` and does not
    // check MIN_BLOCKS. Six is under the ten this suite sets, so a claim that
    // placement would refuse is granted as an explicit one. The floor exists
    // to stop ranges too small to be worth their hops, which does not apply to
    // a peer reclaiming weights already in VRAM. It also lets `?at=` build a
    // mesh the server would not place.
    ok(`an explicit range below the floor of ${wa.minBlocks} is still granted`,
        10 - 4 < wa.minBlocks, `floor is ${wa.minBlocks}, so 6 was not below it`);

    // Every refused range falls back to placing the peer, with no error. So
    // peer.js validates before asking and checks the reply, to catch a typo
    // that would otherwise be placed elsewhere. The cap is above the floor
    // here, so the fallback is a real placement. Below it, each case would
    // become a client and the assertion would pass without testing the
    // refusal.
    const bad = [
        ['a width that disagrees with cap', { cap: 12, lo: 4, hi: 9 }],
        ['a range past the end of the line', { cap: 12, lo: 24, hi: 36 }],
        ['a negative bound', { cap: 12, lo: -2, hi: 10 }],
        ['an empty range', { cap: 12, lo: 5, hi: 5 }],
        ['a non-integer bound', { cap: 12, lo: 'x', hi: 12 }],
    ];
    for (const [what, msg] of bad) {
        const c2 = connect();
        await c2.next((w) => w.type === 'welcome');
        c2.send({ type: 'capacity', ...msg });
        const got = range(await c2.next(isAssign));
        ok(`${what} is placed instead, never honoured`,
            got[0] != null && got[1] - got[0] === msg.cap
                && JSON.stringify(got) !== JSON.stringify([msg.lo, msg.hi]),
            `got ${JSON.stringify(got)}`);
        c2.close();
    }
    m1.close();
    await new Promise((r) => setTimeout(r, 200));
}

for (const p of [a, c, d, e, big, spectator]) p.close();
await new Promise((r) => setTimeout(r, 200));

// --- Private meshes: one Room per invite, isolated from each other ---

console.log('\nsignal-server: joining a mesh');
{
    const silent = connect(false);
    await new Promise((r) => setTimeout(r, 100));
    eq('nothing is sent to a socket before it joins', silent.msgs, []);
    eq('and one that never joins is closed', await silent.closed, 4001);

    const rude = connect(false);
    rude.ws.on('open', () => rude.send({ type: 'capacity', cap: 10 }));
    eq('a first message that is not a join is refused', await rude.closed, 4001);

    const old = connect(false);
    old.ws.on('open', () => old.send({ type: 'join', v: PROTOCOL - 1, room: null }));
    eq('a join from a page with another protocol is refused', await old.closed, 4001);

    for (const [what, token] of [['a short token', 'abc'], ['a token with a bad character', '!'.repeat(43)],
                                 ['a token that is not a string', 42]]) {
        const bad = connect(token);
        eq(`${what} is refused`, await bad.closed, 4001);
    }

    const g = connect(null);
    eq('the global mesh says it is not private', (await g.next((m) => m.type === 'welcome')).private, false);
    g.close();
}

console.log('\nsignal-server: a peer that names itself');
{
    const { clientName } = await import('../signal-server.js');
    const named = connect(null, { client: 'clusterchat/0.1.0' });
    const w = await named.next((m) => m.type === 'welcome');
    eq('the roster says what it is', w.peers.find((p) => p.id === w.id).client, 'clusterchat/0.1.0');
    const page = connect();
    const wp = await page.next((m) => m.type === 'welcome');
    ok('and a page says nothing', !('client' in wp.peers.find((p) => p.id === wp.id)));
    eq('anything but a short plain name is dropped',
        ['clusterchat/0.1.0', 'x'.repeat(41), '<b>hi</b>', 7, null].map(clientName),
        ['clusterchat/0.1.0', null, null, null, null]);
    named.close(); page.close();
}

console.log('\nsignal-server: tokens run, logged when a peer leaves');
{
    const { Room } = await import('../signal-room.js');
    const lines = [];
    const room = new Room({ positions: 10, head: 9, minBlocks: 1, log: (l) => lines.push(l) });
    const ws = { readyState: 1, send() {} };
    room.add(1, ws);
    room.handle(1, { type: 'ran', n: 18402 });
    room.handle(1, { type: 'ran', n: 5 });
    room.handle(1, { type: 'ran', n: 'lots' });
    room.remove(1);
    ok('a GPU peer\'s leave line has its total, which only grows', lines.at(-1).includes('(0 online), 18,402 tokens run:'),
        lines.at(-1));
    room.add(2, ws, 'clusterchat/0.1.0');
    room.remove(2);
    ok('a peer that ran nothing has no count', !lines.at(-1).includes('tokens run'), lines.at(-1));
}

console.log('\nsignal-server: TURN credentials');
{
    // Checked against coturn's scheme, computed separately:
    //   echo -n 1000086400:7 | openssl dgst -binary -sha1 -hmac testsecret | base64
    eq('a coturn credential is <expiry>:<name> and base64 HMAC-SHA1 of it',
        coturnCredential('testsecret', ['turn:t'], 7, 86400, 1_000_000_000_000),
        { urls: ['turn:t'], username: '1000086400:7', credential: 'Oq7gSfU8RRpcOjBnarhF65iMHwo=' });

    const a = connect(null), b = connect(null);
    const [wa, wb] = await Promise.all([a, b].map((p) => p.next((m) => m.type === 'welcome')));
    const turnOf = (w) => w.ice.find((s) => [].concat(s.urls).some((u) => u.startsWith('turn:')));
    const ta = turnOf(wa), tb = turnOf(wb);
    eq('the welcome keeps STUN first', wa.ice[0].urls, 'stun:stun.l.google.com:19302');
    eq('and brings the TURN_URLS', ta?.urls,
        ['turn:turn.example:3478?transport=udp', 'turn:turn.example:3478?transport=tcp']);
    ok('with a credential named for this peer', ta?.username.endsWith(`:${wa.id}`), ta?.username);
    ok('so no two peers share one', ta && tb && ta.username !== tb.username && ta.credential !== tb.credential);
    const expiry = Number(ta?.username.split(':')[0]);
    ok('which expires a day from now', Math.abs(expiry - (Date.now() / 1000 + 86400)) < 60, expiry);
    eq('and verifies against the secret', ta?.credential,
        createHmac('sha1', 'testsecret').update(ta?.username ?? '').digest('base64'));
    a.close();
    b.close();
}

console.log('\nsignal-server: growing claims spread out, fixed ones pack');
{
    // Each case gets its own room on the global model: 32 positions, floor 10.
    // Three peers claim the floor. A growing claim takes the middle of the gap
    // the first two leave, so it grows outward. A fixed one packs from the
    // gap's edge.
    const third = async (msg) => {
        const token = (await openRoom(newSecret())).joinToken;
        const got = [];
        const peers = [];
        for (let i = 0; i < 3; i++) {
            const p = connect(token);
            await p.next((m) => m.type === 'welcome');
            p.send(msg);
            got.push(range(await p.next(isAssign)));
            peers.push(p);
        }
        for (const p of peers) p.close();
        return got;
    };
    eq('growers take the left end, the right end, then the middle',
        await third({ type: 'capacity', cap: 10, grows: true }), [[0, 10], [22, 32], [11, 21]]);
    eq('fixed claims take the two ends, then pack the gap from its edge',
        await third({ type: 'capacity', cap: 10, grows: false }), [[0, 10], [22, 32], [10, 20]]);
    eq('a client that does not say counts a floor claim as growing',
        await third({ type: 'capacity', cap: 10 }), [[0, 10], [22, 32], [11, 21]]);
    eq('and a wider one as fixed',
        await third({ type: 'capacity', cap: 11 }), [[0, 11], [21, 32], [10, 21]]);
}

console.log('\nsignal-server: rooms are disjoint');
{
    const tA = (await openRoom(newSecret())).joinToken;
    const tB = (await openRoom(newSecret())).joinToken;
    logged.length = 0;

    const g1 = connect(null), a1 = connect(tA), a2 = connect(tA), b1 = connect(tB);
    const [wg1, wa1, wa2, wb1] = await Promise.all(
        [g1, a1, a2, b1].map((p) => p.next((m) => m.type === 'welcome')));
    eq('a private room says so in the welcome', [wa1.private, wb1.private], [true, true]);

    const ids = [wg1.id, wa1.id, wa2.id, wb1.id];
    eq('ids are unique across rooms', new Set(ids).size, 4);

    // After everyone has joined, read each room's latest roster.
    await new Promise((r) => setTimeout(r, 100));
    const last = (p) => p.msgs.filter((m) => m.type === 'roster' || m.type === 'welcome').at(-1).peers
        .map((q) => q.id).sort((x, y) => x - y);
    eq('room A sees exactly its two peers', last(a1), [wa1.id, wa2.id].sort((x, y) => x - y));
    eq('and both of them see the same', last(a2), last(a1));
    eq('room B sees only its one', last(b1), [wb1.id]);
    ok('the global mesh sees none of them',
        !last(g1).some((id) => [wa1.id, wa2.id, wb1.id].includes(id)));

    // Placement is per room: each room starts as an empty model.
    a1.send({ type: 'capacity', cap: 10 });
    b1.send({ type: 'capacity', cap: 10 });
    eq('the first peer in room A is placed at the start of the line',
        range(await a1.next(isAssign)), [0, 10]);
    eq('and so is the first in room B, whatever A holds', range(await b1.next(isAssign)), [0, 10]);

    // A signal names its target by id. It is not delivered across rooms.
    const sdp = { type: 'offer', sdp: 'v=0' };
    b1.send({ type: 'signal', to: wa1.id, kind: 'offer', sdp, mac: 'x' });
    g1.send({ type: 'signal', to: wa2.id, kind: 'offer', sdp });
    a2.send({ type: 'signal', to: wa1.id, kind: 'offer', sdp, mac: 'y' });
    const relayed = await a1.next((m) => m.type === 'offer');
    eq('within a room an offer is relayed, MAC and all, from the right id',
        [relayed.from, relayed.mac], [wa2.id, 'y']);
    await new Promise((r) => setTimeout(r, 100));
    eq('from another room, nothing arrives', a1.msgs.filter((m) => m.type === 'offer').length, 1);
    eq('nor from the global mesh', a2.msgs.filter((m) => m.type === 'offer').length, 0);

    // `kind` becomes the relayed `type`, so it must not be a server message type.
    a2.send({ type: 'signal', to: wa1.id, kind: 'welcome', sdp });
    a2.send({ type: 'signal', to: wa1.id, kind: 'roster', peers: [] });
    await new Promise((r) => setTimeout(r, 100));
    eq('a peer cannot forge a welcome or roster through the relay',
        a1.msgs.filter((m) => m.type === 'welcome').length, 1);

    // A departure is broadcast to its own room only.
    const gBefore = g1.msgs.length, aBefore = a1.msgs.length;
    b1.close();
    await new Promise((r) => setTimeout(r, 150));
    eq('a leave in room B reaches no one in A', a1.msgs.length, aBefore);
    eq('or in the global mesh', g1.msgs.length, gBefore);

    // An empty room is deleted: a new join finds nobody.
    const b2 = connect(tB);
    const wb2 = await b2.next((m) => m.type === 'welcome');
    eq('a room emptied and joined again starts empty', wb2.peers.map((q) => q.id), [wb2.id]);
    b2.close();

    const text = logged.join('\n');
    ok('no join token is ever written to the log', !text.includes(tA) && !text.includes(tB));
    ok('rooms are logged by tag', /room [0-9a-f]{6} /.test(text));

    for (const p of [g1, a1, a2]) p.close();
    await new Promise((r) => setTimeout(r, 150));
}

console.log('\nsignal-server: limits');
{
    // MAX_PEERS_PER_ROOM is 20 here.
    const t = (await openRoom(newSecret())).joinToken;
    const crowd = Array.from({ length: 20 }, () => connect(t));
    await Promise.all(crowd.map((p) => p.next((m) => m.type === 'welcome')));
    const late = connect(t);
    eq('the peer past a room\'s cap is refused', await late.closed, 4002);
    const other = connect(null);
    ok('and the global mesh is untouched by it',
        (await other.next((m) => m.type === 'welcome')).private === false);
    for (const p of crowd) p.close();
    other.close();
    await new Promise((r) => setTimeout(r, 150));

    // MAX_ROOMS is 3 private rooms.
    const held = [];
    for (let i = 0; i < 3; i++) {
        const p = connect((await openRoom(newSecret())).joinToken);
        await p.next((m) => m.type === 'welcome');
        held.push(p);
    }
    const fourth = connect((await openRoom(newSecret())).joinToken);
    eq('a room past the server\'s cap is refused', await fourth.closed, 4002);
    const existing = connect(null);
    ok('while the global mesh still takes joins',
        (await existing.next((m) => m.type === 'welcome')).private === false);
    for (const p of [...held, existing]) p.close();
    await new Promise((r) => setTimeout(r, 150));
}

console.log('\nsignal-server: chats at once');
{
    const isChat = (m) => m.type === 'chat';
    // One chat-start and its answer. Answers are matched in order, so each
    // call waits for a `chat` it has not seen yet.
    const ask = async (p) => {
        const seen = p.msgs.filter(isChat).length;
        p.send({ type: 'chat-start' });
        return p.next((m) => isChat(m) && p.msgs.filter(isChat).indexOf(m) === seen);
    };
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

    // MAX_CHATS is 2 in the global mesh.
    const [a, b, c] = [connect(null), connect(null), connect(null)];
    const welcome = await a.next((m) => m.type === 'welcome');
    await Promise.all([b, c].map((p) => p.next((m) => m.type === 'welcome')));
    eq('the welcome gives the global mesh\'s limit', welcome.maxChats, 2);
    eq('two replies may start', [(await ask(a)).ok, (await ask(b)).ok], [true, true]);
    eq('a third is refused, with the limit', await ask(c), { type: 'chat', ok: false, max: 2 });
    ok('asking again while seated is fine and takes no second seat',
        (await ask(a)).ok === true && (await ask(c)).ok === false);
    a.send({ type: 'chat-end' });
    await sleep(50);
    ok('a seat given back is free for the next reply', (await ask(c)).ok === true);
    b.close();
    await sleep(100);
    ok('leaving frees a seat too', (await ask(a)).ok === true);
    await sleep(400);
    const fresh = connect(null);
    await fresh.next((m) => m.type === 'welcome');
    ok('a seat never given back is freed after the lease', (await ask(fresh)).ok === true);
    for (const p of [a, c, fresh]) p.close();
    await sleep(150);

    // A private mesh's limit is its creator's, capped at MAX_PRIVATE_CHATS (3).
    const t1 = (await openRoom(newSecret())).joinToken;
    const owner = connect(t1, { chats: 1 });
    eq('a private mesh takes its creator\'s limit',
        (await owner.next((m) => m.type === 'welcome')).maxChats, 1);
    const guest = connect(t1, { chats: 5 });
    eq('and a later join cannot change it', (await guest.next((m) => m.type === 'welcome')).maxChats, 1);
    eq('which holds it to one reply at once', [(await ask(owner)).ok, (await ask(guest)).ok], [true, false]);
    for (const p of [owner, guest]) p.close();
    await sleep(150);

    const over = connect((await openRoom(newSecret())).joinToken, { chats: 9 });
    eq('a limit above the server\'s cap is clamped to it',
        (await over.next((m) => m.type === 'welcome')).maxChats, 3);
    const none = connect((await openRoom(newSecret())).joinToken);
    eq('no limit asked for gives the server\'s cap',
        (await none.next((m) => m.type === 'welcome')).maxChats, 3);
    const global = connect(null, { chats: 9 });
    eq('and the global mesh ignores a join\'s limit',
        (await global.next((m) => m.type === 'welcome')).maxChats, 2);
    for (const p of [over, none, global]) p.close();
    await sleep(150);
}

console.log('\nsignal-server: people chatting');
{
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    // Send `msg` and wait for the next `type` message not seen before.
    const reply = async (p, msg, type) => {
        const seen = p.msgs.filter((m) => m.type === type).length;
        p.send(msg);
        return p.next((m) => m.type === type && p.msgs.filter((x) => x.type === type).indexOf(m) === seen);
    };
    const enter = (p, lend = false) => reply(p, { type: 'enter', lend }, 'entered');
    const ask = (p) => reply(p, { type: 'chat-start' }, 'chat');

    // MAX_PEOPLE is 3 in the global mesh.
    const ps = [connect(null), connect(null), connect(null), connect(null)];
    const welcomes = await Promise.all(ps.map((p) => p.next((m) => m.type === 'welcome')));
    eq('the welcome gives the limit on people', welcomes[0].maxPeople, 3);
    const [a, b, c, d] = ps;
    eq('three people may join', [(await enter(a)).ok, (await enter(b)).ok, (await enter(c)).ok],
        [true, true, true]);
    const turned = await enter(d);
    eq('a fourth is turned away, with the count', [turned.ok, turned.people, turned.maxPeople],
        [false, 3, 3]);
    const roster = await d.next((m) => m.type === 'roster' && m.people === 3);
    ok('and every roster carries the count', roster.maxPeople === 3);
    const refused = await ask(d);
    ok('a reply from someone without a spot is refused as full',
        refused.ok === false && refused.full === true);
    ok('a lender is let in without a spot', (await enter(d, true)).ok === true);
    eq('but is not counted', (await enter(a)).people, 3);

    d.send({ type: 'capacity', cap: 10 });
    await d.next((m) => m.type === 'assign' && m.lo != null);
    ok('but a lender still needs a spot to chat', (await ask(d)).full === true);

    a.close();
    await sleep(100);
    const e = connect(null);
    await e.next((m) => m.type === 'welcome');
    ok('leaving frees a spot', (await enter(e)).ok === true);

    // PEOPLE_IDLE_MS is 400; b and c have sent nothing since joining.
    const idle = await b.next((m) => m.type === 'idle');
    ok('an idle person is told their spot was freed', idle.type === 'idle');
    await c.next((m) => m.type === 'idle');
    ok('and a message after that takes a spot again if there is room', (await ask(b)).ok === true);
    b.send({ type: 'chat-end' });

    const t = (await openRoom(newSecret())).joinToken;
    const priv = connect(t);
    eq('a private mesh has no limit on people', (await priv.next((m) => m.type === 'welcome')).maxPeople, null);
    const enteredPriv = await enter(priv);
    eq('entering a private mesh succeeds and reports an accurate people count',
        [enteredPriv.ok, enteredPriv.people, enteredPriv.maxPeople], [true, 1, null]);
    ok('chatting in a private mesh works', (await ask(priv)).ok === true);
    priv.send({ type: 'chat-end' });
    // Wait past PEOPLE_IDLE_MS (400 ms): private rooms must never emit idle evictions.
    await sleep(600);
    eq('a private mesh never sends idle eviction notices',
        priv.msgs.filter((m) => m.type === 'idle').length, 0);
    eq('and keeps the peer counted after idleMs elapses', (await enter(priv)).people, 1);
    for (const p of [b, c, d, e, priv]) p.close();
    await sleep(150);
}

console.log('\nsignal-server: chats in memory');
{
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    const welcomed = async (p) => (await p.next((m) => m.type === 'welcome')).sessions;

    // MESH_SESSIONS is 6, MAX_PRIVATE_SESSIONS 12.
    const g = connect(null, { sessions: 20 });
    eq('the welcome gives the global mesh\'s number, whatever the join asks', await welcomed(g), 6);

    const t1 = (await openRoom(newSecret())).joinToken;
    const owner = connect(t1, { sessions: 10 });
    eq('a private mesh takes its creator\'s number', await welcomed(owner), 10);
    const guest = connect(t1, { sessions: 2 });
    eq('and a later join cannot change it', await welcomed(guest), 10);

    for (const p of [g, owner, guest]) p.close();
    await sleep(150);

    // One private mesh at a time: the suite's MAX_ROOMS is 3.
    const alone = async (extra) => {
        const p = connect((await openRoom(newSecret())).joinToken, extra);
        const n = await welcomed(p);
        p.close();
        await sleep(150);
        return n;
    };
    eq('a number above the cap is clamped to it', await alone({ sessions: 40 }), 12);
    eq('none asked for gives MESH_SESSIONS', await alone({}), 6);
    eq('a non-integer is ignored', await alone({ sessions: 2.5 }), 6);
    eq('and so is zero', await alone({ sessions: 0 }), 6);
}

console.log('\nsignal-server: shared prefix slots');
{
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    const welcomed = async (p) => (await p.next((m) => m.type === 'welcome')).snaps;

    // MESH_SNAPS is 5, MAX_PRIVATE_SNAPS 9. These travel exactly as `sessions`
    // does: the creator's join fixes them, the welcome brings them back, and a
    // peer sizes its Runner's snapshot pool with them once.
    const g = connect(null, { snaps: 7 });
    eq('the welcome gives the global mesh\'s number, whatever the join asks', await welcomed(g), 5);

    const t1 = (await openRoom(newSecret())).joinToken;
    const owner = connect(t1, { snaps: 8 });
    eq('a private mesh takes its creator\'s number', await welcomed(owner), 8);
    const guest = connect(t1, { snaps: 2 });
    eq('and a later join cannot change it', await welcomed(guest), 8);

    for (const p of [g, owner, guest]) p.close();
    await sleep(150);

    // One private mesh at a time: the suite's MAX_ROOMS is 3.
    const alone = async (extra) => {
        const p = connect((await openRoom(newSecret())).joinToken, extra);
        const n = await welcomed(p);
        p.close();
        await sleep(150);
        return n;
    };
    eq('a number above the cap is clamped to it', await alone({ snaps: 40 }), 9);
    // Not SNAP_SLOTS: an operator who raises MESH_SNAPS means it for the
    // private meshes on that server too, or the two silently disagree.
    eq('none asked for gives MESH_SNAPS', await alone({}), 5);
    eq('a non-integer is ignored', await alone({ snaps: 2.5 }), 5);
    eq('and so is zero', await alone({ snaps: 0 }), 5);
}

console.log('\nsignal-server: the model a private cluster runs');
{
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    const welcome = (p) => p.next((m) => m.type === 'welcome');
    const secret = newSecret();

    // One private mesh at a time: the suite's MAX_ROOMS is 3.
    const small = await openRoom(secret, { model: 'test-small' });
    const a = connect(small.joinToken, { model: 'test-small' });
    const wa = await welcome(a);
    eq('a link naming a model gets its depth', wa.blocks, 6);
    eq('and its positions', wa.positions, 8);
    eq('and its weights', wa.weightsUrl, '/weights/small');
    eq('and its id', wa.model, 'test-small');
    const b = connect(small.joinToken, { model: 'test-small' });
    eq('a second tab with the same link joins it', (await welcome(b)).blocks, 6);
    const wrong = connect(small.joinToken, { model: 'test-big' });
    eq('the same token with another model is refused', await wrong.closed, 4003);

    const big = await openRoom(secret, { model: 'test-big' });
    ok('the model is part of the join token', big.joinToken !== small.joinToken);
    const c = connect(big.joinToken, { model: 'test-big' });
    const wc = await welcome(c);
    eq('so the same secret with another model is another room', wc.blocks, 40);
    eq('with that model\'s weights', wc.weightsUrl, '/weights/big');
    for (const p of [a, b, c]) p.close();
    await sleep(150);

    // A restart forgets every room. The first tab back recreates its room
    // from its link, so the model survives.
    const again = connect(small.joinToken, { model: 'test-small' });
    eq('a room recreated from its link runs the link\'s model', (await welcome(again)).blocks, 6);
    again.close();
    await sleep(150);

    const legacy = connect((await openRoom(newSecret())).joinToken);
    const wl = await welcome(legacy);
    eq('a link with no model runs the global mesh\'s', wl.blocks, 30);
    eq('with no model id', wl.model, null);
    legacy.close();
    await sleep(150);

    const unknown = connect((await openRoom(newSecret(), { model: 'nope' })).joinToken, { model: 'nope' });
    eq('a model the server does not offer is refused', await unknown.closed, 4003);
    const odd = connect((await openRoom(newSecret())).joinToken, { model: { id: 'test-small' } });
    eq('and so is a model that is not a string', await odd.closed, 4003);
    await sleep(150);
}

console.log('\nsignal-server: crash-vector hardening');
{
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

    // 1. Oversized frame (> 64 KiB maxPayload) must not crash the server.
    {
        const ws = new WS('ws://localhost:8099');
        const code = await new Promise((resolve) => {
            ws.on('open', () => ws.send('x'.repeat(70 * 1024)));
            ws.on('error', () => {});
            ws.on('close', (c) => resolve(c));
        });
        ok('an oversized frame closes the client without crashing the server', code === 1009 || code === 1006, String(code));
    }

    // 2. Oversized non-integer protocol version must not throw RangeError on ws.close().
    {
        const ws = new WS('ws://localhost:8099');
        const res = await new Promise((resolve) => {
            ws.on('open', () => ws.send(JSON.stringify({ type: 'join', v: 'x'.repeat(200), room: null })));
            ws.on('error', () => {});
            ws.on('close', (code, reason) => resolve({ code, reason: reason.toString('utf8') }));
        });
        ok('an oversized protocol version closes cleanly with <= 123-byte reason',
            res.code === 4001 && Buffer.byteLength(res.reason, 'utf8') <= 123 && res.reason.includes('invalid'),
            JSON.stringify(res));
    }

    // 3. Malformed model refs matching isModelRef must be refused cleanly, not throw.
    for (const badModel of ['hf:bad', 'raw:http://[']) {
        const p = connect((await openRoom(newSecret())).joinToken, { model: badModel });
        eq(`malformed model ref "${badModel}" closes with CLOSE_MODEL`, await p.closed, 4003);
    }

    // Confirm the server is still healthy after all three attack vectors.
    const probe = connect((await openRoom(newSecret())).joinToken);
    const wp = await probe.next((m) => m.type === 'welcome');
    ok('server stays alive and serves new joins after malformed frames', wp.private === true);
    probe.close();
    await sleep(150);
}

// --- Mesh: which mesh it joins, and what it passes to WebRTC ---
//
// Uses a WebSocket the test controls and an RTCPeerConnection that records
// what it is given. The tests check what net.js does with incoming messages,
// not whether WebRTC works.

{
    class FakeWS extends EventTarget {
        static all = [];
        constructor(url) { super(); this.url = url; this.readyState = 0; this.sent = []; FakeWS.all.push(this); }
        send(d) { this.sent.push(JSON.parse(d)); }
        close(code = 1000) {
            if (this.readyState === 3) return;
            this.readyState = 3;
            this.dispatchEvent(Object.assign(new Event('close'), { code }));
        }
        open() { this.readyState = 1; this.dispatchEvent(new Event('open')); }
        deliver(m) { this.dispatchEvent(Object.assign(new Event('message'), { data: JSON.stringify(m) })); }
    }
    class FakePC extends EventTarget {
        static all = [];
        constructor(config) { super(); this.config = config; this.remote = []; this.iceGatheringState = 'complete';
                        this.connectionState = 'new'; FakePC.all.push(this); }
        createDataChannel() { return Object.assign(new EventTarget(), { readyState: 'connecting' }); }
        // Every kind of candidate, as a browser that ignored the policy would
        // gather them. Only the relay line may be sent.
        async createOffer() {
            return { type: 'offer', sdp: ['v=0 offer',
                'a=candidate:1 1 udp 2122260223 192.168.1.20 51000 typ host generation 0',
                'a=candidate:2 1 udp 1686052607 81.2.3.4 51000 typ srflx raddr 192.168.1.20 rport 51000',
                'a=candidate:3 1 udp 41885439 104.30.1.1 3478 typ relay raddr 81.2.3.4 rport 51000',
                'a=end-of-candidates', ''].join('\r\n') };
        }
        async createAnswer() { return { type: 'answer', sdp: 'v=0 answer' }; }
        async setLocalDescription(d) { this.localDescription = d; }
        async setRemoteDescription(d) { this.remote.push(d); }
        close() { this.connectionState = 'closed'; }
    }
    const was = { ws: globalThis.WebSocket, pc: globalThis.RTCPeerConnection };
    globalThis.WebSocket = FakeWS;
    globalThis.RTCPeerConnection = FakePC;
    const tick = (ms = 20) => new Promise((r) => setTimeout(r, ms));
    const welcome = (id, priv, peers = []) =>
        ({ type: 'welcome', id, blocks: 30, positions: 32, minBlocks: 10, private: priv, peers });

    console.log('\nMesh: join');
    const secret = newSecret();
    const room = await openRoom(secret);
    const twin = await openRoom(secret);
    const stranger = await openRoom(newSecret());

    const m = new Mesh({ room });
    let ws = FakeWS.all.at(-1);
    ws.open();
    eq('the first frame on the socket is the join, with the room\'s token',
        ws.sent[0], { type: 'join', v: PROTOCOL, room: room.joinToken });
    ok('and the secret itself is never sent', !JSON.stringify(ws.sent).includes(secret));
    ws.deliver(welcome(5, true));
    await m.ready;
    ok('a private welcome for a private room is accepted', m.id === 5 && !m.refused);

    console.log('\nMesh: offers and answers carry the room\'s seal');
    const sdp = { type: 'offer', sdp: 'v=0 from 2' };
    ws.deliver({ type: 'offer', from: 2, sdp });
    await tick();
    eq('an unsealed offer never reaches the RTCPeerConnection',
        FakePC.all.flatMap((pc) => pc.remote).length, 0);
    eq('and is counted', m.authFailures, 1);

    ws.deliver({ type: 'offer', from: 2, ...(await stranger.seal({ kind: 'offer', from: 2, to: 5, sdp })) });
    await tick();
    eq('nor does one sealed by another mesh', FakePC.all.flatMap((pc) => pc.remote).length, 0);

    ws.deliver({ type: 'offer', from: 2, ...(await twin.seal({ kind: 'offer', from: 2, to: 9, sdp })) });
    await tick();
    eq('nor one sealed for a different recipient', FakePC.all.flatMap((pc) => pc.remote).length, 0);
    eq('three refused so far', m.authFailures, 3);

    ws.deliver({ type: 'offer', from: 2, ...(await twin.seal({ kind: 'offer', from: 2, to: 5, sdp })) });
    await tick();
    eq('an offer sealed by a peer with the same invite is taken',
        FakePC.all.flatMap((pc) => pc.remote), [sdp]);
    const reply = ws.sent.find((x) => x.type === 'signal' && x.kind === 'answer');
    ok('and the answer goes back sealed, verifiable by that peer',
        reply && await twin.verify({ kind: 'answer', from: 5, to: 2, sdp: reply.sdp, mac: reply.mac }));
    ok('and not by anyone else',
        reply && !(await stranger.verify({ kind: 'answer', from: 5, to: 2, sdp: reply.sdp, mac: reply.mac })));

    // This tab offers to a higher id: peer 9 holds the entry point.
    ws.deliver({ type: 'roster', peers: [{ id: 5, lo: null, hi: null, ready: false },
                                          { id: 9, lo: 0, hi: 32, have: 32, ready: true }] });
    await tick();
    const offer = ws.sent.find((x) => x.type === 'signal' && x.kind === 'offer' && x.to === 9);
    ok('an offer this tab makes is sealed',
        offer && await twin.verify({ kind: 'offer', from: 5, to: 9, sdp: offer.sdp, mac: offer.mac }));
    const pc9 = m.links.get(9)?.pc;
    const answer = { type: 'answer', sdp: 'v=0 from 9' };
    ws.deliver({ type: 'answer', from: 9, sdp: answer });
    await tick();
    eq('an unsealed answer is not applied', pc9.remote.length, 0);
    ws.deliver({ type: 'answer', from: 9, ...(await twin.seal({ kind: 'answer', from: 9, to: 5, sdp: answer })) });
    await tick();
    eq('a sealed one is', pc9.remote, [answer]);

    console.log('\nMesh: relay only');
    ok('every link asks the browser for relay candidates only',
        FakePC.all.length > 0 && FakePC.all.every((pc) => pc.config.iceTransportPolicy === 'relay'));
    ok('an offer leaves with no host or server-reflexive candidate',
        !/typ host|typ srflx|192\.168\.1\.20 51000 typ|81\.2\.3\.4 51000 typ/.test(offer.sdp.sdp), offer?.sdp?.sdp);
    ok('but keeps the relay candidate', / typ relay /.test(offer.sdp.sdp));
    ok('and the seal covers the SDP actually sent', await twin.verify(
        { kind: 'offer', from: 5, to: 9, sdp: offer.sdp, mac: offer.mac }));
    ok('the relay is noticed when the welcome brings TURN',
        hasTurn([{ urls: 'stun:x' }, { urls: ['turn:turn.cloudflare.com:3478?transport=udp', 'turns:t:443'] }]));
    ok('and its absence when it only brings STUN', !hasTurn([{ urls: 'stun:stun.l.google.com:19302' }]));
    ok('which the Mesh reports', m.relay === false && m.relayOnly === true);
    {
        const direct = new Mesh({ relayOnly: false });
        const s1 = FakeWS.all.at(-1);
        s1.open();
        s1.deliver({ ...welcome(3, false), peers: [{ id: 3, lo: null, hi: null, ready: false },
                                                   { id: 4, lo: 0, hi: 32, have: 32, ready: true }] });
        await tick();
        const o = s1.sent.find((x) => x.type === 'signal' && x.kind === 'offer');
        ok('?direct=1 lets the browser use every route', FakePC.all.at(-1).config.iceTransportPolicy === 'all');
        ok('and sends the SDP untouched', / typ host /.test(o?.sdp?.sdp ?? ''));
        direct.stop();
    }

    console.log('\nMesh: a reconnect joins the same mesh');
    const before = FakeWS.all.length;
    ws.close(1006);
    await tick(1100);                    // RECONNECT_MIN_MS
    ok('a dropped socket is reopened', FakeWS.all.length === before + 1);
    ws = FakeWS.all.at(-1);
    ws.open();
    eq('and its first frame is the same join', ws.sent[0], { type: 'join', v: PROTOCOL, room: room.joinToken });
    m.stop();

    {
        // The link's model goes with every join, so after a server restart
        // the first tab back recreates the room with it.
        const withModel = await openRoom(newSecret(), { model: 'qwen3.5-4b' });
        const p = new Mesh({ room: withModel });
        const s1 = FakeWS.all.at(-1);
        s1.open();
        eq('a link with a model sends it in the join', s1.sent[0],
            { type: 'join', v: PROTOCOL, room: withModel.joinToken, model: 'qwen3.5-4b' });
        p.stop();
        const cli = new Mesh({ room, client: 'clusterchat/0.1.0' });
        const s2 = FakeWS.all.at(-1);
        s2.open();
        eq('a client that names itself says so in the join', s2.sent[0],
            { type: 'join', v: PROTOCOL, room: room.joinToken, client: 'clusterchat/0.1.0' });
        cli.stop();
    }
    {
        const gpu = new Mesh({ room, ran: () => 18402 });
        const s = FakeWS.all.at(-1);
        s.open();
        gpu.stop();
        eq('leaving, a peer tells the server how many tokens its GPU ran', s.sent.at(-1), { type: 'ran', n: 18402 });
        const idle = new Mesh({ room, ran: () => 0 });
        const t = FakeWS.all.at(-1);
        t.open();
        idle.stop();
        ok('and a peer that ran nothing says nothing', !t.sent.some((m) => m.type === 'ran'));
    }

    console.log('\nMesh: fails closed');
    {
        const p = new Mesh({ room });
        const s1 = FakeWS.all.at(-1);
        s1.open();
        s1.deliver(welcome(1, false));
        let why = null;
        await p.ready.catch((e) => { why = e.message; });
        ok('a private tab put in the global mesh does not join', /did not put this tab/.test(why ?? ''), `${why}`);
        ok('and says so', !!p.refused);
        const n = FakeWS.all.length;
        await tick(1200);
        eq('and does not reconnect', FakeWS.all.length, n);
    }
    {
        const p = new Mesh({});
        const s1 = FakeWS.all.at(-1);
        s1.open();
        eq('a global tab sends a join with no room', s1.sent[0], { type: 'join', v: PROTOCOL, room: null });
        s1.deliver(welcome(1, true));
        let why = null;
        await p.ready.catch((e) => { why = e.message; });
        ok('and refuses a private welcome it did not ask for', /did not ask for/.test(why ?? ''), `${why}`);
    }
    {
        const p = new Mesh({ room });
        const s1 = FakeWS.all.at(-1);
        s1.open();
        s1.close(4002);
        let why = null;
        await p.ready.catch((e) => { why = e.message; });
        eq('a full mesh is reported', why, 'this cluster is full');
        const n = FakeWS.all.length;
        await tick(1200);
        eq('and not retried', FakeWS.all.length, n);
    }
    {
        const p = new Mesh({ fullRetry: 300 });
        const s1 = FakeWS.all.at(-1);
        s1.open();
        s1.close(4002);
        await tick(50);
        ok('a public tab turned away at the limit waits as full', p.full && !p.refused);
        const n = FakeWS.all.length;
        await tick(400);
        eq('and tries again', FakeWS.all.length, n + 1);
        const s2 = FakeWS.all.at(-1);
        s2.open();
        s2.deliver(welcome(2, false));
        await p.ready;
        ok('and is no longer full once welcomed', !p.full);
        p.stop();
    }

    // A spectator's only link, to the one holder of position 0, fails ICE.
    // Only #sync re-offers, and in a quiet mesh no roster arrives to trigger
    // it, so the retry timer must. Roles alternate on open failures (attempt 0:
    // lower id, attempt 1: higher id, ...), and a previously-open link that
    // drops re-offers immediately on whichever side noticed it.
    console.log('\nMesh: a failed link heals without a roster change');
    const hub = { id: 9, lo: 0, hi: 32, have: 32, ready: true };
    const fail = (pc) => { pc.connectionState = 'failed'; pc.dispatchEvent(new Event('connectionstatechange')); };
    const openLink = (link) => { link.ch.readyState = 'open'; link.ch.dispatchEvent(new Event('open')); };
    {
        // Backoff when a previously-open link drops repeatedly, and reset on open.
        const p = new Mesh({ linkRetry: [50, 400], linkOpen: 60_000 });
        const s = FakeWS.all.at(-1);
        s.open();
        s.deliver(welcome(5, false, [{ id: 5, lo: null, hi: null, ready: false }, hub]));
        await p.ready;
        await tick();
        const offers = () => s.sent.filter((x) => x.type === 'signal' && x.kind === 'offer' && x.to === 9).length;
        eq('a spectator offers the hub a link', offers(), 1);

        // Open failure: lower id drops the dead link after backoff and waits
        // for the higher id's turn (attempt 1); if the higher id's offer also
        // fails, the lower id offers again on attempt 2 with doubled backoff.
        const pc1 = p.links.get(9).pc;
        fail(pc1);
        await tick(20);
        eq('a failed link is not offered again at once', offers(), 1);
        await tick(60);
        ok('after backoff, the dead link is closed and lower id yields to higher id\'s turn',
            !p.links.has(9) && pc1.connectionState === 'closed' && offers() === 1);

        // Higher id offers on attempt 1; lower id answers it, then it also fails.
        s.deliver({ type: 'offer', from: 9, sdp: { type: 'offer', sdp: 'v=0 from 9' } });
        await tick();
        const pc2 = p.links.get(9)?.pc;
        ok('lower id accepts the higher id\'s offer on attempt 1', !!pc2 && !p.links.get(9).offerer);
        fail(pc2);
        await tick(70);
        eq('a second failure waits longer (doubled backoff)', offers(), 1);
        await tick(60);
        eq('and after doubled backoff, lower id offers again on attempt 2', offers(), 2);
        ok('on a new connection, the dead one closed',
            p.links.get(9).pc !== pc2 && pc2.connectionState === 'closed');

        // Once a link opens, backoff resets and a drop re-offers after first backoff.
        const up = p.links.get(9);
        openLink(up);
        fail(up.pc);
        await tick(80);
        eq('a link that opened starts the backoff over and re-offers', offers(), 3);
        p.stop();
    }
    {
        // An offer or answer lost while the socket was down: no failure event
        // fires, and the link never opens. After openTimer + backoff + waitTimer
        // (linkOpen), the lower id advances back to its own turn and re-offers.
        const p = new Mesh({ linkRetry: [30, 400], linkOpen: 50 });
        const s = FakeWS.all.at(-1);
        s.open();
        s.deliver(welcome(6, false, [{ id: 6, lo: null, hi: null, ready: false }, hub]));
        await p.ready;
        await tick();
        const offers = () => s.sent.filter((x) => x.type === 'signal' && x.kind === 'offer' && x.to === 9).length;
        await tick(180);
        eq('a link that never opens is offered again even if the higher id never answers', offers(), 2);
        p.stop();
    }
    {
        // Higher id: answers on attempt 0; after open failure, takes attempt 1
        // and offers itself. If the lower id also offers simultaneously (glare),
        // the higher id is polite and yields to the lower id's offer.
        const p = new Mesh({ linkRetry: [30, 400], linkOpen: 60_000 });
        const s = FakeWS.all.at(-1);
        s.open();
        s.deliver(welcome(12, false, [{ id: 12, lo: null, hi: null, ready: false }, hub]));
        await p.ready;
        await tick();
        const offers = () => s.sent.filter((x) => x.type === 'signal' && x.kind === 'offer' && x.to === 9).length;
        eq('on initial join, the higher id waits and does not offer immediately', offers(), 0);
        s.deliver({ type: 'offer', from: 9, sdp: { type: 'offer', sdp: 'v=0 from 9' } });
        await tick();
        const pc1 = p.links.get(9)?.pc;
        ok('the higher id answers the hub\'s offer', !!pc1);
        fail(pc1);
        await tick(60);
        ok('after failure + backoff, the higher id drops the dead link and offers itself',
            offers() === 1 && pc1.connectionState === 'closed' && p.links.get(9)?.offerer === true);
        const pc2 = p.links.get(9).pc;
        // Simultaneous glare: lower id's offer arrives while higher id's offer is unanswered.
        s.deliver({ type: 'offer', from: 9, sdp: { type: 'offer', sdp: 'v=0 again' } });
        await tick();
        ok('in glare, the higher id is polite and takes the lower id\'s offer',
            !!p.links.get(9) && p.links.get(9).pc !== pc2 && p.links.get(9).offerer === false
            && pc2.connectionState === 'closed');
        p.stop();
    }
    {
        // Higher id wait fallback: if the lower id's initial offer never arrives
        // within linkOpen, the higher id takes over and offers.
        const p = new Mesh({ linkRetry: [30, 400], linkOpen: 50 });
        const s = FakeWS.all.at(-1);
        s.open();
        s.deliver(welcome(12, false, [{ id: 12, lo: null, hi: null, ready: false }, hub]));
        await p.ready;
        const offers = () => s.sent.filter((x) => x.type === 'signal' && x.kind === 'offer' && x.to === 9).length;
        eq('higher id waits at first', offers(), 0);
        await tick(90);
        eq('and offers itself once linkOpen elapses without an offer', offers(), 1);
        p.stop();
    }
    {
        // Lower id glare vs post-answer replacement, plus unsealed-offer safety.
        const p = new Mesh({ room, linkRetry: [30, 400], linkOpen: 60_000 });
        const s = FakeWS.all.at(-1);
        s.open();
        s.deliver(welcome(5, true, [{ id: 5, lo: null, hi: null, ready: false }, hub]));
        await p.ready;
        await tick();
        const pc1 = p.links.get(9)?.pc;
        ok('lower id starts an outgoing offer', !!pc1 && p.links.get(9).offerer === true);

        // Unsealed offer from higher id is rejected and does not touch pc1.
        const badSdp = { type: 'offer', sdp: 'v=0 forged from 9' };
        s.deliver({ type: 'offer', from: 9, sdp: badSdp });
        await tick();
        ok('an unsealed offer from a higher id is dropped without closing the link',
            p.links.get(9)?.pc === pc1 && p.authFailures === 1);

        // Sealed simultaneous offer from higher id while lower id's offer is unanswered:
        // lower id is impolite and keeps its own offer.
        const glareSdp = { type: 'offer', sdp: 'v=0 glare from 9' };
        s.deliver({ type: 'offer', from: 9, ...(await twin.seal({ kind: 'offer', from: 9, to: 5, sdp: glareSdp })) });
        await tick();
        ok('in glare, the lower id is impolite and keeps its pending offer',
            p.links.get(9)?.pc === pc1 && p.links.get(9).offerer === true);

        // Once lower id receives an answer, a subsequent sealed offer from higher id
        // is strictly newer (e.g. higher id failed/dropped) and replaces pc1.
        const ansSdp = { type: 'answer', sdp: 'v=0 ans from 9' };
        s.deliver({ type: 'answer', from: 9, ...(await twin.seal({ kind: 'answer', from: 9, to: 5, sdp: ansSdp })) });
        await tick();
        const retrySdp = { type: 'offer', sdp: 'v=0 retry from 9' };
        s.deliver({ type: 'offer', from: 9, ...(await twin.seal({ kind: 'offer', from: 9, to: 5, sdp: retrySdp })) });
        await tick();
        ok('after its offer was answered, the lower id accepts a newer offer from the higher id',
            p.links.get(9)?.pc !== pc1 && p.links.get(9)?.offerer === false && pc1.connectionState === 'closed');
        p.stop();
    }
    {
        // One-sided drop of an already-opened link on the higher id heals in one backoff.
        const p = new Mesh({ linkRetry: [30, 400], linkOpen: 60_000 });
        const s = FakeWS.all.at(-1);
        s.open();
        s.deliver(welcome(12, false, [{ id: 12, lo: null, hi: null, ready: false }, hub]));
        await p.ready;
        s.deliver({ type: 'offer', from: 9, sdp: { type: 'offer', sdp: 'v=0 from 9' } });
        await tick();
        const ch = { readyState: 'open', addEventListener: (t, fn) => { ch._[t] = fn; }, _: {} };
        const link = p.links.get(9);
        link.pc.dispatchEvent(Object.assign(new Event('datachannel'), { channel: ch }));
        ch._.open();
        const offers = () => s.sent.filter((x) => x.type === 'signal' && x.kind === 'offer' && x.to === 9).length;
        fail(link.pc);
        await tick(60);
        eq('higher id re-offers after one backoff when an opened link drops', offers(), 1);
        p.stop();
    }
    {
        // Two-peer end-to-end role flip: attempt 0 (lower id offers) fails ICE,
        // attempt 1 flips so higher id offers and lower id answers cleanly.
        const entry = { id: 1, lo: 0, hi: 3, have: 3, ready: true };
        const worker = { id: 15, lo: 3, hi: 9, have: 9, ready: true };
        const roster = [entry, worker];
        const low = new Mesh({ linkRetry: [30, 400], linkOpen: 60_000 });
        const sLow = FakeWS.all.at(-1);
        const high = new Mesh({ linkRetry: [30, 400], linkOpen: 60_000 });
        const sHigh = FakeWS.all.at(-1);
        const relay = (fromId, fromWs, toWs) => {
            const orig = fromWs.send.bind(fromWs);
            fromWs.send = (raw) => {
                orig(raw);
                const m = JSON.parse(raw);
                if (m.type === 'signal') toWs.deliver({ type: m.kind, from: fromId, sdp: m.sdp, ...(m.mac != null && { mac: m.mac }) });
            };
        };
        relay(1, sLow, sHigh);
        relay(15, sHigh, sLow);
        sLow.open();
        sHigh.open();
        sLow.deliver(welcome(1, false, roster));
        sHigh.deliver(welcome(15, false, roster));
        await Promise.all([low.ready, high.ready]);
        await tick();
        ok('attempt 0: lower id (entry) offers and higher id (restarted worker) answers',
            low.links.get(15)?.offerer === true && high.links.get(1)?.offerer === false);
        // Simulate asymmetric NAT: attempt 0 fails on both ends.
        fail(low.links.get(15).pc);
        fail(high.links.get(1).pc);
        await tick(80);
        ok('attempt 1: roles flip so higher id offers and lower id answers',
            high.links.get(1)?.offerer === true && low.links.get(15)?.offerer === false
            && high.links.get(1)?.answered === true);
        low.stop();
        high.stop();
    }
    globalThis.WebSocket = was.ws;
    globalThis.RTCPeerConnection = was.pc;
}

// --- A private link that names no model runs the global mesh's checkpoint ---
//
// LEGACY_MODEL is the id of the checkpoint the global mesh runs, and a link
// naming it is written without a model (web/room.js). So a private room with
// no model must run exactly what WEIGHTS_URL, MANIFEST, N_LAYER and MIN_BLOCKS
// say, not what the checkpoint file's `models` entry for that id says. Needs
// its own server, because those are read once at import, so this spawns one.
console.log('\na private link with no model runs the checkpoint the server runs');
{
    const { spawn } = await import('node:child_process');
    const { mkdtempSync, mkdirSync, writeFileSync } = await import('node:fs');
    const { tmpdir } = await import('node:os');
    const { join } = await import('node:path');
    const { LEGACY_MODEL } = await import('../web/room.js');

    const dir = mkdtempSync(join(tmpdir(), 'clusterchat-legacy-'));
    const mf = (model, n_layer) => ({ model, n_layer, hidden: 256, n_head: 4, n_kv_head: 2,
        head_dim: 64, ffn: 512, vocab: 1000, n_pos: 262144, dtype: 'f16' });
    // `ran` is what the server is told to run; `listed` is what the file's
    // entry for LEGACY_MODEL points at. They differ on purpose: that is the
    // shape of every test run and of a self-hosted server pointing at a local
    // conversion, and the two manifests differ in depth so the geometry says
    // which one was picked.
    for (const [d, m] of [['ran', mf('the-one-it-runs', 12)], ['listed', mf('the-one-listed', 40)]]) {
        mkdirSync(join(dir, 'weights', d), { recursive: true });
        writeFileSync(join(dir, 'weights', d, 'manifest.json'), JSON.stringify(m));
    }
    writeFileSync(join(dir, 'checkpoint.json'), JSON.stringify({
        url: '/weights/listed',
        models: [{ id: LEGACY_MODEL, name: 'Listed', url: '/weights/listed' }],
    }));

    const port = 8101;
    // The env the in-process server above was given is still set, and N_LAYER
    // and MANIFEST would both hide which manifest was read. MIN_BLOCKS stays,
    // at a value of this section's own, to show it reaches the private room.
    const env = { ...process.env, PORT: String(port), CHECKPOINT: join(dir, 'checkpoint.json'),
                  WEIGHTS_URL: '/weights/ran', MIN_BLOCKS: '2' };
    delete env.N_LAYER;
    delete env.MANIFEST;
    const proc = spawn('node', ['signal-server.js'], {
        cwd: new URL('..', import.meta.url).pathname,
        env,
        stdio: ['ignore', 'pipe', 'pipe'],
    });
    let out = '';
    proc.stdout.on('data', (d) => { out += d; });
    proc.stderr.on('data', (d) => { out += d; });
    try {
        for (let i = 0; i < 100 && !/signaling on/.test(out); i++) {
            await new Promise((r) => setTimeout(r, 50));
        }
        const welcome = (room) => new Promise((resolve, reject) => {
            const ws = new WS(`ws://localhost:${port}`);
            const t = setTimeout(() => { ws.close(); reject(new Error('no welcome')); }, 3000);
            ws.on('open', () => ws.send(JSON.stringify({ type: 'join', v: PROTOCOL, room })));
            ws.on('message', (d) => {
                const m = JSON.parse(d);
                if (m.type !== 'welcome') return;
                clearTimeout(t); ws.close(); resolve(m);
            });
            ws.on('error', reject);
        });

        const global = await welcome(null);
        eq('the global mesh runs WEIGHTS_URL, not the file\'s url', global.weightsUrl, '/weights/ran');
        eq('with that checkpoint\'s depth', global.blocks, 12);

        const token = (await openRoom(newSecret())).joinToken;
        const priv = await welcome(token);
        ok('a private room was opened', priv.private === true);
        // Before the fix these were '/weights/listed' and 40: the entry was
        // built from the file, so the room ran a different checkpoint than the
        // server, and a peer in it refused to boot on the wrong depth.
        eq('a private link naming no model runs the same checkpoint',
            priv.weightsUrl, '/weights/ran');
        eq('and is placed on that checkpoint\'s line', [priv.blocks, priv.positions], [12, 14]);
        eq('and takes MIN_BLOCKS, as the global mesh does', priv.minBlocks, 2);
        ok('the boot log says the entry is the global mesh\'s',
            /private model .*\(the global mesh's\)/.test(out), out.split('\n').slice(0, 6).join(' | '));
        ok('and warns that the file points somewhere else',
            /is not the checkpoint this server runs/.test(out), '');
    } finally {
        proc.kill('SIGKILL');
    }
}

// --- The public demo can run a catalog model of its own ---
//
// checkpoint.json's `demo` (or DEMO_MODEL) picks the model the global mesh
// runs, so the demo can be small while a private link naming no model keeps
// running `url`. A WEIGHTS_URL override ignores `demo`, so tests and
// self-hosted servers run the checkpoint they were pointed at.
console.log('\nthe public demo runs checkpoint.json\'s demo, DEMO_MODEL, or WEIGHTS_URL');
{
    const { spawn } = await import('node:child_process');
    const { mkdtempSync, mkdirSync, writeFileSync } = await import('node:fs');
    const { tmpdir } = await import('node:os');
    const { join } = await import('node:path');
    const { LEGACY_MODEL } = await import('../web/room.js');

    const dir = mkdtempSync(join(tmpdir(), 'clusterchat-demo-'));
    const mf = (model, n_layer) => ({ model, n_layer, hidden: 256, n_head: 4, n_kv_head: 2,
        head_dim: 64, ffn: 512, vocab: 1000, n_pos: 262144, dtype: 'f16' });
    for (const [d, m] of [['big', mf('the-big-one', 40)], ['small', mf('the-small-one', 12)]]) {
        mkdirSync(join(dir, 'weights', d), { recursive: true });
        writeFileSync(join(dir, 'weights', d, 'manifest.json'), JSON.stringify(m));
    }
    writeFileSync(join(dir, 'checkpoint.json'), JSON.stringify({
        url: '/weights/big', demo: 'small-m', demoSessions: 4, demoSnaps: 2,
        models: [{ id: LEGACY_MODEL, name: 'Big', url: '/weights/big' },
                 { id: 'small-m', name: 'Small', url: '/weights/small' }],
    }));

    // One server per case: the demo model is read once at import.
    const serve = async (port, extra, check) => {
        const env = { ...process.env, PORT: String(port), CHECKPOINT: join(dir, 'checkpoint.json'), ...extra };
        for (const k of ['N_LAYER', 'MANIFEST', 'MIN_BLOCKS', 'WEIGHTS_URL', 'DEMO_MODEL',
                         'DEMO_SESSIONS', 'DEMO_SNAPS', 'DEMO_CTX', 'MAX_PRIVATE_SESSIONS']) {
            if (!(k in extra)) delete env[k];
        }
        const proc = spawn('node', ['signal-server.js'], {
            cwd: new URL('..', import.meta.url).pathname, env, stdio: ['ignore', 'pipe', 'pipe'],
        });
        let out = '';
        proc.stdout.on('data', (d) => { out += d; });
        proc.stderr.on('data', (d) => { out += d; });
        try {
            for (let i = 0; i < 100 && !/signaling on/.test(out); i++) {
                await new Promise((r) => setTimeout(r, 50));
            }
            const welcome = (room) => new Promise((resolve, reject) => {
                const ws = new WS(`ws://localhost:${port}`);
                const t = setTimeout(() => { ws.close(); reject(new Error('no welcome')); }, 3000);
                ws.on('open', () => ws.send(JSON.stringify({ type: 'join', v: PROTOCOL, room })));
                ws.on('message', (d) => {
                    const m = JSON.parse(d);
                    if (m.type !== 'welcome') return;
                    clearTimeout(t); ws.close(); resolve(m);
                });
                ws.on('error', reject);
            });
            await check(welcome, () => out);
        } finally {
            proc.kill('SIGKILL');
        }
    };

    await serve(8111, { MESH_SESSIONS: '16' }, async (welcome, out) => {
        const global = await welcome(null);
        eq('the demo runs checkpoint.json\'s demo', global.weightsUrl, '/weights/small');
        eq('on that model\'s line', [global.blocks, global.positions], [12, 14]);
        eq('and still says it is the global mesh (no model id)', global.model, null);
        eq('and uses demoSessions and demoSnaps', [global.sessions, global.snaps], [4, 2]);
        const priv = await welcome((await openRoom(newSecret())).joinToken);
        eq('a private link naming no model still runs url', priv.weightsUrl, '/weights/big');
        eq('with its depth', priv.blocks, 40);
        eq('and keeps MESH_SESSIONS for private clusters', priv.sessions, 16);
        ok('the boot log names the demo model', /public demo: small-m \(\/weights\/small\)/.test(out()), out());
        ok('and the signaling line describes it', /signaling on .*the-small-one, 12 blocks/.test(out()), out());
    });

    await serve(8112, { MESH_SESSIONS: '16', DEMO_MODEL: LEGACY_MODEL }, async (welcome, out) => {
        const global = await welcome(null);
        eq('DEMO_MODEL overrides the file', global.weightsUrl, '/weights/big');
        eq('with the global checkpoint\'s depth', global.blocks, 40);
        eq('and falls back to MESH_SESSIONS when not on the file\'s demo', global.sessions, 16);
        ok('the boot log says where it came from', /public demo: .*from DEMO_MODEL/.test(out()), out());
    });

    await serve(8113, { DEMO_MODEL: 'nope' }, async (welcome, out) => {
        const global = await welcome(null);
        eq('an unknown DEMO_MODEL falls back to the global checkpoint', global.weightsUrl, '/weights/big');
        ok('and warns', /demo model "nope"/.test(out()), out());
    });

    await serve(8114, { WEIGHTS_URL: '/weights/big' }, async (welcome) => {
        const global = await welcome(null);
        eq('a WEIGHTS_URL override ignores checkpoint.json\'s demo', global.weightsUrl, '/weights/big');
    });

    await serve(8115, { WEIGHTS_URL: '/weights/big', DEMO_MODEL: 'small-m' }, async (welcome) => {
        const global = await welcome(null);
        eq('but DEMO_MODEL still applies with it', global.weightsUrl, '/weights/small');
    });
}

console.log('\nsignal-server: remote manifest timeout and Cloudflare TURN refresh deduplication');
{
    const { spawn } = await import('node:child_process');
    const { mkdtempSync, rmSync, writeFileSync } = await import('node:fs');
    const { tmpdir } = await import('node:os');
    const { join } = await import('node:path');
    const { pathToFileURL } = await import('node:url');

    const dir = mkdtempSync(join(tmpdir(), 'clusterchat-cf-'));
    const preload = join(dir, 'fetch-stub.mjs');
    // Stub fetch before signal-server.js imports: verifies AbortSignal on both
    // remote manifest.json and Cloudflare TURN calls, and delays TURN minting
    // so concurrent joins prove single-flight deduplication.
    writeFileSync(preload, `
        let turnCalls = 0;
        let manifestSignal = false;
        let turnSignal = false;
        globalThis.fetch = async (url, init = {}) => {
            const s = String(url);
            if (s.endsWith('/manifest.json')) {
                manifestSignal = init.signal instanceof AbortSignal;
                return {
                    ok: true, status: 200,
                    json: async () => ({ model: 'remote-test', n_layer: 4, hidden: 256, n_head: 4,
                        n_kv_head: 2, head_dim: 64, ffn: 512, vocab: 1000, n_pos: 4096, dtype: 'f16' }),
                };
            }
            if (s.includes('rtc.live.cloudflare.com')) {
                turnCalls++;
                turnSignal = init.signal instanceof AbortSignal;
                console.log('TEST_STATS ' + JSON.stringify({ turnCalls, manifestSignal, turnSignal }));
                await new Promise((r) => setTimeout(r, 120));
                return {
                    ok: true, status: 200,
                    json: async () => ({ iceServers: [{ urls: 'turn:cf.example:3478', username: 'u', credential: 'p' }] }),
                };
            }
            return { ok: false, status: 404, text: async () => '' };
        };
    `);

    const port = 8102;
    const env = { ...process.env, PORT: String(port), WEIGHTS_URL: 'https://weights.test/m',
                  TURN_KEY_ID: 'k1', TURN_API_TOKEN: 't1', MIN_BLOCKS: '1' };
    delete env.TURN_SECRET;
    delete env.TURN_URLS;
    delete env.N_LAYER;
    delete env.MANIFEST;
    delete env.CHECKPOINT;
    const proc = spawn('node', ['--import', pathToFileURL(preload).href, 'signal-server.js'], {
        cwd: new URL('..', import.meta.url).pathname,
        env,
        stdio: ['ignore', 'pipe', 'pipe'],
    });
    let out = '';
    proc.stdout.on('data', (d) => { out += d; });
    proc.stderr.on('data', (d) => { out += d; });
    try {
        for (let i = 0; i < 100 && !/signaling on/.test(out); i++) {
            await new Promise((r) => setTimeout(r, 50));
        }
        const joinOnce = () => new Promise((resolve, reject) => {
            const ws = new WS(`ws://localhost:${port}`);
            const t = setTimeout(() => { ws.close(); reject(new Error('no welcome')); }, 3000);
            ws.on('open', () => ws.send(JSON.stringify({ type: 'join', v: PROTOCOL, room: null })));
            ws.on('message', (d) => {
                const m = JSON.parse(d);
                if (m.type !== 'welcome') return;
                clearTimeout(t); ws.close(); resolve(m);
            });
            ws.on('error', reject);
        });
        const welcomes = await Promise.all(Array.from({ length: 5 }, joinOnce));
        const statsLines = out.split('\n').filter((l) => l.startsWith('TEST_STATS '))
            .map((l) => JSON.parse(l.slice('TEST_STATS '.length)));
        const last = statsLines.at(-1);
        eq('all 5 concurrent joins receive the minted Cloudflare TURN server',
            welcomes.every((w) => w.ice.some((s) => s.urls === 'turn:cf.example:3478')), true);
        eq('concurrent joins coalesce into a single Cloudflare TURN API request',
            statsLines.length, 1);
        ok('readManifest() passes an AbortSignal timeout to fetch()', last?.manifestSignal === true, JSON.stringify(last));
        ok('iceServers() passes an AbortSignal timeout to fetch()', last?.turnSignal === true, JSON.stringify(last));
    } finally {
        proc.kill('SIGKILL');
        rmSync(dir, { recursive: true, force: true });
    }
}

console.log('\nsignal-server: aborted slow brought-model joins do not leak rooms or exhaust MAX_ROOMS');
{
    const { spawn } = await import('node:child_process');
    const { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } = await import('node:fs');
    const http = await import('node:http');
    const { tmpdir } = await import('node:os');
    const { join } = await import('node:path');
    const { buildFixtures } = await import('./hf-fixture.mjs');
    const { openModelRef } = await import('../signal-models.js');

    const dir = mkdtempSync(join(tmpdir(), 'clusterchat-orphan-'));
    const dirs = buildFixtures(join(dir, 'weights'));
    writeFileSync(join(dirs.llama, 'tokenizer.json'), JSON.stringify({
        model: { type: 'BPE', vocab: { a: 0 }, merges: [] }, pre_tokenizer: { type: 'ByteLevel' },
    }));
    mkdirSync(join(dir, 'weights', 'global'), { recursive: true });
    writeFileSync(join(dir, 'weights', 'global', 'manifest.json'), JSON.stringify({
        model: 'test-global', n_layer: 4, hidden: 256, n_head: 4, n_kv_head: 2,
        head_dim: 64, ffn: 512, vocab: 1000, n_pos: 4096, dtype: 'f16',
    }));
    writeFileSync(join(dir, 'checkpoint.json'), JSON.stringify({ url: '/weights/global' }));

    const localSrc = await openModelRef('raw:/weights/llama:q8', { root: dir });
    const fp = /@([0-9a-f]{16}):q8$/.exec(localSrc.ref)[1];

    // Serve the checkpoint over HTTP with a 250ms delay on config.json so clients
    // can close cleanly while `await modelFor(m.model)` is still in flight.
    let releaseConfig;
    const configRequested = new Promise((resolve) => { releaseConfig = resolve; });
    const srv = http.createServer((req, res) => {
        const rel = (req.url ?? '').replace(/^\/m\//, '');
        const file = join(dirs.llama, rel);
        let data;
        try { data = readFileSync(file); } catch { res.writeHead(404); res.end(); return; }
        const respond = () => {
            const range = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range ?? '');
            if (range) {
                const from = Number(range[1]), to = Math.min(Number(range[2]), data.byteLength - 1);
                res.writeHead(206, {
                    'content-range': `bytes ${from}-${to}/${data.byteLength}`,
                    'content-length': to - from + 1,
                });
                res.end(data.subarray(from, to + 1));
                return;
            }
            res.writeHead(200, { 'content-length': data.byteLength });
            res.end(data);
        };
        if (rel === 'config.json') {
            releaseConfig();
            setTimeout(respond, 250);
        } else {
            respond();
        }
    });
    await new Promise((r) => srv.listen(0, '127.0.0.1', r));
    const stubPort = srv.address().port;
    const slowRef = `raw:http://127.0.0.1:${stubPort}/m@${fp}:q8`;

    const port = 8103;
    const env = {
        ...process.env,
        PORT: String(port),
        CHECKPOINT: join(dir, 'checkpoint.json'),
        MAX_ROOMS: '2',
        MODEL_SOURCES: 'raw',
        MODEL_ORIGINS: `http://127.0.0.1:${stubPort}`,
    };
    delete env.WEIGHTS_URL;
    delete env.N_LAYER;
    delete env.MANIFEST;
    const proc = spawn('node', ['signal-server.js'], {
        cwd: new URL('..', import.meta.url).pathname,
        env,
        stdio: ['ignore', 'pipe', 'pipe'],
    });
    let out = '';
    proc.stdout.on('data', (d) => { out += d; });
    proc.stderr.on('data', (d) => { out += d; });
    try {
        for (let i = 0; i < 100 && !/signaling on/.test(out); i++) {
            await new Promise((r) => setTimeout(r, 50));
        }

        // Open 3 private joins (> MAX_ROOMS=2) against the slow brought model,
        // wait until the server starts fetching config.json, then close all 3
        // sockets before the fetch completes.
        const sockets = [];
        for (let i = 0; i < 3; i++) {
            const token = (await openRoom(newSecret(), { model: slowRef })).joinToken;
            const ws = new WS(`ws://localhost:${port}`);
            ws.on('error', () => {});
            await new Promise((resolve) => ws.on('open', resolve));
            ws.send(JSON.stringify({ type: 'join', v: PROTOCOL, room: token, model: slowRef }));
            sockets.push(ws);
        }
        await configRequested;
        await Promise.all(sockets.map((ws) => new Promise((resolve) => {
            ws.on('close', resolve);
            ws.terminate();
        })));
        // Let the delayed config.json response and BROUGHT.get() finish settling.
        await new Promise((r) => setTimeout(r, 450));

        // On unfixed code, the aborted joins permanently leaked MAX_ROOMS=2 empty
        // rooms, causing this fresh private join to fail with CLOSE_FULL (4002).
        const freshToken = (await openRoom(newSecret())).joinToken;
        const result = await new Promise((resolve) => {
            const ws = new WS(`ws://localhost:${port}`);
            const t = setTimeout(() => { ws.close(); resolve({ timeout: true }); }, 3000);
            ws.on('open', () => ws.send(JSON.stringify({ type: 'join', v: PROTOCOL, room: freshToken })));
            ws.on('message', (d) => {
                const m = JSON.parse(d);
                if (m.type !== 'welcome') return;
                clearTimeout(t); ws.close(); resolve({ welcome: m });
            });
            ws.on('close', (code) => { clearTimeout(t); resolve({ code }); });
            ws.on('error', () => {});
        });
        ok('fresh private join succeeds after aborted slow brought-model joins',
            result.welcome?.private === true, JSON.stringify(result));
        eq('aborted joins never opened any leaked room',
            out.split('\n').filter((l) => l.includes('opened, model')).length, 1);
    } finally {
        proc.kill('SIGKILL');
        await new Promise((r) => srv.close(r));
        rmSync(dir, { recursive: true, force: true });
    }
}

console.log('\nsignal-server: listen conflict exits non-zero');
{
    const { spawn } = await import('node:child_process');
    const { mkdtempSync, mkdirSync, rmSync, writeFileSync } = await import('node:fs');
    const net = await import('node:net');
    const { tmpdir } = await import('node:os');
    const { join } = await import('node:path');

    const dir = mkdtempSync(join(tmpdir(), 'clusterchat-bind-'));
    mkdirSync(join(dir, 'weights', 'global'), { recursive: true });
    writeFileSync(join(dir, 'weights', 'global', 'manifest.json'), JSON.stringify({
        model: 'test-global', n_layer: 4, hidden: 256, n_head: 4, n_kv_head: 2,
        head_dim: 64, ffn: 512, vocab: 1000, n_pos: 4096, dtype: 'f16',
    }));
    writeFileSync(join(dir, 'checkpoint.json'), JSON.stringify({ url: '/weights/global' }));

    const blocker = net.createServer();
    await new Promise((r) => blocker.listen(0, '127.0.0.1', r));
    const takenPort = blocker.address().port;
    const env = { ...process.env, HOST: '127.0.0.1', PORT: String(takenPort), CHECKPOINT: join(dir, 'checkpoint.json') };
    delete env.WEIGHTS_URL;
    delete env.N_LAYER;
    delete env.MANIFEST;
    try {
        const proc = spawn('node', ['signal-server.js'], {
            cwd: new URL('..', import.meta.url).pathname,
            env,
            stdio: ['ignore', 'pipe', 'pipe'],
        });
        let errOut = '';
        proc.stderr.on('data', (d) => { errOut += d; });
        const exitCode = await new Promise((resolve) => {
            const t = setTimeout(() => { proc.kill('SIGKILL'); resolve('timeout'); }, 5000);
            proc.on('exit', (code) => { clearTimeout(t); resolve(code); });
        });
        eq('port conflict at boot exits with code 1', exitCode, 1);
        ok('port conflict logs EADDRINUSE to stderr', /EADDRINUSE/.test(errOut), errOut.trim());
    } finally {
        await new Promise((r) => blocker.close(r));
        rmSync(dir, { recursive: true, force: true });
    }
}

console.log('\nBucket 09: fragment hardening, reconnect, lifecycle, send safety, and SDP scrubbing');
{
    // Issue #19: fragment reassembly validation & per-frame rate bucket
    const makeFrag = (id, i, count, bodyBytes) => {
        const b = new ArrayBuffer(FRAG_HEAD + bodyBytes);
        const dv = new DataView(b);
        dv.setUint32(0, 0xFFFFFFFF, true);
        dv.setUint32(4, id, true);
        dv.setUint32(8, i, true);
        dv.setUint32(12, count, true);
        return b;
    };
    for (const [name, fn] of [
        ['count === 0 is rejected', () => reassemble({}, makeFrag(1, 0, 0, MIN_FRAG_BODY))],
        ['count > MAX_FRAGMENTS is rejected', () => reassemble({}, makeFrag(1, 0, MAX_FRAGMENTS + 1, MIN_FRAG_BODY))],
        ['zero-byte fragment is rejected', () => reassemble({}, makeFrag(1, 0, 2, 0))],
        ['undersized non-final fragment is rejected', () => reassemble({}, makeFrag(1, 0, 2, MIN_FRAG_BODY - 1))],
        ['mismatched count on i > 0 is rejected', () => {
            const st = {};
            reassemble(st, makeFrag(2, 0, 3, MIN_FRAG_BODY));
            reassemble(st, makeFrag(2, 1, 4, MIN_FRAG_BODY));
        }],
    ]) {
        let threw = false;
        try { fn(); } catch { threw = true; }
        ok(`Issue #19: ${name}`, threw);
    }
    {
        // A small final fragment (1 byte) is valid when the preceding fragment meets MIN_FRAG_BODY.
        const st = {};
        eq('Issue #19: non-final >= MIN_FRAG_BODY buffers', reassemble(st, makeFrag(3, 0, 2, MIN_FRAG_BODY)), null);
        const done = reassemble(st, makeFrag(3, 1, 2, 1));
        eq('Issue #19: short final fragment completes cleanly', done?.byteLength, MIN_FRAG_BODY + 1);
    }
    {
        // Per-frame rate bucket stops incomplete fragment floods before reassemble().
        const chans = [];
        const prevWS = globalThis.WebSocket;
        const prevPC = globalThis.RTCPeerConnection;
        class StubWS extends EventTarget {
            constructor() { super(); this.readyState = 1; this.sent = []; }
            send(d) { this.sent.push(JSON.parse(d)); }
            close() { this.readyState = 3; }
            deliver(m) { this.dispatchEvent(Object.assign(new Event('message'), { data: JSON.stringify(m) })); }
        }
        class StubPC extends EventTarget {
            constructor() { super(); this.iceGatheringState = 'complete'; this.connectionState = 'new'; }
            createDataChannel() {
                const ch = Object.assign(new EventTarget(), { readyState: 'open', send() {} });
                chans.push(ch);
                return ch;
            }
            async createOffer() { return { type: 'offer', sdp: 'v=0' }; }
            async setLocalDescription(d) { this.localDescription = d; }
            close() { this.connectionState = 'closed'; }
        }
        globalThis.WebSocket = StubWS;
        globalThis.RTCPeerConnection = StubPC;
        const m = new Mesh({ rate: { bytes: [1e9, 1e9], frames: [10, 4], msgs: [1e9, 1e9] } });
        m.ws.deliver({ type: 'welcome', id: 1, blocks: 30, positions: 32, minBlocks: 10,
                       peers: [{ id: 1, lo: null, hi: null, ready: false },
                               { id: 2, lo: 0, hi: 32, have: 32, ready: true }] });
        await m.ready;
        for (let i = 0; i < 20; i++) {
            chans[0].dispatchEvent(Object.assign(new Event('message'), { data: makeFrag(10, i, 100, MIN_FRAG_BODY) }));
        }
        ok('Issue #19: frame rate bucket drops fragment floods before reassemble',
            m.links.get(2).dropped >= 15, `dropped=${m.links.get(2).dropped}`);
        m.stop();
        globalThis.WebSocket = prevWS;
        globalThis.RTCPeerConnection = prevPC;
    }

    // Issue #50: relayOnlySdp scrubs \n-delimited SDPs, raddr/rport (IPv4 & IPv6), and c=IN lines
    {
        const raw = [
            'v=0',
            'c=IN IP4 192.168.1.42',
            'c=IN IP6 2001:db8::99',
            'a=candidate:1 1 udp 100 192.168.1.42 50000 typ host',
            'a=candidate:2 1 udp 200 198.51.100.5 3478 typ relay raddr 203.0.113.7 rport 54321 generation 0',
            'a=candidate:3 1 udp 200 2001:db8:1::1 3478 typ relay raddr 2001:db8::99 rport 54322',
            'a=end-of-candidates',
        ].join('\n');
        const out = relayOnlySdp(raw);
        ok('Issue #50: relayOnlySdp drops host candidates even with LF line endings',
            !/typ host|192\.168\.1\.42/.test(out), out);
        ok('Issue #50: relayOnlySdp scrubs IPv4/IPv6 raddr and rport on relay candidates',
            !/203\.0\.113\.7|54321|2001:db8::99|54322/.test(out)
                && out.includes('198.51.100.5 3478 typ relay raddr 0.0.0.0 rport 0')
                && out.includes('2001:db8:1::1 3478 typ relay raddr :: rport 0'), out);
        ok('Issue #50: relayOnlySdp zeroes c=IN IP4 and IP6 connection addresses',
            out.includes('c=IN IP4 0.0.0.0') && out.includes('c=IN IP6 ::'), out);
    }

    // Issue #50: Mesh.send accounts for buf.byteLength, syncs backedUp(), and catches ch.send() throws
    {
        const job = [{ k: 'job', s: 's1', pos: 10, past: 0, n: 64 }, new Float32Array(64 * 64)];
        const m = mesh(P(0, 0, 10), thirds, { links: [1] });
        const sent = [];
        const ch = { readyState: 'open', bufferedAmount: SEND_HIGH_WATER - 100,
                     send: (p) => sent.push(p) };
        m.links.set(1, { pc: {}, ch });
        eq('Issue #50: send refuses a message when bufferedAmount + byteLength exceeds mark',
            [m.send(1, ...job), sent.length], [false, 0]);
        eq('Issue #50: backedUp() reports true after headroom refusal so forward() refuses busy instead of repairing',
            m.backedUp(1), true);
        ch.bufferedAmount = SEND_HIGH_WATER - 200;
        eq('Issue #50: backedUp() clears once the buffer drains below the refused level',
            m.backedUp(1), false);

        m.links.set(1, { id: 1, pc: {}, ch: { readyState: 'open', bufferedAmount: 0,
                                              send() { throw new Error('SCTP send queue full'); } } });
        eq('Issue #50: send catches ch.send() throw and returns false', m.send(1, ...job), false);
        eq('Issue #50: and marks the link dead (not backedUp)', [m.alive(1), m.backedUp(1)], [false, false]);
    }

    // Pacing (send()'s `pace`, DeepSeek V4.1): a full link queues instead of
    // refusing, keeps send order, lets acks through, and drains.
    {
        const big = (s, past) => [{ k: 'job', s, pos: 10, past, n: 64 }, new Float32Array(64 * 1024)];
        const m = mesh(P(0, 0, 10), thirds, { links: [1] });
        const sent = [];
        const ch = { readyState: 'open', bufferedAmount: SEND_HIGH_WATER - 1000,
                     send: (p) => { sent.push(p); } };
        const link = { id: 1, pc: {}, ch };
        m.links.set(1, link);
        const warns = [];
        const warn = console.warn;
        console.warn = (msg) => warns.push(String(msg));
        try {
            eq('a full link refuses an unpaced job, as before', m.send(1, ...big('a', 0)), false);
            eq('and queues a paced one, answering true', [m.send(1, ...big('a', 0), null, { pace: true }), sent.length],
                [true, 0]);
            const one = pack(...big('a', 0)).byteLength;
            eq('buffered() counts what waits here', m.buffered(1), SEND_HIGH_WATER - 1000 + one);
            eq('a later job of another session waits behind it, paced or not',
                [m.send(1, ...big('b', 0)), sent.length, link.paced.length], [true, 0, 2]);
            const ack = { k: 'ack', s: 'a', to: 1, at: 10, past: 0 };
            eq('an ack goes straight out', [m.send(1, ack), sent.length], [true, 1]);
            eq('a small message of a waiting session queues behind it',
                [m.send(1, { k: 'free', s: 'b', to: 1 }), sent.length, link.paced.length], [true, 1, 3]);
            eq('one of a session with nothing waiting goes out', [m.send(1, { k: 'free', s: 'c', to: 1 }), sent.length],
                [true, 2]);
            ok('the warning says it is pacing', warns.some((w) => /backed up .*pacing/.test(w)), warns.join(' | '));
            ch.bufferedAmount = 0;
            await new Promise((res) => setTimeout(res, PACE_POLL_MS * 4));
            const order = sent.slice(2).map((f) => unpack(f).header);
            eq('once it drains, the queue goes out in send order (each fits under the high water)',
                order.map((h) => `${h.k}:${h.s}`), ['job:a', 'job:b', 'free:b']);
            eq('and nothing waits', [link.paced.length, link.pacedBytes, m.buffered(1)], [0, 0, 0]);

            // Draining a little at a time: the drain rate appears in the warning.
            ch.bufferedAmount = SEND_HIGH_WATER;
            warns.length = 0;
            link.paceWarned = -Infinity;
            m.send(1, ...big('d', 0), null, { pace: true });
            link.paceWarned = -Infinity;
            link.drainMark = { at: performance.now() - 1000, sent: link.sent, queued: SEND_HIGH_WATER + 512 * 1024 };
            m.send(1, ...big('d', 64), null, { pace: true });
            ok('a backed-up warning carries the drain rate since the last check',
                warns.some((w) => /draining 5\d\d\.\d KiB\/s over the last 1\.0 s/.test(w)), warns.join(' | '));
            m.unpace(1, 'd');
            eq('unpace drops a session\'s waiting messages', [link.paced.length, link.pacedBytes, m.pacing.dropped],
                [0, 0, 2]);

            // PACE_MAX bounds the queue: past it, send() refuses again.
            const huge = [{ k: 'job', s: 'e', pos: 10, past: 0, n: 1 }, new Uint16Array(PACE_MAX / 2)];
            eq('past PACE_MAX a paced send is refused', m.send(1, ...huge, null, { pace: true }), false);
            eq('and the link reads backed up', m.backedUp(1), true);
            // A link that dies drops its queue.
            m.send(1, ...big('f', 0), null, { pace: true });
            ch.readyState = 'closed';
            await new Promise((res) => setTimeout(res, PACE_POLL_MS * 4));
            eq('a closed link drops what waited', link.paced.length, 0);
        } finally {
            console.warn = warn;
            clearTimeout(link.paceTimer);
        }
    }

    // Issues #20 and #38: reconnect teardown + mismatch release, stop() cancels reconnect timer &
    // removes pagehide, pruned #offer/#answer guard, releaseTail flushes have, grow gated on ready.
    {
        const prevWS = globalThis.WebSocket;
        const prevPC = globalThis.RTCPeerConnection;
        const prevAdd = globalThis.addEventListener;
        const prevRem = globalThis.removeEventListener;
        const pagehideListeners = new Set();
        globalThis.addEventListener = (t, fn) => { if (t === 'pagehide') pagehideListeners.add(fn); };
        globalThis.removeEventListener = (t, fn) => { if (t === 'pagehide') pagehideListeners.delete(fn); };

        class LifeWS extends EventTarget {
            static all = [];
            constructor() { super(); this.readyState = 1; this.sent = []; LifeWS.all.push(this); }
            send(d) { this.sent.push(JSON.parse(d)); }
            close(code = 1000) {
                if (this.readyState === 3) return;
                this.readyState = 3;
                this.dispatchEvent(Object.assign(new Event('close'), { code }));
            }
            deliver(m) { this.dispatchEvent(Object.assign(new Event('message'), { data: JSON.stringify(m) })); }
        }
        let gatherResolvers = [];
        class SlowPC extends EventTarget {
            static all = [];
            constructor() {
                super();
                this.iceGatheringState = 'gathering';
                this.connectionState = 'new';
                this.closed = false;
                SlowPC.all.push(this);
            }
            createDataChannel() { return Object.assign(new EventTarget(), { readyState: 'connecting' }); }
            async createOffer() { return { type: 'offer', sdp: 'v=0' }; }
            async createAnswer() { return { type: 'answer', sdp: 'v=0' }; }
            async setLocalDescription(d) {
                this.localDescription = d;
                gatherResolvers.push(() => {
                    this.iceGatheringState = 'complete';
                    this.dispatchEvent(new Event('icegatheringstatechange'));
                });
            }
            async setRemoteDescription() {}
            close() { this.closed = true; this.connectionState = 'closed'; this.localDescription = null; }
        }
        globalThis.WebSocket = LifeWS;
        globalThis.RTCPeerConnection = SlowPC;

        // 1. Issue #38: stop() cancels pending reconnect timer, closes links, and removes pagehide.
        const beforeWs = LifeWS.all.length;
        const mStop = new Mesh({});
        const ws1 = LifeWS.all.at(-1);
        ws1.deliver({ type: 'welcome', id: 1, blocks: 30, positions: 32, minBlocks: 10,
                      peers: [{ id: 1, lo: null, hi: null, ready: false },
                              { id: 2, lo: 0, hi: 32, have: 32, ready: true }] });
        await mStop.ready;
        const pcBeforeStop = mStop.links.get(2)?.pc;
        ws1.close(1006); // starts 1s reconnect timer
        mStop.stop();
        eq('Issue #38: stop() closes and clears links', [pcBeforeStop?.closed, mStop.links.size], [true, 0]);
        eq('Issue #38: stop() removes its pagehide listener', pagehideListeners.size, 0);
        await new Promise((r) => setTimeout(r, 1200));
        eq('Issue #38: stop() cancels the pending reconnect timer', LifeWS.all.length, beforeWs + 1);

        // 2. Issue #38: #offer() and #answer() pruned mid-gather send no stale SDP and do not reject.
        gatherResolvers = [];
        const mRace = new Mesh({});
        const wsR = LifeWS.all.at(-1);
        wsR.deliver({ type: 'welcome', id: 5, blocks: 30, positions: 32, minBlocks: 10,
                      peers: [{ id: 5, lo: null, hi: null, ready: false },
                              { id: 9, lo: 0, hi: 32, have: 32, ready: true }] });
        await mRace.ready;
        // Offer to peer 9 is now awaiting ICE gather; also trigger an incoming offer from peer 2.
        wsR.deliver({ type: 'offer', from: 2, sdp: { type: 'offer', sdp: 'v=0' } });
        await new Promise((r) => setTimeout(r, 20));
        // Stop/prune while both #offer(9) and #answer(2) are still gathering ICE.
        mRace.stop();
        for (const res of gatherResolvers) res();
        await new Promise((r) => setTimeout(r, 20));
        eq('Issue #38: pruned #offer/#answer send no stale signaling SDPs',
            wsR.sent.filter((x) => x.type === 'signal').length, 0);

        // 3. Issue #20: rejoin closes stale links even when peer ID stays in roster, and releases
        //    (invoking onRelease) if the server assigns a different range than held in VRAM.
        let released = null;
        const mRe = new Mesh({ onRelease: (want, got) => { released = { want, got }; } });
        const wsRe1 = LifeWS.all.at(-1);
        wsRe1.deliver({ type: 'welcome', id: 1, blocks: 8, positions: 10, minBlocks: 1,
                        peers: [{ id: 1, lo: null, hi: null, ready: false },
                                { id: 2, lo: 0, hi: 5, have: 5, ready: true }] });
        await mRe.ready;
        const pClaim = mRe.claim(5);
        wsRe1.deliver({ type: 'assign', lo: 5, hi: 10 });
        await pClaim;
        mRe.announceHave(10);
        mRe.announceReady();
        const stalePc = mRe.links.get(2)?.pc;
        wsRe1.close(1006);
        await new Promise((r) => setTimeout(r, 1150));
        const wsRe2 = LifeWS.all.at(-1);
        wsRe2.deliver({ type: 'welcome', id: 11, blocks: 8, positions: 10, minBlocks: 1,
                        peers: [{ id: 11, lo: null, hi: null, ready: false },
                                { id: 2, lo: 0, hi: 5, have: 5, ready: true }] });
        ok('Issue #20: rejoin closes stale RTCPeerConnection for peers still in roster', stalePc?.closed === true);
        ok('Issue #20: rejoin does not flush have/ready before assign',
            !wsRe2.sent.some((x) => x.type === 'have' || x.type === 'ready'));
        // Server falls back to a different range [0, 5) instead of [5, 10).
        wsRe2.deliver({ type: 'assign', lo: 0, hi: 5 });
        eq('Issue #20: mismatched reclaim assign releases the range instead of announcing ready',
            [mRe.range, wsRe2.sent.some((x) => x.type === 'release'),
             wsRe2.sent.some((x) => x.type === 'ready'), released],
            [null, true, false, { want: [5, 10], got: [0, 5] }]);
        mRe.stop();

        // 3b. Issue #20/#38: releaseTail() and grow() called during the reclaim window
        //     (between welcome and assign) are preserved and applied once assign confirms.
        {
            const mTail = new Mesh({});
            const wsT1 = LifeWS.all.at(-1);
            wsT1.deliver({ type: 'welcome', id: 1, blocks: 8, positions: 10, minBlocks: 1, peers: [] });
            await mTail.ready;
            const pT = mTail.claim(5);
            wsT1.deliver({ type: 'assign', lo: 5, hi: 10 });
            await pT;
            mTail.announceHave(7);
            mTail.announceReady();
            wsT1.close(1006);
            await new Promise((r) => setTimeout(r, 1150));
            const wsT2 = LifeWS.all.at(-1);
            wsT2.deliver({ type: 'welcome', id: 2, blocks: 8, positions: 10, minBlocks: 1, peers: [] });
            // Call releaseTail(7) before assign arrives (this.range is null during reclaim).
            mTail.releaseTail(7);
            wsT2.deliver({ type: 'assign', lo: 5, hi: 10 });
            eq('Issue #20/#38: releaseTail() during reclaim window preserves lo and shrinks on assign',
                mTail.range, [5, 7]);
            eq('Issue #20/#38: releaseTail() during reclaim flushes have then shrink then ready',
                wsT2.sent.filter((x) => ['have', 'shrink', 'ready'].includes(x.type)),
                [{ type: 'have', have: 7 }, { type: 'shrink' }, { type: 'ready' }]);
            mTail.stop();
        }
        {
            const mGrow = new Mesh({});
            const wsG1 = LifeWS.all.at(-1);
            wsG1.deliver({ type: 'welcome', id: 1, blocks: 8, positions: 10, minBlocks: 1, peers: [] });
            await mGrow.ready;
            const pG = mGrow.claim(5);
            wsG1.deliver({ type: 'assign', lo: 5, hi: 10 });
            await pG;
            mGrow.announceHave(10);
            mGrow.announceReady();
            wsG1.close(1006);
            await new Promise((r) => setTimeout(r, 1150));
            const wsG2 = LifeWS.all.at(-1);
            wsG2.deliver({ type: 'welcome', id: 2, blocks: 8, positions: 10, minBlocks: 1, peers: [] });
            // Call grow(4, 10) before assign arrives.
            mGrow.grow(4, 10);
            wsG2.deliver({ type: 'assign', lo: 5, hi: 10 });
            eq('Issue #20/#38: grow() during reclaim window is not overwritten by assign',
                mGrow.range, [4, 10]);
            eq('Issue #20/#38: grow() during reclaim is sent after ready',
                wsG2.sent.filter((x) => ['ready', 'grow'].includes(x.type)),
                [{ type: 'ready' }, { type: 'grow', lo: 4, hi: 10 }]);
            mGrow.stop();
        }

        // 4. Issue #38: releaseTail() flushes held `have` before `shrink`; grow() is gated until ready.
        const mSync = new Mesh({ linkWait: 60_000 });
        const wsS = LifeWS.all.at(-1);
        const peers = [{ id: 99, lo: null, hi: null, ready: false },
                       { id: 1, lo: 0, hi: 3, have: 3, ready: true }];
        wsS.deliver({ type: 'welcome', id: 99, blocks: 8, positions: 10, minBlocks: 1, peers });
        await mSync.ready;
        const pS = mSync.claim(7);
        wsS.deliver({ type: 'assign', lo: 3, hi: 10 });
        await pS;
        mSync.links.set(1, { pc: { close() {} }, ch: { readyState: 'connecting' } });
        mSync.announceHave(6);
        mSync.announceReady();
        eq('Issue #38: have/ready held while link to peer 1 is connecting',
            wsS.sent.filter((x) => x.type === 'have' || x.type === 'ready').length, 0);
        mSync.releaseTail(6);
        const tailTypes = wsS.sent.filter((x) => x.type === 'have' || x.type === 'shrink');
        eq('Issue #38: releaseTail flushes have before shrink',
            tailTypes, [{ type: 'have', have: 6 }, { type: 'shrink' }]);
        // Now grow() while `ready` is still held: must not send `grow` until `ready` goes out.
        mSync.grow(3, 7);
        eq('Issue #38: grow() before ready is deferred',
            wsS.sent.filter((x) => x.type === 'grow').length, 0);
        mSync.links.get(1).ch.readyState = 'open';
        wsS.deliver({ type: 'roster', peers });
        const afterOpen = wsS.sent.filter((x) => x.type === 'ready' || x.type === 'grow');
        eq('Issue #38: deferred grow flushes immediately after ready',
            afterOpen, [{ type: 'ready' }, { type: 'grow', lo: 3, hi: 7 }]);
        mSync.stop();

        globalThis.WebSocket = prevWS;
        globalThis.RTCPeerConnection = prevPC;
        globalThis.addEventListener = prevAdd;
        globalThis.removeEventListener = prevRem;
    }

    // --- Issue #53: signal-room.js cap sanitization, grow unfilled-gap guard, and signal-server.js env parsing ---
    console.log('\nIssue #53: signal-room cap sanitization, grow gap guard, and signal-server blank env vars');
    {
        const { Room } = await import('../signal-room.js');
        const makeWs = () => ({ readyState: 1, sent: [], send(s) { this.sent.push(JSON.parse(s)); }, close() {} });
        const room = new Room({ positions: 10, head: 9, minBlocks: 2, log: () => {} });

        const ws1 = makeWs();
        const id1 = 1;
        room.add(id1, ws1);
        for (const [label, badCap, wantCap] of [
            ['negative cap clamps to 0', -5, 0],
            ['Infinity cap clamps to 0', Infinity, 0],
            ['NaN cap clamps to 0', 'abc', 0],
            ['float cap floors to integer', 3.9, 3],
            ['oversized cap clamps to positions', 999, 10],
        ]) {
            room.handle(id1, { type: 'capacity', cap: badCap });
            eq(`signal-room ${label}`, room.peers.get(id1).cap, wantCap);
        }

        // Grow must be rejected if a ready peer still has an unfilled gap (me.have < me.hi).
        const ws2 = makeWs();
        const id2 = 2;
        room.add(id2, ws2);
        room.handle(id2, { type: 'capacity', cap: 4, lo: 0, hi: 4 });
        room.handle(id2, { type: 'have', have: 2 });
        room.handle(id2, { type: 'ready' });
        eq('peer 2 is ready with unfilled gap (have=2 < hi=4)',
            [room.peers.get(id2).ready, room.peers.get(id2).have, room.peers.get(id2).hi], [true, 2, 4]);
        room.handle(id2, { type: 'grow', lo: 0, hi: 5 });
        eq('grow rejected while peer still has unfilled gap (have < hi)',
            [room.peers.get(id2).have, room.peers.get(id2).hi], [2, 4]);
        // Once have === hi, grow is accepted.
        room.handle(id2, { type: 'have', have: 4 });
        room.handle(id2, { type: 'grow', lo: 0, hi: 5 });
        eq('grow accepted once have === hi',
            [room.peers.get(id2).have, room.peers.get(id2).hi], [5, 5]);
        room.remove(id1);
        room.remove(id2);

        // Spawn signal-server.js briefly with N_LAYER="" and MAX_PEOPLE="" to confirm blank envs don't corrupt defaults.
        const { spawn } = await import('node:child_process');
        const srv = spawn(process.execPath, ['signal-server.js'], {
            env: { ...process.env, PORT: '0', N_LAYER: '', MAX_PEOPLE: '' },
            stdio: ['ignore', 'pipe', 'pipe'],
        });
        let srvOut = '';
        await new Promise((resolve) => {
            const onData = (d) => {
                srvOut += d.toString();
                if (/listening on|ready/i.test(srvOut) || srvOut.includes('blocks')) resolve();
            };
            srv.stdout.on('data', onData);
            srv.stderr.on('data', onData);
            setTimeout(resolve, 1500);
        });
        srv.kill('SIGTERM');
        await new Promise((resolve) => srv.once('exit', resolve));
        ok('signal-server with N_LAYER="" does not start with 0 blocks',
            !/\b0 blocks\b/.test(srvOut) && !/\bpositions\s*=\s*2\b/.test(srvOut), srvOut.trim());
        const srvSrc = (await import('node:fs')).readFileSync('signal-server.js', 'utf8');
        ok('signal-server treats empty MAX_PEOPLE="" as default 16 (not Infinity)',
            srvSrc.includes("!process.env.MAX_PEOPLE?.trim() ? 16 : limit(process.env.MAX_PEOPLE)"));
    }
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
