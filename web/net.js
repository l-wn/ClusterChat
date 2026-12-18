// The mesh: the signaling socket, the links between peers, and message
// framing. route.js decides which holder of a position a message goes to.
//
// Every peer computes the same link set from the roster: a peer links to the
// holders of every position it could hand a job over at, and to every holder
// of position 0 (the hub). The lower id offers first; roles alternate on
// failure, either side may re-offer after a drop, and simultaneous offers
// resolve with the lower id impolite and the higher id polite. Delivery is
// ordered and reliable, which the KV caches depend on.
//
// A Mesh belongs to one `room` (web/room.js): the global mesh or a private
// one. By default every link goes through a TURN relay, so peers do not see
// each other's addresses. `relayOnly: false` (peer.html's `?direct=1`) allows
// direct links.
//
// The page's own server, WebSocket and RTCPeerConnection are the defaults.
// Outside a page (Node), pass them in.
//
// See docs/architecture.md (Joining, Private meshes, Links, Wire format).

import { holders, holding, covers, minDepth, served, coverage, PROTOCOL, Q8_BLOCK } from './split.js';
import { toF16, fromF16 } from './f16.js';
import { GLOBAL } from './room.js';
import { isSource } from './model/sources.js';

// Fallback ICE list. The signaling server sends the real list, TURN included,
// in the welcome. GATHER_MS bounds gathering when a STUN or TURN server never
// answers. It must be longer than a TURN allocation to a distant relay takes:
// nothing is trickled, so a candidate that arrives later is never used.
const ICE = [{ urls: 'stun:stun.l.google.com:19302' }];
const GATHER_MS = 5000;

// How long one socket may wait for the signaling server's welcome before it is
// closed and another opened. The server answers within a round trip plus at
// most one TURN-credential mint, so this allows for a slow mobile network. A
// socket can stay in CONNECTING indefinitely with no error or close event.
export const READY_TIMEOUT_MS = 10000;

// The server pings every 30s. After two missed pings the socket is treated as
// dead. Through a tunnel a socket can die without a close event.
const PING_TIMEOUT_MS = 75000;

// Reconnect backoff. Datachannels are peer to peer and keep running while the
// signaling socket is down, but no new peer can be introduced, so the socket
// is retried indefinitely.
const RECONNECT_MIN_MS = 1000;
const RECONNECT_MAX_MS = 15000;

// A link whose ICE fails, or that has not opened LINK_OPEN_MS after it was
// made (an offer or answer lost while the socket was down), is offered again
// after a per-peer backoff: [first, max], doubling, reset when the link opens.
// The retry does not depend on a roster change. The backoff limits offers to a
// peer that can never be reached (no TURN, a blocked port).
export const LINK_RETRY_MS = [2000, 30000];
export const LINK_OPEN_MS = 30000;

// How long to wait for a range after stating a capacity. The server answers
// from memory, so this fires only if the socket died.
const ASSIGN_TIMEOUT_MS = 10000;

// An ICE server list with every turn:/turns: URL taken out (STUN kept).
export function withoutTurn(ice = []) {
    return (ice ?? []).map((e) => {
        const urls = [e.urls].flat().filter((u) => !/^turns?:/i.test(String(u)));
        return urls.length ? { ...e, urls } : null;
    }).filter(Boolean);
}

// Whether this ICE server list includes a TURN relay.
export const hasTurn = (ice) => (ice ?? []).some((s) =>
    [].concat(s?.urls ?? []).some((u) => /^turns?:/.test(u)));

// Returns the SDP with every non-relay ICE candidate removed, `raddr`/`rport`
// scrubbed from relay candidates, and `c=IN` addresses zeroed. Host,
// server-reflexive, peer-reflexive, raddr and connection-line addresses can
// expose this machine's own IP on non-Chrome WebRTC stacks.
export function relayOnlySdp(sdp) {
    return sdp.split(/\r?\n/)
        .filter((line) => !/^a=candidate:/.test(line) || / typ relay( |$)/.test(line))
        .map((line) => {
            if (/^a=candidate:/.test(line)) {
                return line
                    .replace(/\braddr\s+(\S+)/, (_, addr) => `raddr ${addr.includes(':') ? '::' : '0.0.0.0'}`)
                    .replace(/\brport\s+\d+/, 'rport 0');
            }
            if (/^c=IN IP4 \S+/.test(line)) return line.replace(/^c=IN IP4 \S+/, 'c=IN IP4 0.0.0.0');
            if (/^c=IN IP6 \S+/.test(line)) return line.replace(/^c=IN IP6 \S+/, 'c=IN IP6 ::');
            return line;
        })
        .join('\r\n');
}

// Close codes from signal-server.js that a reconnect cannot fix: a join the
// server did not accept (this page is older than the server), a full mesh, and
// a link naming a model the server does not offer.
export const REFUSED = { 4001: 'the signaling server did not accept this page. Reload it.',
                  4002: 'this cluster is full',
                  4003: "this link's model is not offered by this server" };

// --- Framing ---

// A message is a JSON header plus an optional f16 payload (the hidden state):
//
//   [0..4)            u32  header byte length
//   [4..4+n)          UTF-8 JSON header
//   [.. pad to 4)     zeros, so the payload view is aligned
//   [..]              f16 payload
//
// The header is JSON so fields can be added. It is about 200 bytes next to a
// 10 KB payload (one Qwen3.8-27B row; an hc checkpoint's rows are rowWidth()
// wide — hidden times the stream count — which only means more fragments
// below, never another format). The payload is half bits (f16.js): a
// Runner rounds its rows once as they leave it, so they arrive as a
// Uint16Array and pass through unchanged. A Float32Array is rounded here.
// An optional binary `side` Uint8Array (e.g. DeepSeek V4.1's upstream
// compressed-KV / indexer-K rows and candidate bitmasks) is framed 4-byte
// aligned right after the f16 payload, with its byte lengths stamped on
// `header.side.{pBytes, sBytes}`.
//
// A job whose header asks for `wire: 'q8'` (DeepSeek V4.1, opt-in per request)
// carries its `n` rows as q8 instead (quantQ8 below), and pack stamps `q8: W`,
// the row width, so the receiver knows the framing. As with the side lengths,
// the stamp says what was framed here: a header that arrived with one and is
// re-packed as f16 loses it. q8 is a function of each row's f16 bits alone,
// so the boundary log's f16 rows re-pack to the bytes the next peer first got,
// whatever the replay's chunking; and rows that arrived as q8 and are passed
// on re-pack to the bytes they arrived in (q8Arrived).
export function pack(header, payload = null, side = null) {
    const n = header?.n;
    const q8W = payload && header?.k === 'job' && header.wire === 'q8' && Number.isInteger(n) && n > 0
        && payload.length % n === 0 && payload.length > 0 ? payload.length / n : 0;
    const bits = q8W ? (q8Arrived.get(payload)?.W === q8W ? q8Arrived.get(payload).bytes : quantQ8(payload, n, q8W))
        : payload && (payload instanceof Uint16Array ? payload : toF16(payload));
    if (q8W) header = { ...header, q8: q8W };
    else if (header && typeof header === 'object' && 'q8' in header) {
        const { q8: _q, ...rest } = header;
        header = rest;
    }
    const sideBytes = side?.byteLength > 0
        ? (side instanceof Uint8Array ? side : new Uint8Array(side.buffer, side.byteOffset, side.byteLength))
        : null;
    const pBytes = bits?.byteLength ?? 0;
    const mainPad = sideBytes ? (4 - (pBytes % 4)) % 4 : 0;
    const sBytes = sideBytes?.byteLength ?? 0;
    // The lengths are stamped from what is framed here, never carried over:
    // a header that arrived with a side and is re-packed without one must
    // not promise the receiver bytes that are not there.
    const meta = header?.side && typeof header.side === 'object' ? header.side : null;
    let hdr = header;
    if (sideBytes) hdr = { ...header, side: { ...meta, pBytes, sBytes } };
    else if (meta && ('sBytes' in meta || 'pBytes' in meta)) {
        const { pBytes: _p, sBytes: _s, ...rest } = meta;
        hdr = { ...header, side: rest };
    }
    const json = new TextEncoder().encode(JSON.stringify(hdr));
    const start = 4 + json.length + ((4 - (json.length % 4)) % 4);
    const buf = new ArrayBuffer(start + pBytes + mainPad + sBytes);
    new DataView(buf).setUint32(0, json.length, true);
    new Uint8Array(buf, 4, json.length).set(json);
    if (bits) new Uint8Array(buf, start, pBytes).set(new Uint8Array(bits.buffer, bits.byteOffset, pBytes));
    if (sideBytes) new Uint8Array(buf, start + pBytes + mainPad, sBytes).set(sideBytes);
    return buf;
}

// --- q8 rows ---

const pad4 = (b) => b + ((4 - (b % 4)) % 4);

// Bytes of `n` q8 rows of width W: every row's block scales (f16), padded to
// 4, then every row's int8 values, padded to 4.
export const q8Bytes = (n, W) => pad4(n * Math.ceil(W / Q8_BLOCK) * 2) + pad4(n * W);

// Rows that arrived as q8, dequantized, and the bytes they arrived in.
// pack() re-sends those bytes when the same array goes on (a relay that
// re-packs a header), so nothing is quantized twice.
const q8Arrived = new WeakMap();

// `n` rows of width W (f16 bits as a Uint16Array, or f32) as q8. Per row,
// blocks of Q8_BLOCK values (the last may be short) share one scale
// s = f16(max |x| / 127), and each value is round(x / s) clamped to ±127
// (0 when s is 0). The scale is f16, so q * s is exact in f32, and a row that
// is already q * s quantizes back to the same q and s.
export function quantQ8(src, n, W) {
    const x = src instanceof Uint16Array ? fromF16(src) : src;
    const nb = Math.ceil(W / Q8_BLOCK);
    const out = new Uint8Array(q8Bytes(n, W));
    const raw = new Float32Array(n * nb);
    for (let r = 0; r < n; r++) {
        for (let b = 0; b < nb; b++) {
            const lo = r * W + b * Q8_BLOCK, hi = Math.min(r * W + W, lo + Q8_BLOCK);
            let amax = 0;
            for (let i = lo; i < hi; i++) { const a = Math.abs(x[i]); if (a > amax) amax = a; }
            raw[r * nb + b] = amax / 127;
        }
    }
    const sBits = toF16(raw), sc = fromF16(sBits);
    new Uint16Array(out.buffer, 0, n * nb).set(sBits);
    const q = new Int8Array(out.buffer, pad4(n * nb * 2), n * W);
    for (let r = 0; r < n; r++) {
        for (let b = 0; b < nb; b++) {
            const sv = sc[r * nb + b];
            if (!(sv > 0)) continue;
            const lo = r * W + b * Q8_BLOCK, hi = Math.min(r * W + W, lo + Q8_BLOCK);
            for (let i = lo; i < hi; i++) {
                const v = Math.round(x[i] / sv);
                q[i] = v > 127 ? 127 : v < -127 ? -127 : v;
            }
        }
    }
    return out;
}

// The inverse: `n` rows of width W as f32 (q * s, exact).
export function dequantQ8(bytes, n, W) {
    const nb = Math.ceil(W / Q8_BLOCK);
    if (bytes.byteLength < q8Bytes(n, W)) throw new Error('truncated q8 rows');
    const own = bytes.byteOffset % 4 === 0 ? bytes : bytes.slice();
    const sc = fromF16(new Uint16Array(own.buffer, own.byteOffset, n * nb));
    const q = new Int8Array(own.buffer, own.byteOffset + pad4(n * nb * 2), n * W);
    const out = new Float32Array(n * W);
    for (let r = 0; r < n; r++) {
        for (let b = 0; b < nb; b++) {
            const sv = sc[r * nb + b];
            const lo = r * W + b * Q8_BLOCK, hi = Math.min(r * W + W, lo + Q8_BLOCK);
            for (let i = lo; i < hi; i++) out[i] = q[i] * sv;
        }
    }
    return out;
}

// A q8 payload of `len` bytes at `off`, per the header's stamp, as f32 rows.
function unpackQ8(buf, header, off, len) {
    const W = header.q8, n = header.n;
    if (!Number.isInteger(W) || W <= 0 || !Number.isInteger(n) || n <= 0 || len !== q8Bytes(n, W)) {
        throw new Error('invalid q8 rows');
    }
    const bytes = new Uint8Array(buf, off, len).slice();
    const rows = dequantQ8(bytes, n, W);
    q8Arrived.set(rows, { W, bytes });
    return rows;
}

// The payload comes back as half bits, a Uint16Array, or as f32 rows when it
// was framed as q8 (`header.q8`); `side` comes back as a Uint8Array when
// `header.side.sBytes > 0`, else null.
export function unpack(buf) {
    const n = new DataView(buf).getUint32(0, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
    const start = 4 + n + ((4 - (n % 4)) % 4);
    const sf = header?.side;
    if (sf && typeof sf === 'object' && sf.sBytes > 0) {
        const { pBytes = 0, sBytes } = sf;
        if (!Number.isInteger(pBytes) || pBytes < 0 || pBytes % 2 !== 0
            || !Number.isInteger(sBytes) || sBytes < 0) {
            throw new Error('invalid side payload lengths');
        }
        const mainPad = (4 - (pBytes % 4)) % 4;
        const sideOff = start + pBytes + mainPad;
        if (sideOff + sBytes > buf.byteLength) throw new Error('truncated side payload');
        const payload = pBytes === 0 ? null
            : header.q8 != null ? unpackQ8(buf, header, start, pBytes)
            : new Uint16Array(buf, start, pBytes / 2);
        const side = new Uint8Array(buf, sideOff, sBytes);
        return { header, payload, side };
    }
    if (header?.q8 != null && buf.byteLength > start) {
        return { header, payload: unpackQ8(buf, header, start, buf.byteLength - start), side: null };
    }
    const payload = buf.byteLength > start ? new Uint16Array(buf, start) : null;
    return { header, payload, side: null };
}

// --- Fragmentation ---

// SCTP has a per-message size limit (Chrome advertises
// `a=max-message-size:262144`), and `ch.send()` throws above it. A prefill
// chunk of T_MAX rows is larger, so a message too big for one send is split
// into several, each with a 16-byte prefix:
//
//   [0..4)     u32  FRAG_MARK       0xFFFFFFFF
//   [4..8)     u32  message id      per link, wraps at 2^32
//   [8..12)    u32  fragment index
//   [12..16)   u32  fragment count
//   [16..)          the slice
//
// An unfragmented message starts with a JSON header length of a few hundred,
// so it cannot be confused with the marker. A message that fits (every decode
// step) is sent as-is, with no prefix.
//
// The channel is ordered and reliable, and `send()` pushes every fragment
// before it returns, so fragments arrive in order and do not interleave. The
// id and index are checked anyway, so a bug here throws instead of corrupting
// the residual stream.
export const FRAG_MARK = 0xFFFFFFFF;
export const FRAG_HEAD = 16;

// Size limit for one `ch.send()` when the connection does not report one.
// This is Chrome's advertised value. It also caps the value read from `sctp`:
// too high throws, too low costs one more fragment.
export const WIRE_DEFAULT = 262144;

export function wireLimit(pc) {
    const n = pc?.sctp?.maxMessageSize;
    return Number.isFinite(n) && n > FRAG_HEAD ? Math.min(n, WIRE_DEFAULT) : WIRE_DEFAULT;
}

// Split a packed message into wire-sized pieces. A message that fits is
// returned as-is in a one-element array, with no allocation or copy.
export function fragment(buf, limit = WIRE_DEFAULT, id = 0) {
    if (buf.byteLength <= limit) return [buf];
    // Slice on 4-byte boundaries, so every slice holds whole f32s.
    const body = Math.max(4, (limit - FRAG_HEAD) & ~3);
    const count = Math.ceil(buf.byteLength / body);
    const src = new Uint8Array(buf);
    const out = [];
    for (let i = 0; i < count; i++) {
        const slice = src.subarray(i * body, Math.min((i + 1) * body, src.length));
        const frame = new ArrayBuffer(FRAG_HEAD + slice.length);
        const dv = new DataView(frame);
        dv.setUint32(0, FRAG_MARK, true);
        dv.setUint32(4, id, true);
        dv.setUint32(8, i, true);
        dv.setUint32(12, count, true);
        new Uint8Array(frame, FRAG_HEAD).set(slice);
        out.push(frame);
    }
    return out;
}

// The largest message reassemble() will build. The largest valid one is a
// T_MAX prefill chunk of T_MAX * rowWidth * 2 bytes: about 1.3 MB on the 27B
// model, ~5.2 MB on Flash-Next's four streams. The limit stops a peer
// claiming a huge fragment count to make this tab buffer everything that
// follows.
export const MAX_MESSAGE = 32 * 1024 * 1024;
export const MIN_FRAG_BODY = 32;
export const MAX_FRAGMENTS = Math.ceil(MAX_MESSAGE / 4096);
const FRAG_OVERHEAD = 64;

// The receiving half. `state` is one plain object per link, owned by #attach.
// Returns the whole message, or null while fragments are still arriving. An
// unfragmented buffer is returned unchanged.
export function reassemble(state, buf) {
    if (buf.byteLength < FRAG_HEAD) return buf;
    const dv = new DataView(buf);
    if (dv.getUint32(0, true) !== FRAG_MARK) return buf;

    const id = dv.getUint32(4, true);
    const i = dv.getUint32(8, true);
    const count = dv.getUint32(12, true);
    const body = buf.byteLength - FRAG_HEAD;

    if (count < 1 || count > MAX_FRAGMENTS) {
        state.parts = null;
        throw new Error(`message ${id} has invalid fragment count ${count}`);
    }
    if (body <= 0 || (i < count - 1 && body < MIN_FRAG_BODY)) {
        state.parts = null;
        throw new Error(`fragment ${i} of message ${id} is too small (${body} B)`);
    }

    if (i === 0) {
        state.id = id;
        state.count = count;
        state.parts = [];
        state.bytes = 0;
    } else if (state.parts == null || state.id !== id || state.count !== count || state.parts.length !== i) {
        // Cannot happen over an ordered channel. Throwing loses one message
        // and avoids passing on a corrupt hidden state.
        state.parts = null;
        throw new Error(`fragment ${i} of message ${id} arrived out of order`);
    }
    state.bytes += buf.byteLength + FRAG_OVERHEAD;
    if (state.bytes > MAX_MESSAGE) {
        state.parts = null;
        throw new Error(`message ${id} is over ${MAX_MESSAGE / 1048576} MiB`);
    }
    state.parts.push(new Uint8Array(buf, FRAG_HEAD));
    if (state.parts.length < state.count) return null;

    const out = new Uint8Array(state.parts.reduce((n, s) => n + s.length, 0));
    let at = 0;
    for (const s of state.parts) { out.set(s, at); at += s.length; }
    state.parts = null;
    return out.buffer;
}

// How much a link's send buffer may hold before send() refuses a job. Chrome
// closes a datachannel when its buffer overruns (16 MiB), which would break
// every session sharing the link. A peer that has stopped draining will not
// return its jobs anyway.
export const SEND_HIGH_WATER = 8 * 1024 * 1024;

// SEND_HIGH_WATER applies to messages that carry a residual stream. Header-only
// messages (an ack, a token, an error) are tens of bytes and tell the far end
// that a job arrived, what it produced, or that it was refused. They must get
// through a backed-up link, so anything under SEND_SMALL is sent up to
// SEND_CEILING, which is below Chrome's limit.
export const SEND_SMALL = 4096;
export const SEND_CEILING = 12 * 1024 * 1024;

// Pacing (send()'s `pace`, DeepSeek V4.1's row-carrying jobs): a message that
// would take the link past SEND_HIGH_WATER waits in a per-link queue, in
// order, and goes out as the channel drains, instead of being refused. A
// refusal there turns into a `busy` error for the user's request; a wide
// DeepSeek row (~40 KB at f16) makes one prefill window of chunks a few MiB,
// so a slow link fills up on an ordinary prompt. The queue is checked every
// PACE_POLL_MS while it holds anything. PACE_MAX bounds it: past it send()
// refuses as before, which is the congestion-collapse path (route.js).
export const PACE_POLL_MS = 10;
export const PACE_MAX = 32 * 1024 * 1024;
// Least time between two backed-up warnings for one link while pacing.
const PACE_WARN_MS = 2000;

// --- Rate limiting ---

// What one link may deliver to this tab, as [per second, burst]. Anything over
// is dropped on arrival, before it is reassembled, parsed or routed, so a
// flood costs one counter update per frame.
//
// Sized for a link at its busiest: the hub's link to a peer carries every
// session routed through it. `bytes`: the burst fits many 256-row replays of
// the 27B model (about 5 MB each). `msgs`: decode traffic is a job, an ack and
// an answer per token, and a small model decodes at hundreds of tokens a
// second per chat (the tiny test model: ~280). The limit is about ten times
// that. Routing a header takes microseconds. The GPU is protected separately
// by Runner's MAX_QUEUE and MAX_SESSION_QUEUE.
//
// A dropped message is handled like any lost message: its ack never arrives
// and the sender repairs around this tab.
export const RATE = {
    bytes: [64 * 1024 * 1024, 128 * 1024 * 1024],
    frames: [20000, 40000],
    msgs: [5000, 10000],
};

// A token bucket: `rate` per second, holding at most `burst`. Starts full.
export function bucket(rate, burst, now = performance.now()) {
    let level = burst, at = now;
    return (n = 1, t = performance.now()) => {
        level = Math.min(burst, level + ((t - at) / 1000) * rate);
        at = t;
        if (level < n) return false;
        level -= n;
        return true;
    };
}

// --- Mesh ---

// Gathering is over at the null candidate a browser sends or the state
// change, whichever comes: node-datachannel only changes the state.
const iceDone = (pc) => new Promise((res) => {
    if (pc.iceGatheringState === 'complete') return res();
    pc.addEventListener('icecandidate', (e) => { if (!e.candidate) res(); });
    pc.addEventListener('icegatheringstatechange', () => { if (pc.iceGatheringState === 'complete') res(); });
    setTimeout(res, GATHER_MS);
});

// How long a held announcement waits for its links before it is sent anyway
// (see Mesh's #flush()). ICE takes about a second, longer through TURN.
export const LINK_WAIT_MS = 5000;

// How long seat() and enter() wait for the signaling server to answer.
const SEAT_WAIT_MS = 5000;

// How often a tab turned away from the full public demo tries again.
const FULL_RETRY_MS = 15000;

export class Mesh {
    // onMessage(header, payload, raw, from). `raw` is the whole reassembled
    // message as bytes, so a forwarder can pass it to send(), which fragments
    // it again for the next link's limit.
    //
    // `from` is the peer on the other end of the channel the message arrived
    // on. It comes from the connection, not the header, so the reverse path is
    // authenticated. route.js uses it to send a failure back one hop.
    //
    // `room` is the mesh to join (web/room.js), the global one by default.
    // `chats` is the limit on replies at once this tab asks for when its join
    // creates a private mesh (the server ignores it otherwise).
    // `sessions` is how many chats each peer keeps in memory, `snaps` how many
    // shared prefix slots it keeps, and `ctx` the context window in tokens,
    // asked for the same way.
    // `relayOnly` routes every link through TURN, so no peer learns this tab's
    // address. `rate`, `linkWait`, `readyTimeout`, `linkRetry`, `linkOpen`
    // and `fullRetry` override RATE, LINK_WAIT_MS, READY_TIMEOUT_MS,
    // LINK_RETRY_MS, LINK_OPEN_MS and FULL_RETRY_MS, for tests.
    // `server` is the signaling server's origin, e.g. 'https://clusterchat.io'.
    // `WebSocket` and `RTCPeerConnection` are the constructors to use.
    constructor({ onMessage, onChange, onRelease = null, rate = RATE, room = GLOBAL, chats = null, sessions = null,
                  snaps = null, ctx = null, relayOnly = true, noRelay = false,
                  server = location.origin,
                  WebSocket = globalThis.WebSocket,
                  RTCPeerConnection = globalThis.RTCPeerConnection,
                  client = null, ran = null,
                  linkWait = LINK_WAIT_MS, readyTimeout = READY_TIMEOUT_MS,
                  linkRetry = LINK_RETRY_MS, linkOpen = LINK_OPEN_MS,
                  fullRetry = FULL_RETRY_MS,
                  // Test-only (tools/mesh.gpu.test.mjs --high-water, --no-pace):
                  // a lower high-water mark, and pacing off (send() then
                  // refuses as it did before pacing).
                  highWater = SEND_HIGH_WATER, pace = true } = {}) {
        this.id = null;
        this.blocks = 0;            // L, the model's depth, from the welcome
        this.positions = 0;         // L + 2: what peers are placed on
        this.weightsUrl = null;     // the checkpoint the mesh runs, from the welcome
        this.minBlocks = 0;         // the smallest range the server will hand out
        this.range = null;          // [lo, hi) once assigned, null for a client
        this.peers = [];
        this.onMessage = onMessage;
        this.onChange = onChange;
        this.onRelease = onRelease;
        this.rate = rate;
        // Jobs with rows this tab sent, their rows and their bytes on the
        // wire (header and side included): bytes per row is what a hop costs.
        this.rowStats = { jobs: 0, rows: 0, bytes: 0 };
        // Messages send()'s `pace` queued, and ones dropped from a queue.
        this.pacing = { queued: 0, dropped: 0 };
        this.highWater = highWater;
        this.paceOn = pace;
        this.ice = ICE;             // until the welcome brings the real list
        this.links = new Map();     // id -> { pc, ch, offerer, transport }
        this.room = room;
        this.chats = chats;
        // Replies that may generate at once in this mesh, from the welcome.
        // Null for no limit.
        this.maxChats = null;
        this.askSessions = sessions;
        // Chats each peer keeps in memory in this mesh, from the welcome. Null
        // if the server sends none.
        this.sessions = null;
        this.askSnaps = snaps;
        // Shared prefix slots each peer keeps in this mesh, from the welcome.
        // Null if the server sends none (split.js's runnerSnaps() then picks
        // the default).
        this.snaps = null;
        this.askCtx = ctx;
        // The context window of this mesh's chats, from the welcome. Null if
        // the server sends none (split.js's runnerCtx() then picks the default).
        this.ctx = null;
        this.relayOnly = relayOnly;
        // `noRelay` (the CLI's --no-relay): a direct peer that leaves the TURN
        // servers out of its own ICE config, so a link to another direct peer
        // can only take a direct pair, or fails. A link to a relay-only peer
        // still works: that side's relay candidate pairs with this one's address.
        this.noRelay = noRelay && !relayOnly;
        this.server = server;
        this.client = client;       // what this peer says it is in its join; null for a page
        this.#ran = ran;            // tokens this peer's GPU has run (route.js's ran)
        // A closing tab's last event. Node has none; it calls stop().
        this.#onPageHide = () => { if (!this.#closed) this.reportRan(); };
        globalThis.addEventListener?.('pagehide', this.#onPageHide);
        this.#WebSocket = WebSocket;
        this.#RTCPeerConnection = RTCPeerConnection;
        this.linkWait = linkWait;
        this.readyTimeout = readyTimeout;
        this.linkRetry = linkRetry;
        this.linkOpen = linkOpen;
        this.fullRetry = fullRetry;
        this.authFailures = 0;      // offers/answers that failed the room's seal
        this.refused = null;        // why the server refused this tab, if it did
        // The public demo turned this tab away at its limit on tabs, and it
        // is retrying every FULL_RETRY_MS.
        this.full = false;
        // People chatting in this mesh and the limit on them (null for none),
        // from the welcome and every roster.
        this.people = 0;
        this.maxPeople = null;
        // How many times the server freed this tab's spot for being idle.
        this.idled = 0;
        // Why the signaling server has not welcomed this tab yet, for the page
        // to show while retrying. Null once welcomed.
        this.trouble = null;

        // Resolves on the first welcome, from whichever socket brings it. A
        // socket that errors, closes or hangs before its welcome is retried
        // with backoff (#dropped). Rejects only when the server refuses this
        // tab (#stopFor).
        this.ready = new Promise((resolve, reject) => {
            this.#welcomed = resolve;
            this.#refuse = (why) => reject(new Error(why));
        });
        this.ready.catch(() => {});     // avoid an unhandled rejection if nobody awaits it

        this.online = false;        // whether the signaling socket is up
        this.#connect();
    }

    #welcomed;
    #refuse;
    #WebSocket;
    #RTCPeerConnection;
    #hang = null;               // this socket's wait for its welcome
    #retries = new Map();       // peer id -> { delay, timer, attempt }: retrying a failed link
    #waits = new Map();         // peer id -> timer: waiting for the other peer's turn to offer
    #assigned = null;
    #watchdog = null;
    #reconnectTimer = null;     // backoff timer for #connect()
    #onPageHide = null;
    #backoff = RECONNECT_MIN_MS;
    #closed = false;            // stop() was called; do not reconnect
    #rejoining = false;         // this socket is a reconnect, not a first join
    #reclaiming = null;         // [lo, hi] awaiting assign confirmation on rejoin
    #pendingShrink = null;      // `have` deferred while awaiting reclaim assign
    #pendingGrow = null;        // [lo, hi] deferred until `ready` is announced
    #firstUrl;                  // the first welcome's weightsUrl (undefined before it)

    // Open the signaling socket. Called again after every drop.
    //
    // The roster is kept across a drop. The datachannels are peer to peer and
    // keep working, so a peer mid-generation continues while this reconnects.
    // While the socket is down no new peers are learned; `online` reports it.
    //
    // Each socket is dropped at most once, and only while it is the current
    // one. The watchdog closing a socket and that socket's later close event
    // must not open two replacements: the extra one would join the mesh as a
    // peer nothing controls.
    #connect() {
        if (this.#closed) return;
        const ws = new this.#WebSocket(new URL('/ws', this.server.replace(/^http/, 'ws')).href);
        this.ws = ws;
        let gone = false;
        const drop = (why) => {
            if (gone || ws !== this.ws) return;
            gone = true;
            try { ws.close(); } catch { /* already gone */ }
            this.#dropped(why);
        };
        this.#drop = drop;

        // A socket must be welcomed within READY_TIMEOUT_MS.
        clearTimeout(this.#hang);
        this.#hang = setTimeout(() => drop(`no response from the signaling server after ` +
            `${this.readyTimeout / 1000}s`), this.readyTimeout);

        ws.addEventListener('open', () => {
            if (gone || ws !== this.ws) return;
            this.#kick();
            // `join` is the first message on every socket: it names the mesh.
            // `model` comes from the invite link, so the server can recreate
            // the room with its model after a restart.
            this.#ws({ type: 'join', v: PROTOCOL, room: this.room.joinToken,
                       ...(this.room.model && { model: this.room.model }),
                       ...(this.client && { client: this.client }),
                       ...(this.chats && { chats: this.chats }),
                       ...(this.askSessions && { sessions: this.askSessions }),
                       ...(this.askSnaps && { snaps: this.askSnaps }),
                       ...(this.askCtx && { ctx: this.askCtx }) });
        });
        ws.addEventListener('message', (e) => {
            if (gone || ws !== this.ws) return;
            this.#kick();
            const m = JSON.parse(e.data);
            // The pong satisfies the server's liveness check, and traffic in
            // either direction stops a proxy closing the connection as idle.
            if (m.type === 'ping') { this.#ws({ type: 'pong' }); return; }
            this.#signal(m);
        });
        ws.addEventListener('close', (e) => {
            if (gone || ws !== this.ws) return;
            // The public demo at its limit on tabs: wait at the join card and
            // try again. A full private cluster is final.
            if (e.code === 4002 && !this.room.private) {
                this.full = true;
                drop('the public demo is full');
                return;
            }
            if (REFUSED[e.code]) this.#stopFor(REFUSED[e.code]);
            drop(`the connection to the signaling server closed (code ${e.code})`);
        });
        ws.addEventListener('error', () => drop('could not open a connection to the signaling server'));
    }

    #drop = null;               // the current socket's drop(), for the watchdog

    // Restart the silence timer. A tunnel can drop a socket without a close
    // event, so missing pings are the only signal.
    #kick() {
        this.online = true;
        clearTimeout(this.#watchdog);
        this.#watchdog = setTimeout(() => this.#drop?.('the signaling server went silent'),
            PING_TIMEOUT_MS);
    }

    #dropped(why) {
        clearTimeout(this.#watchdog);
        clearTimeout(this.#hang);
        clearTimeout(this.#reconnectTimer);
        this.#reconnectTimer = null;
        this.online = false;
        if (!this.#closed) {
            this.#rejoining = true;
            const wait = this.full ? this.fullRetry : this.#backoff;
            this.trouble = `${why}, retrying in ${Math.round(wait / 1000)}s`;
            console.warn(`signaling: ${this.trouble}`);
            this.#reconnectTimer = setTimeout(() => {
                this.#reconnectTimer = null;
                if (!this.#closed) this.#connect();
            }, wait);
            if (!this.full) this.#backoff = Math.min(this.#backoff * 2, RECONNECT_MAX_MS);
        }
        this.onChange?.();
    }

    // Stop reconnecting. The page is going away.
    #ran = null;

    // Tell the server how many tokens this peer's GPU ran, for the line it
    // logs when the peer leaves. Sent on leaving: stop(), or the page's
    // pagehide. A peer that crashes or loses its network sends nothing.
    reportRan() {
        const n = this.#ran?.() ?? 0;
        if (n) this.#ws({ type: 'ran', n });
    }

    #clearWait(id) {
        clearTimeout(this.#waits.get(id));
        this.#waits.delete(id);
    }

    #closeLinks() {
        for (const link of this.links.values()) {
            clearTimeout(link.openTimer);
            link.pc?.close?.();
        }
        this.links.clear();
        for (const r of this.#retries.values()) clearTimeout(r.timer);
        this.#retries.clear();
        for (const t of this.#waits.values()) clearTimeout(t);
        this.#waits.clear();
    }

    stop() {
        if (!this.#closed) this.reportRan();
        this.#closed = true;
        clearTimeout(this.#watchdog);
        clearTimeout(this.#hang);
        clearTimeout(this.#reconnectTimer);
        this.#reconnectTimer = null;
        clearTimeout(this.#held?.timer);
        this.#held = null;
        if (this.#onPageHide) {
            globalThis.removeEventListener?.('pagehide', this.#onPageHide);
            this.#onPageHide = null;
        }
        this.#closeLinks();
        try { this.ws.close(); } catch { /* gone */ }
    }

    // Stop permanently and record why: the server refused this tab, or put it
    // in a mesh it did not ask for. Every link is closed too, since in the
    // second case they may be to peers of the wrong mesh.
    #stopFor(why) {
        if (this.refused) return;
        this.refused = why;
        console.warn(`signaling: ${why}`);
        this.#refuse?.(why);
        this.stop();
        this.peers = [];
        this.onChange?.();
    }

    // My own roster entry, as the server and every other peer see me. `range`
    // holds the same range and arrives first, in the `assign` reply.
    get me() { return this.peers.find((p) => p.id === this.id); }

    // Every ready peer holding position `x`, lowest id first: the candidates
    // for a cursor at `x`. Unlike `wants`, this excludes peers that are not
    // ready, so a client never appears here.
    next(x) {
        return holders(this.readyPeers, x);
    }

    // Every position a peer holding `[lo, hi)` could hand a job over at, and
    // who is ready to take it there, e.g. `{ 11: [c], 12: [d], 13: [q, f],
    // 15: [] }`.
    //
    // An empty entry is a position nobody holds, where this peer must not
    // stop. plan() uses the map to walk back to the last position with a
    // taker.
    exits(lo, hi) {
        const out = new Map();
        for (let x = lo + 1; x <= Math.min(hi, this.positions); x++) {
            out.set(x, holders(this.readyPeers, x));
        }
        return out;
    }

    // How many positions peer `id` runs starting from `pos`. Used to choose
    // between two peers that can both take a job, since hop count dominates
    // decode latency.
    reach(id, pos) {
        const p = this.peers.find((q) => q.id === id);
        return holding(p) ? (p.have ?? p.hi) - pos : 0;
    }

    // Where a job of mine enters the network, and where an answer for me is
    // handed over. Ready holders only.
    get entry() { return this.next(0); }

    // The entry point as a relay: the first holder of position 0 I have an
    // open channel to, ready or not. Forwarding an answer needs no GPU, and
    // every peer links to it, so it reaches any addressee in one hop.
    get hub() { return holders(this.peers, 0).find((id) => this.#live(id)) ?? null; }

    // Whether the ready peers' ranges cover every position.
    get staffed() { return this.positions > 0 && covers(this.readyPeers, this.positions); }

    // The number of ready peers on the least-covered position. 0: not
    // runnable. 1: any departure there breaks the mesh. 2: any single peer can
    // leave. For display, not routing.
    get redundancy() {
        return this.positions > 0 ? minDepth(this.readyPeers, this.positions) : 0;
    }

    // Every peer that can run a job, with its range as the holding
    // `[lo, have)`, not the claim. `ready` means the peer's self-checks and
    // warm-up passed. `have` says which positions have loaded. All roster
    // queries above go through this.
    get readyPeers() { return this.peers.filter((p) => p.ready).map(served); }

    get coverage() { return coverage(this.readyPeers, this.positions); }

    // Whether an answer to a prompt of mine can reach me. For most peers that
    // means an open link to the entry point. For a peer that holds position 0,
    // the answer arrives from a holder of the last position, which may be me.
    // False for the second or so a new peer's ICE takes.
    get reachable() {
        const hub = holders(this.peers, 0);
        if (!hub.length) return false;
        if (!hub.includes(this.id)) return hub.some((id) => this.#live(id));
        const last = this.next(this.positions - 1);
        return last.includes(this.id) || last.some((id) => this.#live(id));
    }

    // Whether this peer can send a prompt: the model is covered, a job of mine
    // can enter, an answer can come back, and, if I am a ready holder short of
    // the end of the model, my own hand-off is open. A peer sees only its own
    // links. Another peer's broken link shows up as a failed route.
    get connected() {
        if (!this.staffed || !this.reachable) return false;

        const entry = this.entry;
        if (!entry.includes(this.id) && !entry.some((id) => this.#live(id))) return false;

        // My own hand-off: a job leaves this peer at whichever position in
        // `(lo, have]` plan() picks, so one reachable taker at any of them is
        // enough.
        const lo = this.range?.[0], have = this.me?.have ?? this.range?.[1];
        if (this.me?.ready && lo != null && have < this.positions) {
            for (const ids of this.exits(lo, have).values()) {
                if (ids.some((id) => id !== this.id && this.#live(id))) return true;
            }
            return false;
        }
        return true;
    }

    has(id) { return this.peers.some((p) => p.id === id); }

    // Whether an answer (`tok`) may arrive over the link to `id`: only from a
    // holder of the last position, which sampled it, or from a hub relaying
    // it. Uses the roster's claims, not `ready` peers: a claim only grows, so
    // a peer that just sampled a token passes.
    mayAnswer(id) {
        return holders(this.peers, this.positions - 1).includes(id)
            || holders(this.peers, 0).includes(id);
    }

    // Whether a message can be sent to this peer now: the channel is open, not
    // only an RTCPeerConnection gathering ICE.
    linked(id) { return this.#live(id); }

    // What each link actually negotiated: one entry per link, with the
    // candidate types ICE settled on (`host`, `srflx`, `prflx` or `relay`) at
    // each end. `relayed` is true when either end is the TURN relay, which is
    // the whole point of reading this: `relayOnly` forces a relay, but a
    // direct tab (?direct=1) falls back to one silently when two peers cannot
    // reach each other, and the fallback costs bandwidth the relay polices.
    //
    // Reads the field #readTransport() recorded when the channel opened, so
    // this is a plain getter with no getStats() behind it. `transport` is null
    // on a link that has not opened, or whose stats could not be read.
    get transports() {
        return [...this.links.entries()].map(([id, link]) => ({
            id,
            open: link.ch?.readyState === 'open',
            ...(link.transport ?? { local: null, remote: null, protocol: null, relayed: null }),
        }));
    }

    // State how many positions this tab can hold. Resolves to the range the
    // server assigns, or null if it assigns none (the capacity is below the
    // minimum). `claim(0)` gives a range back after a failed load.
    //
    // `at` requests an exact range: used on reconnect to keep weights already
    // in VRAM, and by `?at=` in peer.js. The server falls back to placement if
    // the range is invalid, so the caller must validate it.
    //
    // `grows` tells the server whether the claim will grow (#growClaim() in
    // engine.js), so a grower is placed away from other growers. It is sent
    // when it is a boolean, false included: left out, the server guesses
    // from the size, and a fixed claim of exactly the floor would pass as
    // growing.
    claim(cap, at = null, { grows } = {}) {
        this.#reclaiming = null;
        this.#pendingShrink = null;
        this.#pendingGrow = null;
        this.#ws(at ? { type: 'capacity', cap, lo: at[0], hi: at[1] }
                    : { type: 'capacity', cap, ...(typeof grows === 'boolean' && { grows }) });
        return new Promise((resolve, reject) => {
            const timer = setTimeout(
                () => reject(new Error(`the signaling server did not answer a capacity of ${cap} blocks`)),
                ASSIGN_TIMEOUT_MS);
            this.#assigned = (range) => { clearTimeout(timer); this.#assigned = null; resolve(range); };
        });
    }

    // Announce that this peer's blocks are loaded and warmed up. Until then
    // other peers do not route through it. Called once; #flush() sends it when
    // the links this peer needs are open.
    announceReady() { this.#wantReady = true; this.#flush(); }

    // Announce that everything below position `have` is downloaded and warmed
    // up. Called each time the holding grows; #flush() sends it. `have` only
    // rises: the server clamps it to the claim and rejects a lower value,
    // since sessions may be routed through the positions already announced.
    announceHave(have) {
        if (have <= (this.#wantHave ?? -1)) return;
        this.#wantHave = have;
        this.#flush();
    }

    // The ready gate. Other peers route through a ready peer, and a route
    // needs an open link, but a WebRTC link opens about a second after the
    // claim that asks for it. A peer that announced immediately could be sent
    // a job it cannot receive or pass on. So an announcement waits for the
    // links it needs (#missing()). After `linkWait` it is sent anyway, with a
    // warning, so a peer that cannot reach one neighbour still serves the
    // rest.
    //
    // `have` is announced in steps: the highest requested holding whose links
    // are open. `ready` is not sent before a requested `have`. When no `have`
    // was requested, the server counts the whole claim as held, so the links
    // are checked for the whole claim.
    //
    // Runs on every request, roster change, link open or close, and on the
    // `linkWait` timer.
    #flush() {
        if (!this.range || this.#reclaiming) return this.#settle();
        const [lo, hi] = this.range;
        const late = this.#held && performance.now() - this.#held.since >= this.linkWait;
        if (this.#wantHave == null) {
            if (this.#wantReady && !this.#announced && (late || !this.#missing(lo, hi).length)) {
                this.#announced = true;
                this.#ws({ type: 'ready' });
            }
            this.#flushGrow();
            return this.#settle();
        }
        const want = this.#wantHave;

        let h = want;
        if (!late) while (h > (this.#have ?? lo) && this.#missing(lo, h).length) h--;
        if (late && want > (this.#have ?? -1) && this.#missing(lo, want).length) {
            console.warn(`announcing positions up to ${want} with no open link to ` +
                `peer${this.#missing(lo, want).length === 1 ? '' : 's'} ${this.#missing(lo, want).join(', ')} ` +
                `after ${this.linkWait / 1000}s. Jobs may not get through them yet.`);
        }
        if (h > (this.#have ?? -1) && h > lo) {
            this.#have = h;
            this.#ws({ type: 'have', have: h });
        }
        if (this.#wantReady && !this.#announced && this.#have != null
            && (late || !this.#missing(lo, this.#have).length)) {
            this.#announced = true;
            this.#ws({ type: 'ready' });
        }
        this.#flushGrow();
        this.#settle();
    }

    #flushGrow() {
        if (!this.#announced || !this.#pendingGrow) return;
        const [lo, hi] = this.#pendingGrow;
        this.#pendingGrow = null;
        if (this.#ws({ type: 'grow', lo, hi }) && hi > (this.#have ?? -1)) this.#have = hi;
    }

    // Run a timer while an announcement is held, so #flush() runs again at
    // `linkWait`. Clear it when nothing is held.
    #settle() {
        const holding = !!this.range && !this.#reclaiming
            && (this.#wantHave != null && this.#wantHave > (this.#have ?? -1)
                || (this.#wantReady && !this.#announced));
        if (!holding) {
            clearTimeout(this.#held?.timer);
            this.#held = null;
            return;
        }
        if (this.#held) return;
        this.#held = { since: performance.now(), timer: setTimeout(() => this.#flush(), this.linkWait + 1) };
    }

    // The peers an announcement of the holding `[lo, h)` is waiting to link
    // to. For each side below that has ready holders, none of them linked,
    // all of that side's holders are returned. One open link per side is
    // enough, since routing prefers linked peers. Empty when nothing is
    // missing.
    //
    //   the hub     holders of position 0: where jobs enter and answers return
    //               (skipped if this peer holds position 0)
    //   below       holders of `lo - 1`: who hands jobs to this peer at `lo`
    //   above       holders of `h`: who this peer hands jobs to at its top
    #missing(lo, h) {
        const others = this.readyPeers.filter((p) => p.id !== this.id);
        const need = new Set();
        const side = (x) => {
            const who = holders(others, x);
            if (who.length && !who.some((id) => this.#live(id))) for (const id of who) need.add(id);
        };
        if (lo > 0) { side(0); side(lo - 1); }
        if (h < this.positions) side(h);
        return [...need];
    }

    // The peers a held announcement is waiting to link to, or null when
    // nothing is held. For a status line.
    get linking() {
        if (!this.#held || !this.range) return null;
        const missing = this.#missing(this.range[0], this.#wantHave ?? this.range[1]);
        return missing.length ? missing : null;
    }

    // Give back the unfilled tail `[have, hi)` of the claim. Nothing routes to
    // it, but placement counts claims, so keeping it would keep other peers
    // out of positions nobody serves.
    //
    // claim(0) gives up the whole range, and the server refuses that once a
    // peer is ready.
    releaseTail(have) {
        const cur = this.range ?? this.#reclaiming;
        const lo = cur?.[0] ?? 0;
        this.#wantHave = have;
        this.#pendingGrow = null;
        if (this.#reclaiming) {
            this.#pendingShrink = have;
            return;
        }
        this.range = [lo, have];
        if (have > (this.#have ?? -1) && have > lo && this.#ws({ type: 'have', have })) {
            this.#have = have;
        }
        this.#ws({ type: 'shrink' });
        this.#settle();
    }

    // Give up the whole holding, ready or not, and become a client. Used
    // when the GPU is lost: other peers stop routing here at once. A later
    // claim() starts the announcements from scratch.
    release() {
        this.range = null;
        this.#reclaiming = null;
        this.#pendingShrink = null;
        this.#pendingGrow = null;
        this.#wantReady = false;
        this.#announced = false;
        this.#wantHave = null;
        this.#have = null;
        clearTimeout(this.#held?.timer);
        this.#held = null;
        this.#ws({ type: 'release' });
    }

    // Announce a range widened by one position on either edge. Unlike claim(),
    // this widens a ready peer's range in place, and the server accepts both
    // numbers as given. No reply.
    //
    // Sent only once the new position is servable: served() trusts `lo`, so a
    // lower edge must not be announced before it is held.
    //
    // `#wantHave` is raised too. A reconnect re-states the holding from it,
    // and would otherwise announce only the top of the initial claim.
    // Gated on `#announced`: signal-room.js ignores `grow` before `ready`.
    grow(lo, hi) {
        if (hi > (this.#wantHave ?? -1)) this.#wantHave = hi;
        if (this.#reclaiming) {
            this.#pendingGrow = [lo, hi];
            return;
        }
        this.range = [lo, hi];
        if (!this.#announced) {
            this.#pendingGrow = [lo, hi];
            return;
        }
        this.#pendingGrow = null;
        if (this.#ws({ type: 'grow', lo, hi }) && hi > (this.#have ?? -1)) this.#have = hi;
    }

    #wantReady = false;   // announceReady() was called
    #announced = false;   // `ready` was sent
    #wantHave = null;     // the highest holding requested
    #have = null;         // the highest holding sent
    #held = null;         // { since, timer } while an announcement waits for links

    // Send a message to a peer I link to. Returns false if the link is not
    // open or is backed up; the caller treats the route as broken.
    //
    // `pace`: a message the link has no room for waits in the link's queue
    // (see PACE_POLL_MS) and send() returns true. Once anything waits, every
    // later message of a stream's size waits behind it, and so does a small
    // one for a session with something waiting (an ack excepted), so a link
    // still delivers in the order send() was called.
    send(id, header, payload = null, side = null, { pace = false } = {}) {
        if (!this.#live(id)) return false;
        const link = this.links.get(id);

        const raw = header instanceof ArrayBuffer;
        const buf = raw ? header : pack(header, payload, side);
        const small = buf.byteLength < SEND_SMALL;
        if (!raw && header?.k === 'job' && payload) {
            this.rowStats.jobs++;
            this.rowStats.rows += header.n ?? 0;
            this.rowStats.bytes += buf.byteLength;
        }

        const s = raw ? null : header?.s;
        if (link.paced?.length && (!small
            || (s != null && header.k !== 'ack' && link.paced.some((e) => e.s === s)))) {
            return this.#enqueue(link, buf, s);
        }

        // A backed-up channel takes no more jobs. Sending more would overrun
        // the buffer, and Chrome would close the channel and break every
        // session on this link. The router uses backedUp() to tell this
        // refusal from a link that is down.
        const mark = small ? SEND_CEILING : this.highWater;
        const queued = link.ch.bufferedAmount ?? 0;
        if (queued + buf.byteLength > mark) {
            if (pace && this.paceOn && !small) return this.#enqueue(link, buf, s);
            link.refusedAt = queued;
            console.warn(`link to peer ${id} is backed up (${this.#backlog(link)})`);
            return false;
        }
        if (!small) link.refusedAt = null;
        return this.#transmit(link, buf);
    }

    // Every fragment is sent before this returns, so the far end can
    // reassemble without reordering.
    #transmit(link, buf) {
        link.frag = (link.frag ?? 0) + 1;
        try {
            for (const part of fragment(buf, wireLimit(link.pc), link.frag)) link.ch.send(part);
        } catch (err) {
            link.refusedAt = null;
            this.#unpace(link);
            this.#linkFailed(link, `send failed (${err?.message ?? err})`);
            link.dead = true;
            return false;
        }
        link.sent = (link.sent ?? 0) + buf.byteLength;
        return true;
    }

    // Queue `buf` on a backed-up link (send()'s `pace`). False past PACE_MAX.
    #enqueue(link, buf, s) {
        const waiting = link.pacedBytes ?? 0;
        if (waiting + buf.byteLength > PACE_MAX) {
            link.refusedAt = link.ch.bufferedAmount ?? 0;
            console.warn(`link to peer ${link.id} is backed up (${this.#backlog(link)}); refusing`);
            return false;
        }
        (link.paced ??= []).push({ buf, s });
        link.pacedBytes = waiting + buf.byteLength;
        this.pacing.queued++;
        const now = performance.now();
        if (now - (link.paceWarned ?? -Infinity) >= PACE_WARN_MS) {
            link.paceWarned = now;
            console.warn(`link to peer ${link.id} is backed up (${this.#backlog(link)}); pacing`);
        }
        if (!link.paceTimer) link.paceTimer = setTimeout(() => this.#drain(link), PACE_POLL_MS);
        return true;
    }

    // Hand queued messages to the channel while it has room. A message goes
    // when it fits under SEND_HIGH_WATER, or when the channel is empty.
    #drain(link) {
        link.paceTimer = null;
        if (this.links.get(link.id) !== link || link.dead || link.ch?.readyState !== 'open') {
            return this.#unpace(link);
        }
        const q = link.paced ?? [];
        while (q.length) {
            const queued = link.ch.bufferedAmount ?? 0;
            if (queued > 0 && queued + q[0].buf.byteLength > this.highWater) break;
            const { buf } = q.shift();
            link.pacedBytes -= buf.byteLength;
            if (!this.#transmit(link, buf)) return;
        }
        if (q.length) link.paceTimer = setTimeout(() => this.#drain(link), PACE_POLL_MS);
        else this.onChange?.();
    }

    // Forget what a link has queued: all of it (the link is gone), or one
    // session's (route.js gave up on it there).
    #unpace(link, s = undefined) {
        if (!link.paced?.length) return;
        const keep = s === undefined ? [] : link.paced.filter((e) => e.s !== s);
        this.pacing.dropped += link.paced.length - keep.length;
        link.paced = keep;
        link.pacedBytes = keep.reduce((n, e) => n + e.buf.byteLength, 0);
        if (!keep.length) { clearTimeout(link.paceTimer); link.paceTimer = null; }
    }

    // Drop session `s`'s messages still queued for peer `id`.
    unpace(id, s) {
        const link = this.links.get(id);
        if (link) this.#unpace(link, s);
    }

    // How a backed-up link stands, for its warning: what the channel holds,
    // what waits behind it here, and how fast it drained since the last
    // check (bytes the channel took from send() less its growth, over the
    // time between). A stalled peer drains ~0; a slow link drains steadily.
    #backlog(link) {
        const now = performance.now(), queued = link.ch?.bufferedAmount ?? 0, sent = link.sent ?? 0;
        const mib = (b) => (b / 1048576).toFixed(1);
        let text = `${mib(queued)} MiB queued`;
        if (link.pacedBytes > 0) text += `, ${mib(link.pacedBytes)} MiB waiting here`;
        const m = link.drainMark;
        if (m && now > m.at) {
            const rate = Math.max(0, (sent - m.sent) - (queued - m.queued)) / ((now - m.at) / 1000);
            text += `, draining ${rate >= 1048576 ? `${mib(rate)} MiB/s` : `${(rate / 1024).toFixed(1)} KiB/s`}`
                + ` over the last ${((now - m.at) / 1000).toFixed(1)} s`;
        }
        link.drainMark = { at: now, sent, queued };
        return text;
    }

    // Bytes queued to go out on the link to `id`, including any waiting here
    // to be paced. route.js watches this while waiting for an ack, to tell a
    // slow link from a dead one.
    buffered(id) {
        const link = this.links.get(id);
        return (link?.ch?.bufferedAmount ?? 0) + (link?.pacedBytes ?? 0);
    }

    // Whether the link to `id` is open but has too much queued for send() to
    // add a job (either past SEND_HIGH_WATER, or because send() just refused
    // for queue headroom and the buffer has not drained since).
    backedUp(id) {
        const link = this.links.get(id);
        if (!this.#live(id) || link.dead) return false;
        const queued = this.buffered(id);
        if (queued > this.highWater) return true;
        if (link.refusedAt != null && queued >= link.refusedAt) return true;
        link.refusedAt = null;
        return false;
    }

    #live(id) { return this.links.get(id)?.ch?.readyState === 'open'; }

    // Whether a message already sent on this link can still be expected to
    // arrive: the channel is open and #linkFailed has not marked the link
    // dead (ICE failed, or the channel closed). route.js's ack wait uses this
    // to tell a link that is merely slow or lossy from one that is gone.
    //
    // Separate from linked()/#live(), which decide whether to *send*: a send
    // on a link about to be replaced is harmless, whereas waiting out a dead
    // one costs a whole session.
    alive(id) {
        const link = this.links.get(id);
        return link?.ch?.readyState === 'open' && !link.dead;
    }

    // Ask the signaling server for a seat before a reply generates. Resolves
    // { ok, max }: ok false means the mesh already has `max` replies
    // generating. With no answer within SEAT_WAIT_MS, or no open socket, it
    // resolves ok, so a signaling hiccup never blocks chatting. One request
    // at a time: the page sends one prompt at a time.
    seat() {
        return new Promise((resolve) => {
            if (!this.#ws({ type: 'chat-start' })) return resolve({ ok: true, max: this.maxChats });
            const timer = setTimeout(() => {
                this.#seating = null;
                resolve({ ok: true, max: this.maxChats });
            }, SEAT_WAIT_MS);
            this.#seating = { resolve, timer };
        });
    }

    // The reply has ended: give the seat back.
    unseat() { this.#ws({ type: 'chat-end' }); }

    #seating = null;

    // The visitor pressed Join: ask for a spot among the people chatting.
    // `lend` says this tab is about to hold part of the model, which needs
    // none. Resolves { ok }. Like seat(), a silent or missing socket resolves
    // ok: the server checks again when a reply starts.
    enter(lend) {
        return new Promise((resolve) => {
            if (!this.#ws({ type: 'enter', lend: !!lend })) return resolve({ ok: true });
            const timer = setTimeout(() => {
                this.#entering = null;
                resolve({ ok: true });
            }, SEAT_WAIT_MS);
            this.#entering = { resolve, timer };
        });
    }

    #entering = null;

    // Messages are dropped, not queued, when the socket is down. Each one
    // describes the roster at the time it was sent and would be stale later.
    // The reconnect re-sends the claim and readiness.
    #ws(msg) {
        if (this.ws?.readyState !== 1) return false;
        this.ws.send(JSON.stringify(msg));
        return true;
    }

    #signal(m) {
        if (m.type === 'welcome') {
            // A tab that asked for a private mesh and was put elsewhere, or
            // the reverse, stops here.
            if (!!m.private !== this.room.private) {
                this.#stopFor(this.room.private
                    ? 'the signaling server did not put this tab in its private cluster'
                    : 'the signaling server put this tab in a private cluster it did not ask for');
                return;
            }
            // The weights this tab loaded (manifest, tokenizer, and the
            // blocks in its VRAM) belong to the first welcome's checkpoint.
            // After a reconnect to a server that runs another one, reclaiming
            // the range would serve another model's layers: stop instead.
            // A source reference (sources.js: hf:..., raw:...) is the model
            // as it stands; only a URL is relative to the server.
            const url = !m.weightsUrl ? null
                : isSource(m.weightsUrl) ? m.weightsUrl : new URL(m.weightsUrl, this.server).href;
            if (this.#firstUrl !== undefined && this.#firstUrl !== url) {
                this.#stopFor("this cluster's model changed. Reload the page.");
                return;
            }
            // Joined: clear the welcome timeout and reset the backoff. Reset
            // here and not on `open`, so a server that accepts sockets and
            // never welcomes them is still backed off.
            clearTimeout(this.#hang);
            this.#backoff = RECONNECT_MIN_MS;
            this.trouble = null;
            this.full = false;
            const rejoin = this.#rejoining;
            const prevId = this.id;
            const held = this.#pendingGrow
                ?? (this.#reclaiming && this.#pendingShrink != null
                    ? [this.#reclaiming[0], this.#pendingShrink] : null)
                ?? this.#reclaiming
                ?? this.range;
            const sessions = Number.isInteger(m.sessions) && m.sessions >= 1 ? m.sessions : null;
            // A runner is sized once, so a different number after a reconnect
            // (a restarted server) does not apply to it.
            if (this.sessions != null && sessions !== this.sessions) {
                console.warn(`the cluster now keeps ${sessions ?? 'the default number of'} chats in `
                    + `memory per peer; this tab keeps ${this.sessions} until it is reloaded`);
            }
            const snaps = Number.isInteger(m.snaps) && m.snaps >= 1 ? m.snaps : null;
            if (this.snaps != null && snaps !== this.snaps) {
                console.warn(`the cluster now keeps ${snaps ?? 'the default number of'} shared `
                    + `prefixes per peer; this tab keeps ${this.snaps} until it is reloaded`);
            }
            const ctx = Number.isInteger(m.ctx) && m.ctx >= 1 ? m.ctx : null;
            if (this.ctx != null && ctx !== this.ctx) {
                console.warn(`the cluster now has a ${ctx ?? 'default'}-token context; this tab `
                    + `keeps ${this.ctx} tokens until it is reloaded`);
            }
            Object.assign(this, {
                id: m.id, blocks: m.blocks, positions: m.positions ?? 0,
                minBlocks: m.minBlocks, ice: m.ice ?? ICE,
                // Null if the server does not send one. The loader then uses
                // /checkpoint.json. A relative URL is on the server.
                weightsUrl: (this.#firstUrl ??= url),
                maxChats: m.maxChats ?? null,
                sessions: this.sessions ?? sessions,
                snaps: this.snaps ?? snaps,
                ctx: this.ctx ?? ctx,
            });
            this.#welcomed();

            // Every datachannel from before a reconnect (or an id change)
            // carries the old peer id at the remote end and must be torn down
            // so #sync() establishes fresh links under the new id.
            if (rejoin || (prevId != null && prevId !== m.id)) {
                this.#closeLinks();
            }

            // After a reconnect the server sees a new peer: new id, no range,
            // not ready. The weights are still in VRAM, so re-send the claim
            // and wait for `assign` to confirm the exact range before flushing.
            if (rejoin) {
                this.#rejoining = false;
                this.#pendingShrink = null;
                this.#pendingGrow = null;
                if (held) {
                    this.#ws({ type: 'capacity', cap: held[1] - held[0],
                               lo: held[0], hi: held[1] });
                    this.#reclaiming = held;
                    this.range = null;
                    // Placement resets `have` to `lo`, so the holding and
                    // readiness are announced again through #flush() once
                    // `assign` confirms the reclaimed range.
                    this.#have = null;
                    this.#announced = false;
                    clearTimeout(this.#held?.timer);
                    this.#held = null;
                }
            }
        }
        if (m.type === 'assign') {
            const got = m.lo == null ? null : [m.lo, m.hi];
            if (this.#reclaiming) {
                const want = this.#reclaiming;
                this.#reclaiming = null;
                if (!got || got[0] !== want[0] || got[1] !== want[1]) {
                    this.#pendingShrink = null;
                    this.#pendingGrow = null;
                    console.warn(`reclaim of [${want[0]}, ${want[1]}) was granted `
                        + `${got ? `[${got[0]}, ${got[1]})` : 'nothing'}; releasing`);
                    this.release();
                    this.onRelease?.(want, got);
                } else {
                    this.range = got;
                    const grow = this.#pendingGrow;
                    if (this.#pendingShrink != null) {
                        const have = this.#pendingShrink;
                        this.#pendingShrink = null;
                        this.releaseTail(have);
                    }
                    if (grow) {
                        this.#pendingGrow = grow;
                        this.range = [...grow];
                    }
                }
            } else {
                this.range = got;
            }
            this.#assigned?.(this.range);
        }
        if (m.type === 'welcome' || m.type === 'roster' || m.type === 'assign') {
            if (m.peers) this.peers = m.peers;
            if (Number.isInteger(m.people)) this.people = m.people;
            if ('maxPeople' in m) this.maxPeople = m.maxPeople ?? null;
            this.#sync();
            this.#flush();
            this.onChange?.();
        }
        if (m.type === 'chat') {
            const wait = this.#seating;
            this.#seating = null;
            if (wait) {
                clearTimeout(wait.timer);
                wait.resolve({ ok: m.ok !== false, max: m.max ?? null, full: m.full === true });
            }
        }
        if (m.type === 'entered') {
            const wait = this.#entering;
            this.#entering = null;
            if (wait) { clearTimeout(wait.timer); wait.resolve({ ok: m.ok !== false }); }
        }
        if (m.type === 'idle') {
            this.idled++;
            this.onChange?.();
        }
        if (m.type === 'offer') this.#answer(m).catch((e) => console.warn(e.message));
        if (m.type === 'answer') this.#answered(m).catch((e) => console.warn(e.message));
    }

    // Who peer `p` links to: the holders of position 0 (the hub), plus the
    // holders of every position it could hand a job over at. That is any of
    // `(lo, hi]`, since plan() in route.js may stop anywhere in its holding.
    //
    // Not filtered on readiness: a client must be on the entry point's list,
    // or nobody opens a channel to it.
    //
    // Uses the whole claim, not `have`, so #sync() never prunes a link a live
    // session is pinned across, and the link set depends only on the roster.
    //
    // The initial claim is broadcast before it is downloaded, so links to a
    // new peer open while it fetches. A grow() is announced only once the
    // position is servable, so its links can open about a second late.
    // Routing tolerates an unlinked holder.
    #targets(p) {
        const t = new Set(holders(this.peers, 0));
        if (holding(p)) {
            const top = Math.min(p.hi, this.positions - 1);
            for (let x = p.lo + 1; x <= top; x++) for (const id of holders(this.peers, x)) t.add(id);
        }
        t.delete(p.id);
        return t;
    }

    // Who I link to: the symmetric closure of #targets. Both ends compute the
    // same set from the same roster, and the lower id offers. Uses
    // `this.range`, not `this.me`, because the `assign` reply arrives before
    // the roster broadcast with the same range.
    get wants() {
        const me = { id: this.id, lo: this.range?.[0] ?? null, hi: this.range?.[1] ?? null };
        const set = this.#targets(me);
        for (const p of this.peers) {
            if (p.id !== this.id && this.#targets(p).has(this.id)) set.add(p.id);
        }
        return [...set].sort((a, b) => a - b);
    }

    // Bring the links in line with `wants`. Links are keyed by peer, so a join
    // only adds links and in-flight work is unaffected. A link closes only
    // when its peer leaves, stops being a neighbour, or the link is dead.
    #sync() {
        if (this.id == null) return;
        const want = new Set(this.wants);

        // Prune first, so a failed connection is replaced in the same pass.
        // Runs on every roster change and on a failed link's retry timer
        // (#linkFailed).
        for (const [id, link] of this.links) {
            const dead = link.dead || link.pc.connectionState === 'failed'
                || link.pc.connectionState === 'closed';
            if (!want.has(id) || !this.has(id) || dead) {
                this.links.delete(id);        // before close(), so #linkFailed ignores it
                clearTimeout(link.openTimer);
                link.pc.close();
            }
        }
        for (const [id, r] of this.#retries) {
            if (!want.has(id)) { clearTimeout(r.timer); this.#retries.delete(id); }
        }
        for (const [id, t] of this.#waits) {
            if (!want.has(id) || this.links.has(id)) { clearTimeout(t); this.#waits.delete(id); }
        }

        // The lower id offers first (attempt 0); on subsequent attempts after
        // an open failure the offerer role alternates so asymmetric NATs try
        // both directions. A peer waiting for the other side's turn arms a
        // `linkOpen` fallback timer so a lost offer never deadlocks.
        for (const id of want) {
            if (this.links.has(id)) continue;
            const r = this.#retries.get(id);
            if (r?.timer != null) continue;
            const attempt = r?.attempt ?? 0;
            const myTurn = (attempt % 2 === 0) ? (this.id < id) : (this.id > id);
            if (myTurn) {
                this.#clearWait(id);
                this.#offer(id).catch((e) => console.warn(`offer to peer ${id}: ${e.message}`));
            } else if (!this.#waits.has(id)) {
                this.#waits.set(id, setTimeout(() => {
                    this.#waits.delete(id);
                    if (this.#closed || this.links.has(id)) return;
                    const rec = this.#retries.get(id) ?? { delay: this.linkRetry[0], timer: null, attempt: 0 };
                    rec.attempt++;
                    this.#retries.set(id, rec);
                    this.#sync();
                }, this.linkOpen));
            }
        }
    }

    #attach(link, ch) {
        ch.binaryType = 'arraybuffer';
        link.ch = ch;
        // Reassembly state is per link, because fragment ids are per link. One
        // message at a time: the channel is ordered and send() sends a
        // message's fragments together.
        const frag = {};
        // Buckets are per channel, so a new link starts with a full budget.
        // Bytes and frames are charged per frame before reassembly, and
        // messages once reassembled. If a fragment is dropped, reassembly of
        // that message fails on its next fragment.
        const bytes = bucket(...this.rate.bytes);
        const frames = bucket(...(this.rate.frames ?? RATE.frames));
        const msgs = bucket(...this.rate.msgs);
        link.dropped = 0;
        let warned = 0;
        const drop = (why) => {
            link.dropped++;
            const now = performance.now();
            if (now - warned < 1000) return;
            warned = now;
            console.warn(`peer ${link.id ?? '?'}: ${why} (${link.dropped} dropped so far)`);
        };
        ch.addEventListener('message', (ev) => {
            if (!(ev.data instanceof ArrayBuffer)) return drop('a message that is not binary');
            if (!bytes(ev.data.byteLength)) return drop('over the byte rate');
            if (!frames()) return drop('over the frame rate');
            let raw, header, payload, side;
            try {
                raw = reassemble(frag, ev.data);
                if (!raw) return;             // more fragments to come
                if (!msgs()) return drop('over the message rate');
                // `raw` is the reassembled message. Forwarding fragments it
                // again for the next link's limit.
                ({ header, payload, side } = unpack(raw));
                if (header === null || typeof header !== 'object') throw new Error('header is not an object');
            } catch (err) {
                console.warn(`peer ${link.id ?? '?'}: ${err.message}`);
                return;
            }
            this.onMessage?.(header, payload, raw, link.id, side);
        });
        // `connected` changes when a channel opens or closes, and no roster
        // message arrives then, so notify the UI here. A held announcement may
        // also be ready to send (#flush()).
        ch.addEventListener('open', () => {
            link.opened = true;
            // The link is up: reset this peer's retry backoff and offerer turn.
            clearTimeout(link.openTimer);
            this.#clearWait(link.id);
            clearTimeout(this.#retries.get(link.id)?.timer);
            this.#retries.delete(link.id);
            this.#flush();
            this.onChange?.();
            // Diagnostics only, and not awaited: the link is already usable.
            this.#readTransport(link).catch(() => { /* reported inside */ });
        });
        ch.addEventListener('close', () => {
            this.#linkFailed(link, 'closed');
            this.#flush();
            this.onChange?.();
        });
    }

    // Record which candidate pair ICE settled on, once, when the channel
    // opens, and log it. Nothing in the mesh reads the result: it is here so
    // that a GPU peer's log says whether its link to another GPU went direct
    // or through the relay, which is otherwise invisible from outside the
    // browser (see `transports`). Any failure leaves `link.transport` null;
    // this must never affect the link.
    async #readTransport(link) {
        let pair = null, local = null, remote = null;
        try {
            const stats = await link.pc.getStats?.();
            if (!stats) return;
            // The pair in use. An ICE restart can leave an older nominated
            // pair in the report, so succeeded wins over nominated alone.
            for (const r of stats.values()) {
                if (r.type !== 'candidate-pair') continue;
                if (r.state === 'succeeded' && r.nominated) { pair = r; break; }
                if (r.state === 'succeeded' || (r.nominated && !pair)) pair = r;
            }
            if (!pair) return;
            local = stats.get(pair.localCandidateId);
            remote = stats.get(pair.remoteCandidateId);
        } catch (err) {
            console.warn(`peer ${link.id}: could not read the link's transport: ${err.message}`);
            return;
        }
        // A link let go while getStats() was in flight is not worth reporting.
        if (link.dead || this.links.get(link.id) !== link) return;

        const t = {
            local: local?.candidateType ?? null,
            remote: remote?.candidateType ?? null,
            protocol: local?.protocol ?? null,
            relayed: local?.candidateType === 'relay' || remote?.candidateType === 'relay',
        };
        link.transport = t;
        // Relayed is expected on a relay-only tab and notable on a direct one.
        const how = t.relayed
            ? (this.relayOnly ? 'through the TURN relay, as this tab asks for'
                              : 'through the TURN relay: no direct route was found')
            : 'direct';
        // The peer's claim, so a log line says which stretch of the ring it is.
        const p = this.peers.find((q) => q.id === link.id);
        const at = p?.lo != null && p?.hi != null ? ` [positions ${p.lo}–${p.hi - 1}]` : '';
        console.info(`link to peer ${link.id}${at}: ${t.local} to ${t.remote} over `
            + `${t.protocol ?? '?'} (${how})`);
        this.onChange?.();
    }

    // Detect a link that will not open or has failed: its ICE failed, its
    // channel closed, or it has not opened within `linkOpen`. Runs on both
    // ends. After an open failure the offerer role alternates; after a drop of
    // a previously-open link, whichever side noticed it takes the next turn.
    #watch(link) {
        const { pc } = link;
        pc.addEventListener?.('connectionstatechange', () => {
            if (pc.connectionState === 'failed') this.#linkFailed(link, 'failed');
        });
        // Some browsers lack connectionState and report failure only here.
        pc.addEventListener?.('iceconnectionstatechange', () => {
            if (pc.iceConnectionState === 'failed') this.#linkFailed(link, 'failed');
        });
        link.openTimer = setTimeout(() => {
            if (link.ch?.readyState !== 'open') {
                this.#linkFailed(link, `did not open within ${this.linkOpen / 1000}s`);
            }
        }, this.linkOpen);
    }

    // Mark a link dead and schedule a #sync() to replace it, after this peer's
    // backoff (LINK_RETRY_MS). One timer per peer. The backoff doubles each
    // time it fires and resets when a link to that peer opens.
    #linkFailed(link, why) {
        if (link.dead || this.#closed || this.links.get(link.id) !== link) return;
        link.dead = true;
        this.#unpace(link);
        clearTimeout(link.openTimer);
        const [first, max] = this.linkRetry;
        const r = this.#retries.get(link.id) ?? { delay: first, timer: null, attempt: 0 };
        // If this link previously opened and later dropped, take the next turn
        // immediately so a one-sided drop heals in one backoff. Otherwise (it
        // never opened, e.g. asymmetric NAT/ICE), alternate roles so the other
        // peer gets to offer.
        if (link.opened) {
            r.attempt = this.id < link.id ? 0 : 1;
        } else {
            r.attempt++;
        }
        this.#retries.set(link.id, r);
        if (r.timer == null) {
            console.warn(`link to peer ${link.id} ${why}. Trying again in ${r.delay / 1000}s.`);
            r.timer = setTimeout(() => {
                r.timer = null;
                r.delay = Math.min(r.delay * 2, max);
                this.#sync();
                this.onChange?.();
            }, r.delay);
        }
        this.onChange?.();
    }

    async #offer(to) {
        if (this.#closed) return;
        const pc = new this.#RTCPeerConnection(this.#rtcConfig());
        const link = { pc, ch: null, offerer: true, id: to, opened: false, answered: false };
        this.links.set(to, link);                 // before any await, so #sync cannot offer twice
        this.#watch(link);
        this.#attach(link, pc.createDataChannel('mesh', { ordered: true }));

        try {
            const offer = await pc.createOffer();
            if (this.links.get(to) !== link || this.#closed) return;
            await pc.setLocalDescription(offer);
            if (this.links.get(to) !== link || this.#closed) return;
            await iceDone(pc);
            if (this.links.get(to) !== link || this.#closed || !pc.localDescription) return;
            const sealed = await this.#seal(to, 'offer', pc.localDescription);
            if (this.links.get(to) !== link || this.#closed) return;
            this.#ws(sealed);
        } catch (err) {
            if (this.links.get(to) !== link || this.#closed) return;
            throw err;
        }
    }

    // Seal an outgoing SDP to this room. `from` and `to` are in the MAC, so
    // the server cannot relabel or redirect it. A plain object is sent, not
    // the RTCSessionDescription, so the sealed fields are the sent fields.
    async #seal(to, kind, desc) {
        const sdp = { type: desc.type, sdp: this.relayOnly ? relayOnlySdp(desc.sdp) : desc.sdp };
        const { mac } = await this.room.seal({ kind, from: this.id, to, sdp });
        return { type: 'signal', to, kind, sdp, ...(mac != null && { mac }) };
    }

    #rtcConfig() {
        const iceServers = this.noRelay ? withoutTurn(this.ice) : this.ice;
        return { iceServers, iceTransportPolicy: this.relayOnly ? 'relay' : 'all' };
    }

    // Whether the welcome brought a TURN relay. In relay-only mode no link can
    // open without one.
    get relay() { return hasTurn(this.ice); }

    // Whether an arriving offer or answer carries this room's seal. A failure
    // is counted and the message is dropped.
    async #verified(m) {
        if (await this.room.verify({ kind: m.type, from: m.from, to: this.id, sdp: m.sdp, mac: m.mac })) {
            return true;
        }
        this.authFailures++;
        console.warn(`dropped an ${m.type} from peer ${m.from}: it does not carry this cluster's seal`);
        this.onChange?.();
        return false;
    }

    async #answered(m) {
        const link = this.links.get(m.from);
        if (!link?.offerer || this.#closed) return;
        if (!(await this.#verified(m))) return;
        if (this.links.get(m.from) !== link || this.#closed) return;     // replaced meanwhile
        link.answered = true;
        await link.pc.setRemoteDescription(m.sdp);
    }

    // Answer an offer. Either peer may offer (lower id first; roles alternate
    // on open failure, and either side may re-offer after a drop). If both
    // peers have an unanswered, unopened outgoing offer in flight at once
    // (glare), the lower id is impolite (keeps its offer and ignores the
    // incoming one) and the higher id is polite (closes its pending offer and
    // answers). An offer arriving after our offer was already answered, or
    // while our link is dead or open, replaces the existing link.
    async #answer(m) {
        const { from, sdp } = m;
        if (this.#closed || this.id == null) return;
        // Verified before the existing link is closed, so an unsealed offer
        // cannot close a working link.
        if (!(await this.#verified(m))) return;
        if (this.#closed) return;
        const existing = this.links.get(from);
        if (existing) {
            const dead = existing.dead || existing.pc?.connectionState === 'failed'
                || existing.pc?.connectionState === 'closed';
            const glare = existing.offerer && !existing.answered && !existing.opened && !dead;
            if (glare && this.id < from) return;     // impolite (lower id) keeps its offer
            this.links.delete(from);
            clearTimeout(existing.openTimer);
            this.#unpace(existing);
            existing.pc?.close?.();
        }
        this.#clearWait(from);
        const r = this.#retries.get(from);
        if (r?.timer != null) { clearTimeout(r.timer); r.timer = null; }

        const pc = new this.#RTCPeerConnection(this.#rtcConfig());
        const link = { pc, ch: null, offerer: false, id: from, opened: false, answered: false };
        this.links.set(from, link);
        this.#watch(link);
        pc.addEventListener('datachannel', (e) => {
            if (this.links.get(from) !== link || this.#closed) return;
            this.#attach(link, e.channel);
            this.onChange?.();
        });

        try {
            await pc.setRemoteDescription(sdp);
            if (this.links.get(from) !== link || this.#closed) return;
            const ans = await pc.createAnswer();
            if (this.links.get(from) !== link || this.#closed) return;
            await pc.setLocalDescription(ans);
            if (this.links.get(from) !== link || this.#closed) return;
            await iceDone(pc);
            if (this.links.get(from) !== link || this.#closed || !pc.localDescription) return;
            const sealed = await this.#seal(from, 'answer', pc.localDescription);
            if (this.links.get(from) !== link || this.#closed) return;
            this.#ws(sealed);
        } catch (err) {
            if (this.links.get(from) !== link || this.#closed) return;
            throw err;
        }
    }
}
