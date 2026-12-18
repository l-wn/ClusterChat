// Signaling for the peer mesh:
//
//   1. Give every peer an id and, once it states its capacity, a range of
//      positions placed by web/split.js.
//   2. Relay each peer's holding and readiness, and broadcast the roster.
//   3. Relay SDP between two peers of the same mesh.
//   4. Ping every peer, and drop one that stops answering.
//
// Each mesh (the global one, and one per private invite) is a Room
// (signal-room.js). The messages are listed in docs/architecture.md (Joining).
//
//   node signal-server.js        # ws://127.0.0.1:8080, proxied at /ws by Caddy

import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { dirname, join } from 'node:path';
import { createHash, createHmac } from 'node:crypto';
import { WebSocketServer } from 'ws';
import { costDims, floorBlocks, blockBytes, positions, headPos, SESSIONS, PROTOCOL,
         CONTEXTS, runnerCtx, MAX_PRIVATE_SNAPS as DEFAULT_MAX_PRIVATE_SNAPS,
         SNAP_SLOTS } from './web/split.js';
import { Room } from './signal-room.js';
import { LEGACY_MODEL, isModelRef } from './web/room.js';
import { isSource } from './web/model/sources.js';
import { makeModelStore, openModelRef, truncateUtf8 } from './signal-models.js';

const PORT = Number(process.env.PORT ?? 8080);

// Loopback only by default: in the deploy every socket arrives through Caddy.
// HOST=0.0.0.0 opens it to a LAN for a local mesh.
const HOST = process.env.HOST || '127.0.0.1';

// Pages allowed to open a socket, by Origin header, so another site cannot
// connect its visitors' browsers to the mesh. Any localhost port is allowed,
// for local runs and the test harness. A client with no Origin is not a
// browser (the Node tests) and could send any Origin, so it is allowed.
const ALLOWED_ORIGINS = new Set((process.env.ALLOWED_ORIGINS
    ?? 'https://clusterchat.io')
    .split(',').map((o) => o.trim()).filter(Boolean));
const LOCAL_ORIGIN = /^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/;
const originAllowed = (origin) => !origin || ALLOWED_ORIGINS.has(origin) || LOCAL_ORIGIN.test(origin);

// Maximum sockets per client address. The address is Cloudflare's
// CF-Connecting-IP, which exists only behind the tunnel. A local run has none
// and is not limited.
const MAX_CONN_PER_IP = Number(process.env.MAX_CONN_PER_IP) || 16;

// The largest message a peer sends is an SDP offer or answer, a few KiB.
const MAX_PAYLOAD = 64 * 1024;

// The server reads the same manifest the peers download, for the model's
// depth and the dimensions used to convert MIN_BYTES (split.js) into blocks.
//
// The checkpoint comes from ./checkpoint.json (CHECKPOINT overrides the path),
// the file loader.js also fetches, so the server and every page agree:
//
//   url      the global checkpoint: what a private link naming no model runs
//            (LEGACY_MODEL), and the public demo unless `demo` says otherwise.
//            WEIGHTS_URL overrides it.
//   demo     the id of the `models` entry the public demo runs. Optional.
//            DEMO_MODEL overrides it, and a WEIGHTS_URL override makes the
//            server ignore it (DEMO_MODEL still applies), so a test or a
//            self-hosted server pointing at its own checkpoint runs that one.
//   models   the models a private cluster can run, each
//            { id, name, url }. The create page offers them, and an invite
//            link names one by id (web/room.js). Optional.
//
// A `/weights/<dir>` URL is read from disk next to the checkpoint file (Caddy
// serves that directory as the site root).
//
// The files under a published weights URL must never change: a browser may
// hold a cached copy of any of them. A new conversion gets a new directory.
const CHECKPOINT = process.env.CHECKPOINT || './checkpoint.json';

const checkpoint = (() => {
    try {
        return JSON.parse(readFileSync(CHECKPOINT, 'utf8'));
    } catch (e) {
        console.warn(`could not read ${CHECKPOINT}: ${e.message}`);
        return null;
    }
})();

function checkpointUrl() {
    if (!checkpoint) return null;
    if (typeof checkpoint.url !== 'string' || !checkpoint.url) {
        console.warn(`${CHECKPOINT} has no "url". Expected { "url": "/weights/<dir>" }`);
        return null;
    }
    return checkUrl(checkpoint.url.replace(/\/$/, ''), CHECKPOINT);
}

// The URL must be same-origin (`/weights/<dir>`) or absolute with a scheme. A
// bare host is rejected: the browser would read it as a relative path.
function checkUrl(url, where) {
    // A source reference (web/model/sources.js): `hf:<org>/<name>`, `raw:<url>`.
    if (url.startsWith('/') || /^https?:\/\//.test(url) || isSource(url)) return url;
    console.warn(`${where}: "${url}" has no scheme and is not a rooted path. Use ` +
        `"/weights/<dir>" for a checkpoint in this repo, or "https://<host>/<prefix>" ` +
        `for a remote one. The browser reads a bare host as a relative path.`);
    return null;
}

// `||`, not `??`: an empty `WEIGHTS_URL=` in .env must not override the file.
const WEIGHTS_URL = process.env.WEIGHTS_URL
    || checkpointUrl()
    || 'https://weights.clusterchat.io/smollm2';

// The manifest for a checkpoint: read from disk for a same-origin
// `/weights/<dir>`, fetched otherwise. MANIFEST overrides the global mesh's.
const localManifest = (url) =>
    isSource(url) ? null : url.startsWith('/') ? join(dirname(CHECKPOINT), `.${url}`, 'manifest.json') : null;

// A catalog entry that is a source reference is opened here (its config and
// headers, no weights) and pinned: `pinned` maps what the file says to the
// exact reference peers are handed, so they all load the same commit.
const pinned = new Map();

async function readManifest(url, file = localManifest(url)) {
    if (isSource(url)) {
        try {
            const source = await openModelRef(url, {
                root: dirname(CHECKPOINT),
                token: process.env.HF_TOKEN || null,
            });
            pinned.set(url, source.ref);
            if (source.notice) console.warn(`  ${source.notice}`);
            return await source.manifest();
        } catch (e) {
            console.warn(`could not open ${url}: ${e.message}`);
            return null;
        }
    }
    if (file) {
        try {
            return JSON.parse(readFileSync(file, 'utf8'));
        } catch { /* not on disk; try the weight host */ }
    }
    try {
        const r = await fetch(`${url}/manifest.json`, { signal: AbortSignal.timeout(10000) });
        if (r.ok) return await r.json();
        console.warn(`${url}/manifest.json: ${r.status}`);
    } catch (e) {
        console.warn(`could not fetch ${url}/manifest.json: ${e.message}`);
    }
    return null;
}

const count = (v, d) => Number.isInteger(Number(v)) && Number(v) >= 1 ? Number(v) : d;

// What the server needs to know about a model to place peers on it:
//
//   blocks      its depth, which a peer checks against its manifest
//   positions   the length of the line that placement and coverage use
//   head        the head's position on that line
//   minBlocks   the smallest range handed out
//
// and its context windows: every chat's, in tokens, is meshCtx in the global
// mesh and in a private one whose creator chose none, otherwise the creator's
// choice capped by maxPrivateCtx (MESH_CTX and MAX_PRIVATE_CTX). Always a
// length in split.js's CONTEXTS that the model's n_pos covers. Peers size
// their KV pool for it, so a longer window costs VRAM and leaves fewer blocks
// per peer.
//
// N_LAYER and MIN_BLOCKS override the global mesh's, for tests and for a
// server that cannot reach its manifest. A peer refuses to boot if its range
// does not fit its own manifest, so a wrong N_LAYER is reported immediately.
function geometry(manifest, { nLayer, minBlocks } = {}) {
    const dims = manifest && costDims(manifest);
    const blocks = count(nLayer, dims?.n_layer ?? 30);
    const line = positions(blocks);
    const ctxFor = (n) => runnerCtx(n, null, manifest?.n_pos);
    const maxPrivateCtx = ctxFor(count(process.env.MAX_PRIVATE_CTX, CONTEXTS.at(-1)));
    return {
        manifest, dims, blocks, positions: line, head: headPos(blocks),
        minBlocks: Number(minBlocks) || (dims ? floorBlocks(dims, line) : 10),
        ctxFor, maxPrivateCtx,
        meshCtx: Math.min(ctxFor(count(process.env.MESH_CTX, undefined)), maxPrivateCtx),
    };
}

const manifest = await readManifest(WEIGHTS_URL, process.env.MANIFEST || localManifest(WEIGHTS_URL));

// The global mesh's model, and the model of a private link that names none
// (LEGACY_MODEL): those are the same checkpoint, so the entry MODELS holds for
// LEGACY_MODEL is built from this and not from the checkpoint file.
const MESH_MODEL = Object.freeze({
    id: null, name: manifest?.model ?? 'unknown model', url: pinned.get(WEIGHTS_URL) ?? WEIGHTS_URL,
    ...geometry(manifest, { nLayer: process.env.N_LAYER, minBlocks: process.env.MIN_BLOCKS }),
});

// The models a private cluster can run, by id. One whose manifest cannot be
// read is left out, so a link naming it is refused rather than run blind.
//
// LEGACY_MODEL is the exception: it names the global mesh's own checkpoint, so
// its entry is MESH_MODEL under that id, keeping only the file's display name.
// Its url and geometry must come from the same places the global mesh's do —
// WEIGHTS_URL, MANIFEST, N_LAYER, MIN_BLOCKS — because a private link that
// names no model is a link to that checkpoint. Reading them from the file
// instead would send such a link to whatever the file lists on every server
// that overrides any of the four, which is every test run and every
// self-hosted server pointing at a local conversion.
const MODEL_ID = /^[a-z0-9][a-z0-9.-]{0,39}$/;
const MODELS = new Map();
for (const e of Array.isArray(checkpoint?.models) ? checkpoint.models : []) {
    if (typeof e?.id !== 'string' || !MODEL_ID.test(e.id) || typeof e.url !== 'string') {
        console.warn(`${CHECKPOINT}: skipping model ${JSON.stringify(e)}. Expected `
            + '{ "id": "<a-z0-9.->", "name": "…", "url": "…" }');
        continue;
    }
    const url = checkUrl(e.url.replace(/\/$/, ''), `${CHECKPOINT} (${e.id})`);
    if (!url) continue;
    if (e.id === LEGACY_MODEL) {
        // A file whose LEGACY_MODEL entry points somewhere else is
        // contradictory: the entry and no entry at all mean the same link.
        if (url !== WEIGHTS_URL) {
            console.warn(`${CHECKPOINT} (${e.id}): "${url}" is not the checkpoint this server `
                + `runs (${WEIGHTS_URL}), and ${e.id} is the id of that one. A private link `
                + 'naming it, or naming no model, runs ' + WEIGHTS_URL + '.');
        }
        MODELS.set(e.id, Object.freeze({
            ...MESH_MODEL, id: e.id,
            name: typeof e.name === 'string' ? e.name : MESH_MODEL.name,
        }));
        continue;
    }
    const m = url === WEIGHTS_URL && manifest ? manifest : await readManifest(url);
    if (!m) {
        console.warn(`${CHECKPOINT}: no manifest for ${e.id}, so private clusters cannot run it`);
        continue;
    }
    MODELS.set(e.id, Object.freeze({
        id: e.id, name: typeof e.name === 'string' ? e.name : e.id, url: pinned.get(url) ?? url, ...geometry(m),
    }));
}

// The public demo's model: DEMO_MODEL, else the file's `demo` (unless
// WEIGHTS_URL overrides the checkpoint), else the global checkpoint. Kept apart
// from MESH_MODEL so the demo can run a small model that one visitor's GPU
// covers while a private link naming no model still runs the global
// checkpoint. An id that is not in MODELS falls back to the global checkpoint.
const DEMO_SOURCE = process.env.DEMO_MODEL?.trim() ? 'DEMO_MODEL'
    : !process.env.WEIGHTS_URL && typeof checkpoint?.demo === 'string' && checkpoint.demo ? `${CHECKPOINT} demo`
    : null;
const DEMO_ID = DEMO_SOURCE === 'DEMO_MODEL' ? process.env.DEMO_MODEL.trim() : DEMO_SOURCE ? checkpoint.demo : null;
const DEMO_MODEL = (() => {
    if (!DEMO_ID) return MESH_MODEL;
    const m = MODELS.get(DEMO_ID);
    if (m) return m;
    console.warn(`demo model "${DEMO_ID}" (${DEMO_SOURCE}) is not one of ${CHECKPOINT}'s models, or its `
        + `manifest could not be read: the public demo runs ${WEIGHTS_URL}`);
    return MESH_MODEL;
})();

// Models a visitor brings by reference in an invite link (signal-models.js).
//   MODEL_SOURCES   the schemes allowed, comma-separated. Default `hf`;
//                   empty turns the feature off.
//   MODEL_ORIGINS   origins a raw: URL may be on, comma-separated. Default none.
const list = (v, d) => (v ?? d).split(',').map((s) => s.trim()).filter(Boolean);
const BROUGHT = makeModelStore({
    sources: list(process.env.MODEL_SOURCES, 'hf'), origins: list(process.env.MODEL_ORIGINS, ''),
    root: dirname(CHECKPOINT), geometry,
});

// The model a join asks for: its id from the invite link, or none for
// LEGACY_MODEL. Null for a model this server does not offer.
//
// Returns { model } or { refuse: <why> }. A catalog id answers at once; a
// source reference may wait on the source the first time it is seen.
async function modelFor(id) {
    if (id == null || id === LEGACY_MODEL) return { model: MODELS.get(LEGACY_MODEL) ?? MESH_MODEL };
    if (typeof id !== 'string') return { refuse: 'unknown model' };
    if (MODELS.has(id)) return { model: MODELS.get(id) };
    return isModelRef(id) ? BROUGHT.get(id) : { refuse: 'unknown model' };
}

// STUN gives a peer its public address. TURN relays when two NATs cannot
// connect directly. Two kinds of TURN are supported, and the first one
// configured is used:
//
//   - Our own TURN server (coturn with `use-auth-secret`): TURN_SECRET is its
//     static-auth-secret, TURN_URLS its comma-separated turn: URLs. Each peer
//     gets its own credential, minted locally.
//   - Cloudflare Realtime TURN: TURN_KEY_ID and TURN_API_TOKEN. Credentials
//     are minted through Cloudflare's API and shared by every peer until
//     re-minted.
//
// With neither, peers get STUN only, which works on one LAN.
const TURN_SECRET = process.env.TURN_SECRET;
const TURN_URLS = (process.env.TURN_URLS ?? '').split(',').map((u) => u.trim()).filter(Boolean);
const OWN_TURN = Boolean(TURN_SECRET && TURN_URLS.length);
const TURN_KEY = process.env.TURN_KEY_ID;
const TURN_TOKEN = process.env.TURN_API_TOKEN;
const TURN_TTL = 86400;

const STUN = [{ urls: 'stun:stun.l.google.com:19302' }];
let cached = { ice: STUN, until: 0 };
let iceRefresh = null;

// A coturn credential in the TURN REST API scheme (`use-auth-secret`): the
// username is `<expiry, unix seconds>:<name>` and the password is base64
// HMAC-SHA1(secret, username). coturn verifies both, so it needs no user list,
// and a credential stops working at its expiry. One per peer, named by its id,
// so coturn's log ties every relay allocation to a peer.
export function coturnCredential(secret, urls, name, ttl = TURN_TTL, now = Date.now()) {
    const username = `${Math.floor(now / 1000) + ttl}:${name}`;
    const credential = createHmac('sha1', secret).update(username).digest('base64');
    return { urls, username, credential };
}

async function iceServers(id) {
    if (OWN_TURN) return STUN.concat(coturnCredential(TURN_SECRET, TURN_URLS, id));
    if (!TURN_KEY || !TURN_TOKEN || Date.now() < cached.until) return cached.ice;
    if (!iceRefresh) {
        iceRefresh = (async () => {
            try {
                const r = await fetch(
                    `https://rtc.live.cloudflare.com/v1/turn/keys/${TURN_KEY}/credentials/generate-ice-servers`,
                    {
                        method: 'POST',
                        headers: { authorization: `Bearer ${TURN_TOKEN}`, 'content-type': 'application/json' },
                        body: JSON.stringify({ ttl: TURN_TTL }),
                        signal: AbortSignal.timeout(10000),
                    });
                if (!r.ok) throw new Error(`${r.status} ${(await r.text()).slice(0, 200)}`);
                const { iceServers } = await r.json();
                // Re-minted at half the TTL, so a credential outlives any link opened
                // with it.
                cached = { ice: STUN.concat(iceServers), until: Date.now() + TURN_TTL * 500 };
                console.log('minted TURN credentials');
            } catch (e) {
                console.warn(`TURN unavailable, peers get STUN only: ${e.message}`);
                cached = { ice: STUN, until: Date.now() + 60000 };
            } finally {
                iceRefresh = null;
            }
            return cached.ice;
        })();
    }
    return iceRefresh;
}

// --- Rooms ---
//
// One Room (signal-room.js) per mesh: the global one, which always exists, and
// one per private invite, created on its first join and deleted when its last
// peer leaves. A private room is keyed by SHA-256 of its join token and logged
// under the first six hex characters of that hash. The token is not stored as
// a key or logged. web/room.js explains the token and why it cannot open a
// link by itself.

const MAX_ROOMS = Number(process.env.MAX_ROOMS) || 1000;
const MAX_PEERS_PER_ROOM = Number(process.env.MAX_PEERS_PER_ROOM) || 64;

// Replies that may generate at once: MAX_CHATS in the global mesh, and in a
// private mesh the limit its creator chose, capped by MAX_PRIVATE_CHATS (also
// the limit of a private mesh whose creator chose none). Unset or 0: no limit.
const limit = (v) => Number(v) > 0 ? Math.floor(Number(v)) : Infinity;
const MAX_CHATS = limit(process.env.MAX_CHATS);
const MAX_PRIVATE_CHATS = limit(process.env.MAX_PRIVATE_CHATS);
// People chatting at once in the global mesh, lenders included (lending
// itself needs no spot). 16 by default; 0 for no limit. Private meshes have none.
// Past it, the join card says the demo is full until a spot frees, and a spot
// frees when its holder leaves or sends nothing for PEOPLE_IDLE_MS.
const MAX_PEOPLE = !process.env.MAX_PEOPLE?.trim() ? 16 : limit(process.env.MAX_PEOPLE);
const PEOPLE_IDLE_MS = Number(process.env.PEOPLE_IDLE_MS) || 600000;
// A seat whose `chat-end` never came is freed after this long. Longer than a
// page waits for any one job (route.js's JOB_TIMEOUT, 300 s).
const CHAT_LEASE_MS = Number(process.env.CHAT_LEASE_MS) || 600000;

// Chats each peer keeps in memory: MESH_SESSIONS in the global mesh and in a
// private mesh whose creator chose none, otherwise the creator's number capped
// by MAX_PRIVATE_SESSIONS. Peers size their KV pool to match (split.js's
// poolSlots()), so more costs VRAM and leaves fewer blocks per peer.
const MESH_SESSIONS = count(process.env.MESH_SESSIONS, SESSIONS);
// Shared prefix slots each peer in the global mesh keeps (split.js's
// SNAP_SLOTS). A private mesh's creator chooses its own, capped by
// MAX_PRIVATE_SNAPS.
const MESH_SNAPS = count(process.env.MESH_SNAPS, SNAP_SLOTS);
const MAX_PRIVATE_SESSIONS = count(process.env.MAX_PRIVATE_SESSIONS, 32);
const MAX_PRIVATE_SNAPS = count(process.env.MAX_PRIVATE_SNAPS, DEFAULT_MAX_PRIVATE_SNAPS);

// The context window, chats in memory, and shared prefixes of the global mesh
// (the public demo). When the demo runs `checkpoint.json`'s `demo` model, its
// `demoSessions` / `demoSnaps` / `demoCtx` keep the demo small enough for one
// visitor's 8 GB card without changing what private clusters or launch-mode
// 27B demos reserve. Explicit DEMO_* env vars always win.
const demoDefaults = !process.env.WEIGHTS_URL && DEMO_MODEL.id != null && DEMO_MODEL.id === checkpoint?.demo;
const DEMO_SESSIONS = count(process.env.DEMO_SESSIONS,
    demoDefaults ? count(checkpoint?.demoSessions, MESH_SESSIONS) : MESH_SESSIONS);
const DEMO_SNAPS = count(process.env.DEMO_SNAPS,
    demoDefaults ? count(checkpoint?.demoSnaps, MESH_SNAPS) : MESH_SNAPS);
const MESH_CTX = DEMO_MODEL.ctxFor(count(process.env.DEMO_CTX,
    demoDefaults ? count(checkpoint?.demoCtx, DEMO_MODEL.meshCtx) : DEMO_MODEL.meshCtx));
const MAX_PRIVATE_CTX = MESH_MODEL.maxPrivateCtx;

// How long a new socket has to send its `join`.
const JOIN_TIMEOUT_MS = Number(process.env.JOIN_TIMEOUT_MS) || 10000;

// Close codes a page reports and does not retry. 4001: a malformed or missing
// join, or one from a page with another PROTOCOL (a reload fixes it). 4002: a
// full room or server.
// What a peer says it is in its join, for the log and the roster: the
// clusterchat CLI sends `clusterchat/<version>`, a page sends nothing. A
// label it chose, not a check. Anything but a short plain name is dropped.
export function clientName(c) {
    return typeof c === 'string' && /^[A-Za-z0-9][\w.\/-]{0,39}$/.test(c) ? c : null;
}

export const CLOSE_BAD_JOIN = 4001;
export const CLOSE_FULL = 4002;
// 4003: an invite link naming a model this server does not offer.
export const CLOSE_MODEL = 4003;

// A join token is HKDF output: 32 bytes, base64url.
const TOKEN_RE = /^[A-Za-z0-9_-]{43}$/;

// A room runs one model for its whole life, kept as `room.model`.
function makeRoom(model, label, maxChats, sessions, snaps, ctx, maxPeople = Infinity) {
    const room = new Room({
        label, positions: model.positions, head: model.head, minBlocks: model.minBlocks,
        maxPeers: MAX_PEERS_PER_ROOM, maxChats, chatLeaseMs: CHAT_LEASE_MS, sessions, snaps, ctx,
        maxPeople, idleMs: PEOPLE_IDLE_MS,
    });
    room.model = model;
    return room;
}

const GLOBAL = 'global';
const rooms = new Map([[GLOBAL,
    // Its id stays null: the welcome's `model` is null in the global mesh.
    makeRoom({ ...DEMO_MODEL, id: null }, '', MAX_CHATS, DEMO_SESSIONS, DEMO_SNAPS, MESH_CTX, MAX_PEOPLE)]]);

// One id counter for all rooms: monotonic and never reused. A browser keys
// links by peer id, so an id must never refer to a later peer, even after a
// room empties and refills.
let nextId = 0;

const send = (ws, msg) => ws.readyState === 1 && ws.send(JSON.stringify(msg));

// RFC 6455 caps close reasons at 123 UTF-8 bytes; ws throws RangeError above that.
function safeClose(ws, code, reason = '') {
    if (ws.readyState === ws.CLOSING || ws.readyState === ws.CLOSED) return;
    ws.close(code, truncateUtf8(reason, 123));
}

// Cloudflare closes an idle WebSocket after about 100 seconds, and a socket
// can die without a close frame, leaving the tab with a stale roster. So the
// server pings every 30s and drops a peer that misses two. The ping is an
// application message, so the page's watchdog can see it.
const PING_MS = 30000;

setInterval(() => {
    for (const room of rooms.values()) {
        for (const [id, p] of room.peers) {
            if (p.alive === false) {
                room.log(`  peer ${id} missed two pings, dropping`);
                p.ws.terminate();
                continue;
            }
            p.alive = false;
            send(p.ws, { type: 'ping' });
        }
    }
}, PING_MS).unref?.();

// Free idle people's spots. Checked often enough that a spot frees within a
// few percent of PEOPLE_IDLE_MS.
setInterval(() => {
    for (const room of rooms.values()) room.sweep();
}, Math.min(30000, Math.max(50, PEOPLE_IDLE_MS / 4))).unref?.();

const conns = new Map();          // CF-Connecting-IP -> open socket count

// The repo's GitHub star count, for the front page's star button. Asked of
// GitHub here, every STARS_MS, so a visitor's browser never contacts GitHub;
// the page reads it from /stars.json. null until the first answer, and kept
// through a failed refresh.
const REPO = process.env.GITHUB_REPO || 'l-wn/ClusterChat';
const STARS_MS = 10 * 60 * 1000;
let stars = null;
async function refreshStars() {
    try {
        const r = await fetch(`https://api.github.com/repos/${REPO}`, {
            headers: { accept: 'application/vnd.github+json', 'user-agent': 'clusterchat-signal' },
            signal: AbortSignal.timeout(10000),
        });
        if (!r.ok) throw new Error(`GitHub answered ${r.status}`);
        const n = (await r.json()).stargazers_count;
        if (Number.isInteger(n) && n >= 0) stars = n;
    } catch (err) {
        console.warn(`stars: ${err.message}`);
    }
}
refreshStars();
setInterval(refreshStars, STARS_MS).unref?.();

// Plain HTTP on the signaling port answers /stars.json and /sources.json; everything else
// here is the WebSocket upgrade.
const http = createServer((req, res) => {
    if (req.method === 'GET' && req.url?.split('?')[0] === '/stars.json') {
        res.writeHead(stars == null ? 503 : 200, {
            'content-type': 'application/json',
            'cache-control': stars == null ? 'no-store' : 'public, max-age=300',
        });
        res.end(JSON.stringify({ stars }));
        return;
    }
    // Which kinds of model a visitor may bring by link (MODEL_SOURCES), so
    // the create page offers the field only where it will work. `sessions`
    // is the chats in memory a new private cluster gets, which the create
    // page prices the model at.
    if (req.method === 'GET' && req.url?.split('?')[0] === '/sources.json') {
        res.writeHead(200, { 'content-type': 'application/json', 'cache-control': 'public, max-age=300' });
        res.end(JSON.stringify({ sources: BROUGHT.allowed,
            sessions: Math.min(MESH_SESSIONS, MAX_PRIVATE_SESSIONS) }));
        return;
    }
    res.writeHead(426, { 'content-type': 'text/plain' });
    res.end('upgrade required');
});
http.on('error', (err) => {
    if (!http.listening || err.syscall === 'listen') {
        console.error(`fatal http error: ${err.message}`);
        process.exit(1);
    }
    console.warn(`http error: ${err.message}`);
});
http.listen(PORT, HOST);

const wss = new WebSocketServer({
    server: http, maxPayload: MAX_PAYLOAD,
    verifyClient: ({ origin, req }, done) => {
        if (!originAllowed(origin)) return done(false, 403, 'origin not allowed');
        const ip = req.headers['cf-connecting-ip'];
        if (ip && (conns.get(ip) ?? 0) >= MAX_CONN_PER_IP) return done(false, 429, 'too many connections');
        done(true);
    },
});
wss.on('error', (err) => {
    if (!http.listening || err.syscall === 'listen') {
        console.error(`fatal wss error: ${err.message}`);
        process.exit(1);
    }
    console.warn(`wss error: ${err.message}`);
});
const { dims } = DEMO_MODEL;
const per = dims ? ` (${(blockBytes(dims, { nMax: MESH_CTX }) / 2 ** 20).toFixed(0)} MiB each on average, `
    + `with KV at ${MESH_CTX} tokens)` : '';
// Logged at boot to show which checkpoint the global mesh (the public demo)
// serves. rooms-dashboard.mjs reads the model from this line.
console.log(`signaling on ws://${HOST}:${PORT}: ${DEMO_MODEL.manifest?.model ?? 'unknown model'}, `
    + `${DEMO_MODEL.blocks} blocks${per} over ${DEMO_MODEL.positions} positions (embedding, blocks, head), `
    + `min ${DEMO_MODEL.minBlocks} per peer`);
console.log(`  public demo: ${DEMO_MODEL.id ?? DEMO_MODEL.name} (${DEMO_MODEL.url}), from `
    + `${DEMO_MODEL === MESH_MODEL ? 'the global checkpoint' : DEMO_SOURCE}`);
console.log(`  weights: ${WEIGHTS_URL}${process.env.WEIGHTS_URL ? ' (WEIGHTS_URL override)'
    : ` (from ${CHECKPOINT})`}`);
for (const m of MODELS.values()) {
    console.log(`  private model ${m.id}: ${m.name}, ${m.blocks} blocks, min ${m.minBlocks} per peer, `
        + `${m.url}${m.id === LEGACY_MODEL ? ' (the global mesh\'s)' : ''}`);
}
console.log(`  models brought by link: ${BROUGHT.allowed.length ? BROUGHT.allowed.map((s) => `${s}:`).join(', ')
    + ' (any these kernels can run; unverified families are marked; MODEL_SOURCES)' : 'off (MODEL_SOURCES is empty)'}`);
console.log(`  a private link with no model runs ${MODELS.get(LEGACY_MODEL)?.name
    ?? "the global mesh's"}`);
console.log(`  chats at once: ${Number.isFinite(MAX_CHATS) ? MAX_CHATS : 'no limit'} in the global mesh, `
    + `${Number.isFinite(MAX_PRIVATE_CHATS) ? `at most ${MAX_PRIVATE_CHATS}` : 'no cap'} in a private one`);
console.log(`  people chatting: ${Number.isFinite(MAX_PEOPLE) ? MAX_PEOPLE : 'no limit'} in the global mesh, `
    + `a spot freed after ${PEOPLE_IDLE_MS >= 60000
        ? `${Math.round(PEOPLE_IDLE_MS / 60000)} min` : `${PEOPLE_IDLE_MS / 1000} s`} idle`);
console.log(`  chats in memory per peer: ${DEMO_SESSIONS} in the global mesh, `
    + `at most ${MAX_PRIVATE_SESSIONS} in a private one`);
console.log(`  shared prefixes per peer: ${DEMO_SNAPS} in the global mesh, `
    + `at most ${MAX_PRIVATE_SNAPS} in a private one`);
console.log(`  context: ${MESH_CTX} tokens in the global mesh, at most ${MAX_PRIVATE_CTX} in a private one`);
if (OWN_TURN) console.log(`  TURN: ${TURN_URLS.join(', ')} (a credential per peer)`);
else if (TURN_SECRET || TURN_URLS.length) console.warn('TURN_SECRET and TURN_URLS go together. '
    + 'With only one set, peers are not given this TURN server.');
if (!OWN_TURN && !(TURN_KEY && TURN_TOKEN)) console.warn('no TURN (TURN_SECRET/TURN_URLS or '
    + 'TURN_KEY_ID/TURN_API_TOKEN). Peers get STUN only, and peer.html links through a TURN '
    + 'relay by default, so no link will open (except for tabs opened with ?direct=1).');
if (!dims) console.warn('no manifest, falling back to a flat 10-block floor. '
    + 'Set MIN_BLOCKS if that is wrong for this model.');

// The private room a `join` names, created if new, or a close code if it is
// refused. `chats`, `sessions`, `snaps` and `ctx` are the creator's choices,
// read only when this join creates the room. `model` comes from the invite link
// and is resolved before this synchronous call so a room is never inserted for
// a socket that closed during an async model lookup, and concurrent first joins
// for the same token share one Room.
function roomFor(token, chats, sessions, snaps, ctx, model) {
    const key = createHash('sha256').update(token).digest('hex');
    let room = rooms.get(key);
    // By what it runs, not by object: a brought model's entry can leave the
    // cache and come back as a new one while its room lives on.
    if (room && (room.model.id !== model.id || room.model.url !== model.url)) {
        return { refuse: CLOSE_MODEL, why: 'this cluster runs another model' };
    }
    if (!room) {
        if (rooms.size - 1 >= MAX_ROOMS) return { refuse: CLOSE_FULL, why: 'too many private meshes' };
        const asked = Number.isInteger(chats) && chats >= 1 ? chats : Infinity;
        const kept = Number.isInteger(sessions) && sessions >= 1
            ? Math.min(sessions, MAX_PRIVATE_SESSIONS) : Math.min(MESH_SESSIONS, MAX_PRIVATE_SESSIONS);
        const windowCtx = Number.isInteger(ctx) && ctx >= 1
            ? Math.min(model.ctxFor(ctx), model.maxPrivateCtx) : model.meshCtx;
        // Shared prefix slots: more lets several agents prompting at once serve
        // each other's prefill chunks, at a recurrent state per slot per linear
        // block the peer holds.
        const prefixes = Number.isInteger(snaps) && snaps >= 1
            ? Math.min(snaps, MAX_PRIVATE_SNAPS) : Math.min(MESH_SNAPS, MAX_PRIVATE_SNAPS);
        room = makeRoom(model, `room ${key.slice(0, 6)} `, Math.min(asked, MAX_PRIVATE_CHATS), kept,
                        prefixes, windowCtx);
        if (room.full) return { refuse: CLOSE_FULL, why: 'this mesh is full' };
        rooms.set(key, room);
        // clusterDash (rooms-dashboard.mjs) reads this line as `opened, `
        // followed by the creator's choices, one per `, `-separated part, and
        // takes the model from a `model <name>` part. The name rather than the
        // id, so a room that names its model groups with the rooms that fall
        // back to the model on the `signaling on` boot line, which is a name
        // too.
        if (model.unverified) room.log(`model ${model.name} is of a family not compared with its reference`);
        room.log(`opened, model ${model.name}, `
            + `${room.chatLimit === 1 ? '1 chat' : `${room.chatLimit ?? 'no limit on'} chats`} at once, `
            + `${kept} in memory per peer, ${prefixes} shared prefixes, `
            + `${windowCtx}-token context`);
    }
    return { key, room };
}

// A socket is in no room until its first message, which must be
//
//   peer -> join { v, room }        v: PROTOCOL; room: a join token, or null for the global mesh
//
// Nothing is sent to it before then, including the global roster, which a tab
// joining a private mesh should not see.
wss.on('connection', (ws, req) => {
    ws.on('error', (err) => console.warn(`ws error: ${err.message}`));
    let joined = null;            // { id, key, room } once joined
    let joining = false;          // a join is being answered
    const timer = setTimeout(() => safeClose(ws, CLOSE_BAD_JOIN, 'no join'), JOIN_TIMEOUT_MS);
    const ip = req.headers['cf-connecting-ip'];
    if (ip) conns.set(ip, (conns.get(ip) ?? 0) + 1);

    ws.on('message', async (data) => {
        try {
            let m;
            try { m = JSON.parse(data); } catch { return; }
            if (m === null || typeof m !== 'object') return;
            if (joined) return joined.room.handle(joined.id, m);

            if (m.type !== 'join') return safeClose(ws, CLOSE_BAD_JOIN, 'join first');
            if (joining) return;                      // one join, even while it waits
            joining = true;
            clearTimeout(timer);
            if (m.v !== PROTOCOL) {
                const v = Number.isInteger(m.v) ? m.v : 'invalid';
                return safeClose(ws, CLOSE_BAD_JOIN, `protocol ${v}, not ${PROTOCOL}`);
            }

            let key, room;
            if (m.room == null) {
                key = GLOBAL;
                room = rooms.get(GLOBAL);
            } else {
                if (typeof m.room !== 'string' || !TOKEN_RE.test(m.room)) {
                    return safeClose(ws, CLOSE_BAD_JOIN, 'bad join');
                }
                // Awaited before anything is attached: a model named by reference may
                // need the server to read its source first. Messages a peer sends
                // meanwhile are dropped, and a peer sends none before its welcome.
                const { model, refuse: modelRefuse } = await modelFor(m.model);
                if (ws.readyState !== ws.OPEN) return;
                if (!model) return safeClose(ws, CLOSE_MODEL, modelRefuse ?? 'unknown model');
                const res = roomFor(m.room, m.chats, m.sessions, m.snaps, m.ctx, model);
                if (res.refuse) return safeClose(ws, res.refuse, res.why ?? 'bad join');
                ({ key, room } = res);
            }
            if (room.full) {
                if (key !== GLOBAL && !room.size) rooms.delete(key);
                return safeClose(ws, CLOSE_FULL, 'this mesh is full');
            }

            const id = nextId++;

            // Mint ICE credentials before adding the peer to the room so no
            // roster broadcast can advertise `id` (and trigger an offer) before
            // this socket has received its `welcome` and learned its own id.
            const ice = await iceServers(id);
            if (ws.readyState !== ws.OPEN) {
                if (key !== GLOBAL && !room.size) rooms.delete(key);
                return;
            }
            if (room.full) {
                if (key !== GLOBAL && !room.size) rooms.delete(key);
                return safeClose(ws, CLOSE_FULL, 'this mesh is full');
            }
            joined = { id, key, room };
            room.add(id, ws, clientName(m.client));
            send(ws, {
                type: 'welcome', id, blocks: room.model.blocks, positions: room.model.positions,
                minBlocks: room.model.minBlocks,
                weightsUrl: room.model.url,       // the checkpoint this mesh runs
                model: room.model.id,             // its id, null in the global mesh
                // The kind of mesh this socket is in. The page compares it with
                // the kind it asked for and stops if they differ.
                private: key !== GLOBAL,
                // Replies that may generate at once here, or null for no limit.
                maxChats: room.chatLimit,
                // Chats each peer keeps in memory here.
                sessions: room.sessions,
                // Shared prefix slots each peer keeps here.
                snaps: room.snaps,
                // The context window of every chat here, in tokens.
                ctx: room.ctx,
                // People chatting here and the limit on them (null for none).
                ...room.crowd(),
                ice, peers: room.roster(),
            });
            room.broadcast();
        } catch (err) {
            console.warn(`message handler error: ${err?.message ?? err}`);
            if (!joined) safeClose(ws, CLOSE_BAD_JOIN, 'bad join');
        }
    });

    ws.on('close', () => {
        clearTimeout(timer);
        if (ip) {
            const n = conns.get(ip) - 1;
            if (n > 0) conns.set(ip, n); else conns.delete(ip);
        }
        if (!joined) return;
        const { id, key, room } = joined;
        room.remove(id);
        if (key !== GLOBAL && !room.size) {
            rooms.delete(key);
            room.log('closed');
        }
    });
});
