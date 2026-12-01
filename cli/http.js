// The local HTTP server: every protocol's routes, and nothing else.

import { randomBytes, timingSafeEqual } from 'node:crypto';
import { createServer } from 'node:http';
import { protocols, harnesses } from './plugins.js';

const BODY_MAX = 32 << 20;      // a long agent conversation, with room to spare

const stripBrackets = (h) => String(h ?? '').replace(/^\[|\]$/g, '').toLowerCase();

function isLoopbackHost(host) {
    const h = stripBrackets(host);
    return h === 'localhost' || h === '::1' || h === '::ffff:127.0.0.1' || /^127(?:\.\d{1,3}){3}$/.test(h);
}

function isAllowedLoopbackHostHeader(header, boundHost, boundPort) {
    if (typeof header !== 'string' || !header) return false;
    let name, port;
    if (header.startsWith('[')) {
        const m = /^\[([^\]]+)\](?::(\d+))?$/.exec(header);
        if (!m) return false;
        name = m[1].toLowerCase();
        port = m[2] != null ? Number(m[2]) : 80;
    } else {
        const m = /^([^:\s/]+)(?::(\d+))?$/.exec(header);
        if (!m) return false;
        name = m[1].toLowerCase();
        port = m[2] != null ? Number(m[2]) : 80;
    }
    if (port !== boundPort) return false;
    const bound = stripBrackets(boundHost);
    return name === bound || name === 'localhost' || name === '127.0.0.1' || name === '::1';
}

function isJsonContentType(header) {
    if (typeof header !== 'string') return false;
    return header.split(';')[0].trim().toLowerCase() === 'application/json';
}

function extractToken(req) {
    const auth = req.headers.authorization;
    if (typeof auth === 'string') {
        const m = /^Bearer\s+(\S+)$/i.exec(auth.trim());
        if (m) return m[1];
    }
    const apiKey = req.headers['x-api-key'];
    if (typeof apiKey === 'string' && apiKey.trim()) return apiKey.trim();
    return null;
}

function tokenMatches(got, wantBuf) {
    if (typeof got !== 'string' || !got) return false;
    const gotBuf = Buffer.from(got, 'utf8');
    return gotBuf.length === wantBuf.length && timingSafeEqual(gotBuf, wantBuf);
}

// `onChat({ route, agent })` is called when a request starts a reply and
// returns a tap that sees its events: event(ev) for each, fail(err), close().
// `agent` is the harness whose `agent` pattern matches the User-Agent.
export function listen(cluster, { port, host = '127.0.0.1', onChat = null, token = null }) {
    const sessionToken = token || randomBytes(24).toString('base64url');
    const tokenBuf = Buffer.from(sessionToken, 'utf8');
    let boundHost = host, boundPort = port, loopback = isLoopbackHost(host);

    // What `clusterchat setup` reads: the cluster this process serves.
    const routes = new Map([['GET /clusterchat', { protocol: { fail: (res, err) => sendJson(res, 500, { error: err.message }) },
        handler: (req, res, c) => sendJson(res, 200, { ...c.info, gpus: c.info.gpus, ready: c.info.ready,
                                                   lending: c.lending ?? null }) }]]);
    for (const p of protocols) {
        for (const [route, handler] of Object.entries(p.routes)) {
            if (routes.has(route)) throw new Error(`${p.name} and another protocol both serve ${route}`);
            routes.set(route, { handler, protocol: p });
        }
    }
    const server = createServer(async (req, res) => {
        if (loopback && !isAllowedLoopbackHostHeader(req.headers.host, boundHost, boundPort)) {
            return sendJson(res, 403, { error: { message: 'forbidden host header' } });
        }
        if (req.headers.origin !== undefined) {
            return sendJson(res, 403, { error: { message: 'cross-origin requests are not allowed' } });
        }
        let path;
        try {
            path = new URL(req.url, 'http://x').pathname;
        } catch {
            return sendJson(res, 400, { error: { message: 'malformed request URL' } });
        }
        if (!tokenMatches(extractToken(req), tokenBuf)) {
            res.setHeader('www-authenticate', 'Bearer');
            return sendJson(res, 401, { type: 'error', error: { type: 'authentication_error',
                                                                 message: 'missing or invalid bearer token' } });
        }
        const hit = routes.get(`${req.method} ${path}`);
        if (!hit) {
            const known = [...routes.keys()].some((r) => r.endsWith(` ${path}`));
            return sendJson(res, known ? 405 : 404, { error: { message: `${known ? 'no ' + req.method + ' on' : 'nothing at'} ${path}` } });
        }
        if (req.method === 'POST' && !isJsonContentType(req.headers['content-type'])) {
            return sendJson(res, 415, { error: { message: 'Content-Type must be application/json' } });
        }
        try {
            const body = req.method === 'POST' ? await readJson(req) : null;
            const ua = req.headers['user-agent'] ?? '';
            const agent = harnesses.find((h) => h.agent?.test(ua))?.name ?? hit.protocol.name;
            await hit.handler(req, res, onChat ? tapped(cluster, () => onChat({ route: `${req.method} ${path}`, agent }))
                : cluster, body);
        } catch (err) {
            if (!res.headersSent) hit.protocol.fail(res, err);
            else if (!res.writableEnded && !res.destroyed) res.end();
            if (!err.kind) console.error(`${req.method} ${path}:`, err);
        }
    });
    return new Promise((resolve, reject) => {
        server.once('error', reject);
        server.listen(port, host, () => {
            const addr = server.address();
            if (addr && typeof addr === 'object') {
                boundPort = addr.port;
                boundHost = addr.address;
                loopback = isLoopbackHost(host) || isLoopbackHost(addr.address);
            }
            server.token = sessionToken;
            resolve(server);
        });
    });
}

// `cluster` with every chat() reported to the tap `open()` makes.
function tapped(cluster, open) {
    return { ...cluster, info: cluster.info, async *chat(req) {
        const tap = open();
        try {
            for await (const ev of cluster.chat(req)) { tap.event(ev); yield ev; }
        } catch (err) {
            tap.fail(err);
            throw err;
        } finally {
            tap.close();
        }
    } };
}

async function readJson(req) {
    let size = 0;
    const parts = [];
    for await (const part of req) {
        size += part.length;
        if (size > BODY_MAX) throw Object.assign(new Error('the request body is too large'), { kind: 'invalid' });
        parts.push(part);
    }
    try { return JSON.parse(Buffer.concat(parts).toString('utf8') || '{}'); } catch {
        throw Object.assign(new Error('the request body is not JSON'), { kind: 'invalid' });
    }
}

export function sendJson(res, status, value) {
    res.writeHead(status, { 'content-type': 'application/json' });
    res.end(JSON.stringify(value));
}

// Server-sent events. `event` names the event for protocols that use one.
export function startSse(res) {
    res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache',
                         connection: 'keep-alive' });
    return (data, event = null) => res.write(`${event ? `event: ${event}\n` : ''}data: ${
        typeof data === 'string' ? data : JSON.stringify(data)}\n\n`);
}

// An AbortSignal that fires when the client goes away before the reply ends.
export function closed(res) {
    const ac = new AbortController();
    if (res.destroyed && !res.writableFinished) ac.abort();
    else res.once('close', () => { if (!res.writableFinished) ac.abort(); });
    return ac.signal;
}

// Write `line` every `ms` until the reply ends, so a long prefill does not
// look like a dead connection. Returns the function that stops it.
export function heartbeat(res, line, ms = 10000) {
    const stop = () => clearInterval(timer);
    const timer = setInterval(() => {
        if (res.writableEnded || res.destroyed) return stop();
        try {
            res.write(line);
        } catch {
            stop();
        }
    }, ms);
    timer.unref?.();
    res.once('close', stop);
    res.once('finish', stop);
    return stop;
}
