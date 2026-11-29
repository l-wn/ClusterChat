// The models a visitor may bring to this server by reference: a private
// cluster whose invite link names its model as `hf:<org>/<name>@<commit>:q8`
// (web/model/sources.js) rather than by an id from checkpoint.json.
//
// The link carries the whole identity, so nothing is stored: a join names the
// reference, this file opens the source (its config and tensor headers, never
// weights), and the room is placed from the manifest that yields. A restart
// loses only a cache.
//
// Opening a reference makes this server fetch from somewhere a stranger chose,
// so every one is checked before anything is fetched:
//
//   - its scheme is one the operator allows (MODEL_SOURCES, default `hf`);
//   - it is pinned to exact bytes (a commit, a fingerprint), so every peer of
//     the room loads the same model;
//   - a raw: URL is on an origin the operator listed (MODEL_ORIGINS), or is a
//     path under this server's own weights directory;
//
// and after it opens:
//
//   - it is the canonical reference (a re-upload's link must name the
//     original it leads to), so two links cannot mean one model;
//   - the model passes every check: these kernels can run it.
//
// A family whose output has not been compared with its reference
// implementation is let in, marked `unverified`: it can load and answer
// wrongly with no error, which is said to whoever creates or joins the
// cluster (the create page and the chat page show it), not decided for them.

import { join, normalize } from 'node:path';
import { openSource, isSource, isPinned, schemeOf } from './web/model/sources.js';
import { isModelRef } from './web/room.js';
import { parseRawRef, openRaw } from './web/hf/url-repo.js';
import { dirRepo } from './web/hf/dir-repo.js';

// A WebSocket close reason is at most 123 UTF-8 bytes. Truncate by UTF-8 byte
// length on valid Unicode code-point boundaries so multi-byte characters never
// exceed the frame limit or split a surrogate pair.
export function truncateUtf8(str, maxBytes, ellipsis = '') {
    const s = String(str ?? '');
    if (Buffer.byteLength(s, 'utf8') <= maxBytes) return s;
    const suffixBytes = Buffer.byteLength(ellipsis, 'utf8');
    const budget = Math.max(0, maxBytes - suffixBytes);
    let out = '';
    let bytes = 0;
    for (const ch of s) {
        const n = Buffer.byteLength(ch, 'utf8');
        if (bytes + n > budget) break;
        out += ch;
        bytes += n;
    }
    return budget > 0 ? out + ellipsis : out;
}

const brief = (why) => truncateUtf8(why, 110, '...');

// A raw: reference to a rooted path is a directory beside this server.
function localDir(ref, root) {
    const { url } = parseRawRef(ref);
    if (!url.startsWith('/')) return null;
    const path = normalize(url);
    if (!path.startsWith('/weights/') || path.includes('..')) return false;
    return join(root, `.${path}`);
}

// Normalizes a configured MODEL_ORIGINS entry to a canonical `scheme://host[:port]` origin.
function normalizeOrigin(o) {
    let u;
    try {
        u = new URL(o);
    } catch {
        throw new Error(`invalid MODEL_ORIGINS entry "${o}" (expected an http:// or https:// origin)`);
    }
    if (u.protocol !== 'http:' && u.protocol !== 'https:') {
        throw new Error(`invalid MODEL_ORIGINS entry "${o}" (expected an http:// or https:// origin)`);
    }
    return u.origin;
}

// Opens a reference with no policy applied: for the operator's own catalog,
// and for the store below once a visitor's reference has passed. Defaults to
// `token: null` and `cache: false` so global hub credentials are never attached
// implicitly and heavy Source/tokenizer objects are not retained permanently.
export async function openModelRef(ref, { root, timeoutMs = 30000, token = null, allowedOrigins = null, cache = false } = {}) {
    const dir = schemeOf(ref) === 'raw' ? localDir(ref, root) : null;
    if (dir === false) throw Object.assign(new Error('not a path under /weights/'), { permanent: true });
    const ac = new AbortController();
    const localRepo = dir ? dirRepo(dir, parseRawRef(ref).url) : null;
    const opening = localRepo
        ? openRaw(ref, localRepo, { signal: ac.signal })
        : openSource(ref, { token, cache, signal: ac.signal, ...(allowedOrigins ? { allowedOrigins } : {}) });
    // Prevent an unhandled rejection if the timeout fires before `opening` settles.
    opening.catch(() => {});
    let timer;
    const late = new Promise((_, reject) => {
        timer = setTimeout(() => {
            ac.abort();
            reject(new Error('the model source did not answer in time'));
        }, timeoutMs);
    });
    try {
        return await Promise.race([opening, late]);
    } finally {
        clearTimeout(timer);
        if (localRepo) await localRepo.close();
    }
}

// `geometry(manifest)` is signal-server.js's: what placement needs.
export function makeModelStore({ sources = ['hf'], origins = [], root = '.', geometry,
                                 open = openModelRef, max = 64, failMs = 60000, now = Date.now } = {}) {
    const allowed = new Set(sources.map((s) => s.toLowerCase()));
    const hosts = new Set(origins.map(normalizeOrigin));
    const held = new Map();       // ref → { at, result: Promise<{ model } | { refuse }> }

    // What can be said before fetching anything, or null to go ahead.
    function barred(ref) {
        if (!isModelRef(ref) || !isSource(ref)) return 'unknown model';
        const scheme = schemeOf(ref);
        if (!allowed.has(scheme)) return allowed.size ? `this server does not load ${scheme}: models` : 'this server runs only its own models';
        try {
            if (!isPinned(ref)) return 'the link does not pin its model to a commit; make it again';
            if (scheme === 'raw') {
                const { url } = parseRawRef(ref);
                if (url.startsWith('/')) return localDir(ref, root) === false ? 'not a model this server holds' : null;
                if (!hosts.has(new URL(url).origin)) return 'this server does not load models from that address';
            }
        } catch {
            return 'invalid model reference';
        }
        return null;
    }

    async function load(ref) {
        try {
            const source = await open(ref, { root, token: null, cache: false, allowedOrigins: hosts });
            if (source.ref !== ref) return { refuse: brief(`this link names a copy; the model is ${source.ref}`) };
            const manifest = await source.manifest();
            return { model: Object.freeze({ id: ref, name: manifest.model ?? ref, url: source.ref,
                                            unverified: Boolean(source.warnings?.length), ...geometry(manifest) }) };
        } catch (e) {
            // A reason the source gave (the model cannot run) is an answer.
            // Anything else may be the network and is not remembered for long.
            return { refuse: brief(e?.reasons?.[0] ?? e?.message ?? 'could not load model'), transient: !e?.permanent };
        }
    }

    return {
        allowed: [...allowed],
        barred,
        size: () => held.size,
        // { model } or { refuse: <why> }. Concurrent joins share one fetch; a
        // refusal that may have been the network is retried after failMs.
        async get(ref) {
            const no = barred(ref);
            if (no) return { refuse: no };
            for (;;) {
                const hit = held.get(ref);
                if (!hit) break;
                const r = await hit.result;
                if (!(r.transient && now() - hit.at > failMs)) {
                    if (held.get(ref) === hit || !held.has(ref)) {
                        held.delete(ref);
                        held.set(ref, hit);          // most recently used last
                        while (held.size > max) held.delete(held.keys().next().value);
                    }
                    return r;
                }
                if (held.get(ref) === hit) {
                    held.delete(ref);
                    break;
                }
            }
            const entry = { at: now(), result: load(ref) };
            held.set(ref, entry);
            while (held.size > max) held.delete(held.keys().next().value);
            return entry.result;
        },
    };
}
