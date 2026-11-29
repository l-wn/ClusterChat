// An unconverted checkpoint at any URL: config.json, safetensors (one file,
// or shards with their index) and a tokenizer.json in one directory, read
// over plain HTTP with Range. The raw: provider of web/model/sources.js.
//
//   raw:<url>[@<fingerprint>][:<dtype>]
//   raw:https://example.org/models/my-llama:q8
//   raw:/weights/.hf-tiny-moe            same-origin, in a page
//
// It is the hub provider (source.js) with another transport: the same reader
// turns the checkpoint into a manifest and files. What a plain URL lacks is a
// commit to pin, so the reference carries a fingerprint instead: a hash of
// the config and of every shard's header (each tensor's name, dtype, shape
// and position). It changes when the checkpoint is re-exported or re-sharded.
// It cannot see weights edited in place under an unchanged layout; a host
// that does that is not one to load from.

import { Shards } from './safetensors.js';
import { openModel, asSource } from './source.js';
import { encodeRepoPath, readRangeResponse } from './repo.js';

const DTYPE = /:(f32|f16|q8)$/;
const PRINT = /@([0-9a-f]{16})$/;
const MAX_REDIRECTS = 5;

export function parseRawRef(ref) {
    let s = String(ref).replace(/^raw:/i, '');
    const dtype = DTYPE.exec(s)?.[1] ?? null;
    if (dtype) s = s.replace(DTYPE, '');
    const fingerprint = PRINT.exec(s)?.[1] ?? null;
    if (fingerprint) s = s.replace(PRINT, '');
    if (/[\x00-\x1f\x7f\\?#]/.test(s) || s.startsWith('//')) {
        throw Object.assign(new Error(`${ref}: invalid raw: model URL`), { permanent: true });
    }
    const url = s.replace(/\/$/, '');
    if (/^https?:\/\//.test(url)) {
        let parsed;
        try {
            parsed = new URL(url);
        } catch {
            throw Object.assign(new Error(`${ref}: invalid raw: model URL`), { permanent: true });
        }
        if ((parsed.protocol !== 'http:' && parsed.protocol !== 'https:') || parsed.search || parsed.hash) {
            throw Object.assign(new Error(`${ref}: invalid raw: model URL`), { permanent: true });
        }
    } else if (!url.startsWith('/')) {
        throw Object.assign(new Error(`${ref}: expected raw:<https URL or /rooted/path> of a checkpoint directory`), { permanent: true });
    }
    return { url, fingerprint, dtype };
}

export const rawRef = (url, fingerprint, dtype) =>
    `raw:${url}${fingerprint ? `@${fingerprint}` : ''}${dtype ? `:${dtype}` : ''}`;

// A rooted path is on the page's own origin; a process without one (the
// signaling server) sets where that is.
let origin = null;
export function setRawOrigin(o) { origin = o ? String(o).replace(/\/$/, '') : null; }
const absolute = (url) => (url.startsWith('/')
    ? `${origin ?? globalThis.location?.origin ?? ''}${url}` : url);

export function urlRepo(url, { fetch: fetcher = globalThis.fetch, retries = 4, allowedOrigins = null } = {}) {
    const base = absolute(url);
    const allowedSet = allowedOrigins ? new Set([...allowedOrigins].map((o) => new URL(o).origin)) : null;
    const memo = new Map();

    // Enforce per-hop origin checks only when an explicit origin allowlist is
    // supplied (server-side visitor opens). Browser and operator opens pass no
    // allowlist and follow redirects normally (e.g. to CDNs / signed storage).
    async function fetchChecked(target, headers) {
        if (!allowedSet) {
            return fetcher(target, headers ? { headers } : undefined);
        }
        let current = target;
        for (let hop = 0; ; hop++) {
            const init = headers ? { headers, redirect: 'manual' } : { redirect: 'manual' };
            const r = await fetcher(current, init);
            if (r.type === 'opaqueredirect') {
                await r.body?.cancel?.().catch(() => {});
                throw Object.assign(new Error(`${target}: opaque redirect blocked`), { permanent: true });
            }
            if (r.status >= 300 && r.status < 400) {
                await r.body?.cancel?.().catch(() => {});
                const loc = r.headers?.get?.('location');
                if (!loc) {
                    throw Object.assign(new Error(`${current}: redirect ${r.status} without Location`), { permanent: true, status: r.status });
                }
                if (hop >= MAX_REDIRECTS) {
                    throw Object.assign(new Error(`${target}: too many redirects`), { permanent: true });
                }
                let next;
                try {
                    next = new URL(loc, current);
                } catch {
                    throw Object.assign(new Error(`${current}: invalid redirect location`), { permanent: true });
                }
                if (next.protocol !== 'http:' && next.protocol !== 'https:') {
                    throw Object.assign(new Error(`${target}: redirect to disallowed protocol ${next.protocol}`), { permanent: true });
                }
                if (!allowedSet.has(next.origin)) {
                    throw Object.assign(new Error(`${target}: redirect to disallowed origin ${next.origin}`), { permanent: true });
                }
                current = next.href;
                continue;
            }
            return r;
        }
    }

    async function get(path, headers) {
        const target = `${base}/${encodeRepoPath(path)}`;
        let last;
        for (let attempt = 0; attempt <= retries; attempt++) {
            try {
                const r = await fetchChecked(target, headers);
                if (r.status < 500 && r.status !== 429) return r;
                last = Object.assign(new Error(`${target}: ${r.status}`), { status: r.status });
                await r.body?.cancel?.().catch(() => {});
            } catch (e) {
                if (e.permanent) throw e;
                last = e;
            }
            if (attempt < retries) await new Promise((res) => setTimeout(res, 500 * 2 ** attempt));
        }
        throw last;
    }
    const small = async (path) => {
        const r = await get(path);
        if (r.status === 404) { await r.body?.cancel?.().catch(() => {}); return null; }
        if (!r.ok) throw Object.assign(new Error(`${base}/${path}: ${r.status}`), { status: r.status, permanent: true });
        return r;
    };
    return {
        id: url, revision: null,
        json(path) {
            if (!memo.has(path)) {
                const p = small(path).then((r) => r?.json() ?? null);
                p.catch(() => memo.delete(path));
                memo.set(path, p);
            }
            return memo.get(path);
        },
        async text(path) { return (await small(path))?.text() ?? null; },
        async range(path, from, to) {
            const r = await get(path, { Range: `bytes=${from}-${to}` });
            if (!r.ok) {
                await r.body?.cancel?.().catch(() => {});
                throw Object.assign(new Error(`${base}/${path}: ${r.status}`), { status: r.status, permanent: r.status < 500 });
            }
            return await readRangeResponse(r, from, to, `${base}/${path}`);
        },
    };
}

async function sha256hex(text) {
    const subtle = globalThis.crypto?.subtle ?? (await import('node:crypto')).webcrypto.subtle;
    const hash = new Uint8Array(await subtle.digest('SHA-256', new TextEncoder().encode(text)));
    return [...hash].map((b) => b.toString(16).padStart(2, '0')).join('');
}

// What pins a checkpoint that has no commit: its config and where every
// tensor sits in which shard.
export async function fingerprint(config, shards) {
    const layout = [...shards.tensors].map(([name, t]) => [name, t.dtype, t.shape, t.path, t.at, t.bytes]).sort();
    return (await sha256hex(JSON.stringify([config, layout]))).slice(0, 16);
}

export const rawProvider = {
    pinned: (ref) => parseRawRef(ref).fingerprint !== null,
    name: (ref) => parseRawRef(ref).url.split('/').filter(Boolean).pop(),
    open: (ref, opts) => openRaw(ref, null, opts),
};

// Opens a raw: reference. `repo` is the transport to read it over: plain HTTP
// by default, a directory for a process that has the checkpoint on disk.
export async function openRaw(ref, repo = null, { allowedOrigins = null } = {}) {
    {
        const { url, fingerprint: want, dtype } = parseRawRef(ref);
        repo ??= urlRepo(url, { allowedOrigins });
        const name = rawProvider.name(ref);
        const refuse = (why) => Object.assign(new Error(`${name} cannot be loaded: ${why}`),
            { permanent: true, reasons: [why] });
        const config = await repo.json('config.json');
        if (!config) throw refuse(`no config.json at ${url}: not a checkpoint directory`);
        let shards;
        try {
            shards = await Shards.open(repo);
        } catch (e) {
            if (e.status !== 404) throw e;
            throw refuse(`no safetensors weights at ${url}`);
        }
        repo.revision = await fingerprint(config, shards);
        if (want && want !== repo.revision) {
            throw refuse(`the checkpoint at ${url} is not the one this link was made for (it has changed since)`);
        }
        const model = await openModel(repo, { dtype: dtype ?? 'q8', model: name, shards });
        return asSource(model, { ref: rawRef(url, repo.revision, dtype ?? 'q8'), name });
    }
}
