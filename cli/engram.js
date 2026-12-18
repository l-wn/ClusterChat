// The CLI's Engram table readers (DeepSeek-V4.1):
//
//   fsEngramReader(dir)
//     Positional reads directly from local release-format safetensors shards
//     in `dir` (`--engram <dir>`).
//
//   cachedEngramReader(baseUrl, engCfg, cache)
//     Default CLI reader: when this peer claims or grows onto an Engram layer
//     (layer 1 or 14 on DeepSeek-V4.1-Flash), `prepareLayer(layer, onBytes)`
//     downloads that layer's `weight` and `scale` ranges once into `cli/hf-cache`
//     under the model's cache key and serves all subsequent row lookups via
//     sub-millisecond positional `fs` reads. Peers not holding an Engram layer
//     never call `prepareLayer` and download 0 bytes of Engram tables.
//
//   memCache()
//     A RAM store with diskCache's open/create interface, for
//     cachedEngramReader (`--engram ram`): a held layer's table (~94.5 GiB on
//     the release) is downloaded into this process's memory, for a box whose
//     disk and /dev/shm are too small. Gone when the process exits.

import { open } from 'node:fs/promises';
import { join } from 'node:path';

import { httpEngramReader } from '../web/engram.js';
import { isSource, openSource } from '../web/model/sources.js';

const CACHE_CHUNK = 16 * 1024 * 1024;
const FETCH_AHEAD = 8;

export function fsEngramReader(dir) {
    const handles = new Map(); // path -> Promise<FileHandle>
    let closed = false;

    const getHandle = (relPath) => {
        if (closed) return Promise.reject(new Error(`${dir}: Engram reader is closed`));
        let p = handles.get(relPath);
        if (!p) {
            const full = join(dir, relPath);
            p = open(full, 'r');
            handles.set(relPath, p);
            p.catch(() => { if (handles.get(relPath) === p) handles.delete(relPath); });
        }
        return p;
    };

    return {
        async read(relPath, from, to) {
            if (closed) throw new Error(`${dir}: Engram reader is closed`);
            const len = to - from;
            if (!(len > 0)) return new Uint8Array(0);
            const fh = await getHandle(relPath);
            if (closed) throw new Error(`${dir}: Engram reader is closed`);
            const buf = Buffer.allocUnsafe(len);
            const { bytesRead } = await fh.read(buf, 0, len, from);
            if (bytesRead !== len) {
                throw new Error(`${join(dir, relPath)}: short read of ${bytesRead}/${len} bytes at ${from}`);
            }
            return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
        },
        async close() {
            closed = true;
            const all = [...handles.values()];
            handles.clear();
            await Promise.all(all.map(async (p) => (await p.catch(() => null))?.close?.().catch(() => {})));
        },
    };
}

export function memCache() {
    const files = new Map();     // `${key}/${name}` -> { size, chunks: [{ at, bytes }] }
    const id = (key, name) => `${key}/${name}`;
    return {
        root: 'ram',
        async open(key, name, size) {
            const f = files.get(id(key, name));
            if (!f || f.size !== size) return null;
            const { chunks } = f;
            // The chunk holding byte `at`: the last whose start is <= at.
            const find = (at) => {
                let lo = 0, hi = chunks.length - 1;
                while (lo < hi) {
                    const mid = (lo + hi + 1) >> 1;
                    if (chunks[mid].at <= at) lo = mid; else hi = mid - 1;
                }
                return lo;
            };
            return {
                async read(from, to) {
                    const out = new Uint8Array(to - from);
                    for (let i = find(from), o = 0; o < out.length; i++) {
                        const c = chunks[i];
                        if (!c) throw new Error(`ram:${name}: short read at ${from + o}`);
                        const s = from + o - c.at, n = Math.min(c.bytes.length - s, out.length - o);
                        out.set(c.bytes.subarray(s, s + n), o);
                        o += n;
                    }
                    return out;
                },
                close: async () => {},
            };
        },
        async create(key, name, size) {
            const chunks = [];
            let at = 0;
            return {
                write: async (chunk) => {
                    // A copy, so the store does not pin a larger response buffer.
                    chunks.push({ at, bytes: Uint8Array.from(chunk) });
                    at += chunk.length;
                },
                close: async () => {
                    if (size != null && at !== size) throw new Error(`ram:${name}: ${at} of ${size} bytes written`);
                    files.set(id(key, name), { size: at, chunks });
                },
                abort: async () => { chunks.length = 0; },
            };
        },
        async usage() {
            let bytes = 0;
            for (const f of files.values()) bytes += f.size;
            return { bytes, models: files.size ? 1 : 0, budget: Infinity };
        },
    };
}

export function cachedEngramReader(baseUrl, engCfg, cache) {
    const fallback = httpEngramReader(baseUrl);
    const spans = [];          // [{ path, start, end, held }]
    const preparing = new Map(); // layer -> Promise<void>
    let closed = false;
    let keyP = null;

    const resolveKey = async () => {
        if (keyP) return keyP;
        keyP = (async () => {
            if (isSource(baseUrl)) {
                const src = await openSource(baseUrl);
                return src.model.cacheKey ?? `src:${baseUrl}`;
            }
            return `url:${baseUrl}`;
        })();
        return keyP;
    };

    const findSpan = (path, from, to) => spans.find(
        (s) => s.path === path && from >= s.start && to <= s.end);

    return {
        async prepareLayer(layer, onBytes) {
            if (closed || !cache) return;
            const tab = engCfg?.tables?.find((t) => t.layer === layer);
            if (!tab) return;
            if (preparing.has(layer)) return preparing.get(layer);

            const task = (async () => {
                const cacheKey = await resolveKey();
                const items = [
                    { kind: 'weight', span: tab.weight },
                    { kind: 'scale', span: tab.scale },
                ].filter((x) => x.span && x.span.bytes > 0);
                const total = items.reduce((n, x) => n + x.span.bytes, 0);
                let done = 0;

                for (const { kind, span } of items) {
                    if (closed) return;
                    if (findSpan(span.path, span.at, span.at + span.bytes)) {
                        done += span.bytes;
                        continue;
                    }
                    const name = `engram_L${String(layer).padStart(2, '0')}.${kind}.bin`;
                    let held = await cache.open(cacheKey, name, span.bytes).catch(() => null);
                    if (!held) {
                        onBytes?.(done, total);
                        const w = await cache.create(cacheKey, name, span.bytes);
                        try {
                            // FETCH_AHEAD ranges in flight, written in order: one
                            // range at a time is latency-bound on a ~100 GB table.
                            const fetch = (off) => fallback.read(span.path, span.at + off,
                                span.at + off + Math.min(CACHE_CHUNK, span.bytes - off));
                            const ahead = [];
                            let next = 0;
                            const fill = () => {
                                while (ahead.length < FETCH_AHEAD && next < span.bytes) {
                                    const p = fetch(next);
                                    p.catch(() => {});      // awaited in order below
                                    ahead.push(p);
                                    next += CACHE_CHUNK;
                                }
                            };
                            fill();
                            while (ahead.length) {
                                if (closed) throw new Error('Engram reader closed during cache download');
                                const chunk = await ahead.shift();
                                fill();
                                await w.write(chunk);
                                done += chunk.length;
                                onBytes?.(done, total);
                            }
                            await w.close();
                        } catch (err) {
                            await w.abort().catch(() => {});
                            throw err;
                        }
                        held = await cache.open(cacheKey, name, span.bytes);
                    } else {
                        done += span.bytes;
                        onBytes?.(done, total);
                    }
                    if (closed) {
                        await held?.close?.().catch(() => {});
                        return;
                    }
                    if (held) {
                        spans.push({
                            path: span.path,
                            start: span.at,
                            end: span.at + span.bytes,
                            held,
                        });
                    }
                }
            })();

            preparing.set(layer, task);
            try {
                await task;
            } catch (err) {
                preparing.delete(layer);
                throw err;
            }
        },

        async read(path, from, to) {
            if (closed) throw new Error('Engram reader is closed');
            if (!(to > from)) return new Uint8Array(0);
            const hit = findSpan(path, from, to);
            if (hit) return hit.held.read(from - hit.start, to - hit.start);
            return fallback.read(path, from, to);
        },

        async close() {
            closed = true;
            const helds = spans.splice(0).map((s) => s.held);
            preparing.clear();
            await Promise.all(helds.map((h) => Promise.resolve(h?.close?.()).catch(() => {})));
        },
    };
}
