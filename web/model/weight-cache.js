// Unified local weight-file cache orchestration for native HTTP/R2 checkpoints
// (e.g. https://weights.clusterchat.io/... and /weights/...).
//
// Uses the same cache contract as web/hf/source.js (implemented by
// web/hf/opfs-cache.js), so hosted and HuggingFace checkpoints share one OPFS
// store and one LRU budget. Cache errors (incognito SecurityError,
// QuotaExceededError, concurrent-tab lock contention) always fall back cleanly
// to uncached HTTP downloads and never abort model loading.

// Bytes handed on per read when materializing a cached file into an ArrayBuffer.
const READ_CHUNK = 16 * 1024 * 1024;

// How often a resumable SyncAccessHandle download flushes data + cursor to OPFS.
const CHECKPOINT_BYTES = 32 * 1024 * 1024;

let defaultWeightCache = null;

export function setWeightCache(cache) { defaultWeightCache = cache ?? null; }
export function getWeightCache() { return defaultWeightCache; }

// Distinct namespace from hf:/raw: keys so URL checkpoints never collide with
// converted repo keys inside the shared OPFS root.
export const urlCacheKey = (baseUrl) => `url:${String(baseUrl ?? '').replace(/\/$/, '')}`;

// Only cache remote HTTP(S) checkpoints (e.g. https://weights.clusterchat.io/...).
// Relative dev paths like `/weights/tiny-...` are already local and often
// regenerated in place at the same path and byte size during development.
export const isCacheableUrl = (baseUrl) => /^https?:\/\//i.test(String(baseUrl ?? ''));

// Open a complete cached weight file of exact length `bytes`, or null on miss /
// error. Returned reader: { byteLength, read(from, to), close() }.
export async function openCachedWeight(baseUrl, filename, bytes, cache = defaultWeightCache) {
    if (!cache || !(bytes > 0) || !isCacheableUrl(baseUrl)) return null;
    try {
        const hit = await cache.open(urlCacheKey(baseUrl), filename, bytes);
        if (!hit) return null;
        return {
            byteLength: hit.size ?? bytes,
            read: (from, to) => hit.read(from, to),
            close: () => hit.close?.(),
        };
    } catch {
        return null;
    }
}

// Materialize a cached reader into a single ArrayBuffer (for callers like
// loadFile() that expect an ArrayBuffer), driving `onBytes` as chunks read.
export async function readCachedBuffer(handle, onBytes) {
    const total = handle.byteLength;
    const out = new Uint8Array(total);
    let at = 0;
    while (at < total) {
        const end = Math.min(total, at + READ_CHUNK);
        const chunk = await handle.read(at, end);
        if (chunk.byteLength !== end - at) {
            throw new Error(`cached weight short read at ${at}: got ${chunk.byteLength}, expected ${end - at}`);
        }
        out.set(chunk, at);
        at = end;
        onBytes?.(at, total);
    }
    return out.buffer;
}

// Best-effort persist a downloaded ArrayBuffer into the cache via create().
async function saveBufferToCache(cache, key, filename, buf) {
    let w = null;
    try {
        w = await cache.create(key, filename, buf.byteLength);
        if (!w) return;
        await w.write(new Uint8Array(buf));
        await w.close();
    } catch {
        await w?.abort?.().catch(() => {});
    }
}

// Evict a single cached file (e.g. after a corrupt read/upload failure) so the
// next attempt refetches it cleanly from the network.
export async function evictCachedWeight(baseUrl, filename, cache = defaultWeightCache) {
    if (!cache || !isCacheableUrl(baseUrl) || typeof cache.remove !== 'function') return;
    try { await cache.remove(urlCacheKey(baseUrl), filename); } catch { /* best-effort */ }
}

// Fetch a native URL weight file with OPFS caching:
//   1. Cache hit → return `{ handle, cached: true }` with zero HTTP requests.
//   2. Cache miss on a large file (`bytes > wholeMax`) when the cache supports
//      `openResumable` → stream 8 MiB ranges directly into OPFS with periodic
//      checkpoints (resuming where an interrupted download left off), then
//      return `{ handle, cached: true }`.
//   3. Otherwise (small file, non-worker realm, or OPFS failure) → delegate to
//      `downloadBuffer()` and persist best-effort via `create()`.
export async function fetchAndCacheWeight(baseUrl, filename, {
    bytes,
    onBytes,
    wholeMax,
    chunkBytes,
    fetchRange,
    downloadBuffer,
    stallMs,
    retries,
    cache = defaultWeightCache,
} = {}) {
    if (!cache || !(bytes > 0) || !isCacheableUrl(baseUrl)) {
        return { buffer: await downloadBuffer(), cached: false };
    }

    const hit = await openCachedWeight(baseUrl, filename, bytes, cache);
    if (hit) {
        onBytes?.(bytes, bytes);
        return { handle: hit, cached: true };
    }

    const key = urlCacheKey(baseUrl);
    const url = `${baseUrl}/${filename}`;

    if (bytes > wholeMax && typeof cache.openResumable === 'function') {
        let writer = null;
        try {
            writer = await cache.openResumable(key, filename, bytes);
        } catch {
            writer = null;
        }
        if (writer) {
            let done = writer.from;
            let sinceFlush = 0;
            let opfsFailed = false;
            let completed = false;
            try {
                if (done > 0) onBytes?.(done, bytes);
                while (done < bytes) {
                    const to = Math.min(done + chunkBytes, bytes) - 1;
                    const { status, buf } = await fetchRange(url, done, to, { stallMs, retries });
                    if (!buf.byteLength) throw new Error(`${filename}: empty range at ${done}`);
                    let slice;
                    if (status === 206) {
                        if (done + buf.byteLength > bytes) {
                            throw new Error(`${filename}: range at ${done} returned ${buf.byteLength} bytes, `
                                + `exceeding total ${bytes}`);
                        }
                        slice = new Uint8Array(buf);
                    } else if (status === 200) {
                        if (buf.byteLength !== bytes) {
                            throw new Error(`${filename}: HTTP 200 body size ${buf.byteLength} does not `
                                + `match expected ${bytes}`);
                        }
                        slice = new Uint8Array(buf, done, bytes - done);
                    } else {
                        throw new Error(`${filename}: unexpected HTTP ${status} for range ${done}-${to}`);
                    }
                    try {
                        await writer.write(done, slice);
                        done += slice.byteLength;
                        sinceFlush += slice.byteLength;
                        onBytes?.(done, bytes);
                        if (sinceFlush >= CHECKPOINT_BYTES && done < bytes) {
                            await writer.flush(done);
                            sinceFlush = 0;
                        }
                    } catch {
                        // Disk full / OPFS write error: abort cache write and fall
                        // back to the in-memory download path rather than failing.
                        opfsFailed = true;
                        break;
                    }
                }
                if (!opfsFailed) {
                    try {
                        await writer.close();
                        completed = true;
                    } catch {
                        opfsFailed = true;
                    }
                }
            } finally {
                if (!completed) await writer.abort().catch(() => {});
            }

            if (completed) {
                const stored = await openCachedWeight(baseUrl, filename, bytes, cache);
                if (stored) return { handle: stored, cached: true };
            }
            if (!opfsFailed) {
                // Download succeeded on disk, but reopening failed — fall back cleanly.
                return { buffer: await downloadBuffer(), cached: false };
            }
            // Fall through to uncached in-memory download on OPFS error.
            return { buffer: await downloadBuffer(), cached: false };
        }
    }

    const buffer = await downloadBuffer();
    if (buffer.byteLength === bytes) {
        await saveBufferToCache(cache, key, filename, buffer);
    }
    return { buffer, cached: false };
}
