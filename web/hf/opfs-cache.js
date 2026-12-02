// The browser's cache for model weights in the origin private file system.
// Shared by checkpoints converted on the way in (web/hf/) and native hosted
// weight directories (web/model/weight-cache.js), under one LRU budget
// (cache-policy.js).
//
// A file counts as present only once its `.ok` marker exists, written after
// the data is closed, so a tab closed mid-download leaves nothing that reads
// as a whole file. Each model's directory holds a `used` file whose
// modification time is when it was last read or written; when the cache is
// over budget, whole models go, least recently used first (cache-policy.js).
//
// Inside a Dedicated Worker (serve-worker.js), FileSystemSyncAccessHandle is
// supported across Chrome, Edge, Firefox and Safari — enabling mid-file
// resumability (`openResumable`) and avoiding createWritable()'s swap-file copy.

import { evictions, DEFAULT_BUDGET } from './cache-policy.js';

async function sha256hex(text) {
    const subtle = globalThis.crypto?.subtle ?? (await import('node:crypto')).webcrypto.subtle;
    const hash = new Uint8Array(await subtle.digest('SHA-256', new TextEncoder().encode(text)));
    return [...hash].map((b) => b.toString(16).padStart(2, '0')).join('');
}

const dirName = async (key) => (await sha256hex(String(key))).slice(0, 32);

const isQuotaError = (err) => err?.name === 'QuotaExceededError' || /quota/i.test(err?.message ?? '');

// Best-effort durability: ask the browser not to evict the origin's storage.
// StorageManager.persist() is [Exposed=Window] in the Storage spec, so call
// this on the main thread (peer.js); in workers it returns false cleanly.
export async function persistStorage() {
    if (typeof globalThis.navigator?.storage?.persist !== 'function') return false;
    try { return await globalThis.navigator.storage.persist(); } catch { return false; }
}

// Write a small file (marker, timestamp, resume cursor) using whichever OPFS
// write API this realm supports: createWritable on main thread / Chromium,
// falling back to createSyncAccessHandle in Safari Dedicated Workers.
async function writeSmallFile(dir, name, text = '') {
    const fh = await dir.getFileHandle(name, { create: true });
    if (typeof fh.createWritable === 'function') {
        const w = await fh.createWritable();
        try {
            if (text) await w.write(text);
            await w.close();
        } catch (err) {
            await w.abort().catch(() => {});
            throw err;
        }
        return;
    }
    if (typeof fh.createSyncAccessHandle === 'function') {
        const h = await fh.createSyncAccessHandle();
        try {
            h.truncate(0);
            if (text) h.write(new TextEncoder().encode(text), { at: 0 });
            h.flush();
        } finally {
            h.close();
        }
        return;
    }
    throw new Error(`OPFS file handle for ${name} has no writable API`);
}

async function readJsonFile(dir, name) {
    try {
        const f = await (await dir.getFileHandle(name)).getFile();
        return JSON.parse(await f.text());
    } catch {
        return null;
    }
}

export function opfsCache({ root = 'clusterchat-hf', budget = DEFAULT_BUDGET } = {}) {
    const top = async (create) => (await navigator.storage.getDirectory()).getDirectoryHandle(root, { create });
    // Detect FileSystemFileHandle.prototype.move without creating a probe file
    // in browsers; in non-browser mocks without the global constructor, probe once.
    let moveSupported = typeof globalThis.FileSystemFileHandle === 'function'
        ? typeof globalThis.FileSystemFileHandle.prototype?.move === 'function'
        : null;
    let persisted = false;
    const ensurePersisted = () => {
        if (persisted) return;
        persisted = true;
        persistStorage();
    };

    const touchQueues = new Map();
    const touch = (id, dir) => {
        const prev = touchQueues.get(id) ?? Promise.resolve();
        const next = prev.then(() => writeSmallFile(dir, 'used', String(Date.now()))).catch(() => {});
        touchQueues.set(id, next);
        next.finally(() => { if (touchQueues.get(id) === next) touchQueues.delete(id); });
        return next;
    };

    // Every cached model: its directory name, size and when it was last used.
    async function list() {
        const out = [];
        let t;
        try { t = await top(false); } catch { return out; }
        for await (const [key, dir] of t.entries()) {
            if (dir.kind !== 'directory') continue;
            let bytes = 0, used = 0;
            try {
                for await (const [name, h] of dir.entries()) {
                    if (h.kind !== 'file') continue;
                    let f;
                    try { f = await h.getFile(); } catch { continue; }
                    if (name === 'used') used = f.lastModified; else bytes += f.size;
                }
            } catch {
                continue;
            }
            out.push({ key, bytes, used });
        }
        return out;
    }

    // Do not clamp `budget` by navigator.storage.estimate().quota / 2: Chrome
    // reports a fresh origin's quota as usage + ~10 GiB and grows it as the
    // origin writes, so clamping would prematurely evict cached models on a
    // large disk. Reactive eviction below handles real disk pressure instead.
    async function trim(keep, needed = 0) {
        const t = await top(true);
        for (const key of evictions(await list(), budget, keep, needed)) {
            await t.removeEntry(key, { recursive: true }).catch(() => {});
        }
    }

    // Drop the single oldest model directory other than `keep` when an actual
    // write hits QuotaExceededError. Returns true if anything was reclaimed.
    async function evictOldest(keep) {
        const entries = (await list())
            .filter((e) => e.key !== keep)
            .sort((a, b) => a.used - b.used);
        if (!entries.length) return false;
        const t = await top(false);
        await t.removeEntry(entries[0].key, { recursive: true }).catch(() => {});
        return true;
    }

    return {
        async open(key, name, size) {
            try {
                const id = await dirName(key);
                const dir = await (await top(false)).getDirectoryHandle(id, { create: false });
                await dir.getFileHandle(`${name}.ok`);
                const file = await (await dir.getFileHandle(name)).getFile();
                if (file.size !== size) return null;
                touch(id, dir);
                return {
                    size: file.size,
                    read: async (from, to) => new Uint8Array(await file.slice(from, to).arrayBuffer()),
                };
            } catch {
                return null;        // not cached, or no OPFS here
            }
        },

        async create(key, name, size = 0) {
            ensurePersisted();
            const id = await dirName(key);
            const dir = await (await top(true)).getDirectoryHandle(id, { create: true });
            await touch(id, dir);
            await trim(id, size);
            let partName = null, partHandle = null;
            if (moveSupported !== false) {
                partName = `${name}.${Math.random().toString(36).slice(2, 10)}.part`;
                partHandle = await dir.getFileHandle(partName, { create: true });
                if (moveSupported === null) moveSupported = typeof partHandle.move === 'function';
                if (!moveSupported) {
                    await dir.removeEntry(partName).catch(() => {});
                    partName = null;
                    partHandle = null;
                }
            }
            const canMove = Boolean(partHandle);
            const targetHandle = canMove ? partHandle : await dir.getFileHandle(name, { create: true });

            // Safari Dedicated Workers lack createWritable(); fall back to SyncAccessHandle.
            if (typeof targetHandle.createWritable !== 'function'
                && typeof targetHandle.createSyncAccessHandle === 'function') {
                if (!canMove) await dir.removeEntry(`${name}.ok`).catch(() => {});
                let h;
                try {
                    h = await targetHandle.createSyncAccessHandle();
                    h.truncate(0);
                } catch (e) {
                    if (canMove) await dir.removeEntry(partName).catch(() => {});
                    throw e;
                }
                let at = 0, closed = false;
                const finishHandle = () => {
                    if (closed) return;
                    closed = true;
                    try { h.flush(); } catch { /* ignore */ }
                    h.close();
                };
                return {
                    async write(chunk) {
                        const b = chunk instanceof Uint8Array ? chunk : new Uint8Array(chunk);
                        try {
                            const n = h.write(b, { at });
                            if (n !== b.byteLength) throw new Error(`${name}: short OPFS write ${n}/${b.byteLength}`);
                            at += n;
                        } catch (err) {
                            if (!isQuotaError(err) || !(await evictOldest(id))) throw err;
                            const n = h.write(b, { at });
                            if (n !== b.byteLength) throw new Error(`${name}: short OPFS write ${n}/${b.byteLength}`);
                            at += n;
                        }
                    },
                    async close() {
                        finishHandle();
                        if (canMove) {
                            try { await partHandle.move(name); }
                            catch {
                                await dir.removeEntry(name).catch(() => {});
                                await partHandle.move(name);
                            }
                        }
                        await writeSmallFile(dir, `${name}.ok`);
                        await touch(id, dir);
                        await trim(id);
                    },
                    async abort() {
                        finishHandle();
                        if (canMove) await dir.removeEntry(partName).catch(() => {});
                    },
                };
            }

            let w;
            try {
                w = await targetHandle.createWritable();
            } catch (e) {
                if (canMove) await dir.removeEntry(partName).catch(() => {});
                throw e;
            }
            return {
                async write(chunk) {
                    try {
                        await w.write(chunk);
                    } catch (err) {
                        if (!isQuotaError(err) || !(await evictOldest(id))) throw err;
                        await w.write(chunk);
                    }
                },
                async close() {
                    if (canMove) {
                        await w.close();
                        try {
                            await partHandle.move(name);
                        } catch {
                            await dir.removeEntry(name).catch(() => {});
                            await partHandle.move(name);
                        }
                    } else {
                        // createWritable() already buffers in a browser-managed swap file;
                        // commit directly without copying multi-GB files a second time.
                        await dir.removeEntry(`${name}.ok`).catch(() => {});
                        await w.close();
                    }
                    await writeSmallFile(dir, `${name}.ok`);
                    await touch(id, dir);
                    await trim(id);
                },
                async abort() {
                    await w.abort().catch(() => {});
                    if (canMove) await dir.removeEntry(partName).catch(() => {});
                },
            };
        },

        // Resumable SyncAccessHandle writer (Dedicated Workers only) for large
        // ranged weight files. Writes directly into `name` while `.ok` is
        // absent, checkpointing progress in `${name}.meta` (data flushed first)
        // so an interrupted multi-hundred-MiB download resumes without a swap
        // copy or re-downloading completed chunks. Returns null outside workers.
        async openResumable(key, name, size) {
            if (!(size > 0)) return null;
            ensurePersisted();
            const id = await dirName(key);
            const dir = await (await top(true)).getDirectoryHandle(id, { create: true });
            const fh = await dir.getFileHandle(name, { create: true });
            if (typeof fh.createSyncAccessHandle !== 'function') return null;

            await touch(id, dir);
            await trim(id, size);
            await dir.removeEntry(`${name}.ok`).catch(() => {});

            const metaName = `${name}.meta`;
            const meta = await readJsonFile(dir, metaName);
            const h = await fh.createSyncAccessHandle();
            let from = 0;
            try {
                const diskSize = h.getSize();
                if (meta && meta.size === size && Number.isInteger(meta.done)
                    && meta.done > 0 && meta.done <= size && diskSize >= meta.done) {
                    from = meta.done;
                    if (diskSize > from) h.truncate(from);
                } else {
                    if (diskSize > 0) h.truncate(0);
                    from = 0;
                }
            } catch (err) {
                h.close();
                throw err;
            }

            let closed = false;
            const closeSync = () => {
                if (closed) return;
                closed = true;
                try { h.flush(); } catch { /* ignore */ }
                try { h.close(); } catch { /* ignore */ }
            };

            return {
                from,
                async write(at, chunk) {
                    const b = chunk instanceof Uint8Array ? chunk : new Uint8Array(chunk);
                    try {
                        const n = h.write(b, { at });
                        if (n !== b.byteLength) throw new Error(`${name}: short OPFS write ${n}/${b.byteLength}`);
                    } catch (err) {
                        if (!isQuotaError(err) || !(await evictOldest(id))) throw err;
                        const n = h.write(b, { at });
                        if (n !== b.byteLength) throw new Error(`${name}: short OPFS write ${n}/${b.byteLength}`);
                    }
                },
                async flush(done) {
                    h.flush();
                    await writeSmallFile(dir, metaName, JSON.stringify({ done, size }));
                },
                async close() {
                    closeSync();
                    await dir.removeEntry(metaName).catch(() => {});
                    await writeSmallFile(dir, `${name}.ok`);
                    await touch(id, dir);
                    await trim(id);
                },
                async abort() {
                    // Preserve flushed bytes + `.meta` so the next attempt can resume.
                    closeSync();
                },
            };
        },

        // Evict one file (data, `.ok` marker, `.meta` cursor) — e.g. if a
        // cached copy fails tensor validation on read.
        async remove(key, name) {
            try {
                const id = await dirName(key);
                const dir = await (await top(false)).getDirectoryHandle(id, { create: false });
                for (const entry of [`${name}.ok`, `${name}.meta`, name]) {
                    await dir.removeEntry(entry).catch(() => {});
                }
            } catch { /* not present */ }
        },

        // For a settings panel, and the console: what is kept, and dropping it.
        async usage() {
            const models = await list();
            return { bytes: models.reduce((a, m) => a + m.bytes, 0), models: models.length, budget };
        },
        async clear() {
            await (await navigator.storage.getDirectory()).removeEntry(root, { recursive: true }).catch(() => {});
        },
    };
}
