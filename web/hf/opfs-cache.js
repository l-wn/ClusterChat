// The browser's cache for checkpoints converted on the way in (web/hf/): the
// converted files, kept in the origin private file system. The hub's signed
// URLs are no-store, so the HTTP cache keeps nothing, and without this every
// reload downloads and converts again. Same contract as cli/hf-cache.js; see
// source.js openModel for it.
//
// A file counts as present only once its `.ok` marker exists, written after
// the data is closed, so a tab closed mid-download leaves nothing that reads
// as a whole file. Each model's directory holds a `used` file whose
// modification time is when it was last read or written; when the cache is
// over budget, whole models go, least recently used first (cache-policy.js).

import { evictions, DEFAULT_BUDGET } from './cache-policy.js';

async function sha256hex(text) {
    const subtle = globalThis.crypto?.subtle ?? (await import('node:crypto')).webcrypto.subtle;
    const hash = new Uint8Array(await subtle.digest('SHA-256', new TextEncoder().encode(text)));
    return [...hash].map((b) => b.toString(16).padStart(2, '0')).join('');
}

const dirName = async (key) => (await sha256hex(String(key))).slice(0, 32);

export function opfsCache({ root = 'clusterchat-hf', budget = DEFAULT_BUDGET } = {}) {
    const top = async (create) => (await navigator.storage.getDirectory()).getDirectoryHandle(root, { create });
    // Detect FileSystemFileHandle.prototype.move without creating a probe file
    // in browsers; in non-browser mocks without the global constructor, probe once.
    let moveSupported = typeof globalThis.FileSystemFileHandle === 'function'
        ? typeof globalThis.FileSystemFileHandle.prototype?.move === 'function'
        : null;
    const touchQueues = new Map();
    const touch = (id, dir) => {
        const prev = touchQueues.get(id) ?? Promise.resolve();
        const next = prev.then(async () => {
            const w = await (await dir.getFileHandle('used', { create: true })).createWritable();
            try {
                await w.write(String(Date.now()));
                await w.close();
            } catch {
                await w.abort().catch(() => {});
            }
        }).catch(() => {});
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

    // Half of what the browser gives this origin, when it says and that is less.
    async function allowance() {
        const quota = (await navigator.storage.estimate?.().catch(() => null))?.quota;
        return quota ? Math.min(budget, quota / 2) : budget;
    }

    async function trim(keep, needed = 0) {
        const t = await top(true);
        for (const key of evictions(await list(), await allowance(), keep, needed)) {
            await t.removeEntry(key, { recursive: true }).catch(() => {});
        }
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
                return { read: async (from, to) => new Uint8Array(await file.slice(from, to).arrayBuffer()) };
            } catch {
                return null;        // not cached, or no OPFS here
            }
        },
        async create(key, name, size = 0) {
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
            let w;
            try {
                w = await targetHandle.createWritable();
            } catch (e) {
                if (canMove) await dir.removeEntry(partName).catch(() => {});
                throw e;
            }
            return {
                write: (chunk) => w.write(chunk),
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
                    const okW = await (await dir.getFileHandle(`${name}.ok`, { create: true })).createWritable();
                    await okW.close();
                    await touch(id, dir);
                    await trim(id);
                },
                async abort() {
                    await w.abort().catch(() => {});
                    if (canMove) await dir.removeEntry(partName).catch(() => {});
                },
            };
        },
        // For a settings panel, and the console: what is kept, and dropping it.
        async usage() {
            const models = await list();
            return { bytes: models.reduce((a, m) => a + m.bytes, 0), models: models.length, budget: await allowance() };
        },
        async clear() {
            await (await navigator.storage.getDirectory()).removeEntry(root, { recursive: true }).catch(() => {});
        },
    };
}
