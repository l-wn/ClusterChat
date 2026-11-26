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

const safe = (key) => key.replace(/\//g, '__').replace(/[^\w.-]/g, '_');

export function opfsCache({ root = 'clusterchat-hf', budget = DEFAULT_BUDGET } = {}) {
    const top = async (create) => (await navigator.storage.getDirectory()).getDirectoryHandle(root, { create });
    const dirOf = async (key, create) => (await top(create)).getDirectoryHandle(safe(key), { create });
    const touch = async (dir) => {
        const w = await (await dir.getFileHandle('used', { create: true })).createWritable();
        await w.write(String(Date.now()));
        await w.close();
    };

    // Every cached model: its directory name, size and when it was last used.
    async function list() {
        const out = [];
        let t;
        try { t = await top(false); } catch { return out; }
        for await (const [key, dir] of t.entries()) {
            if (dir.kind !== 'directory') continue;
            let bytes = 0, used = 0;
            for await (const [name, h] of dir.entries()) {
                if (h.kind !== 'file') continue;
                const f = await h.getFile();
                if (name === 'used') used = f.lastModified; else bytes += f.size;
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

    async function trim(keep) {
        const t = await top(true);
        for (const key of evictions(await list(), await allowance(), keep)) {
            await t.removeEntry(key, { recursive: true }).catch(() => {});
        }
    }

    return {
        async open(key, name, size) {
            try {
                const dir = await dirOf(key, false);
                await dir.getFileHandle(`${name}.ok`);
                const file = await (await dir.getFileHandle(name)).getFile();
                if (file.size !== size) return null;
                touch(dir).catch(() => {});
                return { read: async (from, to) => new Uint8Array(await file.slice(from, to).arrayBuffer()) };
            } catch {
                return null;        // not cached, or no OPFS here
            }
        },
        async create(key, name) {
            const dir = await dirOf(key, true);
            await touch(dir);
            await trim(safe(key));
            await dir.removeEntry(`${name}.ok`).catch(() => {});
            const w = await (await dir.getFileHandle(name, { create: true })).createWritable();
            return {
                write: (chunk) => w.write(chunk),
                async close() {
                    await w.close();
                    await (await (await dir.getFileHandle(`${name}.ok`, { create: true })).createWritable()).close();
                },
                async abort() {
                    await w.abort().catch(() => {});
                    await dir.removeEntry(name).catch(() => {});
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
