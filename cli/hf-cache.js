// The disk cache for checkpoints converted on the way in (web/hf/): a model
// loaded straight from HuggingFace, or from any other source that is not
// already in the kernels' format. A peer converts the files it holds, which
// costs two to four times the download of a hosted q8 file plus the
// conversion, so the converted file is kept: the next start reads it from
// disk and asks the source for nothing.
//
// Under <cache>/hf/<key>/<file>, the key naming the source, the commit, the
// dtype and the converter version, so a copy never goes stale: a different
// commit or a changed converter is a different directory. A file appears
// under its name only when complete (written as .part, then renamed).
//
// The cache has a budget (CLUSTERCHAT_CACHE_GB, default 32). Over it, whole
// models go, least recently used first (web/hf/cache-policy.js).

import { createHash, randomBytes } from 'node:crypto';
import { mkdir, open, readdir, rename, rm, stat, utimes, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { DIR } from './cache.js';
import { evictions, DEFAULT_BUDGET } from '../web/hf/cache-policy.js';

let partSeq = 0;

const envBudget = () => {
    const gb = Number(process.env.CLUSTERCHAT_CACHE_GB);
    return Number.isFinite(gb) && gb > 0 ? gb * 1024 ** 3 : DEFAULT_BUDGET;
};

export function diskCache(root = join(DIR, 'hf'), { budget = envBudget() } = {}) {
    const dirOf = (key) => join(root, createHash('sha256').update(key).digest('hex').slice(0, 32));
    const touch = (dir) => { const now = new Date(); return utimes(join(dir, 'KEY'), now, now).catch(() => {}); };

    async function list() {
        const out = [];
        for (const key of await readdir(root).catch(() => [])) {
            const dir = join(root, key);
            let bytes = 0, used = 0;
            for (const name of await readdir(dir).catch(() => [])) {
                const s = await stat(join(dir, name)).catch(() => null);
                if (!s?.isFile()) continue;
                if (name === 'KEY') used = s.mtimeMs; else bytes += s.size;
            }
            out.push({ key, bytes, used });
        }
        return out;
    }

    async function trim(keep) {
        for (const key of evictions(await list(), budget, keep)) {
            await rm(join(root, key), { recursive: true, force: true });
        }
    }

    return {
        root,
        async open(key, name, size) {
            const path = join(dirOf(key), name);
            let fh;
            try {
                if ((await stat(path)).size !== size) return null;
                fh = await open(path, 'r');
            } catch {
                return null;
            }
            touch(dirOf(key));
            return {
                async read(from, to) {
                    const buf = Buffer.allocUnsafe(to - from);
                    const { bytesRead } = await fh.read(buf, 0, buf.length, from);
                    if (bytesRead !== buf.length) throw new Error(`${path}: short read at ${from}`);
                    return new Uint8Array(buf.buffer, buf.byteOffset, buf.length);
                },
                close: () => fh.close(),
            };
        },
        async create(key, name) {
            const dir = dirOf(key);
            await mkdir(dir, { recursive: true });
            // Which checkpoint a directory of hashes holds, for a person
            // looking; its modification time is when the model was last used.
            await writeFile(join(dir, 'KEY'), `${key}\n`);
            await trim(dir.split(/[\\/]/).pop());
            const part = join(dir, `${name}.${process.pid}.${++partSeq}.${randomBytes(4).toString('hex')}.part`);
            const fh = await open(part, 'w');
            return {
                write: async (chunk) => { await fh.write(chunk); },
                close: async () => { await fh.close(); await rename(part, join(dir, name)); },
                abort: async () => { await fh.close().catch(() => {}); await rm(part, { force: true }); },
            };
        },
        async usage() {
            const models = await list();
            return { bytes: models.reduce((a, m) => a + m.bytes, 0), models: models.length, budget };
        },
    };
}
