// A directory on disk holding a checkpoint, as a transport (see repo.js for
// the hub's). Node only: the tools use it, and the signaling server for a
// checkpoint that sits beside it. `node:fs` is imported on first use, so the
// module still evaluates in a browser.

import { assertSafeRepoPath } from './safetensors.js';

let fs = null, path = null;
async function node() {
    fs ??= await import('node:fs');
    path ??= await import('node:path');
}

export function dirRepo(dir, id = dir) {
    const handles = new Map();       // file → Promise<FileHandle>
    let epoch = 0;
    const resolveSafe = async (file) => {
        assertSafeRepoPath(file);
        await node();
        const rootDir = path.resolve(dir);
        const target = path.resolve(rootDir, file);
        const rel = path.relative(rootDir, target);
        if (!rel || rel === '..' || rel.startsWith(`..${path.sep}`) || path.isAbsolute(rel)) {
            throw Object.assign(new Error(`path escapes checkpoint directory: ${file}`), { permanent: true });
        }
        const segs = file.split('/');
        if (segs.length > 1) {
            let rootReal;
            try { rootReal = fs.realpathSync(rootDir); } catch (e) { if (e.code === 'ENOENT') return target; throw e; }
            let cur = rootDir;
            for (let i = 0; i < segs.length - 1; i++) {
                cur = path.join(cur, segs[i]);
                let curReal;
                try { curReal = fs.realpathSync(cur); } catch (e) { if (e.code === 'ENOENT') break; throw e; }
                const curRel = path.relative(rootReal, curReal);
                if (curRel === '..' || curRel.startsWith(`..${path.sep}`) || path.isAbsolute(curRel)) {
                    throw Object.assign(new Error(`path escapes checkpoint directory: ${file}`), { permanent: true });
                }
            }
        }
        return target;
    };
    const read = async (file) => {
        const target = await resolveSafe(file);
        try {
            return fs.readFileSync(target, 'utf8');
        } catch (e) {
            if (e.code === 'ENOENT') return null;
            throw e;
        }
    };
    return {
        id, revision: 'local', dir,
        async json(file) { const t = await read(file); return t === null ? null : JSON.parse(t); },
        text: read,
        async range(file, from, to) {
            const target = await resolveSafe(file);
            const gen = epoch;
            let pending = handles.get(file);
            if (!pending) {
                const opening = fs.promises.open(target, 'r').then((fh) => {
                    if (epoch !== gen) {
                        fh.close().catch(() => {});
                        throw new Error('checkpoint directory repository was closed during open');
                    }
                    return fh;
                }, (e) => {
                    if (handles.get(file) === opening) handles.delete(file);
                    if (e.code === 'ENOENT') e.status = 404;
                    throw e;
                });
                handles.set(file, opening);
                pending = opening;
            }
            const fh = await pending;
            const buf = Buffer.allocUnsafe(to - from + 1);
            const { bytesRead } = await fh.read(buf, 0, buf.length, from);
            return new Uint8Array(buf.buffer, buf.byteOffset, bytesRead);
        },
        async close() {
            epoch++;
            const pending = [...handles.values()];
            handles.clear();
            await Promise.all(pending.map(async (p) => {
                let fh;
                try { fh = await p; } catch { return; }
                await fh.close().catch(() => {});
            }));
        },
    };
}
