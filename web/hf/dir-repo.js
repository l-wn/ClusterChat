// A directory on disk holding a checkpoint, as a transport (see repo.js for
// the hub's). Node only: the tools use it, and the signaling server for a
// checkpoint that sits beside it. `node:fs` is imported on first use, so the
// module still evaluates in a browser.

let fs = null, path = null;
async function node() {
    fs ??= await import('node:fs');
    path ??= await import('node:path');
}

export function dirRepo(dir, id = dir) {
    const handles = new Map();
    const read = async (file) => {
        await node();
        try {
            return fs.readFileSync(path.join(dir, file), 'utf8');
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
            await node();
            let fh = handles.get(file);
            if (!fh) {
                try {
                    fh = await fs.promises.open(path.join(dir, file), 'r');
                } catch (e) {
                    if (e.code === 'ENOENT') e.status = 404;
                    throw e;
                }
                handles.set(file, fh);
            }
            const buf = Buffer.allocUnsafe(to - from + 1);
            const { bytesRead } = await fh.read(buf, 0, buf.length, from);
            return new Uint8Array(buf.buffer, buf.byteOffset, bytesRead);
        },
        async close() { for (const fh of handles.values()) await fh.close(); handles.clear(); },
    };
}
