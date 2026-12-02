// Node fs-backed expert disk tier: the CLI counterpart of web/model/expert-disk.js's
// OPFS store and worker reader. Stores content-keyed layer files under
// $XDG_CACHE_HOME/clusterchat/experts/<key>/ and reads expert records on demand
// with positional fs reads.

import { mkdir, open, readFile, rename, stat, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { DIR as CACHE_DIR } from './cache.js';
import { expertFileName } from '../web/model/expert-disk.js';

async function writeAll(fh, bytes, at) {
    let off = 0;
    while (off < bytes.byteLength) {
        const { bytesWritten } = await fh.write(bytes, off, bytes.byteLength - off, at + off);
        if (bytesWritten <= 0) throw new Error(`short write at ${at + off} (${off}/${bytes.byteLength})`);
        off += bytesWritten;
    }
}

async function readExact(fh, len, at, label) {
    const buf = new Uint8Array(len);
    let off = 0;
    while (off < len) {
        const { bytesRead } = await fh.read(buf, off, len - off, at + off);
        if (bytesRead <= 0) throw new Error(`${label}: short read ${off}/${len} at ${at}`);
        off += bytesRead;
    }
    return buf;
}

// Create a disk backend for Engine({ expertDisk }):
//   ingestStore(key) -> injectable store for web/model/expert-disk.js ingestExperts()
//   openReader(key)  -> reader matching OpfsExpertReader's openLayer/read/expertBytes/close API
export function fsExpertDisk(baseDir = join(CACHE_DIR, 'experts')) {
    return {
        ingestStore(key) {
            const dir = join(baseDir, key);
            const handles = new Map();
            let seq = 0;

            return {
                async manifest() {
                    try {
                        return JSON.parse(await readFile(join(dir, 'manifest.json'), 'utf8'));
                    } catch (err) {
                        if (err?.code === 'ENOENT' || err instanceof SyntaxError) return null;
                        throw err;
                    }
                },
                async saveManifest(m) {
                    await mkdir(dir, { recursive: true });
                    const tmp = join(dir, `manifest.json.${process.pid}.${++seq}.tmp`);
                    await writeFile(tmp, JSON.stringify(m));
                    await rename(tmp, join(dir, 'manifest.json'));
                },
                async size(name) {
                    try {
                        return (await stat(join(dir, name))).size;
                    } catch (err) {
                        if (err?.code === 'ENOENT') return -1;
                        throw err;
                    }
                },
                async open(name, keep) {
                    const prev = handles.get(name);
                    if (prev) {
                        handles.delete(name);
                        try { await prev.datasync(); } finally { await prev.close(); }
                    }
                    await mkdir(dir, { recursive: true });
                    const file = join(dir, name);
                    let fh;
                    try {
                        fh = await open(file, 'r+');
                    } catch (err) {
                        if (err?.code !== 'ENOENT') throw err;
                        fh = await open(file, 'w+');
                    }
                    try {
                        const { size } = await fh.stat();
                        let actualKeep = keep;
                        if (size > keep) {
                            await fh.truncate(keep);
                        } else if (size < keep) {
                            if (size > 0) await fh.truncate(0);
                            actualKeep = 0;
                        }
                        handles.set(name, fh);
                        return { keep: actualKeep };
                    } catch (err) {
                        await fh.close().catch(() => {});
                        throw err;
                    }
                },
                async write(name, at, bytes) {
                    const fh = handles.get(name);
                    if (!fh) throw new Error(`${name}: not open`);
                    await writeAll(fh, bytes, at);
                },
                async flush(name) {
                    await handles.get(name)?.datasync();
                },
                async close(name) {
                    const fh = handles.get(name);
                    if (!fh) return;
                    handles.delete(name);
                    try {
                        await fh.datasync();
                    } finally {
                        await fh.close();
                    }
                },
                async done() {
                    const openHandles = [...handles.values()];
                    handles.clear();
                    await Promise.allSettled(openHandles.map((fh) => fh.close()));
                },
            };
        },

        async openReader(key) {
            const dir = join(baseDir, key);
            const layers = new Map();
            const inflight = new Map();
            const stats = { reads: 0, bytes: 0, batches: 0 };
            let closed = false;

            return {
                stats,
                async openLayer(layer, desc, name = expertFileName(layer)) {
                    if (closed) throw new Error('reader closed');
                    const prev = layers.get(layer);
                    if (prev) {
                        layers.delete(layer);
                        await prev.fh.close().catch(() => {});
                    }
                    const fh = await open(join(dir, name), 'r');
                    if (closed) {
                        await fh.close().catch(() => {});
                        throw new Error('reader closed');
                    }
                    layers.set(layer, { name, fh, recBytes: desc.record_bytes, nExp: desc.experts });
                },
                expertBytes(layer) {
                    return layers.get(layer).recBytes;
                },
                read(layer, e) {
                    if (closed) return Promise.reject(new Error('reader closed'));
                    const L = layers.get(layer);
                    if (!L) return Promise.reject(new Error(`layer ${layer}: not ingested`));
                    if (!Number.isInteger(e) || e < 0 || e >= L.nExp) {
                        return Promise.reject(new Error(`layer ${layer}: expert ${e} out of range (0..${L.nExp - 1})`));
                    }
                    const k = `${layer}:${e}`;
                    const existing = inflight.get(k);
                    if (existing) return existing;
                    const p = readExact(L.fh, L.recBytes, e * L.recBytes, L.name).then((buf) => {
                        stats.reads++;
                        stats.bytes += L.recBytes;
                        stats.batches++;
                        return buf;
                    }).finally(() => inflight.delete(k));
                    inflight.set(k, p);
                    return p;
                },
                close() {
                    if (closed) return;
                    closed = true;
                    const openLayers = [...layers.values()];
                    layers.clear();
                    inflight.clear();
                    for (const L of openLayers) L.fh.close().catch(() => {});
                },
            };
        },
    };
}
