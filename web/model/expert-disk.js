// The expert store's disk tier: a MoE layer's expert records in OPFS, read on
// demand by a pool of workers holding synchronous access handles.
//
// The records in `block_NN.experts.bin` are already in the engine's layout
// (convert_hf.py packs each expert's slices into one 4 KiB-aligned record), so
// the ingest is a straight ranged copy — one OPFS file per layer under a
// content-keyed directory, expert `e` at `e * record_bytes`, nothing converted
// on any path. A miss is one read of one contiguous range.
//
// Lessons kept in this OPFS store:
//   - one record read beats three slice reads (the record layout exists for
//     this);
//   - OPFS sync-handle reads scale with workers (~6 GB/s at 8), so a lone
//     miss is striped across idle workers and a cut's misses are batched into
//     one message per worker;
//   - never gate an ingest on navigator.storage.estimate(): Chrome reports a
//     fresh origin's quota as about usage + 10 GB and grows it as the origin
//     writes — a precheck refuses copies that would fit. Warn, don't refuse.
//   - resumability is data-first: a checkpoint flushes the file, then saves
//     the manifest that says so; a restart truncates back to the manifest's
//     cursor and goes on.
//
// Browser-safe and Node-checkable: OPFS and Worker are touched only inside
// functions a tab calls. The same file is the worker script
// (new Worker(import.meta.url, { type: 'module' })).

import { loadFileInto } from './loader.js';

export const EXPERT_DISK_VERSION = 1;
export const EXPERT_DISK_DIR = 'clusterchat-experts';

export const expertFileName = (layer) => `L${String(layer).padStart(3, '0')}.bin`;

// A stable key for one checkpoint's expert copy: another model, quant or
// layout keys another directory, never a stale copy. Hashes the manifest's
// identity and every experts descriptor's geometry.
export function expertKey(manifest) {
    let h = 0x811c9dc5;
    const mix = (s) => {
        for (let i = 0; i < s.length; i++) {
            h ^= s.charCodeAt(i);
            h = Math.imul(h, 0x01000193) >>> 0;
        }
    };
    mix(`${manifest.model ?? ''}:${manifest.dtype ?? ''}:${manifest.n_layer ?? 0}`);
    for (const [name, desc] of Object.entries(manifest.experts ?? {})) {
        mix(`|${name}:${desc.file}:${desc.size}:${desc.record_bytes}:${desc.experts}`);
    }
    return h.toString(16).padStart(8, '0');
}

// How one record read is split across workers: `min(floor(W/nReqs),
// floor(recBytes/stripeBytes))` stripes, 4 KiB-aligned, so a lone miss uses
// the idle workers and a busy cut stays one read per record. Pure, for the
// Node test.
export function stripeSplit(recBytes, nReqs, workers, stripeBytes) {
    const k = Math.max(1, Math.floor(workers / Math.max(1, nReqs)));
    const n = Math.max(1, Math.min(k, Math.floor(recBytes / Math.max(1, stripeBytes))));
    const step = Math.ceil(recBytes / n / 4096) * 4096;
    const out = [];
    for (let at = 0; at < recBytes; at += step) out.push([at, Math.min(step, recBytes - at)]);
    return out;
}

// --- The worker ---
//
// Each worker holds sync access handles: read-only ones (several workers may
// share one file where the browser supports read-only handles) and exclusive
// read-write ones (the ingest's single writer). Messages are handled one at a
// time; every reply is { id, ok } plus the op's payload, errors as
// { id, ok: false, error }.

const IS_WORKER = typeof WorkerGlobalScope !== 'undefined'
    && typeof self !== 'undefined' && self instanceof WorkerGlobalScope;

if (IS_WORKER) {
    const rh = new Map(), wh = new Map();
    let queue = Promise.resolve();

    const dirOf = async (path, create = false) => {
        let d = await navigator.storage.getDirectory();
        for (const p of path) d = await d.getDirectoryHandle(p, { create });
        return d;
    };

    const handle = async (m) => {
        switch (m.op) {
        case 'ropen': {
            const d = await dirOf(m.dir);
            const sizes = [];
            for (const name of m.names) {
                const fh = await d.getFileHandle(name);
                const h = await fh.createSyncAccessHandle(
                    m.mode === 'read-only' ? { mode: 'read-only' } : undefined);
                rh.set(name, h);
                sizes.push(h.getSize());
            }
            return { reply: { sizes } };
        }
        case 'rclose': {
            for (const name of m.names) { rh.get(name)?.close(); rh.delete(name); }
            return {};
        }
        case 'read': {
            const bufs = m.reqs.map(([name, at, len]) => {
                const h = rh.get(name);
                if (!h) throw new Error(`${name}: not open`);
                const b = new Uint8Array(len);
                const n = h.read(b, { at });
                if (n !== len) throw new Error(`${name}: short read ${n}/${len} at ${at}`);
                return b.buffer;
            });
            return { reply: { bufs }, transfer: bufs };
        }
        case 'wopen': {
            const d = await dirOf(m.dir, true);
            const fh = await d.getFileHandle(m.name, { create: true });
            const h = await fh.createSyncAccessHandle();
            // Back to the last checkpoint: bytes past it were never recorded
            // in the manifest, so they may be torn.
            if (h.getSize() > m.keep) h.truncate(m.keep);
            wh.set(m.name, h);
            return {};
        }
        case 'write': {
            const h = wh.get(m.name);
            const b = new Uint8Array(m.buf);
            const n = h.write(b, { at: m.at });
            if (n !== b.byteLength) throw new Error(`${m.name}: short write ${n}/${b.byteLength}`);
            return {};
        }
        case 'flush':
            wh.get(m.name)?.flush();
            return {};
        case 'wclose': {
            const h = wh.get(m.name);
            h?.flush(); h?.close();
            wh.delete(m.name);
            return {};
        }
        case 'close':
            for (const h of rh.values()) h.close();
            for (const h of wh.values()) { h.flush(); h.close(); }
            rh.clear(); wh.clear();
            return {};
        default:
            throw new Error(`unknown op ${m.op}`);
        }
    };

    self.onmessage = (ev) => {
        queue = queue.then(async () => {
            try {
                const { reply, transfer } = (await handle(ev.data)) ?? {};
                self.postMessage({ id: ev.data.id, ok: true, ...(reply ?? {}) }, transfer ?? []);
            } catch (err) {
                self.postMessage({ id: ev.data.id, ok: false,
                                   error: String(err?.message ?? err), name: err?.name });
            }
        });
    };
}

// N workers of this module, with per-worker in-flight counters (the striping's
// load signal) and sequence-keyed replies.
class WorkerRpc {
    constructor(n, url) {
        this.wait = new Map();
        this.seq = 1;
        this.busy = new Array(n).fill(0);
        this.workers = Array.from({ length: n }, () => {
            const w = new Worker(url, { type: 'module' });
            w.onmessage = (ev) => {
                const p = this.wait.get(ev.data.id);
                if (!p) return;
                this.wait.delete(ev.data.id);
                if (ev.data.ok) p.resolve(ev.data);
                else p.reject(Object.assign(new Error(ev.data.error), { name: ev.data.name }));
            };
            // A worker that fails to load (its module threw, the environment
            // cannot spawn it) never answers; without this, every pending
            // call — and the serve that awaits it — would hang silently.
            w.onerror = (ev) => this._dead(`expert reader worker failed: `
                + `${ev.message ?? 'script error'}`);
            w.onmessageerror = () => this._dead('expert reader worker: undecodable message');
            return w;
        });
    }

    _dead(why) {
        this.failed = new Error(why);
        for (const p of this.wait.values()) p.reject(this.failed);
        this.wait.clear();
    }

    call(w, msg, transfer = [], weight = 1) {
        if (this.failed) return Promise.reject(this.failed);
        const id = this.seq++;
        this.busy[w] += weight;
        return new Promise((resolve, reject) => {
            this.wait.set(id, { resolve, reject });
            this.workers[w].postMessage({ ...msg, id }, transfer);
        }).finally(() => { this.busy[w] -= weight; });
    }

    close() {
        for (const w of this.workers) w.terminate();
        for (const p of this.wait.values()) p.reject(new Error('reader closed'));
        this.wait.clear();
    }
}

// --- The reader ---

export class OpfsExpertReader {
    // `layers` maps a layer index to its manifest experts descriptor. Layers
    // may be added after open() with openLayer(), as the ingest finishes them.
    static async open(layers, { dir, workers = 4, stripeBytes = 256 * 1024,
                                url = import.meta.url } = {}) {
        const r = new OpfsExpertReader();
        r.dir = dir;
        r.stripeBytes = stripeBytes;
        r.rpc = new WorkerRpc(workers, url);
        r.mode = 'auto';                  // 'shared' | 'owned' after first open
        r.layers = new Map();             // layer -> { name, recBytes, nExp }
        r.owner = new Map();              // name -> worker (mode 'owned')
        r.opened = 0;
        r.inflight = new Map();           // layer*2^20+e -> Promise
        r.pending = [];
        r.stats = { reads: 0, bytes: 0, batches: 0 };
        for (const [layer, desc] of layers ?? []) await r.openLayer(layer, desc);
        return r;
    }

    get workers() {
        return this.rpc.busy.length;
    }

    // Open one layer's file on the workers: every worker holds a read-only
    // handle where the browser allows shared read-only sync handles; a browser
    // that locks the file at the second open falls back to one owner per file.
    // `name` may differ from the layer key when the caller keys layers
    // differently from the ingest (a Runner's local layer index vs the
    // block's global one).
    async openLayer(layer, desc, name = expertFileName(layer)) {
        const W = this.workers;
        if (this.mode !== 'owned') {
            try {
                await Promise.all(this.rpc.workers.map((_, w) =>
                    this.rpc.call(w, { op: 'ropen', dir: this.dir, names: [name], mode: 'read-only' })));
                this.mode = 'shared';
            } catch (err) {
                if (!/NoModificationAllowed|InvalidState|TypeError/.test(err?.name ?? ''))
                    throw err;
                // Drop whatever opened, then owned mode for every file.
                await Promise.allSettled(this.rpc.workers.map((_, w) =>
                    this.rpc.call(w, { op: 'rclose', names: [name] })));
                this.mode = 'owned';
            }
        }
        if (this.mode === 'owned') {
            const w = this.opened % W;
            await this.rpc.call(w, { op: 'ropen', dir: this.dir, names: [name] });
            this.owner.set(name, w);
        }
        this.opened++;
        this.layers.set(layer, { name, recBytes: desc.record_bytes, nExp: desc.experts });
    }

    expertBytes(layer) {
        return this.layers.get(layer).recBytes;
    }

    // One whole record. Reads of one cut batch in a microtask (the store's
    // prepare() issues them in one Promise.all), deduped per expert.
    read(layer, e) {
        const L = this.layers.get(layer);
        if (!L) return Promise.reject(new Error(`layer ${layer}: not ingested`));
        const key = layer * 2 ** 20 + e;
        const got = this.inflight.get(key);
        if (got) return got;
        const p = new Promise((resolve, reject) => {
            this.pending.push({ L, e, resolve, reject });
            if (this.pending.length === 1) queueMicrotask(() => this._flush());
        }).finally(() => this.inflight.delete(key));
        this.inflight.set(key, p);
        return p;
    }

    _flush() {
        const reqs = this.pending.splice(0);
        if (!reqs.length) return;
        this.stats.batches++;
        const W = this.workers, per = Array.from({ length: W }, () => []);
        const load = this.rpc.busy.slice();
        for (const r of reqs) {
            const stripes = this.mode === 'shared'
                ? stripeSplit(r.L.recBytes, reqs.length, W, this.stripeBytes)
                : [[0, r.L.recBytes]];
            r.left = stripes.length;
            r.buf = stripes.length > 1 ? new Uint8Array(r.L.recBytes) : null;
            for (const [off, len] of stripes) {
                let w;
                if (this.mode === 'shared') {
                    w = 0;
                    for (let i = 1; i < W; i++) if (load[i] < load[w]) w = i;
                } else {
                    w = this.owner.get(r.L.name) ?? 0;
                }
                load[w]++;
                per[w].push([r, off, len]);
            }
            this.stats.reads++;
            this.stats.bytes += r.L.recBytes;
        }
        per.forEach((jobs, w) => {
            if (!jobs.length) return;
            this.rpc.call(w, { op: 'read',
                reqs: jobs.map(([r, off, len]) => [r.L.name, r.e * r.L.recBytes + off, len]) },
                [], jobs.length)
                .then((res) => jobs.forEach(([r, off], i) => {
                    const b = new Uint8Array(res.bufs[i]);
                    if (r.buf) r.buf.set(b, off);
                    if (--r.left) return;
                    r.resolve(r.buf ?? b);
                }), (err) => jobs.forEach(([r]) => r.reject(err)));
        });
    }

    close() {
        this.rpc.close();
    }
}

// --- The ingest ---

// The copy's own manifest, in the content-keyed directory next to the layer
// files: { version, key, layers: { [layer]: { done } } }. Written by the main
// thread (createWritable is atomic on close — right for a small manifest,
// wrong for the big files, which go through a worker's sync handle).
async function opfsDir(path, create = true) {
    let d = await navigator.storage.getDirectory();
    for (const p of path) d = await d.getDirectoryHandle(p, { create });
    return d;
}

export async function readIngestManifest(dir) {
    try {
        const d = await opfsDir(dir, false);
        const f = await (await d.getFileHandle('manifest.json')).getFile();
        return JSON.parse(await f.text());
    } catch {
        return null;
    }
}

async function saveIngestManifest(dir, m) {
    const d = await opfsDir(dir);
    const w = await (await d.getFileHandle('manifest.json', { create: true })).createWritable();
    await w.write(JSON.stringify(m));
    await w.close();
}

// The OPFS store the ingest writes through: one worker with exclusive
// read-write handles.
export function opfsIngestStore(dir, url = import.meta.url) {
    const rpc = new WorkerRpc(1, url);
    return {
        manifest: () => readIngestManifest(dir),
        saveManifest: (m) => saveIngestManifest(dir, m),
        open: (name, keep) => rpc.call(0, { op: 'wopen', dir, name, keep }),
        write: (name, at, bytes) => {
            // The chunk's buffer is transferred, so copy out of a view that
            // shares one (loadFileInto's 200-status slice).
            const buf = bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
                ? bytes.buffer : bytes.slice().buffer;
            return rpc.call(0, { op: 'write', name, at, buf }, [buf]);
        },
        flush: (name) => rpc.call(0, { op: 'flush', name }),
        close: (name) => rpc.call(0, { op: 'wclose', name }),
        done: () => rpc.close(),
    };
}

// Copy every offloaded layer's experts file into OPFS, resumably. `layers`
// maps layer index -> manifest experts descriptor. `source(file, from, size,
// sink)` streams the file's bytes (defaults to ranged fetches from baseUrl);
// `store` is the write side (defaults to OPFS) — both injectable, so the Node
// test drives the checkpoint logic without a browser.
//
// Returns { key, wroteBytes, skippedBytes }. Safe to call again after a crash
// or tab close: finished layers are skipped, a part-done layer resumes at its
// last checkpoint.
export async function ingestExperts({ baseUrl, manifest, layers,
                                      dir = null, url = import.meta.url,
                                      source = null, store = null,
                                      checkpointBytes = 256 * 2 ** 20,
                                      onProgress = null, signal = null } = {}) {
    const key = expertKey(manifest);
    dir ??= [EXPERT_DISK_DIR, key];
    const own = !store;
    store ??= opfsIngestStore(dir, url);
    source ??= (file, from, size, sink) =>
        loadFileInto(baseUrl, file, sink, { bytes: size, from, keep: false });

    let m = await store.manifest();
    if (m?.version !== EXPERT_DISK_VERSION || m?.key !== key) {
        m = { version: EXPERT_DISK_VERSION, key, layers: {} };
    }

    let wrote = 0, skipped = 0;
    const total = [...layers.values()].reduce((n, d) => n + d.size, 0);
    try {
        for (const [layer, desc] of layers) {
            const name = expertFileName(layer);
            const ent = m.layers[layer] ??= { done: 0 };
            if (ent.done >= desc.size) { skipped += desc.size; continue; }
            await store.open(name, ent.done);
            let since = 0, cursor = ent.done;
            await source(desc.file, ent.done, desc.size, async (at, bytes) => {
                if (signal?.aborted) throw new Error('ingest aborted');
                // Counted before the write: the OPFS store transfers the
                // chunk's buffer to its worker, detaching it.
                const n = bytes.byteLength;
                await store.write(name, at, bytes);
                cursor = at + n;
                wrote += n;
                since += n;
                if (since >= checkpointBytes) {
                    // Data first, then the manifest that says so.
                    await store.flush(name);
                    const was = ent.done;
                    ent.done = cursor;
                    try { await store.saveManifest(m); }
                    catch (err) { ent.done = was; throw err; }
                    since = 0;
                }
                onProgress?.({ layer, done: skipped + wrote, total });
            });
            await store.flush(name);
            ent.done = desc.size;
            await store.saveManifest(m);
            await store.close(name);
        }
    } finally {
        if (own) store.done?.();
    }
    return { key, wroteBytes: wrote, skippedBytes: skipped };
}

// Best-effort durability: ask the browser not to evict the origin's storage.
// Never gates anything (see the header).
export async function persistStorage() {
    try { return await navigator.storage.persist(); } catch { return false; }
}

// Delete one checkpoint's expert copy.
export async function removeExperts(key) {
    try {
        const root = await opfsDir([EXPERT_DISK_DIR], false);
        await root.removeEntry(key, { recursive: true });
        return true;
    } catch {
        return false;
    }
}
