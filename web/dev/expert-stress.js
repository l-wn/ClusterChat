// Expert-offload stress load, in the page: the real disk tier (OpfsExpertReader
// + ExpertStore in mode 'disk', sized by expertHostPlan exactly as the engine
// sizes it) under a Qwen3-30B-A3B-shaped load, minus the kernels — per layer
// a cut's prepare() + plan() + copies + one GPU round trip, as stage.js #cut
// does. What it measures is the store's own cost: ms per token, disk reads,
// and (driven from tools/expert-stress.mjs on Linux) memory, process by
// process. Any browser can run it from web/dev/expert-stress.html; the OS
// file cache shows up there as cold vs repeated read speed.
//
// Routing is synthetic (ASSUMED, not measured): a fixed popularity ranking per
// layer with Zipf(zipf) weights, and each pick repeating one of the previous
// token's experts with probability `loc`.

import { OpfsExpertReader, expertFileName } from '../model/expert-disk.js';
import { makeExpertStore, expertHostPlan, defaultExpertRam } from '../model/experts.js';

const DIR = ['clusterchat-stress'];

// A record of `rec` bytes as three f32 slices (gate, up, down), the shape
// recordGeom wants.
function descFor(layer, nExp, rec) {
    const part = Math.floor(rec / 3 / 256) * 256;
    const slices = ['gate', 'up', 'down'].map((name, i) =>
        ({ name, shape: [part / 4, 1], dtype: 'f32', offset: i * part, size: part }));
    return { file: expertFileName(layer), experts: nExp, record_bytes: rec, size: nExp * rec, slices };
}

export function makeStress() {
    const S = {
        s: { phase: 'idle', tokens: 0, log: [] },
        stop: false,

        // Write `layers` expert files of nExp records each into OPFS (skipped
        // when already the right size). Returns the bytes written.
        async setup({ layers, nExp, rec, onProgress = () => {} }) {
            let d = await navigator.storage.getDirectory();
            for (const p of DIR) d = await d.getDirectoryHandle(p, { create: true });
            const size = nExp * rec, CH = 64 * 2 ** 20, chunk = new Uint32Array(CH / 4);
            let wrote = 0;
            for (let l = 0; l < layers; l++) {
                const fh = await d.getFileHandle(expertFileName(l), { create: true });
                if ((await fh.getFile()).size === size) continue;
                const w = await fh.createWritable();
                for (let at = 0; at < size; at += CH) {
                    const n = Math.min(CH, size - at), seed = (l * 7919 + at / CH) | 0;
                    for (let i = 0; i < n / 4; i++) chunk[i] = (i * 2654435761 + seed) >>> 0;
                    await w.write(new Uint8Array(chunk.buffer, 0, n));
                }
                await w.close();
                wrote += size;
                onProgress(l + 1, layers);
            }
            return wrote;
        },

        async open({ layers, nExp, rec, K = 8, P = 8, rows = 32, zipf = 0.8, loc = 0.25, seed = 1,
                     workers = 4, ramBytes = null }) {
            Object.assign(S, { layers, nExp, rec, K, zipf, loc });
            const a = await navigator.gpu.requestAdapter();
            S.dev = await a.requestDevice({ requiredLimits: {
                maxBufferSize: a.limits.maxBufferSize,
                maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize } });
            const descs = new Map();
            for (let l = 0; l < layers; l++) descs.set(l, descFor(l, nExp, rec));
            S.reader = await OpfsExpertReader.open(descs, { dir: DIR, workers });
            const pledge = ramBytes ?? defaultExpertRam(navigator.deviceMemory);
            S.plan = expertHostPlan({ recBytes: rec, K, ramBytes: pledge, explicit: ramBytes != null });
            const per = 3 * descs.get(0).slices[0].size;
            S.store = makeExpertStore(S.dev, { moe: { nExp, K } }, {
                layers: [...descs.keys()], descs, mode: 'disk', rows,
                vramBytes: P * layers * per + rows * K * 4,
                disk: { reader: S.reader, t1Bytes: S.plan.t1Bytes, ringSlots: S.plan.ringSlots,
                        inflightBytes: S.plan.inflightBytes } }).build({ K });
            await S.store.checkAlloc();
            for (let l = 0; l < layers; l++) S.store.attach(l);
            let r = seed >>> 0;
            S.rng = () => ((r = (Math.imul(r, 1664525) + 1013904223) >>> 0) / 2 ** 32);
            S.rank = Array.from({ length: layers }, () => {
                const p = [...Array(nExp).keys()];
                for (let i = nExp - 1; i > 0; i--) { const j = Math.floor(S.rng() * (i + 1)); [p[i], p[j]] = [p[j], p[i]]; }
                return p;
            });
            const w = Array.from({ length: nExp }, (_, i) => 1 / (i + 1) ** zipf);
            const tot = w.reduce((x, y) => x + y);
            let acc = 0;
            S.cdf = w.map((x) => (acc += x) / tot);
            S.prev = Array.from({ length: layers }, () => []);
            return { adapter: a.info?.vendor, P: S.store.P, shared: S.store.shared,
                     plan: S.plan, hostBytes: S.store.hostBytes() };
        },

        // K distinct experts for one token at layer l.
        route(l) {
            const set = new Set(), prev = S.prev[l];
            while (set.size < S.K) {
                if (prev.length && S.rng() < S.loc) { set.add(prev[Math.floor(S.rng() * prev.length)]); continue; }
                const u = S.rng();
                let i = 0;
                while (S.cdf[i] < u) i++;
                set.add(S.rank[l][i]);
            }
            return (S.prev[l] = [...set]);
        },

        // One pass of T rows through every layer, the way #cut runs it.
        async pass(T) {
            const { dev, store, K } = S;
            let reads = 0, waitMs = 0;
            for (let l = 0; l < S.layers; l++) {
                const sel = new Uint32Array(T * K);
                for (let t = 0; t < T; t++) sel.set(S.route(l), t * K);
                const c0 = store.counts.diskReads, w0 = store.counts.diskWaitMs;
                await store.prepare(l, sel, T, K);
                const enc = dev.createCommandEncoder();
                const r = store.plan(enc, l, sel, T, K);
                if (r.remap) dev.queue.writeBuffer(store.selSlots, 0, r.remap);
                dev.queue.submit([enc.finish()]);
                await dev.queue.onSubmittedWorkDone();       // the next cut's readback
                reads += store.counts.diskReads - c0;
                waitMs += store.counts.diskWaitMs - w0;
            }
            return { reads, waitMs };
        },

        async decode(n, phase) {
            S.s.phase = phase;
            for (let i = 0; i < n && !S.stop; i++) {
                const t0 = performance.now();
                const { reads, waitMs } = await S.pass(1);
                S.s.tokens++;
                S.s.log.push({ at: Date.now(), phase, kind: 'tok', ms: performance.now() - t0,
                               misses: reads, readMs: waitMs });
            }
        },

        async prefill(n, rows, phase) {
            S.s.phase = phase;
            for (let i = 0; i < n && !S.stop; i++) {
                const t0 = performance.now();
                const { reads, waitMs } = await S.pass(rows);
                S.s.log.push({ at: Date.now(), phase, kind: 'prompt', ms: performance.now() - t0,
                               misses: reads, readMs: waitMs });
            }
        },

        close() {
            S.store?.destroy();
            S.reader?.close();
        },
    };
    return S;
}
