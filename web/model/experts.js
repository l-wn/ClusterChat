// The expert store: where a MoE layer's routed experts live when they do not
// fit in VRAM, and how a pass gets the ones it routed to.
//
// A MoE block's resident tensors (attention, norms, router, shared expert)
// load like any block. Its routed expert tables — the bulk of the weights, and
// the part only a few of which any token uses — are held here instead, in up
// to three tiers:
//
//   pool    a VRAM slot pool per offloaded layer: P experts' slices
//           (gate/up/down × data, plus scales for q8), filled on demand,
//           per-layer LRU.
//   parked  (mode 'ram') every expert record of the layer in host-visible
//           MAP_WRITE|COPY_SRC buffers, written once at load and unmapped for
//           good. On a discrete GPU these live in the upload heap — system
//           RAM — and the copy engine pulls a slot out at PCIe speed, with no
//           CPU work per byte. The only VRAM cost is the pool.
//   disk    (mode 'disk') experts are never parked; a miss is read from OPFS
//           (expert-disk.js) and lands in a slot through a staging ring (a
//           mapped-buffer round) or queue.writeBuffer. A T1 RAM cache in
//           front keeps the recent set (segmented LRU, admit-on-second-miss).
//
// A pass too wide for the pool — a prefill chunk routes most of a layer —
// goes through the region instead: one transient whole-layer table set shared
// by every offloaded layer, filled with the pass's distinct experts at their
// own ids, so the kernels run on it with the original selection, unmapped.
//
// When VRAM cannot hold pools and a region apart (Flash-Next: 512 experts put
// 2.7 GB of region over ~4 GB of resident weights on a 6 GB card), build()
// takes the 'shared' layout instead: the pools and the region become the SAME
// buffers — one table set of P * nLayers slots, layer k's pool at slots
// [k*P, (k+1)*P), the region reading the same set at expert ids 0..nExp-1.
// Feasible when P * nLayers >= nExp (the slices are already one shape — the
// constructor enforces it). The aliasing is kept coherent both ways: a region
// fill clears the overwritten layers' slot maps (_regionWrites), and a pool
// fill landing below nExp invalidates region.layer. Addresses change;
// ordering does not — the rules below carry over untouched.
//
// The kernels never change: a slot holds one expert's bytes in the engine's
// layout, and the pass dispatches moe_gus/moe_dnc on the pool buffers with a
// per-row remap of expert ids to slot ids. Resident serving is the degenerate
// case — P = nExp, the remap is the identity — so an offloaded peer computes
// the resident peer's bits (the whole point).
//
// The WebGPU ordering rules below are load-bearing and carried here
// explicitly:
//   - queue.writeBuffer and copyBufferToBuffer land in submission order, so a
//     slot must be filled before the pass that reads it is submitted, and a
//     writeBuffer issued mid-encoder lands before that encoder runs;
//   - a buffer mapped for writing may not be referenced by submitted commands,
//     so parked buffers unmap before the first copy, T1 evicts (remaps) only
//     in flush() once everything encoded so far is submitted, and the ring
//     recycles its sealed slots on the same contract;
//   - plan() never evicts a pool slot the step it plans still reads (the
//     stamp discipline below).

import { makeStorage, makeQ8Storage, makeUpload, q8Of } from './kernels.js';
import { makeMxfp4Storage, mxfp4Of } from './kernels-dsv41.js';

const scalesOf = (buf) => (q8Of(buf) ?? mxfp4Of(buf))?.scales ?? null;

// The three parts of one expert, in the order convert_hf.py writes their
// slices into a record.
const PARTS = ['gate', 'up', 'down'];

// What one byte of a host-visible upload buffer (MAP_WRITE|COPY_SRC: the
// parked tier, T1, the staging ring) really costs in system RAM. Chrome keeps
// the renderer's shared-memory mapping, a GPU-process copy and the driver's
// own allocation: measured 2.25x on Linux + NVIDIA (2026-11, 1 GiB of slots
// written, unmapped and used as copy sources; MemAvailable delta). Other
// browsers and OSes are unmeasured, so this rounds up. Every RAM pledge is
// charged at this rate; nothing in a page can see memory pressure coming
// (no browser exposes it), so the pledge is the only guard there is.
//
// That is the browser's figure. The command line runs Dawn in its own process
// (cli/gpu.js), with no renderer and no GPU process to copy into, so it sets
// its own measured cost with setUploadCost() before anything is sized. A live
// binding: every reader sees the value in force.
export let UPLOAD_COST = 2.5;
export function setUploadCost(cost) {
    if (!(cost >= 1)) throw new Error(`upload cost ${cost}: at least 1 real byte per byte`);
    UPLOAD_COST = cost;
}

// A disk read lives twice before it lands: the worker's transferred buffer in
// the page, and Chrome's writeBuffer staging in the GPU process.
export const READ_COST = 2;

// One layer's record geometry, from the manifest's experts descriptor
// (loader.js expertsDesc): where each part's data and scales sit inside the
// 4 KiB-aligned record, and what one expert costs on the GPU. All offsets and
// sizes are multiples of 4, so every slice is a legal copyBufferToBuffer
// source range.
export function recordGeom(desc) {
    const slices = {};
    let gpu = 0;
    for (const sl of desc.slices) {
        const q8 = sl.dtype === 'q8';
        const mxfp4 = sl.dtype === 'mxfp4';
        if ((q8 || mxfp4) && (sl.scales_offset == null || !sl.group))
            throw new Error(`${desc.file}:${sl.name} is ${sl.dtype} but carries no scales/group`);
        if (mxfp4 && (sl.group !== 32 || !(sl.scales_size > 0)))
            throw new Error(`${desc.file}:${sl.name} is mxfp4 with invalid scales/group`);
        slices[sl.name] = {
            offset: sl.offset, size: sl.size, q8, mxfp4, group: sl.group ?? 0,
            scalesOff: sl.scales_offset ?? 0, scalesSize: sl.scales_size ?? 0,
        };
        gpu += sl.size + (sl.scales_size ?? 0);
    }
    for (const part of PARTS) {
        if (!slices[part]) throw new Error(`${desc.file}: no slice named ${part}`);
    }
    return { recBytes: desc.record_bytes, nExp: desc.experts, slices, perExpert: gpu };
}

// A pool of P expert slots for one layer: a table per slice the kernels read
// as P stacked experts. A slot is `size` (`scalesSize`) bytes into each. The
// LRU uses a stamp discipline: a step stamps its hits first, then fills
// misses, and a victim must be older than the step's start, so a step can
// never evict an expert it is itself about to read.
class LayerPool {
    // The shared layout hands every layer the same `tables` (the store owns
    // and counts them) and a `base`: the pool's slots are [base, base + P) of
    // the shared set. The plain layout is the degenerate case — own tables,
    // base 0 — so the LRU and the fill/remap math never fork.
    constructor(device, g, P, { base = 0, tables = null } = {}) {
        this.P = P;
        this.g = g;
        this.base = base;
        this.owns = !tables;
        this.slotOf = new Int32Array(g.nExp).fill(-1); // expert -> slot, or -1
        this.expOf = new Int32Array(P).fill(-1);       // slot -> expert, or -1
        this.used = new Float64Array(P);               // last-touched stamp
        for (const part of PARTS) {
            this[part] = tables ? tables[part] : sliceTable(device, g.slices[part], P);
        }
    }

    bytes() {
        return this.owns ? this.g.perExpert * this.P : 0;
    }

    // The buffers moeGus/moeDnc bind. The kernels derive the expert stride
    // from the dims, not from P; P is carried for the store's own checks.
    pools() {
        return { gate: this.gate, up: this.up, down: this.down, P: this.P };
    }
}

// An empty table of `n` experts for one slice: q8 or mxfp4 data + scales
// (which the kernels find through q8Of / mxfp4Of), or a plain f32 buffer.
function sliceTable(device, sl, n) {
    if (sl.q8) return makeQ8Storage(device, n * sl.size, n * sl.scalesSize, sl.group);
    if (sl.mxfp4) return makeMxfp4Storage(device, n * sl.size, n * sl.scalesSize);
    return makeStorage(device, n * sl.size);
}

// The RAM an offloading peer lends to experts when the page sets nothing: a
// small share of the machine, in real bytes. `deviceMemory` is
// navigator.deviceMemory (GiB, rounded, capped at 8 by Chrome; absent in
// Firefox and Safari — then 1 GiB). Experts themselves live in OPFS, served
// through the OS file cache, which gives memory back under pressure; this
// pledge only buys what the store must hold itself.
export function defaultExpertRam(deviceMemory) {
    const GiB = 2 ** 30;
    if (!(deviceMemory > 0)) return GiB;
    return Math.round(Math.min(2 * GiB, Math.max(0.5 * GiB, 0.15 * deviceMemory * GiB)));
}

// How mode 'disk' spends a RAM pledge (`ramBytes`, real bytes): a staging
// ring of upload buffers, a cap on reads in flight, and — only when the page
// asked for RAM explicitly (`explicit`) — a T1 cache with what is left. By
// default T1 is off: on a fast disk the OS file cache does its job (measured
// 2026-11: cold and warm decode within 4%), and T1's upload buffers cost
// UPLOAD_COST each. A pledge too small for the minimum (K ring slots, K
// records in flight) still gets the minimum, flagged `short`, so a tiny
// fixture or a small machine runs rather than refuses. Pure, for the tests.
export function expertHostPlan({ recBytes, K, ramBytes, explicit = false }) {
    const MAX_INFLIGHT = 256 * 2 ** 20;
    let ringSlots = Math.max(2 * K, 16);
    let inflightBytes = Math.max(K * recBytes, MAX_INFLIGHT);
    const cost = () => ringSlots * recBytes * UPLOAD_COST + inflightBytes * READ_COST;
    if (cost() > ramBytes) {
        inflightBytes = K * recBytes;
        ringSlots = Math.max(K, Math.min(ringSlots,
            Math.floor((ramBytes - inflightBytes * READ_COST) / (recBytes * UPLOAD_COST))));
    }
    const left = ramBytes - cost();
    const t1Bytes = explicit ? Math.max(0, Math.floor(left / UPLOAD_COST)) : 0;
    return { ringSlots, inflightBytes, t1Bytes, short: left < 0,
             hostBytes: Math.round(cost() + t1Bytes * UPLOAD_COST) };
}

export function makeExpertStore(device, d, opts = {}) {
    return new ExpertStore(device, d, opts);
}

class ExpertStore {
    // `layers` are the indices the Runner calls held()/plan() with (its own
    // layer indexing); `descs` maps each to its manifest experts descriptor.
    // `vramBytes` buys the pools and the region; `ramBytes` caps the parked
    // tier (mode 'ram') — a pledge of real RAM, enforced at UPLOAD_COST;
    // `rows` is the widest pass the remap must cover (the Runner's scratch
    // rows). `disk` is { reader, t1Bytes, ringSlots, inflightBytes } — the
    // reader may arrive later through setDisk(), after the OPFS ingest;
    // `inflightBytes` caps the disk reads one prepare() holds at once.
    constructor(device, d, { layers = [], descs = null, mode = 'ram', vramBytes = 0,
                             ramBytes = 0, rows = 256, region = true, disk = null } = {}) {
        this.device = device;
        this.d = d;
        this.layers = new Set(layers);
        this.descs = descs instanceof Map ? descs : new Map(Object.entries(descs ?? {}).map(
            ([k, v]) => [Number(k), v]));
        this.mode = mode;
        this.vramBytes = vramBytes;
        this.ramBytes = ramBytes;
        this.rows = rows;
        this.region = null;
        this.wantRegion = region;
        this.disk = disk;

        // One geometry for every offloaded layer: the region and the T1 slots
        // are shared across layers, which needs equal record shapes (true of
        // every checkpoint — all MoE layers are alike).
        this.g = null;
        for (const layer of this.layers) {
            const desc = this.descs.get(layer);
            if (!desc && mode !== 'resident')
                throw new Error(`expert store: no experts descriptor for layer ${layer}`);
            if (!desc) continue;
            const g = recordGeom(desc);
            if (!this.g) this.g = g;
            else if (JSON.stringify(g) !== JSON.stringify(this.g))
                throw new Error(`expert store: layer ${layer}'s record geometry differs; `
                    + `offloaded layers must share one shape`);
        }
        this.nExp = this.g?.nExp ?? d.moe.nExp;

        this.pool = new Map();           // layer -> LayerPool (or residentPool)
        this.parked = new Map();         // layer -> [{ buf, e0, n }]
        this.attached = new Set();       // disk layers whose file is readable
        this.P = 0;
        this.shared = false;             // build() took the shared layout
        this.layerOrder = null;          // (shared) sorted layers: slot -> owner
        this.sharedBytes = 0;            // (shared) the one table set, counted once
        this.parkedBytes = 0;
        this.selSlots = null;            // the remap's GPU buffer (build())
        this.counts = freshCounts();
        this.t1 = null;
        this.ring = null;
        this._staged = null;             // prepare()'s reads, for plan()
        this._oom = null;                // build()'s error scope (checkAlloc)
    }

    // --- Load-time ---

    // mode 'ram': an incremental writer for one layer's experts file, so the
    // loader can stream ranged fetches straight into the mapped park buffers
    // without holding the file in JS memory. The buffers are exact-sized
    // (nExp × record_bytes, split at record boundaries only when the device's
    // maxBufferSize demands it) and unmapped in finish() — from then on the
    // copy engine reads them and the layer is servable.
    parkWriter(layer) {
        if (this.mode !== 'ram') throw new Error(`parkWriter in mode '${this.mode}'`);
        const g = this.g, total = g.recBytes * this.nExp;
        if ((this.parkedBytes + total) * UPLOAD_COST > this.ramBytes) {
            throw new Error(`parking layer ${layer}'s experts (${(total / 2 ** 30).toFixed(2)} GiB, `
                + `~${(total * UPLOAD_COST / 2 ** 30).toFixed(2)} GiB of real RAM at ${UPLOAD_COST}x) `
                + `would take over the ${(this.ramBytes / 2 ** 30).toFixed(2)} GiB of RAM this `
                + `peer lends to experts`);
        }
        const maxBuf = this.device.limits?.maxBufferSize ?? Infinity;
        const perBuf = Math.max(g.recBytes, Math.floor(maxBuf / g.recBytes) * g.recBytes);
        const segs = [];
        try {
            for (let e0 = 0; e0 < this.nExp; e0 += perBuf / g.recBytes) {
                const n = Math.min(perBuf / g.recBytes, this.nExp - e0);
                const buf = makeUpload(this.device, n * g.recBytes);
                segs.push({ buf, e0, n, view: new Uint8Array(buf.getMappedRange()) });
            }
        } catch (err) {
            for (const s of segs) {
                s.view = null;
                try { s.buf.destroy(); } catch { /* mapped or lost */ }
            }
            throw err;
        }
        this.parkedBytes += total;
        let closed = false;
        const seg = (at) => segs.find((s) => at >= s.e0 * g.recBytes
                                          && at < (s.e0 + s.n) * g.recBytes);
        return {
            // `at` is the byte offset into the experts file; a chunk may span
            // segment boundaries.
            write: (at, bytes) => {
                if (closed) throw new Error(`parkWriter for layer ${layer} is already closed`);
                if (at < 0 || at + bytes.byteLength > total) {
                    throw new Error(`parkWriter for layer ${layer}: write [${at}, ${at + bytes.byteLength}) out of bounds (total ${total})`);
                }
                let off = 0;
                while (off < bytes.byteLength) {
                    const s = seg(at + off);
                    const base = at + off - s.e0 * g.recBytes;
                    const n = Math.min(bytes.byteLength - off, s.n * g.recBytes - base);
                    s.view.set(bytes.subarray(off, off + n), base);
                    off += n;
                }
            },
            finish: () => {
                if (closed) throw new Error(`parkWriter for layer ${layer} is already closed`);
                closed = true;
                for (const s of segs) { s.buf.unmap(); s.view = null; }
                this.parked.set(layer, segs.map(({ buf, e0, n }) => ({ buf, e0, n })));
            },
            abort: () => {
                if (closed) return;
                closed = true;
                for (const s of segs) {
                    s.view = null;
                    try { s.buf.destroy(); } catch { /* mapped or lost */ }
                }
                this.parkedBytes -= total;
            },
        };
    }

    // mode 'ram': park a whole experts file at once (tests, small fixtures).
    // mode 'resident': keep the uploaded tables; they become the pool.
    park(layer, bytes) {
        if (this.mode === 'resident') {
            (this._loaded ??= new Map()).set(layer, bytes);
            return;
        }
        const w = this.parkWriter(layer);
        try {
            w.write(0, bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes));
            w.finish();
        } catch (err) {
            w.abort();
            throw err;
        }
    }

    // mode 'disk': the layer's record file is ingested and readable.
    attach(layer) {
        this.attached.add(layer);
    }

    // The reader arrives after the OPFS ingest.
    setDisk(disk) {
        this.disk = { ...this.disk, ...disk };
        return this;
    }

    // Allocate the pools, the region and the remap buffer. `K` floors P: a
    // single decode row routes K distinct experts, and a decode step must fit
    // the pool (only wide passes may take the region). `region: 'shared'`
    // forces the shared layout; the default auto-selects it when a region is
    // wanted but the plain layout's budget leaves P < K and shared would fit.
    // Allocation runs in an out-of-memory error scope — an OOM buffer is
    // invalid, every later use a no-op, and the peer would compute garbage —
    // checked by checkAlloc().
    build({ K = this.d.moe?.K ?? 1, region = this.wantRegion } = {}) {
        if (this.mode === 'resident') {
            for (const layer of this.layers) {
                this.pool.set(layer, residentPool(this._loaded.get(layer), this.nExp));
            }
            this._loaded = null;
            return this;
        }
        const g = this.g, nLayers = this.layers.size;
        const isFp4 = Boolean(g.slices.gate.mxfp4);
        const maxBuf = this.device.limits?.maxBufferSize ?? Infinity;
        const maxStor = this.device.limits?.maxStorageBufferBindingSize ?? Infinity;
        // MXFP4 nibble tables bind as up to two storage ranges in moeMv (up to
        // 2 * maxStorageBufferBindingSize, capped by maxBufferSize).
        const maxDataBind = Math.min(maxBuf, isFp4 ? 2 * maxStor : maxStor);
        const maxScaleBind = Math.min(maxBuf, maxStor);
        const maxDataSlice = Math.max(...PARTS.map((p) => g.slices[p].size));
        const maxScaleSlice = Math.max(...PARTS.map((p) => g.slices[p].scalesSize));
        const maxSlotsPerBuf = Math.min(
            Number.isFinite(maxDataBind) && maxDataSlice > 0 ? Math.floor(maxDataBind / maxDataSlice) : Infinity,
            Number.isFinite(maxScaleBind) && maxScaleSlice > 0 ? Math.floor(maxScaleBind / maxScaleSlice) : Infinity,
        );
        const plainRegion = Boolean(region && region !== 'shared' && this.nExp <= maxSlotsPerBuf);
        const regionBytes = plainRegion ? g.perExpert * this.nExp : 0;
        const selBytes = this.rows * (this.d.moe?.K ?? K) * 4;
        // Split what is left across the offloaded layers evenly: measurement found
        // per-layer partitions within 0.6pt of a global LRU on real traces,
        // and equal partitions keep the slot math simple.
        const free = this.vramBytes - regionBytes - selBytes;
        const plainP = Math.min(this.nExp, maxSlotsPerBuf,
            Math.floor(free / nLayers / g.perExpert));
        // The shared layout pays no separate region, but a slot id must reach
        // every layer's range AND the region needs nExp slots somewhere in
        // the set: P * nLayers >= nExp (geometry equality is construction).
        const sharedP = Math.min(this.nExp, Math.floor(maxSlotsPerBuf / nLayers),
            Math.floor((this.vramBytes - selBytes) / nLayers / g.perExpert));
        const sharedFits = sharedP >= K && sharedP * nLayers >= this.nExp;
        if (region === 'shared' && !sharedFits) {
            throw new Error(`a shared expert region needs max(K, nExp/nLayers) slots per `
                + `layer within WebGPU binding limits; the budget/limits leave ${sharedP} `
                + `(${nLayers} layers, ${this.nExp} experts, K=${K})`);
        }
        const useShared = region === 'shared' || (region && plainP < K && sharedFits);
        if (!useShared && plainP < K) {
            throw new Error(`expert VRAM budget leaves ${plainP} slots per layer `
                + `(${nLayers} layers, region ${(regionBytes / 2 ** 20) | 0} MiB)`
                + (region ? ` and the shared layout ${sharedP} of the `
                    + `${Math.max(K, Math.ceil(this.nExp / nLayers))} it needs` : '')
                + `; a decode row routes K=${K}`);
        }
        this.device.pushErrorScope?.('out-of-memory');
        let threw = false;
        try {
            if (useShared) {
                this._buildShared(sharedP);
            } else {
                this.P = plainP;
                for (const layer of this.layers) {
                    this.pool.set(layer, new LayerPool(this.device, g, this.P));
                }
                if (plainRegion) {
                    this.region = { layer: -1, ids: null };
                    for (const part of PARTS) {
                        this.region[part] = sliceTable(this.device, g.slices[part], this.nExp);
                    }
                }
            }
            // STORAGE|COPY_DST|COPY_SRC; the Runner writeBuffers the remap here.
            this.selSlots = makeStorage(this.device, selBytes);
            if (this.mode === 'disk') {
                this.t1 = new ExpertT1(this.device, {
                    bytes: this.disk?.t1Bytes ?? 0, slotBytes: g.recBytes,
                    reserve: Math.max(16, 2 * K),
                });
                this.ring = new StageRing(this.device, {
                    slotBytes: g.recBytes, slots: this.disk?.ringSlots ?? 32,
                });
            }
        } catch (err) {
            threw = true;
            throw err;
        } finally {
            this._oom = this.device.popErrorScope?.() ?? null;
            if (threw) this._oom?.catch?.(() => {});
        }
        return this;
    }

    // The shared layout: ONE table set of P * nLayers
    // slots, layer k's pool at base k*P, the region the same buffers read at
    // expert ids 0..nExp-1 (slots past nExp are tail that never aliases it).
    // The per-layer LRU state stays local — only addresses gain the base.
    _buildShared(P) {
        const g = this.g;
        this.layerOrder = [...this.layers].sort((a, b) => a - b);
        const tables = {};
        for (const part of PARTS) {
            tables[part] = sliceTable(this.device, g.slices[part], P * this.layerOrder.length);
        }
        this.layerOrder.forEach((layer, k) => {
            this.pool.set(layer, new LayerPool(this.device, g, P, { base: k * P, tables }));
        });
        this.region = { layer: -1, ids: null, shared: true,
                        gate: tables.gate, up: tables.up, down: tables.down };
        this.P = P;
        this.shared = true;
        this.sharedBytes = g.perExpert * P * this.layerOrder.length;
    }

    // Resolves once build()'s allocations are known good; throws on OOM.
    async checkAlloc() {
        const oom = await this._oom;
        if (oom) throw new Error(`expert store: GPU out of memory allocating the pools `
            + `(${oom.message || 'out of memory'})`);
    }

    // --- Introspection ---

    pools(layer) {
        return this.pool.get(layer).pools();
    }

    // The region's tables, bound with the pass's original selection: it holds
    // experts at their own ids.
    regionTables() {
        const r = this.region;
        return { gate: r.gate, up: r.up, down: r.down, P: this.nExp };
    }

    held(layer) {
        return this.layers.has(layer);
    }

    get bytes() {
        let vram = this.sharedBytes;    // (shared) pools report 0, counted here once
        for (const p of this.pool.values()) vram += p.bytes?.() ?? 0;
        if (this.region && !this.region.shared) vram += this.g.perExpert * this.nExp;
        if (this.selSlots) vram += this.selSlots.size ?? 0;
        return { vram, ram: this.parkedBytes + (this.t1?.bytes ?? 0) + (this.ring?.bytes ?? 0) };
    }

    // What this store costs in real system RAM, as best a page can know it:
    // upload buffers at UPLOAD_COST (T1 at its cap — it grows into it), plus
    // one prepare()'s reads in flight at READ_COST. Not the OS file cache
    // the disk reads go through: the OS gives that back under pressure.
    hostBytes() {
        const upload = this.parkedBytes + (this.t1 ? this.t1.cap * this.t1.slotBytes : 0)
            + (this.ring?.bytes ?? 0);
        const inflight = this.mode === 'disk' ? this._batch() * (this.g?.recBytes ?? 0) : 0;
        return Math.round(upload * UPLOAD_COST + inflight * READ_COST);
    }

    // Records one prepare() reads at once: the in-flight cap, never under K
    // (a decode row's own misses go together).
    _batch() {
        const rec = this.g?.recBytes ?? 1;
        const cap = this.disk?.inflightBytes;
        const K = this.d.moe?.K ?? 1;
        return cap == null ? Infinity : Math.max(K, Math.floor(cap / rec));
    }

    // --- Run-time: the cut ---

    // The distinct experts a selection names, in selection order (small K*T).
    _distinct(sel) {
        return [...new Set(sel)];
    }

    // Disk layers: read what plan() will miss, before it plans. Called after
    // the cut's encoder is submitted (the Runner's contract) — which is why
    // this is where T1 evicts to refill its mapped-free reserve and the ring
    // recycles last cut's slots: nothing submitted from here on reads them.
    // Computes exactly the set plan() computes (no LRU state changes between).
    async prepare(layer, sel, T, K) {
        if (this.mode !== 'disk') return 0;
        if (!this.attached.has(layer)) throw new Error(`layer ${layer} is not ingested`);
        this.t1.flush();
        this.ring.recycle();
        this._staged = null;
        const p = this.pool.get(layer);
        const uniq = this._distinct(sel);
        if (!this.region && uniq.length > this.P) {
            throw new Error(`expert pool for layer ${layer} too small `
                + `for ${uniq.length} distinct experts (P=${this.P}, no region)`);
        }
        const wide = !!this.region && uniq.length > this.P;
        // Pool path: misses not already in a slot; either path: skip what T1
        // holds (plan() copies those from their slots). find(…, false): the
        // SLRU touch happens once, in plan()'s order.
        const ids = (wide ? uniq : uniq.filter((e) => p.slotOf[e] < 0))
            .filter((e) => this.t1.find(this._key(layer, e), false) < 0);
        // Read in batches of at most _batch() records, so a prompt's burst
        // (most of a layer's experts) never sits in the page at once.
        const B = this._batch();
        let waitMs = 0;
        const readBatch = async (from, n = B) => {
            const part = ids.slice(from, from + n), got = new Map();
            const r0 = performance.now?.() ?? 0;
            await Promise.all(part.map(async (e) => got.set(e, await this.disk.reader.read(layer, e))));
            waitMs += (performance.now?.() ?? 0) - r0;
            return got;
        };
        this.counts.diskReads += ids.length;
        this.counts.diskBytes += ids.length * this.g.recBytes;
        if (wide) {
            // The region is filled here by queue.writeBuffer: it lands in
            // queue order — after everything already submitted, before the
            // encoder plan() records on. T1 hits are copied in plan() instead.
            // Region reads use T1 but admit nothing (a prompt's burst of
            // experts must not evict the decode set). Between batches the
            // GPU catches up, so Chrome's writeBuffer staging (a GPU-process
            // pool the size of the burst it last saw) stays one batch big;
            // the region is read by nothing submitted yet, so the wait only
            // paces the uploads.
            //
            // Two half-batches overlap: the next one reads from disk while the
            // GPU takes the one just written, so the cap still bounds what is
            // held and the disk and the upload are not serialized.
            const H = Math.max(this.d.moe?.K ?? 1, Math.floor(B / 2));
            let next = readBatch(0, H);
            for (let i = 0; i < ids.length; i += H) {
                const got = await next;
                next = i + H < ids.length ? readBatch(i + H, H) : null;
                for (const [e, b] of got) this._writeRegionExpert(e, b);
                got.clear();
                if (next) await this.device.queue.onSubmittedWorkDone?.();
            }
            this.counts.diskWaitMs += waitMs;
            this._staged = { layer, region: new Set(ids) };
            this.counts.regionLoads++;
            this.counts.regionBytes += ids.length * this.g.recBytes;
        } else {
            // A pool pass routes at most T·K experts (T small: the region
            // takes anything wider than P), so its reads are kept together
            // for plan(); batching here only spreads them in time.
            const bytes = new Map();
            for (let i = 0; i < ids.length; i += B) for (const [e, b] of await readBatch(i)) bytes.set(e, b);
            this.counts.diskWaitMs += waitMs;
            // Pool misses stage through the ring when a mapped slot is free;
            // plan() copies out of it. A full ring falls back to writeBuffer —
            // correct, only slower.
            for (const b of bytes.values()) b.gpu = this.ring.put(b);
            this.ring.seal();
            this._staged = { layer, bytes };
        }
        return ids.length;
    }

    // Place the experts a pass routed and return how the kernels should read
    // them: `{ remap }` of slot ids for the pool buffers, or `{ region: true }`
    // when the pass is wider than the pool — the caller then binds
    // regionTables() with the original selection. `enc` is the open command
    // encoder the fill copies are recorded on, so they land before the pass
    // that reads them is submitted. `admit: false` (a warm-up pass) keeps
    // the pass's disk reads out of T1: a warm-up routes a dummy token, whose
    // experts are not the ones real traffic will want.
    plan(enc, layer, sel, T, K, { admit = true } = {}) {
        const p = this.pool.get(layer);
        if (this.mode === 'resident') {
            // The remap is the identity: sel already holds expert ids and the
            // pool holds every expert at its own id.
            return { remap: sel };
        }
        const distinct = this._distinct(sel);
        if (this.region && distinct.length > this.P) {
            this._toRegion(enc, layer, distinct);
            this._staged = null;
            return { region: true };
        }
        if (distinct.length > p.P) {
            throw new Error(`expert pool for layer ${layer} too small `
                + `for ${distinct.length} distinct experts (P=${p.P}, no region)`);
        }
        for (const e of distinct) {
            if (p.slotOf[e] < 0) this._checkSource(layer, e);
        }
        const prevSteps = this.counts.steps;
        const prevHits = this.counts.poolHits;
        const prevMisses = this.counts.poolMisses;
        const prevRegionLayer = this.region?.layer;
        const prevRegionIds = this.region?.ids;
        const hitPrev = [];
        const filled = [];
        const t0 = this.counts.steps++;
        try {
            // Hits first, so a victim is never one of this step's own experts.
            for (const e of distinct) {
                const slot = p.slotOf[e];
                if (slot >= 0) {
                    hitPrev.push([slot, p.used[slot]]);
                    p.used[slot] = this.counts.steps;
                    this.counts.poolHits++;
                }
            }
            for (const e of distinct) {
                if (p.slotOf[e] >= 0) continue;
                const slot = this._victim(p, t0);
                if (slot < 0) throw new Error(`expert pool for layer ${layer} too small `
                    + `for ${distinct.length} distinct experts (P=${p.P}, no region)`);
                filled.push(this._fill(enc, layer, p, slot, e, admit));
                this.counts.poolMisses++;
            }
        } catch (err) {
            for (let i = filled.length - 1; i >= 0; i--) {
                const f = filled[i];
                if (f.wroteGpu) {
                    // queue.writeBuffer already modified this slot on the GPU;
                    // mark it empty rather than advertising stale or half-written bytes.
                    p.slotOf[f.e] = -1;
                    if (f.old >= 0) p.slotOf[f.old] = -1;
                    p.expOf[f.slot] = -1;
                    p.used[f.slot] = 0;
                } else {
                    // Only recorded on the discarded encoder; restore previous map.
                    p.slotOf[f.e] = -1;
                    p.expOf[f.slot] = f.old;
                    if (f.old >= 0) p.slotOf[f.old] = f.slot;
                    p.used[f.slot] = f.prevUsed;
                }
            }
            for (const [slot, prevUsed] of hitPrev) {
                if (p.expOf[slot] >= 0) p.used[slot] = prevUsed;
            }
            if (this.region && !filled.some((f) => f.wroteGpu)) {
                this.region.layer = prevRegionLayer;
                this.region.ids = prevRegionIds;
            }
            this.counts.steps = prevSteps;
            this.counts.poolHits = prevHits;
            this.counts.poolMisses = prevMisses;
            this._staged = null;
            throw err;
        }
        this._staged = null;
        // The remap: a fresh Uint32Array of slot ids for every (row, slot) —
        // global ids under the shared layout (base 0 under the plain one).
        const remap = new Uint32Array(T * K);
        for (let i = 0; i < T * K; i++) remap[i] = p.base + p.slotOf[sel[i]];
        return { remap };
    }

    // Read-only source check, used before mutating pool/region state in plan().
    _checkSource(layer, e) {
        if (this.mode === 'ram') {
            if (!this.parked.get(layer)?.some((s) => e >= s.e0 && e < s.e0 + s.n)) {
                throw new Error(`layer ${layer} expert ${e}: not parked`);
            }
            return;
        }
        const b = this._staged?.layer === layer ? this._staged.bytes?.get(e) : null;
        if (!b && this.t1.find(this._key(layer, e), false) < 0) {
            throw new Error(`layer ${layer} expert ${e}: not prepared`);
        }
    }

    // The least-recently-used slot whose expert this step has not touched, or
    // a free slot. Returns -1 only when P < the step's distinct count.
    _victim(p, t0) {
        let victim = -1, oldest = Infinity;
        for (let s = 0; s < p.P; s++) {
            if (p.expOf[s] < 0) return s;
            if (p.used[s] <= t0 && p.used[s] < oldest) { oldest = p.used[s]; victim = s; }
        }
        return victim;
    }

    // Copy expert `e`'s slices into pool slot `slot` from wherever it lives —
    // the parked record, a T1 slot, a ring slot — or write staged bytes with
    // queue.writeBuffer (which lands before `enc` runs). A staged pool miss is
    // T1's admission point (admit-on-second-miss; never from the region path).
    _fill(enc, layer, p, slot, e, admit = true) {
        const src = this._source(layer, e, admit);
        for (const part of PARTS) {
            const sl = this.g.slices[part], dst = p[part];
            this._landSlice(enc, src, sl, dst,
                (p.base + slot) * sl.size, (p.base + slot) * sl.scalesSize);
        }
        const old = p.expOf[slot];
        const prevUsed = p.used[slot];
        if (old >= 0) p.slotOf[old] = -1;
        p.expOf[slot] = e;
        p.slotOf[e] = slot;
        p.used[slot] = this.counts.steps;
        // (shared) a fill below nExp landed inside the region's address range:
        // whatever layer it claimed to hold is partly gone.
        if (this.region?.shared && p.base + slot < this.nExp) {
            this.region.layer = -1;
            this.region.ids = null;
        }
        return { slot, old, e, prevUsed, wroteGpu: !src.buf };
    }

    // Where expert `e`'s record bytes are right now. `admit` is true only on
    // the pool-fill path: a staged read may enter T1 there (and only there).
    _source(layer, e, admit) {
        if (this.mode === 'ram') {
            const seg = this.parked.get(layer)?.find((s) => e >= s.e0 && e < s.e0 + s.n);
            if (!seg) throw new Error(`layer ${layer} expert ${e}: not parked`);
            return { buf: seg.buf, base: (e - seg.e0) * this.g.recBytes };
        }
        const key = this._key(layer, e), T = this.t1;
        const b = this._staged?.layer === layer ? this._staged.bytes?.get(e) : null;
        if (!b) {
            const s = T.find(key);                 // the once-per-plan touch
            if (s < 0) throw new Error(`layer ${layer} expert ${e}: not prepared`);
            this.counts.t1Hits++;
            return { buf: T.buf(s), base: 0 };
        }
        if (admit && T.wants(key)) {
            const slot = T.take(key);
            if (slot) {
                slot.view.set(b);
                const buf = T.commit(slot.s, key);
                this.counts.t1Admits++;
                return { buf, base: 0 };
            }
        }
        if (b.gpu) return { buf: b.gpu.buf, base: b.gpu.off };
        return { bytes: b };
    }

    // One slice of a record into a destination table: a GPU copy from a
    // record-shaped source, or a writeBuffer of staged bytes.
    _landSlice(enc, src, sl, dst, dOff, sOff) {
        const ds = scalesOf(dst);
        if (src.buf) {
            enc.copyBufferToBuffer(src.buf, src.base + sl.offset, dst, dOff, sl.size);
            if (ds) enc.copyBufferToBuffer(src.buf, src.base + sl.scalesOff, ds, sOff, sl.scalesSize);
            return;
        }
        this.device.queue.writeBuffer(dst, dOff, src.bytes.subarray(sl.offset, sl.offset + sl.size));
        if (ds) this.device.queue.writeBuffer(ds, sOff,
            src.bytes.subarray(sl.scalesOff, sl.scalesOff + sl.scalesSize));
    }

    // Fill the region with a wide pass's distinct experts at their own ids.
    // Disk-staged bytes already landed by writeBuffer in prepare(); what is
    // left here is parked copies (mode 'ram') and T1 hits (mode 'disk').
    _toRegion(enc, layer, distinct) {
        const done = this._staged?.layer === layer ? this._staged.region : null;
        for (const e of distinct) {
            if (!done?.has(e)) this._checkSource(layer, e);
        }
        this._regionWrites(distinct);
        for (const e of distinct) {
            if (done?.has(e)) continue;
            const src = this._source(layer, e, false);
            for (const part of PARTS) {
                const sl = this.g.slices[part];
                this._landSlice(enc, src, sl, this.region[part], e * sl.size, e * sl.scalesSize);
            }
        }
        this.region.layer = layer;
        if (this.mode === 'ram') {
            this.counts.regionLoads++;
            this.counts.regionBytes += distinct.length * this.g.recBytes;
        }
    }

    // (shared layout) the region is about to be written at these expert ids —
    // which ARE global slot ids — so the experts the owning layers' pools
    // cached there are gone: clear their maps. CPU-side only; the remap is
    // rebuilt every plan(), so a slot-table re-upload has no
    // counterpart here. No-op under the plain layout (separate buffers).
    _regionWrites(ids) {
        if (!this.region?.shared) return;
        for (const e of ids) {
            const p = this.pool.get(this.layerOrder[Math.floor(e / this.P)]);
            const v = e % this.P, old = p.expOf[v];
            if (old < 0) continue;
            p.slotOf[old] = -1;
            p.expOf[v] = -1;
            p.used[v] = 0;
        }
    }

    // The region write path for disk reads: slices of the staged record into
    // the region tables by queue.writeBuffer (see prepare()). Runs BEFORE the
    // cut's plan() — the overwritten slots must be dropped here already, or a
    // plan() on another layer in the same cut cycle could remap to one.
    _writeRegionExpert(e, bytes) {
        if (!this.region) throw new Error('expert store: no region allocated');
        this._regionWrites([e]);
        for (const part of PARTS) {
            const sl = this.g.slices[part], dst = this.region[part];
            const ds = scalesOf(dst);
            this.device.queue.writeBuffer(dst, e * sl.size,
                bytes.subarray(sl.offset, sl.offset + sl.size));
            if (ds) this.device.queue.writeBuffer(ds, e * sl.scalesSize,
                bytes.subarray(sl.scalesOff, sl.scalesOff + sl.scalesSize));
        }
    }

    _key(layer, e) {
        return layer * this.nExp + e;
    }

    reset() {
        this.counts = freshCounts();
    }

    destroy() {
        for (const p of this.pool.values()) {
            if (p.owns === false) continue;   // shared layout: the region block below owns them
            for (const part of PARTS) { scalesOf(p[part])?.destroy(); p[part].destroy?.(); }
        }
        for (const segs of this.parked.values()) for (const s of segs) s.buf.destroy();
        if (this.region) for (const part of PARTS) {
            scalesOf(this.region[part])?.destroy();
            this.region[part].destroy();
        }
        this.selSlots?.destroy();
        this.t1?.destroy();
        this.ring?.destroy();
    }
}

function freshCounts() {
    return { steps: 0, moeCuts: 0, cutMs: 0, poolHits: 0, poolMisses: 0,
             regionLoads: 0, regionBytes: 0, t1Hits: 0, t1Admits: 0,
             diskReads: 0, diskBytes: 0, diskWaitMs: 0 };
}

// A resident "pool": the loaded tables themselves, addressed by expert id.
// Exposes the LayerPool surface plan()/pools() use so the resident and
// offloaded paths share one shape.
function residentPool(tables, nExp) {
    return {
        P: nExp,
        slotOf: identityMap(nExp),
        pools: () => ({ gate: tables.gate, up: tables.up, down: tables.down, P: nExp }),
        bytes: () => 0,            // counted as weights by the loader, not here
    };
}

const identityMap = (n) => { const a = new Int32Array(n); for (let i = 0; i < n; i++) a[i] = i; return a; };

// --- T1: a host-RAM cache of disk experts ---
//
// One expert record per slot buffer (MAP_WRITE|COPY_SRC: upload heap, system
// RAM; the copy engine pulls a slot into a pool slot as it does a parked
// record). A pool miss on a disk layer is served from here with GPU copies,
// and only a T1 miss reads the file.
//
// Slot states:
//   free     mapped, empty: the CPU may write an expert into it
//   full     unmapped, holds one expert: a copy source for the GPU
//   mapping  evicted, mapAsync(WRITE) pending: unusable until free again
//   dead     a map rejected (device trouble): never reused
//
// A mapped buffer may not be used by submitted commands, and mapAsync waits
// for work already submitted against the buffer. So the CPU writes only into
// free slots and unmaps at once (commit), and eviction — full back to free —
// happens only in flush(), which the store calls once everything encoded so
// far is submitted. plan() never evicts: a slot it copies from stays full
// until the next flush, so nothing the step reads is unmapped under it.
//
// Replacement is segmented LRU with admit-on-second-miss: 20% probation, 80%
// protected; a first miss leaves only a ghost-list key, so a burst of one-off
// experts (a long prompt's tail) cannot evict the hot decode set — but while
// the cache still has slots it never used, every miss is admitted. A hit in
// probation promotes; protected overflow demotes its least recent back to
// probation. The victim is probation's least recent, else protected's. Both
// segments and the ghost list ride JS Map insertion order.
export class ExpertT1 {
    constructor(device, { bytes, slotBytes, reserve = 16, protectedShare = 0.8 }) {
        this.device = device;
        this.slotBytes = Math.ceil(slotBytes / 256) * 256;
        this.cap = Math.max(0, Math.floor((bytes > 0 ? bytes : 0) / this.slotBytes));
        this.reserve = this.cap > 0 && reserve > 0
            ? Math.max(1, Math.min(reserve, Math.floor(this.cap / 4)))
            : 0;
        this.protCap = Math.max(1, Math.floor(this.cap * protectedShare));
        this.slots = [];                   // { buf, state, key, view }
        this.of = new Map();               // key -> slot index (full slots)
        this.prob = new Map();             // probation, least recent first
        this.prot = new Map();             // protected, least recent first
        this.ghost = new Map();            // first-miss keys, at most cap
        this.freeIdx = [];
        this.pending = 0;                  // slots in 'mapping'
        this.stats = { hits: 0, admits: 0, skips: 0, noSlot: 0, evicts: 0 };
    }

    get bytes() {
        return this.slots.length * this.slotBytes;
    }

    // The slot holding `key`, or -1. `touch` records the SLRU use — call with
    // false for a peek (prepare() filters without touching; plan() touches
    // once, in its own order).
    find(key, touch = true) {
        const s = this.of.get(key);
        if (s === undefined) return -1;
        if (touch) {
            this.stats.hits++;
            if (this.prob.has(key)) { this.prob.delete(key); this._protect(key); }
            else { this.prot.delete(key); this.prot.set(key, true); }
        }
        return s;
    }

    _protect(key) {
        this.prot.set(key, true);
        while (this.prot.size > this.protCap) {
            const lru = this.prot.keys().next().value;
            this.prot.delete(lru);
            this.prob.set(lru, true);      // demoted to probation's most recent
        }
    }

    // Would a miss on `key` be cached? Mutating: a refusal records the first
    // miss in the ghost list — call exactly once per miss. The ghost entry
    // stays until commit() caches the key, so a second miss that finds no
    // free slot keeps its credit.
    wants(key) {
        if (this.cap === 0) return false;
        if (this.slots.length < this.cap || this.ghost.has(key)) return true;
        this.ghost.delete(key);
        this.ghost.set(key, true);
        if (this.ghost.size > this.cap) this.ghost.delete(this.ghost.keys().next().value);
        this.stats.skips++;
        return false;
    }

    // A free mapped slot to write `key` into, or null (a burst of misses
    // faster than mapAsync returns — the caller writeBuffers instead, and the
    // expert is not cached).
    take(key) {
        if (this.of.has(key)) throw new Error(`T1 already holds ${key}`);
        let s = this.freeIdx.pop();
        if (s === undefined) {
            if (this.slots.length >= this.cap) { this.stats.noSlot++; return null; }
            s = this.slots.length;
            const buf = makeUpload(this.device, this.slotBytes);
            this.slots.push({ buf, state: 'free', key: -1,
                              view: new Uint8Array(buf.getMappedRange()) });
        }
        const S = this.slots[s];
        if (S.state !== 'free' || !S.view) throw new Error(`T1 slot ${s} is ${S.state}`);
        return { s, view: S.view };
    }

    // Seal a written slot: unmap (the GPU may copy from it now), index it,
    // admit into probation as most recent.
    commit(s, key) {
        const S = this.slots[s];
        S.buf.unmap();
        S.view = null;
        S.state = 'full';
        S.key = key;
        this.of.set(key, s);
        this.prob.set(key, true);
        this.ghost.delete(key);
        this.stats.admits++;
        return S.buf;
    }

    buf(s) {
        return this.slots[s].buf;
    }

    // The only evictor. Refill the mapped-free reserve (in-flight maps count
    // toward it, so one flush does not over-evict); never evict while the
    // cache is still growing into never-used slots.
    flush() {
        if (this.slots.length < this.cap) return 0;
        let n = 0;
        while (this.freeIdx.length + this.pending < this.reserve) {
            const key = this.prob.size ? this.prob.keys().next().value
                      : this.prot.size ? this.prot.keys().next().value : undefined;
            if (key === undefined) break;
            this.prob.delete(key);
            this.prot.delete(key);
            const s = this.of.get(key), S = this.slots[s];
            this.of.delete(key);
            S.state = 'mapping';
            S.key = -1;
            this.pending++;
            n++;
            this.stats.evicts++;
            S.buf.mapAsync(GPUMapMode.WRITE).then(() => {
                if (S.state !== 'mapping') return;       // destroy() got here
                this.pending--;
                S.view = new Uint8Array(S.buf.getMappedRange());
                S.state = 'free';
                this.freeIdx.push(s);
            }, () => {
                if (S.state === 'mapping') { this.pending--; S.state = 'dead'; }
            });
        }
        return n;
    }

    counts() {
        const c = { free: 0, full: 0, mapping: 0, dead: 0 };
        for (const s of this.slots) c[s.state]++;
        return c;
    }

    destroy() {
        for (const s of this.slots) {
            s.state = 'dead';
            try { s.buf.destroy(); } catch { /* mapped or lost */ }
        }
        this.of.clear(); this.prob.clear(); this.prot.clear(); this.ghost.clear();
        this.freeIdx.length = 0;
        this.pending = 0;
    }
}

// --- The staging ring ---
//
// A ring of mapped upload buffers for disk reads: the bytes of an expert are
// written into a mapped slot on the CPU, the slot is unmapped (seal), and
// plan() records copyBufferToBuffer from it in the same encoder as the
// kernels — in place of one queue.writeBuffer per slice, which goes through
// the browser's upload path one write at a time. One slot holds one
// expert record.
//
// The round contract:
//   recycle()   sealed slots from earlier rounds start mapping again (not
//               awaited: a slot returns when the GPU is done copying from
//               it). Caller's contract: every encoder that copies from them
//               has been submitted by now.
//   put(bytes)  a free mapped slot, or null — the caller then writeBuffers
//               the bytes: correct, only slower.
//   seal()      unmap this round's written slots; encoders submitted from
//               here on may copy from them.
export class StageRing {
    constructor(device, { slotBytes, slots = 32 }) {
        this.device = device;
        this.slotBytes = Math.ceil(slotBytes / 4) * 4;
        this.slots = Array.from({ length: Math.max(0, slots) }, () => {
            const buf = makeUpload(device, this.slotBytes);
            return { buf, state: 'free', view: new Uint8Array(buf.getMappedRange()) };
        });
        this.stats = { puts: 0, full: 0 };
    }

    get bytes() {
        return this.slots.length * this.slotBytes;
    }

    recycle() {
        for (const s of this.slots) {
            if (s.state !== 'sealed') continue;
            s.state = 'mapping';
            s.buf.mapAsync(GPUMapMode.WRITE).then(() => {
                if (s.state !== 'mapping') return;
                s.view = new Uint8Array(s.buf.getMappedRange());
                s.state = 'free';
            }, () => { s.state = 'lost'; });
        }
    }

    put(bytes) {
        const s = this.slots.find((x) => x.state === 'free');
        if (!s) { this.stats.full++; return null; }
        s.view.set(bytes);
        s.state = 'filled';
        this.stats.puts++;
        return { buf: s.buf, off: 0 };
    }

    seal() {
        for (const s of this.slots) {
            if (s.state !== 'filled') continue;
            s.buf.unmap();
            s.view = null;
            s.state = 'sealed';
        }
    }

    destroy() {
        for (const s of this.slots) {
            s.state = 'lost';
            try { s.buf.destroy(); } catch { /* mapped or lost */ }
        }
    }
}
