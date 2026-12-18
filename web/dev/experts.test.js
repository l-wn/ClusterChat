// Expert offload's GPU invariant (stage.js #cut, experts.js), on random
// weights: a Runner whose MoE layers' routed experts live in the store — host
// RAM park buffers, or OPFS with a T1 cache in front — must hand every job
// exactly the rows the resident Runner hands it. Bitwise, not to a tolerance:
// the kernels are slot-indirect, so offload is a change of base address, and
// any difference is a store bug (a copy from the wrong bytes, a slot evicted
// under a pass, a readback out of order).
//
// Three worlds over the same weights: resident, offloaded to RAM with a pool
// small enough that every step evicts and every prefill chunk overflows into
// the region, and offloaded to disk through a real OPFS ingest with a T1
// small enough to churn. A fourth check queues a prompt's chunks at once so
// #coalesce runs them as one pass, against the sequential rows.
//
// The model is one Gated DeltaNet MoE block and one full-attention MoE block
// (shared expert, gated), f32 and q8 — the Runners hold embed + both blocks
// and no head, so every job returns its boundary rows for comparison.
//
// Run with runExpertTests(device), which returns { ok, rows }.

import { F32, uploadF32, uploadQ8 } from '../model/kernels.js';
import { uploadMxfp4 } from '../model/kernels-dsv41.js';
import { Runner } from '../model/stage.js';
import { makeExpertStore, UPLOAD_COST } from '../model/experts.js';
import { ingestExperts, OpfsExpertReader, removeExperts, expertKey } from '../model/expert-disk.js';

function makeRng(seed) {
    let s = seed >>> 0;
    return () => {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        return s / 4294967296;
    };
}

const rand = (n, rng, scale = 1, offset = 0) =>
    Float32Array.from({ length: n }, () => offset + (rng() * 2 - 1) * scale);

// Small dims that are not multiples of the workgroup sizes. H is a multiple
// of the q8 group so the expert tables quantize in whole groups.
const NEXP = 8, K = 2, INTER = 32, SHARED = 24, GROUP = 32;
function dims() {
    const hidden = 64;
    return {
        hidden, n_heads: 2, n_kv_heads: 1, head_dim: 32, group: 2, rot_dim: 8,
        ffn: 48, vocab: 33, rms_eps: 1e-6, n_layer: 2, rope_theta: 10000, hybrid: true,
        layer_types: ['linear_attention', 'full_attention'],
        linear: { nK: 2, nV: 4, Dk: 32, Dv: 32, K4: 4, keyDim: 64, valueDim: 128, group: 2 },
        moe: { nExp: NEXP, K, nExpS: NEXP + 1, inter: INTER, sharedInter: SHARED,
               sharedGate: true, normTopk: true, layers: new Set([0, 1]) },
    };
}

// One layer's expert weights, as bytes: per expert, gate [inter,H], up
// [inter,H], down [H,inter] — f32, or q8 in groups of GROUP along K with f32
// scales. Returns the per-expert record blob (the offload tiers' format), the
// stacked tables (the resident format, same bytes) and the manifest-shaped
// descriptor that ties them together.
function expertSet(device, rng, q8, file) {
    const H = 64;
    const shapes = [['gate', INTER, H], ['up', INTER, H], ['down', H, INTER]];
    const parts = shapes.map(([name, rows, k]) => {
        if (!q8) {
            const data = rand(rows * k, rng, 0.3);
            return { name, rows, k, data: new Uint8Array(data.buffer), scales: null };
        }
        const int8 = new Int8Array(rows * k);
        for (let i = 0; i < int8.length; i++) int8[i] = Math.floor(rng() * 255) - 127;
        const scales = rand(rows * Math.ceil(k / GROUP), rng, 0.002, 0.003);
        return { name, rows, k, data: new Uint8Array(int8.buffer),
                 scales: new Uint8Array(scales.buffer) };
    });
    // The record: the slices back to back, 256-aligned record size.
    let off = 0;
    const slices = parts.map((p) => {
        const sl = { name: p.name, shape: [p.rows, p.k], dtype: q8 ? 'q8' : 'f32',
                     offset: off, size: p.data.byteLength,
                     ...(q8 && { group: GROUP, scales_offset: off + p.data.byteLength,
                                 scales_size: p.scales.byteLength }) };
        off += p.data.byteLength + (p.scales?.byteLength ?? 0);
        return sl;
    });
    const recBytes = Math.ceil(off / 256) * 256;
    const blob = new Uint8Array(NEXP * recBytes);
    for (let e = 0; e < NEXP; e++) {
        for (const [i, p] of parts.entries()) {
            // Every expert gets its own bytes: re-roll per expert, so slots
            // holding the wrong expert cannot pass.
            if (e > 0) {
                const fresh = expertPartBytes(rng, q8, p.rows, p.k);
                p.data = fresh.data;
                p.scales = fresh.scales;
            }
            blob.set(p.data, e * recBytes + slices[i].offset);
            if (p.scales) blob.set(p.scales, e * recBytes + slices[i].scales_offset);
        }
    }
    // Stacked tables from the record blob itself, so both worlds read
    // identical bytes by construction.
    const tables = {};
    for (const sl of slices) {
        const data = new Uint8Array(NEXP * sl.size);
        const scales = q8 ? new Uint8Array(NEXP * sl.scales_size) : null;
        for (let e = 0; e < NEXP; e++) {
            data.set(blob.subarray(e * recBytes + sl.offset, e * recBytes + sl.offset + sl.size),
                     e * sl.size);
            if (q8) scales.set(blob.subarray(e * recBytes + sl.scales_offset,
                                             e * recBytes + sl.scales_offset + sl.scales_size),
                               e * sl.scales_size);
        }
        tables[sl.name] = q8
            ? uploadQ8(device, data, new Float32Array(scales.buffer), GROUP)
            : uploadF32(device, new Float32Array(data.buffer));
    }
    const desc = { file, experts: NEXP, record_bytes: recBytes, align: 256,
                   size: blob.byteLength, slices };
    return { blob, tables, desc };
}

function expertPartBytes(rng, q8, rows, k) {
    if (!q8) return { data: new Uint8Array(rand(rows * k, rng, 0.3).buffer), scales: null };
    const int8 = new Int8Array(rows * k);
    for (let i = 0; i < int8.length; i++) int8[i] = Math.floor(rng() * 255) - 127;
    return { data: new Uint8Array(int8.buffer),
             scales: new Uint8Array(rand(rows * Math.ceil(k / GROUP), rng, 0.002, 0.003).buffer) };
}

// The non-expert weights, shared by every world. The MoE FFN: router with the
// shared-gate row appended, the shared expert's three projections.
function weights(device, d, rng) {
    const H = d.hidden, D = d.head_dim, { keyDim, valueDim, nV, Dv, K4 } = d.linear;
    const qDim = d.n_heads * D, kvDim = d.n_kv_heads * D;
    const up = (a) => uploadF32(device, a);
    const moeFfn = () => ({
        post_attention_layernorm: up(rand(H, rng, 0.1, 1)),
        router: up(rand(d.moe.nExpS * H, rng, 0.5)),
        shared_gate_proj: up(rand(SHARED * H, rng, 0.2)),
        shared_up_proj: up(rand(SHARED * H, rng, 0.2)),
        shared_down_proj: up(rand(H * SHARED, rng, 0.2)),
    });
    return {
        wte: up(rand(d.vocab * H, rng, 0.5)),
        layers: [
            {
                kind: 'linear_attention',
                input_layernorm: up(rand(H, rng, 0.1, 1)),
                in_proj_q: up(rand(keyDim * H, rng, 0.2)),
                in_proj_k: up(rand(keyDim * H, rng, 0.2)),
                in_proj_v: up(rand(valueDim * H, rng, 0.2)),
                in_proj_z: up(rand(valueDim * H, rng, 0.2)),
                in_proj_b: up(rand(nV * H, rng, 0.2)),
                in_proj_a: up(rand(nV * H, rng, 0.2)),
                conv1d_q: up(rand(keyDim * K4, rng, 0.5)),
                conv1d_k: up(rand(keyDim * K4, rng, 0.5)),
                conv1d_v: up(rand(valueDim * K4, rng, 0.5)),
                gate_params: up(rand(2 * nV, rng, 0.5)),
                gated_norm: up(rand(Dv, rng, 0.1, 1)),
                out_proj: up(rand(H * valueDim, rng, 0.1)),
                ...moeFfn(),
            },
            {
                kind: 'full_attention',
                input_layernorm: up(rand(H, rng, 0.1, 1)),
                q_proj: up(rand(qDim * H, rng, 0.2)),
                k_proj: up(rand(kvDim * H, rng, 0.2)),
                v_proj: up(rand(kvDim * H, rng, 0.2)),
                attn_gate: up(rand(qDim * H, rng, 0.2)),
                o_proj: up(rand(H * qDim, rng, 0.1)),
                q_norm: up(rand(D, rng, 0.1, 1)),
                k_norm: up(rand(D, rng, 0.1, 1)),
                ...moeFfn(),
            },
        ],
    };
}

const T_CHUNK = 8, CHUNKS = 3, DECODES = 12;

// A Runner holding embed + both blocks and no head (lo 0, hi 3 of 4
// positions): every job returns its boundary rows as f16 bits.
function runnerFor(device, d, w) {
    return new Runner(device, d, w, { lo: 0, hi: 3, nMax: 64, tMax: CHUNKS * T_CHUNK + T_CHUNK,
                                      slots: 2, sessions: 2, idleMs: 0, keepWarmMs: 0 });
}

// The same prompt and decode ids in every world, chunk by chunk. Returns the
// rows of every job, as f16 bit patterns.
async function drive(r, session, { coalesce = false } = {}) {
    const rng = makeRng(77);
    const ids = Array.from({ length: CHUNKS * T_CHUNK }, () => Math.floor(rng() * 33));
    const job = (past, n, jids, fill) => ({ k: 'job', s: session, pos: 0, past, n,
                                            ids: jids, ...(fill && { fill: 1 }), opts: {} });
    const outs = [];
    const chunks = Array.from({ length: CHUNKS }, (_, c) =>
        job(c * T_CHUNK, T_CHUNK, ids.slice(c * T_CHUNK, (c + 1) * T_CHUNK), true));
    if (coalesce) {
        // Queued in one tick, so #coalesce finds the later chunks behind the
        // first (expert offload coalesces them into one layer-major pass).
        const all = await Promise.all(chunks.map((h) => r.run(h, null)));
        outs.push(...all.map((o) => o.hidden));
    } else {
        for (const h of chunks) outs.push((await r.run(h, null)).hidden);
    }
    let past = CHUNKS * T_CHUNK;
    for (let t = 0; t < DECODES; t++) {
        outs.push((await r.run(job(past, 1, [Math.floor(rng() * 33)], false), null)).hidden);
        past += 1;
    }
    return outs;
}

const sameBits = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

export async function runExpertTests(device) {
    const rows = [];
    for (const q8 of [false, true]) {
        try {
            await runMode(device, q8, rows);
        } catch (err) {
            rows.push({ name: `${q8 ? 'q8' : 'f32'}: suite`, ok: false,
                        detail: String(err?.message ?? err) });
        }
    }
    try {
        await runDsMxfp4Mode(device, rows);
    } catch (err) {
        rows.push({ name: 'dsv41-mxfp4: suite', ok: false,
                    detail: String(err?.stack ?? err?.message ?? err) });
    }
    const failed = rows.filter((r) => !r.ok);
    console.log(`expert offload tests: ${rows.length - failed.length}/${rows.length} passed`);
    return { ok: failed.length === 0, rows };
}

async function runMode(device, q8, rows) {
    const label = q8 ? 'q8' : 'f32';
    const assert = (name, ok, detail = '') => rows.push({ name: `${label}: ${name}`, ok, detail });
    const d = dims();
    const rng = makeRng(q8 ? 13 : 9);
    const w = weights(device, d, rng);
    const sets = [expertSet(device, rng, q8, 'layer0.experts.bin'),
                  expertSet(device, rng, q8, 'layer1.experts.bin')];
    const descs = new Map([[0, sets[0].desc], [1, sets[1].desc]]);
    const per = sets[0].desc.slices.reduce((n, sl) => n + sl.size + (sl.scales_size ?? 0), 0);

    // Resident: the stacked tables on the layers.
    const wResident = { wte: w.wte, layers: w.layers.map((L, i) => ({ ...L, experts: sets[i].tables })) };
    const resident = runnerFor(device, d, wResident);
    const want = await drive(resident, 'r');
    assert('the resident world ran', want.length === CHUNKS + DECODES);

    // RAM world: no resident tables; a pool of 2 slots per layer (every
    // decode step fills and evicts), a region every 8-row chunk overflows
    // into.
    {
        const store = makeExpertStore(device, d, {
            layers: [0, 1], descs, mode: 'ram', rows: CHUNKS * T_CHUNK + T_CHUNK,
            vramBytes: NEXP * per + 4 * per + 4096, ramBytes: (2 * NEXP * sets[0].desc.record_bytes) * UPLOAD_COST,
        }).build({ K });
        await store.checkAlloc();
        assert('the pool is small enough to churn', store.P === 2, `P=${store.P}`);
        for (const l of [0, 1]) store.park(l, sets[l].blob);
        const r = runnerFor(device, d, w);
        r.attachExperts(store);
        const got = await drive(r, 'ram');
        for (let i = 0; i < want.length; i++) {
            assert(`ram: job ${i} rows bit-identical`, sameBits(want[i], got[i]));
        }
        assert('ram: the cut ran per offloaded layer per pass',
            store.counts.moeCuts === 2 * (CHUNKS + DECODES), `${store.counts.moeCuts}`);
        assert('ram: prefill chunks took the region', store.counts.regionLoads >= CHUNKS,
            `${store.counts.regionLoads}`);
        assert('ram: decode missed and refilled the pool', store.counts.poolMisses > 0);
        store.destroy();
    }

    // Coalesced prefill: the same chunks queued at once run as one pass.
    {
        const store = makeExpertStore(device, d, {
            layers: [0, 1], descs, mode: 'ram', rows: CHUNKS * T_CHUNK + T_CHUNK,
            vramBytes: NEXP * per + 4 * per + 4096, ramBytes: (2 * NEXP * sets[0].desc.record_bytes) * UPLOAD_COST,
        }).build({ K });
        for (const l of [0, 1]) store.park(l, sets[l].blob);
        const r = runnerFor(device, d, w);
        r.attachExperts(store);
        const got = await drive(r, 'co', { coalesce: true });
        for (let i = 0; i < want.length; i++) {
            assert(`coalesced: job ${i} rows bit-identical`, sameBits(want[i], got[i]));
        }
        assert('coalesced: the chunks shared a pass', r.counts.coalesced >= 1,
            `coalesced=${r.counts.coalesced} chunks=${r.counts.coalescedChunks}`);
        store.destroy();
    }

    // Shared world: a budget the plain layout cannot fit (the whole-layer
    // region alone eats it), so build() auto-selects the shared layout —
    // pools and region are the same buffers, remaps carry global slot ids,
    // and every region fill clobbers cached slots that must be re-filled.
    {
        const store = makeExpertStore(device, d, {
            layers: [0, 1], descs, mode: 'ram', rows: CHUNKS * T_CHUNK + T_CHUNK,
            vramBytes: 9 * per + 256, ramBytes: (2 * NEXP * sets[0].desc.record_bytes) * UPLOAD_COST,
        }).build({ K });
        await store.checkAlloc();
        assert('shared: the layout auto-selected', store.shared === true,
            `shared=${store.shared} P=${store.P}`);
        assert('shared: P * nLayers covers the region', store.P === 4, `P=${store.P}`);
        for (const l of [0, 1]) store.park(l, sets[l].blob);
        const r = runnerFor(device, d, w);
        r.attachExperts(store);
        const got = await drive(r, 'sh');
        for (let i = 0; i < want.length; i++) {
            assert(`shared: job ${i} rows bit-identical`, sameBits(want[i], got[i]));
        }
        assert('shared: prefill chunks took the region', store.counts.regionLoads >= CHUNKS,
            `${store.counts.regionLoads}`);
        assert('shared: decode missed and refilled the pool', store.counts.poolMisses > 0,
            `misses=${store.counts.poolMisses}`);
        store.destroy();
    }

    // Disk world: a real OPFS ingest (from memory, same bytes), read back by
    // the sync-handle workers, with a T1 small enough to evict and a tiny
    // ring, so every source path runs (ring copy, T1 admit/hit, writeBuffer).
    if (navigator.storage?.getDirectory) {
        const manifest = { model: `dev-experts-${label}`, dtype: label, n_layer: 2,
                           experts: { block_00: sets[0].desc, block_01: sets[1].desc } };
        const key = expertKey(manifest);
        await removeExperts(key);                 // always a fresh copy
        const layers = new Map([[0, sets[0].desc], [1, sets[1].desc]]);
        await ingestExperts({ manifest, layers, checkpointBytes: 4096,
            source: async (file, from, size, sink) => {
                const blob = sets[file === 'layer0.experts.bin' ? 0 : 1].blob;
                for (let at = from; at < size; at += 1000) {
                    await sink(at, blob.subarray(at, Math.min(at + 1000, size)));
                }
            } });
        const reader = await OpfsExpertReader.open(layers,
            { dir: ['clusterchat-experts', key], workers: 2 });
        const store = makeExpertStore(device, d, {
            layers: [0, 1], descs, mode: 'disk', rows: CHUNKS * T_CHUNK + T_CHUNK,
            vramBytes: NEXP * per + 4 * per + 4096,
            // inflightBytes of one record: every wide prepare() reads in
            // batches of K, with a GPU wait between them (experts.js _batch).
            disk: { reader, t1Bytes: 5 * sets[0].desc.record_bytes, ringSlots: 2,
                    inflightBytes: sets[0].desc.record_bytes },
        }).build({ K });
        await store.checkAlloc();
        store.attach(0);
        store.attach(1);
        const r = runnerFor(device, d, w);
        r.attachExperts(store);
        const got = await drive(r, 'disk');
        for (let i = 0; i < want.length; i++) {
            assert(`disk: job ${i} rows bit-identical`, sameBits(want[i], got[i]));
        }
        assert('disk: the file was read', store.counts.diskReads > 0);
        assert('disk: wide passes read in batches', store.counts.regionLoads > 0
            && store._batch() === K, `batch=${store._batch()} regionLoads=${store.counts.regionLoads}`);
        assert('disk: T1 served repeat misses', store.counts.t1Hits > 0,
            `t1Hits=${store.counts.t1Hits} admits=${store.counts.t1Admits}`);
        store.destroy();
        reader.close();
        await removeExperts(key);
    } else {
        assert('disk: OPFS available', false, 'navigator.storage.getDirectory missing');
    }

    resident.destroy?.();
}

// --- DeepSeek-V4.1 MXFP4 expert offload bit-equality check ---

function dsDims() {
    const hidden = 64;
    return {
        hidden, n_heads: 2, n_kv_heads: 1, head_dim: 32, rot_dim: 16,
        ffn: 64, vocab: 33, n_pos: 64, group: 1, rms_eps: 1e-6,
        n_layer: 2, rope_theta: 10000, tied_lm_head: false,
        moe: { nExp: NEXP, K, inter: INTER, sharedInter: 32, topkProb: false },
        ds: {
            qLora: 32, oLora: 16, oGroups: 2, window: 8, compTheta: 100000,
            yarn: { factor: 4, beta_fast: 32, beta_slow: 1, mscale: 1, mscale_all_dim: 1,
                    original_max_position_embeddings: 16 },
            ratios: [0, 2], owners: [1], sources: [1], ownerOf: [-1, 1],
            index: { nh: 2, dim: 32, topk: 4 },
            cand: { bs: 2, topk: 2, source: 1 },
            hc: { n: 4, iters: 4, eps: 1e-6 },
            routeScale: 2.5, swigluLimit: 7.0,
            engram: null,
        },
    };
}

function mxfp4PartBytes(rng, rows, k) {
    const data = new Uint8Array((rows * k) / 2);
    for (let i = 0; i < data.length; i++) data[i] = Math.floor(rng() * 256);
    const scales = new Uint8Array((rows * k) / 32);
    for (let i = 0; i < scales.length; i++) scales[i] = 122 + Math.floor(rng() * 5); // 2^-5 .. 2^-1
    return { data, scales };
}

function dsExpertSet(device, rng, file) {
    const H = 64;
    const shapes = [['gate', INTER, H], ['up', INTER, H], ['down', H, INTER]];
    let off = 0;
    const slices = shapes.map(([name, rows, k]) => {
        const size = (rows * k) / 2, scales_size = (rows * k) / 32;
        const sl = { name, shape: [rows, k], dtype: 'mxfp4', offset: off, size,
                     group: 32, scales_offset: off + size, scales_size };
        off += size + scales_size;
        return sl;
    });
    const recBytes = Math.ceil(off / 256) * 256;
    const blob = new Uint8Array(NEXP * recBytes);
    for (let e = 0; e < NEXP; e++) {
        for (const sl of slices) {
            const p = mxfp4PartBytes(rng, sl.shape[0], sl.shape[1]);
            blob.set(p.data, e * recBytes + sl.offset);
            blob.set(p.scales, e * recBytes + sl.scales_offset);
        }
    }
    const tables = {};
    for (const sl of slices) {
        const data = new Uint8Array(NEXP * sl.size);
        const scales = new Uint8Array(NEXP * sl.scales_size);
        for (let e = 0; e < NEXP; e++) {
            data.set(blob.subarray(e * recBytes + sl.offset, e * recBytes + sl.offset + sl.size), e * sl.size);
            scales.set(blob.subarray(e * recBytes + sl.scales_offset,
                                     e * recBytes + sl.scales_offset + sl.scales_size), e * sl.scales_size);
        }
        tables[sl.name] = uploadMxfp4(device, data, scales);
    }
    const desc = { file, experts: NEXP, record_bytes: recBytes, align: 256,
                   size: blob.byteLength, slices };
    return { blob, tables, desc };
}

function dsWeights(device, d, rng) {
    const D = d.hidden, HD = d.head_dim, ds = d.ds, m = d.moe;
    const up = (a) => uploadF32(device, a);
    const layer = (L) => {
        const obj = {
            attn_norm: up(rand(D, rng, 0.1, 1)),
            hc_attn_fn: up(rand(4 * D * 24, rng, 0.05)),
            hc_attn_base: up(rand(24, rng, 0.1)),
            hc_attn_scale: up(rand(3, rng, 0.05, 0.1)),
            wq_a: up(rand(ds.qLora * D, rng, 0.2)),
            q_norm: up(rand(ds.qLora, rng, 0.1, 1)),
            wq_b: up(rand(d.n_heads * HD * ds.qLora, rng, 0.2)),
            wkv: up(rand(HD * D, rng, 0.2)),
            kv_norm: up(rand(HD, rng, 0.1, 1)),
            attn_sink: up(rand(d.n_heads, rng, 0.2)),
            wo_a: up(rand(ds.oGroups * ds.oLora * ((d.n_heads * HD) / ds.oGroups), rng, 0.2)),
            wo_b: up(rand(D * ds.oGroups * ds.oLora, rng, 0.2)),
            ffn_norm: up(rand(D, rng, 0.1, 1)),
            hc_ffn_fn: up(rand(4 * D * 24, rng, 0.05)),
            hc_ffn_base: up(rand(24, rng, 0.1)),
            hc_ffn_scale: up(rand(3, rng, 0.05, 0.1)),
            router: up(rand(m.nExp * D, rng, 0.5)),
            router_bias: up(rand(m.nExp, rng, 0.1)),
            shared_gate: up(rand(m.sharedInter * D, rng, 0.2)),
            shared_up: up(rand(m.sharedInter * D, rng, 0.2)),
            shared_down: up(rand(D * m.sharedInter, rng, 0.2)),
        };
        if (ds.owners.includes(L)) {
            obj.comp_wkv = up(rand(HD * D, rng, 0.2));
            obj.comp_wgate = up(rand(HD * D, rng, 0.2));
            obj.comp_norm = up(rand(HD, rng, 0.1, 1));
            obj.idx_wk = up(rand(ds.index.dim * HD, rng, 0.2));
            obj.idx_k_norm = up(rand(ds.index.dim, rng, 0.1, 1));
        }
        if (ds.sources.includes(L)) {
            obj.idx_wq_b = up(rand(ds.index.nh * ds.index.dim * ds.qLora, rng, 0.2));
            obj.idx_weights = up(rand(ds.index.nh * D, rng, 0.2));
        }
        return obj;
    };
    return {
        wte: up(rand(d.vocab * D, rng, 0.5)),
        layers: [layer(0), layer(1)],
    };
}

async function runDsMxfp4Mode(device, rows) {
    const assert = (name, ok, detail = '') => rows.push({ name: `dsv41-mxfp4: ${name}`, ok, detail });
    const d = dsDims();
    const rng = makeRng(41);
    const w = dsWeights(device, d, rng);
    const sets = [dsExpertSet(device, rng, 'ds0.experts.bin'),
                  dsExpertSet(device, rng, 'ds1.experts.bin')];
    const descs = new Map([[0, sets[0].desc], [1, sets[1].desc]]);
    const per = sets[0].desc.slices.reduce((n, sl) => n + sl.size + (sl.scales_size ?? 0), 0);

    const wResident = { wte: w.wte, layers: w.layers.map((L, i) => ({ ...L, experts: sets[i].tables })) };
    const resident = runnerFor(device, d, wResident);
    const want = await drive(resident, 'ds-res');
    assert('the resident d.ds world ran', want.length === CHUNKS + DECODES);

    // RAM world (pool churn P=2 + region overflow)
    {
        const store = makeExpertStore(device, d, {
            layers: [0, 1], descs, mode: 'ram', rows: CHUNKS * T_CHUNK + T_CHUNK,
            vramBytes: NEXP * per + 4 * per + 4096, ramBytes: (2 * NEXP * sets[0].desc.record_bytes) * UPLOAD_COST,
        }).build({ K });
        await store.checkAlloc();
        assert('ram: pool P=2', store.P === 2, `P=${store.P}`);
        for (const l of [0, 1]) store.park(l, sets[l].blob);
        const r = runnerFor(device, d, w);
        r.attachExperts(store);
        const got = await drive(r, 'ds-ram');
        for (let i = 0; i < want.length; i++) {
            assert(`ram: job ${i} rows bit-identical`, sameBits(want[i], got[i]));
        }
        assert('ram: the cut ran per offloaded layer per pass',
            store.counts.moeCuts === 2 * (CHUNKS + DECODES), `${store.counts.moeCuts}`);
        r.destroy();
    }

    // Shared world (shared pool+region buffer aliasing)
    {
        const store = makeExpertStore(device, d, {
            layers: [0, 1], descs, mode: 'ram', rows: CHUNKS * T_CHUNK + T_CHUNK,
            vramBytes: 9 * per + 256, ramBytes: (2 * NEXP * sets[0].desc.record_bytes) * UPLOAD_COST,
        }).build({ K });
        await store.checkAlloc();
        assert('shared: layout auto-selected', store.shared === true && store.P === 4,
            `shared=${store.shared} P=${store.P}`);
        for (const l of [0, 1]) store.park(l, sets[l].blob);
        const r = runnerFor(device, d, w);
        r.attachExperts(store);
        const got = await drive(r, 'ds-sh');
        for (let i = 0; i < want.length; i++) {
            assert(`shared: job ${i} rows bit-identical`, sameBits(want[i], got[i]));
        }
        r.destroy();
    }

    // Disk world (OPFS ingest + T1 + StageRing + batched region writes)
    if (navigator.storage?.getDirectory) {
        const manifest = { model: 'dev-experts-dsv41-mxfp4', dtype: 'mxfp4', n_layer: 2,
                           experts: { block_00: sets[0].desc, block_01: sets[1].desc } };
        const key = expertKey(manifest);
        await removeExperts(key);
        const layers = new Map([[0, sets[0].desc], [1, sets[1].desc]]);
        await ingestExperts({ manifest, layers, checkpointBytes: 4096,
            source: async (file, from, size, sink) => {
                const blob = sets[file === 'ds0.experts.bin' ? 0 : 1].blob;
                for (let at = from; at < size; at += 1000) {
                    await sink(at, blob.subarray(at, Math.min(at + 1000, size)));
                }
            } });
        const reader = await OpfsExpertReader.open(layers,
            { dir: ['clusterchat-experts', key], workers: 2 });
        const store = makeExpertStore(device, d, {
            layers: [0, 1], descs, mode: 'disk', rows: CHUNKS * T_CHUNK + T_CHUNK,
            vramBytes: NEXP * per + 4 * per + 4096,
            disk: { reader, t1Bytes: 5 * sets[0].desc.record_bytes, ringSlots: 2,
                    inflightBytes: sets[0].desc.record_bytes },
        }).build({ K });
        await store.checkAlloc();
        store.attach(0);
        store.attach(1);
        const r = runnerFor(device, d, w);
        r.attachExperts(store);
        const got = await drive(r, 'ds-disk');
        for (let i = 0; i < want.length; i++) {
            assert(`disk: job ${i} rows bit-identical`, sameBits(want[i], got[i]));
        }
        assert('disk: reads and T1 hits occurred',
            store.counts.diskReads > 0 && store.counts.t1Hits > 0,
            `reads=${store.counts.diskReads} t1Hits=${store.counts.t1Hits}`);
        r.destroy();
        reader.close();
        await removeExperts(key);
    } else {
        assert('disk: OPFS available', false, 'navigator.storage.getDirectory missing');
    }

    resident.destroy();
}
