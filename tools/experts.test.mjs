// The expert store's slot bookkeeping, on the stub GPU (no arithmetic needed:
// plan() is index math — which expert lands in which slot, which bytes each
// copy reads, and the per-row remap the kernels index with).
//
//   node tools/experts.test.mjs
//
// The store's job is to make an offloaded MoE layer compute the resident
// layer's bits: a slot holds one expert's bytes, and plan() returns a remap of
// expert ids to slot ids so moe_gus/moe_dnc run unchanged. The invariants that
// keep that correct — a step never evicts an expert it is about to read, every
// copy reads the right record bytes, the remap names the slot each routed
// expert actually occupies, T1 unmaps before the GPU copies and evicts only in
// flush, resident serving is the identity — are what this checks.

import './stub-gpu.mjs';
import { makeGpu } from './stub-gpu.mjs';
import { makeExpertStore, recordGeom, ExpertT1, StageRing, UPLOAD_COST, READ_COST,
         expertHostPlan, defaultExpertRam, setUploadCost } from '../web/model/experts.js';
import { q8Of } from '../web/model/kernels.js';
import { mxfp4Of } from '../web/model/kernels-dsv41.js';

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};
const eq = (name, a, b) => ok(name, JSON.stringify(a) === JSON.stringify(b),
    `got ${JSON.stringify(a)}, want ${JSON.stringify(b)}`);

// A tiny MoE model's dims and an f32 experts descriptor shaped like the
// manifest's: three slices in one 4 KiB-aligned record.
const d = { hidden: 16, moe: { nExp: 8, K: 2, inter: 12 } };
const DESC = {
    file: 'block_00.experts.bin', experts: 8, record_bytes: 4096, align: 4096,
    size: 8 * 4096,
    slices: [
        { name: 'gate', shape: [12, 16], dtype: 'f32', offset: 0,    size: 768 },
        { name: 'up',   shape: [12, 16], dtype: 'f32', offset: 768,  size: 768 },
        { name: 'down', shape: [16, 12], dtype: 'f32', offset: 1536, size: 768 },
    ],
};
const Q8DESC = {
    file: 'block_00.experts.bin', experts: 8, record_bytes: 4096, align: 4096,
    size: 8 * 4096,
    slices: [
        { name: 'gate', shape: [12, 16], dtype: 'q8', offset: 0, size: 192,
          group: 64, scales_offset: 192, scales_size: 48 },
        { name: 'up',   shape: [12, 16], dtype: 'q8', offset: 240, size: 192,
          group: 64, scales_offset: 432, scales_size: 48 },
        { name: 'down', shape: [16, 12], dtype: 'q8', offset: 480, size: 192,
          group: 64, scales_offset: 672, scales_size: 48 },
    ],
};
const PER = 3 * 768;                       // f32 GPU bytes per expert
const REC = DESC.record_bytes;

// A device with mapping support and a writeBuffer recorder; a fake encoder
// that keeps every copy's five arguments, so the tests can check which source
// bytes each slot fill read.
function world() {
    const gpu = makeGpu();
    const writes = [];
    gpu.device.queue.writeBuffer = (dst, off, bytes) => writes.push({ dst, off, n: bytes.byteLength });
    return { device: gpu.device, writes };
}
const enc = () => ({ moves: [], copyBufferToBuffer(src, srcOff, dst, dstOff, n) {
    this.moves.push({ src, srcOff, dst, dstOff, n });
} });

// One experts file of nExp records, each filled with its expert id.
const fileBytes = () => {
    const b = new Uint8Array(DESC.experts * REC);
    for (let e = 0; e < DESC.experts; e++) b.fill(e, e * REC, (e + 1) * REC);
    return b;
};

const storeFor = (device, opts) => makeExpertStore(device, d, {
    layers: [0], descs: new Map([[0, DESC]]), region: false, ...opts });

console.log('recordGeom reads the manifest descriptor');
{
    const g = recordGeom(DESC);
    eq('f32 per-expert GPU bytes', g.perExpert, PER);
    eq('slice offsets', [g.slices.gate.offset, g.slices.up.offset, g.slices.down.offset],
       [0, 768, 1536]);
    const q = recordGeom(Q8DESC);
    eq('q8 per-expert GPU bytes', q.perExpert, 3 * (192 + 48));
    ok('q8 slices carry scales', q.slices.down.q8 && q.slices.down.scalesOff === 672);
}

console.log('\nresident mode: the remap is the identity, nothing is copied');
{
    const { device } = world();
    const store = storeFor(device, { mode: 'resident' });
    store.park(0, { gate: { t: 1 }, up: { t: 2 }, down: { t: 3 } });
    store.build();
    const e = enc();
    const sel = new Uint32Array([3, 5, 0, 7]);        // T=2, K=2
    const { remap } = store.plan(e, 0, sel, 2, 2);
    ok('the remap is the selection itself', remap === sel);
    eq('no copies recorded', e.moves.length, 0);
    eq('the pool exposes every expert', store.pools(0).P, 8);
}

console.log('\nram mode: experts land in slots, the copies read the parked record');
{
    const { device } = world();
    // P small enough to force eviction: 4 slots, 8 experts.
    const store = storeFor(device, { mode: 'ram', vramBytes: 4 * PER + 256 * 2 * 4,
                                     ramBytes: (8 * REC) * UPLOAD_COST, rows: 256 });
    store.build({ K: 2 });
    store.park(0, fileBytes());
    eq('P is the vram budget over the per-expert size', store.pools(0).P, 4);

    // First pass routes experts {3,5,0,7}: four distinct, four free slots.
    let e = enc();
    let r = store.plan(e, 0, new Uint32Array([3, 5, 0, 7]), 2, 2).remap;
    eq('four distinct experts filled four slots', [...r],
        [slotOf(store, 3), slotOf(store, 5), slotOf(store, 0), slotOf(store, 7)]);
    eq('all four were distinct slots', new Set(r).size, 4);
    eq('four slot-fills recorded (3 slices each)', e.moves.length, 4 * 3);
    // The fill for expert 3's gate slice reads the parked buffer at its
    // record: 3*record_bytes + the slice offset.
    const park = store.parked.get(0)[0].buf;
    ok('copies read the parked buffer', e.moves.every((m) => m.src === park));
    eq("expert 3's slices read record 3", e.moves.slice(0, 3).map((m) => m.srcOff),
        [3 * REC + 0, 3 * REC + 768, 3 * REC + 1536]);
    eq('slot fills land at slot*sliceBytes', e.moves.slice(0, 3).map((m) => m.dstOff),
        [slotOf(store, 3) * 768, slotOf(store, 3) * 768, slotOf(store, 3) * 768]);

    // Second pass routes {3,5,1,2}: 3 and 5 are hits, 1 and 2 miss and must
    // evict 0 and 7 (the untouched slots), never 3 or 5 (this step's own).
    e = enc();
    r = store.plan(e, 0, new Uint32Array([3, 5, 1, 2]), 2, 2).remap;
    ok('3 and 5 kept their slots (hits)',
        slotOf(store, 3) === r[0] && slotOf(store, 5) === r[1]);
    eq('only the two misses were copied', e.moves.length, 2 * 3);
    eq('0 and 7 were evicted', [slotOf(store, 0), slotOf(store, 7)], [-1, -1]);
    eq('counts: 2 hits, 6 misses',
        [store.counts.poolHits, store.counts.poolMisses], [2, 6]);
}

console.log('\nram mode: the parked tier enforces its RAM pledge');
{
    const { device } = world();
    const store = storeFor(device, { mode: 'ram', vramBytes: 4 * PER + 4096,
                                     ramBytes: (7 * REC) * UPLOAD_COST });     // one record short
    store.build({ K: 2 });
    let threw = '';
    try { store.park(0, fileBytes()); } catch (err) { threw = err.message; }
    ok('parking past ramBytes throws', /RAM this peer lends/.test(threw), threw);
}

console.log('\nram mode: the CLI\'s own upload cost (setUploadCost) moves the guard');
{
    const browser = UPLOAD_COST;
    eq('the browser\'s cost is 2.5 by default', browser, 2.5);
    const { device } = world();
    // 8 records at 1.25x fit a pledge that refuses them at 2.5x.
    const store = storeFor(device, { mode: 'ram', vramBytes: 4 * PER + 4096, ramBytes: 8 * REC * 1.25 });
    store.build({ K: 2 });
    let threw = '';
    try { store.park(0, fileBytes()); } catch (err) { threw = err.message; }
    ok('at 2.5x the pledge is too small', /at 2\.5x/.test(threw), threw);
    setUploadCost(1.25);
    try {
        eq('the live binding follows setUploadCost', UPLOAD_COST, 1.25);
        threw = '';
        try { store.park(0, fileBytes()); } catch (err) { threw = err.message; }
        eq('at 1.25x the same pledge parks the layer', threw, '');
        eq('hostBytes charges 1.25x', store.hostBytes(), Math.round(8 * REC * 1.25));
        let bad = false;
        try { setUploadCost(0.5); } catch { bad = true; }
        ok('a cost under 1 is refused', bad && UPLOAD_COST === 1.25);
    } finally {
        setUploadCost(browser);
    }
}

console.log('\nram mode: a chunked parkWriter spans buffer segments');
{
    const { device } = world();
    device.limits.maxBufferSize = 3 * REC;     // forces 3+3+2 records per buffer
    const store = storeFor(device, { mode: 'ram', vramBytes: 2 * PER + 4096,
                                     ramBytes: (8 * REC) * UPLOAD_COST });
    store.build({ K: 2 });
    const w = store.parkWriter(0);
    const all = fileBytes();
    for (let at = 0; at < all.byteLength; at += 1000) {       // ragged chunks
        w.write(at, all.subarray(at, Math.min(at + 1000, all.byteLength)));
    }
    w.finish();
    const segs = store.parked.get(0);
    eq('segments split at record boundaries', segs.map((s) => [s.e0, s.n]),
        [[0, 3], [3, 3], [6, 2]]);
    const e = enc();
    store.plan(e, 0, new Uint32Array([4, 4, 7, 7]), 2, 2);
    ok("expert 4's copies read segment 1 at record 1",
        e.moves.slice(0, 3).every((m) => m.src === segs[1].buf)
        && e.moves[0].srcOff === 1 * REC);
    ok("expert 7's copies read segment 2 at record 1",
        e.moves.slice(3).every((m) => m.src === segs[2].buf)
        && e.moves[3].srcOff === 1 * REC + 1536 - 1536);
}

console.log('\nwithout a region, a pass needing more than P distinct experts throws');
{
    const { device } = world();
    const store = storeFor(device, { mode: 'ram', vramBytes: 2 * PER + 4096,
                                     ramBytes: (8 * REC) * UPLOAD_COST });
    store.build({ K: 2 });
    store.park(0, fileBytes());
    let threw = false;
    try { store.plan(enc(), 0, new Uint32Array([0, 1, 2, 3]), 2, 2); }
    catch { threw = true; }
    ok('P=2 cannot hold 4 distinct experts in one pass', threw);
}

console.log('\nthe region takes a pass wider than the pool');
{
    const { device } = world();
    const store = storeFor(device, { mode: 'ram', region: true,
                                     vramBytes: 2 * PER + 8 * PER + 4096,
                                     ramBytes: (8 * REC) * UPLOAD_COST });
    store.build({ K: 2 });
    store.park(0, fileBytes());
    eq('the region left P=2', store.pools(0).P, 2);
    const e = enc();
    const r = store.plan(e, 0, new Uint32Array([0, 1, 2, 3, 4, 4]), 3, 2);
    ok('a wide pass goes to the region', r.region === true && !r.remap);
    eq('five distinct experts copied (3 slices each)', e.moves.length, 5 * 3);
    ok('region copies land at the expert id',
        e.moves[0].dstOff === 0 * 768 && e.moves[3].dstOff === 1 * 768);
    eq('the pool was not touched', [...store.pool.get(0).expOf], [-1, -1]);
    const t = store.regionTables();
    ok('region tables expose every expert', t.P === 8 && t.gate && t.down);
    // A narrow pass afterwards still plans into the pool.
    const e2 = enc();
    const r2 = store.plan(e2, 0, new Uint32Array([1, 2, 1, 2]), 2, 2);
    ok('a narrow pass after a wide one uses the pool', !!r2.remap);
}

console.log('\ndisk mode: prepare reads only what plan will miss, plan lands it');
{
    const { device, writes } = world();
    const reads = [];
    const reader = { read: async (layer, e) => {
        reads.push(e);
        const b = new Uint8Array(REC).fill(e);
        return b;
    } };
    const store = storeFor(device, { mode: 'disk', vramBytes: 4 * PER + 4096,
                                     disk: { reader, t1Bytes: 2 * REC, ringSlots: 2 } });
    store.build({ K: 2 });
    store.attach(0);

    // First cut: everything misses; two land in ring slots, the rest by
    // writeBuffer. Nothing is in T1 yet (admit-on-second-miss: first misses
    // only leave ghosts, cap is 2 slots so the never-used-room rule admits 2).
    let e = enc();
    await store.prepare(0, new Uint32Array([3, 5, 0, 7]), 2, 2);
    eq('all four distinct experts were read', reads.splice(0).sort(), [0, 3, 5, 7]);
    store.plan(e, 0, new Uint32Array([3, 5, 0, 7]), 2, 2);
    ok('every miss landed (copies + writeBuffers cover 4 experts)',
        e.moves.length / 3 + writes.length / 3 === 4,
        `${e.moves.length} moves, ${writes.length} writes`);
    const admitted = store.counts.t1Admits;
    ok('T1 admitted into its never-used slots', admitted === 2, `admits=${admitted}`);

    // Second cut, same experts: pool hits, no reads, no copies.
    writes.length = 0;
    e = enc();
    await store.prepare(0, new Uint32Array([3, 5, 0, 7]), 2, 2);
    eq('nothing read on a pool hit', reads.length, 0);
    store.plan(e, 0, new Uint32Array([3, 5, 0, 7]), 2, 2);
    eq('nothing copied on a pool hit', [e.moves.length, writes.length], [0, 0]);

    // Evict 3 and 5 from the pool by routing {1,2,4,6}, then route 3 again:
    // if T1 holds it, the refill copies from a T1 slot and reads nothing.
    e = enc();
    await store.prepare(0, new Uint32Array([1, 2, 4, 6]), 2, 2);
    store.plan(e, 0, new Uint32Array([1, 2, 4, 6]), 2, 2);
    const t1HeldThree = store.t1.find(store._key(0, 3), false) >= 0;
    reads.length = 0;
    e = enc();
    await store.prepare(0, new Uint32Array([3, 3, 3, 3]), 2, 2);
    store.plan(e, 0, new Uint32Array([3, 3, 3, 3]), 2, 2);
    if (t1HeldThree) {
        eq('a T1 hit reads nothing from disk', reads.length, 0);
        ok('the refill copied from the T1 slot', e.moves.length === 3
            && e.moves.every((m) => m.src === store.t1.buf(store.t1.find(store._key(0, 3), false))));
    } else {
        ok('expert 3 was re-read (not in T1)', reads.length === 1);
    }
}

console.log('\nExpertT1: the state machine');
{
    const { device } = world();
    // cap 8, reserve clamped to min(2, cap/4) = 2, protected cap 6.
    const t1 = new ExpertT1(device, { bytes: 8 * 4096, slotBytes: 4096, reserve: 2 });
    eq('capacity in slots', t1.cap, 8);
    ok('a miss on an empty cache is admitted (never-used room)', t1.wants(1));
    const a = t1.take(1);
    ok('take hands a mapped view', !!a?.view);
    t1.commit(a.s, 1);
    ok('committed keys are found', t1.find(1) >= 0);   // and promoted to protected
    // Fill the cache.
    for (let k = 2; k <= 8; k++) { t1.wants(k); t1.commit(t1.take(k).s, k); }
    eq('cache full', t1.counts().full, 8);
    // At capacity, a first miss is refused and leaves a ghost; the second
    // miss is wanted (the credit survives a failed take).
    ok('first miss at capacity refused', !t1.wants(99));
    ok('second miss wanted (ghost credit)', t1.wants(99));
    eq('no free slot before a flush', t1.take(99), null);
    ok('the credit survives the failed take', t1.wants(99));
    // flush() refills the reserve from probation's least recent (2 and 3; 1
    // was promoted to protected by its find) and starts mapping them.
    t1.flush();
    eq('two evictions toward the reserve', t1.stats.evicts, 2);
    ok('the victims came from probation, not the protected 1', t1.find(1, false) >= 0
        && t1.find(2, false) < 0 && t1.find(3, false) < 0);
    await new Promise((r) => setTimeout(r));      // the stub's mapAsync resolves
    eq('the evicted slots are mapped free again', t1.counts().free, 2);
    ok('flush with a full reserve evicts nothing', t1.flush() === 0);
    const s = t1.take(99);
    ok('the second miss now lands', !!s);
    t1.commit(s.s, 99);
    ok('plan-time state never evicts: the slot 99 took stays out of the reserve',
        t1.counts().free === 1);
}

console.log('\nStageRing: the round contract');
{
    const { device } = world();
    const ring = new StageRing(device, { slotBytes: 4096, slots: 2 });
    const a = ring.put(new Uint8Array(4096));
    const b = ring.put(new Uint8Array(4096));
    ok('two puts fill two slots', !!a && !!b && a.buf !== b.buf);
    eq('a full ring returns null', ring.put(new Uint8Array(4096)), null);
    ring.seal();
    eq('sealed slots are unmapped (no free ones)', ring.put(new Uint8Array(4096)), null);
    ring.recycle();
    await Promise.resolve();
    await Promise.resolve();
    ok('recycled slots map free again', !!ring.put(new Uint8Array(4096)));
}

console.log('\nbytes accounting matches the geometry');
{
    const { device } = world();
    const store = makeExpertStore(device, d, {
        layers: [0, 1], descs: new Map([[0, DESC], [1, DESC]]), mode: 'ram',
        region: false, vramBytes: 2 * 5 * PER + 4096, ramBytes: (2 * 8 * REC) * UPLOAD_COST, rows: 256 });
    store.build({ K: 2 });
    for (const l of [0, 1]) store.park(l, fileBytes());
    const P = store.pools(0).P;
    eq('vram is P slots per layer plus the remap buffer',
        store.bytes.vram, 2 * P * PER + store.selSlots.size);
    eq('ram is every record of every layer', store.bytes.ram, 2 * 8 * REC);
}

console.log('\nq8 pools carry scales buffers the fills also write');
{
    const { device } = world();
    const store = makeExpertStore(device, d, {
        layers: [0], descs: new Map([[0, Q8DESC]]), mode: 'ram', region: false,
        vramBytes: 4 * 3 * 240 + 4096, ramBytes: (8 * REC) * UPLOAD_COST, rows: 256 });
    store.build({ K: 2 });
    store.park(0, fileBytes());
    ok('the pool gate table is q8 (scales attached)', !!q8Of(store.pools(0).gate));
    const e = enc();
    store.plan(e, 0, new Uint32Array([2, 2, 2, 2]), 2, 2);
    eq('one q8 expert fill is six copies (3 data + 3 scales)', e.moves.length, 6);
    eq("expert 2's gate data and scales read the record's slices",
        [e.moves[0].srcOff, e.moves[1].srcOff], [2 * REC + 0, 2 * REC + 192]);
}

// The shared layout: pools and region are the same buffers. Two layers of the
// f32 fixture; selBytes at rows=256 is 2048, so vram = 2048 + n*PER buys
// exactly n slots across both layers (sharedP = n/2 each).
const sharedStore = (device, vram, opts = {}) => makeExpertStore(device, d, {
    layers: [0, 1], descs: new Map([[0, DESC], [1, DESC]]), mode: 'ram',
    vramBytes: vram, ramBytes: (2 * 8 * REC) * UPLOAD_COST, rows: 256, ...opts });

console.log('\nshared region: the feasibility gate');
{
    const { device } = world();
    // 3 slots per layer: 3 * 2 = 6 < nExp 8 — a global slot id cannot cover
    // the region's address range.
    let threw = '';
    try { sharedStore(device, 2048 + 6 * PER, { region: 'shared' }).build({ K: 2 }); }
    catch (err) { threw = err.message; }
    ok('P * nLayers < nExp refuses the shared layout',
        /shared expert region/.test(threw), threw);
    // Neither layout fits: the plain throw names the shared shortfall too.
    threw = '';
    try { sharedStore(device, 2048 + 2 * PER).build({ K: 2 }); }
    catch (err) { threw = err.message; }
    ok('a budget fitting neither layout names both', /shared layout/.test(threw), threw);
}

console.log('\nshared region: auto-selected when the plain layout leaves P < K');
{
    const { device } = world();
    // Plain would pay an 8-expert region first and have 0 slots left; shared
    // turns the same budget into 4 slots per layer.
    const store = sharedStore(device, 2048 + 8 * PER).build({ K: 2 });
    ok('build({ K }) fell back to the shared layout', store.shared === true);
    eq('4 slots per layer, no separate region', store.P, 4);
    ok('the region reads the pool buffers', store.regionTables().gate === store.pools(0).gate
        && store.pools(0).gate === store.pools(1).gate);
    eq('vram is the one table set plus the remap buffer',
        store.bytes.vram, 2 * 4 * PER + store.selSlots.size);
}

console.log('\nshared region: the remap carries global slot ids');
{
    const { device } = world();
    const store = sharedStore(device, 2048 + 8 * PER, { region: 'shared' }).build({ K: 2 });
    for (const l of [0, 1]) store.park(l, fileBytes());
    // Layer 0 owns global slots [0, 4), layer 1 owns [4, 8).
    let e = enc();
    let r = store.plan(e, 0, new Uint32Array([3, 5, 0, 7]), 2, 2).remap;
    ok("layer 0's remap stays below its base + P", [...r].every((s) => s < 4));
    e = enc();
    r = store.plan(e, 1, new Uint32Array([3, 3, 5, 5]), 2, 2).remap;
    eq("layer 1's remap is base-offset", [...r], [4, 4, 5, 5]);
    eq("layer 1's fills land at (base + slot) * sliceBytes",
        e.moves.slice(0, 3).map((m) => m.dstOff), [4 * 768, 4 * 768, 4 * 768]);
}

console.log('\nshared region: a region fill clears the overwritten layers\' slots');
{
    const { device } = world();
    const store = sharedStore(device, 2048 + 8 * PER, { region: 'shared' }).build({ K: 2 });
    for (const l of [0, 1]) store.park(l, fileBytes());
    store.plan(enc(), 0, new Uint32Array([3, 5, 0, 7]), 2, 2);   // fills slots 0-3
    store.plan(enc(), 1, new Uint32Array([3, 3, 5, 5]), 2, 2);   // fills slots 4-5
    // A wide pass on layer 1 writes the region at expert ids 0..4 — global
    // slots 0..4: all of layer 0's range and layer 1's first slot.
    const e = enc();
    const r = store.plan(e, 1, new Uint32Array([0, 1, 2, 3, 4, 4]), 3, 2);
    ok('the wide pass took the region', r.region === true);
    ok('region copies land at the expert id',
        e.moves[0].dstOff === 0 && e.moves[3].dstOff === 768);
    eq("layer 0's cached experts are gone", [...store.pool.get(0).expOf], [-1, -1, -1, -1]);
    eq("layer 1 lost global slot 4's expert, kept slot 5's",
        [store.pool.get(1).slotOf[3], store.pool.get(1).slotOf[5]], [-1, 1]);
    // A later plan on layer 0 refills instead of trusting the stale maps.
    const misses = store.counts.poolMisses;
    const e2 = enc();
    const r2 = store.plan(e2, 0, new Uint32Array([3, 3, 5, 5]), 2, 2).remap;
    eq('layer 0 re-filled both experts', store.counts.poolMisses - misses, 2);
    eq('into fresh slots at its own base', [...r2], [0, 0, 1, 1]);
    eq('with real copies recorded', e2.moves.length, 2 * 3);
}

console.log('\nshared region: a pool fill below nExp drops region.layer');
{
    const { device } = world();
    // 5 slots per layer: layer 1 owns global slots 5..9, so 8 and 9 are the
    // tail past nExp that never aliases the region.
    const store = sharedStore(device, 2048 + 10 * PER, { region: 'shared' }).build({ K: 2 });
    for (const l of [0, 1]) store.park(l, fileBytes());
    store.plan(enc(), 0, new Uint32Array([0, 1, 2, 3, 4, 5]), 3, 2);   // wide: region holds 0
    eq('the wide pass claimed the region for layer 0', store.region.layer, 0);
    store.plan(enc(), 1, new Uint32Array([2, 2, 4, 4]), 2, 2);   // fills globals 5, 6
    eq('a fill inside the region range invalidates it', store.region.layer, -1);
    store.plan(enc(), 1, new Uint32Array([6, 6, 7, 7]), 2, 2);   // fills globals 7, 8
    store.region.layer = 0;                                      // pretend it holds layer 0
    store.plan(enc(), 1, new Uint32Array([1, 1, 1, 1]), 2, 2);   // fills global 9: tail
    eq('a tail-slot fill does not', store.region.layer, 0);
}

console.log('\nshared region, disk mode: the staged region write drops slots before plan');
{
    const { device } = world();
    const reader = { read: async (layer, e) => new Uint8Array(REC).fill(e) };
    const store = sharedStore(device, 2048 + 8 * PER, { region: 'shared', mode: 'disk',
        disk: { reader, t1Bytes: 2 * REC, ringSlots: 2 } }).build({ K: 2 });
    store.attach(0); store.attach(1);
    await store.prepare(0, new Uint32Array([3, 5, 0, 7]), 2, 2);
    store.plan(enc(), 0, new Uint32Array([3, 5, 0, 7]), 2, 2);   // layer 0 slots 0-3 full
    // A wide prepare on layer 1 writeBuffers the region at ids 0..4 BEFORE
    // plan() runs — the overwritten slots must already be dropped, or a
    // plan() on layer 0 in the same cut cycle could remap to one.
    await store.prepare(1, new Uint32Array([0, 1, 2, 3, 4, 4]), 3, 2);
    eq("layer 0's maps were cleared by prepare alone",
        [...store.pool.get(0).expOf], [-1, -1, -1, -1]);
    const r = store.plan(enc(), 1, new Uint32Array([0, 1, 2, 3, 4, 4]), 3, 2);
    ok('the wide pass then planned into the region', r.region === true);
}

console.log('\nshared region: destroy frees the one table set exactly once');
{
    const gpu = makeGpu();
    const store = sharedStore(gpu.device, 2048 + 8 * PER, { region: 'shared' }).build({ K: 2 });
    for (const l of [0, 1]) store.park(l, fileBytes());
    ok('something was allocated', gpu.allocated() > 0);
    store.destroy();
    eq('every buffer came back (no leak, no double count)', gpu.allocated(), 0);
}

console.log('\nthe host RAM plan: small, fixed, charged at real cost');
{
    const GiB = 2 ** 30, MiB = 2 ** 20;
    eq('default pledge on an 8 GiB-reported machine', defaultExpertRam(8), Math.round(0.15 * 8 * GiB));
    eq('a 2 GiB machine gets the 0.5 GiB floor', defaultExpertRam(2), 0.5 * GiB);
    eq('a huge machine gets the 2 GiB ceiling', defaultExpertRam(64), 2 * GiB);
    eq('unknown (Firefox, Safari): 1 GiB', defaultExpertRam(undefined), GiB);
    const rec = 4.8 * MiB;                                  // a Qwen3-30B-A3B record
    const p = expertHostPlan({ recBytes: rec, K: 8, ramBytes: 1.2 * GiB });
    eq('the ring is max(2K, 16) slots', p.ringSlots, 16);
    eq('reads in flight are capped at 256 MiB', p.inflightBytes, 256 * MiB);
    eq('no T1 unless asked for', p.t1Bytes, 0);
    ok('the plan fits the default pledge', !p.short && p.hostBytes <= 1.2 * GiB, `${p.hostBytes}`);
    const x = expertHostPlan({ recBytes: rec, K: 8, ramBytes: 4 * GiB, explicit: true });
    ok('an explicit pledge funds T1 with what is left, at UPLOAD_COST',
        x.t1Bytes > 0 && Math.abs(x.hostBytes - 4 * GiB) < rec * UPLOAD_COST, `${x.t1Bytes} ${x.hostBytes}`);
    const s = expertHostPlan({ recBytes: rec, K: 8, ramBytes: 10 * MiB });
    ok('a pledge under the minimum runs at the minimum, flagged',
        s.short && s.ringSlots === 8 && s.inflightBytes === 8 * rec && s.t1Bytes === 0);
}

console.log('\nprepare(): a wide pass reads in batches capped by inflightBytes');
{
    const { device, writes } = world();
    let waits = 0;
    device.queue.onSubmittedWorkDone = async () => { waits++; };
    let now = 0, peak = 0;
    const reader = { read: async (layer, e) => {
        peak = Math.max(peak, ++now);
        await new Promise((r) => setTimeout(r, 1));
        now--;
        return new Uint8Array(REC).fill(e);
    } };
    const store = makeExpertStore(device, d, { layers: [0], descs: new Map([[0, DESC]]),
        mode: 'disk', vramBytes: 8 * PER + 2 * PER + 2048,
        disk: { reader, t1Bytes: 0, ringSlots: 2, inflightBytes: 2 * REC } }).build({ K: 2 });
    store.attach(0);
    const sel = new Uint32Array([0, 1, 2, 3, 4, 5]);          // T=3, K=2: 6 distinct > P=2
    await store.prepare(0, sel, 3, 2);
    eq('at most one batch (2 records) in flight', peak, 2);
    eq('the GPU caught up between the three batches', waits, 2);
    eq('every distinct expert was written into the region (3 slices each)', writes.length, 6 * 3);
    const r = store.plan(enc(), 0, sel, 3, 2);
    ok('plan() takes the region and copies nothing more', r.region === true);
    eq('hostBytes: ring at UPLOAD_COST plus one batch at READ_COST',
        store.hostBytes(), Math.round(2 * REC * UPLOAD_COST + 2 * REC * READ_COST));
}

console.log('\nplan({ admit: false }): a warm-up never seeds T1');
{
    const { device } = world();
    const reader = { read: async (layer, e) => new Uint8Array(REC).fill(e) };
    const mk = () => {
        const s = storeFor(device, { mode: 'disk', vramBytes: 4 * PER + 4096,
            disk: { reader, t1Bytes: 8 * REC, ringSlots: 2 } });
        s.build({ K: 2 });
        s.attach(0);
        return s;
    };
    const sel = new Uint32Array([3, 5, 0, 7]);
    const warm = mk();
    await warm.prepare(0, sel, 2, 2);
    warm.plan(enc(), 0, sel, 2, 2, { admit: false });
    eq('nothing admitted from a warm-up pass', warm.counts.t1Admits, 0);
    const real = mk();
    await real.prepare(0, sel, 2, 2);
    real.plan(enc(), 0, sel, 2, 2);
    ok('the same pass from real traffic is admitted', real.counts.t1Admits > 0);
}

console.log('\nbuild(): OOM error scope stays balanced on validation and allocation throws');
{
    const { device } = world();
    let depth = 0;
    device.pushErrorScope = () => { depth++; };
    device.popErrorScope = async () => { depth--; return null; };

    // Validation throw before pushErrorScope: depth must remain 0.
    const tiny = storeFor(device, { mode: 'ram', vramBytes: 64, region: false });
    let threw = false;
    try { tiny.build({ K: 2 }); } catch { threw = true; }
    ok('validation throw rejects insufficient VRAM', threw);
    eq('validation throw never leaks an error scope', depth, 0);

    // Synchronous allocation throw after pushErrorScope: finally still pops the scope.
    const origCreate = device.createBuffer;
    let calls = 0;
    device.createBuffer = (desc) => {
        if (++calls === 2) throw new Error('boom during alloc');
        return origCreate(desc);
    };
    const broken = storeFor(device, { mode: 'ram', vramBytes: 4 * PER + 4096, region: false });
    let allocErr = null;
    try { broken.build({ K: 2 }); } catch (e) { allocErr = e; }
    device.createBuffer = origCreate;
    ok('allocation error surfaces', /boom during alloc/.test(allocErr?.message ?? ''));
    eq('allocation throw still pops the error scope', depth, 0);
}

console.log('\nprepare() with region: false rejects wide selections cleanly (no null crash)');
{
    const { device } = world();
    let reads = 0;
    const reader = { read: async (layer, e) => { reads++; return new Uint8Array(REC).fill(e); } };
    const store = storeFor(device, { mode: 'disk', vramBytes: 2 * PER + 4096, region: false,
        disk: { reader, t1Bytes: 0, ringSlots: 2 } });
    store.build({ K: 2 });
    store.attach(0);
    let err = null;
    try { await store.prepare(0, new Uint32Array([0, 1, 2, 3]), 2, 2); }
    catch (e) { err = e; }
    ok('prepare throws pool-too-small instead of null-dereferencing region',
        /too small.*no region/.test(err?.message ?? ''), err?.message);
    eq('no wasted disk reads before rejecting', reads, 0);
}

console.log('\nplan() preserves slotOf/expOf consistency if a later miss fails');
{
    const { device } = world();
    const store = storeFor(device, { mode: 'ram', vramBytes: 4 * PER + 4096,
        ramBytes: 10 * REC * UPLOAD_COST, region: false });
    store.build({ K: 2 });
    store.park(0, new Uint8Array(8 * REC));
    // Seed slots 0 and 1 with experts 0 and 1.
    store.plan(enc(), 0, new Uint32Array([0, 1]), 1, 2);
    const p = store.pool.get(0);
    const snapSlotOf = Array.from(p.slotOf);
    const snapExpOf = Array.from(p.expOf);
    const snapSteps = store.counts.steps;

    // 1. Pre-validation failure (expert 99 not parked after valid miss expert 2).
    let err1 = null;
    try { store.plan(enc(), 0, new Uint32Array([2, 99]), 1, 2); } catch (e) { err1 = e; }
    ok('missing expert fails pre-validation', /not parked/.test(err1?.message ?? ''));
    eq('slotOf untouched after pre-validation failure', Array.from(p.slotOf), snapSlotOf);
    eq('expOf untouched after pre-validation failure', Array.from(p.expOf), snapExpOf);

    // 2. Mid-loop encoder throw (first miss copies ok, second miss throws in copyBufferToBuffer).
    let copyCount = 0;
    const flakyEnc = {
        copyBufferToBuffer() {
            if (++copyCount > 3) throw new Error('encoder copy failed');
        },
    };
    let err2 = null;
    try { store.plan(flakyEnc, 0, new Uint32Array([2, 3]), 1, 2); } catch (e) { err2 = e; }
    ok('mid-loop encoder throw surfaces', /encoder copy failed/.test(err2?.message ?? ''));
    eq('slotOf rolled back when discarded encoder threw mid-plan', Array.from(p.slotOf), snapSlotOf);
    eq('expOf rolled back when discarded encoder threw mid-plan', Array.from(p.expOf), snapExpOf);
    eq('steps counter rolled back', store.counts.steps, snapSteps);
}

console.log('\nparkWriter.abort(): destroys upload buffers and restores parkedBytes');
{
    const { device } = world();
    let destroyed = 0;
    const origCreate = device.createBuffer;
    device.createBuffer = (desc) => {
        const b = origCreate(desc);
        const origDestroy = b.destroy.bind(b);
        b.destroy = () => { destroyed++; origDestroy(); };
        return b;
    };
    device.limits = { maxBufferSize: 3 * REC };
    const store = storeFor(device, { mode: 'ram', vramBytes: 4 * PER + 4096,
        ramBytes: 10 * REC * UPLOAD_COST, region: false });
    const w = store.parkWriter(0);
    eq('parkedBytes accounts for allocated segments', store.parkedBytes, 8 * REC);
    w.write(0, new Uint8Array(REC));
    w.abort();
    w.abort(); // idempotent
    eq('abort destroys all 3 segment buffers once', destroyed, 3);
    eq('abort restores parkedBytes to 0', store.parkedBytes, 0);
    ok('layer is not registered as parked after abort', !store.parked.has(0));
    let postWriteErr = false;
    try { w.write(0, new Uint8Array(4)); } catch { postWriteErr = true; }
    ok('write after abort throws', postWriteErr);
}

console.log('\nExpertT1: small capacities (1..3) still reserve >= 1 and evict in flush()');
{
    const { device } = world();
    for (const cap of [1, 2, 3]) {
        const t1 = new ExpertT1(device, { bytes: cap * 4096, slotBytes: 4096, reserve: 16 });
        ok(`cap=${cap} clamps reserve >= 1`, t1.reserve >= 1, `reserve=${t1.reserve}`);
        for (let k = 0; k < cap; k++) {
            const s = t1.take(k);
            t1.commit(s.s, k);
        }
        const evicted = t1.flush();
        ok(`cap=${cap} evicts when full`, evicted >= 1, `evicted=${evicted}`);
        t1.destroy();
    }
}

console.log('\nMXFP4 expert records: data + e8m0 scale copies, region writes, and 4 GiB binding caps');
{
    const FP4DESC = {
        file: 'block_00.experts.bin', experts: 8, record_bytes: 4096, align: 4096,
        size: 8 * 4096,
        slices: [
            { name: 'gate', shape: [32, 32], dtype: 'mxfp4', offset: 0, size: 512,
              group: 32, scales_offset: 512, scales_size: 32 },
            { name: 'up',   shape: [32, 32], dtype: 'mxfp4', offset: 544, size: 512,
              group: 32, scales_offset: 1056, scales_size: 32 },
            { name: 'down', shape: [32, 32], dtype: 'mxfp4', offset: 1088, size: 512,
              group: 32, scales_offset: 1600, scales_size: 32 },
        ],
    };
    const fp4Per = 3 * (512 + 32);
    const g = recordGeom(FP4DESC);
    eq('mxfp4 per-expert GPU bytes include e8m0 scales', g.perExpert, fp4Per);
    ok('mxfp4 slice metadata set', g.slices.gate.mxfp4 && g.slices.gate.group === 32);

    // RAM pool + region copies copy both nibbles and e8m0 scales, and destroy() frees everything.
    {
        const gpu = makeGpu();
        const store = makeExpertStore(gpu.device, d, {
            layers: [0], descs: new Map([[0, FP4DESC]]), mode: 'ram', region: true,
            vramBytes: (2 + 8) * fp4Per + 256, ramBytes: 8 * 4096 * UPLOAD_COST, rows: 16,
        }).build({ K: 2 });
        eq('mxfp4 P is 2', store.P, 2);
        eq('mxfp4 store allocates exact pool + region + selSlots bytes', gpu.allocated(), store.bytes.vram);
        ok('mxfp4 pool slice carries mxfp4Of scales buffer', !!mxfp4Of(store.pools(0).gate)?.scales);
        store.park(0, fileBytes());
        const e1 = enc();
        store.plan(e1, 0, new Uint32Array([3, 5]), 1, 2);
        eq('mxfp4 pool fill copies data + scales for 2 experts (2 * 3 * 2 = 12 moves)', e1.moves.length, 12);
        const e2 = enc();
        const wide = store.plan(e2, 0, new Uint32Array([0, 1, 2, 3]), 2, 2);
        eq('mxfp4 wide pass uses region and copies data + scales (4 * 3 * 2 = 24 moves)',
            [wide.region, e2.moves.length], [true, 24]);
        store.destroy();
        eq('mxfp4 destroy frees every GPU buffer (including mxfp4 scales)', gpu.allocated(), 0);
    }

    // Disk region writeBuffer lands both data and e8m0 scales.
    {
        const { device, writes } = world();
        const reader = { read: async (_l, e) => new Uint8Array(4096).fill(e) };
        const store = makeExpertStore(device, d, {
            layers: [0], descs: new Map([[0, FP4DESC]]), mode: 'disk', region: true,
            vramBytes: (2 + 8) * fp4Per + 256, rows: 16,
            disk: { reader, t1Bytes: 0, ringSlots: 2 },
        }).build({ K: 2 });
        store.attach(0);
        await store.prepare(0, new Uint32Array([0, 1, 2, 3]), 2, 2);
        eq('mxfp4 disk region prepare writes data + scales per expert (4 * 3 * 2 = 24 writes)',
            writes.length, 24);
        store.destroy();
    }

    // maxStorageBufferBindingSize caps plainP and sharedP so no table exceeds binding limits.
    {
        const { device } = world();
        // Max slice is 512 B; allow at most 6 slots per storage buffer (< nExp=8).
        device.limits = { maxBufferSize: 6 * 512, maxStorageBufferBindingSize: 6 * 512 };
        const store = makeExpertStore(device, d, {
            layers: [0, 1], descs: new Map([[0, FP4DESC], [1, FP4DESC]]), mode: 'ram', region: true,
            vramBytes: 100 * fp4Per, ramBytes: 16 * 4096 * UPLOAD_COST, rows: 16,
        }).build({ K: 2 });
        eq('binding limit caps plainP to 6 slots and skips impossible 8-slot region',
            [store.P, store.region], [6, null]);
        store.destroy();
    }
}

function slotOf(store, e) {
    return store.pool.get(0).slotOf[e];
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
