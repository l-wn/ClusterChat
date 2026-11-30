// The disk tier's checkpoint and striping logic, in Node (no OPFS, no
// workers: the store and the byte source are injected).
//
//   node tools/expert-disk.test.mjs
//
// What matters here is resumability — a crash mid-ingest must lose at most
// one checkpoint's worth of copying, never leave torn bytes the manifest
// claims — and the read-striping math the OPFS reader splits records with.

import { createHash } from 'node:crypto';
import { ingestExperts, expertKey, expertFileName, stripeSplit, OpfsExpertReader,
         pruneLegacyExperts, EXPERT_DISK_VERSION } from '../web/model/expert-disk.js';

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};
const eq = (name, a, b) => ok(name, JSON.stringify(a) === JSON.stringify(b),
    `got ${JSON.stringify(a)}, want ${JSON.stringify(b)}`);

// An in-memory store that records the order of operations, so the tests can
// assert the data-first checkpoint discipline.
function memStore() {
    const files = new Map();        // name -> { bytes: Map(at -> len), flushed }
    const log = [];
    let manifest = null;
    return {
        files, log,
        setManifest: (m) => { manifest = m; },
        manifest: async () => manifest && JSON.parse(JSON.stringify(manifest)),
        saveManifest: async (m) => { log.push(['manifest', JSON.stringify(m.layers)]);
                                     manifest = JSON.parse(JSON.stringify(m)); },
        open: async (name, keep) => { log.push(['open', name, keep]);
                                      files.set(name, { writes: [], keep }); },
        write: async (name, at, bytes) => { log.push(['write', name, at, bytes.byteLength]);
                                            files.get(name).writes.push([at, bytes.byteLength]); },
        flush: async (name) => log.push(['flush', name]),
        close: async (name) => log.push(['close', name]),
    };
}

// A source that hands `size - from` bytes in fixed chunks.
const chunked = (chunk) => async (file, from, size, sink) => {
    for (let at = from; at < size; at += chunk) {
        await sink(at, new Uint8Array(Math.min(chunk, size - at)));
    }
};

const LAYERS = new Map([
    [0, { file: 'block_00.experts.bin', size: 1000, record_bytes: 100, experts: 10 }],
    [2, { file: 'block_02.experts.bin', size: 1000, record_bytes: 100, experts: 10 }],
]);
const MANIFEST = { model: 'tiny', dtype: 'f32', n_layer: 4,
                   experts: { block_00: LAYERS.get(0), block_02: LAYERS.get(2) } };

console.log('a fresh ingest copies every layer and checkpoints data-first');
{
    const store = memStore();
    const r = await ingestExperts({ manifest: MANIFEST, layers: LAYERS, store,
                                    source: chunked(300), checkpointBytes: 600 });
    eq('every byte written', r.wroteBytes, 2000);
    eq('nothing skipped', r.skippedBytes, 0);
    // Each layer: writes at 0/300/600/900; the 600-byte checkpoint fires
    // after the 900-write lands (since=1200... no: 300+300=600 at the second
    // write). Every manifest save must follow a flush of the same file with
    // no write between them.
    const log = store.log;
    for (let i = 0; i < log.length; i++) {
        if (log[i][0] !== 'manifest') continue;
        ok(`manifest save ${i} follows a flush`, log[i - 1][0] === 'flush',
            JSON.stringify(log.slice(i - 2, i + 1)));
    }
    const m = await store.manifest();
    eq('both layers complete in the manifest', [m.layers[0].done, m.layers[2].done],
        [1000, 1000]);
    eq('files opened at 0', store.log.filter((l) => l[0] === 'open').map((l) => l[2]), [0, 0]);
}

console.log('\na crashed ingest resumes at its last checkpoint');
{
    const store = memStore();
    // Crash after the first layer's first checkpoint (600 bytes recorded).
    let thrown = false;
    try {
        await ingestExperts({ manifest: MANIFEST, layers: LAYERS, store,
                              checkpointBytes: 600,
                              source: async (file, from, size, sink) => {
                                  await sink(0, new Uint8Array(300));
                                  await sink(300, new Uint8Array(300));   // checkpoint at 600
                                  await sink(600, new Uint8Array(300));
                                  throw new Error('yank the cord');
                              } });
    } catch { thrown = true; }
    ok('the crash surfaced', thrown);
    const m = await store.manifest();
    eq('the manifest holds the checkpoint, not the torn tail', m.layers[0].done, 600);

    // The retry resumes layer 0 at 600 — the open truncates to the keep
    // cursor, the source starts there — and layer 2 from scratch.
    store.log.length = 0;
    const sources = [];
    const r = await ingestExperts({ manifest: MANIFEST, layers: LAYERS, store,
                                    checkpointBytes: 600,
                                    source: async (file, from, size, sink) => {
                                        sources.push([file, from]);
                                        await chunked(300)(file, from, size, sink);
                                    } });
    eq('layer 0 resumed at its checkpoint', sources[0], ['block_00.experts.bin', 600]);
    eq('layer 2 started fresh', sources[1], ['block_02.experts.bin', 0]);
    eq('the resumed open truncates to the checkpoint',
        store.log.find((l) => l[0] === 'open'), ['open', expertFileName(0), 600]);
    eq('only the missing bytes were copied', r.wroteBytes, 400 + 1000);
    const m2 = await store.manifest();
    eq('everything complete after the retry', [m2.layers[0].done, m2.layers[2].done],
        [1000, 1000]);
}

console.log('\na finished ingest is a no-op; a foreign manifest starts fresh');
{
    const store = memStore();
    await ingestExperts({ manifest: MANIFEST, layers: LAYERS, store, source: chunked(500) });
    store.log.length = 0;
    const r = await ingestExperts({ manifest: MANIFEST, layers: LAYERS, store,
                                    source: chunked(500) });
    eq('everything skipped', [r.wroteBytes, r.skippedBytes], [0, 2000]);
    eq('no file was touched', store.log.filter((l) => l[0] !== 'manifest').length, 0);

    // Another checkpoint's manifest (different key) is ignored, not resumed.
    const store2 = memStore();
    store2.setManifest({ version: EXPERT_DISK_VERSION, key: 'deadbeef',
                         layers: { 0: { done: 1000 }, 2: { done: 1000 } } });
    const r2 = await ingestExperts({ manifest: MANIFEST, layers: LAYERS, store: store2,
                                     source: chunked(500) });
    eq('a foreign key re-copies everything', r2.wroteBytes, 2000);
}

console.log('\nexpertKey: stable, and sensitive to what must key a new copy');
{
    const a = expertKey(MANIFEST);
    eq('stable across calls', expertKey(MANIFEST), a);
    ok('another model keys differently', expertKey({ ...MANIFEST, model: 'other' }) !== a);
    ok('another quant keys differently', expertKey({ ...MANIFEST, dtype: 'q8' }) !== a);
    const grown = { ...MANIFEST, experts: { ...MANIFEST.experts,
        block_00: { ...MANIFEST.experts.block_00, size: 2000 } } };
    ok('another geometry keys differently', expertKey(grown) !== a);
}

console.log('\nstripeSplit: lone misses fan out, busy cuts stay whole');
{
    // One miss, 4 workers, 1 MiB record, 256 KiB floor: four stripes.
    eq('a lone miss splits across the workers',
        stripeSplit(2 ** 20, 1, 4, 256 * 1024).length, 4);
    // Four misses on four workers: one read each.
    eq('a full cut reads records whole', stripeSplit(2 ** 20, 4, 4, 256 * 1024).length, 1);
    // A record smaller than the stripe floor never splits.
    eq('a small record never splits', stripeSplit(64 * 1024, 1, 8, 256 * 1024).length, 1);
    // Stripes are 4 KiB-aligned and cover the record exactly.
    const s = stripeSplit(1000 * 1000, 1, 3, 256 * 1024);
    ok('stripes align to 4 KiB', s.slice(0, -1).every(([at, n]) => at % 4096 === 0 && n % 4096 === 0));
    eq('stripes cover the record', s.reduce((n, [, len]) => n + len, 0), 1000 * 1000);
    ok('offsets chain', s.every(([at], i) => i === 0 ? at === 0 : at === s[i - 1][0] + s[i - 1][1]));
}

console.log('\nbucket 07: SHA-256 expertKey, OPFS truncation/skip/resume safety, close-in-finally & reader fallback');
{
    // 1. SHA-256 expertKey includes slices metadata & ref, is 64-char hex, and matches node:crypto.
    const withSlices = {
        ...MANIFEST,
        experts: {
            block_00: {
                ...LAYERS.get(0),
                slices: [
                    { name: 'gate', offset: 0, size: 32, dtype: 'q8', group: 32, scales_offset: 32, scales_size: 4, shape: [1, 32] },
                    { name: 'up', offset: 36, size: 32, dtype: 'q8', group: 32, scales_offset: 68, scales_size: 4, shape: [1, 32] },
                ],
            },
        },
    };
    const k1 = expertKey(withSlices, 'hf:org/m@abc');
    const k2 = expertKey(withSlices, 'hf:org/m@def');
    const kSwappedOrder = expertKey({
        ...withSlices,
        experts: {
            block_00: { ...withSlices.experts.block_00, slices: [...withSlices.experts.block_00.slices].reverse() },
        },
    }, 'hf:org/m@abc');
    const kChangedSlice = expertKey({
        ...withSlices,
        experts: {
            block_00: {
                ...withSlices.experts.block_00,
                slices: [
                    { ...withSlices.experts.block_00.slices[0], group: 64 },
                    withSlices.experts.block_00.slices[1],
                ],
            },
        },
    }, 'hf:org/m@abc');
    ok('expertKey produces a 64-char hex SHA-256 digest', /^[0-9a-f]{64}$/.test(k1), k1);
    ok('expertKey is sensitive to source ref / baseUrl', k1 !== k2);
    ok('expertKey is sensitive to desc.slices metadata (group/offset/dtype)', k1 !== kChangedSlice);
    eq('expertKey is invariant to slice ordering', kSwappedOrder, k1);
    // Verify pure-JS SHA-256 agrees with node:crypto on an empty manifest/ref canonical string.
    const emptyKey = expertKey({ model: '', dtype: '', n_layer: 0, experts: {} }, '');
    const nodeSha = createHash('sha256').update('|::0').digest('hex');
    eq('pure-JS SHA-256 matches node:crypto', emptyKey, nodeSha);

    // 2. Truncated or non-contiguous source() throws, never marks done, and always closes handle.
    const store1 = memStore();
    let truncErr = null;
    try {
        await ingestExperts({
            manifest: MANIFEST, layers: new Map([[0, LAYERS.get(0)]]), store: store1,
            source: async (_f, _from, _size, sink) => { await sink(0, new Uint8Array(400)); },
        });
    } catch (e) { truncErr = e; }
    ok('truncated source() throws instead of marking layer complete',
        /truncated ingest/.test(truncErr?.message ?? ''), truncErr?.message);
    eq('truncated layer is NOT marked complete in manifest', (await store1.manifest())?.layers?.[0]?.done ?? 0, 0);
    ok('store.close() runs in finally even when source() fails',
        store1.log.some((l) => l[0] === 'close' && l[1] === expertFileName(0)));

    const storeGap = memStore();
    let gapErr = null;
    try {
        await ingestExperts({
            manifest: MANIFEST, layers: new Map([[0, LAYERS.get(0)]]), store: storeGap,
            source: async (_f, _from, _size, sink) => { await sink(100, new Uint8Array(100)); },
        });
    } catch (e) { gapErr = e; }
    ok('non-contiguous write (at !== cursor) throws', /non-contiguous/.test(gapErr?.message ?? ''), gapErr?.message);
    ok('store.close() runs in finally on non-contiguous error',
        storeGap.log.some((l) => l[0] === 'close' && l[1] === expertFileName(0)));

    // 2b. If store.close() throws while unwinding a source error, the original error is NOT masked;
    // if source() succeeded and store.close() throws, the close error still surfaces.
    const storeMask = memStore();
    storeMask.close = async () => { throw new Error('close exploded'); };
    let primaryErr = null;
    try {
        await ingestExperts({
            manifest: MANIFEST, layers: new Map([[0, LAYERS.get(0)]]), store: storeMask,
            source: async () => { throw new Error('primary source error'); },
        });
    } catch (e) { primaryErr = e; }
    ok('store.close() error in finally does not mask original source error',
        /primary source error/.test(primaryErr?.message ?? ''), primaryErr?.message);

    let closeErr = null;
    try {
        await ingestExperts({
            manifest: MANIFEST, layers: new Map([[0, LAYERS.get(0)]]), store: storeMask,
            source: chunked(500),
        });
    } catch (e) { closeErr = e; }
    ok('store.close() error still surfaces when ingest succeeded',
        /close exploded/.test(closeErr?.message ?? ''), closeErr?.message);

    // 2c. pruneLegacyExperts() removes orphaned 8-hex FNV-1a directories while keeping 64-hex SHA-256 ones.
    const prevNav = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    const removedDirs = [];
    const shaKey = expertKey(MANIFEST, '/weights/a');
    const fakeRoot = {
        async *keys() { yield 'deadbeef'; yield '01234567'; yield shaKey; yield 'not-a-key'; },
        async removeEntry(name) { removedDirs.push(name); },
    };
    const fakeStorageRoot = { async getDirectoryHandle() { return fakeRoot; } };
    Object.defineProperty(globalThis, 'navigator', {
        configurable: true,
        value: { storage: { getDirectory: async () => fakeStorageRoot } },
    });
    try {
        const count = await pruneLegacyExperts();
        eq('pruneLegacyExperts removes only 8-hex legacy directories', removedDirs, ['deadbeef', '01234567']);
        eq('pruneLegacyExperts returns removed count', count, 2);
    } finally {
        if (prevNav) Object.defineProperty(globalThis, 'navigator', prevNav);
        else delete globalThis.navigator;
    }

    // 3. Skip verifies actual file size via store.size(); missing/truncated file triggers re-ingest.
    const storeVerify = memStore();
    let fakeDiskSize = 1000;
    storeVerify.size = async () => fakeDiskSize;
    await ingestExperts({ manifest: MANIFEST, layers: new Map([[0, LAYERS.get(0)]]), store: storeVerify, source: chunked(500) });
    fakeDiskSize = 400; // simulate external truncation
    const rReingest = await ingestExperts({ manifest: MANIFEST, layers: new Map([[0, LAYERS.get(0)]]), store: storeVerify, source: chunked(500) });
    eq('externally truncated file is re-ingested instead of skipped', [rReingest.wroteBytes, rReingest.skippedBytes], [1000, 0]);

    // 4. Resume handles wopen returning keep: 0 (file truncated below checkpoint) AND includes ent.done in skipped when intact.
    const storeResume = memStore();
    storeResume.setManifest({ version: EXPERT_DISK_VERSION, key: expertKey(MANIFEST), layers: { 0: { done: 600 } } });
    const progressEvents = [];
    const rIntact = await ingestExperts({
        manifest: MANIFEST, layers: new Map([[0, LAYERS.get(0)]]), store: storeResume,
        source: chunked(200),
        onProgress: (p) => progressEvents.push(p),
    });
    eq('intact resume counts ent.done in skippedBytes', [rIntact.wroteBytes, rIntact.skippedBytes], [400, 600]);
    eq('intact resume progress reaches total (done === total)', progressEvents.at(-1)?.done, 1000);

    const storeReset = memStore();
    storeReset.setManifest({ version: EXPERT_DISK_VERSION, key: expertKey(MANIFEST), layers: { 0: { done: 600 } } });
    const origOpen = storeReset.open;
    storeReset.open = async (name, keep) => { await origOpen(name, keep); return { keep: 0 }; };
    const rReset = await ingestExperts({
        manifest: MANIFEST, layers: new Map([[0, LAYERS.get(0)]]), store: storeReset,
        source: chunked(500),
    });
    eq('wopen keep: 0 restarts ingest from 0 without zero-filled prefix', [rReset.wroteBytes, rReset.skippedBytes], [1000, 0]);

    // 5. WorkerRpc.call cleans up `wait` on postMessage throw; OpfsExpertReader closes extra handles on shared -> owned fallback.
    const prevWorker = globalThis.Worker;
    const workerLog = [];
    let failSecondLayerOnW1 = false;
    let throwOnNextPost = false;
    globalThis.Worker = class FakeWorker {
        constructor() { this.id = workerLog.length; workerLog.push([]); }
        postMessage(msg) {
            if (throwOnNextPost) { throwOnNextPost = false; throw new Error('DataCloneError'); }
            workerLog[this.id].push([msg.op, ...(msg.names ?? [])]);
            queueMicrotask(() => {
                if (failSecondLayerOnW1 && this.id === 1 && msg.op === 'ropen'
                    && msg.mode === 'read-only' && msg.names[0] === expertFileName(1)) {
                    this.onmessage?.({ data: { id: msg.id, ok: false, error: 'locked', name: 'NoModificationAllowedError' } });
                    return;
                }
                this.onmessage?.({ data: { id: msg.id, ok: true, sizes: [1000] } });
            });
        }
        terminate() {}
    };
    try {
        const reader = await OpfsExpertReader.open([], { dir: ['x'], workers: 2 });
        await reader.openLayer(0, LAYERS.get(0));
        eq('layer 0 opened in shared mode', reader.mode, 'shared');
        failSecondLayerOnW1 = true;
        await reader.openLayer(1, LAYERS.get(2));
        eq('layer 1 triggered fallback to owned mode', reader.mode, 'owned');
        ok('previously opened layer 0 closed on non-owner worker (w1) during shared->owned fallback',
            workerLog[1].some(([op, ...names]) => op === 'rclose' && names.includes(expertFileName(0))),
            JSON.stringify(workerLog[1]));
        eq('layer 0 assigned an explicit owner worker', reader.owner.get(expertFileName(0)), 0);

        throwOnNextPost = true;
        let pmErr = null;
        try { await reader.rpc.call(0, { op: 'read', reqs: [] }); } catch (e) { pmErr = e; }
        ok('WorkerRpc.call rejects on synchronous postMessage throw', /DataCloneError/.test(pmErr?.message ?? ''));
        eq('WorkerRpc.call cleans up wait map on postMessage throw', reader.rpc.wait.size, 0);
        eq('WorkerRpc.call restores busy counter on postMessage throw', reader.rpc.busy[0], 0);
        reader.close();
    } finally {
        if (prevWorker === undefined) delete globalThis.Worker;
        else globalThis.Worker = prevWorker;
    }
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
