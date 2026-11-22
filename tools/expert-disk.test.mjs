// The disk tier's checkpoint and striping logic, in Node (no OPFS, no
// workers: the store and the byte source are injected).
//
//   node tools/expert-disk.test.mjs
//
// What matters here is resumability — a crash mid-ingest must lose at most
// one checkpoint's worth of copying, never leave torn bytes the manifest
// claims — and the read-striping math the OPFS reader splits records with.

import { ingestExperts, expertKey, expertFileName, stripeSplit,
         EXPERT_DISK_VERSION } from '../web/model/expert-disk.js';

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

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
