// Tests unified OPFS weight caching (web/hf/opfs-cache.js +
// web/model/weight-cache.js + web/model/loader.js):
//   - cache miss → populate → cache hit (0 HTTP requests)
//   - SyncAccessHandle mid-file resume after an interrupted download
//   - streaming tensor-by-tensor uploadTensors() from OPFS handle
//   - loadNorm() reading from cached client.bin without network traffic
//   - reactive QuotaExceededError eviction + graceful incognito fallback
//   - budget not prematurely clamped by Chrome's initial 10 GiB estimate()
//
//   node tools/weight-cache.test.mjs

import { createServer } from 'node:http';
import { opfsCache, persistStorage } from '../web/hf/opfs-cache.js';
import { setWeightCache, openCachedWeight, isCacheableUrl, evictCachedWeight } from '../web/model/weight-cache.js';
import { loadFile, loadBlock, loadEmbed, loadHead, dimsFromManifest } from '../web/model/loader.js';

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};

// In-memory OPFS mock supporting SyncAccessHandle (Dedicated Worker behavior),
// optional quota failure injection, and optional Safari-mode (no createWritable).
function makeWorkerOpfs({ safariNoWritable = false, failQuotaOnce = false, failSecurity = false } = {}) {
    const dirs = new Map();
    let quotaTriggered = false;
    let persisted = false;

    const makeFileHandle = (dirMap, name) => ({
        kind: 'file',
        async getFile() {
            const rec = dirMap.get(name);
            if (!rec) throw Object.assign(new Error('NotFoundError'), { name: 'NotFoundError' });
            const snap = rec.data.slice();
            return {
                size: snap.byteLength,
                lastModified: rec.mtime,
                text: async () => new TextDecoder().decode(snap),
                slice: (lo, hi) => ({ arrayBuffer: async () => snap.slice(lo, hi).buffer }),
            };
        },
        ...(safariNoWritable ? {} : {
            async createWritable() {
                const chunks = [];
                return {
                    async write(chunk) {
                        if (failQuotaOnce && !quotaTriggered && name.includes('b.bin')) {
                            quotaTriggered = true;
                            throw Object.assign(new Error('QuotaExceededError'), { name: 'QuotaExceededError' });
                        }
                        chunks.push(chunk instanceof Uint8Array ? chunk.slice() : new TextEncoder().encode(String(chunk)));
                    },
                    async close() {
                        const total = chunks.reduce((a, c) => a + c.byteLength, 0);
                        const out = new Uint8Array(total);
                        let off = 0;
                        for (const c of chunks) { out.set(c, off); off += c.byteLength; }
                        dirMap.set(name, { data: out, mtime: Date.now() });
                    },
                    async abort() {},
                };
            },
        }),
        async createSyncAccessHandle() {
            let rec = dirMap.get(name);
            if (!rec) { rec = { data: new Uint8Array(0), mtime: Date.now(), locked: false }; dirMap.set(name, rec); }
            if (rec.locked) throw Object.assign(new Error('NoModificationAllowedError'), { name: 'NoModificationAllowedError' });
            rec.locked = true;
            let buf = rec.data.slice();
            let closed = false;
            return {
                getSize: () => buf.byteLength,
                truncate: (n) => {
                    const next = new Uint8Array(n);
                    next.set(buf.subarray(0, Math.min(n, buf.byteLength)));
                    buf = next;
                },
                write: (chunk, { at = 0 } = {}) => {
                    if (failQuotaOnce && !quotaTriggered && name.includes('b.bin')) {
                        quotaTriggered = true;
                        throw Object.assign(new Error('QuotaExceededError'), { name: 'QuotaExceededError' });
                    }
                    const src = chunk instanceof Uint8Array ? chunk : new Uint8Array(chunk);
                    const need = at + src.byteLength;
                    if (need > buf.byteLength) {
                        const next = new Uint8Array(need);
                        next.set(buf);
                        buf = next;
                    }
                    buf.set(src, at);
                    return src.byteLength;
                },
                flush: () => {
                    rec.data = buf.slice();
                    rec.mtime = Date.now();
                },
                close: () => {
                    if (!closed) {
                        closed = true;
                        rec.locked = false;
                    }
                },
            };
        },
        async move(newName) {
            const rec = dirMap.get(name);
            if (!rec) throw new Error('missing');
            dirMap.delete(name);
            dirMap.set(newName, rec);
        },
    });

    const makeDirHandle = (dirMap) => ({
        kind: 'directory',
        async getFileHandle(name, { create = false } = {}) {
            if (!dirMap.has(name) && !create) throw Object.assign(new Error('NotFound'), { name: 'NotFoundError' });
            if (!dirMap.has(name)) dirMap.set(name, { data: new Uint8Array(0), mtime: Date.now(), locked: false });
            return makeFileHandle(dirMap, name);
        },
        async removeEntry(name) { dirMap.delete(name); },
        async *entries() { for (const k of [...dirMap.keys()]) yield [k, makeFileHandle(dirMap, k)]; },
    });

    const rootHandle = {
        kind: 'directory',
        async getDirectoryHandle(name, { create = false } = {}) {
            if (!dirs.has(name) && !create) throw Object.assign(new Error('NotFound'), { name: 'NotFoundError' });
            if (!dirs.has(name)) dirs.set(name, new Map());
            return makeDirHandle(dirs.get(name));
        },
        async removeEntry(name) { dirs.delete(name); },
        async *entries() { for (const [k, m] of [...dirs.entries()]) yield [k, makeDirHandle(m)]; },
    };

    const storage = {
        async persist() { persisted = true; return true; },
        async estimate() { return { quota: 10 * 1024 ** 3 }; }, // simulates Chrome's 10 GiB fresh-origin report
        async getDirectory() {
            if (failSecurity) throw Object.assign(new Error('SecurityError'), { name: 'SecurityError' });
            return {
                async getDirectoryHandle() { return rootHandle; },
                async removeEntry() { dirs.clear(); },
            };
        },
    };
    return { dirs, storage, wasPersisted: () => persisted };
}

function makeStubGpu() {
    let live = 0;
    const device = {
        features: new Set(),
        pushErrorScope() {},
        popErrorScope: async () => null,
        createBuffer: ({ size }) => {
            live += size;
            let dead = false;
            return { size, destroy() { if (!dead) { dead = true; live -= size; } } };
        },
        queue: { writeBuffer(buf, _, data) { buf.data = Array.from(data); } },
    };
    return { device, live: () => live };
}

const prevNav = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
const installNav = (storage) => Object.defineProperty(globalThis, 'navigator', {
    value: { storage }, configurable: true,
});

try {
    console.log('1. native URL cache miss -> populate -> cache hit (0 HTTP requests)');
    {
        const mock = makeWorkerOpfs();
        installNav(mock.storage);
        const cache = opfsCache({ budget: 32 * 1024 ** 3 });
        setWeightCache(cache);

        const body = Buffer.alloc(64 * 1024);
        for (let i = 0; i < body.length; i++) body[i] = (i * 37) & 0xff;
        let hits = 0;
        const srv = createServer((_, res) => {
            hits++;
            res.writeHead(200, { 'content-length': String(body.length) });
            res.end(body);
        });
        await new Promise((r) => srv.listen(0, '127.0.0.1', r));
        const baseUrl = `http://127.0.0.1:${srv.address().port}`;

        const a = await loadFile(baseUrl, 'block_00.bin', undefined, { bytes: body.length });
        const b = await loadFile(baseUrl, 'block_00.bin', undefined, { bytes: body.length });
        ok('first call fetched over HTTP, second served from OPFS with 0 HTTP requests',
            hits === 1 && Buffer.from(a).equals(body) && Buffer.from(b).equals(body), `hits=${hits}`);
        ok('persistStorage() was requested on first write', mock.wasPersisted() === true);
        const u = await cache.usage();
        ok('usage() reports full 32 GiB budget, not clamped to Chrome 10 GiB estimate / 2',
            u.budget === 32 * 1024 ** 3 && u.bytes >= body.length, JSON.stringify(u));
        srv.close();
    }

    console.log('\n2. SyncAccessHandle mid-file resume (and Safari worker without createWritable)');
    {
        const mock = makeWorkerOpfs({ safariNoWritable: true });
        installNav(mock.storage);
        const cache = opfsCache({ budget: 1024 ** 3 });
        setWeightCache(cache);

        // Drive openResumable directly with a checkpointed interruption after chunk 1.
        const total = 1024 * 1024;
        const full = new Uint8Array(total);
        for (let i = 0; i < total; i++) full[i] = (i * 13 + 7) & 0xff;

        const w1 = await cache.openResumable('url:http://example/m', 'big.bin', total);
        ok('first openResumable starts at offset 0', w1 && w1.from === 0);
        await w1.write(0, full.subarray(0, 512 * 1024));
        await w1.flush(512 * 1024);
        await w1.abort(); // simulated tab crash / disconnect before EOF

        ok('incomplete file is NOT visible via open() before .ok',
            (await cache.open('url:http://example/m', 'big.bin', total)) === null);

        const w2 = await cache.openResumable('url:http://example/m', 'big.bin', total);
        ok('second openResumable resumes at checkpoint offset', w2 && w2.from === 512 * 1024, `from=${w2?.from}`);
        await w2.write(512 * 1024, full.subarray(512 * 1024));
        await w2.close();

        const reader = await cache.open('url:http://example/m', 'big.bin', total);
        const got = reader ? await reader.read(0, total) : null;
        ok('completed resumed file matches byte-for-byte without createWritable',
            Boolean(got) && Buffer.from(got).equals(Buffer.from(full)));
    }

    console.log('\n3. Streaming tensor-by-tensor upload & cached loadNorm (0 HTTP requests)');
    {
        const mock = makeWorkerOpfs();
        installNav(mock.storage);
        const cache = opfsCache({ budget: 1024 ** 3 });
        setWeightCache(cache);

        const V = 8, H = 4;
        const f32 = (n, at) => Buffer.from(Float32Array.from({ length: n }, (_, i) => at + i).buffer);
        const bins = {
            'client.bin': Buffer.concat([f32(V * H, 100), f32(H, 900)]),
            'lm_head.bin': f32(V * H, 500),
            'block_00.bin': Buffer.concat([
                f32(H, 1), f32(H * H, 2), f32(H * H, 3), f32(H * H, 4), f32(H * H, 5),
                f32(H, 6), f32(H * H, 7), f32(H * H, 8), f32(H * H, 9),
            ]),
        };
        const mkEntries = (specs) => {
            let off = 0;
            return specs.map(([name, shape]) => {
                const size = shape.reduce((a, b) => a * b, 1) * 4;
                const e = { name, shape, offset: off, size };
                off += size;
                return e;
            });
        };
        const manifest = {
            model: 'tiny-cached', dtype: 'f32', weight_layout: 'out_in',
            hidden: H, n_layer: 1, n_head: 1, n_kv_head: 1, head_dim: H, ffn: H, vocab: V,
            tied_lm_head: false,
            files: {
                'client.bin': mkEntries([['wte', [V, H]], ['norm', [H]]]),
                'lm_head.bin': mkEntries([['lm_head', [V, H]]]),
                'block_00.bin': mkEntries([
                    ['input_layernorm', [H]], ['q_proj', [H, H]], ['k_proj', [H, H]], ['v_proj', [H, H]],
                    ['o_proj', [H, H]], ['post_attention_layernorm', [H]],
                    ['gate_proj', [H, H]], ['up_proj', [H, H]], ['down_proj', [H, H]],
                ]),
            },
        };
        const d = dimsFromManifest(manifest);
        const reqs = [];
        const srv = createServer((req, res) => {
            const name = req.url.slice(1);
            reqs.push(name);
            const body = bins[name];
            res.writeHead(200, { 'content-length': String(body.length) });
            res.end(body);
        });
        await new Promise((r) => srv.listen(0, '127.0.0.1', r));
        const baseUrl = `http://127.0.0.1:${srv.address().port}`;

        // Cold load populates cache.
        const g1 = makeStubGpu();
        const e1 = await loadEmbed(g1.device, { baseUrl, manifest, d });
        const b1 = await loadBlock(g1.device, { baseUrl, manifest, d, index: 0 });
        const h1 = await loadHead(g1.device, { baseUrl, manifest, d });
        ok('cold load fetched client.bin, block_00.bin, lm_head.bin (loadNorm reused cached client.bin!)',
            JSON.stringify(reqs) === JSON.stringify(['client.bin', 'block_00.bin', 'lm_head.bin']),
            JSON.stringify(reqs));

        // Warm reload serves everything from OPFS via streaming handle reads (0 HTTP).
        reqs.length = 0;
        const g2 = makeStubGpu();
        const e2 = await loadEmbed(g2.device, { baseUrl, manifest, d });
        const b2 = await loadBlock(g2.device, { baseUrl, manifest, d, index: 0 });
        const h2 = await loadHead(g2.device, { baseUrl, manifest, d });
        ok('warm reload made 0 HTTP requests', reqs.length === 0, JSON.stringify(reqs));
        ok('streamed tensor upload matches cold upload byte-for-byte',
            JSON.stringify(e2.wte.data) === JSON.stringify(e1.wte.data)
            && JSON.stringify(h2.norm.data) === JSON.stringify(h1.norm.data)
            && JSON.stringify(h2.lm_head.data) === JSON.stringify(h1.lm_head.data)
            && JSON.stringify(b2.q_proj.data) === JSON.stringify(b1.q_proj.data));
        srv.close();
    }

    console.log('\n4. Reactive QuotaExceededError eviction & incognito SecurityError fallback');
    {
        // Reactive eviction: seed an older model, inject one QuotaExceededError on next write,
        // verify the old model is evicted and the new file still caches cleanly.
        const mock = makeWorkerOpfs({ failQuotaOnce: true });
        installNav(mock.storage);
        const cache = opfsCache({ budget: 1024 ** 3 });
        const wOld = await cache.create('old-model', 'a.dat', 16);
        await wOld.write(new Uint8Array(16).fill(1));
        await wOld.close();
        const wNew = await cache.create('new-model', 'b.bin', 16);
        await wNew.write(new Uint8Array(16).fill(9));
        await wNew.close();
        ok('QuotaExceededError evicts oldest model and retries write',
            (await cache.open('old-model', 'a.dat', 16)) === null
            && (await (await cache.open('new-model', 'b.bin', 16))?.read(0, 1))?.[0] === 9);

        // Incognito SecurityError: loadFile still succeeds uncached.
        const incog = makeWorkerOpfs({ failSecurity: true });
        installNav(incog.storage);
        setWeightCache(opfsCache({ budget: 1024 ** 3 }));
        const payload = Buffer.from('hello-incognito-weights!');
        const srv = createServer((_, res) => {
            res.writeHead(200, { 'content-length': String(payload.length) });
            res.end(payload);
        });
        await new Promise((r) => srv.listen(0, '127.0.0.1', r));
        const baseUrl = `http://127.0.0.1:${srv.address().port}`;
        const got = await loadFile(baseUrl, 'w.bin', undefined, { bytes: payload.length });
        ok('incognito SecurityError falls back cleanly to uncached HTTP',
            Buffer.from(got).equals(payload)
            && (await openCachedWeight(baseUrl, 'w.bin', payload.length)) === null);
        srv.close();
    }

    console.log('\n5. Relative dev paths bypass cache, evictCachedWeight clears corrupt files, worker persistStorage is safe');
    {
        const mock = makeWorkerOpfs();
        installNav(mock.storage);
        const cache = opfsCache({ budget: 1024 ** 3 });
        setWeightCache(cache);

        ok('isCacheableUrl accepts https/http and rejects relative /weights/ dev paths',
            isCacheableUrl('https://weights.clusterchat.io/qwen')
            && !isCacheableUrl('/weights/tiny-bias'));
        ok('openCachedWeight skips relative /weights/ paths',
            (await openCachedWeight('/weights/tiny-bias', 'block_00.bin', 16)) === null);

        // Seed a file and verify evictCachedWeight removes it.
        const w = await cache.create('url:https://example.test/m', 'corrupt.bin', 16);
        await w.write(new Uint8Array(16).fill(3));
        await w.close();
        ok('seeded file opens before eviction',
            (await openCachedWeight('https://example.test/m', 'corrupt.bin', 16)) !== null);
        await evictCachedWeight('https://example.test/m', 'corrupt.bin');
        ok('evictCachedWeight removes file and .ok marker',
            (await openCachedWeight('https://example.test/m', 'corrupt.bin', 16)) === null);

        // Worker realm without StorageManager.persist() returns false cleanly.
        installNav({ getDirectory: mock.storage.getDirectory });
        ok('persistStorage() returns false cleanly when absent (Dedicated Worker)',
            (await persistStorage()) === false);
    }
} finally {
    setWeightCache(null);
    if (prevNav) Object.defineProperty(globalThis, 'navigator', prevNav);
    else delete globalThis.navigator;
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
