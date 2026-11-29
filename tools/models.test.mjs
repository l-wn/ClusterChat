// Tests signal-models.js: which models a visitor may bring to a server by
// reference, checked before and after the server reads the source.
//
//   node tools/models.test.mjs
//
// The source is stubbed, so this needs no network: what is under test is the
// policy and the cache, not the providers (tools/hf.test.mjs has those).

import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { webcrypto } from 'node:crypto';
import { makeModelStore, openModelRef, truncateUtf8 } from '../signal-models.js';
import { setHub, setToken } from '../web/hf/repo.js';
import { dirRepo } from '../web/hf/dir-repo.js';
import { openSource, forgetSources } from '../web/model/sources.js';
import { buildFixtures } from './hf-fixture.mjs';

globalThis.crypto ??= webcrypto;    // Node 18

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};

const SHA = 'c1899de2'.repeat(5);
const REF = `hf:Qwen/Qwen3-0.6B@${SHA}:q8`;
const geometry = (m) => ({ blocks: m.n_layer, positions: m.n_layer + 2 });
const source = (ref, over = {}) => ({ ref, notice: null, warnings: [],
    manifest: async () => ({ model: 'Qwen/Qwen3-0.6B', n_layer: 28 }), ...over });

console.log('before anything is fetched');
{
    let opens = 0;
    const store = makeModelStore({ geometry, origins: ['https://models.example'],
        sources: ['hf', 'raw'], open: async (ref) => { opens++; return source(ref); } });
    const why = async (ref) => (await store.get(ref)).refuse;
    ok('a catalog-style id is not a reference', await why('qwen3.5-4b') === 'unknown model');
    ok('nor is a scheme nothing provides', await why(`s3:bucket/model@${SHA}`) === 'unknown model');
    ok('an unpinned reference is refused', /does not pin/.test(await why('hf:Qwen/Qwen3-0.6B:q8'))
        && /does not pin/.test(await why('hf:Qwen/Qwen3-0.6B@main:q8')));
    ok('a raw: URL on an origin not listed is refused', /from that address/.test(await why('raw:https://evil.example/m@0123456789abcdef:q8')));
    ok('a raw: path outside the weights directory is refused',
        /not a model this server holds/.test(await why('raw:/etc/passwd@0123456789abcdef:q8'))
        && /not a model this server holds/.test(await why('raw:/weights/../secret@0123456789abcdef:q8')));
    ok('none of those reached the source', opens === 0, `${opens} opens`);
    ok('a listed origin and a pinned hf: reference go ahead',
        (await store.get('raw:https://models.example/m@0123456789abcdef:q8')).model && (await store.get(REF)).model && opens === 2);

    const off = makeModelStore({ geometry, sources: [], open: async (ref) => source(ref) });
    ok('with no schemes allowed the feature is off', /only its own models/.test((await off.get(REF)).refuse));
    const hfOnly = makeModelStore({ geometry, open: async (ref) => source(ref) });
    ok('the default allows hf: and not raw:', (await hfOnly.get(REF)).model
        && /does not load raw: models/.test((await hfOnly.get('raw:https://models.example/m@0123456789abcdef:q8')).refuse));
}

console.log('after the source is read');
{
    const store = (open) => makeModelStore({ geometry, open });
    const got = await store(async (ref) => source(ref)).get(REF);
    ok('a model: the reference is its id and what peers are handed, with its geometry',
        got.model.id === REF && got.model.url === REF && got.model.name === 'Qwen/Qwen3-0.6B'
        && got.model.blocks === 28 && Object.isFrozen(got.model));
    const copy = await store(async () => source(`hf:Qwen/Qwen3-0.6B@${'a'.repeat(40)}:q8`)).get(REF);
    ok('a link that leads somewhere else (a copy, another commit) is refused, naming the model',
        /names a copy; the model is hf:Qwen/.test(copy.refuse));
    const odd = await store(async (ref) => source(ref, { warnings: ['family not checked'] })).get(REF);
    ok('an unverified family is let in, and marked', odd.model?.unverified === true && got.model.unverified === false, odd.refuse);
    const bad = await store(async () => { throw Object.assign(new Error('x cannot run: ' + 'y'.repeat(300)),
        { permanent: true, reasons: ['layer 0 carries tensors the forward pass ignores: ' + 'z'.repeat(300)] }); }).get(REF);
    ok('a model that cannot run is refused with its first reason, cut to fit a close frame',
        /^layer 0 carries tensors/.test(bad.refuse) && Buffer.byteLength(bad.refuse) <= 123);
}

console.log('the cache');
{
    let opens = 0, clock = 0, failing = true;
    const store = makeModelStore({ geometry, max: 2, failMs: 1000, now: () => clock,
        open: async (ref) => { opens++; await new Promise((r) => setTimeout(r, 5));
            if (failing && ref.includes('flaky')) throw new Error('socket hang up');
            return source(ref); } });
    const [a, b] = await Promise.all([store.get(REF), store.get(REF)]);
    ok('joins arriving together share one read of the source', opens === 1 && a.model === b.model);
    await store.get(REF);
    ok('and later ones read nothing', opens === 1);
    const flaky = `hf:test/flaky@${SHA}:q8`;
    ok('a failure that may be the network is an answer for now', /socket hang up/.test((await store.get(flaky)).refuse) && opens === 2);
    await store.get(flaky);
    ok('not retried at once', opens === 2);
    clock = 5000; failing = false;
    ok('but retried later, and then it loads', Boolean((await store.get(flaky)).model) && opens === 3);
    await store.get(`hf:test/third@${SHA}:q8`);
    ok('the cache is bounded', store.size() === 2);
}

console.log('a checkpoint beside the server');
{
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'cc-models-'));
    const dirs = buildFixtures(path.join(tmp, 'weights'));
    fs.writeFileSync(path.join(dirs.llama, 'tokenizer.json'), JSON.stringify({
        model: { type: 'BPE', vocab: { a: 0 }, merges: [] }, pre_tokenizer: { type: 'ByteLevel' } }));
    const src = await openModelRef('raw:/weights/llama:q8', { root: tmp });
    ok('raw:/weights/<dir> is read from disk and pins itself', /^raw:\/weights\/llama@[0-9a-f]{16}:q8$/.test(src.ref)
        && (await src.manifest()).n_layer === 2);
    const store = makeModelStore({ geometry, sources: ['raw'], root: tmp });
    const got = await store.get(src.ref);
    ok('and a visitor may name it, pinned', got.model?.url === src.ref && got.model.blocks === 2, got.refuse);
    ok('a stale fingerprint is refused', /has changed since/.test((await store.get('raw:/weights/llama@0123456789abcdef:q8')).refuse));
    fs.rmSync(tmp, { recursive: true, force: true });
}

console.log('malformed refs, manifest/geometry errors, and UTF-8 close-reason bounds');
{
    const store = makeModelStore({
        geometry, sources: ['hf', 'raw'], origins: ['https://models.example'],
        open: async (ref) => source(ref),
    });
    for (const badRef of ['hf:bad', 'hf:org/name@bad!rev', 'raw:http://[@0123456789abcdef', 'raw:not-a-url@0123456789abcdef']) {
        const res = await store.get(badRef);
        ok(`malformed ref "${badRef}" is refused without throwing`, typeof res.refuse === 'string' && res.refuse.length > 0, JSON.stringify(res));
    }

    const badManifest = makeModelStore({
        geometry,
        open: async (ref) => source(ref, { manifest: async () => { throw new Error('manifest boom'); } }),
    });
    const mr = await badManifest.get(REF);
    ok('manifest() failure is caught and returned as a refusal', /manifest boom/.test(mr.refuse) && mr.transient === true, JSON.stringify(mr));

    const badGeom = makeModelStore({
        geometry: () => { throw new Error('geometry boom'); },
        open: async (ref) => source(ref),
    });
    const gr = await badGeom.get(REF);
    ok('geometry() failure is caught and returned as a refusal', /geometry boom/.test(gr.refuse), JSON.stringify(gr));

    const emojiStore = makeModelStore({
        geometry,
        open: async () => { throw Object.assign(new Error('🔥'.repeat(50)), { permanent: true }); },
    });
    const er = await emojiStore.get(REF);
    ok('multi-byte refusal fits inside 110 UTF-8 bytes without splitting surrogate pairs',
        Buffer.byteLength(er.refuse, 'utf8') <= 110 && Buffer.from(er.refuse, 'utf8').toString('utf8') === er.refuse,
        `${Buffer.byteLength(er.refuse, 'utf8')} B`);
    const cjk = truncateUtf8('中'.repeat(60), 123);
    ok('truncateUtf8 caps 3-byte characters at <= 123 UTF-8 bytes cleanly',
        Buffer.byteLength(cjk, 'utf8') <= 123 && Buffer.from(cjk, 'utf8').toString('utf8') === cjk,
        `${Buffer.byteLength(cjk, 'utf8')} B`);
}

console.log('HF token isolation: visitor opens never inherit global hubToken or operator cache');
{
    const seenAuth = [];
    const srv = http.createServer((req, res) => {
        seenAuth.push(req.headers.authorization ?? null);
        if (req.headers.authorization !== 'Bearer op-secret') {
            res.writeHead(401);
            res.end('unauthorized');
            return;
        }
        // Minimal response for info() to prove operator token reached the hub.
        if (req.url.startsWith('/api/models/')) {
            res.writeHead(200, { 'content-type': 'application/json' });
            res.end(JSON.stringify({ sha: SHA, gated: true, private: true, siblings: [] }));
            return;
        }
        res.writeHead(404);
        res.end();
    });
    await new Promise((r) => srv.listen(0, '127.0.0.1', r));
    const { port } = srv.address();
    setHub(`http://127.0.0.1:${port}`);
    setToken('op-secret');
    try {
        let passedToken = 'unset';
        const store = makeModelStore({
            geometry,
            open: async (ref, opts) => { passedToken = opts.token; return source(ref); },
        });
        await store.get(REF);
        ok('makeModelStore explicitly passes token: null to open()', passedToken === null, String(passedToken));

        seenAuth.length = 0;
        const visitorStore = makeModelStore({ geometry });
        const v1 = await visitorStore.get(`hf:org/gated@${SHA}:q8`);
        ok('visitor open fails on gated repo and sends no Authorization header even if global hubToken is set',
            typeof v1.refuse === 'string' && seenAuth.length > 0 && seenAuth.every((a) => a === null),
            JSON.stringify({ refuse: v1.refuse, seenAuth }));

        seenAuth.length = 0;
        // Operator open with explicit token sends Authorization header.
        await openModelRef(`hf:org/gated@${SHA}:q8`, { token: 'op-secret' }).catch(() => {});
        ok('operator openModelRef with explicit token sends Authorization header',
            seenAuth.some((a) => a === 'Bearer op-secret'), JSON.stringify(seenAuth));

        seenAuth.length = 0;
        // Subsequent visitor open (token: null) still sends no Authorization header.
        await openModelRef(`hf:org/gated@${SHA}:q8`, { token: null }).catch(() => {});
        ok('subsequent unauthenticated openModelRef sends no Authorization header',
            seenAuth.length > 0 && seenAuth.every((a) => a === null), JSON.stringify(seenAuth));
    } finally {
        setToken(null);
        setHub(null);
        await new Promise((r) => srv.close(r));
    }
}

console.log('SSRF protection: MODEL_ORIGINS normalization, ref hardening, and redirect blocking');
{
    let opens = 0;
    const store = makeModelStore({
        geometry,
        sources: ['hf', 'raw'],
        origins: ['https://MODELS.EXAMPLE:443/', 'http://LOCAL.TEST:80/'],
        open: async (ref) => { opens++; return source(ref); },
    });
    ok('MODEL_ORIGINS normalizes uppercase hosts and explicit default ports',
        Boolean((await store.get('raw:https://models.example/m@0123456789abcdef:q8')).model)
        && Boolean((await store.get('raw:http://local.test/m@0123456789abcdef:q8')).model)
        && opens === 2);

    const beforeOpens = opens;
    for (const bad of [
        'raw://evil.example/m@0123456789abcdef:q8',
        'raw:https://models.example/m?foo=bar@0123456789abcdef:q8',
        'raw:https://models.example/m#frag@0123456789abcdef:q8',
        `hf:../..@${SHA}:q8`,
    ]) {
        const res = await store.get(bad);
        ok(`unsafe ref "${bad}" is refused before fetching`, typeof res.refuse === 'string' && opens === beforeOpens, JSON.stringify(res));
    }

    // End-to-end redirect SSRF test: allowlisted origin redirects to internal server on another port.
    let internalHits = 0;
    const internalSrv = http.createServer((req, res) => {
        internalHits++;
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end('{"secret":"internal"}');
    });
    await new Promise((r) => internalSrv.listen(0, '127.0.0.1', r));
    const internalPort = internalSrv.address().port;

    const allowedSrv = http.createServer((req, res) => {
        res.writeHead(302, { location: `http://127.0.0.1:${internalPort}/internal-meta` });
        res.end();
    });
    await new Promise((r) => allowedSrv.listen(0, '127.0.0.1', r));
    const allowedPort = allowedSrv.address().port;

    try {
        let badOriginErr = null;
        try { makeModelStore({ geometry, origins: ['models.example.com'] }); } catch (e) { badOriginErr = e; }
        ok('invalid MODEL_ORIGINS entry throws a clear error naming MODEL_ORIGINS and the entry',
            Boolean(badOriginErr) && /MODEL_ORIGINS/.test(badOriginErr.message) && /models\.example\.com/.test(badOriginErr.message),
            badOriginErr?.message);

        const ssrfStore = makeModelStore({
            geometry,
            sources: ['raw'],
            origins: [`http://127.0.0.1:${allowedPort}/`],
        });
        const res = await ssrfStore.get(`raw:http://127.0.0.1:${allowedPort}/m@0123456789abcdef:q8`);
        ok('3xx redirect from allowlisted origin to disallowed host/port is blocked without contacting target',
            typeof res.refuse === 'string' && /disallowed origin/.test(res.refuse) && internalHits === 0,
            JSON.stringify({ refuse: res.refuse, internalHits }));

        // Operator openModelRef (no allowedOrigins policy) follows cross-origin redirects normally (e.g. to CDN).
        await openModelRef(`raw:http://127.0.0.1:${allowedPort}/m:q8`).catch(() => {});
        ok('operator openModelRef without allowedOrigins follows cross-origin redirects',
            internalHits > 0, `internalHits=${internalHits}`);
    } finally {
        await new Promise((r) => allowedSrv.close(r));
        await new Promise((r) => internalSrv.close(r));
    }
}

console.log('Issue #17: cache bypass, dirRepo dedup/close, timeout abort & store concurrency');
{
    // 1. openSource / hfModel cache: false does not retain models in module-level Maps
    let apiHits = 0;
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'cc-m17-'));
    const dirs = buildFixtures(path.join(tmp, 'weights'));
    fs.writeFileSync(path.join(dirs.llama, 'tokenizer.json'), JSON.stringify({
        model: { type: 'BPE', vocab: { a: 0 }, merges: [] }, pre_tokenizer: { type: 'ByteLevel' },
    }));
    const hubSrv = http.createServer((req, res) => {
        if (req.url.startsWith('/api/models/')) {
            apiHits++;
            res.writeHead(200, { 'content-type': 'application/json' });
            res.end(JSON.stringify({
                sha: SHA, gated: false, private: false,
                siblings: fs.readdirSync(dirs.llama).map((f) => ({ rfilename: f })),
            }));
            return;
        }
        const m = /^\/[^/]+\/[^/]+\/resolve\/[^/]+\/(.+)$/.exec(req.url);
        if (m) {
            const p = path.join(dirs.llama, m[1]);
            if (!fs.existsSync(p)) { res.writeHead(404); res.end(); return; }
            const data = fs.readFileSync(p);
            const r = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range ?? '');
            if (r) {
                const from = Number(r[1]), to = Math.min(Number(r[2]), data.length - 1);
                res.writeHead(206, { 'content-length': to - from + 1 });
                res.end(data.subarray(from, to + 1));
                return;
            }
            res.writeHead(200, { 'content-length': data.length });
            res.end(data);
            return;
        }
        res.writeHead(404);
        res.end();
    });
    await new Promise((r) => hubSrv.listen(0, '127.0.0.1', r));
    setHub(`http://127.0.0.1:${hubSrv.address().port}`);
    forgetSources();
    try {
        const ref = `hf:test/llama@${SHA}:q8`;
        await openSource(ref, { cache: false });
        await openSource(ref, { cache: false });
        ok('openSource(..., { cache: false }) bypasses module-level opened cache', apiHits === 2, `apiHits=${apiHits}`);

        apiHits = 0;
        await openModelRef(ref);
        await openModelRef(ref);
        ok('openModelRef defaults to cache: false and does not retain Source objects', apiHits === 2, `apiHits=${apiHits}`);
    } finally {
        setHub(null);
        forgetSources();
        await new Promise((r) => hubSrv.close(r));
    }

    // 2. dirRepo deduplicates concurrent fs.promises.open calls and closes handles in openModelRef
    {
        const origOpen = fs.promises.open;
        let openCalls = 0, openHandles = 0;
        fs.promises.open = async (...args) => {
            openCalls++;
            openHandles++;
            const fh = await origOpen(...args);
            const origClose = fh.close.bind(fh);
            fh.close = async () => { openHandles--; return origClose(); };
            return fh;
        };
        try {
            const r = dirRepo(dirs.llama);
            const shard = fs.readdirSync(dirs.llama).find((f) => f.endsWith('.safetensors'));
            await Promise.all([r.range(shard, 0, 7), r.range(shard, 0, 7), r.range(shard, 0, 7)]);
            ok('dirRepo deduplicates concurrent fs.promises.open calls for the same file', openCalls === 1, `openCalls=${openCalls}`);
            await r.close();
            ok('dirRepo.close() closes all opened file handles', openHandles === 0, `openHandles=${openHandles}`);

            openHandles = 0;
            const localSrc = await openModelRef('raw:/weights/llama:q8', { root: tmp });
            ok('openModelRef closes dirRepo file handles in finally while manifest remains usable',
                openHandles === 0 && (await localSrc.manifest()).n_layer === 2, `openHandles=${openHandles}`);
        } finally {
            fs.promises.open = origOpen;
        }
    }

    // 3. openModelRef aborts in-flight requests on timeout and causes no unhandled rejections
    {
        let serverReqClosed = false;
        let unhandled = 0;
        const onUnhandled = () => { unhandled++; };
        process.on('unhandledRejection', onUnhandled);
        const hangSrv = http.createServer((req, res) => {
            req.on('close', () => { serverReqClosed = true; });
            // Intentionally hang until aborted
        });
        await new Promise((r) => hangSrv.listen(0, '127.0.0.1', r));
        const port = hangSrv.address().port;
        try {
            const err = await openModelRef(`raw:http://127.0.0.1:${port}/m:q8`, { timeoutMs: 50 }).then(() => null, (e) => e);
            await new Promise((r) => setTimeout(r, 40));
            ok('openModelRef times out cleanly, aborts in-flight fetch, and leaves no unhandled rejections',
                Boolean(err) && /did not answer in time/.test(err.message) && serverReqClosed && unhandled === 0,
                `err=${err?.message}, closed=${serverReqClosed}, unhandled=${unhandled}`);
        } finally {
            process.off('unhandledRejection', onUnhandled);
            await new Promise((r) => hangSrv.close(r));
        }
    }

    // 4. makeModelStore.get() re-enforces max on eviction race and guards replacement identity
    {
        let releaseFirst;
        const firstGate = new Promise((r) => { releaseFirst = r; });
        const store = makeModelStore({
            geometry, max: 2,
            open: async (ref) => {
                if (ref.includes('slow')) await firstGate;
                return source(ref);
            },
        });
        const slowRef = `hf:test/slow@${SHA}:q8`;
        const pSlow = store.get(slowRef);
        // Evict slowRef while it is in flight
        await store.get(`hf:test/a@${SHA}:q8`);
        await store.get(`hf:test/b@${SHA}:q8`);
        // Second caller attaches while slowRef is still in-flight? No, let's test caller awaiting hit that gets evicted:
        const pSlow2 = store.get(`hf:test/c@${SHA}:q8`);
        releaseFirst();
        await Promise.all([pSlow, pSlow2]);
        ok('makeModelStore stays bounded to max after concurrent evictions', store.size() <= 2, `size=${store.size()}`);

        // Directly exercise the evicted-hit re-insertion path: caller A & B start on r1,
        // then r2 & r3 evict r1 before A & B finish awaiting hit.result.
        let rel1;
        const gate1 = new Promise((r) => { rel1 = r; });
        const store2 = makeModelStore({
            geometry, max: 2,
            open: async (ref) => {
                if (ref.includes('r1')) await gate1;
                return source(ref);
            },
        });
        const r1 = `hf:test/r1@${SHA}:q8`;
        const p1a = store2.get(r1);
        const p1b = store2.get(r1); // hits `held.get(r1)` and awaits `hit.result`
        await store2.get(`hf:test/r2@${SHA}:q8`);
        await store2.get(`hf:test/r3@${SHA}:q8`); // evicts r1 while p1b is awaiting hit.result
        rel1();
        await Promise.all([p1a, p1b]);
        ok('re-inserting an evicted in-flight hit still enforces held.size <= max', store2.size() <= 2, `size=${store2.size()}`);

        // Concurrent retries after failMs must share one replacement entry and not clobber it
        let clock = 0, opens = 0, relRetry;
        const retryGate = new Promise((r) => { relRetry = r; });
        const store3 = makeModelStore({
            geometry, max: 4, failMs: 100, now: () => clock,
            open: async (ref) => {
                opens++;
                if (opens === 1) throw new Error('transient net');
                await retryGate;
                return source(ref);
            },
        });
        const fl = `hf:test/flaky-race@${SHA}:q8`;
        await store3.get(fl); // transient failure at clock=0
        clock = 500;
        const [rA, rB] = await Promise.all([
            store3.get(fl),
            store3.get(fl),
            (async () => { await new Promise((r) => setTimeout(r, 10)); relRetry(); })(),
        ]);
        ok('concurrent retries of an expired transient entry share one replacement without clobbering',
            opens === 2 && Boolean(rA.model) && rA.model === rB.model, `opens=${opens}`);
    }

    fs.rmSync(tmp, { recursive: true, force: true });
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
