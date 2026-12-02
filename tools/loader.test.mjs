// Tests weight downloading against a real HTTP server in Node.
//
//   node tools/loader.test.mjs
//
// A download usually fails in the streamed body, not the request, so the retry
// must cover the body. The cases: a server that cuts a response short, one
// that ignores Range, one that fails intermittently, and one that goes silent,
// which needs a deadline because `fetch` then neither settles nor rejects.

import { createServer } from 'node:http';
import { loadFile } from '../web/model/loader.js';

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};

// A deterministic body, large enough to span several 8 MiB chunks.
const SIZE = 20 * 1024 * 1024;
const BODY = Buffer.alloc(SIZE);
for (let i = 0; i < SIZE; i++) BODY[i] = (i * 2654435761) >>> 24;

// `behave` decides how each request is answered, so a test can make the
// server unreliable.
function serve(behave) {
    const server = createServer((req, res) => {
        const verdict = behave(req);
        if (verdict === 'silent') {
            // Correct headers, a few bytes, then nothing: no more data, no
            // FIN, no RST. The status is always 200 because nothing reads past
            // the stall. The socket is left open; closeAllConnections() ends it.
            res.writeHead(200, { 'content-length': String(SIZE) });
            res.write(BODY.subarray(0, 1024));
            return;
        }
        if (verdict === 'deaf') {
            // No headers either: the request is accepted and never answered.
            return;
        }
        if (verdict === 'cut') {
            // Correct headers, a short body, then the connection is dropped.
            res.writeHead(206, { 'content-range': `bytes 0-${SIZE - 1}/${SIZE}`,
                                 'content-length': String(SIZE) });
            res.write(BODY.subarray(0, 1024));
            res.socket.destroy();
            return;
        }
        if (verdict === 'fail') {
            res.writeHead(503);
            res.end();
            return;
        }
        const range = verdict === 'ignore-range' ? null : req.headers.range;
        if (!range) {
            res.writeHead(200, { 'content-length': String(SIZE) });
            res.end(BODY);
            return;
        }
        const [from, to] = range.replace('bytes=', '').split('-').map(Number);
        const end = Math.min(to, SIZE - 1);
        const slice = BODY.subarray(from, end + 1);
        res.writeHead(206, {
            // 'hidden': what a browser shows a page when the server's CORS
            // policy does not expose Content-Range.
            ...(verdict !== 'hidden' && { 'content-range': `bytes ${from}-${end}/${SIZE}` }),
            'content-length': String(slice.length),
        });
        res.end(slice);
    });
    return new Promise((r) => server.listen(0, '127.0.0.1',
        () => r({ server, url: `http://127.0.0.1:${server.address().port}` })));
}

const identical = (buf) => Buffer.from(buf).equals(BODY);

console.log('\nloadFile: the happy path is one cacheable request');
{
    let requests = 0, ranged = 0;
    const { server, url } = await serve((req) => {
        requests++;
        if (req.headers.range) ranged++;
        return 'ok';
    });
    const buf = await loadFile(url, 'w.bin');
    ok('the whole file arrives byte-for-byte', identical(buf));
    ok('in a single request', requests === 1, `made ${requests}`);
    // The browser and Cloudflare's edge cache a 200 but do not cache a 206 the
    // same way, so the normal path must not send Range.
    ok('with no Range header, so the response is cacheable', ranged === 0,
        `${ranged} ranged requests`);
    server.close();
}

console.log('\nloadFile: a server that ignores Range');
{
    const { server, url } = await serve(() => 'ignore-range');
    const buf = await loadFile(url, 'w.bin');
    ok('falls back to the whole body it was sent', identical(buf));
    server.close();
}

console.log('\nloadFile: a body that dies mid-stream (the QUIC failure)');
{
    // Fails the first two attempts of every range, then succeeds. This only
    // completes if the retry covers the body.
    const seen = new Map();
    const { server, url } = await serve((req) => {
        const k = req.headers.range ?? 'all';
        const n = (seen.get(k) ?? 0) + 1;
        seen.set(k, n);
        return n <= 2 ? 'cut' : 'ok';
    });
    const buf = await loadFile(url, 'w.bin');
    ok('falls back to ranges and still reassembles correctly', identical(buf));
    ok('and it really did fail first', [...seen.values()].some((n) => n > 2));
    server.close();
}

console.log('\nloadFile: Content-Range not exposed by CORS');
{
    // The whole-file GET fails, so the ranged path runs, and no range shows
    // its Content-Range. The manifest's size stands in for it.
    const { server, url } = await serve((req) => req.headers.range ? 'hidden' : 'fail');
    const buf = await loadFile(url, 'w.bin', undefined, { bytes: SIZE });
    ok('the manifest size is used and the file reassembles', identical(buf));
    let threw = null;
    try { await loadFile(url, 'w.bin'); } catch (e) { threw = e; }
    ok('without a manifest size it still says why',
        /usable Content-Range/.test(threw?.message ?? ''), `${threw?.message}`);
    server.close();
}

console.log('\nloadFile: a failure that never clears');
{
    const { server, url } = await serve(() => 'cut');
    let threw = null;
    try { await loadFile(url, 'w.bin'); } catch (e) { threw = e; }
    ok('gives up rather than looping forever', threw !== null,
        `got ${threw}`);
    server.close();
}

console.log('\nloadFile: a 404 is not retried');
{
    const server = createServer((_, res) => { res.writeHead(404); res.end(); });
    await new Promise((r) => server.listen(0, '127.0.0.1', r));
    const url = `http://127.0.0.1:${server.address().port}`;
    const t0 = Date.now();
    let threw = null;
    try { await loadFile(url, 'missing.bin'); } catch (e) { threw = e; }
    ok('a 404 throws', threw !== null);
    ok('and does so immediately, without backing off', Date.now() - t0 < 700,
        `took ${Date.now() - t0}ms`);
    server.close();
}

// A connection that goes silent mid-body leaves `fetch` neither settling nor
// rejecting, so without a deadline the whole-file GET never throws and the
// resumable ranged path in its `catch` is never reached.
console.log('\nloadFile: a connection that goes silent');
{
    // Silent on the whole-file GET, answering ranges normally.
    let silenced = 0;
    const { server, url } = await serve((req) => {
        if (req.headers.range) return 'ok';
        silenced++;
        return 'silent';
    });
    const t0 = Date.now();
    const buf = await loadFile(url, 'w.bin', undefined, { stallMs: 150 });
    ok('the stalled whole-file GET is abandoned rather than awaited forever',
        Date.now() - t0 < 5000, `took ${Date.now() - t0}ms`);
    ok('and it really did go silent first', silenced > 0);
    ok('the ranged path then reassembles the file byte-for-byte', identical(buf));
    server.closeAllConnections();
    server.close();
}
{
    // Every range goes silent on its first attempt and answers on its second,
    // so this finishes only if the deadline covers the ranged path too: an
    // 8 MiB chunk stalls the same way a whole file does.
    const seen = new Map();
    const { server, url } = await serve((req) => {
        const n = (seen.get(req.headers.range) ?? 0) + 1;
        seen.set(req.headers.range, n);
        return n === 1 ? 'silent' : 'ok';
    });
    const buf = await loadFile(url, 'w.bin', undefined,
        { bytes: 200 * 1024 * 1024, stallMs: 150 });
    ok('a stalled range aborts, retries and resumes', identical(buf));
    ok('and every range really did stall once',
        seen.size === 3 && [...seen.values()].every((n) => n === 2), `${[...seen]}`);
    server.closeAllConnections();
    server.close();
}
{
    // A timeout must not be marked permanent: loadFile rethrows a permanent
    // error without falling back, so the download would be abandoned instead of
    // retried. The retries happening at all, and the error being the timeout
    // rather than a 4xx, is what shows it is not marked permanent.
    const { server, url } = await serve(() => 'silent');
    let threw = null;
    try { await loadFile(url, 'w.bin', undefined, { stallMs: 100, retries: 1 }); }
    catch (e) { threw = e; }
    ok('a server silent on everything gives up rather than hanging', threw !== null);
    ok('and says why', /no data for 100ms/.test(threw?.message ?? ''), `${threw?.message}`);
    server.closeAllConnections();
    server.close();
}
{
    // The deadline covers the headers too: a static file whose response has
    // not started is as dead as one that stops mid-body.
    const { server, url } = await serve(() => 'deaf');
    let threw = null;
    try { await loadFile(url, 'w.bin', undefined, { stallMs: 100, retries: 0 }); }
    catch (e) { threw = e; }
    ok('a request that is never answered at all also times out',
        /no data for 100ms/.test(threw?.message ?? ''), `${threw?.message}`);
    server.closeAllConnections();
    server.close();
}

// A whole-file GET cannot resume, so a stall on one discards every byte it had
// downloaded. Above loader.js's WHOLE_MAX the ranged path is taken from the
// start, and the browser cache the whole-file path exists for does not reliably
// store a body that big.
console.log('\nloadFile: a file too big to risk a non-resumable attempt on');
{
    let bare = 0, ranged = 0;
    const { server, url } = await serve((req) => {
        if (req.headers.range) ranged++; else bare++;
        return 'ok';
    });
    const buf = await loadFile(url, 'w.bin', undefined, { bytes: 200 * 1024 * 1024 });
    ok('is fetched correctly', identical(buf));
    ok('without one request that could not have resumed', bare === 0, `${bare} bare GETs`);
    ok('in 8 MiB ranges', ranged === 3, `${ranged} ranged requests`);
    server.close();
}
{
    // Below that threshold, and when the manifest gives no size, the file is
    // taken in one cacheable 200.
    for (const opts of [{ bytes: SIZE }, {}, undefined]) {
        let requests = 0, ranged = 0;
        const { server, url } = await serve((req) => {
            requests++;
            if (req.headers.range) ranged++;
            return 'ok';
        });
        const buf = await loadFile(url, 'w.bin', undefined, opts);
        ok(`bytes=${opts?.bytes ?? 'unknown'} still takes one cacheable request`,
            identical(buf) && requests === 1 && ranged === 0,
            `${requests} requests, ${ranged} ranged`);
        server.close();
    }
}

// The whole-file path reads its body chunk by chunk, so it drives the progress
// callback as the ranged path does.
console.log('\nloadFile: progress while the whole file streams in');
{
    const { server, url } = await serve(() => 'ok');
    const seen = [];
    const buf = await loadFile(url, 'w.bin', (b, t) => seen.push([b, t]));
    ok('the whole-file GET reports progress too', seen.length > 0, `${seen.length} callbacks`);
    ok('against the real total, ending at the file length',
        seen.at(-1)?.[0] === SIZE && seen.every(([, t]) => t === SIZE), `${seen.at(-1)}`);
    ok('never past it, and the buffer is still exact',
        seen.every(([b]) => b <= SIZE) && identical(buf));
    server.close();
}

// The two ends of the model. An untied checkpoint has two vocabulary-sized
// tables, and each end reads one: position 0 the embedding, the last position
// the LM head. Each end must upload only its own table, and a peer that grows
// into its second end must not upload a table again.
console.log('\nloadEmbed / loadHead: each end uploads only the table it reads');
{
    const { loadEmbed, loadHead, loadClient } = await import('../web/model/loader.js');
    const V = 8, H = 4;
    const d = { vocab: V, hidden: H, tied_lm_head: false };
    const f32 = (n, at) => Buffer.from(Float32Array.from({ length: n }, (_, i) => at + i).buffer);
    const bins = { 'client.bin': Buffer.concat([f32(V * H, 100), f32(H, 900)]),
                   'lm_head.bin': f32(V * H, 500) };
    const manifest = { model: 'ends', dtype: 'f32', files: {
        'client.bin': [{ name: 'wte', shape: [V, H], offset: 0, size: V * H * 4 },
                       { name: 'norm', shape: [H], offset: V * H * 4, size: H * 4 }],
        'lm_head.bin': [{ name: 'lm_head', shape: [V, H], offset: 0, size: V * H * 4 }] } };

    // A stub device that keeps the buffers it is given and counts live ones.
    const gpu = () => {
        let live = 0;
        const device = {
            features: new Set(),
            pushErrorScope() {}, popErrorScope: async () => null,
            createBuffer: ({ size }) => {
                live += size;
                return { size, destroy() { live -= size; } };
            },
            queue: { writeBuffer(buf, _, data) { buf.data = Array.from(data); } },
        };
        return { device, live: () => live };
    };
    const serveBins = (ranges = true) => {
        const got = [];
        const server = createServer((req, res) => {
            const body = bins[req.url.slice(1)];
            const range = ranges ? req.headers.range : null;
            got.push(req.url.slice(1) + (req.headers.range ? ' ' + req.headers.range : ''));
            if (!range) { res.writeHead(200); res.end(body); return; }
            const [from, to] = range.replace('bytes=', '').split('-').map(Number);
            res.writeHead(206, { 'content-range': `bytes ${from}-${to}/${body.length}` });
            res.end(body.subarray(from, to + 1));
        });
        return new Promise((r) => server.listen(0, '127.0.0.1',
            () => r({ server, got, baseUrl: `http://127.0.0.1:${server.address().port}` })));
    };
    const TABLE = V * H * 4, NORM = Math.max(H * 4, 16);

    {
        const { server, got, baseUrl } = await serveBins();
        const g = gpu();
        const e = await loadEmbed(g.device, { baseUrl, manifest, d });
        ok('the embedding is wte and the norm that shares its file', e.wte && e.norm && !e.lm_head);
        ok('fetched from client.bin alone', got.join() === 'client.bin', `${got}`);
        ok('and it reports the bytes it put on the GPU',
            e.bytes === TABLE + H * 4 && g.live() === TABLE + NORM, `${e.bytes}, live ${g.live()}`);

        // The same peer growing into the head: the norm is already loaded.
        got.length = 0;
        const h = await loadHead(g.device, { baseUrl, manifest, d, have: e });
        ok('a peer holding the embedding fetches only lm_head.bin for the head',
            got.join() === 'lm_head.bin', `${got}`);
        ok('and shares the norm it has', h.norm === e.norm && h.bytes === TABLE);
        ok('so both ends are two tables, not four', g.live() === 2 * TABLE + NORM, `${g.live()}`);
        server.close();
    }
    {
        const { server, got, baseUrl } = await serveBins();
        const g = gpu();
        const h = await loadHead(g.device, { baseUrl, manifest, d });
        ok('a head-only peer has the norm and the LM head, and no embedding',
            h.norm && h.lm_head && !h.wte);
        ok('the norm comes as a range, not as the table beside it',
            got[0] === `client.bin bytes=${TABLE}-${TABLE + H * 4 - 1}`, `${got}`);
        ok('and is the right four floats', h.norm.data.join() === '900,901,902,903', `${h.norm.data}`);
        ok('one table on the GPU', g.live() === TABLE + NORM && h.bytes === TABLE + H * 4);

        // Growing down into the embedding later adds wte and no second norm.
        const e = await loadEmbed(g.device, { baseUrl, manifest, d, have: h });
        ok('growing into the embedding adds only wte', e.wte && !e.norm && e.bytes === TABLE);
        server.close();
    }
    {
        const { server, baseUrl } = await serveBins(false);
        const g = gpu();
        const h = await loadHead(g.device, { baseUrl, manifest, d });
        ok('a server that ignores Range still yields the right norm',
            h.norm.data.join() === '900,901,902,903' && g.live() === TABLE + NORM, `${h.norm.data}`);
        server.close();
    }
    {
        const { server, got, baseUrl } = await serveBins();
        const g = gpu();
        const tied = { ...d, tied_lm_head: true };
        const e = await loadEmbed(g.device, { baseUrl, manifest, d: tied });
        got.length = 0;
        const h = await loadHead(g.device, { baseUrl, manifest, d: tied, have: e });
        ok('a tied head is the embedding it already holds: nothing fetched, nothing uploaded',
            got.length === 0 && h.bytes === 0 && h.wte === e.wte && g.live() === TABLE + NORM);
        const c = await loadClient(gpu().device, { baseUrl, manifest, d });
        ok('loadClient still loads everything, and says how much',
            c.wte && c.norm && c.lm_head && c.bytes === 2 * TABLE + H * 4, `${c.bytes}`);
        server.close();
    }
}

console.log('\nbucket 07: loader bounds, HC weights, partial-failure cleanup, range edge cases & linear gating');
{
    const {
        loadClient, loadHead, loadWeights, loadFileInto,
        uploadExpertRecords, dimsFromManifest, checkManifest,
    } = await import('../web/model/loader.js');

    const gpu = () => {
        let live = 0;
        const device = {
            features: new Set(),
            pushErrorScope() {}, popErrorScope: async () => null,
            createBuffer: ({ size }) => {
                live += size;
                let dead = false;
                return { size, destroy() { if (!dead) { dead = true; live -= size; } } };
            },
            queue: { writeBuffer(buf, _, data) { buf.data = Array.from(data); } },
        };
        return { device, live: () => live };
    };

    // 1. dimsFromManifest / checkManifest linear gating.
    {
        const indexedHybrid = {
            hidden: 8, n_layer: 2, n_head: 2, n_kv_head: 2, head_dim: 4, ffn: 16, vocab: 16,
            weight_layout: 'out_in', layer_types: ['full_attention', 'indexed_attention'],
            indexer: { n_heads: 1, head_dim: 4, budget: 4, ratio: 2 },
        };
        const dIdx = dimsFromManifest(indexedHybrid);
        ok('full_attention + indexed_attention hybrid does not populate d.linear', dIdx.linear === undefined);
        ok('checkManifest passes for full_attention + indexed_attention hybrid',
            checkManifest(indexedHybrid, dIdx).length === 0, JSON.stringify(checkManifest(indexedHybrid, dIdx)));

        const allLinear = {
            hidden: 8, n_layer: 2, n_head: 2, n_kv_head: 2, head_dim: 4, ffn: 16, vocab: 16,
            weight_layout: 'out_in', layer_types: ['linear_attention', 'linear_attention'],
            linear_num_key_heads: 2, linear_num_value_heads: 4,
            linear_key_head_dim: 4, linear_value_head_dim: 4, linear_conv_kernel_dim: 4,
        };
        const dLin = dimsFromManifest(allLinear);
        ok('uniform all-linear_attention model populates d.linear', dLin.linear?.nV === 4 && dLin.linear?.group === 2);
        ok('checkManifest validates linear heads even when uniform linear_attention',
            checkManifest({ ...allLinear, linear_num_value_heads: 3 }).some((p) => p.includes('not divisible')));
    }

    // 2. loadFile() & loadFileInto() HTTP 200 / oversized 206 edge cases.
    {
        // Server returns 206 on range 0, then 200 (whole body) on range 1.
        const small = Buffer.alloc(10 * 1024 * 1024, 0xab);
        let reqs = 0;
        const s200 = createServer((req, res) => {
            reqs++;
            if (!req.headers.range) { res.writeHead(503); res.end(); return; }
            if (reqs === 2) {
                const slice = small.subarray(0, 8 * 1024 * 1024);
                res.writeHead(206, { 'content-range': `bytes 0-${slice.length - 1}/${small.length}`,
                                     'content-length': String(slice.length) });
                res.end(slice);
                return;
            }
            res.writeHead(200, { 'content-length': String(small.length) });
            res.end(small);
        });
        await new Promise((r) => s200.listen(0, '127.0.0.1', r));
        const u200 = `http://127.0.0.1:${s200.address().port}`;
        const got = await loadFile(u200, 'f.bin', undefined, { bytes: small.length, retries: 0 });
        ok('loadFile handles HTTP 200 on chunk 2+ cleanly when body matches total',
            Buffer.from(got).equals(small));
        s200.close();

        // Server returns oversized 206 chunk.
        const sOver = createServer((req, res) => {
            if (!req.headers.range) { res.writeHead(503); res.end(); return; }
            const chunk = Buffer.alloc(500, 1);
            res.writeHead(206, { 'content-range': 'bytes 0-99/100', 'content-length': '500' });
            res.end(chunk);
        });
        await new Promise((r) => sOver.listen(0, '127.0.0.1', r));
        const uOver = `http://127.0.0.1:${sOver.address().port}`;
        let overErr = null;
        try { await loadFile(uOver, 'f.bin', undefined, { bytes: 100, retries: 0 }); } catch (e) { overErr = e; }
        ok('loadFile rejects oversized 206 with descriptive Error (not RangeError)',
            overErr && !(overErr instanceof RangeError) && /exceeding total/.test(overErr.message),
            overErr?.message);
        let overIntoErr = null;
        try { await loadFileInto(uOver, 'f.bin', async () => {}, { bytes: 100, retries: 0 }); } catch (e) { overIntoErr = e; }
        ok('loadFileInto rejects oversized 206 with descriptive Error',
            overIntoErr && !(overIntoErr instanceof RangeError) && /exceeding/.test(overIntoErr.message),
            overIntoErr?.message);
        sOver.close();

        // loadFileInto: HTTP 200 shorter than `from` must throw Error, not RangeError.
        const sShort200 = createServer((_, res) => {
            res.writeHead(200, { 'content-length': '10' });
            res.end(Buffer.alloc(10));
        });
        await new Promise((r) => sShort200.listen(0, '127.0.0.1', r));
        const uShort = `http://127.0.0.1:${sShort200.address().port}`;
        let shortErr = null;
        try { await loadFileInto(uShort, 'f.bin', async () => {}, { bytes: 100, from: 50, retries: 0 }); }
        catch (e) { shortErr = e; }
        ok('loadFileInto rejects truncated HTTP 200 without RangeError',
            shortErr && !(shortErr instanceof RangeError) && /HTTP 200 body size/.test(shortErr.message),
            shortErr?.message);
        sShort200.close();
    }

    // 3. loadWeights preserves HC mixer weights & cleans up buffers on partial failures.
    {
        const H = 4, V = 4, R = 2, C = 2, W = H * C;
        const f32 = (n) => Buffer.alloc(n * 4);
        const mkBin = (specs) => {
            let off = 0;
            const entries = [], parts = [];
            for (const [name, shape] of specs) {
                const sz = shape.reduce((a, b) => a * b, 1) * 4;
                entries.push({ name, shape, offset: off, size: sz });
                parts.push(f32(sz / 4));
                off += sz;
            }
            return { buf: Buffer.concat(parts), entries };
        };
        const clientBin = mkBin([
            ['wte', [V, H]],
            ['mixer_norm', [W]],
            ['mixer_down', [R, W]],
            ['mixer_up', [W, R]],
        ]);
        const lmBin = mkBin([['lm_head', [V, H]]]);
        const blkSpecs = [
            ['q_proj', [H, H]], ['k_proj', [H, H]], ['v_proj', [H, H]], ['o_proj', [H, H]],
            ['gate_proj', [H, H]], ['up_proj', [H, H]], ['down_proj', [H, H]],
            ['hc_attn_norm', [W]], ['hc_attn_down', [R, W]], ['hc_attn_up', [W, R]], ['hc_attn_inject', [C, W]],
            ['hc_mlp_norm', [W]], ['hc_mlp_down', [R, W]], ['hc_mlp_up', [W, R]], ['hc_mlp_inject', [C, W]],
        ];
        const blk0 = mkBin(blkSpecs);
        const manifest = {
            model: 'hc-tiny', dtype: 'f32', weight_layout: 'out_in',
            hidden: H, n_layer: 2, n_head: 1, n_kv_head: 1, head_dim: H, ffn: H, vocab: V,
            tied_lm_head: false, hc: { count: C, lowrank: R },
            files: {
                'client.bin': clientBin.entries,
                'lm_head.bin': lmBin.entries,
                'block_00.bin': blk0.entries,
                'block_01.bin': blk0.entries,
            },
        };
        const bins = { 'client.bin': clientBin.buf, 'lm_head.bin': lmBin.buf, 'block_00.bin': blk0.buf };
        let failFile = null;
        const srv = createServer((req, res) => {
            const name = req.url.slice(1);
            if (name === failFile || !bins[name]) { res.writeHead(404); res.end(); return; }
            const body = bins[name];
            if (req.headers.range) {
                const [a, b] = req.headers.range.replace('bytes=', '').split('-').map(Number);
                res.writeHead(206, { 'content-range': `bytes ${a}-${b}/${body.length}` });
                res.end(body.subarray(a, b + 1));
                return;
            }
            res.writeHead(200, { 'content-length': String(body.length) });
            res.end(body);
        });
        await new Promise((r) => srv.listen(0, '127.0.0.1', r));
        const baseUrl = `http://127.0.0.1:${srv.address().port}`;
        const d = dimsFromManifest(manifest);

        // HC loadWeights returns mixer_norm, mixer_down, mixer_up.
        const g1 = gpu();
        const w = await loadWeights(g1.device, { baseUrl, manifest, d, blocks: [0, 1] });
        ok('loadWeights preserves HC mixer_norm, mixer_down, mixer_up',
            Boolean(w.wte && w.lm_head && w.mixer_norm && w.mixer_down && w.mixer_up));

        // loadWeights partial failure on block_01 destroys shared + block_00 buffers.
        const g2 = gpu();
        let wErr = null;
        try { await loadWeights(g2.device, { baseUrl, manifest, d, blocks: [0, 2] }); } catch (e) { wErr = e; }
        ok('loadWeights destroys shared + earlier blocks on partial failure', wErr !== null && g2.live() === 0,
            `live=${g2.live()}`);

        // loadClient partial failure on lm_head.bin destroys client.bin buffers.
        failFile = 'lm_head.bin';
        const g3 = gpu();
        let cErr = null;
        try { await loadClient(g3.device, { baseUrl, manifest, d }); } catch (e) { cErr = e; }
        ok('loadClient destroys client.bin buffers when lm_head.bin fails', cErr !== null && g3.live() === 0,
            `live=${g3.live()}`);

        // loadHead partial failure destroys newly loaded norm, but NOT borrowed `have` buffers.
        const g4 = gpu();
        let hErr = null;
        try { await loadHead(g4.device, { baseUrl, manifest, d }); } catch (e) { hErr = e; }
        ok('loadHead destroys newly loaded norm when lm_head.bin fails', hErr !== null && g4.live() === 0,
            `live=${g4.live()}`);

        const g5 = gpu();
        const borrowed = {
            mixer_norm: g5.device.createBuffer({ size: W * 4 }),
            mixer_down: g5.device.createBuffer({ size: R * W * 4 }),
            mixer_up: g5.device.createBuffer({ size: W * R * 4 }),
        };
        const beforeLive = g5.live();
        try { await loadHead(g5.device, { baseUrl, manifest, d, have: borrowed }); } catch {}
        ok('loadHead preserves borrowed `have` buffers when lm_head.bin fails', g5.live() === beforeLive,
            `live=${g5.live()}, want=${beforeLive}`);

        // uploadTensors rejects unknown dtype & wrong byte size.
        failFile = null;
        const badDtypeManifest = { ...manifest, files: {
            ...manifest.files,
            'lm_head.bin': [{ name: 'lm_head', shape: [V, H], offset: 0, size: V * H * 4, dtype: 'bf16' }],
        } };
        let dtErr = null;
        try { await loadHead(gpu().device, { baseUrl, manifest: badDtypeManifest, d, have: borrowed }); }
        catch (e) { dtErr = e; }
        ok('uploadTensors rejects unsupported per-tensor dtype cleanly',
            /unsupported dtype bf16/.test(dtErr?.message ?? ''), dtErr?.message);

        const badSizeManifest = { ...manifest, files: {
            ...manifest.files,
            'lm_head.bin': [{ name: 'lm_head', shape: [V, H], offset: 0, size: 8 }],
        } };
        let szErr = null;
        try { await loadHead(gpu().device, { baseUrl, manifest: badSizeManifest, d, have: borrowed }); }
        catch (e) { szErr = e; }
        ok('uploadTensors rejects size mismatch against shape',
            /size is 8 bytes, expected 64/.test(szErr?.message ?? ''), szErr?.message);

        srv.close();
    }

    // 4. uploadExpertRecords validates expert count, slice size, alignment, and record bounds.
    {
        const dMoe = { hidden: 4, moe: { nExp: 2, K: 1, inter: 4 } };
        const blob = new ArrayBuffer(2 * 256);
        const goodDesc = {
            file: 'e.bin', experts: 2, record_bytes: 256,
            slices: [
                { name: 'gate', shape: [4, 4], dtype: 'f32', offset: 0, size: 64 },
                { name: 'up', shape: [4, 4], dtype: 'f32', offset: 64, size: 64 },
                { name: 'down', shape: [4, 4], dtype: 'f32', offset: 128, size: 64 },
            ],
        };
        const expectFail = async (desc, re, label) => {
            let err = null;
            try { await uploadExpertRecords(gpu().device, blob, desc, dMoe); } catch (e) { err = e; }
            ok(label, err && re.test(err.message), err?.message);
        };
        await expectFail({ ...goodDesc, experts: 1 }, /has 1 experts, expected 2/,
            'uploadExpertRecords rejects desc.experts !== m.nExp');
        await expectFail({ ...goodDesc, slices: [{ ...goodDesc.slices[0], size: 32 }, goodDesc.slices[1], goodDesc.slices[2]] },
            /size is 32 bytes, expected 64/, 'uploadExpertRecords rejects wrong f32 slice size');
        await expectFail({ ...goodDesc, slices: [{ ...goodDesc.slices[0], offset: 2 }, goodDesc.slices[1], goodDesc.slices[2]] },
            /not 4-byte aligned/, 'uploadExpertRecords rejects unaligned slice offset');
        await expectFail({ ...goodDesc, slices: [{ ...goodDesc.slices[0], offset: 224 }, goodDesc.slices[1], goodDesc.slices[2]] },
            /exceeds record_bytes/, 'uploadExpertRecords rejects slice exceeding record_bytes');
    }
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
