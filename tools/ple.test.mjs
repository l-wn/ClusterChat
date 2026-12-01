// web/ple.js against the HF oracle's dumped n-gram row ids
// (tools/dump_tiny_qwen4_oracle.py writes oracle/tiny-qwen4/ngram_ids.json
// from inside Qwen4ExpTextNGramEmbedding's forward), plus the EOS
// segmentation rule, the chunking invariance, the row dequantization and the
// two readers.

import { readFileSync, writeFileSync, mkdtempSync, rmSync, readdirSync, readlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { makePle, pleRowIds, dequantPleRow, fetchPleRows, rowLru, httpPleReader, PLE_CONCURRENCY } from '../web/ple.js';
import { fsPleReader } from '../cli/ple.js';
import { Engine } from '../web/engine.js';
import { toF16 } from '../web/f16.js';

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    console.log(`  ${cond ? 'ok   ' : 'FAIL '} ${name}${cond ? '' : `  ${detail}`}`);
    cond ? pass++ : fail++;
};

const vec = JSON.parse(readFileSync(new URL('../oracle/tiny-qwen4/ngram_ids.json',
                                            import.meta.url), 'utf8'));
// The oracle's geometry, shaped as the manifest's `ple` section. The
// multipliers are strings: they exceed 2^53 (this fixture's second one does)
// and a double would round them.
const section = {
    file: 'ple.bin', layer: 1, ngram_size: 3,
    heads_per_ngram: vec.head_offsets.length / 2,
    width: 16, rows: 408, dtype: 'f32',
    multipliers: vec.multipliers,
    head_offsets: vec.head_offsets,
    head_vocab_sizes: vec.head_vocab_sizes,
    conv_kernel: 4, dilation: 3, eos_token_id: vec.eos_token_id, embed_dim: 64,
};
const cfg = makePle(section);

console.log('\n--- the hash vs the HF oracle');
{
    const { rows } = pleRowIds(cfg, vec.input_ids);
    let bad = -1;
    for (let t = 0; t < vec.input_ids.length && bad < 0; t++)
        for (let h = 0; h < cfg.heads; h++)
            if (rows[t * cfg.heads + h] !== vec.rows[t][h]) { bad = t; break; }
    ok('every position hashes to HF\'s row ids', bad < 0,
        bad >= 0 ? `position ${bad}: got ${[...rows.slice(bad * cfg.heads, (bad + 1) * cfg.heads)]}, `
            + `want ${vec.rows[bad]}` : '');
    ok('a multiplier really is past 2^53 (the BigInt is load-bearing)',
        cfg.multB.some((m) => m > BigInt(Number.MAX_SAFE_INTEGER)));
}

console.log('\n--- chunking invariance');
{
    const ids = vec.input_ids;
    const whole = pleRowIds(cfg, ids);
    const a = pleRowIds(cfg, ids.slice(0, 7));
    const b = pleRowIds(cfg, ids.slice(7, 8), a.p1, a.p2);
    const c = pleRowIds(cfg, ids.slice(8), b.p1, b.p2);
    const glued = Uint32Array.from([...a.rows, ...b.rows, ...c.rows]);
    ok('three chunks hash as one call', glued.join() === whole.rows.join());
    ok('and leave the same predecessors', c.p1 === whole.p1 && c.p2 === whole.p2);
}

console.log('\n--- EOS segmentation');
{
    const E = cfg.eos;
    // Around an EOS at position 2: token 3's first predecessor is the EOS
    // itself, token 4's second predecessor reads EOS instead of crossing it.
    const ids = [10, 11, E, 12, 13, 14];
    const { rows } = pleRowIds(cfg, ids);
    const at = (t) => [...rows.slice(t * cfg.heads, (t + 1) * cfg.heads)];
    const of = (c0, c1, c2) => [...pleRowIds(cfg, [c0],
        /* fake predecessors via explicit call */ c1, c2).rows];
    ok('a context-start token reads EOS twice', at(0).join() === of(10, E, E).join());
    ok('the EOS is its own ordinary token', at(2).join() === of(E, 11, 10).join());
    ok('right after an EOS, both predecessors are EOS', at(3).join() === of(12, E, E).join());
    ok('two past an EOS, the second predecessor is EOS', at(4).join() === of(13, 12, E).join());
    ok('three past, the cut is out of reach', at(5).join() === of(14, 13, 12).join());
}

console.log('\n--- row records and readers');
{
    const dir = mkdtempSync(join(tmpdir(), 'ple-'));
    try {
        // A tiny q8 table: 5 rows of 8, group 4.
        const q8cfg = makePle({ ...section, width: 8, rows: 5, dtype: 'q8', group: 4 });
        const f32rows = Float32Array.from({ length: 5 * 8 }, (_, i) => Math.sin(i) * (1 + i % 7));
        const buf = new Uint8Array(5 * q8cfg.rowBytes);
        const want16 = new Uint16Array(5 * 8);
        for (let r = 0; r < 5; r++) {
            const row = f32rows.subarray(r * 8, (r + 1) * 8);
            const rec = new DataView(buf.buffer, r * q8cfg.rowBytes);
            const deq = new Float32Array(8);
            for (let g = 0; g < 2; g++) {
                let amax = 0;
                for (let i = 0; i < 4; i++) amax = Math.max(amax, Math.abs(row[g * 4 + i]));
                const scale = Math.fround(amax / 127);
                rec.setFloat32(8 + 4 * g, scale, true);
                for (let i = 0; i < 4; i++) {
                    // `| 0` folds Math.round's -0 to +0, as int8 storage does.
                    const q = Math.max(-127, Math.min(127, Math.round(row[g * 4 + i] / scale))) | 0;
                    rec.setInt8(g * 4 + i, q);
                    deq[g * 4 + i] = Math.fround(q * scale);
                }
            }
            want16.set(toF16(deq), r * 8);
        }
        const path = join(dir, 'ple.bin');
        writeFileSync(path, buf);

        const one = new Uint16Array(8);
        dequantPleRow(q8cfg, buf.subarray(3 * q8cfg.rowBytes, 4 * q8cfg.rowBytes), one, 0);
        ok('a q8 record dequantizes to its f16 bits',
            one.join() === want16.subarray(3 * 8, 4 * 8).join());

        const reader = fsPleReader(path, q8cfg, { cacheRows: 2 });
        const rows = Uint32Array.from([4, 0, 4, 2, 0]);     // repeats + LRU churn
        const got = await fetchPleRows(q8cfg, reader, rows);
        let bad = 0;
        for (let i = 0; i < rows.length; i++)
            for (let j = 0; j < 8; j++)
                if (got[i * 8 + j] !== want16[rows[i] * 8 + j]) bad++;
        ok('the fs reader serves deduplicated rows through the LRU', bad === 0, `${bad} differ`);
        await reader.close();

        // The real fixture's f32 table end to end, against a from-scratch
        // dequantization of the same bytes.
        const lru = rowLru(2);
        lru.set(1, 'a'); lru.set(2, 'b'); lru.get(1); lru.set(3, 'c');
        ok('the LRU evicts the least recently used', lru.get(2) === undefined && lru.get(1) === 'a');

        // Overwriting an existing key must refresh its LRU recency.
        const lru2 = rowLru(2);
        lru2.set(1, 'a'); lru2.set(2, 'b'); lru2.set(1, 'a2'); lru2.set(3, 'c');
        ok('rowLru.set() refreshes recency on existing key overwrite',
            lru2.get(2) === undefined && lru2.get(1) === 'a2' && lru2.get(3) === 'c');

        // makePle() rejects unsupported ngram_size !== 3.
        let ngramErr = null;
        try { makePle({ ...section, ngram_size: 4, head_offsets: [0, 1, 2, 3, 4, 5], head_vocab_sizes: [10, 10, 10, 10, 10, 10] }); }
        catch (e) { ngramErr = e; }
        ok('makePle() rejects ngram_size !== 3', /ngram_size 4/.test(ngramErr?.message ?? ''), ngramErr?.message);

        console.log('\n--- Issue #25: httpPleReader & bounded fetchPleRows');
        const realFetch = globalThis.fetch;
        try {
            // 1. HTTP 200 full-file response slices out an independent row ArrayBuffer
            //    (no full-file pinning in LRU), probes once before fanning out, and
            //    caches the full file once across concurrent cold-start reads.
            {
                let fetches = 0;
                globalThis.fetch = async () => {
                    fetches++;
                    await new Promise((r) => setTimeout(r, 5));
                    return { ok: true, status: 200, arrayBuffer: async () => buf.slice().buffer };
                };
                const http200 = httpPleReader('https://example.test/w', q8cfg, { cacheRows: 8, delayMs: 1 });
                // Concurrent cold-start batch of all 5 distinct rows must issue only 1 HTTP 200!
                const [r3, r0, r4, r1, r2] = await Promise.all([
                    http200.read(3), http200.read(0), http200.read(4), http200.read(1), http200.read(2),
                ]);
                ok('HTTP 200 row records do not pin the full ple.bin ArrayBuffer',
                    r3.buffer.byteLength === q8cfg.rowBytes
                    && r0.buffer.byteLength === q8cfg.rowBytes
                    && r4.buffer.byteLength === q8cfg.rowBytes
                    && r1.buffer.byteLength === q8cfg.rowBytes
                    && r2.buffer.byteLength === q8cfg.rowBytes,
                    `got ${r3.buffer.byteLength}/${r0.buffer.byteLength}/${r4.buffer.byteLength}, want ${q8cfg.rowBytes}`);
                ok('concurrent cold-start HTTP 200 batch probes once (1 fetch, not 5)', fetches === 1,
                    `fetches=${fetches}`);
                const deq3 = new Uint16Array(8);
                dequantPleRow(q8cfg, r3, deq3, 0);
                ok('HTTP 200 sliced row dequantizes accurately',
                    deq3.join() === want16.subarray(3 * 8, 4 * 8).join());
            }

            // 1b. Large table HTTP 200 exceeding maxFullBytes fails fast on the
            //     first probe without buffering or fanning out concurrent downloads.
            {
                let fetches = 0;
                let cancelled = false;
                globalThis.fetch = async () => {
                    fetches++;
                    return {
                        ok: true, status: 200,
                        body: { cancel: async () => { cancelled = true; } },
                        arrayBuffer: async () => { throw new Error('must not buffer oversized 200 body'); },
                    };
                };
                const bigReader = httpPleReader('https://example.test/w', q8cfg, { maxFullBytes: 32, delayMs: 1 });
                const results = await Promise.allSettled([bigReader.read(0), bigReader.read(1), bigReader.read(2)]);
                ok('oversized HTTP 200 rejects all concurrent reads after 1 probe and cancels body',
                    fetches === 1 && cancelled
                    && results.every((x) => x.status === 'rejected' && /honor Range/.test(x.reason.message)),
                    `fetches=${fetches}, cancelled=${cancelled}`);

                // Streaming HTTP 200 without Content-Length exceeding maxFullBytes aborts mid-stream.
                let streamCancelled = false;
                const noRowsCfg = { ...q8cfg, rows: undefined };
                globalThis.fetch = async () => ({
                    ok: true, status: 200,
                    headers: { get: () => null },
                    body: {
                        getReader() {
                            let sent = 0;
                            return {
                                async read() {
                                    sent++;
                                    return sent <= 4 ? { done: false, value: new Uint8Array(20) } : { done: true };
                                },
                                async cancel() { streamCancelled = true; },
                                releaseLock() {},
                            };
                        },
                    },
                });
                const streamReader = httpPleReader('https://example.test/w', noRowsCfg, { maxFullBytes: 32, delayMs: 1 });
                let streamErr = null;
                try { await streamReader.read(0); } catch (e) { streamErr = e; }
                ok('streaming HTTP 200 exceeding maxFullBytes cancels stream and rejects',
                    streamCancelled && /exceeded 32 bytes/.test(streamErr?.message ?? ''), streamErr?.message);
            }

            // 2. Truncated HTTP 200 and mismatched HTTP 206 throw clear errors
            //    instead of returning short slices that throw RangeError later.
            {
                globalThis.fetch = async () => ({
                    ok: true, status: 200,
                    arrayBuffer: async () => buf.slice(0, 2 * q8cfg.rowBytes).buffer,
                });
                const trunc200 = httpPleReader('https://example.test/w', q8cfg, { delayMs: 1 });
                let err = null;
                try { await trunc200.read(4); } catch (e) { err = e; }
                ok('truncated HTTP 200 throws descriptive error', /truncated/.test(err?.message ?? ''), err?.message);

                globalThis.fetch = async () => ({
                    ok: true, status: 206,
                    arrayBuffer: async () => new Uint8Array(q8cfg.rowBytes - 2).buffer,
                });
                const short206 = httpPleReader('https://example.test/w', q8cfg, { delayMs: 1 });
                let err206 = null;
                try { await short206.read(1); } catch (e) { err206 = e; }
                ok('short HTTP 206 throws descriptive error', /HTTP 206 returned/.test(err206?.message ?? ''), err206?.message);

                globalThis.fetch = async () => ({
                    ok: true, status: 206,
                    arrayBuffer: async () => new Uint8Array(q8cfg.rowBytes + 4).buffer,
                });
                const big206 = httpPleReader('https://example.test/w', q8cfg, { delayMs: 1 });
                let errBig = null;
                try { await big206.read(1); } catch (e) { errBig = e; }
                ok('oversized HTTP 206 throws descriptive error', /HTTP 206 returned/.test(errBig?.message ?? ''), errBig?.message);

                let rangeErr = null;
                try { await big206.read(5); } catch (e) { rangeErr = e; }
                ok('out-of-range row index rejects with RangeError', rangeErr instanceof RangeError);
            }

            // 3. In-flight request deduplication for concurrent reads of the same row,
            //    and cleanup after failure so a later call can retry.
            {
                let fetches = 0;
                let release;
                const gate = new Promise((r) => { release = r; });
                globalThis.fetch = async (_url, init) => {
                    fetches++;
                    const range = init?.headers?.Range ?? '';
                    const m = /^bytes=(\d+)-(\d+)$/.exec(range);
                    await gate;
                    const lo = Number(m[1]), hi = Number(m[2]) + 1;
                    return { ok: true, status: 206, arrayBuffer: async () => buf.slice(lo, hi).buffer };
                };
                const dedup = httpPleReader('https://example.test/w', q8cfg, { delayMs: 1 });
                const calls = Promise.all([dedup.read(2), dedup.read(2), dedup.read(2)]);
                release();
                const [a, b, c] = await calls;
                ok('concurrent reads of the same row deduplicate into 1 HTTP request',
                    fetches === 1 && a === b && b === c, `fetches=${fetches}`);

                // Failed in-flight entry is removed so a subsequent call retries.
                let failCalls = 0;
                globalThis.fetch = async () => {
                    failCalls++;
                    if (failCalls === 1) return { ok: false, status: 404 };
                    return { ok: true, status: 206, arrayBuffer: async () => buf.slice(0, q8cfg.rowBytes).buffer };
                };
                const retryReader = httpPleReader('https://example.test/w', q8cfg, { retries: 2, delayMs: 1 });
                let err404 = null;
                try { await retryReader.read(0); } catch (e) { err404 = e; }
                const recovered = await retryReader.read(0);
                ok('404 fails immediately without retry and clears in-flight map for later calls',
                    /404/.test(err404?.message ?? '') && failCalls === 2 && recovered.byteLength === q8cfg.rowBytes,
                    `failCalls=${failCalls}`);
            }

            // 4. Retries transient network errors, 429, and 503 via fetchRetry.
            {
                let attempts = 0;
                globalThis.fetch = async () => {
                    attempts++;
                    if (attempts === 1) throw new Error('network reset');
                    if (attempts === 2) return { ok: false, status: 429 };
                    if (attempts === 3) return { ok: false, status: 503 };
                    return { ok: true, status: 206, arrayBuffer: async () => buf.slice(q8cfg.rowBytes, 2 * q8cfg.rowBytes).buffer };
                };
                const retrying = httpPleReader('https://example.test/w', q8cfg, { retries: 3, delayMs: 1 });
                const rec = await retrying.read(1);
                const deq1 = new Uint16Array(8);
                dequantPleRow(q8cfg, rec, deq1, 0);
                ok('httpPleReader retries network error, 429, and 503 via fetchRetry',
                    attempts === 4 && deq1.join() === want16.subarray(8, 16).join(),
                    `attempts=${attempts}`);
            }

            // 5. fetchPleRows() bounds concurrent reader.read() calls via worker pool.
            {
                const manyCfg = makePle({ ...section, width: 8, rows: 64, dtype: 'q8', group: 4 });
                let active = 0, maxActive = 0;
                const trackingReader = {
                    async read(row) {
                        active++;
                        maxActive = Math.max(maxActive, active);
                        await new Promise((r) => setTimeout(r, 2));
                        active--;
                        const src = row % 5;
                        return buf.slice(src * manyCfg.rowBytes, (src + 1) * manyCfg.rowBytes);
                    },
                };
                const allRows = Uint32Array.from({ length: 64 }, (_, i) => i);
                const out = await fetchPleRows(manyCfg, trackingReader, allRows, { concurrency: 6 });
                ok(`fetchPleRows() respects explicit concurrency limit (maxActive=${maxActive})`,
                    maxActive <= 6 && maxActive > 1 && out.length === 64 * 8);

                active = 0; maxActive = 0;
                await fetchPleRows(manyCfg, trackingReader, allRows);
                ok(`fetchPleRows() bounds default concurrency <= ${PLE_CONCURRENCY} (maxActive=${maxActive})`,
                    maxActive <= PLE_CONCURRENCY && maxActive > 1);

                // Custom reader returning a truncated record fails cleanly.
                let shortErr = null;
                try {
                    await fetchPleRows(q8cfg, { read: async () => new Uint8Array(q8cfg.rowBytes - 1) }, Uint32Array.from([0]));
                } catch (e) { shortErr = e; }
                ok('fetchPleRows() rejects truncated record from custom reader',
                    /expected/.test(shortErr?.message ?? ''), shortErr?.message);
            }

            console.log('\n--- Issue #33: fsPleReader single-FD memoization & Engine.drop() cleanup');
            {
                const countFdsFor = (target) => {
                    try {
                        let n = 0;
                        for (const fd of readdirSync('/proc/self/fd')) {
                            try { if (readlinkSync(`/proc/self/fd/${fd}`) === target) n++; } catch { /* closed */ }
                        }
                        return n;
                    } catch { return null; }
                };

                // Concurrent cold-start reads must share one FileHandle (never leak FDs).
                const concReader = fsPleReader(path, q8cfg, { cacheRows: 8 });
                const rows = await Promise.all([0, 1, 2, 3, 4].map((r) => concReader.read(r)));
                const fdsOpen = countFdsFor(path);
                ok('Issue #33: concurrent cold-start fsPleReader.read() opens at most 1 FD',
                    rows.length === 5 && rows.every((r) => r.byteLength === q8cfg.rowBytes)
                    && (fdsOpen === null || fdsOpen === 1),
                    `fdsOpen=${fdsOpen}`);
                await concReader.close();
                const fdsAfterClose = countFdsFor(path);
                ok('Issue #33: fsPleReader.close() releases the FD',
                    fdsAfterClose === null || fdsAfterClose === 0, `fdsAfterClose=${fdsAfterClose}`);

                let afterCloseErr = null;
                try { await concReader.read(0); } catch (e) { afterCloseErr = e; }
                ok('Issue #33: fsPleReader.read() rejects after close()',
                    /closed/.test(afterCloseErr?.message ?? ''), afterCloseErr?.message);

                // Calling close() while cold-start open() is in flight leaves 0 FDs leaked.
                const raceReader = fsPleReader(path, q8cfg, { cacheRows: 8 });
                const pRead = raceReader.read(0).catch(() => null);
                await raceReader.close();
                await pRead;
                const fdsAfterRace = countFdsFor(path);
                ok('Issue #33: close() during in-flight open() leaks 0 FDs',
                    fdsAfterRace === null || fdsAfterRace === 0, `fdsAfterRace=${fdsAfterRace}`);

                // Engine.drop() closes ple.reader cleanly and is idempotent.
                let closedCount = 0;
                const trackedReader = fsPleReader(path, q8cfg, { cacheRows: 8 });
                await trackedReader.read(0);
                const origClose = trackedReader.close.bind(trackedReader);
                const wrappedReader = {
                    read: (r) => trackedReader.read(r),
                    close: () => { closedCount++; return origClose(); },
                };
                const eng = Engine.forTest({ ple: { cfg: q8cfg, reader: wrappedReader } });
                eng.drop();
                eng.drop();
                await new Promise((r) => setTimeout(r, 20));
                const fdsAfterDrop = countFdsFor(path);
                ok('Issue #33: Engine.drop() closes ple.reader once and releases FD',
                    closedCount === 1 && (fdsAfterDrop === null || fdsAfterDrop === 0),
                    `closedCount=${closedCount}, fdsAfterDrop=${fdsAfterDrop}`);

                // Engine.drop() logs ple.reader.close() errors rather than silencing them.
                const warned = [];
                const origWarn = console.warn;
                console.warn = (...a) => warned.push(a);
                try {
                    const failingEng = Engine.forTest({
                        ple: { cfg: q8cfg, reader: { async close() { throw new Error('close boom'); } } },
                    });
                    failingEng.drop();
                    await new Promise((r) => setTimeout(r, 20));
                } finally {
                    console.warn = origWarn;
                }
                ok('Issue #33: Engine.drop() warns on ple.reader.close() rejection instead of silencing it',
                    warned.some((a) => String(a[0]).includes('ple reader close') && /close boom/.test(String(a[1]))),
                    JSON.stringify(warned));
            }
        } finally {
            globalThis.fetch = realFetch;
        }
    } finally {
        rmSync(dir, { recursive: true, force: true });
    }
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
