// Tests cli/cache.js's weight cache against a local server with ETags and
// ranges: a miss is stored as it streams through, a repeat comes from disk,
// ranges are kept and joined, and a changed file is fetched again.
//
//   node tools/cache.test.mjs

import { createServer } from 'node:http';
import { constants, existsSync, mkdtempSync, rmSync } from 'node:fs';
import { open } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const tmp = mkdtempSync(join(tmpdir(), 'cc-cache-'));
process.env.XDG_CACHE_HOME = tmp;
const { cacheWeights, mergeRanges, parseRange, DIR } = await import('../cli/cache.js');
const realFetch = globalThis.fetch;

let pass = 0, fail = 0;
const eq = (name, got, want) => {
    const g = JSON.stringify(got), w = JSON.stringify(want);
    if (g === w) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name}: got ${g}, want ${w}`); }
};

eq('merge joins touching ranges', mergeRanges([[10, 19], [0, 9], [30, 39]]), [[0, 19], [30, 39]]);
eq('merge keeps overlaps once', mergeRanges([[0, 15], [5, 9]]), [[0, 15]]);
eq('parse a range', parseRange('bytes=8-15'), [8, 15]);
eq('no range', parseRange(undefined), null);
eq('an open range is not handled', parseRange('bytes=8-'), undefined);

let file = Buffer.from(Array.from({ length: 4096 }, (_, i) => i % 251));
let etag = '"v1"';
let headMode = 'ok';      // 'ok' | '405' | '500' | 'no-etag'
const gets = [];
const server = createServer((req, res) => {
    const h = { etag, 'accept-ranges': 'bytes' };
    if (req.method === 'HEAD') {
        if (headMode === '405') { res.writeHead(405); return res.end(); }
        if (headMode === '500') { res.writeHead(500); return res.end(); }
        if (headMode === 'no-etag') { res.writeHead(200, { 'content-length': file.length }); return res.end(); }
        res.writeHead(200, { ...h, 'content-length': file.length }); return res.end();
    }
    gets.push(req.headers.range ?? 'whole');
    const m = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range ?? '');
    if (m) {
        const a = Number(m[1]), b = Math.min(Number(m[2]), file.length - 1);
        res.writeHead(206, { ...h, 'content-length': b - a + 1, 'content-range': `bytes ${a}-${b}/${file.length}` });
        return res.end(file.subarray(a, b + 1));
    }
    res.writeHead(200, { ...h, 'content-length': file.length });
    res.end(file);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}`;
const counts = cacheWeights();
const bytes = async (url, range) => Buffer.from(await (await fetch(url, range ? { headers: { Range: range } } : {})).arrayBuffer());

try {
    const whole = `${base}/w/block_00.bin`;
    eq('a miss: the whole file', (await bytes(whole)).equals(file), true);
    gets.length = 0;
    eq('a repeat: the same bytes', (await bytes(whole)).equals(file), true);
    eq('and no GET reached the server', gets, []);
    eq('a range of a cached file, from disk', (await bytes(whole, 'bytes=100-199')).equals(file.subarray(100, 200)), true);
    eq('still no GET', gets, []);
    eq('counted as hits', counts.hit, file.length + 100);

    const ranged = `${base}/w/block_01.bin`;
    await bytes(ranged, 'bytes=0-2047');
    await bytes(ranged, 'bytes=2048-4095');
    gets.length = 0;
    eq('ranges joined: the whole file from disk', (await bytes(ranged)).equals(file), true);
    eq('with no GET', gets, []);
    await bytes(`${base}/w/block_02.bin`, 'bytes=0-1023');
    gets.length = 0;
    await bytes(`${base}/w/block_02.bin`, 'bytes=1000-1100');
    eq('a range past what is held goes to the server', gets, ['bytes=1000-1100']);

    // A new run (a new wrapper, so the ETag is checked again) after the file changed.
    file = Buffer.from(file.map((x) => 255 - x));
    etag = '"v2"';
    globalThis.fetch = realFetch;
    const again = cacheWeights();
    gets.length = 0;
    eq('a changed file: the new bytes', (await bytes(whole)).equals(file), true);
    eq('fetched from the server', gets, ['whole']);
    eq('nothing served from the old copy', again.hit, 0);

    // Issue #33: ple.bin is excluded from disk weight caching.
    const cacheFileOf = (href) => join(DIR, createHash('sha256').update(href).digest('hex').slice(0, 32));
    {
        const pleUrl = `${base}/w/ple.bin`;
        gets.length = 0;
        const r1 = await bytes(pleUrl, 'bytes=0-127');
        const r2 = await bytes(pleUrl, 'bytes=0-127');
        eq('Issue #33: ple.bin returns correct bytes', r1.equals(file.subarray(0, 128)) && r2.equals(file.subarray(0, 128)), true);
        eq('Issue #33: ple.bin bypasses disk cache (both GETs hit server)', gets, ['bytes=0-127', 'bytes=0-127']);
        eq('Issue #33: ple.bin creates no cache file or metadata on disk',
            existsSync(cacheFileOf(pleUrl)) || existsSync(`${cacheFileOf(pleUrl)}.json`), false);
    }

    // Issue #33: concurrent range misses where a second miss opens the file AFTER
    // the first miss has already written its range must never truncate the file.
    {
        const concUrl = `${base}/w/concurrent.bin`;
        let rPlusCalls = 0, writeOpens = 0;
        let markBothRPlus, markFirstWritten;
        const bothRPlus = new Promise((r) => { markBothRPlus = r; });
        const firstWritten = new Promise((r) => { markFirstWritten = r; });
        const openFlags = [];
        const racingOpen = async (p, flags) => {
            openFlags.push(flags);
            if (flags === 'r+') {
                if (++rPlusCalls === 2) markBothRPlus();
                await Promise.race([bothRPlus, new Promise((r) => setTimeout(r, 20))]);
                return open(p, flags);
            }
            if (++writeOpens === 2) await firstWritten;
            return open(p, flags);
        };
        globalThis.fetch = realFetch;
        cacheWeights({ openFile: racingOpen });

        const p1 = bytes(concUrl, 'bytes=0-2047').then((b) => { markFirstWritten(); return b; });
        const p2 = bytes(concUrl, 'bytes=2048-4095');
        const [a, b] = await Promise.all([p1, p2]);
        eq('Issue #33: concurrent misses each return accurate bytes',
            Buffer.concat([a, b]).equals(file), true);
        eq('Issue #33: openFile invoked for both misses without O_TRUNC or w+',
            writeOpens === 2
            && openFlags.every((f) => f !== 'w+' && !(typeof f === 'number' && (f & constants.O_TRUNC))),
            true);
        gets.length = 0;
        const fromDisk = await bytes(concUrl);
        eq('Issue #33: opening after first write preserves first range intact on disk (no truncation)',
            fromDisk.equals(file), true);
        eq('Issue #33: full file served completely from disk after concurrent misses', gets, []);
    }

    // Issue #33: failed HEAD (405, 500, missing ETag, or transient network error)
    // must NOT delete cached weight files. Verify by checking a DIFFERENT previously
    // cached range hits disk once HEAD succeeds again.
    {
        const cf = cacheFileOf(whole);
        // 1. HTTP 405 on HEAD: must not wipe previously cached ranges [64..4095].
        headMode = '405';
        globalThis.fetch = realFetch;
        cacheWeights();
        await bytes(whole, 'bytes=0-63');
        headMode = 'ok';
        globalThis.fetch = realFetch;
        const after405Counts = cacheWeights();
        gets.length = 0;
        const after405 = await bytes(whole, 'bytes=2000-2063');
        eq('Issue #33: HTTP 405 on HEAD preserves untouched cached ranges on disk',
            after405.equals(file.subarray(2000, 2064)) && gets.length === 0 && after405Counts.hit === 64, true);

        // 2. HTTP 200 without ETag on HEAD: must not wipe previously cached ranges.
        headMode = 'no-etag';
        globalThis.fetch = realFetch;
        cacheWeights();
        await bytes(whole, 'bytes=0-63');
        headMode = 'ok';
        globalThis.fetch = realFetch;
        const afterNoEtagCounts = cacheWeights();
        gets.length = 0;
        const afterNoEtag = await bytes(whole, 'bytes=2100-2163');
        eq('Issue #33: HEAD without ETag preserves untouched cached ranges on disk',
            afterNoEtag.equals(file.subarray(2100, 2164)) && gets.length === 0 && afterNoEtagCounts.hit === 64, true);

        // 3. Transient HTTP 500 on HEAD -> preserves file AND re-validates on recovery
        headMode = '500';
        globalThis.fetch = realFetch;
        const transientCounts = cacheWeights();
        await bytes(whole, 'bytes=0-63');
        eq('Issue #33: HTTP 500 on HEAD preserves cached file and metadata',
            existsSync(cf) && existsSync(`${cf}.json`), true);
        headMode = 'ok';
        gets.length = 0;
        const recovered = await bytes(whole, 'bytes=64-127');
        eq('Issue #33: cache recovers after transient HEAD 500 with a disk hit',
            recovered.equals(file.subarray(64, 128)) && gets.length === 0 && transientCounts.hit === 64, true);

        // 4. Transient network error on HEAD -> preserves file AND re-validates on recovery
        let failFirstHead = true;
        globalThis.fetch = async (url, init) => {
            if (init?.method === 'HEAD' && failFirstHead) {
                failFirstHead = false;
                throw new Error('ECONNRESET');
            }
            return realFetch(url, init);
        };
        const netCounts = cacheWeights();
        await bytes(whole, 'bytes=0-31');
        eq('Issue #33: network error on HEAD preserves cached file and metadata',
            existsSync(cf) && existsSync(`${cf}.json`), true);
        gets.length = 0;
        const afterNet = await bytes(whole, 'bytes=128-191');
        eq('Issue #33: cache recovers after transient HEAD network error with a disk hit',
            afterNet.equals(file.subarray(128, 192)) && gets.length === 0 && netCounts.hit === 64, true);
    }
} finally {
    globalThis.fetch = realFetch;
    server.close();
    rmSync(tmp, { recursive: true, force: true });
}
console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
