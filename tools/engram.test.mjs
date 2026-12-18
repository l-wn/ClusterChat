// Tests for web/engram.js (DeepSeek V4.1's Engram) against the Python
// reference's outputs:
//   - the tiny oracle's table rows (oracle/tiny-dsv41/engram_ids.json)
//   - the real tokenizer's compressed token map: class count and sha256
//     (oracle/dsv41-engram-golden.json), when weights/.hf-dsv41-meta/ holds
//     the release's tokenizer.json (skipped otherwise)
//   - rows read and dequantized from a fixture table, through the LRU.
//
//   node tools/engram.test.mjs

import fs from 'node:fs';
import os from 'node:os';
import nodePath from 'node:path';
import { createHash } from 'node:crypto';
import { tokenMap, EngramHasher, EngramRows, engramInputs } from '../web/engram.js';
import { engramPrimes, engramOffsets, engramMultipliers } from '../web/engram-params.js';
import { fsEngramReader, cachedEngramReader } from '../cli/engram.js';
import { diskCache } from '../cli/hf-cache.js';

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); } else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

console.log('the hash (tiny oracle)');
{
    const e = JSON.parse(fs.readFileSync('oracle/tiny-dsv41/engram_ids.json', 'utf8'));
    const eng = { max_ngram: e.primes[0].length + 1, n_heads: e.primes[0][0].length, pad_token_id: e.pad_token_id,
                  primes: e.primes, offsets: e.offsets, multipliers: e.multipliers.map((r) => r.map(String)) };
    const h = new EngramHasher(eng, Uint32Array.from(e.token_map));
    const ids = e.input_ids;
    const rows = h.rows(ids);
    const want = e.rows.flat(2);
    ok(`rows of ${ids.length} tokens, ${e.layer_ids.length} layers`, same([...rows], want));
    // Incremental: the last 5 tokens given the rest as history.
    const tail = h.rows(ids.slice(-5), ids.slice(0, -5));
    ok('rows of a continuation given its history', same([...tail], want.slice(-5 * h.cols * 2)));
}

console.log('the token map (the release tokenizer)');
{
    const path = 'weights/.hf-dsv41-meta/tokenizer.json';
    const g = JSON.parse(fs.readFileSync('oracle/dsv41-engram-golden.json', 'utf8'));
    if (!fs.existsSync(path)) {
        console.log(`  skip  ${path} is not here`);
    } else {
        const tok = JSON.parse(fs.readFileSync(path, 'utf8'));
        const { map, classes } = tokenMap(tok);
        ok(`${classes} classes (the config says ${g.classes})`, classes === g.classes);
        const sha = createHash('sha256').update(new Uint8Array(map.buffer)).digest('hex');
        ok('the map equals the reference (sha256)', sha === g.token_map_sha256, sha);
        const bad = Object.entries(g.token_map_samples).filter(([i, c]) => map[i] !== c);
        ok('sample ids', !bad.length, JSON.stringify(bad.slice(0, 5).map(([i, c]) => [i, c, map[i]])));
        const cfg = JSON.parse(fs.readFileSync('docs/dsv41-config.json', 'utf8')).text_config;
        const P = engramPrimes(cfg);
        const eng = { max_ngram: cfg.engram_max_ngram_size, n_heads: cfg.engram_n_heads, pad_token_id: cfg.engram_pad_token_id,
                      primes: P, offsets: engramOffsets(P), multipliers: engramMultipliers(cfg) };
        const rows = new EngramHasher(eng, map).rows(g.input_ids);
        ok('golden rows of the sample text (24 per token per layer)', same([...rows], g.rows.flat(2)));
    }
}

console.log('rows from a table');
{
    // A 40-row table of width 64: fp8 bytes then e8m0 scales.
    const W = 64, R = 40;
    const q = Uint8Array.from({ length: R * W }, (_, i) => (i * 37) % 0x7e), s = Uint8Array.from({ length: R * 2 }, (_, i) => 120 + (i % 9));
    const file = new Uint8Array(100 + q.length + s.length);
    file.set(q, 100); file.set(s, 100 + q.length);
    let reads = 0;
    const reader = { async read(p, from, to) { reads++; return file.subarray(from, to); } };
    const tab = new EngramRows({ width: W, weight: { path: 'x', at: 100 }, scale: { path: 'x', at: 100 + q.length } }, reader, { cap: 4 });
    const got = await tab.get(Int32Array.from([3, 7, 3]));
    const e4m3 = (b) => { const e = (b >> 3) & 15, m = b & 7; return e === 0 ? m / 8 * 2 ** -6 : (1 + m / 8) * 2 ** (e - 7); };
    const want = Float32Array.from({ length: 3 * W }, (_, i) => { const r = [3, 7, 3][Math.floor(i / W)], k = i % W; return e4m3(q[r * W + k]) * 2 ** (s[r * 2 + (k >> 5)] - 127); });
    ok('rows dequantize per 32 (repeats read once)', same([...got], [...want]) && reads === 4, `reads ${reads}`);
    await tab.get(Int32Array.from([3]));
    ok('a cached row is not read again', reads === 4);
    await tab.get(Int32Array.from([1, 2, 4, 5, 6]));
    await tab.get(Int32Array.from([3]));
    ok('the LRU evicts past its capacity', reads === 4 + 10 + 2);
    const h = { cols: 2, rows: () => Int32Array.from([0, 1, 2, 3, 4, 5, 6, 7]) };
    const inputs = await engramInputs(h, [tab, tab], [9, 9], []);
    ok('engramInputs splits rows per layer, in token order', inputs.length === 2 && inputs[0].length === 4 * W
        && same([...inputs[1].subarray(0, W)], [...(await tab.get(Int32Array.from([2])))]));
    const beforeNull = reads;
    const partial = await engramInputs(h, [null, tab], [9, 9], []);
    ok('engramInputs leaves null entries as null without reading unheld tables',
        partial[0] === null && partial[1] instanceof Float32Array && partial[1].length === 4 * W
        && reads >= beforeNull);
}

console.log('CLI Engram readers (fsEngramReader & cachedEngramReader)');
{
    const manifest = JSON.parse(fs.readFileSync('weights/tiny-dsv41/manifest.json', 'utf8'));
    const engCfg = manifest.engram;
    const fsReader = fsEngramReader('weights/.hf-tiny-dsv41');
    const tab1Fs = new EngramRows(engCfg.tables[0], fsReader);
    const refRows = await tab1Fs.get(Int32Array.from([0, 5, 19, 42]));
    ok('fsEngramReader reads finite dequantized rows from .hf-tiny-dsv41',
        refRows.length === 4 * engCfg.tables[0].width && refRows.every(Number.isFinite));

    // cachedEngramReader over a mock HTTP Range server backed by .hf-tiny-dsv41:
    // prepareLayer(1) stages ONLY layer 1 (not layer 4), and a second reader on
    // the same diskCache serves from disk with 0 HTTP fetches.
    const tmpDir = fs.mkdtempSync(nodePath.join(os.tmpdir(), 'cc-engram-cache-'));
    const origFetch = globalThis.fetch;
    const fetchedPaths = [];
    globalThis.fetch = async (url, init) => {
        const href = String(url);
        const rel = href.replace('http://engram.local/', '');
        fetchedPaths.push(rel);
        const m = /^bytes=(\d+)-(\d+)$/.exec(init?.headers?.Range ?? '');
        if (!m) return new Response('missing range', { status: 400 });
        const from = Number(m[1]), to = Number(m[2]) + 1;
        const bytes = await fsReader.read(rel, from, to);
        return new Response(bytes, { status: 206 });
    };
    try {
        const cache = diskCache(tmpDir);
        const r1 = cachedEngramReader('http://engram.local', engCfg, cache);
        const prog = [];
        await r1.prepareLayer(1, (done, total) => prog.push([done, total]));
        ok('prepareLayer(1) downloads only layer 1 shard (never layer 4 shard)',
            fetchedPaths.length === 2
            && fetchedPaths.every((p) => p === engCfg.tables[0].weight.path)
            && prog.at(-1)?.[0] === prog.at(-1)?.[1]);

        fetchedPaths.length = 0;
        const tab1Cached = new EngramRows(engCfg.tables[0], r1);
        const got1 = await tab1Cached.get(Int32Array.from([0, 5, 19, 42]));
        ok('prepared cachedEngramReader serves exact rows with 0 HTTP range fetches',
            fetchedPaths.length === 0 && same([...got1], [...refRows]));
        await r1.close();

        // Second process / restart: prepareLayer(1) finds cached files on disk -> 0 HTTP fetches!
        const r2 = cachedEngramReader('http://engram.local', engCfg, cache);
        await r2.prepareLayer(1);
        const tab1Warm = new EngramRows(engCfg.tables[0], r2);
        const got2 = await tab1Warm.get(Int32Array.from([0, 5, 19, 42]));
        ok('restarted cachedEngramReader hits disk cache with 0 HTTP fetches',
            fetchedPaths.length === 0 && same([...got2], [...refRows]));
        await r2.close();
    } finally {
        globalThis.fetch = origFetch;
        await fsReader.close();
        fs.rmSync(tmpDir, { recursive: true, force: true });
    }
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
