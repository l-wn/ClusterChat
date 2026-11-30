// web/ple.js against the HF oracle's dumped n-gram row ids
// (tools/dump_tiny_qwen4_oracle.py writes oracle/tiny-qwen4/ngram_ids.json
// from inside Qwen4ExpTextNGramEmbedding's forward), plus the EOS
// segmentation rule, the chunking invariance, the row dequantization and the
// two readers.

import { readFileSync, writeFileSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { makePle, pleRowIds, dequantPleRow, fetchPleRows, rowLru } from '../web/ple.js';
import { fsPleReader } from '../cli/ple.js';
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
    } finally {
        rmSync(dir, { recursive: true, force: true });
    }
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
