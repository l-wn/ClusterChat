// The PLE (predictive lookup embedding) hash and row machinery — qwen4's
// n-gram table, computed at the enqueuer (docs/model.md).
//
// A qwen4 checkpoint embeds each token's recent n-grams: `heads` hash heads
// (heads_per_ngram per n-gram order), each owning a contiguous row range of
// one huge table (ple.bin, tools/convert_hf.py). The 16 rows a token needs
// depend only on the token ids, which the enqueuer always has, so the rows
// are fetched and dequantized here and shipped with the job as f16 — never a
// GPU-side state. The peer holding the PLE layer injects them (model.js).
//
// Pure except the readers: no DOM, no GPU, importable by the browser, the
// CLI (cli/ple.js adds the fs reader) and Node tests alike, as split.js is.
//
// The hash (HF modeling_qwen4_exp.py, Qwen4ExpTextNGramEmbedding):
//
//   mixed_n = ids[t]*m0 ^ ids[t-1]*m1 ^ ... ^ ids[t-n+1]*m_{n-1}   (u64)
//   row[h]  = mixed % vocab[h] + offset[h]
//
// accumulated across orders: the trigram heads see the bigram XOR too. The
// products reach 2^63 (multipliers < 2^63/vocab, ids < 2^18): a double would
// round them, so this is BigInt, never Number. Predecessors stop at an EOS —
// a token whose predecessor slot crosses one reads EOS instead, and an EOS
// token is its own ordinary c0 (the segment cut applies from the next token
// on). The multipliers, head offsets and head vocab sizes come from the
// manifest, read off the checkpoint's own buffers at conversion — never
// recomputed from the seed as a source of truth.

import { toF16 } from './f16.js';
import { isSource, openSource } from './model/sources.js';

const MASK64 = (1n << 64n) - 1n;

// The manifest's `ple` section, normalized once: BigInt multipliers and
// vocab sizes, plus the derived row geometry.
export function makePle(ple) {
    if (ple.ngram_size !== 3) {
        throw new Error(`ple: ngram_size ${ple.ngram_size} is not supported (only 3 / trigrams)`);
    }
    const heads = (ple.ngram_size - 1) * ple.heads_per_ngram;
    if (ple.head_offsets.length !== heads || ple.head_vocab_sizes.length !== heads) {
        throw new Error(`ple: ${heads} heads but ${ple.head_offsets.length} offsets / `
            + `${ple.head_vocab_sizes.length} vocab sizes`);
    }
    if ((ple.multipliers?.length ?? 0) < ple.ngram_size) {
        throw new Error(`ple: expected at least ${ple.ngram_size} multipliers, `
            + `got ${ple.multipliers?.length ?? 0}`);
    }
    return {
        file:      ple.file,
        layer:     ple.layer,
        ngram:     ple.ngram_size,
        perNgram:  ple.heads_per_ngram,
        heads,
        width:     ple.width,                   // values per row
        dim:       heads * ple.width,           // one token's embedding
        rows:      ple.rows,
        dtype:     ple.dtype,
        group:     ple.group,                   // q8 group along the row
        // One row record: the stored dtype's bytes — for q8, width int8 then
        // one f32 scale per group. The table follows the build's dtype so an
        // f32 build's rows match the HF oracle exactly.
        rowBytes:  ple.dtype === 'q8' ? ple.width + 4 * (ple.width / ple.group)
                 : ple.dtype === 'f16' ? ple.width * 2 : ple.width * 4,
        eos:       ple.eos_token_id,
        multB:     ple.multipliers.map(BigInt),
        vocabB:    ple.head_vocab_sizes.map(BigInt),
        offsets:   ple.head_offsets,
        convK:     ple.conv_kernel,
        dilation:  ple.dilation,
    };
}

// The `heads` global row ids for one token and its two predecessors.
export function pleRowsOf(cfg, c0, c1, c2, out = new Uint32Array(cfg.heads), o = 0) {
    const { multB, vocabB, offsets, perNgram, ngram } = cfg;
    let mixed = BigInt(c0) * multB[0];
    const ctx = [c0, c1, c2];
    for (let n = 2; n <= ngram; n++) {
        mixed = BigInt.asUintN(64, (mixed ^ (BigInt(ctx[n - 1]) * multB[n - 1])) & MASK64);
        for (let g = 0; g < perNgram; g++) {
            const h = (n - 2) * perNgram + g;
            out[o + h] = Number(mixed % vocabB[h]) + offsets[h];
        }
    }
    return out;
}

// Row ids for a run of tokens. `p1`/`p2` are the two tokens before ids[0]
// (EOS when the run starts a context), and the returned pair feeds the next
// run, so chunked prefill and the decode loop hash exactly as one call would.
export function pleRowIds(cfg, ids, p1 = cfg.eos, p2 = cfg.eos) {
    const out = new Uint32Array(ids.length * cfg.heads);
    for (let i = 0; i < ids.length; i++) {
        const t = ids[i];
        pleRowsOf(cfg, t, p1, p2, out, i * cfg.heads);
        // An EOS cuts everything older than itself: the next token's second
        // predecessor reads EOS when its first predecessor is one.
        p2 = t === cfg.eos ? cfg.eos : p1;
        p1 = t;
    }
    return { rows: out, p1, p2 };
}

// The (p1, p2) predecessor pair for a position, from the raw two tokens
// before it: an EOS at p1 cuts p2 to EOS too — the same segment rule
// pleRowIds applies as it advances, applied once at a run's start.
export function plePrevOf(cfg, rawP1, rawP2) {
    const p1 = rawP1 ?? cfg.eos;
    return [p1, p1 === cfg.eos ? cfg.eos : (rawP2 ?? cfg.eos)];
}

// One row record dequantized and rounded to the f16 bits the wire carries,
// written into `out` at `off` values. f16 records pass through untouched.
export function dequantPleRow(cfg, rec, out, off) {
    const { width, group } = cfg;
    const view = new DataView(rec.buffer, rec.byteOffset, rec.byteLength);
    if (cfg.dtype === 'f16') {
        for (let i = 0; i < width; i++) out[off + i] = view.getUint16(2 * i, true);
        return;
    }
    const f32 = new Float32Array(width);
    if (cfg.dtype === 'q8') {
        const q = new Int8Array(rec.buffer, rec.byteOffset, width);
        for (let g = 0; g < width / group; g++) {
            const s = view.getFloat32(width + 4 * g, true);
            for (let i = 0; i < group; i++) f32[g * group + i] = Math.fround(q[g * group + i] * s);
        }
    } else {
        for (let i = 0; i < width; i++) f32[i] = view.getFloat32(4 * i, true);
    }
    out.set(toF16(f32), off);
}

// The f16 payload for a run of tokens: each token's `heads` rows laid end to
// end ([T, dim]). Rows are deduplicated across the run before the reader is
// asked (a prompt repeats n-grams constantly).
export async function fetchPleRows(cfg, reader, rowIds) {
    const uniq = new Map();
    for (const r of rowIds) if (!uniq.has(r)) uniq.set(r, null);
    await Promise.all([...uniq.keys()].map(async (r) => {
        const rec = await reader.read(r);
        const one = new Uint16Array(cfg.width);
        dequantPleRow(cfg, rec, one, 0);
        uniq.set(r, one);
    }));
    const out = new Uint16Array(rowIds.length * cfg.width);
    for (let i = 0; i < rowIds.length; i++) out.set(uniq.get(rowIds[i]), i * cfg.width);
    return out;
}

// A bounded most-recently-used cache of row records, shared by the readers.
// Insertion order is recency: a hit re-inserts.
export function rowLru(max) {
    const map = new Map();
    return {
        get(r) {
            const v = map.get(r);
            if (v !== undefined) { map.delete(r); map.set(r, v); }
            return v;
        },
        set(r, v) {
            map.delete(r);
            map.set(r, v);
            if (map.size > max) map.delete(map.keys().next().value);
        },
    };
}

// Row records over HTTP ranges, for a browser enqueuer: ple.bin stays in
// weights/ next to the manifest (it is never uploaded to a GPU). One request
// per missed row — 16 small ranges per decoded token, amortized by the LRU
// and by prompts' heavy n-gram repetition.
//
// For a model loaded from a source (web/model/sources.js) there is no
// ple.bin anywhere: a row is asked of the source, which reads that row of the
// checkpoint's table and converts it.
export function httpPleReader(baseUrl, cfg, { cacheRows = 8192 } = {}) {
    const lru = rowLru(cacheRows);
    const url = `${baseUrl}/${cfg.file}`;
    return {
        async read(row) {
            const hit = lru.get(row);
            if (hit) return hit;
            const at = row * cfg.rowBytes;
            if (isSource(baseUrl)) {
                const source = await openSource(baseUrl);
                const rec = new Uint8Array(await source.buffer(cfg.file, null, { from: at, to: at + cfg.rowBytes }));
                lru.set(row, rec);
                return rec;
            }
            const r = await fetch(url, { headers: { Range: `bytes=${at}-${at + cfg.rowBytes - 1}` } });
            if (!r.ok) throw new Error(`${url}: ${r.status} reading PLE row ${row}`);
            const buf = new Uint8Array(await r.arrayBuffer());
            if (buf.length < cfg.rowBytes) {
                throw new Error(`${url}: ${buf.length} bytes for PLE row ${row}; the server `
                    + `must honor Range requests (row records are ${cfg.rowBytes} B)`);
            }
            // A server that ignored Range answered with the whole file.
            const rec = buf.length === cfg.rowBytes ? buf : buf.subarray(at, at + cfg.rowBytes);
            lru.set(row, rec);
            return rec;
        },
    };
}
