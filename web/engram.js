// DeepSeek V4.1's Engram: per token, the rows of the n-gram hash tables
// that layers 1 and 14 add into the residual streams (docs/deepseek-v41.md,
// Engram). A sibling of web/ple.js, which does the same for Qwen 4's PLE.
//
// Three parts, all host-side (the tables are ~100 GB each and stay on disk or
// behind HTTP ranges; only 24 rows of 256 bytes per token move):
//
//   tokenMap(tokenizer)  every vocabulary id -> its compressed class: the ids
//                        whose decoded text normalizes alike (engram.py
//                        build_compressed_token_map, checked against the
//                        reference's sha256 in tools/engram.test.mjs)
//   EngramHasher         compressed ids -> table rows, per token and layer
//                        (engram.py NgramHashState; the products stay under
//                        2^63 by construction, so BigInt reproduces Python's
//                        ints exactly)
//   EngramRows           rows -> f32 values (fp8 * 2^(e8m0 - 127) per 32),
//                        through a reader and an LRU
//
// The hash parameters (primes, offsets, multipliers) come from the manifest,
// where the converter derived and checked them (web/engram-params.js).

import { fetchRetry } from './model/loader.js';
import { isSource, openSource } from './model/sources.js';

// --- the compressed token map ---

// GPT-2's byte <-> printable-character table (byte-level BPE).
function byteDecoder() {
    const bs = [];
    for (let b = 33; b <= 126; b++) bs.push(b);
    for (let b = 161; b <= 172; b++) bs.push(b);
    for (let b = 174; b <= 255; b++) bs.push(b);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) {
        if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
    }
    return new Map(cs.map((c, i) => [String.fromCodePoint(c), bs[i]]));
}

// HF's normalizer sequence: NFKC, NFD, StripAccents (drop combining marks),
// Lowercase, runs of [ \t\r\n] to one space, a lone space kept, Strip.
// Strip is Rust's char::is_whitespace (Unicode White_Space), not JS trim(),
// which also strips U+FEFF.
const WS = '\\t\\n\\u000b\\f\\r \\u0085\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000';
const STRIP = new RegExp(`^[${WS}]+|[${WS}]+$`, 'gu');
function normalize(text) {
    // Lowercase a code point at a time, as Rust's char::to_lowercase (a
    // final capital sigma stays σ; a JS string's toLowerCase gives ς).
    let s = [...text.normalize('NFKC').normalize('NFD').replace(/\p{M}/gu, '')].map((c) => c.toLowerCase()).join('');
    s = s.replace(/[ \t\r\n]+/g, ' ');
    if (s === ' ') return ' ';
    return s.replace(STRIP, '');
}

// tokenizer: the parsed tokenizer.json (byte-level BPE). Returns
// { map: Uint32Array(ids), classes }.
export function tokenMap(tokenizer) {
    const dec = byteDecoder();
    const byId = new Map();
    for (const [tok, id] of Object.entries(tokenizer.model.vocab)) byId.set(id, { tok, added: false });
    for (const a of tokenizer.added_tokens ?? []) byId.set(a.id, { tok: a.content, added: true });
    let n = 0;
    for (const id of byId.keys()) n = Math.max(n, id + 1);
    // ignoreBOM keeps a leading U+FEFF (tokens like "\ufeffusing" are their own class).
    const utf8 = new TextDecoder('utf-8', { fatal: false, ignoreBOM: true });
    const classes = new Map();
    const map = new Uint32Array(n);
    for (let id = 0; id < n; id++) {
        const t = byId.get(id);
        let key;
        if (!t) {
            key = '';                         // HF decodes an unknown id to nothing
        } else {
            let text;
            if (t.added) text = t.tok;
            else {
                const bytes = Uint8Array.from([...t.tok], (ch) => dec.get(ch) ?? 0);
                text = utf8.decode(bytes);
            }
            // A text with U+FFFD is keyed by its raw token string, in the same
            // key space as normalized texts: byte 0xb7's token is "·" and
            // shares a class with the decoded "·" (as engram.py's dict does).
            if (text.includes('\ufffd')) key = t.tok;
            else {
                const norm = normalize(text);
                key = norm || text;
            }
        }
        let c = classes.get(key);
        if (c === undefined) { c = classes.size; classes.set(key, c); }
        map[id] = c;
    }
    return { map, classes: classes.size };
}

// --- the hash ---

export class EngramHasher {
    // eng: the manifest's `engram` section; map: tokenMap(...).map.
    constructor(eng, map) {
        this.eng = eng;
        this.map = map;
        this.N = eng.max_ngram;
        this.pad = BigInt(map[eng.pad_token_id]);
        this.mult = eng.multipliers.map((row) => row.map(BigInt));
        this.primes = eng.primes.map((layer) => layer.map((heads) => heads.map(BigInt)));
        this.offsets = eng.offsets;
        this.cols = (this.N - 1) * eng.n_heads;
    }

    // Rows for the tokens at positions [past.length, past.length + ids.length)
    // of a sequence whose earlier ids are `past` (only the last N-1 matter):
    // Int32Array [ids.length][layers][cols], in that order. Row numbers fit
    // 32 bits for the release (384M rows); checked.
    rows(ids, past = []) {
        const L = this.primes.length, N = this.N, C = this.cols;
        const seq = [...past.slice(-(N - 1)), ...ids].map((i) => BigInt(this.map[i] ?? 0));
        const off = seq.length - ids.length;
        const out = new Int32Array(ids.length * L * C);
        for (let t = 0; t < ids.length; t++) {
            const at = off + t;
            const toks = Array.from({ length: N }, (_, k) => (at - k >= 0 ? seq[at - k] : this.pad));
            for (let li = 0; li < L; li++) {
                const m = this.mult[li];
                let v = toks[0] * m[0];
                let c = 0;
                for (let n = 1; n < N; n++) {
                    v ^= toks[n] * m[n];
                    for (const p of this.primes[li][n - 1]) {
                        const row = Number(v % p) + this.offsets[li][c];
                        if (row > 0x7fffffff) throw new Error(`engram row ${row} does not fit 31 bits`);
                        out[(t * L + li) * C + c] = row;
                        c++;
                    }
                }
            }
        }
        return out;
    }
}

// --- the rows ---

const E4M3 = (() => {
    const t = new Float32Array(256);
    for (let b = 0; b < 256; b++) {
        const e = (b >> 3) & 15, m = b & 7;
        const v = (b & 0x7f) === 0x7f ? NaN : e === 0 ? (m / 8) * 2 ** -6 : (1 + m / 8) * 2 ** (e - 7);
        t[b] = b & 0x80 ? -v : v;
    }
    return t;
})();

// One table's rows as f32. `reader` is { read(path, from, to) -> Uint8Array }
// over the checkpoint's shards (an HTTP range reader, or files on disk);
// `table` the manifest's entry ({ weight: {path, at}, scale: {path, at}, width }).
// Recent rows are kept (an LRU of `cap` rows): a chat repeats its n-grams.
export class EngramRows {
    constructor(table, reader, { cap = 65536 } = {}) {
        this.table = table;
        this.reader = reader;
        this.cap = cap;
        this.lru = new Map();
        this.reads = 0;
    }

    // rows: Int32Array of row numbers -> Float32Array [rows.length * width].
    // Rows are gathered into a local map before any await returns, so a
    // concurrent call evicting from the LRU cannot take them away.
    async get(rows) {
        const W = this.table.width, nb = W / 32;
        const have = new Map();
        const missing = [];
        for (const r of new Set(rows)) {
            const v = this.lru.get(r);
            if (v) { have.set(r, v); this.lru.delete(r); this.lru.set(r, v); } else missing.push(r);
        }
        await Promise.all(missing.map(async (r) => {
            const { weight, scale } = this.table;
            const [q, s] = await Promise.all([
                this.reader.read(weight.path, weight.at + r * W, weight.at + (r + 1) * W),
                this.reader.read(scale.path, scale.at + r * nb, scale.at + (r + 1) * nb)]);
            this.reads++;
            const v = new Float32Array(W);
            for (let i = 0; i < W; i++) v[i] = E4M3[q[i]] * 2 ** (s[i >> 5] - 127);
            have.set(r, v);
            this.lru.set(r, v);
        }));
        while (this.lru.size > this.cap) this.lru.delete(this.lru.keys().next().value);
        const out = new Float32Array(rows.length * W);
        rows.forEach((r, i) => out.set(have.get(r), i * W));
        return out;
    }
}

// The whole Engram input of a job: for each Engram layer, the [T, cols *
// width] f32 rows its wkv projection reads (or null for a layer entry passed
// as null, so a peer holding only one Engram layer reads only its own shard).
export async function engramInputs(hasher, tables, ids, past) {
    const rows = hasher.rows(ids, past);
    const L = tables.length, C = hasher.cols, T = ids.length;
    return Promise.all(tables.map((tab, li) => {
        if (!tab) return null;
        const sel = new Int32Array(T * C);
        for (let t = 0; t < T; t++) sel.set(rows.subarray((t * L + li) * C, (t * L + li + 1) * C), t * C);
        return tab.get(sel);
    }));
}

// Default Engram shard reader over a `raw:`/`hf:` source or an HTTP directory
// that supports `Range` requests. Note: EngramRows passes exclusive `to`,
// whereas HTTP `Range` and `repo.range` take inclusive byte ends (`to - 1`).
export function httpEngramReader(baseUrl, { retries, delayMs, stallMs } = {}) {
    let srcP = null;
    return {
        async read(path, from, to) {
            if (!(to > from)) return new Uint8Array(0);
            if (isSource(baseUrl)) {
                srcP ??= openSource(baseUrl);
                const src = await srcP;
                const ab = await src.model.repo.range(path, from, to - 1);
                const bytes = new Uint8Array(ab);
                if (bytes.byteLength !== to - from) {
                    throw new Error(`engram range ${path} [${from}, ${to}): got ${bytes.byteLength} bytes, expected ${to - from}`);
                }
                return bytes;
            }
            const url = `${baseUrl}/${path}`;
            const res = await fetchRetry(url, {
                retries, delayMs, stallMs,
                headers: { Range: `bytes=${from}-${to - 1}` },
            });
            if (res.status !== 206) {
                throw new Error(`${url} returned ${res.status}, not 206 Partial Content: `
                    + 'the weights host must support HTTP Range requests for Engram.');
            }
            const bytes = new Uint8Array(await res.arrayBuffer());
            if (bytes.byteLength !== to - from) {
                throw new Error(`${url}: ${bytes.byteLength} bytes for Range ${from}-${to - 1}, expected ${to - from}`);
            }
            return bytes;
        },
    };
}
