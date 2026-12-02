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
import { fetchRetry } from './model/loader.js';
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

// Default max concurrent row reads issued by fetchPleRows(). Bounds browser
// connection pressure and prevents HTTP 429 storms on long prompts.
export const PLE_CONCURRENCY = 24;

// Maximum full-file HTTP 200 fallback size when a server ignores Range.
// Matches web/hf/repo.js's RANGE_200_MAX: larger tables must be served with
// HTTP 206 Range support rather than buffering or pinning hundreds of MiB.
export const PLE_200_MAX = 32 * 1024 * 1024;

async function readBounded200(r, url, maxFullBytes) {
    const clRaw = r.headers?.get?.('content-length');
    const cl = clRaw != null && /^\d+$/.test(clRaw.trim()) ? Number(clRaw.trim()) : null;
    if (cl !== null && cl > maxFullBytes) {
        await r.body?.cancel?.().catch(() => {});
        const err = new Error(`${url}: server ignored Range (HTTP 200, Content-Length ${cl} `
            + `exceeds ${maxFullBytes} bytes); the server must honor Range requests`);
        err.noRange = true;
        throw err;
    }
    if (r.body?.getReader) {
        const reader = r.body.getReader();
        const chunks = [];
        let total = 0;
        try {
            for (;;) {
                const { done, value } = await reader.read();
                if (done) break;
                const chunk = value instanceof Uint8Array ? value : new Uint8Array(value);
                total += chunk.byteLength;
                if (total > maxFullBytes) {
                    await reader.cancel().catch(() => {});
                    const err = new Error(`${url}: server ignored Range (HTTP 200 body exceeded `
                        + `${maxFullBytes} bytes); the server must honor Range requests`);
                    err.noRange = true;
                    throw err;
                }
                chunks.push(chunk);
            }
        } finally {
            reader.releaseLock();
        }
        if (cl !== null && total < cl) {
            throw new Error(`${url}: truncated HTTP 200 body (${total} of ${cl} bytes)`);
        }
        const out = new Uint8Array(total);
        let off = 0;
        for (const c of chunks) { out.set(c, off); off += c.byteLength; }
        return out;
    }
    const buf = new Uint8Array(await r.arrayBuffer());
    if (buf.byteLength > maxFullBytes) {
        const err = new Error(`${url}: server ignored Range (HTTP 200, body ${buf.byteLength} `
            + `exceeds ${maxFullBytes} bytes); the server must honor Range requests`);
        err.noRange = true;
        throw err;
    }
    return buf;
}

// The f16 payload for a run of tokens: each token's `heads` rows laid end to
// end ([T, dim]). Rows are deduplicated across the run before the reader is
// asked (a prompt repeats n-grams constantly), and fetched with bounded
// concurrency.
export async function fetchPleRows(cfg, reader, rowIds, { concurrency = PLE_CONCURRENCY } = {}) {
    const uniq = new Map();
    for (const r of rowIds) if (!uniq.has(r)) uniq.set(r, null);
    const keys = [...uniq.keys()];
    if (keys.length) {
        const limit = Math.max(1, Math.min(keys.length, concurrency));
        let next = 0;
        let failed = false;
        const worker = async () => {
            while (!failed && next < keys.length) {
                const r = keys[next++];
                const rec = await reader.read(r);
                if (rec.byteLength !== cfg.rowBytes) {
                    throw new Error(`PLE row ${r}: got ${rec.byteLength} bytes, expected ${cfg.rowBytes}`);
                }
                const one = new Uint16Array(cfg.width);
                dequantPleRow(cfg, rec, one, 0);
                uniq.set(r, one);
            }
        };
        await Promise.all(Array.from({ length: limit }, () =>
            worker().catch((err) => { failed = true; throw err; })));
    }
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
export function httpPleReader(baseUrl, cfg, { cacheRows = 8192, maxFullBytes = PLE_200_MAX,
                                              retries, delayMs, stallMs } = {}) {
    const lru = rowLru(cacheRows);
    const inFlight = new Map();
    const url = `${baseUrl}/${cfg.file}`;
    let fullFile = null;
    // null = not yet probed, true = server returned 206, false = server returned 200
    let rangeSupport = null;
    let probePromise = null;
    let noRangeErr = null;

    const sliceFull = (buf, row, at) => {
        if (at + cfg.rowBytes > buf.length) {
            throw new Error(`${url}: HTTP 200 body is ${buf.length} bytes, truncated before `
                + `PLE row ${row} (need ${at + cfg.rowBytes} bytes)`);
        }
        // Copy out the single row via .slice() so cached row records never
        // retain a strong reference to the whole ple.bin ArrayBuffer.
        return buf.slice(at, at + cfg.rowBytes);
    };

    const fetchHttpRow = async (row, at) => {
        const r = await fetchRetry(url, {
            headers: { Range: `bytes=${at}-${at + cfg.rowBytes - 1}` },
            ...(retries !== undefined && { retries }),
            ...(delayMs !== undefined && { delayMs }),
            ...(stallMs !== undefined && { stallMs }),
        });
        if (!r.ok) throw new Error(`${url}: ${r.status} reading PLE row ${row}`);
        if (r.status === 206) {
            rangeSupport = true;
            const buf = new Uint8Array(await r.arrayBuffer());
            if (buf.length !== cfg.rowBytes) {
                throw new Error(`${url}: HTTP 206 returned ${buf.length} bytes for PLE row ${row}, `
                    + `expected ${cfg.rowBytes}`);
            }
            lru.set(row, buf);
            return buf;
        }
        if (r.status === 200) {
            // A server that ignored Range answered with the whole file. Reject
            // large tables immediately without buffering, and cap small fallback
            // reads to `maxFullBytes`.
            if (cfg.rows != null && cfg.rows * cfg.rowBytes > maxFullBytes) {
                await r.body?.cancel?.().catch(() => {});
                noRangeErr = new Error(`${url}: server ignored Range (HTTP 200) for `
                    + `${cfg.rows * cfg.rowBytes}-byte PLE table (limit ${maxFullBytes} bytes); `
                    + `the server must honor Range requests`);
                throw noRangeErr;
            }
            let buf;
            try {
                buf = await readBounded200(r, url, maxFullBytes);
            } catch (err) {
                if (err.noRange) noRangeErr = err;
                throw err;
            }
            const rec = sliceFull(buf, row, at);
            rangeSupport = false;
            if (cfg.rows == null || buf.length >= cfg.rows * cfg.rowBytes) {
                fullFile ??= buf;
            }
            lru.set(row, rec);
            return rec;
        }
        throw new Error(`${url}: unexpected HTTP ${r.status} reading PLE row ${row}`);
    };

    return {
        read(row) {
            if (!Number.isInteger(row) || row < 0 || (cfg.rows != null && row >= cfg.rows)) {
                return Promise.reject(new RangeError(`${url}: PLE row ${row} out of range [0, ${cfg.rows})`));
            }
            const hit = lru.get(row);
            if (hit) return Promise.resolve(hit);
            if (noRangeErr) return Promise.reject(noRangeErr);
            const at = row * cfg.rowBytes;
            if (fullFile) {
                let rec;
                try { rec = sliceFull(fullFile, row, at); }
                catch (err) { return Promise.reject(err); }
                lru.set(row, rec);
                return Promise.resolve(rec);
            }
            const pending = inFlight.get(row);
            if (pending) return pending;

            const p = (async () => {
                if (isSource(baseUrl)) {
                    const source = await openSource(baseUrl);
                    const rec = new Uint8Array(await source.buffer(cfg.file, null, { from: at, to: at + cfg.rowBytes }));
                    if (rec.byteLength !== cfg.rowBytes) {
                        throw new Error(`${url}: source returned ${rec.byteLength} bytes for PLE row ${row}, `
                            + `expected ${cfg.rowBytes}`);
                    }
                    lru.set(row, rec);
                    return rec;
                }
                // Gate the first batch behind a single probe request so a server
                // that ignores Range never triggers PLE_CONCURRENCY simultaneous
                // full-file HTTP 200 downloads.
                while (rangeSupport === null && probePromise) {
                    await probePromise.catch(() => {});
                    if (noRangeErr) throw noRangeErr;
                    const again = lru.get(row);
                    if (again) return again;
                    if (fullFile) {
                        const rec = sliceFull(fullFile, row, at);
                        lru.set(row, rec);
                        return rec;
                    }
                }
                if (noRangeErr) throw noRangeErr;
                if (rangeSupport === null) {
                    const probe = fetchHttpRow(row, at);
                    probePromise = probe;
                    try { return await probe; }
                    finally { if (probePromise === probe) probePromise = null; }
                }
                return await fetchHttpRow(row, at);
            })().finally(() => {
                if (inFlight.get(row) === p) inFlight.delete(row);
            });

            inFlight.set(row, p);
            return p;
        },
    };
}
