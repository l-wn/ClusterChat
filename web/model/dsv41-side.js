// DeepSeek V4.1's side payload: the upstream state a mesh hop must carry
// besides the boundary rows (docs/deepseek-v41.md, M5).
//
// A peer's blocks can read state made upstream of it:
//   - an owner layer o's compressed-KV and indexer-key stores, read by every
//     later layer whose ownerOf is o;
//   - the candidate source's block mask (s.keep), reused by the later index
//     sources over the same owner's store;
//   - an index source's top-k (s.topk), reused by the compressed layers after
//     it up to the next source.
// The stores are per session and grow by a few rows per job, so each job
// carries the rows it added: owner o's compressed rows j0 .. j0 + n for the
// job's tokens. The mask and the top-k are per pass, one row per token.
// Carrying all three makes every block boundary a legal peer boundary.
//
// Wire layout, after the f16 boundary rows (net.js frames it 4-byte aligned):
//   per needed owner, in `need.owners` order: n * head_dim f16 compressed
//   rows, padded to 4 bytes, then n * index.dim f16 indexer keys, padded;
//   then T * keepWords u32 mask words when the mask is needed;
//   then T * topk top-k rows (ascending, -1 padded) when the top-k is: u16
//   (-1 as 0xFFFF, padded to 4 bytes) when every id fits, flagged
//   `topk16: true`, else i32. Ids index a compressed store, so below 2^16
//   rows (a 64k context at ratio 1) they always fit; half the bytes either way
//   reproduce the same Int32Array on the far side.
// The header carries `side: { owners: [{ o, j0, n }], keepWords, topk, topk16? }`.

import { F32 } from './kernels.js';
import { toF16, fromF16 } from '../f16.js';

const pad4 = (b) => b + ((4 - (b % 4)) % 4);

// The compressed rows a job of T tokens after `past` adds to a ratio-r store.
export function compSpan(r, past, T) {
    const j0 = Math.floor(past / r);
    return { j0, n: Math.floor((past + T) / r) - j0 };
}

// Mask words per token once the candidate source's store holds `end` tokens.
function keepWordsAt(ds, end) {
    const nCand = Math.floor(end / ds.ratios[ds.cand.source]);
    return nCand > 0 ? Math.ceil(nCand / (ds.cand.bs * 32)) : 0;
}

// The index source whose top-k the blocks from `b` on reuse, when it lies
// before `b`; else -1. The first compressed block at or after `b` decides:
// either it is a source itself, or it reads the last source before it.
export function topkSourceAt(d, b) {
    const ds = d.ds;
    for (let L = b; L < d.n_layer; L++) {
        if (ds.ratios[L]) return ds.sourceOf[L] < b ? ds.sourceOf[L] : -1;
    }
    return -1;
}

// What crosses boundary position `pos` (block pos - 1 is the first after it):
// every owner `o` before that block still read at or after it, whether the
// candidate mask is (an upstream candidate source, and a later source masked
// over the same owner), and whether the top-k is (topkSourceAt).
export function sideNeed(d, pos) {
    const ds = d.ds, b = pos - 1;
    if (b <= 0 || b >= d.n_layer) return { owners: [], needCand: false, topk: false };
    const owners = ds.owners.filter((o) => o < b && ds.ownerOf.some((ow, L) => L >= b && ow === o));
    const src = ds.cand.source;
    const needCand = src >= 0 && src < b
        && ds.sources.some((L) => L >= b && L > src && ds.ownerOf[L] === ds.ownerOf[src]);
    return { owners, needCand, topk: topkSourceAt(d, b) >= 0 };
}

export const hasSide = (need) => !!need && (need.owners.length > 0 || need.needCand || need.topk);

// Check a job's side against what its first block needs and view it as
// { owners: Map(o -> { o, j0, n, compU16, idxKU16 }), keep: { words, expectWords, u32 } | null,
//   topk: Int32Array [T, index.topk] | null }.
// Null when nothing is needed. Throws on a missing or short side.
export function parseSide(d, h, side, T, need) {
    if (!hasSide(need)) return null;
    const meta = h.side;
    if (!meta || typeof meta !== 'object' || !Array.isArray(meta.owners)) {
        throw new Error(`position ${h.pos} needs a side payload for upstream state`);
    }
    const ds = d.ds, HD = d.head_dim, ixDim = ds.index.dim;
    const byOwner = new Map(meta.owners.filter((e) => Number.isInteger(e?.o)).map((e) => [e.o, e]));
    let expectBytes = 0;
    for (const o of need.owners) {
        const { j0, n } = compSpan(ds.ratios[o], h.past, T);
        const got = byOwner.get(o);
        if (!got || got.j0 !== j0 || got.n !== n) {
            throw new Error(`position ${h.pos}: upstream owner ${o} side mismatch `
                + `(got ${JSON.stringify(got)}, expected j0=${j0}, n=${n})`);
        }
        if (n > 0) expectBytes += pad4(n * HD * 2) + pad4(n * ixDim * 2);
    }
    let expectWords = 0, words = 0;
    if (need.needCand) {
        expectWords = keepWordsAt(ds, h.past + T);
        words = Number.isInteger(meta.keepWords) && meta.keepWords >= 0 ? meta.keepWords : -1;
        if (words < expectWords) {
            throw new Error(`position ${h.pos}: candidate mask needs ${expectWords} words/row `
                + `(got ${meta.keepWords})`);
        }
        expectBytes += T * words * 4;
    }
    const k = ds.index.topk;
    if (need.topk) {
        if (meta.topk !== k) {
            throw new Error(`position ${h.pos}: the top-k rows need ${k} ids/row (got ${meta.topk})`);
        }
        expectBytes += meta.topk16 ? pad4(T * k * 2) : T * k * 4;
    }
    const raw = side instanceof Uint8Array ? side
        : side?.byteLength > 0 ? new Uint8Array(side.buffer, side.byteOffset, side.byteLength) : null;
    if (expectBytes > 0 && (!raw || raw.byteLength < expectBytes)) {
        throw new Error(`position ${h.pos}: side payload is ${raw?.byteLength ?? 0} B, `
            + `expected ${expectBytes} B`);
    }
    // A copy, so the typed views below are aligned whatever the frame's offset.
    const buf = expectBytes > 0 ? new ArrayBuffer(expectBytes) : null;
    if (buf) new Uint8Array(buf).set(raw.subarray(0, expectBytes));
    let off = 0;
    const owners = new Map();
    for (const o of need.owners) {
        const { j0, n } = byOwner.get(o);
        let compU16 = null, idxKU16 = null;
        if (n > 0) {
            compU16 = new Uint16Array(buf, off, n * HD);
            off += pad4(n * HD * 2);
            idxKU16 = new Uint16Array(buf, off, n * ixDim);
            off += pad4(n * ixDim * 2);
        }
        owners.set(o, { o, j0, n, compU16, idxKU16 });
    }
    let keep = null;
    if (need.needCand && words > 0) {
        keep = { words, expectWords, u32: new Uint32Array(buf, off, T * words) };
        off += T * words * 4;
    }
    let topk = null;
    if (need.topk && meta.topk16) {
        const u = new Uint16Array(buf, off, T * k);
        topk = new Int32Array(T * k);
        for (let i = 0; i < u.length; i++) topk[i] = u[i] === 0xFFFF ? -1 : u[i];
    } else if (need.topk) topk = new Int32Array(buf, off, T * k);
    return { owners, keep, topk };
}

// Frame owner rows, mask rows and top-k rows ([T, k] i32, or null) as
// { meta, bytes } (bytes null when empty).
export function packSide(T, owners, keep, topk = null) {
    let total = 0;
    for (const e of owners) if (e.n > 0) total += pad4(e.compU16.byteLength) + pad4(e.idxKU16.byteLength);
    const keepWords = keep?.words ?? 0;
    total += T * keepWords * 4;
    // The top-k as u16 when every id fits (see the layout above).
    let topk16 = null;
    if (topk) {
        let fits = true;
        for (let i = 0; i < topk.length && fits; i++) fits = topk[i] >= -1 && topk[i] < 0xFFFF;
        if (fits) {
            topk16 = new Uint16Array(topk.length);
            for (let i = 0; i < topk.length; i++) topk16[i] = topk[i] < 0 ? 0xFFFF : topk[i];
        }
        total += topk16 ? pad4(topk16.byteLength) : topk.byteLength;
    }
    const bytes = total > 0 ? new Uint8Array(total) : null;
    let off = 0;
    const put = (a, len = a.byteLength) => {
        bytes.set(new Uint8Array(a.buffer, a.byteOffset, len), off);
        off += pad4(len);
    };
    for (const e of owners) {
        if (e.n <= 0) continue;
        put(e.compU16);
        put(e.idxKU16);
    }
    if (keepWords > 0) put(keep.u32, T * keepWords * 4);
    if (topk) put(topk16 ?? topk);
    return { meta: { owners: owners.map(({ o, j0, n }) => ({ o, j0, n })), keepWords,
                     topk: topk ? topk.length / T : 0, ...(topk16 && { topk16: true }) }, bytes };
}

// Before a pass: an incoming side's owner rows into the session's mirror
// stores, its mask rows into s.keep at this job's width, and its top-k rows
// into s.topk (the peer's first compressed blocks read them until its own
// first source overwrites them, as in a one-peer pass).
export function writeSideIn(device, d, cache, s, inSide, T) {
    if (!inSide) return;
    const HD = d.head_dim, ixDim = d.ds.index.dim;
    for (const e of inSide.owners.values()) {
        if (e.n <= 0 || !cache.comp[e.o]) continue;
        if (e.j0 + e.n > cache.cap[e.o]) {
            throw new Error(`layer ${e.o}: compressed store full (${cache.cap[e.o]} rows)`);
        }
        if (cache.f16) {
            device.queue.writeBuffer(cache.comp[e.o], e.j0 * HD * 2, e.compU16);
            device.queue.writeBuffer(cache.idxK[e.o], e.j0 * ixDim * 2, e.idxKU16);
        } else {
            device.queue.writeBuffer(cache.comp[e.o], e.j0 * HD * F32, fromF16(e.compU16));
            device.queue.writeBuffer(cache.idxK[e.o], e.j0 * ixDim * F32, fromF16(e.idxKU16));
        }
    }
    const k = inSide.keep;
    if (k && k.expectWords > 0) {
        let src = k.u32;
        if (k.words !== k.expectWords) {
            src = new Uint32Array(T * k.expectWords);
            const w = Math.min(k.words, k.expectWords);
            for (let t = 0; t < T; t++) src.set(k.u32.subarray(t * k.words, t * k.words + w), t * k.expectWords);
        }
        device.queue.writeBuffer(s.keep, 0, src);
    }
    if (inSide.topk) device.queue.writeBuffer(s.topk, 0, inSide.topk);
}

// After a pass is encoded: copy what this peer made of `need` (owners among
// blocks [bLo, bHi), the mask if the candidate source is among them, the
// top-k if its source is) into `readback` from byte `at`. `bHi` is the
// boundary's block. Returns the copies to read back and the end.
export function copySideOut(enc, d, cache, s, readback, at, need, past, T, bLo, bHi) {
    const ds = d.ds, HD = d.head_dim, ixDim = ds.index.dim, elem = cache.f16 ? 2 : F32;
    const owners = [];
    for (const o of need.owners) {
        if (o < bLo || o >= bHi) continue;
        const { j0, n } = compSpan(ds.ratios[o], past, T);
        const c = { o, j0, n, compOff: at, idxKOff: at };
        if (n > 0) {
            enc.copyBufferToBuffer(cache.comp[o], j0 * HD * elem, readback, at, n * HD * elem);
            at += n * HD * elem;
            c.idxKOff = at;
            enc.copyBufferToBuffer(cache.idxK[o], j0 * ixDim * elem, readback, at, n * ixDim * elem);
            at += n * ixDim * elem;
        }
        owners.push(c);
    }
    let keep = null;
    if (need.needCand && ds.cand.source >= bLo && ds.cand.source < bHi) {
        const words = keepWordsAt(ds, past + T);
        keep = { words, off: at };
        if (words > 0) {
            enc.copyBufferToBuffer(s.keep, 0, readback, at, T * words * 4);
            at += T * words * 4;
        }
    }
    let topk = null;
    if (need.topk && topkSourceAt(d, bHi) >= bLo) {
        topk = { off: at };
        enc.copyBufferToBuffer(s.topk, 0, readback, at, T * ds.index.topk * 4);
        at += T * ds.index.topk * 4;
    }
    return { copies: { owners, keep, topk }, end: at };
}

// From the mapped readback: the outgoing side, this peer's rows (rounded to
// f16 once, as the boundary rows are) and what it passes on from `inSide`.
// Returns { owners, keep, topk } for packSide() and logSide().
export function readSideOut(d, cache, mapped, copies, need, inSide, T) {
    const HD = d.head_dim, ixDim = d.ds.index.dim;
    const view = (off, len) => (cache.f16 ? new Uint16Array(mapped, off, len)
                                          : toF16(new Float32Array(mapped, off, len)));
    const mine = new Map(copies.owners.map((c) => [c.o, c]));
    const owners = need.owners.map((o) => {
        const c = mine.get(o);
        if (!c) return inSide.owners.get(o);
        return { o, j0: c.j0, n: c.n,
                 compU16: c.n > 0 ? view(c.compOff, c.n * HD) : null,
                 idxKU16: c.n > 0 ? view(c.idxKOff, c.n * ixDim) : null };
    });
    let keep = null;
    if (need.needCand) {
        const k = copies.keep;
        if (k) keep = k.words > 0 ? { words: k.words, u32: new Uint32Array(mapped, k.off, T * k.words) } : null;
        else if (inSide?.keep) keep = { words: inSide.keep.words, u32: inSide.keep.u32 };
    }
    let topk = null;
    if (need.topk) {
        topk = copies.topk ? new Int32Array(mapped, copies.topk.off, T * d.ds.index.topk) : inSide.topk;
    }
    return { owners, keep, topk };
}

// Record a job's outgoing side in its boundary log (stage.js #log), at
// absolute positions like the rows, and give the log `sliceSide(past, n)`:
// the side a replay chunk of those rows carries (route.js replay()).
// `chunk` is the log's first capacity in tokens; it doubles up to `nMax`.
export function logSide(log, d, need, out, past, T, { nMax, chunk }) {
    const ds = d.ds, HD = d.head_dim, ixDim = ds.index.dim;
    let sl = log.side;
    if (!sl) {
        const owners = new Map();
        for (const o of need.owners) {
            const maxComp = Math.max(1, Math.ceil(nMax / ds.ratios[o]));
            const cap = Math.min(chunk, maxComp);
            owners.set(o, { maxComp, comp: new Uint16Array(cap * HD), idxK: new Uint16Array(cap * ixDim) });
        }
        let keep = null;
        if (need.needCand) {
            const maxWords = Math.max(1, keepWordsAt(ds, nMax));
            keep = { maxWords, u32: new Uint32Array(Math.min(chunk, nMax) * maxWords) };
        }
        const topk = need.topk ? new Int32Array(Math.min(chunk, nMax) * ds.index.topk) : null;
        sl = log.side = { need, owners, keep, topk };
        log.sliceSide = (from, n) => {
            const sliced = sl.need.owners.map((o) => {
                const { j0, n: m } = compSpan(ds.ratios[o], from, n);
                const st = sl.owners.get(o);
                return { o, j0, n: m,
                         compU16: m > 0 ? st.comp.subarray(j0 * HD, (j0 + m) * HD) : null,
                         idxKU16: m > 0 ? st.idxK.subarray(j0 * ixDim, (j0 + m) * ixDim) : null };
            });
            let keepOut = null;
            if (sl.keep) {
                const words = keepWordsAt(ds, from + n);
                if (words > 0) {
                    const { maxWords, u32 } = sl.keep;
                    const u = new Uint32Array(n * words);
                    const w = Math.min(words, maxWords);
                    for (let t = 0; t < n; t++) {
                        const at = (from + t) * maxWords;
                        u.set(u32.subarray(at, at + w), t * words);
                    }
                    keepOut = { words, u32: u };
                }
            }
            const k = ds.index.topk;
            return packSide(n, sliced, keepOut, sl.topk?.subarray(from * k, (from + n) * k) ?? null);
        };
    }
    for (const e of out.owners) {
        const st = sl.owners.get(e.o);
        if (!st || e.n <= 0) continue;
        const end = e.j0 + e.n;
        if (end * HD > st.comp.length) {
            let cap = st.comp.length / HD;
            while (cap < end) cap = Math.min(st.maxComp, cap * 2);
            st.comp = grow(st.comp, cap * HD);
            st.idxK = grow(st.idxK, cap * ixDim);
        }
        st.comp.set(e.compU16, e.j0 * HD);
        st.idxK.set(e.idxKU16, e.j0 * ixDim);
    }
    if (sl.keep) {
        const { maxWords } = sl.keep;
        const end = past + T;
        if (end * maxWords > sl.keep.u32.length) {
            let cap = sl.keep.u32.length / maxWords;
            while (cap < end) cap = Math.min(nMax, cap * 2);
            sl.keep.u32 = grow(sl.keep.u32, cap * maxWords);
        }
        // A token's mask row is causal: wider replay chunks only add zeros.
        const inW = out.keep?.words ?? 0, w = Math.min(inW, maxWords);
        for (let t = 0; t < T; t++) {
            const at = (past + t) * maxWords;
            sl.keep.u32.fill(0, at, at + maxWords);
            if (w > 0) sl.keep.u32.set(out.keep.u32.subarray(t * inW, t * inW + w), at);
        }
    }
    // Top-k rows are causal too, so a replay chunk of any width slices them.
    if (sl.topk) {
        const k = ds.index.topk, end = past + T;
        if (end * k > sl.topk.length) {
            let cap = sl.topk.length / k;
            while (cap < end) cap = Math.min(nMax, cap * 2);
            sl.topk = grow(sl.topk, cap * k);
        }
        sl.topk.set(out.topk, past * k);
    }
}

function grow(a, len) {
    const b = new a.constructor(len);
    b.set(a);
    return b;
}
