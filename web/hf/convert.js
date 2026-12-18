// Produces a ClusterChat weight file's bytes from a HuggingFace checkpoint,
// following a recipe from ingest.js. The output is byte-identical to what
// tools/convert_hf.py writes for the same checkpoint and dtype, which is what
// lets every peer convert for itself and still hold the same weights.
//
// Memory is bounded by the chunk, not the tensor: rows are read, converted
// and yielded a few thousand at a time. q8 scales run along a row, so a
// tensor quantized in chunks has the same bytes as one quantized whole.

import { toF16 } from '../f16.js';
import { Q8_GROUP, PLE_GROUP, storedDtype, layout } from './ingest.js';
import { BYTES, PIECE, decode } from './safetensors.js';

// Values read per chunk: 16 MiB of f32, one 8 MiB range of a bf16 checkpoint.
const CHUNK_VALUES = 4 * 1024 * 1024;

// Values converted between two pauses. A peer converts in the thread that
// also serves the mesh's tokens (the engine's worker), and may still be
// loading more blocks while it serves the ones it has. Quantizing a whole
// chunk holds that thread for tens of milliseconds, which every token in
// flight then waits behind; a slice of this size holds it for a few.
const SLICE_VALUES = 512 * 1024;

// Let whatever else is queued on this thread run. scheduler.yield() where
// there is one (it resumes ahead of timers); a zero timeout elsewhere.
const pause = () => (globalThis.scheduler?.yield ? globalThis.scheduler.yield()
    : new Promise((resolve) => { setTimeout(resolve, 0); }));

// Adding then subtracting 1.5 * 2^52 rounds a double to the nearest integer,
// ties to even: numpy's rint, which Math.round (ties up) is not.
const RINT = 6755399441055744;

// f32 [n, K] → int8 [n, K] and one f32 scale per group of `group` along K.
// Symmetric, clipped to [-127, 127]. Every step is the f32 arithmetic numpy
// does: the scale is an f32 quotient, and so is each value over its scale.
export function quantizeQ8(a, n, K, group = Q8_GROUP) {
    const ngroup = Math.ceil(K / group);
    const q = new Int8Array(n * K);
    const scales = new Float32Array(n * ngroup);
    for (let r = 0; r < n; r++) {
        const row = r * K;
        for (let g = 0; g < ngroup; g++) {
            const lo = row + g * group, hi = Math.min(row + K, lo + group);
            let max = 0;
            for (let i = lo; i < hi; i++) {
                const v = Math.abs(a[i]);
                if (v > max) max = v;
            }
            let s = Math.fround(max / 127);
            // An all-zero group would divide by zero; any scale reproduces it.
            if (s === 0) s = 1;
            scales[r * ngroup + g] = s;
            for (let i = lo; i < hi; i++) {
                const x = (Math.fround(a[i] / s) + RINT) - RINT;
                q[i] = x > 127 ? 127 : x < -127 ? -127 : x;
            }
        }
    }
    return { q, scales };
}

// f32 → half bits, as numpy's astype(float16), refusing an overflow: real
// weights are far below 65504, so one means the checkpoint is wrong.
function toHalf(a, name) {
    const out = toF16(a);
    for (let i = 0; i < out.length; i++) {
        // 65520 is where round-to-nearest leaves the largest finite half.
        if ((out[i] & 0x7fff) === 0x7bff && Math.abs(a[i]) >= 65520) {
            throw new Error(`${name}: a weight overflowed f16 (|w| = ${Math.abs(a[i])})`);
        }
    }
    return out;
}

const bytesOf = (arr) => new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);

// Source reads kept in flight ahead of the conversion: the next tensors
// download while this one is quantized. Bounded by values held (memory) and
// by requests (a block of small tensors is otherwise one round trip each).
const AHEAD_VALUES = 4 * CHUNK_VALUES;
const AHEAD_READS = 8;

// The source reads one output tensor needs, in the order they are consumed.
function* readsOf(spec) {
    const w = spec.shape.slice(1).reduce((a, b) => a * b, 1);
    const srcW = spec.srcWidth ?? w;
    const step = Math.max(1, Math.floor(CHUNK_VALUES / srcW));
    for (const part of spec.parts) {
        for (let r = 0; r < part.n; r += step) {
            yield { key: part.key, r0: part.r0 + r, n: Math.min(step, part.n - r), srcW };
        }
    }
}

// Hands out a file's reads in order, having already started the next few.
// Owns an AbortController so early cancellation stops all in-flight fetches.
class ReadAhead {
    constructor(shards, reads, signal = null) {
        this.shards = shards;
        this.reads = reads[Symbol.iterator]();
        this.queue = [];
        this.inflight = new Set();
        this.held = 0;
        this.done = false;
        this.aborted = Boolean(signal?.aborted);
        this.extSignal = signal;
        this.onExtAbort = () => this.abort();
        if (signal && !this.aborted) signal.addEventListener('abort', this.onExtAbort, { once: true });
    }

    #fill() {
        while (!this.done && !this.aborted && this.queue.length < AHEAD_READS
               && (this.queue.length === 0 || this.held < AHEAD_VALUES)) {
            const { value, done } = this.reads.next();
            if (done) { this.done = true; break; }
            const ac = new AbortController();
            this.inflight.add(ac);
            const p = this.shards.rows(value.key, value.r0, value.n, value.srcW, { signal: ac.signal });
            p.finally(() => this.inflight.delete(ac)).catch(() => {});
            this.queue.push({ p, values: value.n * value.srcW });
            this.held += value.n * value.srcW;
        }
    }

    next() {
        this.#fill();
        const item = this.queue.shift();
        if (!item) return Promise.reject(Object.assign(new Error('the operation was aborted'), { name: 'AbortError' }));
        this.held -= item.values;
        return item.p;
    }

    abort() {
        this.done = true;
        this.aborted = true;
        if (this.extSignal) this.extSignal.removeEventListener('abort', this.onExtAbort);
        for (const ac of this.inflight) ac.abort();
        this.inflight.clear();
    }
}

// Coalesces contiguous row reads on a single stacked tensor (gate_up_proj or
// down_proj) into PIECE-sized range requests aligned to expert boundaries,
// prefetching one window ahead and aborting cleanly on cancellation.
class CoalescedSpan {
    constructor(shards, key, firstExpert, lastExpert, rowsPerExpert, width, signal) {
        this.shards = shards;
        this.key = key;
        this.rowsPerExpert = rowsPerExpert;
        this.width = width;
        this.signal = signal;
        this.endRow = lastExpert * rowsPerExpert;
        const t = shards.info(key);
        const elemBytes = BYTES[t.dtype] || 0;
        const expertBytes = elemBytes ? rowsPerExpert * width * elemBytes : Infinity;
        this.batchRows = expertBytes <= PIECE ? Math.max(1, Math.floor(PIECE / expertBytes)) * rowsPerExpert : 0;
        this.cur = null;
        this.nextWin = null;
        this.nextStart = firstExpert * rowsPerExpert;
    }

    #start(r0) {
        if (r0 >= this.endRow) return null;
        const n = Math.min(this.batchRows, this.endRow - r0);
        const promise = this.shards.rawRows(this.key, r0, n, this.width, { signal: this.signal });
        promise.catch(() => {});
        return { r0, n, promise };
    }

    async read(r0, n) {
        if (!this.batchRows) return this.shards.rows(this.key, r0, n, this.width, { signal: this.signal });
        while (!this.cur || r0 >= this.cur.r0 + this.cur.n) {
            if (this.nextWin) {
                this.cur = this.nextWin;
                this.nextWin = null;
            } else {
                this.cur = this.#start(Math.max(r0, this.nextStart));
                this.nextStart = this.cur ? this.cur.r0 + this.cur.n : this.endRow;
            }
            if (this.cur && !this.nextWin && this.nextStart < this.endRow) {
                this.nextWin = this.#start(this.nextStart);
                if (this.nextWin) this.nextStart = this.nextWin.r0 + this.nextWin.n;
            }
        }
        const { raw, dtype, elemBytes } = await this.cur.promise;
        const lo = (r0 - this.cur.r0) * this.width * elemBytes;
        const hi = lo + n * this.width * elemBytes;
        return decode(raw.subarray(lo, hi), dtype);
    }
}

function stackedLayout(shards, file, first, last) {
    if (first >= last) return null;
    const specs = file.expert(first);
    if (specs.length !== 3) return null;
    const [gate, up, down] = specs;
    if (gate.parts.length !== 1 || up.parts.length !== 1 || down.parts.length !== 1) return null;
    const gp = gate.parts[0], upP = up.parts[0], dp = down.parts[0];
    if (gp.key !== upP.key || gp.r0 + gp.n !== upP.r0) return null;
    const gateW = gate.srcWidth ?? gate.shape.slice(1).reduce((a, b) => a * b, 1);
    const upW = up.srcWidth ?? up.shape.slice(1).reduce((a, b) => a * b, 1);
    const downW = down.srcWidth ?? down.shape.slice(1).reduce((a, b) => a * b, 1);
    if (gateW !== upW) return null;
    const guRows = gp.n + upP.n;
    const downRows = dp.n;
    if (gp.r0 !== first * guRows || dp.r0 !== first * downRows) return null;
    // Only coalesce when at least one stacked tensor's per-expert span fits in
    // PIECE; for huge experts (> PIECE each), ReadAhead gives better pipelining.
    const guElem = BYTES[shards.info(gp.key).dtype] || 0;
    const downElem = BYTES[shards.info(dp.key).dtype] || 0;
    const guFits = guElem > 0 && guRows * gateW * guElem <= PIECE;
    const downFits = downElem > 0 && downRows * downW * downElem <= PIECE;
    if (!guFits && !downFits) return null;
    return {
        gateUp: { key: gp.key, rowsPerExpert: guRows, width: gateW, coalesce: guFits },
        down: { key: dp.key, rowsPerExpert: downRows, width: downW, coalesce: downFits },
    };
}

class StackedExpertAhead {
    constructor(shards, file, first, last, layout, signal = null) {
        this.ac = new AbortController();
        this.extSignal = signal;
        this.onExtAbort = () => this.abort();
        if (signal) {
            if (signal.aborted) this.ac.abort();
            else signal.addEventListener('abort', this.onExtAbort, { once: true });
        }
        const keyReads = (targetKey) => (function* () {
            for (let e = first; e < last; e++) {
                for (const s of file.expert(e)) {
                    for (const r of readsOf(s)) if (r.key === targetKey) yield r;
                }
            }
        })();
        this.children = [];
        const makeReader = (info) => {
            if (info.coalesce) {
                const span = new CoalescedSpan(shards, info.key, first, last,
                    info.rowsPerExpert, info.width, this.ac.signal);
                return (r) => span.read(r.r0, r.n);
            }
            const ra = new ReadAhead(shards, keyReads(info.key), this.ac.signal);
            this.children.push(ra);
            return () => ra.next();
        };
        this.readers = new Map([
            [layout.gateUp.key, makeReader(layout.gateUp)],
            [layout.down.key, makeReader(layout.down)],
        ]);
        this.reads = (function* () {
            for (let e = first; e < last; e++) for (const s of file.expert(e)) yield* readsOf(s);
        })();
    }

    next() {
        const { value, done } = this.reads.next();
        if (done) return Promise.reject(new Error('unexpected end of stacked expert reads'));
        return this.readers.get(value.key)(value);
    }

    abort() {
        if (this.extSignal) this.extSignal.removeEventListener('abort', this.onExtAbort);
        if (!this.ac.signal.aborted) this.ac.abort();
        for (const c of this.children) c.abort();
    }
}

// One output tensor's values, in row chunks of f32.
async function* rowChunks(ahead, spec) {
    const w = spec.shape.slice(1).reduce((a, b) => a * b, 1);
    const col0 = spec.col0 ?? 0;
    for (const { n, srcW } of readsOf(spec)) {
        let a = await ahead.next();
        if (srcW !== w) {
            // A column slice of the source rows (the MTP fc's two halves).
            const cut = new Float32Array(n * w);
            for (let i = 0; i < n; i++) cut.set(a.subarray(i * srcW + col0, i * srcW + col0 + w), i * w);
            a = cut;
        }
        if (spec.add) for (let i = 0; i < a.length; i++) a[i] += spec.add;
        yield { a, n, w };
    }
}

// One tensor as stored: its values, then for q8 all of its scales.
async function* tensorBytes(ahead, spec, dtype) {
    const per = storedDtype(spec, dtype);
    const scales = [];
    for await (const { a, n, w } of rowChunks(ahead, spec)) {
        if (per === 'f32') { yield bytesOf(a); continue; }
        // In row slices, pausing between them. Rows convert independently
        // (q8's scales run along a row), so the bytes are the same as for
        // the chunk whole.
        const rows = Math.max(1, Math.floor(SLICE_VALUES / w));
        for (let r = 0; r < n; r += rows) {
            const m = Math.min(rows, n - r);
            const part = a.subarray(r * w, (r + m) * w);
            if (per === 'f16') yield bytesOf(toHalf(part, spec.name));
            else {
                const out = quantizeQ8(part, m, w);
                yield bytesOf(out.q);
                scales.push(out.scales);
            }
            if (r + m < n) await pause();
        }
    }
    for (const s of scales) yield bytesOf(s);
}

// Source tensors a recipe cuts more than one piece from. Read whole once
// (Shards.pin) rather than one range per piece.
function shared(specs) {
    const seen = new Map();
    for (const spec of specs) for (const p of spec.parts) seen.set(p.key, (seen.get(p.key) ?? 0) + 1);
    return [...seen].filter(([, c]) => c > 1).map(([k]) => k);
}

// The PLE n-gram table: one fixed-size record per row, in the build's dtype
// (q8: the row's int8 values, then one f32 scale per PLE_GROUP of them, so a
// reader fetching one record has everything to dequantize it). The table can
// be tens of gigabytes; a reader asks for a row at a time, and only the rows
// a range touches are read from the checkpoint.
async function* pleBytes(shards, file, dtype, from, to, clip, signal = null) {
    const ac = new AbortController();
    const onAbort = () => ac.abort();
    if (signal) {
        if (signal.aborted) ac.abort();
        else signal.addEventListener('abort', onAbort, { once: true });
    }
    const { width, rowBytes } = file;
    const first = Math.floor(from / rowBytes), last = Math.min(file.rows, Math.ceil(to / rowBytes));
    const step = Math.max(1, Math.floor(SLICE_VALUES / width));
    let base = 0;                                    // the part's first row in the table
    try {
        for (const part of file.parts) {
            const lo = Math.max(first, base), hi = Math.min(last, base + part.rows);
            for (let r = lo; r < hi; r += step) {
                const n = Math.min(step, hi - r);
                const a = await shards.rows(part.key, r - base, n, width, { signal: ac.signal });
                let out;
                if (dtype === 'f32') out = bytesOf(a);
                else if (dtype === 'f16') out = bytesOf(toHalf(a, 'ple'));
                else {
                    const { q, scales } = quantizeQ8(a, n, width, PLE_GROUP);
                    const groups = width / PLE_GROUP, sb = bytesOf(scales), qb = bytesOf(q);
                    out = new Uint8Array(n * rowBytes);
                    for (let i = 0; i < n; i++) {
                        out.set(qb.subarray(i * width, (i + 1) * width), i * rowBytes);
                        out.set(sb.subarray(i * groups * 4, (i + 1) * groups * 4), i * rowBytes + width);
                    }
                }
                const piece = clip(out, r * rowBytes);
                if (piece) yield piece;
                if (r + n < hi) await pause();
            }
            base += part.rows;
        }
    } finally {
        if (signal) signal.removeEventListener('abort', onAbort);
        if (!ac.signal.aborted) ac.abort();
    }
}

// --- experts stored as many small tensors, copied as they are ---
//
// DeepSeek V4.1 keeps each routed expert's three matrices and their scales as
// six separate tensors (2,304 per layer), one layer per shard, ordered by
// name as strings: every scale (experts 0, 1, 10, 100, ...) before every
// weight. Read one tensor at a time, a layer's experts would be ~2,300 range
// requests to the CDN. So the pieces a stretch of records needs are sorted by
// their place in the shard and merged into spans of up to SPAN_MAX, each one
// request; records are then cut out of the spans in expert order.
//
// Memory is bounded by planning WINDOW_BYTES of pieces at a time (in record
// order) and fetching one window ahead of the one being assembled.
export const SPAN_MAX = 32 * 1024 * 1024;
export const SPAN_GAP = 1024 * 1024;           // bytes read and thrown away to join two pieces
export const WINDOW_BYTES = 128 * 1024 * 1024;
const SPAN_PARALLEL = 4;

// pieces: [{ path, at, bytes }] → spans [{ path, from, to, pieces }], each
// piece in exactly one span, spans at most `max` bytes unless one piece is.
export function planSpans(pieces, { max = SPAN_MAX, gap = SPAN_GAP } = {}) {
    const sorted = [...pieces].sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : a.at - b.at));
    const spans = [];
    let cur = null;
    for (const p of sorted) {
        const end = p.at + p.bytes;
        if (cur && p.path === cur.path && p.at - cur.to <= gap && Math.max(cur.to, end) - cur.from <= max) {
            cur.to = Math.max(cur.to, end);
            cur.pieces.push(p);
        } else {
            cur = { path: p.path, from: p.at, to: end, pieces: [p] };
            spans.push(cur);
        }
    }
    return spans;
}

// At most `n` of the returned function's tasks run at once, in call order.
function limiter(n) {
    let active = 0;
    const queue = [];
    const pump = () => {
        while (active < n && queue.length) {
            active++;
            const { fn, resolve, reject } = queue.shift();
            fn().then(resolve, reject).finally(() => { active--; pump(); });
        }
    };
    return (fn) => new Promise((resolve, reject) => { queue.push({ fn, resolve, reject }); pump(); });
}

async function* copiedRecords(shards, file, first, last, clip, signal) {
    const ac = new AbortController();
    const onAbort = () => ac.abort();
    if (signal) {
        if (signal.aborted) ac.abort();
        else signal.addEventListener('abort', onAbort, { once: true });
    }
    // Where each source tensor lands in its record (the same for every expert).
    const { entries } = layout(file.expert(first), 'q8');
    const piecesOf = (e) => file.expert(e).flatMap((spec, i) => {
        const at = entries[i];
        return [[spec.raw.weight, at.offset, at.size], [spec.raw.scale, at.scales_offset, at.scales_size]].map(([key, dst, size]) => {
            const t = shards.info(key);
            if (t.bytes !== size) throw new Error(`${key}: ${t.bytes} bytes where its record slot holds ${size}`);
            return { path: t.path, at: t.at, bytes: t.bytes, e, dst };
        });
    });
    const run = limiter(SPAN_PARALLEL);
    const start = (s) => {
        if (s >= last) return null;
        const pieces = [];
        let e = s, bytes = 0;
        while (e < last) {
            const ps = piecesOf(e);
            const b = ps.reduce((a, p) => a + p.bytes, 0);
            if (e > s && bytes + b > WINDOW_BYTES) break;
            pieces.push(...ps);
            bytes += b;
            e++;
        }
        const spans = planSpans(pieces);
        // The span the first record needs goes first.
        const firstOf = (sp) => Math.min(...sp.pieces.map((p) => p.e));
        spans.sort((a, b) => firstOf(a) - firstOf(b));
        for (const sp of spans) {
            sp.data = run(() => shards.span(sp.path, sp.from, sp.to, { signal: ac.signal }));
            sp.data.catch(() => {});
            for (const p of sp.pieces) p.span = sp;
        }
        const byExpert = new Map();
        for (const p of pieces) {
            if (!byExpert.has(p.e)) byExpert.set(p.e, []);
            byExpert.get(p.e).push(p);
        }
        return { from: s, to: e, byExpert };
    };
    try {
        let win = start(first);
        let ahead = win && start(win.to);
        while (win) {
            for (let e = win.from; e < win.to; e++) {
                const record = new Uint8Array(file.record);
                for (const p of win.byExpert.get(e)) {
                    const buf = await p.span.data;
                    const lo = p.at - p.span.from;
                    record.set(buf.subarray(lo, lo + p.bytes), p.dst);
                }
                const part = clip(record, e * file.record);
                if (part) yield part;
            }
            win = ahead;
            ahead = win && start(win.to);
        }
    } finally {
        if (signal) signal.removeEventListener('abort', onAbort);
        ac.abort();
    }
}

// A file's bytes, in order, as an async iterator of Uint8Array chunks.
// `file` is one of ingest.js describe()'s files. `from`/`to` bound the bytes
// wanted (to exclusive): tensors and expert records wholly outside the range
// are never read from the source, so the final norm at the end of client.bin
// costs a few KB, not the embedding table before it.
export async function* fileBytes(shards, file, dtype, { from = 0, to = file.size, signal = null } = {}) {
    // Trim a produced chunk that starts at file offset `at` to the range.
    const clip = (chunk, at) => {
        const lo = Math.max(from - at, 0), hi = Math.min(to - at, chunk.byteLength);
        return lo >= hi ? null : (lo === 0 && hi === chunk.byteLength) ? chunk : chunk.subarray(lo, hi);
    };
    if (file.kind === 'tensors') {
        const wanted = file.specs.filter((_, i) => {
            const e = file.entries[i];
            return e.offset < to && e.offset + e.size + (e.scales_size ?? 0) > from;
        });
        const full = from === 0 && to === file.size;
        const span = Math.max(0, to - from);
        const toPin = shared(wanted).filter((key) => full || span >= shards.info(key).bytes / 2);
        const pinnedKeys = [];
        let ahead = null;
        try {
            // Wait for every started pin() to settle before throwing so any
            // in-flight pin that resolves after a sibling fails is still unpinned.
            const results = await Promise.allSettled(toPin.map(async (key) => {
                if (await shards.pin(key, { signal })) pinnedKeys.push(key);
            }));
            const failed = results.find((r) => r.status === 'rejected');
            if (failed) throw failed.reason;
            ahead = new ReadAhead(shards, (function* () { for (const s of wanted) yield* readsOf(s); })(), signal);
            for (const spec of wanted) {
                let at = file.entries[file.specs.indexOf(spec)].offset;
                for await (const chunk of tensorBytes(ahead, spec, dtype)) {
                    const part = clip(chunk, at);
                    at += chunk.byteLength;
                    if (part) yield part;
                }
            }
        } finally {
            ahead?.abort();
            if (pinnedKeys.length) shards.unpin(pinnedKeys);
        }
        return;
    }
    if (file.kind === 'ple') { yield* pleBytes(shards, file, dtype, from, to, clip, signal); return; }
    // Expert records: gate | up | down, each stored like any projection,
    // zero-padded to the record size so a disk tier reads one aligned block.
    const first = Math.floor(from / file.record);
    const last = Math.min(file.count, Math.ceil(to / file.record));
    if (first < last && file.expert(first).every((s) => s.stored)) {
        yield* copiedRecords(shards, file, first, last, clip, signal);
        return;
    }
    const stacked = stackedLayout(shards, file, first, last);
    const ahead = stacked
        ? new StackedExpertAhead(shards, file, first, last, stacked, signal)
        : new ReadAhead(shards, (function* () {
            for (let e = first; e < last; e++) for (const s of file.expert(e)) yield* readsOf(s);
        })(), signal);
    try {
        for (let e = first; e < last; e++) {
            const record = new Uint8Array(file.record);
            let at = 0;
            for (const spec of file.expert(e)) {
                for await (const chunk of tensorBytes(ahead, spec, dtype)) {
                    record.set(chunk, at);
                    at += chunk.byteLength;
                }
            }
            const part = clip(record, e * file.record);
            if (part) yield part;
        }
    } finally {
        ahead.abort();
    }
}
