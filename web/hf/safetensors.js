// Reads tensors out of a HuggingFace checkpoint's safetensors shards by byte
// range, without downloading a shard. The JS twin of `class Shards` in
// tools/convert_hf.py.
//
// A safetensors file is an 8-byte little-endian header length, that many bytes
// of JSON ({ name: { dtype, shape, data_offsets: [from, to] } }), then the
// tensor data, with offsets counted from the end of the header. So one small
// read per shard gives every tensor's shape and position, and a tensor's rows
// are one contiguous range.
//
// `repo` is the transport (repo.js's httpRepo, or a directory reader in
// tools/): { json(path), range(path, from, to) → Uint8Array }.

import { fromF16 } from '../f16.js';

// Bytes asked for with the header length. Most headers fit, so a shard's
// header costs one request.
const HEADER_GUESS = 256 * 1024;

// Bounds on untrusted safetensors metadata and small integer buffers.
export const HEADER_MAX = 16 * 1024 * 1024;
export const HEADER_TOTAL_MAX = 64 * 1024 * 1024;
export const MAX_SHARDS = 512;
export const INTS_MAX = 64 * 1024;

// Validates a relative file path inside a repository or local checkpoint
// directory: rejects absolute paths, traversal segments, backslashes, URL
// query/fragment delimiters, Windows drive prefixes, and control characters.
export function assertSafeRepoPath(p) {
    if (typeof p !== 'string' || !p.length) {
        throw Object.assign(new Error(`invalid repository path: ${JSON.stringify(p)}`), { permanent: true });
    }
    if (/[\x00-\x1f\x7f\\?#]/.test(p) || p.startsWith('/') || p.endsWith('/') || /^[A-Za-z]:/.test(p)) {
        throw Object.assign(new Error(`unsafe repository path: ${p}`), { permanent: true });
    }
    for (const seg of p.split('/')) {
        if (!seg || seg === '.' || seg === '..') {
            throw Object.assign(new Error(`unsafe repository path: ${p}`), { permanent: true });
        }
    }
    return p;
}

// Source dtypes the converter reads. Everything is widened to f32, exactly.
export const BYTES = Object.assign(Object.create(null), { F32: 4, F16: 2, BF16: 2, F64: 8 });

// Standard safetensors element byte widths for header byte-length consistency validation.
const DTYPE_BYTES = Object.assign(Object.create(null), {
    F64: 8, F32: 4, F16: 2, BF16: 2, F8_E4M3: 1, F8_E5M2: 1, F8_E8M0: 1,
    I64: 8, U64: 8, I32: 4, U32: 4, I16: 2, U16: 2, I8: 1, U8: 1, BOOL: 1,
});

const INT_SPECS = Object.assign(Object.create(null), {
    I64: [8, (v, o) => v.getBigInt64(o, true)],
    U64: [8, (v, o) => v.getBigUint64(o, true)],
    I32: [4, (v, o) => v.getInt32(o, true)],
    U32: [4, (v, o) => v.getUint32(o, true)],
});

export function abortedError(signal) {
    return signal?.reason instanceof Error
        ? signal.reason
        : Object.assign(new Error('the operation was aborted'), { name: 'AbortError' });
}

// Bytes per range request, and how many requests one read keeps in flight.
export const PIECE = 8 * 1024 * 1024;
const PARALLEL = 6;

// A tensor read whole and kept for the file being built, when several output
// tensors are cut from it (q_proj's query and gate rows, in_proj_qkv's three
// projections). Above this size its parts are read one range at a time.
const PIN_MAX = 512 * 1024 * 1024;

export async function readHeader(repo, path, { maxBytes = HEADER_MAX, budget = null } = {}) {
    assertSafeRepoPath(path);
    let head = await repo.range(path, 0, HEADER_GUESS - 1);
    if (head.byteLength < 8) throw Object.assign(new Error(`${path}: too short to be safetensors`), { permanent: true });
    const view = new DataView(head.buffer, head.byteOffset, head.byteLength);
    const rawLen = view.getBigUint64(0, true);
    if (rawLen === 0n || rawLen > BigInt(maxBytes)) {
        throw Object.assign(new Error(`${path}: implausible safetensors header length ${rawLen}`), { permanent: true });
    }
    const n = Number(rawLen);
    if (budget) {
        budget.used += n;
        if (budget.used > budget.max) {
            throw Object.assign(new Error(`${path}: cumulative safetensors header size exceeds ${budget.max} bytes`), { permanent: true });
        }
    }
    if (head.byteLength < 8 + n) {
        const need = 8 + n - head.byteLength;
        const rest = await repo.range(path, head.byteLength, 8 + n - 1);
        if (rest.byteLength < need) {
            throw Object.assign(new Error(`${path}: truncated safetensors header (got ${head.byteLength + rest.byteLength} of ${8 + n} bytes)`), { permanent: true });
        }
        const all = new Uint8Array(8 + n);
        all.set(head, 0);
        all.set(rest.subarray(0, need), head.byteLength);
        head = all;
    }
    let json;
    try {
        json = JSON.parse(new TextDecoder().decode(head.subarray(8, 8 + n)));
    } catch (e) {
        throw Object.assign(new Error(`${path}: safetensors header is not JSON (${e.message})`), { permanent: true });
    }
    if (!json || typeof json !== 'object' || Array.isArray(json)) {
        throw Object.assign(new Error(`${path}: safetensors header is not an object`), { permanent: true });
    }
    const tensors = new Map();
    for (const [name, t] of Object.entries(json)) {
        if (name === '__metadata__') continue;
        if (!t || typeof t !== 'object' || typeof t.dtype !== 'string' || !t.dtype.length
            || !Array.isArray(t.shape) || !Array.isArray(t.data_offsets) || t.data_offsets.length !== 2) {
            throw Object.assign(new Error(`${path}: malformed tensor entry ${name}`), { permanent: true });
        }
        if (!t.shape.every((d) => Number.isSafeInteger(d) && d >= 0)) {
            throw Object.assign(new Error(`${path}: invalid shape for ${name}`), { permanent: true });
        }
        const [lo, hi] = t.data_offsets;
        if (!Number.isSafeInteger(lo) || !Number.isSafeInteger(hi) || lo < 0 || hi < lo
            || !Number.isSafeInteger(8 + n + hi)) {
            throw Object.assign(new Error(`${path}: invalid data_offsets for ${name}`), { permanent: true });
        }
        const elemBytes = DTYPE_BYTES[t.dtype];
        if (elemBytes) {
            let elems = 1n;
            for (const d of t.shape) elems *= BigInt(d);
            if (elems * BigInt(elemBytes) !== BigInt(hi - lo)) {
                throw Object.assign(new Error(`${path}: tensor ${name} byte length ${hi - lo} does not match ${t.dtype} shape [${t.shape}]`), { permanent: true });
            }
        }
        tensors.set(name, { dtype: t.dtype, shape: t.shape, path,
                            at: 8 + n + lo,
                            bytes: hi - lo });
    }
    return tensors;
}

// A composite VLM checkpoint nests the text stack under model.language_model.
// The converter addresses tensors by the text backbone's names.
export const normalize = (key) => key.startsWith('model.language_model.')
    ? 'model.' + key.slice('model.language_model.'.length) : key;

// DeepSeek V4.1's block-scaled FP8 (quantization_config fmt e4m3, scale_fmt
// ue8m0, weight_block_size [32, 32]): a weight `<m>.weight` F8_E4M3 [out, in]
// has a companion `<m>.scale` F8_E8M0 [out/32, in/32], one power of two per
// 32x32 block. Both widen to f32 exactly.
export const FP8_BLOCK = 32;
export const scaleKeyOf = (key) => (key.endsWith('.weight') ? `${key.slice(0, -'.weight'.length)}.scale` : null);

// e4m3fn: sign, 4 exponent bits (bias 7), 3 mantissa bits; no infinities,
// 0x7f / 0xff are NaN.
export const E4M3 = (() => {
    const t = new Float32Array(256);
    for (let b = 0; b < 256; b++) {
        const e = (b >> 3) & 15, m = b & 7;
        const v = (b & 0x7f) === 0x7f ? NaN : e === 0 ? m / 8 * 2 ** -6 : (1 + m / 8) * 2 ** (e - 7);
        t[b] = b & 0x80 ? -v : v;
    }
    return t;
})();
// e8m0: a bare biased exponent; 0xff is NaN.
export const e8m0 = (b) => (b === 255 ? NaN : 2 ** (b - 127));

export class Shards {
    #pinRefs = new Map();
    #pinPending = new Map();
    #scales = new Map();

    constructor(repo, tensors) {
        this.repo = repo;
        this.tensors = tensors;          // normalized name → { dtype, shape, path, at, bytes }
        this.pinned = new Map();         // name → Uint8Array of the whole tensor
        this.read = 0;                   // source bytes fetched, for progress and tests
    }

    // Every shard's header. A sharded checkpoint lists its files in
    // model.safetensors.index.json; a small one is a single model.safetensors.
    static async open(repo, { maxShards = MAX_SHARDS, maxHeaderBytes = HEADER_MAX,
                              maxTotalHeaderBytes = HEADER_TOTAL_MAX, concurrency = PARALLEL } = {}) {
        const index = await repo.json('model.safetensors.index.json');
        let paths;
        if (index) {
            if (typeof index !== 'object' || !index.weight_map || typeof index.weight_map !== 'object' || Array.isArray(index.weight_map)) {
                throw Object.assign(new Error('model.safetensors.index.json: missing or invalid weight_map'), { permanent: true });
            }
            paths = [...new Set(Object.values(index.weight_map))];
            if (!paths.length) {
                throw Object.assign(new Error('model.safetensors.index.json: weight_map is empty'), { permanent: true });
            }
            for (const p of paths) assertSafeRepoPath(p);
            paths.sort();
            if (paths.length > maxShards) {
                throw Object.assign(new Error(`checkpoint lists ${paths.length} shards (max ${maxShards})`), { permanent: true });
            }
        } else {
            paths = ['model.safetensors'];
        }
        const budget = { used: 0, max: maxTotalHeaderBytes };
        const headers = new Array(paths.length);
        let next = 0;
        const worker = async () => {
            for (;;) {
                const i = next++;
                if (i >= paths.length) return;
                headers[i] = await readHeader(repo, paths[i], { maxBytes: maxHeaderBytes, budget });
            }
        };
        await Promise.all(Array.from({ length: Math.min(Math.max(1, concurrency), paths.length) }, worker));
        const tensors = new Map();
        for (const header of headers) {
            for (const [name, t] of header) tensors.set(normalize(name), t);
        }
        return new Shards(repo, tensors);
    }

    has(key) { return this.tensors.has(key); }
    keys() { return this.tensors.keys(); }
    info(key) {
        const t = this.tensors.get(key);
        if (!t) throw new Error(`checkpoint has no tensor ${key}`);
        return t;
    }

    // name → { dtype, shape }: all ingest.js needs, and small enough to send.
    table() {
        const out = new Map();
        for (const [k, t] of this.tensors) out.set(k, { dtype: t.dtype, shape: t.shape });
        return out;
    }

    async pin(key, { signal = null } = {}) {
        if (signal?.aborted) throw abortedError(signal);
        const t = this.info(key);
        if (t.bytes > PIN_MAX) return false;
        this.#pinRefs.set(key, (this.#pinRefs.get(key) ?? 0) + 1);
        if (this.pinned.has(key)) return true;

        let entry = this.#pinPending.get(key);
        if (!entry) {
            const ac = new AbortController();
            const promise = this.#fetch(t, 0, t.bytes, { signal: ac.signal });
            entry = { ac, promise };
            this.#pinPending.set(key, entry);
            promise.finally(() => {
                if (this.#pinPending.get(key) === entry) this.#pinPending.delete(key);
            }).catch(() => {});
        }

        const releaseRef = () => {
            const left = (this.#pinRefs.get(key) ?? 1) - 1;
            if (left <= 0) {
                this.#pinRefs.delete(key);
                this.pinned.delete(key);
                if (this.#pinPending.get(key) === entry) this.#pinPending.delete(key);
                entry.ac.abort();
            } else {
                this.#pinRefs.set(key, left);
            }
        };

        if (!signal) {
            try {
                const buf = await entry.promise;
                if ((this.#pinRefs.get(key) ?? 0) > 0) {
                    this.pinned.set(key, buf);
                    return true;
                }
                return false;
            } catch (e) {
                releaseRef();
                throw e;
            }
        }

        return new Promise((resolve, reject) => {
            let settled = false;
            const onAbort = () => {
                if (settled) return;
                settled = true;
                releaseRef();
                reject(abortedError(signal));
            };
            signal.addEventListener('abort', onAbort, { once: true });
            entry.promise.then((buf) => {
                if (settled) return;
                settled = true;
                signal.removeEventListener('abort', onAbort);
                if ((this.#pinRefs.get(key) ?? 0) > 0) {
                    this.pinned.set(key, buf);
                    resolve(true);
                } else {
                    resolve(false);
                }
            }, (e) => {
                if (settled) return;
                settled = true;
                signal.removeEventListener('abort', onAbort);
                releaseRef();
                reject(e);
            });
        });
    }

    unpin(keys = null) {
        if (keys == null) {
            this.pinned.clear();
            this.#pinRefs.clear();
            return;
        }
        for (const key of (typeof keys === 'string' ? [keys] : keys)) {
            const left = (this.#pinRefs.get(key) ?? 0) - 1;
            if (left <= 0) {
                this.#pinRefs.delete(key);
                this.pinned.delete(key);
            } else {
                this.#pinRefs.set(key, left);
            }
        }
    }

    // One span of a tensor's bytes, fetched as PIECE-sized ranges, a few at a
    // time: a failed range costs one piece, and a large tensor downloads over
    // several connections.
    async #fetch(t, from, n, { signal = null } = {}) {
        if (signal?.aborted) throw abortedError(signal);
        const start = t.at + from;
        const rangeOpts = signal ? [{ signal }] : [];
        if (n <= PIECE) {
            const buf = await this.repo.range(t.path, start, start + n - 1, ...rangeOpts);
            if (buf.byteLength !== n) throw new Error(`${t.path}: asked for ${n} bytes at ${start}, got ${buf.byteLength}`);
            this.read += n;
            return buf;
        }
        const out = new Uint8Array(n);
        const pieces = Math.ceil(n / PIECE);
        let next = 0;
        const worker = async () => {
            for (;;) {
                if (signal?.aborted) throw abortedError(signal);
                const i = next++;
                if (i >= pieces) return;
                const lo = i * PIECE, len = Math.min(PIECE, n - lo);
                const buf = await this.repo.range(t.path, start + lo, start + lo + len - 1, ...rangeOpts);
                if (buf.byteLength !== len) throw new Error(`${t.path}: asked for ${len} bytes at ${start + lo}, got ${buf.byteLength}`);
                out.set(buf, lo);
                this.read += len;
            }
        };
        await Promise.all(Array.from({ length: Math.min(PARALLEL, pieces) }, worker));
        return out;
    }

    // A small integer tensor's values, as bigints when they may not fit a
    // double (I64/U64) and as numbers otherwise. For buffers a manifest
    // records (the PLE hash parameters), never for weights.
    async ints(key, { maxBytes = INTS_MAX } = {}) {
        const t = this.info(key);
        const spec = INT_SPECS[t.dtype];
        if (!spec) throw Object.assign(new Error(`${key}: ${t.dtype} is not an integer buffer this reader takes`), { permanent: true });
        const [elemBytes, readAt] = spec;
        if (!Number.isSafeInteger(t.bytes) || t.bytes < 0 || t.bytes > maxBytes) {
            throw Object.assign(new Error(`${key}: integer buffer is ${t.bytes} bytes (max ${maxBytes})`), { permanent: true });
        }
        if (t.bytes % elemBytes !== 0) {
            throw Object.assign(new Error(`${key}: byte length ${t.bytes} is not a multiple of ${elemBytes}`), { permanent: true });
        }
        if (t.bytes === 0) return [];
        const raw = await this.#fetch(t, 0, t.bytes);
        const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
        const out = [];
        for (let o = 0; o < t.bytes; o += elemBytes) out.push(readAt(view, o));
        return out;
    }

    // Raw bytes of rows [r0, r0 + n) of a float tensor viewed as [rows, width].
    async rawRows(key, r0, n, width, { signal = null } = {}) {
        const t = this.info(key);
        const size = BYTES[t.dtype];
        if (!size) throw Object.assign(new Error(`${key}: dtype ${t.dtype} is not a float the converter reads`), { permanent: true });
        const from = r0 * width * size, len = n * width * size;
        if (from < 0 || len < 0 || !Number.isSafeInteger(from + len) || from + len > t.bytes) {
            throw Object.assign(new Error(`${key}: rows ${r0}..${r0 + n} of width ${width} lie past its ${t.bytes} bytes`), { permanent: true });
        }
        const held = this.pinned.get(key);
        const raw = held ? held.subarray(from, from + len) : await this.#fetch(t, from, len, { signal });
        return { raw, dtype: t.dtype, elemBytes: size };
    }

    // Rows [r0, r0 + n) of a tensor viewed as [rows, width], as f32.
    async rows(key, r0, n, width, opts) {
        if (this.info(key).dtype === 'F8_E4M3') return this.#fp8Rows(key, r0, n, width, opts);
        const { raw, dtype } = await this.rawRows(key, r0, n, width, opts);
        return decode(raw, dtype);
    }

    // A block-scaled FP8 weight's rows, dequantized. Its scale tensor is read
    // whole once (a 32x32 block per byte: 150 KB for the largest) and kept.
    async #fp8Rows(key, r0, n, width, { signal = null } = {}) {
        const t = this.info(key);
        const sk = scaleKeyOf(key);
        const st = sk && this.tensors.get(sk);
        const [out, K] = t.shape;
        if (!st || st.dtype !== 'F8_E8M0' || t.shape.length !== 2 || st.shape.length !== 2
            || st.shape[0] !== Math.ceil(out / FP8_BLOCK) || st.shape[1] !== Math.ceil(K / FP8_BLOCK)) {
            throw Object.assign(new Error(`${key}: F8_E4M3 [${t.shape}] needs an F8_E8M0 ${sk ?? '<m>.scale'} of ` +
                `one scale per ${FP8_BLOCK}x${FP8_BLOCK} block`), { permanent: true });
        }
        if (width !== K) throw Object.assign(new Error(`${key}: FP8 rows are read whole (width ${width}, K ${K})`), { permanent: true });
        if (r0 < 0 || n < 0 || r0 + n > out) throw Object.assign(new Error(`${key}: rows ${r0}..${r0 + n} past ${out}`), { permanent: true });
        let scales = this.#scales.get(sk);
        if (!scales) {
            scales = this.#fetch(st, 0, st.bytes);
            this.#scales.set(sk, scales);
            scales.catch(() => { if (this.#scales.get(sk) === scales) this.#scales.delete(sk); });
        }
        const held = this.pinned.get(key);
        const [raw, sc] = await Promise.all([
            held ? held.subarray(r0 * K, (r0 + n) * K) : this.#fetch(t, r0 * K, n * K, { signal }), scales]);
        const sw = st.shape[1];
        const a = new Float32Array(n * K);
        for (let i = 0; i < n; i++) {
            const srow = Math.floor((r0 + i) / FP8_BLOCK) * sw;
            for (let b = 0; b < sw; b++) {
                const s = e8m0(sc[srow + b]);
                const lo = b * FP8_BLOCK, hi = Math.min(K, lo + FP8_BLOCK);
                for (let k = lo; k < hi; k++) a[i * K + k] = E4M3[raw[i * K + k]] * s;
            }
        }
        for (let i = 0; i < a.length; i++) {
            if (Number.isNaN(a[i])) throw Object.assign(new Error(`${key}: NaN in an FP8 weight or its scale`), { permanent: true });
        }
        return a;
    }

    // One range request for bytes [from, to) of a shard, unsplit: the expert
    // coalescer (convert.js) has already sized it.
    async span(path, from, to, { signal = null } = {}) {
        if (signal?.aborted) throw abortedError(signal);
        const buf = await this.repo.range(path, from, to - 1, ...(signal ? [{ signal }] : []));
        if (buf.byteLength !== to - from) throw new Error(`${path}: asked for ${to - from} bytes at ${from}, got ${buf.byteLength}`);
        this.read += to - from;
        return buf;
    }
}

// Raw little-endian tensor bytes → f32. Every conversion here is exact: a
// bf16 is the top half of an f32, and every f16 is representable.
export function decode(raw, dtype) {
    // A typed-array view needs alignment the range read does not promise.
    const size = BYTES[dtype];
    if (!size) throw Object.assign(new Error(`decode: unsupported float dtype ${dtype}`), { permanent: true });
    if (raw.byteLength % size !== 0) {
        throw Object.assign(new Error(`decode(${dtype}): byte length ${raw.byteLength} is not a multiple of ${size}`), { permanent: true });
    }
    const aligned = raw.byteOffset % size === 0
        ? raw : new Uint8Array(raw);                 // a copy starts at offset 0
    const count = raw.byteLength / size;
    if (dtype === 'F32') {
        return new Float32Array(aligned.buffer, aligned.byteOffset, count).slice();
    }
    if (dtype === 'BF16') {
        const src = new Uint16Array(aligned.buffer, aligned.byteOffset, count);
        const out = new Float32Array(count);
        const bits = new Uint32Array(out.buffer);
        for (let i = 0; i < count; i++) bits[i] = src[i] << 16;
        return out;
    }
    if (dtype === 'F16') {
        return fromF16(new Uint16Array(aligned.buffer, aligned.byteOffset, count));
    }
    // F64 rounds, as torch's .to(float32) does.
    return Float32Array.from(new Float64Array(aligned.buffer, aligned.byteOffset, count));
}
