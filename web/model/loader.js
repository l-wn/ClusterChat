// Fetches a converted checkpoint's manifest.json and .bin files and uploads
// each tensor to a GPUBuffer. Returns the weights object model.js takes:
//
//   { wte, norm, lm_head?, layers: [ { kind, input_layernorm, q_proj, … }, ... ] }
//
// Each layer has its `kind` ('full_attention' or 'linear_attention') and that
// kind's tensors (fullAttnBlockShapes / linearAttnBlockShapes below). The
// manifest uses the same tensor names (tools/convert_hf.py), so a missing name
// means the converter and loader disagree, and it throws.
//
// The manifest holds the model's dimensions, and every expected tensor shape
// is derived from them. `DIMS` is a fallback for callers that pass no
// manifest.
//
// Files are fetched one at a time, so onProgress can drive a UI and peak host
// memory is one file plus the embedding table.

import { uploadF32, uploadF16, uploadQ8, isQ8, q8Of, DIMS, MOE_EXPERTS_MAX } from './kernels.js';
import { uploadMxfp4, isMxfp4, mxfp4Of } from './kernels-dsv41.js';
import { dsDims, dsBlockShapes, dsDraftDims, dsDraftShapes } from './dsv41.js';
import { DTYPE_BYTES, storedBytes, fileBytes, rowWidth } from '../split.js';

import { isSource, openSource } from './sources.js';
import { getWeightCache, openCachedWeight, readCachedBuffer, fetchAndCacheWeight, evictCachedWeight } from './weight-cache.js';

// Weight formats the kernels can read. f16 and q8 reduce the download and the
// VRAM a range costs. The shaders convert to f32 on read, so all accumulation
// is f32.
const DTYPES = {
    f32: { bytes: DTYPE_BYTES.f32, array: Float32Array, upload: uploadF32 },
    f16: { bytes: DTYPE_BYTES.f16, array: Uint16Array,  upload: uploadF16 },
    // q8 describes a file, not every tensor in it: a q8 build stores its 2-D
    // projections as int8 plus per-group scales, and its 1-D norm weights as
    // f32. Each entry has its own dtype. `bytes` is the effective cost
    // including the scales (one f32 per 64 values); split.js sizes peer claims
    // from it.
    q8:  { bytes: DTYPE_BYTES.q8, array: Uint8Array, upload: null },
};

// The checkpoint this deploy runs, from /checkpoint.json: `{ "url": … }`. The
// URL is a same-origin `/weights/<dir>` (Caddy serves the repo root) or an
// absolute `https://` prefix. The signaling server reads the same file and
// sends the URL to every peer in its welcome. chat.html and dev.html fetch the
// file directly.
//
// peer.html has no ?weights override. A peer's output feeds every peer
// downstream, so a URL that changed its weights could corrupt other people's
// tokens.
export const CHECKPOINT_URL = '/checkpoint.json';

// Memoized as a promise, so concurrent callers share one fetch.
let active = null;

export function activeWeights() {
    active ??= (async () => {
        let r;
        try {
            r = await fetchBounded(CHECKPOINT_URL);
        } catch (e) {
            active = null;    // may be transient: let the next caller retry
            throw new Error(`${CHECKPOINT_URL} could not be fetched (${e.message}); ` +
                `it names the checkpoint this deploy runs`);
        }
        if (!r.ok) {
            const err = new Error(`${CHECKPOINT_URL}: ${r.status}. This file names the ` +
                `checkpoint every page loads. It is at the repo root, next to ` +
                `signal-server.js, and is committed (weights/ is not).`);
            // The rejection is cached above, so this page never asks again.
            err.permanent = true;
            throw err;
        }
        const cfg = await r.json();
        if (typeof cfg.url !== 'string' || !cfg.url) {
            throw new Error(`${CHECKPOINT_URL} has no "url". Expected ` +
                `{ "url": "/weights/<dir>" }`);
        }
        const url = cfg.url.replace(/\/$/, '');
        // A bare host is a valid relative URL and would be fetched from this
        // page's origin, so it is rejected.
        if (!url.startsWith('/') && !/^https?:\/\//.test(url) && !isSource(url)) {
            throw new Error(`${CHECKPOINT_URL}: "${url}" has no scheme and is not a ` +
                `rooted path, so it would be resolved against this page rather than ` +
                `fetched from that host. Use "/weights/<dir>" or "https://<host>/<prefix>".`);
        }
        return url;
    })();
    return active;
}

// No bytes for this long means the connection is dead rather than slow: even a
// 50 KB/s link delivers stream chunks continuously. A connection that sends no
// more data and no RST or FIN leaves `fetch` neither settling nor rejecting, so
// every request below is given this deadline.
const STALL_MS = 20000;

// A fetch whose request is bounded by a deadline. The body is not: a caller
// that needs both bounded uses loadFile(). This is for the small JSON files
// and single-row range reads, whose body arrives in one packet.
async function fetchBounded(url, stallMs = STALL_MS, headers = null) {
    const ac = new AbortController();
    const timer = setTimeout(() => ac.abort(), stallMs);
    try {
        return await fetch(url, { ...(headers && { headers }), signal: ac.signal });
    } catch (err) {
        throw ac.signal.aborted ? new Error(`${url}: no response for ${stallMs}ms`) : err;
    } finally {
        clearTimeout(timer);
    }
}

// Retries a thrown fetch, a 429, or a 5xx with backoff. Other 4xx statuses
// mean the request is wrong and are not retried. Each request is bounded by a
// deadline, so a hung one reaches the retry below.
export async function fetchRetry(url, { retries = 3, delayMs = 500, stallMs, headers } = {}) {
    let lastErr;
    for (let attempt = 0; attempt <= retries; attempt++) {
        try {
            const r = await fetchBounded(url, stallMs, headers);
            if (r.ok || (r.status < 500 && r.status !== 429)) return r;
            r.body?.cancel().catch(() => {});
            lastErr = new Error(`${url}: ${r.status}`);
        } catch (err) {
            lastErr = err;
        }
        if (attempt < retries) await new Promise((res) => setTimeout(res, delayMs * 2 ** attempt));
    }
    throw lastErr;
}

export async function loadManifest(baseUrl) {
    baseUrl ??= await activeWeights();
    // A source (sources.js: a HuggingFace repository, an unconverted
    // checkpoint at a URL) has no manifest.json: its provider writes one.
    if (isSource(baseUrl)) return (await openSource(baseUrl)).manifest();
    // Through loadFile(), so the manifest gets the same deadline, retries and
    // resumption as a weight file: it comes from the same host, and no block
    // can be fetched until it has parsed.
    let buf;
    try {
        buf = await loadFile(baseUrl, 'manifest.json');
    } catch (err) {
        throw new Error(
            `${baseUrl}/manifest.json: ${err.message}. Run:  python tools/convert_hf.py`);
    }
    try {
        return JSON.parse(new TextDecoder().decode(buf));
    } catch (err) {
        throw new Error(`${baseUrl}/manifest.json is not valid JSON (${err.message})`);
    }
}

// The manifest is the source of truth for a loaded model, not the DIMS
// constant in kernels.js. This maps its field names to the ones model.js and
// kernels.js use. Callers pass the result on and do not import DIMS.
export function dimsFromManifest(manifest) {
    const need = ['hidden', 'n_layer', 'n_head', 'n_kv_head', 'head_dim', 'ffn', 'vocab'];
    const missing = need.filter((k) => typeof manifest[k] !== 'number');
    if (missing.length) throw new Error(`manifest is missing ${missing.join(', ')}`);

    // `layer_types` gives each block's kind. `hybrid` means more than one
    // distinct kind, as in tools/convert_hf.py's check_supported(). A
    // checkpoint without `layer_types` has neither.
    const layer_types = manifest.layer_types ?? undefined;
    const hybrid = !!layer_types && new Set(layer_types).size > 1;
    const hasLinear = !!layer_types?.includes('linear_attention');

    return {
        hidden:     manifest.hidden,
        n_layer:    manifest.n_layer,
        n_heads:    manifest.n_head,
        n_kv_heads: manifest.n_kv_head,
        head_dim:   manifest.head_dim,
        ffn:        manifest.ffn,
        vocab:      manifest.vocab,
        n_pos:      manifest.n_pos ?? 2048,
        group:      manifest.group ?? manifest.n_head / manifest.n_kv_head,
        rms_eps:    manifest.rms_eps ?? 1e-5,
        rope_theta: manifest.rope_theta ?? 10000.0,
        // Set only for Llama 3.1's NTK-aware variant, which rescales the
        // frequency table (kernels.js's ropeTable()).
        rope_scaling: manifest.rope_scaling ?? undefined,
        tied_lm_head: manifest.tied_lm_head !== false,
        model:      manifest.model ?? 'unknown',
        // Stored bytes per weight, for split.js's blockBytes().
        dtype:      manifest.dtype ?? 'f32',
        bytes:      DTYPES[manifest.dtype ?? 'f32']?.bytes ?? 4,
        layer_types,
        hybrid,
        // Qwen3-family attention: q/k RMSNorm after projection, and an
        // attention output width of n_head*head_dim, which need not equal
        // hidden (o_proj is rectangular). Hybrid checkpoints have both
        // already; this flag carries them on a uniform-attention checkpoint
        // (qwen3_moe).
        qkNorm: !!manifest.qk_norm,
        // Qwen2: a bias on the q, k and v projections (q_bias, k_bias, v_bias).
        attnBias: !!manifest.attn_bias,
        // The activation gating the Gated DeltaNet's output norm: 'silu'
        // unless the manifest says 'sigmoid' (qwen4_exp's output_gate_type).
        gatedNormAct: manifest.gated_norm_act ?? 'silu',
        // Actual file sizes, for split.js's blockWeightBytes() and endBytes().
        // Undefined when the manifest lists no files.
        stored:     storedBytes(manifest),
        // Partial-rotary width (Qwen3.8-27B: head_dim/4). Defaults to head_dim.
        rot_dim:    manifest.rot_dim ?? manifest.head_dim,
        // Gated DeltaNet's head and width config, separate from
        // full-attention's n_heads/head_dim above. `group` here is the
        // value-head repeat factor (nV/nK), not full-attention's GQA `group`.
        // The MTP draft head (tools/convert_hf.py export_mtp()): its file and
        // how many vocabulary rows it drafts over. Undefined without one.
        // DeepSeek V4.1's is the DSpark drafter instead (web/hf/dsv41.js
        // describeDspark()): `dspark` carries its config, and its stages'
        // routed experts are manifest.experts['mtp.<s>'].
        mtp: manifest.mtp ? { file: manifest.mtp.file, draftVocab: manifest.mtp.draft_vocab,
                              ...(manifest.mtp.dspark && { dspark: dsparkDims(manifest.mtp.dspark) }) } : undefined,
        // The MoE FFN's widths (docs/model.md, MoE FFN). `layers` is the set
        // of block indices whose FFN is routed — every block when the
        // manifest does not say (qwen3_moe's decoder_sparse_step can leave
        // some dense). `nExpS` is the router matmul's output width: the
        // expert logits plus one trailing shared-gate column when the shared
        // expert is gated (the converter appends that row to the router).
        moe: manifest.moe_num_experts ? (() => {
            const sharedGate = !!manifest.moe_shared_gate;
            return {
                nExp:        manifest.moe_num_experts,
                K:           manifest.moe_top_k,
                inter:       manifest.moe_intermediate_size,
                sharedInter: manifest.moe_shared_expert_intermediate_size ?? 0,
                sharedGate,
                normTopk:    manifest.moe_norm_topk !== false,
                nExpS:       manifest.moe_num_experts + (sharedGate ? 1 : 0),
                layers:      new Set(manifest.moe_layers
                                 ?? Array.from({ length: manifest.n_layer }, (_, i) => i)),
            };
        })() : undefined,
        linear: hasLinear ? {
            nK:  manifest.linear_num_key_heads,
            nV:  manifest.linear_num_value_heads,
            Dk:  manifest.linear_key_head_dim,
            Dv:  manifest.linear_value_head_dim,
            K4:  manifest.linear_conv_kernel_dim,
            keyDim:   manifest.linear_num_key_heads * manifest.linear_key_head_dim,
            valueDim: manifest.linear_num_value_heads * manifest.linear_value_head_dim,
            group:    manifest.linear_num_value_heads / manifest.linear_num_key_heads,
        } : undefined,
        // The QSA indexer (qwen4's indexed_attention layers): a tiny MQA
        // scorer that selects which KV rows attention reads. `blockTopk` is
        // the budget spent in whole blocks of `ratio` positions.
        indexer: manifest.indexer ? {
            nHeads:    manifest.indexer.n_heads,
            headDim:   manifest.indexer.head_dim,
            budget:    manifest.indexer.budget,
            ratio:     manifest.indexer.ratio,
            blockTopk: manifest.indexer.budget / manifest.indexer.ratio,
        } : undefined,
        // Hyper-connections: the residual stream is `count` parallel streams
        // (rowWidth in split.js = hidden * count); each block site norms,
        // mixes and writes back through a lowrank gate. Absent means today's
        // single stream — a count of 1 still runs the hc kernels, since the
        // mix/inject weights exist and the per-block norms do not.
        hc: manifest.hc ? {
            count:   manifest.hc.count,
            lowrank: manifest.hc.lowrank,
        } : undefined,
        // The PLE (n-gram lookup) section, raw: web/ple.js's makePle
        // normalizes it for the enqueuer; the loader needs `layer` (whose
        // block carries the injection tensors), `embed_dim` and the conv
        // shape. The table file is the enqueuer's, never fetched here.
        ple: manifest.ple,
        // DeepSeek V4.1 (model/dsv41.js): its attention, compressor, indexer
        // and Engram settings. Its blocks are its own kind.
        ds: dsDims(manifest),
    };
}

// Lists what these kernels cannot run, checked before anything is fetched. The
// converter rejects the same cases, so a problem here means a hand-edited
// manifest or one from a newer converter.
export function checkManifest(manifest, d = dimsFromManifest(manifest)) {
    const problems = [];

    if (manifest.weight_layout !== 'out_in')
        problems.push(`weight_layout ${manifest.weight_layout}, expected out_in ` +
            `(matmul_nobias computes X @ W^T and consumes [out, in] directly)`);
    if (manifest.norm && manifest.norm !== 'rmsnorm')
        problems.push(`norm ${manifest.norm}, but only rmsnorm is implemented`);
    if (manifest.act && manifest.act !== 'silu')
        problems.push(`act ${manifest.act}, but only silu/SwiGLU is implemented`);
    if (manifest.dtype && !(manifest.dtype in DTYPES))
        problems.push(`dtype ${manifest.dtype}, but only ${Object.keys(DTYPES).join('/')} `
            + `are implemented`);

    // A hybrid or qk_norm checkpoint's full-attention q width may differ
    // from hidden (Qwen3.8-27B: 6144 vs 5120; Qwen3-30B-A3B: 4096 vs 2048).
    // DeepSeek V4.1's attention is low-rank on both sides (wo_b maps back).
    if (!d.hybrid && !d.qkNorm && !d.ds && d.n_heads * d.head_dim !== d.hidden)
        problems.push(`n_head*head_dim (${d.n_heads * d.head_dim}) != hidden (${d.hidden})`);
    if (d.linear && d.linear.nV % d.linear.nK !== 0)
        problems.push(`linear_num_value_heads (${d.linear.nV}) not divisible by `
            + `linear_num_key_heads (${d.linear.nK}): l2NormalizeHeads' integer `
            + `group factor needs this`);
    if (d.n_heads % d.n_kv_heads !== 0)
        problems.push(`n_head (${d.n_heads}) not divisible by n_kv_head (${d.n_kv_heads})`);
    if (d.head_dim % 2 !== 0)
        problems.push(`head_dim (${d.head_dim}) must be even for RoPE's split-half pairing`);
    if (d.moe) {
        if (!(d.moe.K >= 1) || d.moe.K > d.moe.nExp)
            problems.push(`moe_top_k (${d.moe.K}) must be in [1, moe_num_experts (${d.moe.nExp})]`);
        if (d.moe.nExp > MOE_EXPERTS_MAX)
            problems.push(`moe_num_experts (${d.moe.nExp}) exceeds the route kernel's `
                + `${MOE_EXPERTS_MAX}`);
        if (d.moe.inter % 4 || d.hidden % 4)
            problems.push(`moe_intermediate_size (${d.moe.inter}) and hidden (${d.hidden}) `
                + `must be multiples of 4: the MoE kernels read vec4 with no scalar fallback`);
        if (manifest.dtype === 'f16')
            problems.push('f16 expert weights: the MoE kernels read f32 or q8 only');
        for (const i of d.moe.layers) {
            if (!expertsDesc(manifest, i))
                problems.push(`moe_layers names block ${i} but the manifest has no `
                    + `experts entry for it`);
        }
    }
    if (manifest.rope_scaling) {
        const need = ['factor', 'low_freq_factor', 'high_freq_factor',
            'original_max_position_embeddings'];
        const missing = need.filter((k) => typeof manifest.rope_scaling[k] !== 'number');
        if (missing.length)
            problems.push(`rope_scaling is missing ${missing.join(', ')}`);
    }
    const indexed = (d.layer_types ?? []).includes('indexed_attention');
    if (indexed && !d.indexer)
        problems.push(`layer_types has indexed_attention but the manifest has no indexer section`);
    if (d.indexer) {
        if (!indexed)
            problems.push(`an indexer section but no indexed_attention layer uses it`);
        if (d.attnBias)
            problems.push(`attn_bias (k_bias) is not supported with QSA indexed_attention`);
        if (d.indexer.budget % d.indexer.ratio)
            problems.push(`indexer budget (${d.indexer.budget}) not divisible by its `
                + `compress ratio (${d.indexer.ratio}): the budget is spent in whole blocks`);
        if (d.rot_dim > d.indexer.headDim)
            problems.push(`rot_dim (${d.rot_dim}) exceeds indexer head_dim `
                + `(${d.indexer.headDim}); the indexer ropes the same rotary width`);
    }
    if (d.hc && !(d.hc.count >= 1 && d.hc.lowrank >= 1))
        problems.push(`hc needs count >= 1 and lowrank >= 1, got `
            + `${d.hc.count}/${d.hc.lowrank}`);
    if (d.ple) {
        const heads = (d.ple.ngram_size - 1) * d.ple.heads_per_ngram;
        if (heads * d.ple.width !== d.ple.embed_dim)
            problems.push(`ple: ${heads} heads x ${d.ple.width} != embed_dim ${d.ple.embed_dim}`);
        if (d.layer_types?.[d.ple.layer] !== 'linear_attention')
            problems.push(`ple.layer ${d.ple.layer} is not a linear_attention block`);
        if (d.ple.ngram_size !== 3)
            problems.push(`ple ngram_size ${d.ple.ngram_size}: the hash and its two `
                + `predecessor slots implement trigrams`);
    }

    if (manifest.dtype === 'q8' && manifest.tied_lm_head !== false && d.hidden % 4 !== 0)
        problems.push(`hidden (${d.hidden}) must be a multiple of 4 for q8 tied lm_head`);

    return problems;
}

// Fetching a whole file, with retries per chunk.
//
// A large download usually fails in the streamed body, not the request, so the
// body read is inside the retry and under the same deadline. A file is fetched
// in 8 MiB ranges after a failed whole-file GET, or from the start when it is
// large enough that an attempt that cannot resume is not worth making, so a
// failure costs one chunk.
const CHUNK = 8 * 1024 * 1024;

// A whole-file GET cannot resume, so a stall on one discards every byte it had
// downloaded. Files above this size take the ranged path from the start; the
// browser cache the whole-file path exists for does not reliably store a body
// this big.
//
// Set above one block of a 4B q8 checkpoint (~115 MiB) so that block is taken
// in a single cacheable 200 rather than 15 sequential ranges, which cost a
// round trip each and leave nothing a reload can reuse. A 27B q8 block
// (~430 MB) and either checkpoint's client.bin are still well above this and
// keep the resumable ranged path.
const WHOLE_MAX = 128 * 1024 * 1024;

// One request, read through a watchdog that aborts it when no bytes have
// arrived for `stallMs`. The timer covers the headers too: a static file whose
// response has not started by then is just as dead.
//
// The body is read with a reader rather than arrayBuffer() so that every chunk
// can re-arm the watchdog and drive `onBytes`. `buf` is exactly as long as the
// response declared, because the loader builds typed-array views over it.
//
// A timed-out request throws without `permanent`, so its caller retries it:
// loadFile() rethrows a permanent error without falling back, so marking a
// timeout permanent would abort a download a retry would have finished.
async function fetchStalling(url, { headers, stallMs = STALL_MS, onBytes } = {}) {
    const ac = new AbortController();
    let timedOut = false;
    let timer = null;
    // Armed before the fetch and re-armed on every chunk. The signal is given
    // to fetch() itself, so an abort tears the connection down rather than
    // merely ending the read and leaving the request in flight.
    const arm = () => {
        clearTimeout(timer);
        timer = setTimeout(() => { timedOut = true; ac.abort(); }, stallMs);
    };

    arm();
    try {
        const r = await fetch(url, { ...(headers && { headers }), signal: ac.signal });
        const range = r.headers.get('content-range');
        if (!r.ok) {
            // Free the connection: nobody reads this body.
            r.body?.cancel().catch(() => {});
            return { ok: false, status: r.status, buf: null, range };
        }

        // content-length counts the bytes on the wire, so it is the decoded
        // length only when nothing re-encoded the body. A chunked response has
        // no content-length at all, and `null` must not be read as 0.
        const len = r.headers.get('content-length');
        const declared = (len == null || len === '' || r.headers.get('content-encoding'))
            ? NaN : Number(len);
        const total = Number.isInteger(declared) && declared >= 0 ? declared : null;

        // No stream to read from: take the body in one piece, still under the
        // same abort signal.
        if (!r.body) {
            const buf = await r.arrayBuffer();
            onBytes?.(buf.byteLength, total ?? 0);
            return { ok: true, status: r.status, buf, range };
        }

        // A declared length is filled in place, so the result is exactly that
        // many bytes. Without one the chunks are concatenated at the end.
        const out = total == null ? [] : new Uint8Array(total);
        const reader = r.body.getReader();
        let read = 0;
        for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            arm();
            if (total == null) {
                out.push(value);
            } else {
                if (read + value.byteLength > total) {
                    throw new Error(`${url}: sent more than the ${total} bytes it declared`);
                }
                out.set(value, read);
            }
            read += value.byteLength;
            onBytes?.(read, total ?? 0);
        }
        // A body that ends early must not become a short buffer: every tensor
        // is a view over it, and a truncated one reads as corrupt weights.
        if (total != null && read !== total) {
            throw new Error(`${url}: body ended at ${read} of ${total} bytes`);
        }
        return { ok: true, status: r.status, range,
                 buf: total == null ? concatChunks(out, read) : out.buffer };
    } catch (err) {
        throw timedOut ? new Error(`${url}: no data for ${stallMs}ms`) : err;
    } finally {
        clearTimeout(timer);
    }
}

function concatChunks(chunks, total) {
    const out = new Uint8Array(total);
    let at = 0;
    for (const c of chunks) { out.set(c, at); at += c.byteLength; }
    return out.buffer;
}

// Fetch one range, request and body, retried as a unit.
async function fetchRange(url, from, to, { retries = 4, stallMs } = {}) {
    let lastErr;
    for (let attempt = 0; attempt <= retries; attempt++) {
        // Set inside the try and checked after it, so the catch below does not
        // retry a 4xx.
        let permanent = false;
        try {
            const r = await fetchStalling(url, { stallMs,
                headers: { Range: `bytes=${from}-${to}` } });
            if (r.ok) return { status: r.status, buf: r.buf, range: r.range };
            lastErr = new Error(`${url}: ${r.status}`);
            // A 4xx (missing file, bad range, expired auth) will not change on
            // retry.
            permanent = r.status < 500;
        } catch (err) {
            lastErr = err;
        }
        if (permanent) { lastErr.permanent = true; throw lastErr; }
        // A longer backoff than fetchRetry's 500ms base: these failures are
        // usually a saturated uplink.
        if (attempt < retries) {
            await new Promise((res) => setTimeout(res, 750 * 2 ** attempt));
        }
    }
    throw lastErr;
}

// One plain GET with no Range header, body included. Tried first for a file
// small enough that losing the attempt is cheap, because the browser cache and
// Cloudflare's edge store a 200 and do not cache 206 responses the same way.
async function fetchWhole(url, { stallMs, onBytes } = {}) {
    const r = await fetchStalling(url, { stallMs, onBytes });
    if (r.ok) return r.buf;
    const err = new Error(`${url}: ${r.status}`);
    err.permanent = r.status < 500;
    throw err;
}

// Uncached HTTP fetch (whole-file GET with ranged resume fallback).
async function loadFileUncached(baseUrl, filename, onBytes,
                                { bytes, stallMs, retries } = {}) {
    const url = `${baseUrl}/${filename}`;

    // Whole file first, so a cached copy is used and a new one can be cached.
    // Ranges are used after a failure, or from the start for a file above
    // WHOLE_MAX. An unknown size takes the whole-file path; the watchdog bounds
    // either one.
    if (!(bytes > WHOLE_MAX)) {
        try {
            return await fetchWhole(url, { stallMs, onBytes });
        } catch (err) {
            if (err.permanent) throw err;
            // Continue with the ranged path, which retries and resumes. Its
            // progress restarts from 0, so a UI counter can step backwards
            // once here.
        }
    }

    // The first range is also the probe. A server that ignores Range answers
    // 200 with the whole body, which is returned as-is.
    const first = await fetchRange(url, 0, CHUNK - 1, { stallMs, retries });
    if (first.status !== 206) return first.buf;

    // A cross-origin page sees Content-Range only if the server's CORS policy
    // exposes it, and the weights bucket's does not. The manifest's size is
    // used then.
    const fromRange = Number(first.range?.match(/\/(\d+)$/)?.[1]);
    const total = fromRange > 0 ? fromRange : bytes;
    if (!Number.isFinite(total) || total <= 0) {
        throw new Error(`${filename}: 206 without a usable Content-Range `
            + `(${first.range ?? 'absent'})`);
    }
    if (first.buf.byteLength > total) {
        throw new Error(`${filename}: range at 0 returned ${first.buf.byteLength} bytes, `
            + `exceeding total ${total}`);
    }
    if (total === first.buf.byteLength) {
        onBytes?.(total, total);
        return first.buf;
    }

    const out = new Uint8Array(total);
    out.set(new Uint8Array(first.buf), 0);
    let done = first.buf.byteLength;
    onBytes?.(done, total);

    while (done < total) {
        const to = Math.min(done + CHUNK, total) - 1;
        const { status, buf } = await fetchRange(url, done, to, { stallMs, retries });
        if (!buf.byteLength) throw new Error(`${filename}: empty range at ${done}`);
        if (status === 200) {
            if (buf.byteLength !== total) {
                throw new Error(`${filename}: HTTP 200 body size ${buf.byteLength} does not `
                    + `match expected ${total}`);
            }
            onBytes?.(total, total);
            return buf;
        }
        if (status !== 206) {
            throw new Error(`${filename}: unexpected HTTP ${status} for range ${done}-${to}`);
        }
        if (done + buf.byteLength > total) {
            throw new Error(`${filename}: range at ${done} returned ${buf.byteLength} bytes, `
                + `exceeding total ${total}`);
        }
        out.set(new Uint8Array(buf), done);
        done += buf.byteLength;
        onBytes?.(done, total);
    }
    return out.buffer;
}

// Fetch a weight file as either a sliceable OPFS handle (when cached, avoiding
// holding a multi-GB ArrayBuffer in RAM during upload) or an ArrayBuffer.
async function loadBlob(baseUrl, filename, onBytes, { bytes, stallMs, retries } = {}) {
    // A source's files do not exist anywhere: its provider produces each on
    // the way in (for a checkpoint, from byte ranges of its safetensors).
    if (isSource(baseUrl)) return { buffer: await (await openSource(baseUrl)).buffer(filename, onBytes) };
    if (bytes > 0 && getWeightCache()) {
        return fetchAndCacheWeight(baseUrl, filename, {
            bytes,
            onBytes,
            wholeMax: WHOLE_MAX,
            chunkBytes: CHUNK,
            fetchRange,
            downloadBuffer: () => loadFileUncached(baseUrl, filename, onBytes, { bytes, stallMs, retries }),
            stallMs,
            retries,
        });
    }
    return { buffer: await loadFileUncached(baseUrl, filename, onBytes, { bytes, stallMs, retries }) };
}

// `bytes` is the file's size from the manifest (split.js's fileBytes()), used
// to choose between the whole-file / ranged paths and to verify OPFS cache
// hits. `stallMs` and `retries` override the watchdog and per-range attempts.
export async function loadFile(baseUrl, filename, onBytes,
                               { bytes, stallMs, retries } = {}) {
    const res = await loadBlob(baseUrl, filename, onBytes, { bytes, stallMs, retries });
    if (res.handle) {
        try { return await readCachedBuffer(res.handle); }
        finally { await res.handle.close?.(); }
    }
    return res.buffer;
}

// loadFile for a consumer that wants the bytes as they arrive instead of one
// ArrayBuffer at the end: each ranged chunk goes to `sink(at, bytes)` and is
// then dropped, so a file larger than memory can stream into an OPFS copy or
// a mapped park buffer (experts.js parkWriter, expert-disk.js ingest). `from`
// resumes mid-file (an ingest's checkpoint). `bytes` — the file's size from
// the manifest — is required: this path never buffers, so it cannot fall back
// to a whole-body GET.
export async function loadFileInto(baseUrl, filename, sink,
                                   { bytes, from = 0, onBytes, stallMs, retries, keep = true } = {}) {
    const url = `${baseUrl}/${filename}`;
    if (!(bytes > 0)) throw new Error(`${filename}: loadFileInto needs the manifest size`);
    let done = from;
    if (isSource(baseUrl)) {
        const source = await openSource(baseUrl);
        // `keep: false`: the caller keeps its own copy (the OPFS expert
        // store), so a converting source need not cache the file too.
        for await (const chunk of source.file(filename, { from, to: bytes, keep })) {
            const n = chunk.byteLength;
            if (done + n > bytes) {
                throw new Error(`${filename}: source chunk at ${done} (${n} bytes) exceeds ${bytes}`);
            }
            await sink(done, chunk);
            done += n;
            onBytes?.(done, bytes);
        }
        return;
    }
    while (done < bytes) {
        const to = Math.min(done + CHUNK, bytes) - 1;
        const { status, buf } = await fetchRange(url, done, to, { stallMs, retries });
        if (!buf.byteLength) throw new Error(`${filename}: empty range at ${done}`);
        let got;
        if (status === 206) {
            if (done + buf.byteLength > bytes) {
                throw new Error(`${filename}: range at ${done} returned ${buf.byteLength} bytes, `
                    + `exceeding ${bytes}`);
            }
            got = new Uint8Array(buf);
        } else if (status === 200) {
            // A server that ignores Range answers 200 with the whole body; feed
            // the part asked for and finish.
            if (buf.byteLength !== bytes) {
                throw new Error(`${filename}: HTTP 200 body size ${buf.byteLength} does not `
                    + `match expected ${bytes}`);
            }
            got = new Uint8Array(buf, done, bytes - done);
        } else {
            throw new Error(`${filename}: unexpected HTTP ${status} for range ${done}-${to}`);
        }
        // Counted before the sink runs: a sink may transfer the chunk's
        // buffer to a worker (the OPFS ingest does), and a view on a detached
        // buffer reads byteLength 0 — which would refetch this range forever.
        const n = got.byteLength;
        await sink(done, got);
        done += n;
        onBytes?.(done, bytes);
    }
}

// Read a typed view of [offset, offset + size) from either an ArrayBuffer
// (zero-copy view) or a cached file reader `{ byteLength, read(from, to) }`
// (one tensor slice in RAM at a time).
async function readTensorView(blob, Arr, elemBytes, offset, size) {
    if (typeof blob.read === 'function') {
        const chunk = await blob.read(offset, offset + size);
        if (chunk.byteLength !== size) {
            throw new Error(`cached tensor short read at ${offset}: got ${chunk.byteLength}, expected ${size}`);
        }
        return new Arr(chunk.buffer, chunk.byteOffset, size / elemBytes);
    }
    return new Arr(blob, offset, size / elemBytes);
}

// One .bin → { name: GPUBuffer }, checking each tensor's shape against
// `expected`, which maps name → shape.
//
// `blob` is either an ArrayBuffer or a sliceable cached handle
// `{ byteLength, read(from, to) }`.
//
// f16 and q8 bytes are uploaded unchanged, and the shaders reinterpret them.
//
// Wrapped in error scopes, because a failed createBuffer/writeBuffer reports
// nothing: WebGPU returns an invalid buffer, every later use is a no-op, and
// the peer would compute with missing weights. The error is thrown, so
// engine.js's #fill() can stop and give back the rest of the claim.
//
// The result has `bytes`, the GPU memory the upload uses (including a q8
// tensor's scales). It is non-enumerable, so iterating the object yields only
// name → GPUBuffer. `strict: false` uploads only the `expected` tensors from a
// file that holds more.
async function uploadTensors(device, blob, entries, filename, expected, dtype = 'f32',
                             { strict = true } = {}) {
    const byName = new Map(entries.map((e) => [e.name, e]));
    const out = {};
    let total = 0;
    // Two scopes: a failed createBuffer is 'out-of-memory', and the
    // writeBuffer that follows on the invalid buffer is a 'validation' error.
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let caught;
    try {
        for (const [name, shape] of Object.entries(expected)) {
            const e = byName.get(name);
            if (!e) throw new Error(`${filename}: no tensor named ${name}`);
            if (e.shape.length !== shape.length || e.shape.some((v, i) => v !== shape[i]))
                throw new Error(`${filename}:${name} shape [${e.shape}], expected [${shape}]`);

            // The entry's dtype overrides the file's: a q8 build mixes
            // quantized projections with f32 norm weights.
            const per = e.dtype ?? dtype;
            if (!(per in DTYPES))
                throw new Error(`${filename}:${name} has unsupported dtype ${per}`);
            const elems = shape.reduce((a, b) => a * b, 1);

            if (per === 'q8') {
                if (e.scales_offset === undefined || !e.group)
                    throw new Error(`${filename}:${name} is q8 but carries no scales/group`);
                if (shape.length !== 2)
                    throw new Error(`${filename}:${name} q8 tensor must be 2D, got [${shape}]`);
                if (e.size !== elems)
                    throw new Error(`${filename}:${name} q8 size is ${e.size} bytes, `
                        + `expected ${elems} for [${shape}]`);
                // Both views need 4-byte alignment. int8 blocks are N*K bytes
                // with K divisible by 4, so every offset in the file is
                // aligned.
                if (e.offset % 4 || e.size % 4 || e.scales_offset % 4)
                    throw new Error(`${filename}:${name} q8 offsets/size ${e.offset}/`
                        + `${e.size}/${e.scales_offset} are not 4-byte aligned`);
                // Every 2D q8 projection (all matmul weights; wte is also checked
                // in checkManifest when tied to lm_head) packs 4 int8s per u32 along K.
                if (name !== 'wte' && shape[1] % 4 !== 0)
                    throw new Error(`${filename}:${name} q8 inner dim K (${shape[1]}) `
                        + `must be a multiple of 4`);
                const ngroup = Math.ceil(shape[1] / e.group);
                if (e.scales_size !== shape[0] * ngroup * 4)
                    throw new Error(`${filename}:${name} scales are ${e.scales_size} bytes, `
                        + `expected ${shape[0] * ngroup * 4} for [${shape}] at group ${e.group}`);
                if (e.offset < 0 || e.offset + e.size > blob.byteLength
                    || e.scales_offset < 0 || e.scales_offset + e.scales_size > blob.byteLength)
                    throw new Error(`${filename}:${name} q8 range exceeds file size ${blob.byteLength}`);
                const data = await readTensorView(blob, Uint8Array, 1, e.offset, e.size);
                const scales = await readTensorView(blob, Float32Array, 4, e.scales_offset, e.scales_size);
                out[name] = uploadQ8(device, data, scales, e.group);
                total += e.size + e.scales_size;
                continue;
            }

            const { bytes, array: Arr, upload } = DTYPES[per];
            if (e.size !== elems * bytes)
                throw new Error(`${filename}:${name} size is ${e.size} bytes, `
                    + `expected ${elems * bytes} for [${shape}] ${per}`);
            // A .bin is concatenated tensors, and every offset is aligned to
            // its tensor's element size.
            if (e.offset % bytes || e.size % bytes)
                throw new Error(`${filename}:${name} offset ${e.offset}/size ${e.size} `
                    + `not aligned to ${per}`);
            if (e.offset < 0 || e.offset + e.size > blob.byteLength)
                throw new Error(`${filename}:${name} range [${e.offset}, ${e.offset + e.size}) `
                    + `exceeds file size ${blob.byteLength}`);
            out[name] = upload(device, await readTensorView(blob, Arr, bytes, e.offset, e.size));
            total += e.size;
        }
        for (const e of entries) {
            if (strict && !(e.name in expected)) throw new Error(`${filename}: unexpected tensor ${e.name}`);
        }
    } catch (err) {
        caught = err;
    }
    // Popped in the reverse of the push order.
    const validation = await device.popErrorScope();
    const oom = await device.popErrorScope();
    // On any failure, destroy what was uploaded. The caller never receives
    // these buffers, and the GPU may be out of memory.
    if (caught || oom || validation) destroyTensors(...Object.values(out));
    if (caught) throw caught;
    if (oom || validation) {
        throw new Error(`${filename}: GPU ran out of memory uploading its tensors `
            + `(${(oom ?? validation).message || 'out of memory'}). This GPU cannot hold `
            + `as many blocks as were claimed for it.`);
    }
    return Object.defineProperty(out, 'bytes', { value: total, writable: true });
}

// Destroy tensors made by uploadTensors(), including q8 scales. Dropping the
// last reference is not enough: a GPUBuffer keeps its memory until garbage
// collection, which may never run for a 1 GiB table.
export function destroyTensors(...buffers) {
    for (const buf of buffers) {
        if (!buf || typeof buf.destroy !== 'function') continue;
        if (isQ8(buf)) q8Of(buf).scales.destroy();
        if (isMxfp4(buf)) mxfp4Of(buf).scales.destroy();
        buf.destroy();
    }
}

// The tensors of a full_attention block, derived from the model's dimensions.
// `qDim` (n_heads*head_dim) equals `H` except on a hybrid checkpoint's
// full-attention layers (Qwen3.8-27B: 6144 vs 5120). Those layers also have
// attn_gate (split from a double-width q_proj at conversion) and
// q_norm/k_norm.
function fullAttnBlockShapes(d) {
    const H = d.hidden, kvDim = d.n_kv_heads * d.head_dim, qDim = d.n_heads * d.head_dim;
    const shapes = {
        input_layernorm:          [H],
        q_proj:                   [qDim, H],
        k_proj:                   [kvDim, H],
        v_proj:                   [kvDim, H],
        o_proj:                   [H, qDim],
        post_attention_layernorm: [H],
        gate_proj:                [d.ffn, H],
        up_proj:                  [d.ffn, H],
        down_proj:                [H, d.ffn],
    };
    // The attention output gate rides only on the hybrid family's layers;
    // QK-norm also on plain Qwen3 attention (d.qkNorm).
    if (d.hybrid) shapes.attn_gate = [qDim, H];
    if (d.attnBias) Object.assign(shapes, { q_bias: [qDim], k_bias: [kvDim], v_bias: [kvDim] });
    if (d.hybrid || d.qkNorm) {
        shapes.q_norm = [d.head_dim];
        shapes.k_norm = [d.head_dim];
    }
    return shapes;
}

// The tensors of a linear_attention (Gated DeltaNet) block. Called only for a
// hybrid checkpoint's linear layers, so `d.linear` is set. Names and shapes
// match tools/convert_hf.py's linear_attn_layer_tensors().
function linearAttnBlockShapes(d) {
    const H = d.hidden;
    const { keyDim, valueDim, nV, Dv, K4 } = d.linear;
    return {
        input_layernorm:          [H],
        post_attention_layernorm: [H],
        in_proj_q: [keyDim, H],
        in_proj_k: [keyDim, H],
        in_proj_v: [valueDim, H],
        in_proj_z: [valueDim, H],
        in_proj_b: [nV, H],
        in_proj_a: [nV, H],
        conv1d_q:  [keyDim, K4],
        conv1d_k:  [keyDim, K4],
        conv1d_v:  [valueDim, K4],
        gate_params: [2 * nV],
        gated_norm:  [Dv],
        out_proj:    [H, valueDim],
        gate_proj:   [d.ffn, H],
        up_proj:     [d.ffn, H],
        down_proj:   [H, d.ffn],
    };
}

// `index` is the block's global index, which decides whether its FFN is the
// dense SwiGLU or the routed mixture: a MoE block drops gate/up/down for the
// router (and the shared expert's three projections, when it has one). The
// routed expert tables live in their own file (loadExperts), not here.
// `indexed_attention` (qwen4's QSA) is a full_attention block plus the
// indexer's three tensors; an hc checkpoint swaps the two per-block norms for
// the two hyper-connection sites' tensors (tools/convert_hf.py's
// hc_site_tensors / indexer_tensors).
function blockShapes(d, kind = 'full_attention', index = null) {
    if (d.ds) return dsBlockShapes(d, index);
    const shapes = kind === 'linear_attention' ? linearAttnBlockShapes(d) : fullAttnBlockShapes(d);
    const H = d.hidden;
    if (kind === 'indexed_attention') {
        const ix = d.indexer;
        shapes.indexer_qk_proj = [(ix.nHeads + 1) * ix.headDim, H];
        shapes.indexer_q_norm  = [ix.headDim];
        shapes.indexer_k_norm  = [ix.headDim];
    }
    if (d.hc) {
        delete shapes.input_layernorm;
        delete shapes.post_attention_layernorm;
        const W = H * d.hc.count, R = d.hc.lowrank;
        for (const site of ['attn', 'mlp']) {
            shapes[`hc_${site}_norm`]   = [W];
            shapes[`hc_${site}_down`]   = [R, W];
            shapes[`hc_${site}_up`]     = [W, R];
            shapes[`hc_${site}_inject`] = [d.hc.count, W];
        }
    }
    // The PLE layer's injection tensors ride in its block file (the n-gram
    // table itself is the enqueuer's ple.bin). The conv is depthwise over the
    // whole stream row, like linear_attn's over its channels.
    if (d.ple && index === d.ple.layer) {
        const W = rowWidth({ hidden: H, hc: d.hc }), pd = d.ple.embed_dim;
        shapes.ple_key        = [W, pd];
        shapes.ple_value      = [H, pd];
        shapes.ple_norm_key   = [W];
        shapes.ple_norm_query = [W];
        shapes.ple_norm_conv  = [W];
        shapes.ple_conv       = [W, d.ple.conv_kernel];
    }
    if (index == null || !d.moe?.layers.has(index)) return shapes;
    const m = d.moe;
    delete shapes.gate_proj;
    delete shapes.up_proj;
    delete shapes.down_proj;
    shapes.router = [m.nExpS, H];
    if (m.sharedInter > 0) {
        shapes.shared_gate_proj = [m.sharedInter, H];
        shapes.shared_up_proj   = [m.sharedInter, H];
        shapes.shared_down_proj = [H, m.sharedInter];
    }
    return shapes;
}

// The pre-head collapse: a single final RMSNorm, or on an hc checkpoint the
// top-level hyper-connection mixer (grouped norm + lowrank mix, no inject),
// which replaces it (there is no model.norm in such checkpoints).
export function endNormShapes(d) {
    if (!d.hc) return { norm: [d.hidden] };
    const W = d.hidden * d.hc.count;
    return { mixer_norm: [W], mixer_down: [d.hc.lowrank, W], mixer_up: [W, d.hc.lowrank] };
}

// The manifest's record descriptor for one MoE block's experts file, or
// undefined. Keyed without the extension, so the layout can change without
// renaming the section.
export function expertsDesc(manifest, index) {
    return manifest.experts?.[`block_${String(index).padStart(2, '0')}`];
}

// Fetch one MoE block's experts file and assemble its per-expert records into
// the stacked tables the MoE kernels index ([nExp*inter, H] gate/up and
// [nExp*H, inter] down, plus stacked scales for q8). Records are 4 KiB-
// aligned so the offload tiers read one expert in one contiguous read; the
// resident path pays one de-interleaving pass here instead.
export async function loadExperts(device, { baseUrl, manifest, d, index, onBytes } = {}) {
    baseUrl ??= await activeWeights();
    const desc = expertsDesc(manifest, index);
    if (!desc) throw new Error(`block ${index}: manifest has no experts entry`);
    const blob = await loadFile(baseUrl, desc.file, onBytes, { bytes: desc.size });
    return uploadExpertRecords(device, blob, desc, d);
}

// The record → stacked-table assembly, shared with the offload tiers' ingest
// checks. `blob` holds `desc.experts` records of `desc.record_bytes` each.
export function uploadExpertRecords(device, blob, desc, d) {
    const m = d.moe;
    const expect = {
        gate: [m.inter, d.hidden], up: [m.inter, d.hidden], down: [d.hidden, m.inter],
    };
    const n = desc.experts;
    if (n !== m.nExp)
        throw new Error(`${desc.file}: has ${n} experts, expected ${m.nExp}`);
    if (!Number.isInteger(desc.record_bytes) || desc.record_bytes <= 0 || desc.record_bytes % 4 !== 0)
        throw new Error(`${desc.file}: invalid record_bytes ${desc.record_bytes}`);
    if (blob.byteLength < n * desc.record_bytes)
        throw new Error(`${desc.file}: ${blob.byteLength} bytes for ${n} records of `
            + `${desc.record_bytes}`);
    const out = {};
    let total = 0;
    // Two scopes, as uploadTensors: a failed createBuffer is 'out-of-memory',
    // and the writeBuffer that follows on the invalid buffer is 'validation'.
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    const byName = new Map((desc.slices ?? []).map((s) => [s.name, s]));
    try {
        for (const [name, shape] of Object.entries(expect)) {
            const sl = byName.get(name);
            if (!sl) throw new Error(`${desc.file}: no slice named ${name}`);
            if (sl.shape.length !== 2 || sl.shape[0] !== shape[0] || sl.shape[1] !== shape[1])
                throw new Error(`${desc.file}:${name} shape [${sl.shape}], expected [${shape}]`);
            const elems = shape[0] * shape[1];
            if (sl.dtype === 'q8') {
                if (sl.scales_offset == null || !sl.group)
                    throw new Error(`${desc.file}:${name} is q8 but carries no scales/group`);
                if (sl.shape[1] % 4 !== 0)
                    throw new Error(`${desc.file}:${name} q8 inner dim K (${sl.shape[1]}) `
                        + `must be a multiple of 4`);
                if (sl.size !== elems)
                    throw new Error(`${desc.file}:${name} q8 size is ${sl.size} bytes, `
                        + `expected ${elems} for [${shape}]`);
                if (sl.offset % 4 || sl.size % 4 || sl.scales_offset % 4)
                    throw new Error(`${desc.file}:${name} q8 offsets/size ${sl.offset}/`
                        + `${sl.size}/${sl.scales_offset} are not 4-byte aligned`);
                const ngroup = Math.ceil(shape[1] / sl.group);
                if (sl.scales_size !== shape[0] * ngroup * 4)
                    throw new Error(`${desc.file}:${name} scales are ${sl.scales_size} bytes, `
                        + `expected ${shape[0] * ngroup * 4} for [${shape}] at group ${sl.group}`);
                if (sl.offset < 0 || sl.offset + sl.size > desc.record_bytes
                    || sl.scales_offset < 0 || sl.scales_offset + sl.scales_size > desc.record_bytes)
                    throw new Error(`${desc.file}:${name} q8 slice exceeds record_bytes (${desc.record_bytes})`);
                const data = new Uint8Array(n * sl.size);
                const scales = new Float32Array(n * (sl.scales_size / 4));
                for (let e = 0; e < n; e++) {
                    const at = e * desc.record_bytes;
                    data.set(new Uint8Array(blob, at + sl.offset, sl.size), e * sl.size);
                    scales.set(new Float32Array(blob, at + sl.scales_offset, sl.scales_size / 4),
                               e * (sl.scales_size / 4));
                }
                out[name] = uploadQ8(device, data, scales, sl.group);
                total += data.byteLength + scales.byteLength;
            } else if (sl.dtype === 'f32' || sl.dtype == null) {
                if (sl.size !== elems * 4)
                    throw new Error(`${desc.file}:${name} f32 size is ${sl.size} bytes, `
                        + `expected ${elems * 4} for [${shape}]`);
                if (sl.offset % 4 || sl.size % 4)
                    throw new Error(`${desc.file}:${name} f32 offset/size ${sl.offset}/${sl.size} `
                        + `not 4-byte aligned`);
                if (sl.offset < 0 || sl.offset + sl.size > desc.record_bytes)
                    throw new Error(`${desc.file}:${name} slice [${sl.offset}, ${sl.offset + sl.size}) `
                        + `exceeds record_bytes (${desc.record_bytes})`);
                const data = new Float32Array(n * (sl.size / 4));
                for (let e = 0; e < n; e++) {
                    data.set(new Float32Array(blob, e * desc.record_bytes + sl.offset, sl.size / 4),
                             e * (sl.size / 4));
                }
                out[name] = uploadF32(device, data);
                total += data.byteLength;
            } else if (sl.dtype === 'mxfp4') {
                // DeepSeek V4.1's experts, as the release packs them: nibbles,
                // then one e8m0 byte per 32 (kernels-dsv41.js MXFP4 tables).
                if (sl.size !== elems / 2 || sl.scales_size !== elems / 32 || sl.group !== 32)
                    throw new Error(`${desc.file}:${name} mxfp4 sizes ${sl.size}/${sl.scales_size} `
                        + `do not fit [${shape}]`);
                if (sl.offset < 0 || sl.offset + sl.size > desc.record_bytes
                    || sl.scales_offset < 0 || sl.scales_offset + sl.scales_size > desc.record_bytes)
                    throw new Error(`${desc.file}:${name} mxfp4 slice exceeds record_bytes (${desc.record_bytes})`);
                const data = new Uint8Array(n * sl.size), scales = new Uint8Array(n * sl.scales_size);
                for (let e = 0; e < n; e++) {
                    const at = e * desc.record_bytes;
                    data.set(new Uint8Array(blob, at + sl.offset, sl.size), e * sl.size);
                    scales.set(new Uint8Array(blob, at + sl.scales_offset, sl.scales_size), e * sl.scales_size);
                }
                out[name] = uploadMxfp4(device, data, scales);
                total += data.byteLength + scales.byteLength;
            } else {
                throw new Error(`${desc.file}:${name} dtype ${sl.dtype}: the MoE kernels `
                    + `read f32, q8 or mxfp4 only`);
            }
        }
    } catch (err) {
        device.popErrorScope().catch(() => {});
        device.popErrorScope().catch(() => {});
        destroyTensors(...Object.values(out));
        throw err;
    }
    // Popped in the reverse of the push order.
    return device.popErrorScope().then(async (validation) => {
        const oom = await device.popErrorScope();
        if (oom || validation) {
            destroyTensors(...Object.values(out));
            throw new Error(`${desc.file}: GPU ran out of memory uploading the expert tables `
                + `(${(oom ?? validation).message || 'out of memory'})`);
        }
        return Object.defineProperty(out, 'bytes', { value: total, writable: true });
    });
}

// f16 weights need a device created with `shader-f16`. Checked before the
// download, so it does not fail later at shader compile. q8 needs no optional
// feature.
function dtypeOf(device, manifest, baseUrl) {
    const dtype = manifest?.dtype ?? 'f32';
    if (dtype === 'f16' && !device.features?.has('shader-f16')) {
        throw new Error(
            `${manifest?.model ?? baseUrl} ships f16 weights but this GPU's WebGPU `
            + `device has no shader-f16 support, so the kernels cannot read them.`);
    }
    return dtype;
}

// Upload tensors from a loaded blob, closing any OPFS handle afterwards and
// evicting the cached file if a non-OOM structural/short-read error occurs.
async function uploadLoaded(device, res, baseUrl, entries, filename, expected, dtype, opts) {
    try {
        return await uploadTensors(device, res.handle ?? res.buffer, entries, filename, expected, dtype, opts);
    } catch (err) {
        if (res.cached && !/ran out of memory/i.test(err?.message ?? '')) {
            await evictCachedWeight(baseUrl, filename);
        }
        throw err;
    } finally {
        await res.handle?.close?.();
    }
}

// Load and upload one block, the unit a peer downloads and starts serving.
// `index` is the block's index in the model, not in the caller's range.
export async function loadBlock(device, { baseUrl, manifest, d, index,
                                          onBytes, experts } = {}) {
    baseUrl ??= await activeWeights();
    const fn = `block_${String(index).padStart(2, '0')}.bin`;
    const res = await loadBlob(baseUrl, fn, onBytes, { bytes: fileBytes(manifest, fn) });
    // The kind comes from the manifest's layer_types ('full_attention' when
    // absent). It is attached to the weights, and model.js's block()
    // dispatches on it.
    const kind = d.layer_types?.[index] ?? 'full_attention';
    const uploaded = await uploadLoaded(device, res, baseUrl, manifest.files[fn], fn,
        blockShapes(d, kind, index), dtypeOf(device, manifest, baseUrl));
    // A MoE block's routed expert tables ride in their own file. Resident
    // path: fetched and stacked here; an offloading engine skips this and
    // routes the records to its expert store instead (`experts: false`).
    if (d.moe?.layers.has(index) && experts !== false) {
        try {
            uploaded.experts = await loadExperts(device, { baseUrl, manifest, d, index, onBytes });
        } catch (err) {
            destroyTensors(...Object.values(uploaded));
            throw err;
        }
        uploaded.bytes += uploaded.experts.bytes;
    }
    return Object.assign(uploaded, { kind });
}

// manifest.mtp.dspark (web/hf/dsv41.js describeDspark()) in loader.js's
// spelling. Stage s's tensors are mtp.bin's entries named `prefix[s] + name`
// (a window-only dsBlockShapes block, plus main_proj/main_norm on stage 0 and
// norm/markov_embed/markov_head/confidence on the last); its routed experts
// are manifest.experts[experts[s]], `nExp` records of the block layout.
export function dsparkDims(x) {
    return {
        stages: x.stages, blockSize: x.block_size, noise: x.noise_token_id, targets: x.target_layers,
        rank: x.markov_rank, nExp: x.n_routed_experts, K: x.top_k, window: x.window,
        prefix: x.prefix, experts: x.experts,
    };
}

// DeepSeek V4.1's DSpark drafter: mtp.bin's stages (dsv41.js dsDraftShapes,
// each tensor named `prefix[s] + name`) and each stage's routed experts
// (manifest.experts[experts[s]], stacked like a block's). Returns
// { kind: 'dspark', stages: [weights of stage s, with .experts], bytes } for
// dsv41.js makeDsDrafter.
export async function loadDspark(device, { baseUrl, manifest, d, onBytes } = {}) {
    baseUrl ??= await activeWeights();
    const p = d.mtp?.dspark;
    if (!p) throw new Error(`${manifest?.model ?? baseUrl} has no DSpark drafter`);
    const fn = d.mtp.file;
    const res = await loadBlob(baseUrl, fn, onBytes, { bytes: fileBytes(manifest, fn) });
    const expected = {};
    for (let s = 0; s < p.stages; s++) {
        for (const [name, shape] of Object.entries(dsDraftShapes(d, s))) expected[p.prefix[s] + name] = shape;
    }
    const all = await uploadLoaded(device, res, baseUrl, manifest.files[fn], fn, expected,
        dtypeOf(device, manifest, baseUrl));
    const dd = dsDraftDims(d);
    const stages = p.prefix.map((pre) => Object.fromEntries(Object.entries(all)
        .filter(([k]) => k.startsWith(pre)).map(([k, v]) => [k.slice(pre.length), v])));
    let bytes = all.bytes;
    try {
        for (let s = 0; s < p.stages; s++) {
            const desc = manifest.experts?.[p.experts[s]];
            if (!desc) throw new Error(`${fn}: manifest has no experts entry ${p.experts[s]}`);
            const blob = await loadFile(baseUrl, desc.file, onBytes, { bytes: desc.size });
            stages[s].experts = await uploadExpertRecords(device, blob, desc, dd);
            bytes += stages[s].experts.bytes;
        }
    } catch (err) {
        destroyTensors(...Object.values(all), ...stages.flatMap((w) => Object.values(w.experts ?? {})));
        throw err;
    }
    return { kind: 'dspark', stages, bytes };
}

// mtp.bin: the MTP draft head (model.js mtpBlock()). Its full-attention layer
// has a block's tensor names; `fc_e`/`fc_h` are the halves of its input
// projection, `enorm`/`hnorm`/`mtp_norm` its norms, and `embed_draft`/
// `head_draft` the first `draftVocab` rows of the embedding and the LM head.
export async function loadMtp(device, { baseUrl, manifest, d, onBytes } = {}) {
    baseUrl ??= await activeWeights();
    if (!d.mtp) throw new Error(`${manifest?.model ?? baseUrl} has no MTP head`);
    if (d.mtp.dspark) throw new Error(`${manifest?.model ?? baseUrl}: its draft head is DSpark, not an MTP head`);
    const fn = d.mtp.file, H = d.hidden, V = d.mtp.draftVocab;
    const res = await loadBlob(baseUrl, fn, onBytes, { bytes: fileBytes(manifest, fn) });
    const shapes = { ...fullAttnBlockShapes(d), enorm: [H], hnorm: [H], fc_e: [H, H], fc_h: [H, H],
                     mtp_norm: [H], embed_draft: [V, H], head_draft: [V, H] };
    const uploaded = await uploadLoaded(device, res, baseUrl, manifest.files[fn], fn, shapes,
        dtypeOf(device, manifest, baseUrl));
    return Object.assign(uploaded, { kind: 'full_attention', draftVocab: V });
}

// client.bin: `wte` and the final norm. An untied checkpoint's LM head is in a
// separate lm_head.bin, because wte and lm_head together can exceed the ~2 GiB
// several browsers allow for one fetched body. A tied checkpoint has no
// lm_head.bin, and forward() uses wte.
export async function loadClient(device, { baseUrl, manifest, d,
                                           onBytes } = {}) {
    baseUrl ??= await activeWeights();
    const dtype = dtypeOf(device, manifest, baseUrl);

    const cRes = await loadBlob(baseUrl, 'client.bin', onBytes,
        { bytes: fileBytes(manifest, 'client.bin') });
    const out = await uploadLoaded(device, cRes, baseUrl, manifest.files['client.bin'],
        'client.bin', { wte: [d.vocab, d.hidden], ...endNormShapes(d) }, dtype);   // read as [N, K]

    if (!d.tied_lm_head) {
        // Uses the same onBytes as client.bin: loadWeights() counts both
        // files as one unit of progress.
        try {
            const lmRes = await loadBlob(baseUrl, 'lm_head.bin', onBytes,
                { bytes: fileBytes(manifest, 'lm_head.bin') });
            const head = await uploadLoaded(device, lmRes, baseUrl,
                manifest.files['lm_head.bin'], 'lm_head.bin',
                { lm_head: [d.vocab, d.hidden] }, dtype);
            out.lm_head = head.lm_head;
            out.bytes += head.bytes;
        } catch (err) {
            destroyTensors(...Object.values(out));
            throw err;
        }
    }
    return out;
}

// What position 0 needs: `wte`, and the final norm stored in the same file.
// Not the LM head: on an untied checkpoint that is a second table of the same
// size, and only the peer holding the last position reads it.
//
// `have` is the weights a Runner already holds. A norm it has is not uploaded
// again.
export async function loadEmbed(device, { baseUrl, manifest, d, onBytes, have } = {}) {
    baseUrl ??= await activeWeights();
    const dtype = dtypeOf(device, manifest, baseUrl);
    const endShapes = endNormShapes(d);
    const endHave = Object.fromEntries(Object.keys(endShapes)
        .filter((n) => have?.[n]).map((n) => [n, have[n]]));
    // Tied, and the head is already loaded: its table is the embedding.
    if (d.tied_lm_head && have?.lm_head) {
        return Object.defineProperty({ wte: have.lm_head, ...endHave }, 'bytes',
            { value: 0, writable: true });
    }
    // Only what `have` lacks is uploaded (and returned): a norm the caller
    // already holds stays the caller's.
    const missing = Object.fromEntries(Object.entries(endShapes)
        .filter(([n]) => !have?.[n]));
    const res = await loadBlob(baseUrl, 'client.bin', onBytes,
        { bytes: fileBytes(manifest, 'client.bin') });
    return uploadLoaded(device, res, baseUrl, manifest.files['client.bin'],
        'client.bin', { wte: [d.vocab, d.hidden], ...missing }, dtype, { strict: false });
}

// What the last position needs: the final norm and the LM head. On a tied
// checkpoint the head is `wte`, so this loads client.bin, or nothing for a
// peer that already holds the embedding. On an untied checkpoint it loads
// lm_head.bin plus the norm. The norm is a few KB of client.bin and is fetched
// as a range, to avoid downloading `wte`, which this position does not read.
export async function loadHead(device, { baseUrl, manifest, d, onBytes, have } = {}) {
    baseUrl ??= await activeWeights();
    const dtype = dtypeOf(device, manifest, baseUrl);
    const none = () => Object.defineProperty({}, 'bytes', { value: 0, writable: true });
    const endNames = Object.keys(endNormShapes(d));
    const haveEnd = endNames.every((n) => have?.[n]);
    const endHave = Object.fromEntries(endNames.filter((n) => have?.[n])
        .map((n) => [n, have[n]]));

    if (d.tied_lm_head) {
        if (have?.wte && haveEnd) return Object.assign(none(), endHave, { wte: have.wte });
        const out = await loadEmbed(device, { baseUrl, manifest, d, onBytes, have });
        for (const n of endNames) out[n] ??= have?.[n];
        return out;
    }

    const out = none();
    let loadedNorm = null;
    if (haveEnd) {
        Object.assign(out, endHave);
    } else {
        loadedNorm = await loadNorm(device, { baseUrl, manifest, d, dtype });
        for (const n of endNames) out[n] = loadedNorm[n];
        out.bytes += loadedNorm.bytes;
    }
    try {
        const res = await loadBlob(baseUrl, 'lm_head.bin', onBytes,
            { bytes: fileBytes(manifest, 'lm_head.bin') });
        const head = await uploadLoaded(device, res, baseUrl,
            manifest.files['lm_head.bin'], 'lm_head.bin',
            { lm_head: [d.vocab, d.hidden] }, dtype);
        out.lm_head = head.lm_head;
        out.bytes += head.bytes;
    } catch (err) {
        if (loadedNorm) destroyTensors(...Object.values(loadedNorm));
        throw err;
    }
    return out;
}

// client.bin's pre-head collapse tensors only (endNormShapes: `norm`, or an
// hc checkpoint's mixer trio), with one ranged request for their bytes — they
// are written consecutively after `wte`, so one span covers them. Checks OPFS
// first if client.bin is already cached locally. A server that ignores Range
// answers with the whole file, which is used. On any other failure the whole
// file is fetched with loadBlob().
async function loadNorm(device, { baseUrl, manifest, d, dtype }) {
    const entries = manifest.files['client.bin'];
    const expected = endNormShapes(d);
    const wanted = entries.filter((x) => x.name in expected);
    if (wanted.length !== Object.keys(expected).length)
        throw new Error(`client.bin: expected tensors ${Object.keys(expected).join(', ')}`);
    const end = (e) => (e.scales_offset != null ? e.scales_offset + e.scales_size
                                                : e.offset + e.size);
    const lo = Math.min(...wanted.map((e) => e.offset));
    const hi = Math.max(...wanted.map(end));
    // Entries rebased to the span, scales included, so the views line up.
    const rebased = wanted.map((e) => ({ ...e, offset: e.offset - lo,
        ...(e.scales_offset != null && { scales_offset: e.scales_offset - lo }) }));
    if (!isSource(baseUrl)) {
        const cached = await openCachedWeight(baseUrl, 'client.bin', fileBytes(manifest, 'client.bin'));
        if (cached) {
            try {
                const slice = await cached.read(lo, hi);
                if (slice.byteLength === hi - lo) {
                    const buf = slice.byteOffset === 0 && slice.byteLength === slice.buffer.byteLength
                        ? slice.buffer : slice.slice().buffer;
                    return await uploadTensors(device, buf, rebased, 'client.bin', expected, dtype);
                }
            } catch { /* fall through to network range */ }
            finally { await cached.close?.(); }
        }
    }
    try {
        const { status, buf } = isSource(baseUrl)
            ? { status: 206, buf: await (await openSource(baseUrl)).buffer('client.bin', null, { from: lo, to: hi }) }
            : await fetchRange(`${baseUrl}/client.bin`, lo, hi - 1);
        if (status === 206 && buf.byteLength === hi - lo) {
            return await uploadTensors(device, buf, rebased, 'client.bin', expected, dtype);
        }
        if (status === 200 && buf.byteLength >= hi) {
            return await uploadTensors(device, buf, entries, 'client.bin', expected, dtype,
                { strict: false });
        }
    } catch (err) {
        console.warn(`client.bin: could not fetch the final norm as a range `
            + `(${err.message}); fetching the whole file`);
    }
    const res = await loadBlob(baseUrl, 'client.bin', undefined,
        { bytes: fileBytes(manifest, 'client.bin') });
    try {
        return await uploadTensors(device, res.handle ?? res.buffer, entries, 'client.bin',
            expected, dtype, { strict: false });
    } finally {
        await res.handle?.close?.();
    }
}

// Returns the weights object plus the dims it was loaded with. Pass those dims
// to forward()/makeCache()/makeScratch().
//
// `blocks` is a half-open range [lo, hi) for part of the stack. The returned
// `layers` is indexed from 0 either way. `client` fetches client.bin (and
// lm_head.bin), needed only for the embedding and head.
export async function loadWeights(device, { baseUrl, manifest, d,
                                            onProgress, blocks, client = true } = {}) {
    baseUrl ??= await activeWeights();
    manifest ??= await loadManifest(baseUrl);
    d ??= manifest ? dimsFromManifest(manifest) : DIMS;

    const problems = checkManifest(manifest, d);
    if (problems.length) {
        throw new Error(`${manifest.model ?? baseUrl} cannot run on these kernels:\n  ` +
            problems.join('\n  '));
    }

    dtypeOf(device, manifest, baseUrl);        // fail before downloading anything

    const [lo, hi] = blocks ?? [0, d.n_layer];
    const total = (hi - lo) + (client ? 1 : 0);
    let done = 0;
    const log = (msg) => onProgress?.(done, total, msg);
    const mib = (name) => (b, t) =>
        log(`${name} ${(b / 2 ** 20).toFixed(0)}/${(t / 2 ** 20).toFixed(0)} MiB`);

    let shared = null;
    const layers = [];
    try {
        if (client) {
            log('fetching client.bin…');
            shared = await loadClient(device, { baseUrl, manifest, d, onBytes: mib('client.bin') });
            done++;
            log('client.bin uploaded');
        }

        for (let i = lo; i < hi; i++) {
            const fn = `block_${String(i).padStart(2, '0')}.bin`;
            log(`fetching ${fn}…`);
            layers.push(await loadBlock(device, { baseUrl, manifest, d, index: i,
                                                  onBytes: mib(fn) }));
            done++;
            log(`${fn} uploaded`);
        }
    } catch (err) {
        if (shared) destroyTensors(...Object.values(shared));
        for (const layer of layers) {
            if (layer.experts) destroyTensors(...Object.values(layer.experts));
            destroyTensors(...Object.values(layer));
        }
        throw err;
    }

    return { ...(shared ?? {}), layers, manifest, d };
}
