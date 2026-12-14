// A HuggingFace model repository as a transport: small JSON/text files and
// byte ranges of large ones, over the hub's public HTTP API. Works from a
// browser (the hub answers cross-origin, honours Range and exposes
// Content-Range) and from Node.
//
// A file is addressed as https://huggingface.co/<id>/resolve/<revision>/<path>.
// A weights file answers with a redirect to a signed CDN URL. That hop is
// marked no-store and is rate limited, so the signed URL is remembered and
// reused for later ranges of the same file until the CDN refuses it.

import { chatFormat } from './ingest.js';
import { isDsv41, quantProblem } from './dsv41.js';
import { assertSafeRepoPath, abortedError } from './safetensors.js';
import { readPreTokenizer } from '../model/pretokenizer.js';

export const HUB = 'https://huggingface.co';

// One range request, body included, gets this long. Ranges are a few MiB
// (safetensors.js PIECE), so even a slow link finishes well inside it.
const RANGE_MS = 120000;

// Maximum bytes read from an HTTP 200 fallback response (when a server
// ignores Range). Large files must be served with HTTP 206 Range support.
export const RANGE_200_MAX = 32 * 1024 * 1024;

// Validates a bare `<org>/<name>` HuggingFace model ID, rejecting `.` and `..`
// path traversal segments.
function assertValidModelId(id, ref = id) {
    if (typeof id !== 'string' || !/^[\w.-]+\/[\w.-]+$/.test(id)) {
        throw Object.assign(new Error(`${ref}: not a HuggingFace model id (expected <org>/<name>)`), { permanent: true });
    }
    const [org, name] = id.split('/');
    if (org === '.' || org === '..' || name === '.' || name === '..') {
        throw Object.assign(new Error(`${ref}: not a HuggingFace model id (expected <org>/<name>)`), { permanent: true });
    }
    return id;
}

function assertValidRevision(revision, ref = revision) {
    if (typeof revision !== 'string' || !/^[\w./-]+$/.test(revision)
        || revision.split('/').some((seg) => !seg || seg === '.' || seg === '..')) {
        throw Object.assign(new Error(`${ref}: bad revision`), { permanent: true });
    }
    return revision;
}

export const encodeRepoPath = (path) => assertSafeRepoPath(path).split('/').map(encodeURIComponent).join('/');

// Reads bytes [from, to] (inclusive) from a Range response (206) or a full-body
// fallback response (200) with strict byte caps so an untrusted server cannot
// force unbounded memory allocation.
export async function readRangeResponse(r, from, to, label, { maxFullBytes = RANGE_200_MAX } = {}) {
    const want = to - from + 1;
    const clRaw = r.headers?.get?.('content-length');
    const cl = clRaw != null && /^\d+$/.test(clRaw.trim()) ? Number(clRaw.trim()) : null;

    if (r.status === 206) {
        if (cl !== null && cl > want) {
            await r.body?.cancel?.().catch(() => {});
            throw Object.assign(new Error(`${label}: 206 response length ${cl} exceeds requested ${want} bytes`), { permanent: true });
        }
        if (r.body?.getReader) {
            const reader = r.body.getReader();
            const cap = cl ?? want;
            const out = new Uint8Array(cap);
            let total = 0;
            try {
                for (;;) {
                    const { done, value } = await reader.read();
                    if (done) break;
                    const chunk = value instanceof Uint8Array ? value : new Uint8Array(value);
                    if (total + chunk.byteLength > cap) {
                        await reader.cancel().catch(() => {});
                        throw Object.assign(new Error(`${label}: 206 response exceeded requested ${cap} bytes`), { permanent: true });
                    }
                    out.set(chunk, total);
                    total += chunk.byteLength;
                }
            } finally {
                reader.releaseLock();
            }
            if (cl !== null && total < cl) {
                throw new Error(`${label}: truncated 206 response (${total} of ${cl} bytes)`);
            }
            return total === out.byteLength ? out : out.slice(0, total);
        }
        const buf = new Uint8Array(await r.arrayBuffer());
        if (buf.byteLength > want) {
            throw Object.assign(new Error(`${label}: 206 response length ${buf.byteLength} exceeds requested ${want} bytes`), { permanent: true });
        }
        if (cl !== null && buf.byteLength < cl) {
            throw new Error(`${label}: truncated 206 response (${buf.byteLength} of ${cl} bytes)`);
        }
        return buf;
    }

    if (r.status === 200) {
        const need = to + 1;
        if (need > maxFullBytes) {
            await r.body?.cancel?.().catch(() => {});
            throw Object.assign(new Error(`${label}: server ignored Range (HTTP 200) for offset ${from}..${to}`), { permanent: true });
        }
        if (cl !== null && cl > maxFullBytes) {
            await r.body?.cancel?.().catch(() => {});
            throw Object.assign(new Error(`${label}: server ignored Range (HTTP 200, Content-Length ${cl} exceeds ${maxFullBytes} bytes)`), { permanent: true });
        }
        if (r.body?.getReader) {
            const reader = r.body.getReader();
            const out = new Uint8Array(want);
            let pos = 0, written = 0;
            try {
                for (;;) {
                    const { done, value } = await reader.read();
                    if (done) break;
                    const chunk = value instanceof Uint8Array ? value : new Uint8Array(value);
                    const chunkEnd = pos + chunk.byteLength;
                    if (chunkEnd > from && pos < need) {
                        const sliceStart = Math.max(0, from - pos);
                        const sliceEnd = Math.min(chunk.byteLength, need - pos);
                        out.set(chunk.subarray(sliceStart, sliceEnd), written);
                        written += sliceEnd - sliceStart;
                    }
                    pos = chunkEnd;
                    if (pos >= need) {
                        await reader.cancel().catch(() => {});
                        break;
                    }
                }
            } finally {
                reader.releaseLock();
            }
            if (cl !== null && pos < Math.min(cl, need)) {
                throw new Error(`${label}: truncated HTTP 200 response (${pos} of ${Math.min(cl, need)} bytes)`);
            }
            return written === want ? out : out.subarray(0, written);
        }
        const buf = new Uint8Array(await r.arrayBuffer());
        if (buf.byteLength > maxFullBytes) {
            throw Object.assign(new Error(`${label}: server ignored Range (HTTP 200, body ${buf.byteLength} exceeds ${maxFullBytes} bytes)`), { permanent: true });
        }
        if (cl !== null && buf.byteLength < cl) {
            throw new Error(`${label}: truncated HTTP 200 response (${buf.byteLength} of ${cl} bytes)`);
        }
        return buf.subarray(from, Math.min(need, buf.byteLength));
    }

    await r.body?.cancel?.().catch(() => {});
    throw Object.assign(new Error(`${label}: unexpected range status ${r.status}`), { permanent: true, status: r.status });
}

// The hub every reference resolves against. A mirror or a test server can
// stand in for huggingface.co (what HF_ENDPOINT does for the Python tools).
let hubUrl = HUB;
export function setHub(url) { hubUrl = (url ?? HUB).replace(/\/$/, ''); }

// 'hf:org/name', 'hf:org/name@revision', 'hf:org/name@revision:dtype',
// 'org/name', or a huggingface.co URL (with or without /tree/<revision>)
// → { id, revision, dtype }, the last two null when not given.
export function parseModelRef(ref) {
    let s = String(ref).trim();
    let revision = null, dtype = null;
    const url = /^https?:\/\/(?:www\.)?(?:huggingface\.co|hf\.co)\/(.+)$/i.exec(s);
    if (url) {
        const [org, name, kind, ...rest] = url[1].split(/[?#]/)[0].split('/').filter(Boolean);
        if (!org || !name) throw new Error(`${ref}: not a model URL (expected huggingface.co/<org>/<name>)`);
        if (['tree', 'blob', 'resolve'].includes(kind) && rest.length) revision = decodeURIComponent(rest[0]);
        s = `${org}/${name}`;
    } else {
        s = s.replace(/^hf:/i, '');
        const colon = /:(f32|f16|q8)$/.exec(s);
        if (colon) { dtype = colon[1]; s = s.slice(0, colon.index); }
        const at = s.lastIndexOf('@');
        if (at > 0) { revision = s.slice(at + 1); s = s.slice(0, at); }
    }
    assertValidModelId(s, ref);
    if (revision !== null) assertValidRevision(revision, ref);
    return { id: s, revision, dtype };
}

// The canonical name of a pinned model, usable as a weights "URL".
export const modelRef = (id, revision, dtype = null) =>
    `hf:${id}@${revision}${dtype ? `:${dtype}` : ''}`;

// Whether a weights "URL" names a HuggingFace repository.
export const isHf = (url) => typeof url === 'string' && /^hf:/i.test(url);

// Where a repo file lives, for a caller that fetches it itself (the
// tokenizer). `ref` is an hf: reference.
export function fileUrl(ref, path, hub = hubUrl) {
    const { id, revision } = parseModelRef(ref);
    return `${hub}/${id}/resolve/${encodeURIComponent(revision ?? 'main')}/${encodeRepoPath(path)}`;
}

// An access token for gated and private repositories, used by every httpRepo
// that is not given its own. It goes to the hub in an Authorization header
// and nowhere else: not to the signed CDN URLs a weights file redirects to
// (the signature in the URL is the grant there), not into a cache key, not
// into a log line.
let hubToken = null;
export function setToken(token) { hubToken = token || null; }

function fail(status, what, hadToken = false) {
    const hint = status === 401 || status === 403
        ? (hadToken
            ? ' (the access token was refused: its account may not have accepted this model\'s licence, or it lacks read access)'
            : ' (a gated or private repository: it needs a HuggingFace access token)')
        : status === 404 ? ' (no such repository, revision or file)'
        : status === 429 ? ' (rate limited by HuggingFace)' : '';
    const err = new Error(`${what}: ${status}${hint}`);
    err.status = status;
    err.permanent = status < 500 && status !== 429;
    return err;
}

export function sleep(ms, signals = []) {
    const active = signals.filter(Boolean);
    for (const s of active) if (s.aborted) return Promise.reject(abortedError(s));
    if (!active.length) return new Promise((res) => setTimeout(res, ms));
    return new Promise((res, rej) => {
        const cleanup = () => { for (const s of active) s.removeEventListener('abort', onAbort); };
        const onAbort = (ev) => { clearTimeout(timer); cleanup(); rej(abortedError(ev.target)); };
        const timer = setTimeout(() => { cleanup(); res(); }, ms);
        for (const s of active) s.addEventListener('abort', onAbort, { once: true });
    });
}

// `files`, when given, is the repo's file listing (from info()): a file not in
// it is known to be absent without asking, which keeps a browser's console
// free of 404s for the optional ones.
export function httpRepo(id, { revision = 'main', fetch: fetcher = globalThis.fetch, token = hubToken,
                               hub = hubUrl, retries = 4, files = null, signal: repoSignal = null } = {}) {
    assertValidModelId(id);
    assertValidRevision(revision);
    const listed = files ? new Set(files) : null;
    const auth = token ? { Authorization: `Bearer ${token}` } : {};
    const refused = (status, what) => fail(status, what, Boolean(token));
    const memo = new Map();          // small files already read: path → promise
    const signed = new Map();        // path → the CDN URL its resolve redirected to
    const url = (path) => `${hub}/${id}/resolve/${encodeURIComponent(revision)}/${encodeRepoPath(path)}`;

    // Retries a network failure, a 5xx or a 429 with backoff. Anything else
    // comes back to the caller, which knows whether a 404 is an error.
    async function get(target, headers) {
        let last;
        for (let attempt = 0; attempt <= retries; attempt++) {
            if (repoSignal?.aborted) throw abortedError(repoSignal);
            try {
                const init = repoSignal ? { headers, signal: repoSignal } : { headers };
                const r = await fetcher(target, init);
                if (r.status < 500 && r.status !== 429) return r;
                last = fail(r.status, target.split('?')[0]);
                await r.body?.cancel?.().catch(() => {});
            } catch (e) {
                if (repoSignal?.aborted) throw abortedError(repoSignal);
                last = e;
            }
            if (attempt < retries) await sleep(500 * 2 ** attempt, [repoSignal]);
        }
        throw last;
    }

    async function small(path) {
        if (listed && !listed.has(path)) return null;
        const r = await get(url(path), auth);
        if (r.status === 404) { await r.body?.cancel?.().catch(() => {}); return null; }
        if (!r.ok) { await r.body?.cancel?.().catch(() => {}); throw refused(r.status, `${id}/${path}`); }
        return r;
    }

    return {
        id, revision,

        // The commit this revision names, and whether the repo is open.
        async info() {
            const r = await get(`${hub}/api/models/${id}/revision/${encodeURIComponent(revision)}`, auth);
            if (!r.ok) { await r.body?.cancel?.().catch(() => {}); throw refused(r.status, id); }
            const j = await r.json();
            return { sha: j.sha, gated: Boolean(j.gated), private: Boolean(j.private),
                     files: (j.siblings ?? []).map((s) => s.rfilename),
                     tags: j.tags ?? [], library: j.library_name ?? null,
                     // Parameter count, for sizing suggestions (verdict.js).
                     params: j.safetensors?.total ?? j.gguf?.total ?? null };
        },

        // Each small file is fetched once: the config and the tokenizer are
        // asked for by more than one reader.
        json(path) {
            if (!memo.has(path)) {
                const p = small(path).then((r) => r?.json() ?? null);
                p.catch(() => memo.delete(path));
                memo.set(path, p);
            }
            return memo.get(path);
        },
        async text(path) { return (await small(path))?.text() ?? null; },

        // Bytes [from, to] of a file, inclusive, as the Range header counts.
        // Request and body are retried as one: a large download usually
        // fails in the streamed body, and a deadline covers a connection
        // that goes silent, which fetch alone never reports.
        async range(path, from, to, { signal: callSignal = null } = {}) {
            assertSafeRepoPath(path);
            const headers = { Range: `bytes=${from}-${to}` };
            const extSignals = [repoSignal, callSignal].filter(Boolean);
            let last;
            for (let attempt = 0; attempt <= retries; attempt++) {
                for (const s of extSignals) if (s.aborted) throw abortedError(s);
                const ac = new AbortController();
                let timedOut = false;
                const onExtAbort = () => ac.abort();
                for (const s of extSignals) s.addEventListener('abort', onExtAbort, { once: true });
                const timer = setTimeout(() => { timedOut = true; ac.abort(); }, RANGE_MS);
                try {
                    let r = null;
                    const cdn = signed.get(path);
                    if (cdn) {
                        // No Authorization here: the signature in the URL is the grant.
                        r = await fetcher(cdn, { headers, signal: ac.signal });
                        if (!r.ok) {                      // expired: resolve again
                            await r.body?.cancel?.().catch(() => {});
                            if (signed.get(path) === cdn) signed.delete(path);
                            r = null;
                        }
                    }
                    if (!r && token) {
                        // With a token the redirect is taken by hand, so the
                        // header cannot ride along to the CDN whatever the
                        // client does with redirects. A browser hides a manual
                        // redirect (opaqueredirect); there the hop is followed
                        // normally, and the Fetch standard drops Authorization
                        // when a redirect leaves the origin.
                        const hop = await fetcher(url(path), { headers: { ...headers, ...auth },
                                                               redirect: 'manual', signal: ac.signal });
                        const toLoc = hop.headers?.get?.('location');
                        if (hop.status >= 300 && hop.status < 400 && toLoc) {
                            await hop.body?.cancel?.().catch(() => {});
                            const cdnUrl = new URL(toLoc, url(path)).href;
                            signed.set(path, cdnUrl);
                            r = await fetcher(cdnUrl, { headers, signal: ac.signal });
                        } else if (hop.type !== 'opaqueredirect') {
                            r = hop;                       // answered directly, or refused
                        }
                        if (r && !r.ok) {
                            await r.body?.cancel?.().catch(() => {});
                            throw refused(r.status, `${id}/${path}`);
                        }
                    }
                    if (!r) {
                        r = await fetcher(url(path), { headers: { ...headers, ...auth }, signal: ac.signal });
                        if (!r.ok) {
                            await r.body?.cancel?.().catch(() => {});
                            throw refused(r.status, `${id}/${path}`);
                        }
                        if (r.url && r.url !== url(path)) signed.set(path, r.url);
                    }
                    return await readRangeResponse(r, from, to, `${id}/${path}`);
                } catch (e) {
                    for (const s of extSignals) if (s.aborted) throw abortedError(s);
                    if (e.permanent) throw e;
                    last = timedOut ? new Error(`${id}/${path}: no answer in ${RANGE_MS} ms`) : e;
                } finally {
                    clearTimeout(timer);
                    for (const s of extSignals) s.removeEventListener('abort', onExtAbort);
                }
                if (attempt < retries) await sleep(500 * 2 ** attempt, extSignals);
            }
            throw last;
        },
    };
}

// --- re-uploads: a copy of a model, and where its original is ---

// Matches what Shards.open() actually reads: either a single-file checkpoint
// (`model.safetensors`) or a sharded index (`model.safetensors.index.json`).
export const hasSafetensors = (files) =>
    files.includes('model.safetensors') || files.includes('model.safetensors.index.json');

// A repo's base models by relation, from its base_model: tags. A quantized or
// re-formatted copy says `quantized`; a fine-tune says `finetune`.
export function baseModels(tags) {
    const out = [];
    for (const t of tags ?? []) {
        if (typeof t !== 'string') continue;
        const m = /^base_model:(?:([a-z]+):)?(.+)$/.exec(t);
        if (!m) continue;
        const raw = m[2];
        try {
            const parsed = parseModelRef(raw);
            if (parsed.id !== raw || parsed.revision !== null || parsed.dtype !== null) continue;
            out.push({ relation: m[1] ?? 'plain', id: parsed.id });
        } catch {
            // Skip malformed or unsafe base_model tags.
        }
    }
    return out;
}

// Where a re-upload's name says the original is, when its tags do not:
// "<org>/<name>-GGUF" is usually a copy of "<org>/<name>".
export const strippedName = (id) => {
    const bare = id.replace(/[-_.](GGUF|gguf|AWQ|awq|GPTQ|MLX|mlx|FP8|fp8|[48]bit|bnb-4bit|NVFP4|Q\d\w*|\d-bit|quantized)[\w.-]*$/, '');
    if (bare === id) return null;
    try {
        const parsed = parseModelRef(bare);
        return parsed.id === bare && parsed.revision === null && parsed.dtype === null ? bare : null;
    } catch {
        return null;
    }
};

// Whether a repo is a copy of a model in a form this converter cannot read
// (GGUF only, re-quantized, an MLX export), and where to look for the
// original, best guess first. `config` may be null when it is not known yet.
//
// A `finetune` relation is never a candidate: that base is a different model.
// An untyped base_model tag counts only when the repo has no typed one, and
// the name without its format suffix is the last resort; the caller checks
// that a candidate exists.
export function reupload({ id, files = [], tags = [], library = null, config = null }) {
    // A format the converter reads natively is the original, not a copy
    // (DeepSeek V4.1 is published only as FP8 + MXFP4).
    const native = config && isDsv41(config.text_config?.model_type ?? config.model_type)
        && !quantProblem(config.quantization_config);
    const quant = !native && [config, config?.text_config].some((c) => c && (c.quantization_config || c.quantization));
    const why = !hasSafetensors(files)
        ? (files.some((f) => f.endsWith('.gguf')) ? 'it holds only GGUF weights' : 'it holds no safetensors weights')
        : quant ? 'its weights are already quantized'
        : (library === 'mlx' || tags.includes('mlx')) ? 'it is an MLX export' : null;
    if (!why) return null;
    const bases = baseModels(tags);
    const typed = bases.filter((b) => b.relation === 'quantized');
    const named = typed.length ? typed : bases.some((b) => b.relation !== 'plain') ? [] : bases;
    const guess = strippedName(id);
    const candidates = [...named.map((b) => ({ id: b.id, by: 'its base_model tag' })),
                        ...(guess ? [{ id: guess, by: 'its name' }] : [])]
        .filter((c, i, all) => c.id !== id && all.findIndex((x) => x.id === c.id) === i);
    return { why, candidates };
}

// What the client needs from the repo's tokenizer files: which prompt wrapper
// the chat template is, and the id of the token that ends a turn. Falls back
// to `tokenizer-compat/` when a repo ships its HF-format tokenizer there
// (Qwen4's root holds tiktoken.model + Python encoder).
export async function tokenizerFacts(repo) {
    const rootCfg = await repo.json('tokenizer_config.json');
    const compatCfg = rootCfg?.chat_template ? null : await repo.json('tokenizer-compat/tokenizer_config.json');
    const tokCfg = { ...(compatCfg ?? {}), ...(rootCfg ?? {}) };
    let template = await repo.text('chat_template.jinja')
        ?? tokCfg.chat_template
        ?? await repo.text('tokenizer-compat/chat_template.jinja')
        ?? null;
    // Several named templates: the default one is the chat template.
    if (Array.isArray(template)) {
        template = (template.find((t) => t.name === 'default') ?? template[0])?.template ?? null;
    }
    const fmt = chatFormat(template);
    let tokenizerPath = 'tokenizer.json';
    let tokenizer = await repo.json(tokenizerPath);
    if (!tokenizer) {
        const compatTok = await repo.json('tokenizer-compat/tokenizer.json');
        if (compatTok) {
            tokenizerPath = 'tokenizer-compat/tokenizer.json';
            tokenizer = compatTok;
        }
    }
    const problems = [];
    let eosTokenId = null;
    if (!tokenizer) {
        problems.push('no tokenizer.json: a slow or SentencePiece tokenizer, which the client cannot run');
    } else {
        const kind = tokenizer.model?.type;
        if (kind !== 'BPE') {
            problems.push(`tokenizer is ${kind ?? 'unknown'}; the client implements byte-level BPE only`);
        } else {
            const vocab = tokenizer.model?.vocab;
            if (!vocab || typeof vocab !== 'object' || Array.isArray(vocab) || !Array.isArray(tokenizer.model?.merges)) {
                problems.push('tokenizer.json missing model.vocab or model.merges');
            }
            try {
                readPreTokenizer(tokenizer.pre_tokenizer);
            } catch (e) {
                problems.push(e.message);
            }
        }
        const eos = typeof tokCfg.eos_token === 'string' ? tokCfg.eos_token : tokCfg.eos_token?.content;
        if (eos != null) {
            const vocab = tokenizer.model?.vocab;
            eosTokenId = (tokenizer.added_tokens ?? []).find((t) => t.content === eos)?.id
                ?? (vocab && typeof vocab === 'object' && Object.hasOwn(vocab, eos) ? vocab[eos] : null);
        }
    }
    return { chatFormat: fmt, eosTokenId, template: Boolean(template), templateText: template,
             tokenizerPath, problems };
}
