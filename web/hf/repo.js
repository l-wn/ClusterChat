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

export const HUB = 'https://huggingface.co';

// One range request, body included, gets this long. Ranges are a few MiB
// (safetensors.js PIECE), so even a slow link finishes well inside it.
const RANGE_MS = 120000;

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
    if (!/^[\w.-]+\/[\w.-]+$/.test(s)) throw new Error(`${ref}: not a HuggingFace model id (expected <org>/<name>)`);
    if (revision !== null && !/^[\w./-]+$/.test(revision)) throw new Error(`${ref}: bad revision`);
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
    return `${hub}/${id}/resolve/${encodeURIComponent(revision ?? 'main')}/${path}`;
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

// `files`, when given, is the repo's file listing (from info()): a file not in
// it is known to be absent without asking, which keeps a browser's console
// free of 404s for the optional ones.
export function httpRepo(id, { revision = 'main', fetch: fetcher = globalThis.fetch, token = hubToken,
                               hub = hubUrl, retries = 4, files = null } = {}) {
    const listed = files ? new Set(files) : null;
    const auth = token ? { Authorization: `Bearer ${token}` } : {};
    const refused = (status, what) => fail(status, what, Boolean(token));
    const memo = new Map();          // small files already read: path → promise
    const signed = new Map();        // path → the CDN URL its resolve redirected to
    const url = (path) => `${hub}/${id}/resolve/${encodeURIComponent(revision)}/${path}`;

    // Retries a network failure, a 5xx or a 429 with backoff. Anything else
    // comes back to the caller, which knows whether a 404 is an error.
    async function get(target, headers) {
        let last;
        for (let attempt = 0; attempt <= retries; attempt++) {
            try {
                const r = await fetcher(target, { headers });
                if (r.status < 500 && r.status !== 429) return r;
                last = fail(r.status, target.split('?')[0]);
                await r.body?.cancel?.().catch(() => {});
            } catch (e) {
                last = e;
            }
            if (attempt < retries) await new Promise((res) => setTimeout(res, 500 * 2 ** attempt));
        }
        throw last;
    }

    async function small(path) {
        if (listed && !listed.has(path)) return null;
        const r = await get(url(path), auth);
        if (r.status === 404) return null;
        if (!r.ok) throw refused(r.status, `${id}/${path}`);
        return r;
    }

    return {
        id, revision,

        // The commit this revision names, and whether the repo is open.
        async info() {
            const r = await get(`${hub}/api/models/${id}/revision/${encodeURIComponent(revision)}`, auth);
            if (!r.ok) throw refused(r.status, id);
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
        async range(path, from, to) {
            const headers = { Range: `bytes=${from}-${to}` };
            const want = to - from + 1;
            let last;
            for (let attempt = 0; attempt <= retries; attempt++) {
                const ac = new AbortController();
                const timer = setTimeout(() => ac.abort(), RANGE_MS);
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
                        const to = hop.headers?.get?.('location');
                        if (hop.status >= 300 && hop.status < 400 && to) {
                            await hop.body?.cancel?.().catch(() => {});
                            const cdnUrl = new URL(to, url(path)).href;
                            signed.set(path, cdnUrl);
                            r = await fetcher(cdnUrl, { headers, signal: ac.signal });
                        } else if (hop.type !== 'opaqueredirect') {
                            r = hop;                       // answered directly, or refused
                        }
                        if (r && !r.ok) {
                            const err = refused(r.status, `${id}/${path}`);
                            if (err.permanent) throw err;
                            last = err;
                            continue;
                        }
                    }
                    if (!r) {
                        r = await fetcher(url(path), { headers: { ...headers, ...auth }, signal: ac.signal });
                        if (!r.ok) {
                            const err = refused(r.status, `${id}/${path}`);
                            if (err.permanent) throw err;
                            last = err;
                            continue;
                        }
                        if (r.url && r.url !== url(path)) signed.set(path, r.url);
                    }
                    const buf = new Uint8Array(await r.arrayBuffer());
                    // A 200 means Range was ignored and this is the whole file.
                    const got = r.status === 206 ? buf : buf.subarray(from, to + 1);
                    // The last range of a file may be shorter than asked for.
                    if (got.byteLength === want || r.status === 206) return got;
                    last = new Error(`${id}/${path}: ${got.byteLength} of ${want} bytes`);
                } catch (e) {
                    if (e.permanent) throw e;
                    last = ac.signal.aborted ? new Error(`${id}/${path}: no answer in ${RANGE_MS} ms`) : e;
                } finally {
                    clearTimeout(timer);
                }
                if (attempt < retries) await new Promise((res) => setTimeout(res, 500 * 2 ** attempt));
            }
            throw last;
        },
    };
}

// --- re-uploads: a copy of a model, and where its original is ---

const WEIGHTS = /^model[\w.-]*\.safetensors$/;

// A repo's base models by relation, from its base_model: tags. A quantized or
// re-formatted copy says `quantized`; a fine-tune says `finetune`.
export function baseModels(tags) {
    const out = [];
    for (const t of tags ?? []) {
        const m = /^base_model:(?:([a-z]+):)?(.+\/.+)$/.exec(t);
        if (m) out.push({ relation: m[1] ?? 'plain', id: m[2] });
    }
    return out;
}

// Where a re-upload's name says the original is, when its tags do not:
// "<org>/<name>-GGUF" is usually a copy of "<org>/<name>".
export const strippedName = (id) => {
    const bare = id.replace(/[-_.](GGUF|gguf|AWQ|awq|GPTQ|MLX|mlx|FP8|fp8|[48]bit|bnb-4bit|NVFP4|Q\d\w*|\d-bit|quantized)[\w.-]*$/, '');
    return bare !== id ? bare : null;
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
    const quant = [config, config?.text_config].some((c) => c && (c.quantization_config || c.quantization));
    const why = !files.some((f) => WEIGHTS.test(f))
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
// the chat template is, and the id of the token that ends a turn.
export async function tokenizerFacts(repo) {
    const tokCfg = await repo.json('tokenizer_config.json') ?? {};
    let template = await repo.text('chat_template.jinja') ?? tokCfg.chat_template ?? null;
    // Several named templates: the default one is the chat template.
    if (Array.isArray(template)) {
        template = (template.find((t) => t.name === 'default') ?? template[0])?.template ?? null;
    }
    const fmt = chatFormat(template);
    const tokenizer = await repo.json('tokenizer.json');
    const problems = [];
    let eosTokenId = null;
    if (!tokenizer) {
        problems.push('no tokenizer.json: a slow or SentencePiece tokenizer, which the client cannot run');
    } else {
        const kind = tokenizer.model?.type;
        const pre = tokenizer.pre_tokenizer?.type;
        if (kind !== 'BPE' || (pre !== 'ByteLevel' && pre !== 'Sequence')) {
            problems.push(`tokenizer is ${kind ?? 'unknown'} with a ${pre ?? 'missing'} pre-tokenizer; ` +
                `the client implements byte-level BPE only`);
        }
        const eos = typeof tokCfg.eos_token === 'string' ? tokCfg.eos_token : tokCfg.eos_token?.content;
        if (eos != null) {
            eosTokenId = (tokenizer.added_tokens ?? []).find((t) => t.content === eos)?.id
                ?? tokenizer.model?.vocab?.[eos] ?? null;
        }
    }
    return { chatFormat: fmt, eosTokenId, template: Boolean(template), templateText: template, problems };
}
