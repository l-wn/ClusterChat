// A HuggingFace repository opened as a ClusterChat checkpoint: the manifest
// the converter would have written, and each of its files produced on demand
// from byte ranges of the repo's safetensors shards.
//
// Opening costs the config, the tokenizer files and one small read per shard.
// No weights move until a file is asked for, and then only the tensors that
// file is made of.

import { Shards } from './safetensors.js';
import { describe, reasons, textConfig, PLE_HASH } from './ingest.js';
import { fileBytes } from './convert.js';
import { tokenizerFacts, parseModelRef, httpRepo, reupload, modelRef, hasSafetensors } from './repo.js';
import { checkConfig } from './config.js';
import { headline, notChat, familyOf } from './verdict.js';

// Bumped whenever a converted file's bytes would change for the same
// checkpoint and dtype, so cached copies from an older converter are ignored.
export const CONVERT_VERSION = 1;

// Bytes handed on per read from a cached file.
const CACHE_CHUNK = 16 * 1024 * 1024;

// The cache openModel uses when none is passed: the CLI sets a directory, a
// page may set OPFS. None by default.
let defaultCache = null;
export function setCache(cache) { defaultCache = cache; }

// `repo` is a transport (repo.js httpRepo, or a directory reader). Returns
// { errors } when the model cannot run, else the opened model.
//
// `tokenizer: false` accepts a repo whose tokenizer the client cannot run (or
// that has none): the weights still convert, which is all a test fixture or
// an offline conversion needs.
//
// `cache` keeps converted files: { open(key, name, size) → { read(from, to) }
// or null, create(key, name) → { write(chunk), close(), abort() } }. A file
// is cached only complete, under a key naming the repo, commit, dtype and
// converter version, so a copy can never be stale.
export async function openModel(repo, { dtype = 'q8', model = repo.id, tokenizer = true,
                                        cache = defaultCache, shards = null } = {}) {
    const cacheKey = `${repo.id}@${repo.revision}:${dtype}:c${CONVERT_VERSION}`;
    let config;
    try {
        config = await repo.json('config.json');
    } catch (e) {
        if (e.status !== 401 && e.status !== 403) throw e;
        return { errors: ['the repository is gated or private; reading it needs a HuggingFace access token'] };
    }
    if (!config) return { errors: ['no config.json: not a transformers model repository'] };
    try {
        shards ??= await Shards.open(repo);
    } catch (e) {
        if (e.status !== 404) throw e;
        return { errors: ['no safetensors weights (model.safetensors or model.safetensors.index.json): ' +
            'only safetensors checkpoints can be read by range'] };
    }
    const tok = await tokenizerFacts(repo);
    const table = shards.table();
    const checked = reasons(config, table, dtype);
    const earlyErrors = [...checked.errors, ...(tokenizer ? tok.problems : [])];
    if (earlyErrors.length) return { errors: earlyErrors };
    // A qwen4_exp checkpoint's PLE hash parameters are integer buffers that
    // go into the manifest: a few hundred bytes, read here only after config
    // and tensor checks pass. The multipliers are 64-bit bigints past 2^53, so
    // the manifest carries them as decimal strings.
    let buffers = null;
    const pleLayer = textConfig(config).ple_layer_ids?.[0];
    if (Number.isInteger(pleLayer) && pleLayer >= 1) {
        const p = `model.layers.${pleLayer - 1}.ple.ple_embedding`;
        if (PLE_HASH.every((n) => shards.has(`${p}.${n}`))) {
            const [mult, offsets, sizes] = await Promise.all(PLE_HASH.map((n) => shards.ints(`${p}.${n}`)));
            buffers = { layer_multipliers: mult.map(String), ngram_heads_offsets: offsets.map(Number),
                        ngram_heads_vocab_sizes: sizes.map(Number) };
        }
    }
    const where = (key) => { const t = shards.info(key); return { path: t.path, at: t.at, bytes: t.bytes }; };
    const out = describe(config, table, { model, dtype, tok, buffers, where });
    const errors = [...out.errors, ...(tokenizer ? tok.problems : [])];
    if (errors.length) return { errors };
    const { manifest, files, warnings } = out;
    return {
        errors: [], warnings, manifest, files, shards, dtype, repo, cacheKey,
        chatTemplate: tok.templateText ?? null,
        tokenizerPath: tok.tokenizerPath ?? 'tokenizer.json',
        // A file's bytes as an async iterator of chunks, or in one buffer.
        // `range` is { from, to } in bytes of the file, to exclusive.
        stream,
        async buffer(name, onBytes, range = {}) {
            const file = need(files, name);
            const from = range.from ?? 0, to = range.to ?? file.size;
            const out = new Uint8Array(to - from);
            let at = 0;
            const streamOpts = range.keep !== undefined ? { from, to, keep: range.keep } : { from, to };
            for await (const chunk of stream(name, streamOpts)) {
                out.set(chunk, at);
                at += chunk.byteLength;
                onBytes?.(at, out.byteLength);
            }
            if (at !== out.byteLength) throw new Error(`${name}: converted ${at} bytes, expected ${out.byteLength}`);
            return out.buffer;
        },
    };

    // A file's bytes: from the cache when a converted copy is there, else
    // converted from the repo, and kept when the whole file was asked for.
    async function* stream(name, range = {}) {
        const file = need(files, name);
        const from = range.from ?? 0, to = range.to ?? file.size;
        let held = null;
        if (cache) {
            try { held = await cache.open(cacheKey, name, file.size); }
            catch { held = null; }
        }
        if (held) {
            try {
                for (let at = from; at < to; at += CACHE_CHUNK) {
                    yield await held.read(at, Math.min(to, at + CACHE_CHUNK));
                }
            } finally {
                await held.close?.();
            }
            return;
        }
        // `keep: false`: the caller stores the bytes itself (the OPFS expert
        // store), and a second copy would double the disk an offloading
        // peer needs (two 612 MiB files per Qwen3-30B block).
        if (!cache || from !== 0 || to !== file.size || range.keep === false) {
            yield* fileBytes(shards, file, dtype, { from, to });
            return;
        }
        // Cache persistence is best-effort: OPFS failures (incognito
        // SecurityError, Safari lacking createWritable, QuotaExceededError)
        // must fall back cleanly to uncached streaming, never abort loading.
        let w = null;
        try {
            w = await cache.create(cacheKey, name, file.size);
        } catch {
            w = null;
        }
        if (!w) {
            yield* fileBytes(shards, file, dtype, { from, to });
            return;
        }
        let done = false;
        let caching = true;
        try {
            for await (const chunk of fileBytes(shards, file, dtype)) {
                if (caching) {
                    try {
                        await w.write(chunk);
                    } catch {
                        caching = false;
                        await w.abort().catch(() => {});
                    }
                }
                yield chunk;
            }
            if (caching) {
                try {
                    await w.close();
                    done = true;
                } catch {
                    caching = false;
                    await w.abort().catch(() => {});
                }
            }
        } finally {
            // An error, or a consumer that stopped early: no partial copy.
            if (caching && !done) await w.abort().catch(() => {});
        }
    }
}

function need(files, name) {
    const file = Object.hasOwn(files, name) ? files[name] : null;
    if (!file) throw new Error(`${name}: not a file of this checkpoint`);
    return file;
}

// Where a reference really leads. A GGUF-only repo, a re-quantized upload or
// an MLX export is a copy of a model this converter can read somewhere else:
// its tags (or failing those its name) say where, and that original is what
// gets loaded. Returns the repo to open, pinned to a commit, and `redirect`
// ({ from, to, why }) when the reference was a copy.
//
// At most three hops, so a chain of copies ends. A copy with no original, or
// whose original cannot be read, is refused with that reason.
const HOPS = 3;
export async function resolveModel(ref, { fetch: fetcher, token, signal } = {}) {
    const parsed = parseModelRef(ref);
    const dtype = parsed.dtype ?? 'q8';
    const open = (id, revision) => httpRepo(id, { revision, fetch: fetcher, token, signal });
    let id = parsed.id, revision = parsed.revision ?? 'main', redirect = null, prefetched = null;
    for (let hop = 0; ; hop++) {
        const info = prefetched ?? await open(id, revision).info();
        prefetched = null;
        const repo = httpRepo(id, { revision: info.sha, fetch: fetcher, token, signal, files: info.files });
        const hasWeights = hasSafetensors(info.files);
        const config = hasWeights && info.files.includes('config.json') ? await repo.json('config.json') : null;
        const copy = reupload({ id, files: info.files, tags: info.tags, library: info.library, config });
        if (!copy) return { id, repo, dtype, redirect, info };
        // A copy that leads nowhere is refused with everything else its
        // config says too: "already quantized" alone hid that DeepSeek V4.1
        // and Inkling 2 are new architectures. The quantization line itself
        // is the copy's own reason, said once.
        const refuse = (why) => {
            const err = new Error(`${id} cannot be loaded: ${copy.why}, and ${why}`);
            err.permanent = true;
            const more = config ? checkConfig(config).filter((r) => !r.startsWith('quantization_config')) : [];
            err.reasons = [err.message, ...more];
            Object.assign(err, { config, info,
                verdict: headline({ id, config, copy, reasons: err.reasons, files: info.files }) });
            return err;
        };
        if (hop >= HOPS) throw refuse(`following its originals did not reach a readable model in ${HOPS} steps`);
        let next = null, nextInfo = null, closed = null;
        for (const c of copy.candidates) {
            try {
                nextInfo = await open(c.id, 'main').info();
                next = c;
                break;
            } catch (e) {
                if (!e.permanent) throw e;                // the network, not an answer
                // A gated original named by a tag exists; a guessed name may not.
                if ((e.status === 401 || e.status === 403) && c.by !== 'its name') closed ??= { c, e };
            }
        }
        if (!next) {
            throw refuse(closed ? `its original ${closed.c.id} could not be read (${closed.e.message})`
                : copy.candidates.length ? `the original it points to (${copy.candidates.map((c) => c.id).join(', ')}) does not exist`
                : 'it names no original');
        }
        redirect = { from: redirect?.from ?? parsed.id, to: next.id,
                     why: `${id}: ${copy.why}; loading the original named by ${next.by}` };
        id = next.id;
        revision = 'main';
        prefetched = nextInfo;
    }
}

// Whether a repo looks runnable from its listing and config alone: safetensors
// weights, not a copy, a chat model of a family these kernels run, and no
// config reason against it. Two requests, no shard headers: cheap enough to
// vet a suggestion (create.js). The full check (hfModel) still decides when
// the person picks it.
export async function quickCheck(id, { fetch: fetcher, token } = {}) {
    try {
        const info = await httpRepo(id, { fetch: fetcher, token }).info();
        if (info.gated || info.private) return { ok: false, info };
        if (!hasSafetensors(info.files) || !info.files.includes('config.json'))
            return { ok: false, info };
        const config = await httpRepo(id, { revision: info.sha, fetch: fetcher, token, files: info.files }).json('config.json');
        const type = config?.text_config?.model_type ?? config?.model_type;
        const ok = Boolean(config) && !reupload({ id, files: info.files, tags: info.tags, library: info.library, config })
            && !notChat({ config, files: info.files }) && familyOf(type) != null && checkConfig(config).length === 0;
        return { ok, info, config };
    } catch {
        return { ok: false };
    }
}

// The opened model behind an hf: weights reference, one per reference for the
// life of the page. A reference without a revision is pinned to the commit
// `main` names when it is first opened, so every file read afterwards is from
// one consistent checkpoint. Rejects with every reason when the model cannot
// run.
const opened = new Map();

export function hfModel(ref, opts = {}) {
    const open = () => (async () => {
        const { id, repo, dtype, redirect, info } = await resolveModel(ref, opts);
        const model = await openModel(repo, { dtype, model: id });
        // The reference every peer of a mesh should be handed: the
        // original, at the commit that was opened.
        Object.assign(model, { redirect, ref: modelRef(id, repo.revision, dtype) });
        if (model.errors.length) {
            const err = new Error(`${id} cannot run on these kernels: ${model.errors.join('; ')}`);
            err.reasons = model.errors;
            err.permanent = true;
            // openModel read the config already (repo.json memoizes).
            const config = await repo.json('config.json').catch(() => null);
            Object.assign(err, { config, info,
                verdict: headline({ id, config, reasons: model.errors, files: info.files,
                                    gated: false }) });
            throw err;
        }
        return model;
    })();
    if (opts.cache === false || opts.token !== undefined || opts.fetch !== undefined || opts.signal !== undefined) {
        return open();
    }
    if (!opened.has(ref)) {
        const p = open();
        // A failure is not remembered: it may have been the network.
        p.catch(() => { if (opened.get(ref) === p) opened.delete(ref); });
        opened.set(ref, p);
    }
    return opened.get(ref);
}

// An opened checkpoint as a Source (web/model/sources.js): the one shape the
// loader, the tokenizer and the signaling server use, whatever transport the
// checkpoint came over. Throws with `reasons` when the model cannot run.
export function asSource(model, { ref, name, notice = null }) {
    if (model.errors.length) {
        const err = new Error(`${name} cannot run on these kernels: ${model.errors.join('; ')}`);
        err.reasons = model.errors;
        err.permanent = true;
        throw err;
    }
    return {
        ref, notice, warnings: model.warnings,
        manifest: async () => model.manifest,
        file: (file, range) => model.stream(file, range),
        buffer: (file, onBytes, range) => model.buffer(file, onBytes, range),
        tokenizer: () => model.repo.json(model.tokenizerPath ?? 'tokenizer.json'),
        chat: async () => model.chatTemplate,
        model,
    };
}

// The hf: provider. A reference is pinned when it names a commit hash.
export const hfProvider = {
    pinned: (ref) => /^[0-9a-f]{40}$/.test(parseModelRef(ref).revision ?? ''),
    name: (ref) => parseModelRef(ref).id,
    async open(ref, opts) {
        const model = await hfModel(ref, opts);
        return asSource(model, { ref: model.ref, name: model.manifest.model, notice: model.redirect?.why ?? null });
    },
};
