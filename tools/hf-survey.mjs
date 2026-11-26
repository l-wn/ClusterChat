// A survey of the text models people actually use on HuggingFace: what
// settings their configs carry, which families they belong to, and what stops
// each one from running here today. It reads configs, safetensors headers and
// tokenizer files; it never downloads weights.
//
//   node tools/hf-survey.mjs list      the sample: top by downloads, likes, trending
//   node tools/hf-survey.mjs extend    sizes, and the base models re-uploads point to (optional)
//   node tools/hf-survey.mjs fetch     configs, tensor names, tokenizers, repo code
//   .venv/bin/python tools/hf_family_defaults.py <dir>     what transformers itself says
//   node tools/hf-survey.mjs report    the censuses and the verdict funnel
//
//   --dir survey/hf-2026-11-25         where (default: survey/hf-<today>)
//
// Every stage is resumable: a file already on disk is not fetched again, and
// each repo is pinned to the commit the listing reported. Requests are
// anonymous unless HF_TOKEN is set, a few per second, backing off when asked.
//
// The verdict for a repo comes from the real checks (web/hf/), so the report
// measures the code that ships, not a copy of its rules.

import fs from 'node:fs';
import path from 'node:path';
import { HUB, httpRepo, baseModels as hubBaseModels, strippedName } from '../web/hf/repo.js';
import { readHeader, Shards, normalize } from '../web/hf/safetensors.js';
import { reasons, chatFormat, textConfig } from '../web/hf/ingest.js';
import { classify, VERIFIED_TYPES, FAMILY_DEFAULTS } from '../web/hf/config.js';
import { readPreTokenizer } from '../web/model/tokenizer.js';

const args = process.argv.slice(2);
const stage = args[0];
const opt = (name, def) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : def; };
const DIR = opt('dir', `survey/hf-${new Date().toISOString().slice(0, 10)}`);
const RAW = path.join(DIR, 'raw');
const TOKEN = process.env.HF_TOKEN ?? null;
const AUTH = TOKEN ? { Authorization: `Bearer ${TOKEN}` } : {};

const readJson = (file, def = null) => {
    try { return JSON.parse(fs.readFileSync(file, 'utf8')); } catch { return def; }
};
const writeJson = (file, value) => {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, JSON.stringify(value));
};
const dirOf = (id) => path.join(RAW, id.replace('/', '__'));

// --- polite HTTP: a few requests a second, and back off when told to ---

const GAP_MS = 120;
let nextSlot = 0;
let requests = 0;
async function politeFetch(url, init = {}) {
    for (let attempt = 0; ; attempt++) {
        const wait = Math.max(0, nextSlot - Date.now());
        nextSlot = Math.max(Date.now(), nextSlot) + GAP_MS;
        if (wait) await new Promise((r) => setTimeout(r, wait));
        requests++;
        let r;
        try {
            r = await fetch(url, { ...init, headers: { 'User-Agent': 'hf-survey', ...init.headers } });
        } catch (e) {
            if (attempt >= 4) throw e;
            await new Promise((res) => setTimeout(res, 1000 * 2 ** attempt));
            continue;
        }
        if (r.status !== 429 && r.status < 500) return r;
        if (attempt >= 5) return r;
        await r.body?.cancel?.().catch(() => {});
        const after = Number(r.headers.get('retry-after')) || 5 * 2 ** attempt;
        console.log(`  ${r.status} from the hub, waiting ${after}s`);
        nextSlot = Date.now() + after * 1000;
    }
}

async function pool(items, n, fn) {
    let next = 0, done = 0;
    await Promise.all(Array.from({ length: n }, async () => {
        for (;;) {
            const i = next++;
            if (i >= items.length) return;
            try { await fn(items[i], i); } catch (e) { console.log(`  ${items[i].id ?? items[i]}: ${e.message}`); }
            if (++done % 100 === 0) console.log(`  ${done}/${items.length} (${requests} requests)`);
        }
    }));
}

// --- list ---

async function list() {
    const byId = new Map();
    const take = async (sort, want) => {
        let url = `${HUB}/api/models?pipeline_tag=text-generation&sort=${sort}&direction=-1`
            + `&limit=${Math.min(want, 500)}&full=true&config=true`;
        let got = 0;
        while (url && got < want) {
            const r = await politeFetch(url, { headers: AUTH });
            if (!r.ok) throw new Error(`listing by ${sort}: ${r.status}`);
            for (const m of await r.json()) {
                if (got++ >= want) break;
                const rec = byId.get(m.id) ?? {
                    id: m.id, sha: m.sha, downloads: m.downloads ?? 0, likes: m.likes ?? 0,
                    gated: m.gated || false, library: m.library_name ?? null, tags: m.tags ?? [],
                    files: (m.siblings ?? []).map((s) => s.rfilename),
                    modelType: m.config?.model_type ?? null, architectures: m.config?.architectures ?? null,
                    chatTemplate: m.config?.tokenizer_config?.chat_template ?? null,
                    created: m.createdAt, from: [] };
                rec.from.push(sort);
                byId.set(m.id, rec);
            }
            url = /<([^>]+)>;\s*rel="next"/.exec(r.headers.get('link') ?? '')?.[1] ?? null;
        }
        console.log(`  ${sort}: ${got}`);
    };
    await take('downloads', Number(opt('downloads', 1000)));
    await take('likes', Number(opt('likes', 300)));
    await take('trendingScore', Number(opt('trending', 100)));
    const sample = [...byId.values()].sort((a, b) => b.downloads - a.downloads);
    writeJson(path.join(DIR, 'sample.json'), sample);
    console.log(`${sample.length} repos in ${DIR}/sample.json`);
}

// --- fetch ---

const isWeights = (f) => /^model[\w.-]*\.safetensors$/.test(f);
const isCode = (f) => /^(configuration|modeling)[\w.-]*\.py$/.test(f);
const clip = (v) => JSON.parse(JSON.stringify(v ?? null, (k, x) =>
    typeof x === 'string' && x.length > 300 ? `${x.slice(0, 300)}...` : x));

const tokenizers = new Map();          // content hash → promise of its facts file
async function tokenizerOf(rec, dir) {
    const out = path.join(dir, 'tokenizer.json');
    if (fs.existsSync(out)) return;
    const url = `${HUB}/${rec.id}/resolve/${rec.sha}/tokenizer.json`;
    const head = await politeFetch(url, { method: 'HEAD', redirect: 'manual', headers: AUTH });
    if (head.status >= 400) { writeJson(out, { error: head.status }); return; }
    const etag = (head.headers.get('x-linked-etag') ?? head.headers.get('etag') ?? '').replace(/[^\w]/g, '');
    if (!etag) { writeJson(out, { error: 'no etag' }); return; }
    const facts = path.join(RAW, '_tokenizers', `${etag}.json`);
    if (!fs.existsSync(facts) && !tokenizers.has(etag)) {
        tokenizers.set(etag, (async () => {
            const r = await politeFetch(url, { headers: AUTH });
            if (!r.ok) { writeJson(facts, { error: r.status }); return; }
            let tk;
            try { tk = await r.json(); } catch (e) { writeJson(facts, { error: `not JSON: ${e.message}` }); return; }
            let pre = 'ok';
            try { readPreTokenizer(tk.pre_tokenizer); } catch (e) { pre = e.message.slice(0, 400); }
            writeJson(facts, {
                model: tk.model?.type ?? null,
                vocab: tk.model?.vocab ? (Array.isArray(tk.model.vocab) ? tk.model.vocab.length : Object.keys(tk.model.vocab).length) : 0,
                merges: tk.model?.merges?.length ?? 0, added: tk.added_tokens?.length ?? 0,
                pre_tokenizer: clip(tk.pre_tokenizer), normalizer: clip(tk.normalizer),
                decoder: tk.decoder?.type ?? null, post_processor: tk.post_processor?.type ?? null,
                preTokenizerVerdict: pre });
        })());
    }
    await tokenizers.get(etag);
    writeJson(out, { etag });
}

async function fetchRepo(rec) {
    const dir = dirOf(rec.id);
    writeJson(path.join(dir, 'meta.json'), rec);
    const resolve = (f) => `${HUB}/${rec.id}/resolve/${rec.sha}/${f}`;
    const status = readJson(path.join(dir, 'status.json'), {});
    const note = (k, v) => { status[k] = v; writeJson(path.join(dir, 'status.json'), status); };

    if (rec.files.includes('config.json') && !fs.existsSync(path.join(dir, 'config.json')) && !status.config) {
        const r = await politeFetch(resolve('config.json'), { headers: AUTH });
        if (r.status === 401 || r.status === 403) note('config', 'gated');
        else if (!r.ok) note('config', `http ${r.status}`);
        else {
            const text = await r.text();
            try { JSON.parse(text); fs.writeFileSync(path.join(dir, 'config.json'), text); }
            catch { note('config', 'not JSON'); }
        }
    }
    if (status.config === 'gated') return;        // nothing else is readable either

    const tensors = path.join(dir, 'tensors.json');
    if (!fs.existsSync(tensors) && rec.files.some(isWeights)) {
        const repo = httpRepo(rec.id, { revision: rec.sha, fetch: politeFetch, token: TOKEN, files: rec.files });
        if (rec.files.includes('model.safetensors.index.json')) {
            const index = await repo.json('model.safetensors.index.json');
            const map = index?.weight_map ?? {};
            writeJson(tensors, { source: 'index', shards: [...new Set(Object.values(map))].sort(), names: Object.keys(map) });
        } else if (rec.files.includes('model.safetensors')) {
            const header = await readHeader(repo, 'model.safetensors');
            writeJson(tensors, { source: 'header', shards: ['model.safetensors'],
                tensors: [...header].map(([name, t]) => [name, t.dtype, t.shape]) });
        } else {
            writeJson(tensors, { source: 'none', other: rec.files.filter(isWeights) });
        }
    }
    if (rec.files.includes('tokenizer.json')) await tokenizerOf(rec, dir);
    for (const f of rec.files.filter(isCode)) {
        const out = path.join(dir, 'code', f);
        if (fs.existsSync(out)) continue;
        const r = await politeFetch(resolve(f), { headers: AUTH });
        if (r.ok) { fs.mkdirSync(path.dirname(out), { recursive: true }); fs.writeFileSync(out, await r.text()); }
    }
}

// One repo per family gets every shard header read, for shapes and dtypes.
async function fetchRepresentatives(sample) {
    const best = new Map();
    for (const rec of sample) {
        const dir = dirOf(rec.id);
        const t = readJson(path.join(dir, 'tensors.json'));
        const cfg = readJson(path.join(dir, 'config.json'));
        if (!t || t.source === 'none' || !cfg || t.shards.length > 60) continue;
        // A re-quantized upload has other tensors than the family's own.
        if ([cfg, textConfig(cfg)].some((c) => c.quantization_config || c.quantization)) continue;
        const type = textConfig(cfg).model_type ?? '?';
        if (!best.has(type)) best.set(type, rec);       // the sample is sorted by downloads
    }
    await pool([...best.values()], 3, async (rec) => {
        const out = path.join(dirOf(rec.id), 'headers.json');
        if (fs.existsSync(out)) return;
        const repo = httpRepo(rec.id, { revision: rec.sha, fetch: politeFetch, token: TOKEN, files: rec.files });
        const shards = await Shards.open(repo);
        writeJson(out, { tensors: [...shards.tensors].map(([name, t]) => [name, t.dtype, t.shape]) });
    });
    writeJson(path.join(DIR, 'representatives.json'), Object.fromEntries([...best].map(([k, r]) => [k, r.id])));
    console.log(`  shard headers for ${best.size} families`);
}

async function fetchAll() {
    const sample = readJson(path.join(DIR, 'sample.json'));
    if (!sample) throw new Error(`no ${DIR}/sample.json; run the list stage first`);
    await pool([...sample, ...readJson(path.join(DIR, 'extra.json'), [])], 5, fetchRepo);
    await fetchRepresentatives(sample);
    console.log(`${requests} requests`);
}

// --- extend: sizes, and the base models that re-uploads point to ---

export const baseModels = (rec) => hubBaseModels(rec.tags);
export { strippedName };

function record(m, from) {
    return { id: m.id, sha: m.sha, downloads: m.downloads ?? 0, likes: m.likes ?? 0,
             gated: m.gated || false, library: m.library_name ?? null, tags: m.tags ?? [],
             files: (m.siblings ?? []).map((x) => x.rfilename),
             modelType: m.config?.model_type ?? null, architectures: m.config?.architectures ?? null,
             chatTemplate: m.config?.tokenizer_config?.chat_template ?? null, created: m.createdAt, from };
}

// One model-info request: parameter counts, and the record itself.
async function infoOf(id) {
    const file = path.join(dirOf(id), 'info.json');
    const have = readJson(file);
    if (have) return have;
    const r = await politeFetch(`${HUB}/api/models/${id}`, { headers: AUTH });
    const out = r.ok ? await r.json() : { missing: r.status };
    const kept = out.missing ? out : { record: record(out, ['base']),
        params: out.safetensors?.total ?? null, dtypes: out.safetensors?.parameters ?? null,
        gguf: out.gguf ? { params: out.gguf.total, architecture: out.gguf.architecture, bytes: out.gguf.totalFileSize } : null,
        storage: out.usedStorage ?? null };
    writeJson(file, kept);
    return kept;
}

async function extend() {
    const sample = readJson(path.join(DIR, 'sample.json'));
    if (!sample) throw new Error(`no ${DIR}/sample.json; run the list stage first`);
    await pool(sample, 5, (rec) => infoOf(rec.id));
    const known = new Set(sample.map((r) => r.id));
    const wanted = new Set();
    for (const rec of sample) {
        for (const b of baseModels(rec)) if (!known.has(b.id)) wanted.add(b.id);
        const guess = strippedName(rec.id);
        if (guess && !known.has(guess) && !rec.files.some(isWeights)) wanted.add(guess);
    }
    const extra = [];
    await pool([...wanted], 5, async (id) => {
        const info = await infoOf(id);
        if (!info.missing && info.record?.sha) extra.push(info.record);
    });
    writeJson(path.join(DIR, 'extra.json'), extra);
    console.log(`${extra.length} of ${wanted.size} named base models exist; ${requests} requests. Now run fetch.`);
}

// --- report ---

const csv = (rows) => rows.map((r) => r.map((v) => {
    const s = v == null ? '' : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}).join(',')).join('\n') + '\n';
const top = (counts, n = 3) => [...counts].sort((a, b) => b[1] - a[1]).slice(0, n);
const bump = (map, key, by = 1) => map.set(key, (map.get(key) ?? 0) + by);
const pct = (x, of) => `${(100 * x / (of || 1)).toFixed(1)}%`;

// A tensor name with its indices folded, so every layer of a kind is one line.
const fold = (name) => name.replace(/\.(\d+)(?=\.|$)/g, '.N');

// A reason reduced to its kind, so the same cause in a thousand repos is one row.
function reasonKind(e) {
    let m;
    if ((m = /^config sets (\S+) /.exec(e))) return `unknown setting: ${m[1]}`;
    if ((m = /^config leaves out (\S+);/.exec(e))) return `unstated default: ${m[1]}`;
    if ((m = /carries tensors the forward pass\s+ignores: (.*?)\. Converting/s.exec(e))) {
        return `extra tensors: ${[...new Set(m[1].split(', ').map(fold))].slice(0, 4).join(', ')}`;
    }
    if ((m = /is missing (.*)$/s.exec(e))) return `missing tensors: ${[...new Set(m[1].split(', ').map(fold))].slice(0, 4).join(', ')}`;
    if ((m = /^checkpoint carries tensors this converter doesn't recognize: (.*)$/s.exec(e))) {
        return `unrecognized tensors: ${[...new Set(m[1].split(', ').map(fold))].slice(0, 3).join(', ')}`;
    }
    return e.replace(/\d+(\.\d+)?/g, 'N').split(/[:;(]/)[0].slice(0, 80).trim();
}

export function judge(rec) {
    const dir = dirOf(rec.id);
    const status = readJson(path.join(dir, 'status.json'), {});
    const config = readJson(path.join(dir, 'config.json'));
    const tensors = readJson(path.join(dir, 'tensors.json'));
    const headers = readJson(path.join(dir, 'headers.json'));
    const tokRef = readJson(path.join(dir, 'tokenizer.json'));
    const tok = tokRef?.etag ? readJson(path.join(RAW, '_tokenizers', `${tokRef.etag}.json`)) : null;
    const out = { id: rec.id, downloads: rec.downloads, type: (config ? textConfig(config).model_type : rec.modelType) ?? '?',
                  config, tok, headers, tensors, reasons: { tokenizer: [], config: [], weights: [] } };
    out.chat = chatFormat(typeof rec.chatTemplate === 'string' ? rec.chatTemplate
        : Array.isArray(rec.chatTemplate) ? rec.chatTemplate[0]?.template : null) ?? (rec.chatTemplate ? 'other' : 'none');
    out.ownCode = rec.files.some(isCode) || Boolean(config?.auto_map);

    if (!rec.files.some(isWeights)) {
        out.bucket = 'no safetensors';
        out.detail = rec.files.some((f) => f.endsWith('.gguf')) ? 'GGUF only'
            : rec.files.some((f) => /pytorch_model.*\.bin$/.test(f)) ? 'PyTorch .bin only'
            : rec.files.some((f) => /adapter_model/.test(f)) ? 'an adapter, not a model'
            : rec.files.some((f) => f.endsWith('.onnx')) ? 'ONNX only' : 'other format';
        return out;
    }
    if (status.config === 'gated') { out.bucket = 'gated'; return out; }
    if (!config) { out.bucket = 'no config'; out.detail = status.config ?? 'no config.json'; return out; }

    if (!tok) out.reasons.tokenizer.push(rec.files.some((f) => /tokenizer\.model|spiece|sentencepiece/.test(f))
        ? 'SentencePiece tokenizer (no tokenizer.json)' : 'no tokenizer.json');
    else if (tok.error) out.reasons.tokenizer.push(`tokenizer.json unreadable (${tok.error})`);
    else if (tok.model !== 'BPE') out.reasons.tokenizer.push(`tokenizer model is ${tok.model}, not BPE`);
    else if (tok.preTokenizerVerdict !== 'ok') {
        const kinds = tok.pre_tokenizer?.type === 'Sequence'
            ? tok.pre_tokenizer.pretokenizers.map((p) => p.type).join('+') : tok.pre_tokenizer?.type;
        out.reasons.tokenizer.push(`pre-tokenizer ${kinds ?? 'missing'} is not one the client runs`);
    }

    const table = headers?.tensors ?? tensors?.tensors;
    const keys = new Map(table ? table.map(([n, dtype, shape]) => [normalize(n), { dtype, shape }])
        : (tensors?.names ?? []).map((n) => [normalize(n), { dtype: 'BF16', shape: null }]));
    try {
        const r = reasons(config, keys, 'q8');
        out.reasons.config = r.parts.config;
        out.reasons.weights = keys.size ? r.parts.weights : ['tensor names unavailable (shards without an index)'];
    } catch (e) {
        out.reasons.config.push(`config could not be read as a decoder (${e.message.slice(0, 80)})`);
    }
    out.bucket = out.reasons.tokenizer.length ? 'tokenizer unsupported'
        : out.reasons.config.length ? 'config refused'
        : out.reasons.weights.length ? 'weights refused'
        : VERIFIED_TYPES.includes(out.type) ? 'passes, family verified' : 'passes, family unverified';
    return out;
}

const BUCKETS = ['no safetensors', 'gated', 'no config', 'tokenizer unsupported', 'config refused',
                 'weights refused', 'passes, family unverified', 'passes, family verified'];

function report() {
    const sample = readJson(path.join(DIR, 'sample.json'));
    if (!sample) throw new Error(`no ${DIR}/sample.json`);
    const library = readJson(path.join(DIR, 'library.json'), {});
    const all = sample.map(judge);
    const totalDl = all.reduce((a, r) => a + r.downloads, 0);
    const md = [`# HuggingFace survey, ${path.basename(DIR)}`, '',
        `${all.length} text-generation repos: the top by downloads, by likes and trending. ` +
        `Shares are of the sample's ${(totalDl / 1e6).toFixed(0)} M monthly downloads.`, ''];
    const table = (head, rows) => md.push(`| ${head.join(' | ')} |`, `|${head.map(() => '---').join('|')}|`,
        ...rows.map((r) => `| ${r.join(' | ')} |`), '');

    // --- the funnel ---
    md.push('## Where each repo stops', '');
    table(['Bucket', 'Repos', 'Share of repos', 'Share of downloads'], BUCKETS.map((b) => {
        const rs = all.filter((r) => r.bucket === b);
        return [b, rs.length, pct(rs.length, all.length), pct(rs.reduce((a, r) => a + r.downloads, 0), totalDl)];
    }));
    const detail = new Map();
    for (const r of all.filter((x) => x.bucket === 'no safetensors')) bump(detail, r.detail);
    md.push(`No safetensors: ${top(detail, 6).map(([k, n]) => `${k} ${n}`).join(', ')}.`, '');
    fs.writeFileSync(path.join(DIR, 'verdicts.csv'), csv([
        ['repo', 'downloads', 'model_type', 'bucket', 'detail', 'tokenizer', 'config', 'weights'],
        ...all.map((r) => [r.id, r.downloads, r.type, r.bucket, r.detail ?? '',
            r.reasons.tokenizer.join(' | '), r.reasons.config.map(reasonKind).join(' | '),
            r.reasons.weights.map(reasonKind).join(' | ')])]));

    // --- reasons, by reach ---
    // Among repos that have weights and a readable config: each kind of
    // reason, how many repos it touches, and how many it alone holds back.
    const judged = all.filter((r) => r.config && !['no safetensors', 'gated', 'no config'].includes(r.bucket));
    const kinds = new Map();
    for (const r of judged) {
        const mine = new Set([...r.reasons.tokenizer, ...r.reasons.config.map(reasonKind), ...r.reasons.weights.map(reasonKind)]);
        for (const k of mine) {
            const e = kinds.get(k) ?? { repos: 0, dl: 0, alone: 0, aloneDl: 0, types: new Map() };
            e.repos++; e.dl += r.downloads; bump(e.types, r.type);
            if (mine.size === 1) { e.alone++; e.aloneDl += r.downloads; }
            kinds.set(k, e);
        }
    }
    const ranked = [...kinds].sort((a, b) => b[1].dl - a[1].dl);

    // The same repos grouped by their whole set of reasons: a group with one
    // reason is what fixing that one thing would unlock.
    const combos = new Map();
    for (const r of judged) {
        const mine = [...new Set([...r.reasons.tokenizer, ...r.reasons.config.map(reasonKind),
                                  ...r.reasons.weights.map(reasonKind)])].sort();
        if (!mine.length) continue;
        const key = mine.length > 4 ? `${mine.length} reasons: another architecture (${r.type})` : mine.join(' + ');
        const e = combos.get(key) ?? { repos: 0, dl: 0, types: new Map(), n: mine.length };
        e.repos++; e.dl += r.downloads; bump(e.types, r.type);
        combos.set(key, e);
    }
    md.push('## Nearest misses', '', 'Repos grouped by everything that is against them, four reasons or fewer, by downloads.', '');
    table(['Everything against it', 'Repos', 'Downloads', 'Families'],
        [...combos].filter(([, e]) => e.n <= 4).sort((a, b) => b[1].dl - a[1].dl).slice(0, 35).map(([k, e]) => [
            k.replace(/\|/g, '/').slice(0, 200), e.repos, pct(e.dl, totalDl), top(e.types, 3).map(([t, n]) => `${t} ${n}`).join(', ')]));
    fs.writeFileSync(path.join(DIR, 'combinations.csv'), csv([['reasons', 'count', 'repos', 'downloads', 'families'],
        ...[...combos].sort((a, b) => b[1].dl - a[1].dl).map(([k, e]) => [k, e.n, e.repos, e.dl,
            top(e.types, 8).map(([t, n]) => `${t}:${n}`).join(' ')])]));

    // How the already-quantized re-uploads were quantized.
    const quant = new Map();
    for (const r of judged) {
        const cfg = textConfig(r.config);
        const q = cfg.quantization_config ?? r.config.quantization_config ?? cfg.quantization ?? r.config.quantization;
        if (q) bump(quant, q.quant_method ?? (q.bits ? `mlx ${q.bits}-bit` : q.format ?? 'unnamed'));
    }
    md.push(`Already-quantized re-uploads (${[...quant.values()].reduce((a, b) => a + b, 0)} repos): ` +
        top(quant, 10).map(([k, n]) => `${k} ${n}`).join(', ') + '.', '');
    md.push('## What holds models back', '',
        `Among the ${judged.length} repos with safetensors weights and a readable config. ` +
        `"Alone" counts repos where it is the only reason.`, '');
    table(['Reason', 'Repos', 'Downloads', 'Alone', 'Alone, downloads', 'Families'],
        ranked.slice(0, 40).map(([k, e]) => [k.replace(/\|/g, '/').slice(0, 110), e.repos, pct(e.dl, totalDl), e.alone,
            pct(e.aloneDl, totalDl), top(e.types, 3).map(([t]) => t).join(', ')]));
    fs.writeFileSync(path.join(DIR, 'reasons.csv'), csv([
        ['reason', 'repos', 'downloads', 'alone_repos', 'alone_downloads', 'families'],
        ...ranked.map(([k, e]) => [k, e.repos, e.dl, e.alone, e.aloneDl, top(e.types, 8).map(([t, n]) => `${t}:${n}`).join(' ')])]));

    // --- the settings census ---
    const settings = new Map();
    const see = (key, where, value, r) => {
        const id = `${where ? `${where}.` : ''}${key}`;
        const e = settings.get(id) ?? { key, where, repos: 0, dl: 0, types: new Map(), values: new Map(), read: 0, known: 0 };
        e.repos++; e.dl += r.downloads; bump(e.types, r.type);
        const shown = JSON.stringify(value);
        bump(e.values, shown.length > 40 ? `${shown.slice(0, 37)}...` : shown);
        const lib = library[r.type];
        if (lib) { e.known++; if (lib.attrs_read.includes(key)) e.read++; }
        settings.set(id, e);
    };
    for (const r of all.filter((x) => x.config)) {
        const composite = r.config.text_config && typeof r.config.text_config === 'object';
        if (composite) for (const [k, v] of Object.entries(r.config)) if (v !== null) see(k, 'composite', v, r);
        const cfg = textConfig(r.config);
        for (const [k, v] of Object.entries(cfg)) {
            if (v === null) continue;
            see(k, '', v, r);
            if ((k === 'rope_parameters' || k === 'rope_scaling') && typeof v === 'object') {
                for (const [rk, rv] of Object.entries(v)) if (rv !== null) see(rk, 'rope', rv, r);
            }
        }
    }
    const rows = [...settings.values()].map((e) => ({ ...e, cls: classify(e.key, e.where) }))
        .sort((a, b) => b.dl - a.dl);
    fs.writeFileSync(path.join(DIR, 'settings.csv'), csv([
        ['setting', 'class', 'repos', 'families', 'downloads', 'read_by_reference_code', 'top_values', 'family_list'],
        ...rows.map((e) => [`${e.where ? `${e.where}.` : ''}${e.key}`, e.cls, e.repos, e.types.size, e.dl,
            e.known ? `${e.read}/${e.known}` : '', top(e.values, 4).map(([v, n]) => `${v} x${n}`).join('  '),
            top(e.types, 8).map(([t, n]) => `${t}:${n}`).join(' ')])]));
    const byClass = new Map();
    for (const e of rows) bump(byClass, e.cls);
    md.push('## Settings', '', `${rows.length} distinct settings across ${all.filter((x) => x.config).length} configs: ` +
        ['read', 'must', 'inert', 'unknown'].map((c) => `${byClass.get(c) ?? 0} ${c}`).join(', ') + '.', '');
    // Repos of a verified family that carry the setting, and which families.
    const inVerified = (e) => [...e.types].filter(([t]) => VERIFIED_TYPES.includes(t));
    const verified = (e) => inVerified(e).length > 0;
    const count = (e) => inVerified(e).reduce((a, [, n]) => a + n, 0);
    md.push('### Unknown settings seen in a verified family', '');
    table(['Setting', 'Repos in verified families', 'Which', 'Code reads it', 'Values'],
        rows.filter((e) => e.cls === 'unknown' && verified(e)).sort((a, b) => count(b) - count(a)).map((e) => [
            `\`${e.where ? `${e.where}.` : ''}${e.key}\``, count(e), top(inVerified(e), 4).map(([t, n]) => `${t} ${n}`).join(', '),
            e.known ? `${e.read} of ${e.known}` : '?', top(e.values, 3).map(([v]) => `\`${v}\``).join(' ')]));
    md.push('### Most common unknown settings elsewhere', '');
    table(['Setting', 'Repos', 'Downloads', 'Families', 'Code reads it', 'Values'],
        rows.filter((e) => e.cls === 'unknown' && !verified(e)).slice(0, 45).map((e) => [
            `\`${e.where ? `${e.where}.` : ''}${e.key}\``, e.repos, pct(e.dl, totalDl), top(e.types, 3).map(([t, n]) => `${t} ${n}`).join(', '),
            e.known ? `${e.read} of ${e.known}` : '?', top(e.values, 2).map(([v]) => `\`${v}\``).join(' ')]));

    // --- the family census ---
    const chosen = readJson(path.join(DIR, 'representatives.json'), {});
    const fams = new Map();
    for (const r of all) {
        const f = fams.get(r.type) ?? { repos: 0, dl: 0, buckets: new Map(), tok: new Map(), chat: new Map(),
                                        own: 0, weights: 0, reasons: new Map(), templates: new Set(), rep: null };
        f.repos++; f.dl += r.downloads; bump(f.buckets, r.bucket); bump(f.chat, r.chat);
        if (r.ownCode) f.own++;
        if (r.tensors && r.tensors.source !== 'none') f.weights++;
        if (r.tok && !r.tok.error) {
            const pre = r.tok.pre_tokenizer?.type === 'Sequence'
                ? r.tok.pre_tokenizer.pretokenizers.map((p) => p.type).join('+') : r.tok.pre_tokenizer?.type;
            bump(f.tok, `${r.tok.model}/${pre ?? 'none'}`);
        }
        for (const k of [...r.reasons.config, ...r.reasons.weights].map(reasonKind)) bump(f.reasons, k);
        if (r.headers && chosen[r.type] === r.id) f.rep = r;
        fams.set(r.type, f);
    }
    const famRows = [...fams].sort((a, b) => b[1].dl - a[1].dl);
    const dossier = (type, f) => {
        const d = path.join(DIR, 'families', type.replace(/[^\w.-]/g, '_'));
        fs.mkdirSync(d, { recursive: true });
        const info = { model_type: type, repos: f.repos, downloads: f.dl, library: library[type] ?? null,
                       verdicts: Object.fromEntries(f.buckets), reasons: Object.fromEntries(top(f.reasons, 30)) };
        if (f.rep) {
            const t = f.rep.headers.tensors;
            const folded = new Map();
            for (const [name, dtype, shape] of t) {
                const k = fold(normalize(name));
                const e = folded.get(k) ?? { count: 0, dtype, shape };
                e.count++; folded.set(k, e);
            }
            fs.writeFileSync(path.join(d, 'tensors.txt'), `# ${f.rep.id}: tensor names with indices folded, count, dtype, first shape\n`
                + [...folded].map(([k, e]) => `${k}\t${e.count}\t${e.dtype}\t[${e.shape}]`).join('\n') + '\n');
            const dtypes = new Map();
            let params = 0, bytes = 0;
            for (const [, dtype, shape] of t) {
                const n = shape.reduce((a, b) => a * b, 1);
                params += n; bytes += n * ({ F32: 4, F64: 8, BF16: 2, F16: 2 }[dtype] ?? 1); bump(dtypes, dtype, n);
            }
            Object.assign(info, { representative: f.rep.id, params, source_bytes: bytes,
                dtypes: Object.fromEntries(dtypes), config: f.rep.config });
            const lib = library[type];
            if (lib) {
                const cfg = textConfig(f.rep.config);
                info.settings_never_read = Object.keys(cfg).filter((k) => cfg[k] !== null && !lib.attrs_read.includes(k)
                    && classify(k) !== 'inert');
                info.settings_read_but_absent = lib.attrs_read.filter((k) => !(k in cfg));
            }
        }
        writeJson(path.join(d, 'family.json'), info);
        return info;
    };
    const famCsv = [['model_type', 'repos', 'downloads', 'in_transformers', 'own_code_repos', 'with_safetensors',
                     'tokenizer', 'chat_format', 'representative', 'params', 'source_dtype', 'verdicts', 'top_reasons']];
    const famMd = [];
    for (const [type, f] of famRows) {
        const info = dossier(type, f);
        const dt = info.dtypes ? top(Object.entries(info.dtypes), 1)[0][0] : '';
        const verdicts = top(f.buckets, 3).map(([b, n]) => `${b} ${n}`).join('; ');
        famCsv.push([type, f.repos, f.dl, library[type] ? 'yes' : 'no', f.own, f.weights,
            top(f.tok, 2).map(([k, n]) => `${k}:${n}`).join(' '), top(f.chat, 3).map(([k, n]) => `${k}:${n}`).join(' '),
            info.representative ?? '', info.params ?? '', dt, verdicts, top(f.reasons, 4).map(([k, n]) => `${k} (${n})`).join(' | ')]);
        famMd.push([`\`${type}\``, f.repos, pct(f.dl, totalDl), library[type] ? 'yes' : (f.own ? 'own code' : 'no'),
            top(f.tok, 1).map(([k]) => k).join('') || '-', verdicts]);
    }
    fs.writeFileSync(path.join(DIR, 'families.csv'), csv(famCsv));
    md.push('## Families', '', `${fams.size} families. Top 40 by downloads:`, '');
    table(['Family', 'Repos', 'Downloads', 'In transformers', 'Tokenizer', 'Verdicts'], famMd.slice(0, 40));

    // --- GGUF and other re-uploads: would their base model pass? ---
    const byId = new Map(all.map((r) => [r.id, r]));
    const base = new Map();
    for (const r of all.filter((x) => x.bucket === 'no safetensors')) {
        const rec = sample.find((s) => s.id === r.id);
        const named = rec.tags.map((t) => /^base_model:(?:[a-z]+:)?(.+\/.+)$/.exec(t)?.[1]).filter(Boolean);
        const hit = named.map((b) => byId.get(b)).find(Boolean);
        bump(base, !named.length ? 'names no base model' : !hit ? 'base model outside the sample' : `base model: ${hit.bucket}`);
    }
    md.push('## Repos without safetensors: their base model', '');
    table(['Outcome', 'Repos'], top(base, 12));

    // --- generated defaults against the hand-written table ---
    const drift = [];
    for (const [type, mine] of Object.entries(FAMILY_DEFAULTS)) {
        const theirs = library[type]?.defaults;
        if (theirs?.text_config) continue;      // a composite's own defaults; its text config has its own row
        if (!theirs) { drift.push(`${type}: not in library.json`); continue; }
        for (const [k, v] of Object.entries(mine)) {
            if (JSON.stringify(theirs[k]) !== JSON.stringify(v)) drift.push(`${type}.${k}: table ${JSON.stringify(v)}, transformers ${JSON.stringify(theirs[k])}`);
        }
    }
    md.push('## Family defaults', '', drift.length ? `Differences between \`FAMILY_DEFAULTS\` and transformers:\n\n${drift.map((d) => `- ${d}`).join('\n')}`
        : 'The hand-written `FAMILY_DEFAULTS` agree with the transformers config classes.', '');

    fs.writeFileSync(path.join(DIR, 'summary.md'), md.join('\n'));
    console.log(`${DIR}: summary.md, verdicts.csv, reasons.csv, settings.csv, families.csv, families/`);
    for (const b of BUCKETS) console.log(`  ${String(all.filter((r) => r.bucket === b).length).padStart(5)}  ${b}`);
}

export { DIR, RAW, readJson, writeJson, dirOf, isWeights, reasonKind, csv, top, bump, pct, fold };

if (process.argv[1] === new URL(import.meta.url).pathname) {
    if (stage === 'list') await list();
    else if (stage === 'extend') await extend();
    else if (stage === 'fetch') await fetchAll();
    else if (stage === 'report') report();
    else { console.error('usage: node tools/hf-survey.mjs list|extend|fetch|report [--dir <dir>]'); process.exit(2); }
}
