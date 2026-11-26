// From "why each model does not run" to "what to build": applies the features
// in tools/hf-features.rules.mjs to a survey (tools/hf-survey.mjs) and counts
// what each would unlock.
//
//   node tools/hf-features.mjs --dir survey/hf-2026-11-25
//
// Every repo gets the set of features it needs. It runs once all of them
// exist, so a feature's worth depends on what else is built: the script
// reports each feature alone, as a ceiling, and in a greedy build order.
//
// A re-upload (GGUF-only, or re-quantized) is followed to its original, so it
// needs what the original needs plus the feature that follows the link. Where
// a repo could not be read (gated, or only GGUF with no original), its needs
// are assumed to be its family's usual ones, and the row is marked estimated.
//
// Writes features.csv, models.csv, top-models.csv, unmapped.csv and
// features-tables.md beside the survey.

import fs from 'node:fs';
import path from 'node:path';
import { DIR, readJson, dirOf, isWeights, judge, reasonKind, baseModels, strippedName, csv, top, bump }
    from './hf-survey.mjs';
import { FEATURES, RULES, NEAR, FAR, FAMILY_EFFORT, BUILT, isQuantized, outOfScope, tokenizerFeature } from './hf-features.rules.mjs';
import { VERIFIED_TYPES } from '../web/hf/config.js';
import { reupload } from '../web/hf/repo.js';

const sample = readJson(path.join(DIR, 'sample.json'));
if (!sample) { console.error(`no ${DIR}/sample.json`); process.exit(1); }
const extra = readJson(path.join(DIR, 'extra.json'), []);
const library = readJson(path.join(DIR, 'library.json'), {});
const inSample = new Set(sample.map((r) => r.id));

// --- every repo, judged, with what the listing and model-info say ---

const repos = new Map();
for (const rec of [...sample, ...extra]) {
    if (repos.has(rec.id)) continue;
    const r = judge(rec);
    const info = readJson(path.join(dirOf(rec.id), 'info.json'), {});
    Object.assign(r, { rec, likes: rec.likes, inLibrary: Boolean(library[r.type]),
        params: info.params ?? info.gguf?.params ?? null, gguf: info.gguf ?? null,
        trending: rec.from.includes('trendingScore') });
    if (r.type === '?' && rec.modelType) r.type = rec.modelType;
    repos.set(rec.id, r);
}

const feature = (id) => {
    if (FEATURES[id]) return FEATURES[id];
    const [kind, type] = id.split(':');
    if (kind === 'family') {
        return { kind: FAMILY_EFFORT[type] ? 'converter' : 'kernel', effort: FAMILY_EFFORT[type] ?? 'L', basis: FAR[type] ? 'dossier' : 'reasons',
                 name: `Support the ${type} family`, what: FAR[type] ?? 'Another architecture; not looked into.',
                 tier: FAR[type] ? 'far' : 'tail' };
    }
    if (kind === 'verify') {
        return { kind: 'kernel', effort: 'S', basis: 'reasons', name: `Verify the ${type} family`,
                 what: 'Passes every check; needs a run against its reference before it is called supported.' };
    }
    return { kind: '?', effort: 'L', basis: 'reasons', name: id, what: '' };
};
const COST = { S: 1, M: 3, L: 8 };

// What a repo that can be read needs, from its own reasons.
function ownNeeds(r) {
    const needs = new Set(), unmapped = [];
    const tok = tokenizerFeature(r);
    if (tok) needs.add(tok);
    const kinds = [...new Set([...r.reasons.config, ...r.reasons.weights].map(reasonKind))];
    let family = false;
    for (const kind of kinds) {
        const rule = RULES.find((x) => x.test(kind, r));
        if (rule) needs.add(rule.feature);
        else if (NEAR.has(r.type)) unmapped.push(kind);
        else family = true;
    }
    if (family) needs.add(`family:${r.type}`);
    if (!needs.size && !unmapped.length && !VERIFIED_TYPES.includes(r.type)) {
        needs.add(r.type === 'qwen3_5_moe_text' ? 'verify-qwen3_5_moe' : `verify:${r.type}`);
    }
    return { needs, unmapped };
}

// Where a re-upload's original is, by the product's own rule (web/hf/repo.js
// reupload): the candidates it would try, in its order.
function originalOf(r) {
    const copy = reupload({ id: r.id, files: r.rec.files, tags: r.rec.tags, library: r.rec.library, config: r.config })
        ?? { candidates: reupload({ id: r.id, files: [], tags: r.rec.tags }).candidates };
    for (const c of copy.candidates) if (repos.has(c.id)) return repos.get(c.id);
    // Named in the tags but closed to an anonymous reader: a gated original.
    const closed = copy.candidates.find((c) => c.by !== 'its name'
        && readJson(path.join(dirOf(c.id), 'info.json'))?.missing === 401);
    return closed ? { gatedOriginal: closed.id } : null;
}

const plainRead = (r) => r.config && r.rec.files.some(isWeights) && r.bucket !== 'gated' && !isQuantized(r);
const plain = (r) => plainRead(r) && !outOfScope(r);

// A family's usual needs: the commonest set among its readable originals.
const typical = new Map();
{
    const byType = new Map();
    for (const r of repos.values()) {
        if (!plain(r)) continue;
        const own = ownNeeds(r);
        if (own.unmapped.length) continue;
        const key = [...own.needs].sort().join('|');
        if (!byType.has(r.type)) byType.set(r.type, new Map());
        bump(byType.get(r.type), key);
    }
    for (const [type, sets] of byType) typical.set(type, top(sets, 1)[0][0].split('|').filter(Boolean));
}
const usual = (type) => typical.get(type)
    ?? (VERIFIED_TYPES.includes(type) ? [] : [type && type !== '?' ? `family:${type}` : 'family:unknown']);
// llama.cpp names an architecture, not a transformers model_type.
const GGUF_ARCH = { llama: 'llama', qwen2: 'qwen2', qwen3: 'qwen3', qwen3moe: 'qwen3_moe', gemma3: 'gemma3_text',
                    gemma2: 'gemma2', phi3: 'phi3', 'gpt-oss': 'gpt_oss', deepseek2: 'deepseek_v3', mistral: 'mistral' };

const resolved = new Map();
function resolve(r, depth = 0) {
    if (resolved.has(r.id)) return resolved.get(r.id);
    const out = { needs: new Set(), status: 'locked', estimate: false, canonical: r.id, unmapped: [], why: '' };
    const put = () => { resolved.set(r.id, out); return out; };
    const follow = (via) => {
        const base = depth < 3 ? originalOf(r) : null;
        if (!base) return false;
        if (base.gatedOriginal) {
            const type = GGUF_ARCH[r.gguf?.architecture] ?? r.type;
            Object.assign(out, { estimate: true, canonical: base.gatedOriginal });
            out.needs = new Set([via, 'access-token', ...usual(type)]);
            return true;
        }
        const b = resolve(base, depth + 1);
        Object.assign(out, { status: b.status, estimate: b.estimate, canonical: b.canonical, unmapped: b.unmapped, why: b.why });
        out.needs = new Set([via, ...b.needs]);
        if (b.status === 'runs') out.status = 'locked';
        return true;
    };
    // A repo that passes every check runs, whatever else it is.
    if (plainRead(r)) {
        const own = ownNeeds(r);
        if (!own.needs.size && !own.unmapped.length) { out.status = 'runs'; return put(); }
    }
    const oos = outOfScope(r);
    if (oos) { out.status = 'out'; out.why = oos; return put(); }

    if (r.bucket === 'no safetensors') {
        if (follow('resolve-base')) return put();
        out.estimate = true;
        if (r.detail === 'GGUF only') {
            const type = GGUF_ARCH[r.gguf?.architecture] ?? (r.type !== '?' ? r.type : null);
            out.needs = new Set(['read-gguf', ...usual(type ?? `gguf-${r.gguf?.architecture ?? 'unknown'}`)]);
        } else if (r.detail === 'PyTorch .bin only') {
            out.needs = new Set(['read-bin', ...usual(r.type)]);
        } else { out.status = 'dead'; out.why = `${r.detail}, no original named`; }
        return put();
    }
    if (r.bucket === 'gated') {
        out.estimate = true;
        out.needs = new Set(['access-token', ...usual(r.type)]);
        return put();
    }
    if (!r.config) { out.status = 'dead'; out.why = 'no readable config'; return put(); }
    if (isQuantized(r)) {
        if (follow('resolve-base')) return put();
        // No original named. In a family read closely that is a copy with
        // nowhere to go; elsewhere it is how the family ships its weights
        // (DeepSeek in fp8, gpt-oss in mxfp4), part of supporting it.
        if (NEAR.has(r.type)) { out.status = 'dead'; out.why = 'a re-quantized copy that names no original'; }
        else out.needs = new Set([`family:${r.type}`, ...(tokenizerFeature(r) ? [tokenizerFeature(r)] : [])]);
        return put();
    }
    const own = ownNeeds(r);
    out.needs = own.needs; out.unmapped = own.unmapped;
    if (own.unmapped.length) { out.status = 'unmapped'; out.why = own.unmapped.join(' | '); }
    else if (!own.needs.size) out.status = 'runs';
    return put();
}
for (const r of repos.values()) resolve(r);

// --- counting, over the sample only ---

const all = sample.map((rec) => {
    const r = { ...repos.get(rec.id), ...resolved.get(rec.id) };
    // A copy with no config of its own is of its original's family.
    if (r.type === '?') r.type = repos.get(r.canonical)?.type ?? GGUF_ARCH[r.gguf?.architecture] ?? r.gguf?.architecture ?? '?';
    return r;
});
const totalDl = all.reduce((a, r) => a + r.downloads, 0);
const share = (rs) => `${(100 * rs.reduce((a, r) => a + r.downloads, 0) / totalDl).toFixed(1)}%`;
const models = (rs) => new Set(rs.map((r) => r.canonical)).size;
// What is built counts as there: a repo needing only built features runs.
for (const r of all) {
    if (r.status !== 'locked') continue;
    r.via = [...r.needs].filter((f) => BUILT.has(f));
    for (const f of r.via) r.needs.delete(f);
    if (!r.needs.size) r.status = 'runs';
}
const locked = all.filter((r) => r.status === 'locked');
const runsWith = (built, r) => [...r.needs].every((f) => built.has(f));

const md = [];
const table = (head, rows) => md.push(`| ${head.join(' | ')} |`, `|${head.map(() => '---').join('|')}|`,
    ...rows.map((row) => `| ${row.join(' | ')} |`), '');

md.push('## Where the sample stands', '');
const by = (s) => all.filter((r) => r.status === s);
table(['State', 'Repos', 'Distinct models', 'Downloads'], [
    ['Runs today', by('runs').length, models(by('runs')), share(by('runs'))],
    ['  as it is', by('runs').filter((r) => !r.via?.length).length, '', share(by('runs').filter((r) => !r.via?.length))],
    ['  by loading its original', by('runs').filter((r) => r.via?.includes('resolve-base') && !r.via.includes('access-token')).length, '',
        share(by('runs').filter((r) => r.via?.includes('resolve-base') && !r.via.includes('access-token')))],
    ['  given an access token (estimated, not tested against real gated repos)', by('runs').filter((r) => r.via?.includes('access-token')).length, '',
        share(by('runs').filter((r) => r.via?.includes('access-token')))],
    ['Would run with features below', locked.length, models(locked), share(locked)],
    ['  of which estimated (gated, or no original to read)', locked.filter((r) => r.estimate).length, '', share(locked.filter((r) => r.estimate))],
    ['Out of scope (test fixtures, drafting heads, diffusion, adapters)', by('out').length, models(by('out')), share(by('out'))],
    ['Dead ends (a copy with no original, an unreadable format)', by('dead').length, models(by('dead')), share(by('dead'))],
    ['Not mapped to a feature', by('unmapped').length, models(by('unmapped')), share(by('unmapped'))]]);

// Per feature.
const ids = [...new Set(locked.flatMap((r) => [...r.needs]))];
const stats = ids.map((id) => {
    const needed = locked.filter((r) => r.needs.has(id));
    const alone = needed.filter((r) => r.needs.size === 1);
    return { id, f: feature(id), needed, alone };
}).sort((a, b) => b.alone.length - a.alone.length || b.needed.length - a.needed.length);

const label = (id) => feature(id).name;
const famList = (rs) => top(rs.reduce((m, r) => (bump(m, r.type), m), new Map()), 3).map(([t, n]) => `${t} ${n}`).join(', ');
md.push('## Features, by what each unlocks on its own', '',
    '"Alone" is repos that need nothing else. "Needed by" is every repo that needs it among other things: its ceiling.', '');
table(['Feature', 'Kind', 'Effort', 'Alone: repos', 'models', 'downloads', 'Needed by: repos', 'downloads', 'Families'],
    stats.filter((s) => !s.id.startsWith('family:') || s.f.tier === 'far').filter((s) => s.needed.length >= 2).map((s) => [
        s.f.name, s.f.kind, s.f.effort, s.alone.length, models(s.alone), share(s.alone),
        s.needed.length, share(s.needed), famList(s.needed)]));
const tail = stats.filter((s) => s.id.startsWith('family:') && s.f.tier !== 'far');
md.push(`The tail: ${tail.length} more families, each its own architecture, ` +
    `${tail.reduce((a, s) => a + s.needed.length, 0)} repos between them ` +
    `(${share([...new Set(tail.flatMap((s) => s.needed))])} of downloads). Largest: ` +
    tail.sort((a, b) => b.needed.length - a.needed.length).slice(0, 12).map((s) => `${s.id.slice(7)} ${s.needed.length}`).join(', ') + '.', '');
fs.writeFileSync(path.join(DIR, 'features.csv'), csv([
    ['feature', 'name', 'kind', 'effort', 'basis', 'alone_repos', 'alone_models', 'alone_downloads',
     'needed_repos', 'needed_models', 'needed_downloads', 'families', 'what'],
    ...stats.map((s) => [s.id, s.f.name, s.f.kind, s.f.effort, s.f.basis, s.alone.length, models(s.alone),
        s.alone.reduce((a, r) => a + r.downloads, 0), s.needed.length, models(s.needed),
        s.needed.reduce((a, r) => a + r.downloads, 0), famList(s.needed), s.f.what])]));

// Build order: at each step the feature, or the smallest set of features some
// repo is waiting on, with the most repos unlocked per unit of effort.
md.push('## A build order', '',
    'Greedy: each step takes the feature, or small bundle, that unlocks the most repos per unit of effort ' +
    '(S = 1, M = 3, L = 8), given everything above it is built.', '');
{
    const built = new Set();
    const running = () => locked.filter((r) => runsWith(built, r));
    const rows = [];
    const base = by('runs');
    for (let step = 1; step <= 28; step++) {
        const before = new Set(running().map((r) => r.id));
        const candidates = new Map();
        for (const r of locked) {
            if (before.has(r.id)) continue;
            const missing = [...r.needs].filter((f) => !built.has(f)).sort();
            if (missing.length <= 3) candidates.set(missing.join('|'), missing);
        }
        let best = null;
        for (const missing of candidates.values()) {
            const trial = new Set([...built, ...missing]);
            const gain = locked.filter((r) => !before.has(r.id) && runsWith(trial, r));
            const cost = missing.reduce((a, f) => a + COST[feature(f).effort], 0);
            const score = gain.length / cost;
            if (!best || score > best.score || (score === best.score && gain.length > best.gain.length)) best = { missing, gain, cost, score };
        }
        if (!best || !best.gain.length) break;
        for (const f of best.missing) built.add(f);
        const now = [...base, ...running()];
        rows.push([step, best.missing.map(label).join(' + '), best.missing.map((f) => feature(f).effort).join('+'),
            `+${best.gain.length}`, `+${models(best.gain) }`, share(best.gain), now.length, share(now),
            best.gain.some((r) => r.estimate) ? `${best.gain.filter((r) => r.estimate).length} estimated` : '']);
    }
    table(['Step', 'Build', 'Effort', 'Repos', 'Distinct models among them', 'Downloads', 'Running total: repos', 'downloads', 'Note'],
        [['0', 'today', '', '', '', '', base.length, share(base), ''], ...rows]);
}

// Features that pay off together.
{
    const pairs = new Map();
    for (const r of locked.filter((x) => x.needs.size === 2)) {
        const key = [...r.needs].sort().join('|');
        const e = pairs.get(key) ?? []; e.push(r); pairs.set(key, e);
    }
    md.push('## Pairs', '', 'Repos that need exactly two features: neither helps them without the other.', '');
    table(['Pair', 'Repos', 'Models', 'Downloads'], [...pairs].sort((a, b) => b[1].length - a[1].length).slice(0, 18)
        .map(([k, rs]) => [k.split('|').map(label).join(' + '), rs.length, models(rs), share(rs)]));
}

// --- the highest-value models that do not run ---

const groups = new Map();
for (const r of all.filter((x) => x.status === 'locked' || x.status === 'unmapped')) {
    const g = groups.get(r.canonical) ?? { id: r.canonical, repos: [], dl: 0, likes: 0, trending: false };
    g.repos.push(r); g.dl += r.downloads; g.likes = Math.max(g.likes, r.likes); g.trending ||= r.trending;
    groups.set(r.canonical, g);
}
// Rank by where a model stands on each list, so one huge download count does
// not drown the models people star.
const rankBy = (key) => new Map([...groups.values()].sort((a, b) => b[key] - a[key]).map((g, i) => [g.id, i]));
const dlRank = rankBy('dl'), likeRank = rankBy('likes');
const ranked = [...groups.values()].map((g) => {
    const self = repos.get(g.id);
    // What the model itself needs: without the features that only reach it.
    const core = g.repos.map((r) => [...r.needs].filter((f) => !['resolve-base'].includes(f)))
        .sort((a, b) => a.length - b.length)[0];
    return { ...g, type: self?.type ?? g.repos[0].type, params: self?.params ?? g.repos[0].params, core,
             estimate: g.repos.every((r) => r.estimate), unmapped: g.repos[0].status === 'unmapped',
             score: dlRank.get(g.id) + likeRank.get(g.id) - (g.trending ? 40 : 0) };
})
    // A model that runs itself is not on this list (its copies are counted
    // under the feature that follows them home), nor is automated traffic.
    .filter((g) => g.core.length && !['gpt2', 'opt', 'openai-gpt'].includes(g.type))
    .sort((a, b) => a.score - b.score);
// The small product and table work is assumed done, so "also unlocks" shows
// what the model's own needs add, copies and gated originals included.
const GIVEN = ['resolve-base', 'access-token', 'table-fixes', 'family-defaults'];
const givenRuns = new Set(locked.filter((r) => runsWith(new Set(GIVEN), r)).map((r) => r.id));
const size = (p) => (p == null || p < 1e7 ? '?' : p >= 1e9 ? `${(p / 1e9).toFixed(p >= 1e10 ? 0 : 1)}B` : `${(p / 1e6).toFixed(0)}M`);
md.push('## The highest-value models that do not run', '',
    'One row per model, its re-uploads folded in. Ranked by standing on both the downloads and the likes lists, ' +
    'trending models moved up. Models that run themselves and automated test traffic (gpt2, opt) are left out. ' +
    '"Also unlocks" is the other repos that start running when this model\'s needs are built, with the small ' +
    'product and table features (following a re-upload home, an access token, the config table, family defaults) already in place.', '');
const topRows = ranked.slice(0, 40).map((g, i) => {
    const set = new Set([...g.core, ...GIVEN]);
    const also = locked.filter((r) => r.canonical !== g.id && !givenRuns.has(r.id) && runsWith(set, r));
    return [i + 1, g.id, g.type, size(g.params), `${(g.dl / 1e6).toFixed(2)}M`, g.likes, g.repos.length,
        g.unmapped ? '(not mapped)' : g.core.filter((f) => !GIVEN.includes(f)).map(label).join(' + ')
            || `only ${g.core.map(label).join(' + ')}` + (g.estimate ? ' (estimated)' : ''), also.length, models(also)];
});
table(['#', 'Model', 'Family', 'Size', 'Downloads', 'Likes', 'Repos', 'Needs', 'Also unlocks: repos', 'models'], topRows);
fs.writeFileSync(path.join(DIR, 'top-models.csv'), csv([
    ['rank', 'model', 'family', 'params', 'downloads', 'likes', 'repos', 'needs', 'also_repos', 'also_models'], ...topRows]));

// --- chat templates: runs, but prompted as a transcript ---
{
    const degraded = (rs) => rs.filter((r) => r.chat === 'other');
    const run = by('runs');
    md.push('## Chat templates', '',
        `The client has three prompt wrappers (ChatML, Qwen, Llama 3). ${degraded(run).length} of the ${run.length} repos that run ` +
        `today have a chat template that is none of them and fall back to a plain transcript; so do ` +
        `${degraded(locked).length} of the ${locked.length} that features would unlock. ` +
        `They run, with worse answers. Evaluating the repo's own template would fix all of them at once.`, '');
}

fs.writeFileSync(path.join(DIR, 'models.csv'), csv([
    ['repo', 'downloads', 'likes', 'family', 'params', 'status', 'estimated', 'original', 'needs', 'why'],
    ...all.map((r) => [r.id, r.downloads, r.likes, r.type, r.params ?? '', r.status, r.estimate ? 'yes' : '',
        r.canonical === r.id ? '' : r.canonical, [...r.needs].join(' + '), r.why])]));
const un = new Map();
for (const r of by('unmapped')) for (const k of r.unmapped) {
    const e = un.get(k) ?? { repos: 0, dl: 0, types: new Map() };
    e.repos++; e.dl += r.downloads; bump(e.types, r.type); un.set(k, e);
}
fs.writeFileSync(path.join(DIR, 'unmapped.csv'), csv([['reason', 'repos', 'downloads', 'families'],
    ...[...un].sort((a, b) => b[1].dl - a[1].dl).map(([k, e]) => [k, e.repos, e.dl, top(e.types, 5).map(([t, n]) => `${t}:${n}`).join(' ')])]));
fs.writeFileSync(path.join(DIR, 'features-tables.md'), md.join('\n'));

console.log(`${all.length} repos: ${by('runs').length} run, ${locked.length} need features, ${by('out').length} out of scope, ` +
    `${by('dead').length} dead ends, ${by('unmapped').length} unmapped (${share(by('unmapped'))} of downloads)`);
console.log(`in the sample: ${[...inSample].length}; originals fetched beyond it: ${extra.length}`);
