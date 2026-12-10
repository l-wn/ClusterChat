// Converts a HuggingFace checkpoint with the JS converter (web/hf/), the code
// a peer runs when it loads a model straight from HuggingFace, and writes the
// result as a weights directory. Its output must equal tools/convert_hf.py's,
// which is how the port is checked:
//
//   node tools/hf-convert.mjs --model HuggingFaceTB/SmolLM2-135M --dtype q8 --out weights/smol-js
//   node tools/hf-convert.mjs --model <id> --offline      read the local HF cache, no network
//   node tools/hf-convert.mjs --model /path/to/checkpoint a directory
//   node tools/hf-convert.mjs --model <id> --check        say whether it can run; write nothing
//   node tools/hf-convert.mjs --compare a b               diff two weights directories
//
//   node tools/hf-convert.mjs --model <id> --discard      convert and write nothing (timing)
//   node tools/hf-convert.mjs --model <id> --discard --cache <dir>   as a peer keeps them
//
// --only block_00.bin,client.bin converts just those files. --skip-tokenizer
// accepts a checkpoint with no usable tokenizer (a test fixture).

import fs from 'node:fs';
import path from 'node:path';
import { once } from 'node:events';
import { parseModelRef, modelRef, setToken } from '../web/hf/repo.js';
import { openModel, resolveModel } from '../web/hf/source.js';
import { dirRepo, cachedSnapshot } from './hf-dir.mjs';
import { diskCache } from '../cli/hf-cache.js';

const args = process.argv.slice(2);
const flag = (name) => args.includes(`--${name}`);
const opt = (name, def = null) => {
    const i = args.indexOf(`--${name}`);
    return i >= 0 ? args[i + 1] : def;
};

if (flag('compare')) {
    const i = args.indexOf('--compare');
    process.exit(compare(args[i + 1], args[i + 2]) ? 0 : 1);
}

const model = opt('model');
if (!model) {
    console.error('usage: node tools/hf-convert.mjs --model <hf id | url | dir> [--dtype q8|f16|f32] [--out dir] [--offline] [--check]');
    process.exit(2);
}
let dtype = opt('dtype');

let repo, name;
if (fs.existsSync(model) && fs.statSync(model).isDirectory()) {
    repo = dirRepo(model, model);
    name = opt('name', model);
} else {
    const { id, revision, dtype: named } = parseModelRef(model);
    name = id;
    dtype ??= named;
    if (flag('offline')) {
        const dir = cachedSnapshot(id);
        if (!dir) {
            console.error(`${id} is not in the local HuggingFace cache. Download it first:\n  huggingface-cli download ${id}`);
            process.exit(1);
        }
        repo = dirRepo(dir, id);
    } else {
        setToken(process.env.HF_TOKEN ?? null);
        let found;
        try {
            found = await resolveModel(modelRef(id, revision ?? 'main', dtype));
        } catch (e) {
            if (!e.permanent) throw e;
            console.error(`\n${id} cannot run on these kernels:\n\n  x ${e.message}`);
            process.exit(1);
        }
        if (found.redirect) console.log(found.redirect.why);
        repo = found.repo;
        name = found.id;
        console.log(`${found.id} @ ${repo.revision}`);
    }
}

dtype ??= 'q8';
const t0 = Date.now();
// --cache <dir> keeps converted files there, as a peer does (cli/hf-cache.js):
// a second run reads them back and asks the source for no weights.
const cache = opt('cache') ? diskCache(opt('cache')) : null;
const opened = await openModel(repo, { dtype, model: name, tokenizer: !flag('skip-tokenizer'), cache });
if (opened.errors.length) {
    console.error(`\n${name} cannot run on these kernels:\n`);
    for (const e of opened.errors) console.error(`  x ${e}`);
    process.exit(1);
}
const { manifest, files } = opened;
const total = Object.values(files).reduce((a, f) => a + f.size, 0);
console.log(`${manifest.arch}: ${manifest.n_layer} layers, hidden ${manifest.hidden}, vocab ${manifest.vocab}, ` +
    `chat_format ${manifest.chat_format ?? 'transcript'}; ${Object.keys(files).length} files, ` +
    `${(total / 1e6).toFixed(1)} MB as ${dtype} (described in ${Date.now() - t0} ms)`);
for (const w of opened.warnings) console.log(`  ! ${w}`);
if (flag('check')) process.exit(0);

// --discard converts every file and writes none: for timing a model larger
// than there is room for.
if (flag('discard')) {
    let done = 0;
    for (const [file, desc] of Object.entries(files)) {
        if (opt('only') && !opt('only').split(',').includes(file)) continue;
        for await (const chunk of opened.stream(file)) done += chunk.byteLength;
        if (desc.size > 64e6) console.log(`  ${file}: ${((Date.now() - t0) / 1000).toFixed(0)} s, ${(done / 1e9).toFixed(2)} GB converted so far`);
    }
    const secs = (Date.now() - t0) / 1000;
    console.log(`\n${(done / 1e9).toFixed(2)} GB converted from ${(opened.shards.read / 1e9).toFixed(2)} GB of source in ${secs.toFixed(0)} s `
        + `(${(opened.shards.read / 1e6 / secs).toFixed(1)} MB/s of source)`);
    await repo.close?.();
    process.exit(0);
}

const outDir = opt('out', path.join('weights', name.split('/').at(-1).toLowerCase().replace(/[^a-z0-9.-]+/g, '-') + '-js'));
fs.mkdirSync(outDir, { recursive: true });
const only = opt('only')?.split(',') ?? null;

for (const [file, desc] of Object.entries(files)) {
    if (only && !only.includes(file)) continue;
    const started = Date.now();
    const out = fs.createWriteStream(path.join(outDir, file));
    let wrote = 0;
    for await (const chunk of opened.stream(file)) {
        wrote += chunk.byteLength;
        if (!out.write(chunk)) await once(out, 'drain');
    }
    out.end();
    await once(out, 'finish');
    if (wrote !== desc.size) throw new Error(`${file}: wrote ${wrote} bytes, the manifest says ${desc.size}`);
    console.log(`  ${file}: ${(wrote / 1e6).toFixed(2)} MB in ${((Date.now() - started) / 1000).toFixed(1)} s`);
}
fs.writeFileSync(path.join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2));

// The tokenizer files the client reads, copied as the repo has them (falling
// back to tokenizer-compat/ when a repo keeps its HF-format tokenizer there).
fs.mkdirSync(path.join(outDir, 'tokenizer'), { recursive: true });
for (const f of ['tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja']) {
    const text = await repo.text(f) ?? await repo.text(`tokenizer-compat/${f}`);
    if (text !== null) fs.writeFileSync(path.join(outDir, 'tokenizer', f), text);
}
await repo.close?.();
const mb = opened.shards.read / 1e6;
console.log(`\n${outDir}: ${(total / 1e6).toFixed(1)} MB from ${mb.toFixed(1)} MB of source, ` +
    `${((Date.now() - t0) / 1000).toFixed(1)} s`);

// Two weights directories: the manifests as values (Python and JS print
// numbers differently), every file they list byte for byte.
function compare(a, b) {
    const ma = JSON.parse(fs.readFileSync(path.join(a, 'manifest.json'), 'utf8'));
    const mb = JSON.parse(fs.readFileSync(path.join(b, 'manifest.json'), 'utf8'));
    let same = true;
    const diffs = [];
    const walk = (x, y, at) => {
        if (x !== null && y !== null && typeof x === 'object' && typeof y === 'object') {
            for (const k of new Set([...Object.keys(x), ...Object.keys(y)])) walk(x[k], y[k], `${at}.${k}`);
        } else if (x !== y) {
            diffs.push(`${at}: ${JSON.stringify(x)} vs ${JSON.stringify(y)}`);
        }
    };
    walk(ma, mb, 'manifest');
    for (const d of diffs.slice(0, 20)) console.log(`  differs  ${d}`);
    if (diffs.length) same = false;

    const names = new Set([...Object.keys(ma.files), ...Object.values(ma.experts ?? {}).map((e) => e.file),
                           ...(ma.ple ? [ma.ple.file] : [])]);
    const only = opt('only')?.split(',') ?? null;
    let checked = 0;
    for (const f of names) {
        if (only && !only.includes(f)) continue;
        const pa = path.join(a, f), pb = path.join(b, f);
        if (!fs.existsSync(pb)) { console.log(`  missing  ${pb}`); same = false; continue; }
        const at = firstDifference(pa, pb);
        if (at !== -1) { console.log(`  differs  ${f} at byte ${at}`); same = false; }
        checked++;
    }
    console.log(same ? `identical: manifest and ${checked} files` : 'NOT identical');
    return same;
}

function firstDifference(pa, pb) {
    const sa = fs.statSync(pa).size, sb = fs.statSync(pb).size;
    const fa = fs.openSync(pa, 'r'), fb = fs.openSync(pb, 'r');
    const N = 16 * 1024 * 1024, ba = Buffer.alloc(N), bb = Buffer.alloc(N);
    try {
        for (let at = 0; at < Math.min(sa, sb); at += N) {
            const n = fs.readSync(fa, ba, 0, N, at);
            fs.readSync(fb, bb, 0, N, at);
            if (ba.compare(bb, 0, n, 0, n) !== 0) {
                for (let i = 0; i < n; i++) if (ba[i] !== bb[i]) return at + i;
            }
        }
        return sa === sb ? -1 : Math.min(sa, sb);
    } finally {
        fs.closeSync(fa); fs.closeSync(fb);
    }
}
