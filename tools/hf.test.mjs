// Tests loading a model straight from HuggingFace (web/hf/), with no network,
// no GPU and no Python.
//
//   node tools/hf.test.mjs
//   node tools/hf.test.mjs --golden     rewrite tools/fixtures/hf-golden.json (needs .venv)
//   node tools/hf.test.mjs --golden deepseek-v41    rewrite one fixture's entries
//
// DeepSeek V4.1 is the exception: tools/convert_hf.py does not convert it
// (each peer converts its own slice online). Its golden hashes are the JS
// converter's own output, recorded only once tools/dsv41_convert_check.py has
// checked every tensor of it against the Python reference.
//
// The claim under test is that a peer converting a checkpoint for itself
// holds exactly the bytes tools/convert_hf.py would have written. So the
// fixtures (tools/hf-fixture.mjs: tiny checkpoints of every architecture this
// path converts) are converted here, and each file's hash is compared with
// the one recorded from the Python converter. --golden records them again; do
// that only when the converter's output is meant to change.
//
// The rest runs the same code over HTTP against a local stand-in for the hub:
// redirects to signed URLs that expire, ranges, a gated repo.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { createServer } from 'node:http';
import { execFileSync } from 'node:child_process';
import { parseModelRef, setHub, setToken, httpRepo, baseModels, strippedName, RANGE_200_MAX, tokenizerFacts, reupload, hasSafetensors } from '../web/hf/repo.js';
import { Shards, readHeader, decode, HEADER_MAX, MAX_SHARDS, INTS_MAX } from '../web/hf/safetensors.js';
import { parseRawRef, urlRepo } from '../web/hf/url-repo.js';
import * as tokenizer from '../web/model/tokenizer.js';
import { openModel, hfModel, quickCheck, resolveModel, CONVERT_VERSION } from '../web/hf/source.js';
import { headline, suggest, notChat, formatOf, paramsLabel, badge, matchKnown, countLabel } from '../web/hf/verdict.js';
import { diskCache } from '../cli/hf-cache.js';
import { evictions } from '../web/hf/cache-policy.js';
import { opfsCache } from '../web/hf/opfs-cache.js';
import { quantizeQ8, fileBytes, planSpans, SPAN_MAX, WINDOW_BYTES } from '../web/hf/convert.js';
import { E4M3, e8m0 } from '../web/hf/safetensors.js';
import { engramPrimes, engramOffsets, engramMultipliers } from '../web/engram-params.js';
import { familyOf } from '../web/hf/verdict.js';
import { describe, reasons } from '../web/hf/ingest.js';
import { checkConfig, withDefaults } from '../web/hf/config.js';
import { loadManifest, loadFile, loadFileInto } from '../web/model/loader.js';
import { dirRepo } from './hf-dir.mjs';
import { openSource, registerSource, isSource, isPinned, schemeOf, sourceName } from '../web/model/sources.js';
import { buildFixtures } from './hf-fixture.mjs';

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};
const sha = (buf) => createHash('sha256').update(new Uint8Array(buf)).digest('hex');
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
// Compared without `model`, which is whatever name the converter was given.
const canon = (manifest) => {
    const sort = (v) => Array.isArray(v) ? v.map(sort)
        : v && typeof v === 'object' ? Object.fromEntries(Object.keys(v).sort().map((k) => [k, sort(v[k])])) : v;
    const { model, ...rest } = manifest;
    return sort(rest);
};

const GOLDEN = new URL('./fixtures/hf-golden.json', import.meta.url).pathname;
const DTYPES = (name) => /moe|next|qwen4|deepseek/.test(name) ? ['q8', 'f32'] : ['q8', 'f32', 'f16'];
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'cc-hf-'));
const fixtures = buildFixtures(path.join(tmp, 'hf'));

const GOLDEN_PY = process.env.PYTHON ?? (fs.existsSync('.venv-qwen4/bin/python') ? '.venv-qwen4/bin/python' : '.venv/bin/python');
if (process.argv.includes('--golden')) {
    const one = process.argv[process.argv.indexOf('--golden') + 1];
    const only = Object.hasOwn(fixtures, one ?? '') ? one : null;
    const golden = only ? JSON.parse(fs.readFileSync(GOLDEN, 'utf8')) : {};
    for (const [name, dir] of Object.entries(fixtures)) {
        if (only && name !== only) continue;
        golden[name] = {};
        for (const dtype of DTYPES(name)) {
            const out = path.join(tmp, 'py', `${name}-${dtype}`);
            if (name.startsWith('deepseek')) {
                execFileSync(process.execPath, ['tools/hf-convert.mjs', '--model', dir, '--dtype', dtype,
                    '--skip-tokenizer', '--force', '--out', out], { stdio: ['ignore', 'ignore', 'inherit'] });
                execFileSync(GOLDEN_PY, ['tools/dsv41_convert_check.py', dir, out], { stdio: ['ignore', 'inherit', 'inherit'] });
            } else {
                execFileSync(GOLDEN_PY, ['tools/convert_hf.py', '--model', dir, '--dtype', dtype,
                    '--stream', '--no-verify', '--skip-tokenizer', '--force', '--out', out],
                    { env: { ...process.env, HF_HUB_OFFLINE: '1' }, stdio: ['ignore', 'ignore', 'inherit'] });
            }
            const manifest = JSON.parse(fs.readFileSync(path.join(out, 'manifest.json'), 'utf8'));
            const names = [...Object.keys(manifest.files),
                           ...Object.values(manifest.experts ?? {}).map((e) => e.file),
                           ...(manifest.ple ? [manifest.ple.file] : [])];
            golden[name][dtype] = {
                manifest: canon(manifest),
                files: Object.fromEntries(names.map((f) => [f, sha(fs.readFileSync(path.join(out, f)))])),
            };
            console.log(`  ${name} ${dtype}: ${names.length} files`);
        }
    }
    fs.writeFileSync(GOLDEN, JSON.stringify(golden, null, 1) + '\n');
    console.log(`wrote ${GOLDEN}`);
    fs.rmSync(tmp, { recursive: true, force: true });
    process.exit(0);
}

const golden = JSON.parse(fs.readFileSync(GOLDEN, 'utf8'));

console.log('references');
{
    const p = (s) => parseModelRef(s);
    ok('org/name', same(p('Qwen/Qwen3-0.6B'), { id: 'Qwen/Qwen3-0.6B', revision: null, dtype: null }));
    ok('hf: with revision and dtype', same(p('hf:a/b@abc123:f16'), { id: 'a/b', revision: 'abc123', dtype: 'f16' }));
    ok('hf: with dtype only', same(p('hf:a/b:q8'), { id: 'a/b', revision: null, dtype: 'q8' }));
    ok('a model page URL', same(p('https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct'),
        { id: 'meta-llama/Llama-3.1-8B-Instruct', revision: null, dtype: null }));
    ok('a URL into a revision', p('https://huggingface.co/a/b/tree/v1.0?x=1').revision === 'v1.0');
    let threw = 0;
    for (const bad of ['just-a-name', 'https://huggingface.co/onlyorg', 'a/b/c', 'a/b@rev with space']) {
        try { p(bad); } catch { threw++; }
    }
    ok('rejects what is not a model id', threw === 4, `${threw}/4`);
}

console.log('q8 rounding');
{
    // Scale is max/127; 127 itself makes the scale exactly 1, so the other
    // values are their own quotients and the halves show the tie rule.
    const a = new Float32Array(64);
    a.set([127, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 126.5, -126.5, 3.4999, 3.5001]);
    const { q, scales } = quantizeQ8(a, 1, 64);
    ok('ties go to even, as numpy rint', same([...q.slice(0, 11)], [127, 0, 2, 2, 0, -2, -2, 126, -126, 3, 4]),
        `[${[...q.slice(0, 11)]}]`);
    ok('scale is max / 127 in f32', scales[0] === 1 && scales.length === 1);
    const z = quantizeQ8(new Float32Array(72), 1, 72);
    ok('an all-zero group takes scale 1, and K=72 has a short second group',
        z.scales.length === 2 && z.scales[0] === 1 && z.scales[1] === 1 && z.q.every((v) => v === 0));
}

console.log('conversion equals tools/convert_hf.py (DeepSeek V4.1: tools/dsv41_convert_check.py)');
for (const [name, dir] of Object.entries(fixtures)) {
    for (const dtype of DTYPES(name)) {
        const want = golden[name]?.[dtype];
        if (!want) { ok(`${name} ${dtype}`, false, 'no golden entry; run --golden'); continue; }
        const repo = dirRepo(dir);
        const m = await openModel(repo, { dtype, tokenizer: false });
        if (m.errors.length) { ok(`${name} ${dtype}`, false, m.errors.join('; ')); continue; }
        const bad = [];
        if (!same(canon(m.manifest), want.manifest)) bad.push('manifest');
        if (!same(Object.keys(m.files).sort(), Object.keys(want.files).sort())) bad.push('file list');
        for (const f of Object.keys(want.files)) {
            if (m.files[f] && sha(await m.buffer(f)) !== want.files[f]) bad.push(f);
        }
        ok(`${name} ${dtype}: manifest and ${Object.keys(want.files).length} files`, !bad.length, bad.join(', '));
        await repo.close();
    }
}

console.log('byte ranges of a file');
{
    const repo = dirRepo(fixtures['qwen3.5']);
    const m = await openModel(repo, { dtype: 'q8', tokenizer: false });
    const whole = new Uint8Array(await m.buffer('client.bin'));
    const norm = m.manifest.files['client.bin'].find((e) => e.name === 'norm');
    const before = m.shards.read;
    const part = new Uint8Array(await m.buffer('client.bin', null, { from: norm.offset, to: norm.offset + norm.size }));
    ok('the final norm alone equals its bytes in the whole file',
        Buffer.compare(part, whole.subarray(norm.offset, norm.offset + norm.size)) === 0);
    ok('and reads only the norm from the checkpoint', m.shards.read - before === 64 * 2,
        `${m.shards.read - before} source bytes`);
    // An arbitrary span across tensor boundaries, and across expert records.
    const lo = norm.offset - 1000, hi = norm.offset + 77;
    const span = new Uint8Array(await m.buffer('client.bin', null, { from: lo, to: hi }));
    ok('a span across two tensors', Buffer.compare(span, whole.subarray(lo, hi)) === 0);
    await repo.close();

    const next = dirRepo(fixtures['qwen3-next']);
    const n = await openModel(next, { dtype: 'q8', tokenizer: false });
    const file = n.manifest.experts.block_00.file, rec = n.manifest.experts.block_00.record_bytes;
    const all = new Uint8Array(await n.buffer(file));
    const cut = new Uint8Array(await n.buffer(file, null, { from: rec + 100, to: 3 * rec - 5 }));
    ok('a span across expert records', Buffer.compare(cut, all.subarray(rec + 100, 3 * rec - 5)) === 0);
    ok('records are 4 KiB aligned', rec % 4096 === 0 && all.byteLength === 4 * rec);
    await next.close();
}

console.log('what cannot run says why');
{
    const dir = path.join(tmp, 'bad');
    fs.cpSync(fixtures.llama, dir, { recursive: true });
    const cfg = JSON.parse(fs.readFileSync(path.join(dir, 'config.json'), 'utf8'));
    const open = async (d, opts) => {
        const repo = dirRepo(d);
        try { return await openModel(repo, opts); } finally { await repo.close(); }
    };
    const check = async (change, re, label) => {
        fs.writeFileSync(path.join(dir, 'config.json'), JSON.stringify({ ...cfg, ...change }));
        const m = await open(dir, { tokenizer: false });
        ok(label, m.errors.some((e) => re.test(e)), m.errors.join('; '));
    };
    await check({ model_type: 'gemma2' }, /Gemma/, 'a Gemma config');
    await check({ hidden_act: 'gelu' }, /hidden_act/, 'a non-silu activation');
    await check({ sliding_window: 64 }, /sliding_window/, 'sliding-window attention');
    await check({ rope_scaling: { rope_type: 'yarn', factor: 2 } }, /rope_type 'yarn'/, 'another RoPE scaling');
    await check({ num_hidden_layers: 3 }, /holds 2 layers/, 'a layer count the weights do not have');
    await check({ hc_count: 2 }, /without hybrid layer_types/, 'qwen4 features outside the hybrid family');
    await check({ no_rope_layers: [1, 0] }, /no_rope_layers/, 'layers without RoPE');
    fs.writeFileSync(path.join(dir, 'config.json'), JSON.stringify({ ...cfg, model_type: 'somethingelse' }));
    const other = await open(dir, { tokenizer: false });
    ok('an unverified family converts, with a warning', !other.errors.length && /not been checked/.test(other.warnings[0] ?? ''));
    const known = await open(fixtures.llama, { tokenizer: false });
    ok('a verified family has none', known.warnings.length === 0);
    fs.writeFileSync(path.join(dir, 'config.json'), JSON.stringify(cfg));
    const withTok = await open(dir);
    ok('no tokenizer.json is a reason', withTok.errors.some((e) => /tokenizer/.test(e)));
    const empty = await open(path.join(tmp, 'nothing'));
    ok('no config.json is a reason', empty.errors.some((e) => /config\.json/.test(e)));

    // Two settings describe the tensors and have to agree with them.
    const withConfig = async (from, change) => {
        const d = path.join(tmp, `cfg-${Math.random().toString(36).slice(2)}`);
        fs.cpSync(from, d, { recursive: true });
        const c = JSON.parse(fs.readFileSync(path.join(d, 'config.json'), 'utf8'));
        fs.writeFileSync(path.join(d, 'config.json'), JSON.stringify({ ...c, ...change }));
        return open(d, { tokenizer: false });
    };
    const has = (m, re) => m.errors.some((e) => re.test(e));
    ok('attention_bias: true without bias tensors', has(await withConfig(fixtures.llama, { attention_bias: true }), /attention_bias is true/));
    ok('attention_bias: false over bias tensors', has(await withConfig(fixtures.qwen2, { attention_bias: false }), /attention_bias is false/));
    ok('attention_bias agreeing with the tensors passes', (await withConfig(fixtures.qwen2, { attention_bias: true })).errors.length === 0
        && (await withConfig(fixtures.llama, { attention_bias: false })).errors.length === 0);
    ok('use_qk_norm must match the tensors', has(await withConfig(fixtures.llama, { use_qk_norm: true }), /use_qk_norm is true/)
        && has(await withConfig(fixtures['qwen3-moe'], { use_qk_norm: false }), /use_qk_norm is false/)
        && (await withConfig(fixtures['qwen3-moe'], { use_qk_norm: true })).errors.length === 0);
    const hm = await open(fixtures['qwen3.5-moe'], { tokenizer: false });
    ok('the hybrid-MoE family renormalises its top-k weights though its config never says so',
        hm.errors.length === 0 && hm.manifest.moe_norm_topk === true && hm.warnings.length === 0);
    // Qwen 4: the pieces the manifest carries beyond its tensors.
    const q4 = await open(fixtures.qwen4, { tokenizer: false });
    ok('qwen4: hyper-connections, the indexer, the sigmoid gate and the sparse layer name',
        q4.errors.length === 0 && q4.manifest.hc.count === 2 && q4.manifest.indexer.budget === 8
        && q4.manifest.gated_norm_act === 'sigmoid' && same(q4.manifest.layer_types, ['linear_attention', 'indexed_attention'])
        && q4.warnings.length === 0, q4.errors.join('; '));
    const ple = q4.manifest.ple;
    ok('qwen4: the PLE table is described, with its hash parameters, and is not priced as weights',
        ple.rows === 12 && ple.width === 32 && ple.group === 32 && same(ple.head_offsets, [0, 5])
        && same(ple.head_vocab_sizes, [5, 7]) && ple.multipliers.every((x) => typeof x === 'string' && /^\d+$/.test(x))
        && !('ple.bin' in q4.manifest.files));
    const table = new Uint8Array(await q4.buffer('ple.bin'));
    const rowBytes = 32 + 4;
    const one = new Uint8Array(await q4.buffer('ple.bin', null, { from: 6 * rowBytes, to: 7 * rowBytes }));
    const before = q4.shards.read;
    await q4.buffer('ple.bin', null, { from: 6 * rowBytes, to: 7 * rowBytes });
    ok('qwen4: one PLE row is one record, across a shard boundary, read alone',
        table.byteLength === 12 * rowBytes && Buffer.compare(one, table.subarray(6 * rowBytes, 7 * rowBytes)) === 0
        && q4.shards.read - before === 32 * 2, `${q4.shards.read - before} source bytes`);
    ok('qwen4: the draft head and its experts are converted', q4.manifest.mtp.qwen4 === true
        && q4.manifest.experts.mtp.file === 'mtp.experts.bin' && 'mtp.bin' in q4.manifest.files);
    const badMult = path.join(tmp, 'q4-bad');
    fs.cpSync(fixtures.qwen4, badMult, { recursive: true });
    const c4 = JSON.parse(fs.readFileSync(path.join(badMult, 'config.json'), 'utf8'));
    c4.text_config.seed = 99;
    fs.writeFileSync(path.join(badMult, 'config.json'), JSON.stringify(c4));
    ok('qwen4: multipliers that do not match the seed are refused',
        (await open(badMult, { tokenizer: false })).errors.some((e) => /differ from the seed/.test(e)));
    ok('qwen4: an unknown gate activation is refused',
        (await withConfig(fixtures.qwen4, { text_config: { ...c4.text_config, seed: 1234, output_gate_type: 'tanh' } }))
            .errors.some((e) => /output_gate_type/.test(e)));

    const q2 = await open(fixtures.qwen2, { tokenizer: false });
    ok('qwen2: the three biases are stored f32 and flagged, the saved rotary buffer is ignored',
        q2.errors.length === 0 && q2.manifest.attn_bias === true
        && ['q_bias', 'k_bias', 'v_bias'].every((n) => q2.manifest.files['block_00.bin'].some((e) => e.name === n && e.dtype === 'f32')));
    const q2f16 = await open(fixtures.qwen2, { tokenizer: false, dtype: 'f16' });
    ok('and stay f32 in an f16 build', q2f16.manifest.files['block_00.bin'].find((e) => e.name === 'k_bias').dtype === 'f32'
        && q2f16.manifest.files['block_00.bin'].find((e) => e.name === 'k_proj').dtype === 'f16');

    // An attention bias: a tensor the forward pass has no kernel for.
    const biased = path.join(tmp, 'biased');
    fs.cpSync(fixtures.llama, biased, { recursive: true });
    const idx = JSON.parse(fs.readFileSync(path.join(biased, 'model.safetensors.index.json'), 'utf8'));
    const shard = Object.values(idx.weight_map)[0];
    const raw = fs.readFileSync(path.join(biased, shard));
    const n = Number(raw.readBigUInt64LE(0));
    const header = JSON.parse(raw.subarray(8, 8 + n).toString());
    const end = Math.max(...Object.values(header).filter((t) => t.data_offsets).map((t) => t.data_offsets[1]));
    header['model.layers.0.self_attn.q_proj.bias'] = { dtype: 'BF16', shape: [72], data_offsets: [end, end + 144] };
    const json = Buffer.from(JSON.stringify(header));
    const head = Buffer.alloc(8);
    head.writeBigUInt64LE(BigInt(json.length));
    fs.writeFileSync(path.join(biased, shard), Buffer.concat([head, json, raw.subarray(8 + n), Buffer.alloc(144)]));
    const b = await open(biased, { tokenizer: false });
    ok('one bias without the other two is refused, and named', b.errors.some((e) => /q_proj\.bias/.test(e)), b.errors.join('; '));
}

console.log('the config is read strictly');
{
    const llama = { model_type: 'llama', hidden_size: 64, num_hidden_layers: 2, num_attention_heads: 4,
                    vocab_size: 100, intermediate_size: 128 };
    const reasons = (extra, base = llama) => checkConfig({ ...base, ...extra });
    const names = (errs, re) => errs.length === 1 && re.test(errs[0]);
    ok('a plain config has nothing against it', reasons({}).length === 0);
    ok('a setting nobody knows refuses, and is named',
        names(reasons({ layer_scale_init: 0.1 }), /config sets layer_scale_init \(0\.1\)/));
    ok('the same setting unset passes', reasons({ layer_scale_init: null }).length === 0);
    ok('bookkeeping passes', reasons({ _name_or_path: 'x', unsloth_version: '2024.9', torch_dtype: 'bfloat16',
        transformers_version: '4.40', attention_dropout: 0.0, resid_pdrop: 0.1, use_cache: true,
        initializer_range: 0.02, pad_token_id: 0, temperature: 0.7 }).length === 0);
    for (const [key, bad, good] of [['qkv_bias', true, false], ['use_mrope', true, false], ['mlp_bias', true, false],
        ['hidden_act', 'gelu', 'silu'], ['rope_interleaved', true, false], ['attn_output_gate', false, true],
        ['output_gate_type', 'sigmoid', 'swish'], ['mtp_use_dedicated_embeddings', true, false],
        ['no_rope_layers', [1, 0], [1, 1]], ['is_encoder_decoder', true, false]]) {
        ok(`${key}: only the implemented value`, reasons({ [key]: bad }).length === 1
            && reasons({ [key]: good }).length === 0, `${reasons({ [key]: bad })} / ${reasons({ [key]: good })}`);
    }
    ok('a context length under another name, and exporter notes, pass', reasons({ max_sequence_length: 4096, seq_length: 8,
        max_seq_len: 8, name_or_path: 'x/y', modification_notice: 'changed', unsloth_fixed_mtp: true }).length === 0);
    ok('a window that is switched off passes', reasons({ sliding_window: 4096, use_sliding_window: false, max_window_layers: 28 }).length === 0);
    ok('a window in use is one reason, not three', names(reasons({ sliding_window: 64, use_sliding_window: true, max_window_layers: 2 }), /sliding_window=64/));
    ok('an interval without its list is refused', names(reasons({ no_rope_layer_interval: 4 }), /no_rope_layer_interval/));
    ok('model code inside the repo is refused', names(reasons({ auto_map: { AutoConfig: 'x.Y' } }), /auto_map/));
    ok('an unknown key inside rope_parameters', names(reasons({ rope_parameters: { rope_theta: 1e4, attn_factor: 0.9 } }),
        /rope_parameters\.attn_factor/));
    ok('a RoPE scheme without a kernel', names(reasons({ rope_scaling: { type: 'linear', factor: 4 } }), /rope_type 'linear'/));
    const composite = { model_type: 'qwen3_5', vision_config: { depth: 2 }, image_token_id: 5,
                        text_config: { ...llama, model_type: 'qwen3_5_text' } };
    ok('a composite config may repeat the text settings at the top',
        checkConfig({ ...composite, eos_token_id: [5, 6], bos_token_id: 1, hidden_size: 64, mtp_num_hidden_layers: 1,
                      rope_parameters: { rope_theta: 1e4 } }).length === 0);
    ok('a composite config: the text model is what is read', checkConfig(composite).length === 0
        && names(checkConfig({ ...composite, projector_type: 'mlp' }), /projector_type/)
        && names(checkConfig({ ...composite, text_config: { ...composite.text_config, odd: 1 } }), /config sets odd/));

    // What a config leaves out is the model class's default, per family.
    const filled = withDefaults(llama);
    ok('a verified family gets its class defaults', filled.errors.length === 0 && filled.cfg.rms_norm_eps === 1e-6
        && filled.cfg.max_position_embeddings === 2048 && filled.cfg.eos_token_id === 2);
    ok('a value in the config wins, an explicit null does not',
        withDefaults({ ...llama, rms_norm_eps: 1e-5 }).cfg.rms_norm_eps === 1e-5
        && withDefaults({ ...llama, rms_norm_eps: null }).cfg.rms_norm_eps === 1e-6);
    const other = withDefaults({ ...llama, model_type: 'mistral' });
    ok('another family must state them', other.errors.length === 4 && /leaves out rms_norm_eps/.test(other.errors[0]),
        other.errors.join('; '));
    ok('and passes when it does', withDefaults({ ...llama, model_type: 'mistral', rms_norm_eps: 1e-5,
        max_position_embeddings: 4096, num_key_value_heads: 4, rope_theta: 1e4 }).errors.length === 0);

    // Real configs from the hub, judged from the config alone.
    const dir = new URL('./fixtures/hf-configs/', import.meta.url).pathname;
    const verdict = (file) => {
        const cfg = JSON.parse(fs.readFileSync(path.join(dir, file), 'utf8'));
        return [...checkConfig(cfg), ...withDefaults(cfg.text_config ?? cfg).errors];
    };
    for (const file of ['SmolLM2-135M', 'Meta-Llama-3.1-8B-Instruct', 'Llama-3.2-1B-Instruct', 'Qwen3-0.6B', 'Qwen3-30B-A3B',
                        'Qwen3-Next-80B-A3B-Instruct', 'Qwen3.5-4B', 'Qwen3.8-27B']) {
        const errs = verdict(`${file}.json`);
        ok(`${file} passes`, errs.length === 0, errs.join('; '));
    }
    for (const [file, re] of [['SmolLM3-3B', /no_rope_layers/], ['gemma-2-2b-it', /attn_logit_softcapping/],
                              ['Phi-3-mini-4k-instruct', /auto_map/], ['deepseek-coder-1.3b-instruct', /rope_type 'linear'/]]) {
        const errs = verdict(`${file}.json`);
        ok(`${file} is refused`, errs.some((e) => re.test(e)), errs.join('; '));
    }
    // These two are refused later, by their weights and tokenizer; the config
    // alone has nothing against them.
    for (const file of ['Qwen2.5-0.5B-Instruct', 'Mistral-7B-Instruct-v0.3']) {
        ok(`${file}: nothing in the config`, verdict(`${file}.json`).length === 0, verdict(`${file}.json`).join('; '));
    }
}

// --- over HTTP, against a stand-in for the hub ---

// Serves the fixtures the way huggingface.co does: /api/models/<id>/revision/<rev>
// lists the repo, /<id>/resolve/<rev>/<path> answers small files directly and
// redirects a safetensors file to a signed URL, which honours Range and stops
// working when `expire()` is called.
function hub(repos) {
    const stats = { resolve: 0, cdn: 0, notFound: 0, cdnBytes: 0, cdnAuth: 0, hubAuth: 0, tokenizerAuth: 0 };
    const allowed = (repo, req) => !repo.gated || req.headers.authorization === 'Bearer secret';
    let epoch = 0;
    const server = createServer((req, res) => {
        const url = new URL(req.url, 'http://x');
        const send = (code, body, headers = {}) => { res.writeHead(code, headers); res.end(body); };
        let m;
        if ((m = /^\/api\/models\/([^/]+\/[^/]+)\/revision\/(.+)$/.exec(url.pathname))) {
            const repo = repos[m[1]];
            if (!repo) return send(404, 'no repo');
            // The hub describes a gated repo to anyone; its files are what it withholds.
            return send(200, JSON.stringify({ sha: 'c0ffee', gated: repo.gated ? 'manual' : false,
                tags: repo.tags ?? [], library_name: repo.library ?? null,
                siblings: fs.readdirSync(repo.dir).map((f) => ({ rfilename: f })) }));
        }
        if ((m = /^\/([^/]+\/[^/]+)\/resolve\/([^/]+)\/(.+)$/.exec(url.pathname))) {
            const repo = repos[m[1]];
            if (!repo) return send(404, 'no repo');
            if (!allowed(repo, req)) return send(401, 'gated');
            if (req.headers.authorization) { stats.hubAuth++; if (m[3] === 'tokenizer.json') stats.tokenizerAuth++; }
            if (m[2] !== 'c0ffee') { stats.unpinned = (stats.unpinned ?? 0) + 1; }
            const file = path.join(repo.dir, m[3]);
            if (!fs.existsSync(file)) { stats.notFound++; return send(404, 'no file'); }
            stats.resolve++;
            if (m[3].endsWith('.safetensors')) {
                return send(302, '', { location: `/cdn/${m[1]}/${m[3]}?sig=${epoch}`, 'cache-control': 'no-store' });
            }
            return send(200, fs.readFileSync(file));
        }
        if ((m = /^\/cdn\/([^/]+\/[^/]+)\/(.+)$/.exec(url.pathname))) {
            if (Number(url.searchParams.get('sig')) !== epoch) return send(403, 'signature expired');
            stats.cdn++;
            if (req.headers.authorization) stats.cdnAuth++;
            const data = fs.readFileSync(path.join(repos[m[1]].dir, m[2]));
            const r = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range ?? '');
            if (!r) return send(200, data);
            const from = Number(r[1]), to = Math.min(Number(r[2]), data.length - 1);
            stats.cdnBytes += to - from + 1;
            return send(206, data.subarray(from, to + 1),
                { 'content-range': `bytes ${from}-${to}/${data.length}` });
        }
        // The same checkpoints as plain directories, for the raw: provider.
        if ((m = /^\/raw\/([^/]+\/[^/]+)\/(.+)$/.exec(url.pathname))) {
            const file = repos[m[1]] && path.join(repos[m[1]].dir, m[2]);
            if (!file || !fs.existsSync(file)) return send(404, 'no file');
            stats.raw = (stats.raw ?? 0) + 1;
            const data = fs.readFileSync(file);
            const r = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range ?? '');
            if (!r) return send(200, data);
            const from = Number(r[1]), to = Math.min(Number(r[2]), data.length - 1);
            return send(206, data.subarray(from, to + 1), { 'content-range': `bytes ${from}-${to}/${data.length}` });
        }
        send(404, 'unknown');
    });
    return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve({
        url: `http://127.0.0.1:${server.address().port}`, stats,
        expire: () => { epoch++; },
        close: () => new Promise((r) => server.close(r)),
    })));
}

console.log('over HTTP');
{
    // A tokenizer the client accepts, so the model opens without the escape hatch.
    for (const dir of [fixtures.llama, fixtures['qwen3-moe'], fixtures.qwen2]) {
        fs.writeFileSync(path.join(dir, 'tokenizer.json'), JSON.stringify({
            model: { type: 'BPE', vocab: { a: 0, '<|im_end|>': 5 }, merges: [] },
            pre_tokenizer: { type: 'ByteLevel' },
            added_tokens: [{ id: 5, content: '<|im_end|>' }] }));
        fs.writeFileSync(path.join(dir, 'tokenizer_config.json'), JSON.stringify({
            eos_token: '<|im_end|>',
            chat_template: '{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}' }));
    }
    const copies = { gguf: path.join(tmp, 'gguf'), mlx: path.join(tmp, 'mlx') };
    fs.mkdirSync(copies.gguf);
    fs.writeFileSync(path.join(copies.gguf, 'model-Q4_K_M.gguf'), 'GGUF');
    fs.cpSync(fixtures.llama, copies.mlx, { recursive: true });
    fs.writeFileSync(path.join(copies.mlx, 'config.json'), JSON.stringify({
        ...JSON.parse(fs.readFileSync(path.join(fixtures.llama, 'config.json'), 'utf8')), quantization: { bits: 4, group_size: 64 } }));
    // Inkling-like: quantized safetensors of an architecture the kernels do
    // not have, published with no original to follow.
    copies.newArch = path.join(tmp, 'new-arch');
    fs.cpSync(fixtures.llama, copies.newArch, { recursive: true });
    fs.writeFileSync(path.join(copies.newArch, 'config.json'), JSON.stringify({
        ...JSON.parse(fs.readFileSync(path.join(fixtures.llama, 'config.json'), 'utf8')),
        model_type: 'inkling2_loop', loop_passes: 3, quantization_config: { quant_method: 'modelopt', quant_algo: 'NVFP4' } }));
    const h = await hub({
        'test/llama': { dir: fixtures.llama },
        'test/new-arch-NVFP4': { dir: copies.newArch },
        'test/moe': { dir: fixtures['qwen3-moe'] },
        'test/gated': { dir: fixtures.llama, gated: true },
        'test/bad': { dir: path.join(tmp, 'biased') },
        // Copies: GGUF-only, a re-quantized MLX export, and ones that lead nowhere.
        'test/llama-GGUF': { dir: copies.gguf, tags: ['gguf', 'base_model:test/llama', 'base_model:quantized:test/llama'] },
        'test/llama-4bit': { dir: copies.mlx, tags: ['mlx', 'base_model:test/llama'], library: 'mlx' },
        'test/moe-GGUF': { dir: copies.gguf },
        'test/tuned-GGUF': { dir: copies.gguf, tags: ['base_model:test/llama', 'base_model:finetune:test/llama'] },
        'test/orphan': { dir: copies.gguf },
        'test/gated-GGUF': { dir: copies.gguf, tags: ['base_model:quantized:test/gated'] },
        'test/a-GGUF': { dir: copies.gguf, tags: ['base_model:quantized:test/b-GGUF'] },
        'test/b-GGUF': { dir: copies.gguf, tags: ['base_model:quantized:test/c-GGUF'] },
        'test/c-GGUF': { dir: copies.gguf, tags: ['base_model:quantized:test/d-GGUF'] },
        'test/d-GGUF': { dir: copies.gguf, tags: ['base_model:quantized:test/llama-GGUF'] },
    });
    setHub(h.url);
    try {
        const want = golden.llama.q8;
        const manifest = await loadManifest('hf:test/llama');
        const expect = { ...want.manifest, chat_format: 'chatml', eos_token_id: 5 };
        ok('loadManifest writes the manifest from the repo', same(canon(manifest), expect));
        ok('the chat template and its end token are read from the tokenizer files',
            manifest.chat_format === 'chatml' && manifest.eos_token_id === 5 && manifest.model === 'test/llama');
        ok('the revision is pinned to the commit main names', !h.stats.unpinned, `${h.stats.unpinned} unpinned reads`);
        ok('no request for a file the listing does not have', h.stats.notFound === 0, `${h.stats.notFound} 404s`);

        const resolved = h.stats.resolve;
        const block = await loadFile('hf:test/llama', 'block_01.bin');
        ok('loadFile converts a block to the golden bytes', sha(block) === want.files['block_01.bin']);
        const head = await loadFile('hf:test/llama', 'lm_head.bin');
        ok('and the untied head', sha(head) === want.files['lm_head.bin']);
        ok('a shard is resolved once, then read from its signed URL', h.stats.resolve - resolved <= 2,
            `${h.stats.resolve - resolved} resolves for ${h.stats.cdn} ranges`);

        h.expire();
        const again = await loadFile('hf:test/llama', 'block_00.bin');
        ok('an expired signed URL is resolved again', sha(again) === want.files['block_00.bin']);

        const moe = golden['qwen3-moe'].q8;
        const m = await loadManifest('hf:test/moe:q8');
        const desc = m.experts.block_00;
        const chunks = [];
        let last = -1;
        await loadFileInto('hf:test/moe:q8', desc.file, (at, bytes) => {
            if (at !== (last < 0 ? 0 : last)) throw new Error(`sink called at ${at}, expected ${last}`);
            chunks.push(Buffer.from(bytes));
            last = at + bytes.byteLength;
        }, { bytes: desc.size });
        ok('loadFileInto streams an experts file in order', sha(Buffer.concat(chunks)) === moe.files[desc.file]);
        const tail = [];
        await loadFileInto('hf:test/moe:q8', desc.file, (at, bytes) => { tail.push(Buffer.from(bytes)); },
            { bytes: desc.size, from: 2 * desc.record_bytes });
        ok('and resumes from an offset', Buffer.compare(Buffer.concat(tail),
            Buffer.concat(chunks).subarray(2 * desc.record_bytes)) === 0);

        const f16 = await loadManifest('hf:test/llama:f16');
        ok('the dtype in the reference picks the build', f16.dtype === 'f16'
            && sha(await loadFile('hf:test/llama:f16', 'client.bin')) === golden.llama.f16.files['client.bin']);

        const refuse = async (ref, re, label) => {
            try { await loadManifest(ref); ok(label, false, 'opened'); }
            catch (e) { ok(label, re.test(e.message) && e.permanent === true, e.message); }
        };
        await refuse('hf:test/gated', /gated|access token/, 'a gated repo is refused with the reason');
        await refuse('hf:test/bad', /q_proj\.bias/, 'an unsupported model is refused with the reason');
        await refuse('hf:test/missing', /404/, 'a repo that does not exist');

        console.log('sources: one interface over every place weights come from');
        ok('a URL is not a source; hf: and raw: are', !isSource('/weights/x') && !isSource('https://h/x')
            && schemeOf('hf:a/b') === 'hf' && schemeOf('raw:https://h/x') === 'raw' && !isSource('s3:bucket/x'));
        ok('pinned means a commit, or a fingerprint', !isPinned('hf:a/b') && !isPinned('hf:a/b@main:q8')
            && isPinned(`hf:a/b@${'0'.repeat(40)}`) && !isPinned('raw:https://h/x:q8') && isPinned('raw:https://h/x@0123456789abcdef:q8')
            && isPinned('/weights/x'));
        const viaHf = await openSource('hf:test/llama');
        ok('an hf: source: pinned reference, manifest, tokenizer, chat template',
            viaHf.ref === 'hf:test/llama@c0ffee:q8' && (await viaHf.manifest()).model === 'test/llama'
            && (await viaHf.tokenizer()).model.type === 'BPE' && /im_start/.test(await viaHf.chat()) && viaHf.notice === null);
        ok('a re-upload opened as a source carries the notice', /only GGUF/.test((await openSource('hf:test/llama-GGUF')).notice));

        const rawUrl = `${h.url}/raw/test/llama`;
        const viaRaw = await openSource(`raw:${rawUrl}:q8`);
        const print = /@([0-9a-f]{16}):q8$/.exec(viaRaw.ref)?.[1];
        ok('a raw: source pins itself with a fingerprint', Boolean(print) && viaRaw.ref === `raw:${rawUrl}@${print}:q8`
            && isPinned(viaRaw.ref) && sourceName(viaRaw.ref) === 'llama');
        ok('and converts to the same bytes as the hub provider', sha(await viaRaw.buffer('block_01.bin')) === want.files['block_01.bin']
            && same(canon(await viaRaw.manifest()), { ...want.manifest, chat_format: 'chatml', eos_token_id: 5 }));
        ok('the loader reads either through the same calls',
            sha(await loadFile(viaRaw.ref, 'lm_head.bin')) === want.files['lm_head.bin']
            && (await loadManifest(viaRaw.ref)).model === 'llama');
        ok('a fingerprint that no longer matches is refused',
            await openSource(`raw:${rawUrl}@0123456789abcdef:q8`).then(() => false, (e) => /has changed since/.test(e.message) && e.permanent));
        ok('a URL with no checkpoint is refused', await openSource(`raw:${h.url}/raw/test/none`).then(() => false, (e) => /no config\.json/.test(e.message)));
        registerSource('mem', { pinned: () => true, name: () => 'mem', open: async (ref) => ({ ref, notice: null, warnings: [],
            manifest: async () => ({ model: 'from-memory' }), buffer: async () => new ArrayBuffer(4) }) });
        ok('a new provider is one registration', isSource('mem:x') && (await loadManifest('mem:x')).model === 'from-memory'
            && (await loadFile('mem:x', 'a.bin')).byteLength === 4);

        console.log('re-uploads lead to their original');
        const viaGguf = await hfModel('hf:test/llama-GGUF');
        ok('a GGUF-only repo opens the model its tag says it was quantized from',
            viaGguf.manifest.model === 'test/llama' && viaGguf.redirect.from === 'test/llama-GGUF'
            && viaGguf.redirect.to === 'test/llama' && /only GGUF/.test(viaGguf.redirect.why)
            && sha(await viaGguf.buffer('block_00.bin')) === want.files['block_00.bin']);
        ok('the reference handed on is the original, pinned', viaGguf.ref === 'hf:test/llama@c0ffee:q8');
        const viaMlx = await hfModel('hf:test/llama-4bit:f32');
        ok('a quantized safetensors copy does too, by its untyped tag',
            viaMlx.manifest.model === 'test/llama' && /already quantized/.test(viaMlx.redirect.why) && viaMlx.manifest.dtype === 'f32');
        const byName = await hfModel('hf:test/moe-GGUF');
        ok('with no tag, the name without its suffix is tried', byName.manifest.model === 'test/moe' && /its name/.test(byName.redirect.why));
        ok('an ordinary repo is not redirected', (await hfModel('hf:test/llama')).redirect === null);
        await refuse('hf:test/tuned-GGUF', /only GGUF.*does not exist|names no original/, 'a fine-tune is not followed to the model it was tuned from');
        await refuse('hf:test/orphan', /only GGUF.*names no original/, 'a copy with no original is refused');
        await refuse('hf:test/a-GGUF', /did not reach a readable model in 3 steps/, 'a chain of copies ends');

        console.log('refusals carry a verdict');
        const caught = (ref) => hfModel(ref).then(() => null, (e) => e);
        const orphanArch = await caught('hf:test/new-arch-NVFP4');
        ok('a copy with no original still lists what its config says',
            orphanArch.reasons.length > 1 && /names no original|does not exist/.test(orphanArch.reasons[0])
            && orphanArch.reasons.some((r) => /loop_passes/.test(r))
            && !orphanArch.reasons.slice(1).some((r) => /quantization_config/.test(r)), orphanArch.reasons.join(' | '));
        ok('and its headline names the format, and that the architecture is new too',
            orphanArch.verdict.kind === 'format' && /in NVFP4/.test(orphanArch.verdict.title)
            && /inkling2_loop.*not supported/.test(orphanArch.verdict.also), JSON.stringify(orphanArch.verdict));
        const gguf = await caught('hf:test/orphan');
        ok('a GGUF-only copy with no original reads as a format', gguf.verdict.kind === 'format'
            && /as GGUF/.test(gguf.verdict.title), JSON.stringify(gguf.verdict));
        const bad = await caught('hf:test/bad');
        ok('a known family with a setting the kernels lack is a variant', bad.verdict.kind === 'variant'
            && /Llama/.test(bad.verdict.title) && bad.info?.files?.length > 0, JSON.stringify(bad.verdict));
        ok('the cheap check passes a model that runs', (await quickCheck('test/llama')).ok === true);
        const qc = {};
        for (const r of ['test/llama-GGUF', 'test/new-arch-NVFP4', 'test/missing']) qc[r] = (await quickCheck(r)).ok;
        ok('and not a copy, a model the config refuses, or one that is not there', !Object.values(qc).some(Boolean), JSON.stringify(qc));
        ok('it cannot see the tensors: a bad bias passes it, and Use runs the full check',
            (await quickCheck('test/bad')).ok === true);
        await refuse('hf:test/gated-GGUF', /access token/, 'a copy of a gated model says the original needs a token');

        console.log('access tokens');
        try { await loadManifest('hf:test/gated'); } catch (e) {
            ok('without one, a gated repo says it needs a token', /needs a HuggingFace access token/.test(e.message), e.message);
        }
        setToken('wrong');
        try { await loadManifest('hf:test/gated'); ok('a refused token', false); } catch (e) {
            ok('a refused token says so, and why it might be', /token was refused.*licence/.test(e.message), e.message);
        }
        setToken('secret');
        const hubBefore = h.stats.hubAuth;
        const gm = await loadManifest('hf:test/gated');
        ok('with setToken, a gated repo opens through the loader', gm.model === 'test/gated'
            && sha(await loadFile('hf:test/gated', 'block_00.bin')) === want.files['block_00.bin']);
        ok('the token went to the hub', h.stats.hubAuth > hubBefore);
        ok('and never to the signed CDN URL', h.stats.cdn > 0 && h.stats.cdnAuth === 0, `${h.stats.cdnAuth} of ${h.stats.cdn}`);
        // The tokenizer is read through the opened model: authorised, and from the original.
        await tokenizer.load('hf:test/gated').catch(() => {});
        ok('the tokenizer request is authorised too', h.stats.tokenizerAuth > 0);
        const viaGated = await hfModel('hf:test/gated-GGUF');
        ok('a copy of a gated model opens once there is a token', viaGated.manifest.model === 'test/gated');
        setToken(null);
        const info = await httpRepo('test/gated', { token: 'secret' }).info();
        const gated = await openModel(httpRepo('test/gated', { revision: info.sha, token: 'secret', files: info.files }),
            { dtype: 'q8' });
        ok('a token passed to one repo opens it without the global one', gated.errors.length === 0
            && sha(await gated.buffer('block_00.bin')) === want.files['block_00.bin']);

        // A caller that stores the bytes itself (the OPFS expert store) asks
        // for no cached copy: one file on disk, not two.
        const made = [];
        const spy = { open: async () => null, create: async (key, name) => { made.push(name);
            return { write: async () => {}, close: async () => {}, abort: async () => {} }; } };
        const li = await httpRepo('test/llama').info();
        const cached = await openModel(httpRepo('test/llama', { revision: li.sha, files: li.files }), { cache: spy });
        const size = cached.files['block_00.bin'].size;
        for await (const _ of cached.stream('block_00.bin', { from: 0, to: size, keep: false })) { /* drain */ }
        ok('keep: false streams a whole file without caching it', made.length === 0, made.join(','));
        for await (const _ of cached.stream('block_00.bin', { from: 0, to: size })) { /* drain */ }
        ok('and by default a whole file is cached', made.length === 1 && made[0] === 'block_00.bin', made.join(','));

        // One block costs that block's tensors, not the checkpoint.
        const fresh = await openModel(httpRepo('test/llama', { revision: 'c0ffee' }), { dtype: 'q8' });
        const before = h.stats.cdnBytes;
        await fresh.buffer('block_00.bin');
        // bf16 bytes of one block: two norms, q and o, k and v (GQA), the FFN.
        const block0 = 2 * (2 * 72 + 2 * 72 * 72 + 2 * 36 * 72 + 3 * 72 * 136);
        ok("loading one block reads only that block's tensors", h.stats.cdnBytes - before === block0,
            `${h.stats.cdnBytes - before} bytes, block is ${block0}`);
        ok('Shards.read counts the same', fresh.shards.read === block0);

        console.log('the converted-file cache');
        const cache = diskCache(path.join(tmp, 'cache'));
        const open = () => openModel(httpRepo('test/llama', { revision: 'c0ffee' }), { dtype: 'q8', cache });
        const cold = await open();
        const coldBlock = await cold.buffer('block_00.bin');
        const warm = await open();
        const sent = h.stats.cdnBytes;
        const warmBlock = await warm.buffer('block_00.bin');
        ok('a second load reads the converted file and asks the hub for no weights',
            h.stats.cdnBytes === sent && sha(warmBlock) === want.files['block_00.bin'] && sha(coldBlock) === sha(warmBlock),
            `${h.stats.cdnBytes - sent} bytes`);
        const entry = warm.manifest.files['block_00.bin'][3];
        const slice = new Uint8Array(await warm.buffer('block_00.bin', null, { from: entry.offset + 3, to: entry.offset + 999 }));
        ok('a range of a cached file comes from the cache', h.stats.cdnBytes === sent
            && Buffer.compare(slice, new Uint8Array(warmBlock).subarray(entry.offset + 3, entry.offset + 999)) === 0);
        await warm.buffer('client.bin', null, { from: 0, to: 64 });
        const listing = () => fs.readdirSync(cache.root).flatMap((d) => fs.readdirSync(path.join(cache.root, d)));
        ok('a partial read caches nothing', same(listing().sort(), ['KEY', 'block_00.bin']), `${listing()}`);
        const it = warm.stream('lm_head.bin')[Symbol.asyncIterator]();
        await it.next();
        await it.return();
        ok('a load abandoned midway leaves no file', same(listing().sort(), ['KEY', 'block_00.bin']), `${listing()}`);
        const other = await openModel(httpRepo('test/llama', { revision: 'c0ffee' }), { dtype: 'f32', cache });
        ok('another dtype is another key', sha(await other.buffer('block_00.bin')) === golden.llama.f32.files['block_00.bin']
            && fs.readdirSync(cache.root).length === 2);
        ok('the key names repo, commit, dtype and converter version',
            listing().includes('KEY') && fs.readdirSync(cache.root).some((d) =>
                fs.readFileSync(path.join(cache.root, d, 'KEY'), 'utf8').trim() === `test/llama@c0ffee:q8:c${CONVERT_VERSION}`));

        console.log('the cache has a budget');
        ok('the oldest models go first, until the rest fits', same(evictions(
            [{ key: 'a', bytes: 40, used: 3 }, { key: 'b', bytes: 40, used: 1 }, { key: 'c', bytes: 40, used: 2 }], 90), ['b']));
        ok('the model being written is never dropped', same(evictions(
            [{ key: 'a', bytes: 500, used: 1 }, { key: 'b', bytes: 40, used: 2 }], 100, 'a'), ['b']));
        ok('under budget nothing goes', evictions([{ key: 'a', bytes: 10, used: 1 }], 100).length === 0);
        const small = diskCache(path.join(tmp, 'cache-small'), { budget: 60000 });
        const m1 = await openModel(httpRepo('test/llama', { revision: 'c0ffee' }), { dtype: 'q8', cache: small });
        await m1.buffer('block_00.bin');
        await new Promise((r) => setTimeout(r, 20));
        const m2 = await openModel(httpRepo('test/moe', { revision: 'c0ffee' }), { dtype: 'q8', cache: small });
        await m2.buffer('block_00.bin');
        const u1 = await small.usage();
        ok('two small models fit', u1.models === 2 && u1.bytes > 0 && u1.budget === 60000, JSON.stringify(u1));
        const m3 = await openModel(httpRepo('test/llama', { revision: 'c0ffee' }), { dtype: 'f32', cache: small });
        await m3.buffer('block_00.bin');
        const keys = fs.readdirSync(small.root).map((d) => fs.readFileSync(path.join(small.root, d, 'KEY'), 'utf8').trim());
        ok('a third pushes out the least recently used', !keys.some((k) => k.startsWith('test/llama@c0ffee:q8'))
            && keys.some((k) => k.startsWith('test/llama@c0ffee:f32')), keys.join(' | '));
    } finally {
        setHub(null);
        await h.close();
    }
}

console.log('verdicts: what a refusal says, and what to offer instead');
{
    const eq = (name, got, want) => ok(name, JSON.stringify(got) === JSON.stringify(want),
        `got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);
    const llama = { model_type: 'llama' };
    eq('gated comes first', headline({ config: llama, reasons: ['the repository is gated or private; reading it needs a HuggingFace access token'] }).kind, 'access');
    const drafter = headline({ config: { model_type: 'qwen3', num_hidden_layers: 5, num_target_layers: 36, block_size: 7 },
                               reasons: ['config sets block_size (7)'] });
    ok('a drafting head that calls itself qwen3 is not a chat model', drafter.kind === 'not-chat'
        && /drafting head/.test(drafter.title) && /model it was made for/.test(drafter.detail), JSON.stringify(drafter));
    const arch = headline({ config: { model_type: 'deepseek_v4' }, reasons: ['x'] });
    ok('an unknown family is a new architecture, with its dossier', arch.kind === 'architecture'
        && /deepseek_v4/.test(arch.title) && /clamped SwiGLU/.test(arch.detail), JSON.stringify(arch));
    const composite = headline({ config: { model_type: 'x_vl', text_config: { model_type: 'mystery_text' } }, reasons: ['x'] });
    ok('a composite config is judged by its text model', composite.kind === 'architecture' && /mystery_text/.test(composite.title));
    eq('an adapter repo has no config, only adapter_config.json', notChat({ files: ['adapter_config.json'] }), 'an adapter (LoRA) for another model');
    eq('encoder-decoders are not chat models', notChat({ config: { model_type: 't5' } }), 'an encoder-decoder model');
    eq('MLX quantization reads as bits', formatOf({ quantization: { bits: 4 } }), '4-bit MLX');
    eq('quant_algo before quant_method', formatOf({ quantization_config: { quant_method: 'modelopt', quant_algo: 'nvfp4' } }), 'NVFP4');

    const list = [
        { id: 'a/small', name: 'small', params: 0.6e9 },
        { id: 'a/mid', name: 'mid', params: 4e9 },
        { id: 'a/moe', name: 'moe', params: 30e9, active: 3e9 },
        { id: 'a/big', name: 'big', params: 32e9 },
        { id: 'a/huge', name: 'huge', params: 80e9, active: 3e9 },
    ];
    eq('the closest sizes, on a log scale', suggest({ id: 'x/y', params: 5e9 }, list).map((p) => p.id), ['a/mid', 'a/big', 'a/small']);
    eq('a MoE model is offered MoE models first', suggest({ id: 'x/y', params: 35e9, moe: true }, list, 2).map((p) => p.id), ['a/moe', 'a/huge']);
    eq('the failed model itself is never offered', suggest({ id: 'a/mid', params: 4e9 }, list, 1).map((p) => p.id), ['a/small']);
    const withRel = suggest({ id: 'x/y', params: 4e9, related: [{ id: 'org/base', name: 'base' }] }, list);
    ok('related models come first, marked, and the list stays at 3',
        withRel.length === 3 && withRel[0].id === 'org/base' && withRel[0].by === 'related' && withRel[1].by === 'size');
    eq('with no size known, the list\'s own order', suggest({ id: 'x/y' }, list, 2).map((p) => p.id), ['a/small', 'a/mid']);
    const kg = [{ id: 'Q/Qwen3-4B', name: 'Qwen3-4B', params: 4e9 }, { id: 'Q/Qwen3-4B-Instruct-2507', name: 'Qwen3-4B-Instruct-2507', params: 4e9 },
                { id: 'Q/Qwen3-1.7B', name: 'Qwen3-1.7B', params: 1.7e9 }];
    const drafted = suggest({ id: 'deepseek-ai/dspark_qwen3_4b_block7', params: 1.7e9 }, kg);
    ok('a model the id names comes before sizes: a drafter gets the model it was made for',
        drafted[0].id === 'Q/Qwen3-4B' && drafted[0].by === 'named' && drafted[1].id === 'Q/Qwen3-1.7B', JSON.stringify(drafted));
    eq('the longest name it spells out wins', suggest({ id: 'x/Qwen3-4B-Instruct-2507-AWQ' }, kg, 1).map((p) => p.id), ['Q/Qwen3-4B-Instruct-2507']);
    const known = new Set(['Q/Qwen3-4B']);
    eq('search badges, from tags alone', [
        badge({ id: 'Q/Qwen3-4B' }, known).kind,
        badge({ id: 'Q/Qwen3-30B-A3B', tags: ['safetensors', 'qwen3_moe'] }, known).kind,
        badge({ id: 'Q/X-FP8', tags: ['safetensors', 'qwen3_moe', 'fp8', 'base_model:quantized:Q/X'] }, known).original,
        badge({ id: 'u/X-GGUF', tags: ['gguf', 'qwen3'] }, known).kind,
        badge({ id: 'd/V3', tags: ['safetensors', 'deepseek_v3'] }, known).kind,
        badge({ id: 'd/V3-FP8', tags: ['safetensors', 'deepseek_v3', 'fp8', 'base_model:quantized:d/V3'] }, known).kind,
        // DeepSeek V4.1 is published only as FP8/MXFP4, which ingest reads as it is.
        badge({ id: 'deepseek-ai/DeepSeek-V4.1-Flash-1214', tags: ['transformers', 'safetensors', 'deepseek_v41',
            'text-generation', '8-bit', 'fp8'] }, known).kind,
        badge({ id: 'u/V41-GGUF', tags: ['gguf', 'deepseek_v41'] }, known).kind,
    ], ['runs', 'likely', 'Q/X', 'no', 'no', 'no', 'likely', 'no']);
    eq('typed words match known-good ids, any case or separator',
        matchKnown('qwen3 30b', [{ id: 'Q/Qwen3-30B-A3B' }, { id: 'Q/Qwen3-4B' }, { id: 'Q/Qwen2.5-30B' }]).map((e) => e.id), ['Q/Qwen3-30B-A3B']);
    eq('download counts', [countLabel(1_120_000), countLabel(90_400), countLabel(980), countLabel(0)], ['1.1M', '90K', '980', '']);
    eq('labels', [paramsLabel(list[0]), paramsLabel(list[2]), paramsLabel({ params: 15e9 })], ['0.6B', '30B · 3B active', '15B']);
}

console.log('security: bounded headers, PLE reads, HTTP 200 fallback, path traversal & SSRF');
{
    const makeSafetensors = (headerObj, dataBytes = 0) => {
        const json = Buffer.from(JSON.stringify(headerObj));
        const head = Buffer.alloc(8);
        head.writeBigUInt64LE(BigInt(json.length));
        return Buffer.concat([head, json, Buffer.alloc(dataBytes)]);
    };

    // 1. Shards.open() concurrency limit, shard count cap, per-header cap, cumulative header cap
    {
        const shardCount = 20;
        const weight_map = {};
        const files = {};
        for (let i = 0; i < shardCount; i++) {
            const p = `model-${String(i).padStart(5, '0')}.safetensors`;
            weight_map[`t_${i}`] = p;
            files[p] = makeSafetensors({ [`t_${i}`]: { dtype: 'F32', shape: [1], data_offsets: [0, 4] } }, 4);
        }
        let inFlight = 0, peak = 0;
        const mockRepo = {
            async json(p) { return p === 'model.safetensors.index.json' ? { weight_map } : null; },
            async range(p, from, to) {
                inFlight++;
                peak = Math.max(peak, inFlight);
                await new Promise((r) => setTimeout(r, 5));
                inFlight--;
                return new Uint8Array(files[p].subarray(from, to + 1));
            },
        };
        const s = await Shards.open(mockRepo);
        ok('Shards.open bounds header concurrency (peak <= 6)', s.tensors.size === shardCount && peak <= 6, `peak=${peak}`);
    }
    {
        const weight_map = {};
        for (let i = 0; i <= MAX_SHARDS; i++) weight_map[`t_${i}`] = `shard-${i}.safetensors`;
        let rangeCalls = 0;
        const tooManyRepo = {
            async json() { return { weight_map }; },
            async range() { rangeCalls++; return new Uint8Array(0); },
        };
        const err = await Shards.open(tooManyRepo).then(() => null, (e) => e);
        ok('Shards.open rejects shard count exceeding MAX_SHARDS before fetching ranges',
            Boolean(err) && err.permanent === true && rangeCalls === 0, err?.message);
    }
    {
        const huge = Buffer.alloc(16);
        huge.writeBigUInt64LE(BigInt(HEADER_MAX + 1));
        let calls = 0;
        const hugeRepo = {
            async range() { calls++; return new Uint8Array(huge); },
        };
        const err = await readHeader(hugeRepo, 'model.safetensors').then(() => null, (e) => e);
        ok('readHeader rejects per-shard header exceeding HEADER_MAX before fetching rest',
            Boolean(err) && err.permanent === true && calls === 1, `${calls} calls: ${err?.message}`);
    }
    {
        // 4 valid shards each with a ~300-byte header; cumulative cap 500 bytes fails on shard 2
        const padHeader = (name) => makeSafetensors({
            __metadata__: { pad: 'x'.repeat(240) },
            [name]: { dtype: 'F32', shape: [1], data_offsets: [0, 4] },
        }, 4);
        const files = {
            's1.safetensors': padHeader('a'),
            's2.safetensors': padHeader('b'),
            's3.safetensors': padHeader('c'),
            's4.safetensors': padHeader('d'),
        };
        const cumRepo = {
            async json() { return { weight_map: { a: 's1.safetensors', b: 's2.safetensors', c: 's3.safetensors', d: 's4.safetensors' } }; },
            async range(p, from, to) { return new Uint8Array(files[p].subarray(from, to + 1)); },
        };
        const err = await Shards.open(cumRepo, { maxTotalHeaderBytes: 500, concurrency: 1 }).then(() => null, (e) => e);
        ok('Shards.open enforces cumulative header byte budget across shards',
            Boolean(err) && /cumulative/.test(err.message) && err.permanent === true, err?.message);
    }

    // 2. ints() bounds, dtype, alignment & openModel PLE guard
    {
        let fetched = 0;
        const bufRepo = {
            async json() { return null; },
            async range(p, from, to) {
                fetched++;
                return new Uint8Array(to - from + 1);
            },
        };
        const tensors = new Map([
            ['big_i64', { dtype: 'I64', shape: [100000], path: 'model.safetensors', at: 64, bytes: INTS_MAX + 8 }],
            ['bad_align', { dtype: 'I64', shape: [1], path: 'model.safetensors', at: 64, bytes: 10 }],
            ['wrong_dtype', { dtype: 'F32', shape: [4], path: 'model.safetensors', at: 64, bytes: 16 }],
        ]);
        const s = new Shards(bufRepo, tensors);
        const eBig = await s.ints('big_i64').then(() => null, (e) => e);
        const eAlign = await s.ints('bad_align').then(() => null, (e) => e);
        const eType = await s.ints('wrong_dtype').then(() => null, (e) => e);
        ok('ints() rejects oversized, misaligned, and non-integer buffers without fetching bytes',
            Boolean(eBig?.permanent) && Boolean(eAlign?.permanent) && Boolean(eType?.permanent) && fetched === 0,
            `fetched=${fetched}`);
    }
    {
        // openModel() must not read PLE buffers when config/weights are unsupported
        let rangeCalls = 0;
        const pleTensors = new Map([
            ['model.layers.0.ple.ple_embedding.layer_multipliers', { dtype: 'I64', shape: [1000000], path: 'model.safetensors', at: 64, bytes: 8_000_000 }],
            ['model.layers.0.ple.ple_embedding.ngram_heads_offsets', { dtype: 'I32', shape: [2], path: 'model.safetensors', at: 64, bytes: 8 }],
            ['model.layers.0.ple.ple_embedding.ngram_heads_vocab_sizes', { dtype: 'I32', shape: [2], path: 'model.safetensors', at: 64, bytes: 8 }],
        ]);
        const pleRepo = {
            id: 'evil/ple', revision: '0'.repeat(40),
            async json(p) {
                if (p === 'config.json') return { model_type: 'llama', hidden_size: 64, num_hidden_layers: 1, num_attention_heads: 4, vocab_size: 100, intermediate_size: 128, ple_layer_ids: [1] };
                return null;
            },
            async text() { return null; },
            async range() { rangeCalls++; throw new Error('must not fetch PLE buffer on invalid checkpoint'); },
        };
        const res = await openModel(pleRepo, { tokenizer: false, shards: new Shards(pleRepo, pleTensors) });
        ok('openModel() rejects unsupported config before reading PLE buffers',
            res.errors.length > 0 && rangeCalls === 0, `rangeCalls=${rangeCalls}, errors=${res.errors.join('; ')}`);
    }

    // 3. HTTP 200 range fallback & oversized 206 bounds in httpRepo and urlRepo
    {
        let chunksProduced = 0;
        const chunked200Fetch = async () => {
            chunksProduced = 0;
            const body = new ReadableStream({
                pull(controller) {
                    chunksProduced++;
                    const chunk = new Uint8Array(1024);
                    chunk.fill(chunksProduced & 0xff);
                    controller.enqueue(chunk);
                    if (chunksProduced >= 10000) controller.close();
                },
            });
            return new Response(body, { status: 200 });
        };
        const hr = httpRepo('test/stream', { fetch: chunked200Fetch, retries: 0 });
        const gotH = await hr.range('model.safetensors', 1024, 2047);
        const hChunks = chunksProduced;
        ok('httpRepo streams HTTP 200 fallback and cancels after requested range',
            gotH.byteLength === 1024 && gotH[0] === 2 && hChunks <= 4, `len=${gotH.byteLength}, chunks=${hChunks}`);

        const ur = urlRepo('https://models.example/m', { fetch: chunked200Fetch, retries: 0 });
        const gotU = await ur.range('model.safetensors', 1024, 2047);
        const uChunks = chunksProduced;
        ok('urlRepo streams HTTP 200 fallback and cancels after requested range',
            gotU.byteLength === 1024 && gotU[0] === 2 && uChunks <= 4, `len=${gotU.byteLength}, chunks=${uChunks}`);

        let bodyRead = false, cancelled = 0;
        const huge200Fetch = async () => new Response(new ReadableStream({
            pull(c) { bodyRead = true; c.enqueue(new Uint8Array(16)); },
            cancel() { cancelled++; },
        }, { highWaterMark: 0 }), { status: 200, headers: { 'content-length': String(RANGE_200_MAX + 1) } });
        const eH = await httpRepo('test/huge', { fetch: huge200Fetch, retries: 0 }).range('model.safetensors', 0, 15).then(() => null, (e) => e);
        const eU = await urlRepo('https://models.example/m', { fetch: huge200Fetch, retries: 0 }).range('model.safetensors', 0, 15).then(() => null, (e) => e);
        ok('httpRepo and urlRepo reject HTTP 200 with oversized Content-Length before reading body',
            Boolean(eH?.permanent) && Boolean(eU?.permanent) && !bodyRead && cancelled === 2,
            `bodyRead=${bodyRead}, cancelled=${cancelled}, ${eH?.message} | ${eU?.message}`);

        const huge206Fetch = async () => new Response(new Uint8Array(64), {
            status: 206, headers: { 'content-length': '64' },
        });
        const e206 = await urlRepo('https://models.example/m', { fetch: huge206Fetch, retries: 0 }).range('model.safetensors', 0, 15).then(() => null, (e) => e);
        ok('urlRepo rejects HTTP 206 exceeding requested byte count', Boolean(e206?.permanent), e206?.message);
    }

    // 4. Path traversal protection across Shards.open(), dirRepo, httpRepo, urlRepo
    {
        const badPaths = ['../secret.safetensors', '/etc/passwd', 'a/../../b.safetensors', './a.safetensors', 'a\\b.safetensors', 'a?x=1', 'a#frag', 'a\0b'];
        let rejected = 0;
        for (const bad of badPaths) {
            let called = false;
            const r = {
                async json() { return { weight_map: { w: bad } }; },
                async range() { called = true; return new Uint8Array(0); },
            };
            const err = await Shards.open(r).then(() => null, (e) => e);
            if (err && err.permanent && !called) rejected++;
        }
        ok('Shards.open rejects all unsafe shard paths before any range read', rejected === badPaths.length, `${rejected}/${badPaths.length}`);

        const secRoot = path.join(tmp, 'dir-contain');
        const inside = path.join(secRoot, 'model');
        fs.mkdirSync(inside, { recursive: true });
        fs.writeFileSync(path.join(secRoot, 'secret.txt'), 'TOP_SECRET');
        fs.writeFileSync(path.join(inside, '..foo.safetensors'), 'LEGAL');
        fs.symlinkSync(secRoot, path.join(inside, 'escape_dir'));
        const dr = dirRepo(inside);
        try {
            let dirBlocked = 0;
            for (const bad of ['../secret.txt', '/etc/passwd', 'sub/../../secret.txt', 'a\\b', 'escape_dir/secret.txt']) {
                const e1 = await dr.text(bad).then(() => null, (e) => e);
                const e2 = await dr.range(bad, 0, 4).then(() => null, (e) => e);
                if (e1 && e2) dirBlocked++;
            }
            ok('dirRepo blocks path traversal and symlinked-directory escapes in both text/json and range reads',
                dirBlocked === 5, `${dirBlocked}/5`);
            ok('dirRepo allows legal filenames starting with two dots (..foo.safetensors)',
                (await dr.text('..foo.safetensors')) === 'LEGAL');
        } finally {
            await dr.close();
        }

        let httpCalled = 0;
        const spyFetch = async () => { httpCalled++; return new Response('ok', { status: 200 }); };
        const hr = httpRepo('org/model', { fetch: spyFetch, token: 'secret-tok', retries: 0 });
        const ur = urlRepo('https://models.example/m', { fetch: spyFetch, retries: 0 });
        const eHr = await hr.range('../evil.safetensors', 0, 8).then(() => null, (e) => e);
        const eHrJ = await hr.json('../../api/whoami').then(() => null, (e) => e);
        const eUr = await ur.range('../evil.safetensors', 0, 8).then(() => null, (e) => e);
        ok('httpRepo and urlRepo reject unsafe paths before issuing HTTP requests',
            Boolean(eHr) && Boolean(eHrJ) && Boolean(eUr) && httpCalled === 0, `httpCalled=${httpCalled}`);
    }

    // 5. Model ref validation, baseModels() tag sanitization, parseRawRef() & redirect SSRF protection
    {
        let badIds = 0;
        for (const bad of ['hf:../..@' + 'a'.repeat(40), 'hf:./a', 'hf:a/..', 'hf:a/b@..', 'hf:a/b@main/../x', 'https://huggingface.co/../..']) {
            try { parseModelRef(bad); } catch { badIds++; }
        }
        ok('parseModelRef rejects . and .. segments in model id and revision', badIds === 6, `${badIds}/6`);

        const parsedBases = baseModels([
            'base_model:quantized:../../api/whoami#',
            'base_model:quantized:org/name?x=1',
            'base_model:../..',
            'base_model:https://evil.com/a/b',
            'base_model:hf:org/name@main',
            'base_model:quantized:org/valid-model',
        ]);
        ok('baseModels filters out injected/malformed tags and keeps only valid model ids',
            parsedBases.length === 1 && parsedBases[0].id === 'org/valid-model', JSON.stringify(parsedBases));
        ok('strippedName never emits invalid traversal ids', strippedName('org/..-GGUF') === null && strippedName('org/.-GGUF') === null);

        // Ensure resolveModel never sends HF_TOKEN to an injected base_model tag path
        const requestedUrls = [];
        const injectedFetch = async (u, init) => {
            requestedUrls.push({ url: String(u), auth: init?.headers?.Authorization ?? null });
            if (String(u).endsWith('/api/models/evil/copy/revision/main')) {
                return new Response(JSON.stringify({
                    sha: 'a'.repeat(40),
                    siblings: [{ rfilename: 'model.gguf' }],
                    tags: ['gguf', 'base_model:quantized:../../api/whoami-v2#', 'base_model:quantized:../..'],
                }), { status: 200 });
            }
            return new Response('nope', { status: 404 });
        };
        const resErr = await resolveModel('hf:evil/copy', { fetch: injectedFetch, token: 'secret-tok' }).then(() => null, (e) => e);
        ok('resolveModel ignores injected base_model tags and never sends token to traversed endpoints',
            Boolean(resErr) && requestedUrls.length === 1 && !requestedUrls.some((r) => r.url.includes('whoami')),
            JSON.stringify(requestedUrls));

        let badRaw = 0;
        for (const bad of ['raw://evil.com/m', 'raw://', 'raw:///etc/passwd', 'raw:https://models.example/m?x=1', 'raw:https://models.example/m#frag', 'raw:https://models.example/m\\x']) {
            try { parseRawRef(bad); } catch { badRaw++; }
        }
        ok('parseRawRef rejects protocol-relative URLs, query strings, fragments, and backslashes', badRaw === 6, `${badRaw}/6`);

        // urlRepo manual redirect checks (gated on allowedOrigins)
        let redirectTargetHit = false;
        const redirFetch = async (u, init) => {
            if (String(u).startsWith('https://models.example/')) {
                if (init?.redirect !== 'manual') throw new Error('expected redirect: manual');
                if (String(u).endsWith('/cross')) return new Response('', { status: 302, headers: { location: 'http://169.254.169.254/latest/meta-data/' } });
                if (String(u).endsWith('/same')) return new Response('', { status: 302, headers: { location: '/moved/config.json' } });
                if (String(u).endsWith('/moved/config.json')) return new Response('{"ok":true}', { status: 200 });
                if (String(u).endsWith('/opaque')) return { type: 'opaqueredirect', status: 0, headers: new Headers(), body: null };
            }
            redirectTargetHit = true;
            return new Response('metadata', { status: 200 });
        };
        const uRepo = urlRepo('https://models.example/m', {
            fetch: redirFetch, retries: 0, allowedOrigins: ['https://models.example'],
        });
        const crossErr = await uRepo.text('cross').then(() => null, (e) => e);
        const opaqueErr = await uRepo.text('opaque').then(() => null, (e) => e);
        const sameOk = await uRepo.json('same');
        ok('urlRepo with allowedOrigins blocks cross-origin and opaque redirects while allowing allowlisted redirects',
            Boolean(crossErr?.permanent) && Boolean(opaqueErr?.permanent) && !redirectTargetHit && sameOk?.ok === true,
            `cross=${crossErr?.message}, opaque=${opaqueErr?.message}, hit=${redirectTargetHit}`);

        // Browser / operator path (no allowedOrigins): does not force redirect: 'manual'
        let sawRedirectOpt = 'unset';
        const openFetch = async (u, init) => {
            sawRedirectOpt = init?.redirect;
            return new Response('{"cdn":true}', { status: 200 });
        };
        const openRepo = urlRepo('https://models.example/m', { fetch: openFetch, retries: 0 });
        const openRes = await openRepo.json('config.json');
        ok('urlRepo without allowedOrigins follows redirects normally (browser/operator path)',
            openRes?.cdn === true && sawRedirectOpt === undefined, `redirect=${sawRedirectOpt}`);
    }

    // 6. Python tools/convert_hf.py shard path validation & symlink-target deletion safety
    {
        const pyBin = fs.existsSync('.venv/bin/python') ? '.venv/bin/python' : 'python3';
        const pyTest = `
import json, os, sys, tempfile, types
sys.path.insert(0, "tools")
# Allow running in minimal CI environments without ML dependencies installed.
for mod, attrs in (
    ("numpy", {"float32": object, "float16": object}),
    ("torch", {}),
    ("transformers", {"AutoConfig": object, "AutoModelForCausalLM": object, "AutoTokenizer": object}),
    ("safetensors", {"safe_open": object}),
):
    try:
        __import__(mod)
    except ModuleNotFoundError:
        m = types.ModuleType(mod)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[mod] = m
import convert_hf

with tempfile.TemporaryDirectory() as d:
    # Reject traversal / absolute / special / non-string (including unhashable) shard paths
    for bad in ("../escape.safetensors", "/etc/passwd", "a/../../b.safetensors", "a\\\\b", "a?x=1", "a#f", "a\\x00b", None, 123, ["unhashable"], {"k": "v"}):
        ckpt = os.path.join(d, "bad")
        os.makedirs(ckpt, exist_ok=True)
        with open(os.path.join(ckpt, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": {"w": bad}}, f)
        try:
            convert_hf.Shards(ckpt)
            raise AssertionError(f"expected ValueError for {bad!r}")
        except ValueError:
            pass

    # Reject shard reached via a symlinked subdirectory pointing outside the checkpoint dir
    outside_dir = os.path.join(d, "outside")
    os.makedirs(outside_dir)
    outside_file = os.path.join(outside_dir, "victim.safetensors")
    with open(outside_file, "w") as f:
        f.write("OUTSIDE")
    symdir_ckpt = os.path.join(d, "symdir_ckpt")
    os.makedirs(symdir_ckpt)
    os.symlink(outside_dir, os.path.join(symdir_ckpt, "sub"))
    with open(os.path.join(symdir_ckpt, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {"w": "sub/victim.safetensors"}}, f)
    try:
        convert_hf.Shards(symdir_ckpt)
        raise AssertionError("expected ValueError for symlinked subdirectory escape")
    except ValueError:
        pass

    # Out-of-tree symlink target must NOT be deleted when delete=True
    victim = os.path.join(d, "victim.txt")
    with open(victim, "w") as f:
        f.write("DO_NOT_DELETE")
    ckpt = os.path.join(d, "evil_ckpt")
    os.makedirs(ckpt)
    link = os.path.join(ckpt, "model-00001.safetensors")
    os.symlink(victim, link)
    with open(os.path.join(ckpt, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {"w": "model-00001.safetensors"}}, f)
    s = convert_hf.Shards(ckpt, delete=True)
    s.consume("w")
    assert os.path.exists(victim), "out-of-tree symlink target was deleted!"
    assert not os.path.lexists(link), "in-tree symlink should be removed"

    # Legitimate HF cache layout (<model_cache>/snapshots/<rev> -> ../../blobs/<hash>) IS freed
    cache = os.path.join(d, "models--org--name")
    blobs = os.path.join(cache, "blobs")
    snap = os.path.join(cache, "snapshots", "deadbeef")
    os.makedirs(blobs)
    os.makedirs(snap)
    blob = os.path.join(blobs, "abc123")
    with open(blob, "w") as f:
        f.write("BLOB")
    snap_link = os.path.join(snap, "model-00001.safetensors")
    os.symlink(os.path.relpath(blob, snap), snap_link)
    with open(os.path.join(snap, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {"w": "model-00001.safetensors"}}, f)
    s2 = convert_hf.Shards(snap, delete=True)
    s2.consume("w")
    assert not os.path.exists(blob), "HF cache blob should be freed"
    assert not os.path.lexists(snap_link), "HF cache snapshot symlink should be freed"
print("PY_OK")
`;
        const pyOut = execFileSync(pyBin, ['-c', pyTest], { encoding: 'utf8' });
        ok('tools/convert_hf.py validates shard paths (incl. symlinked dirs & non-strings) and protects out-of-tree symlink targets on delete',
            pyOut.includes('PY_OK'), pyOut.trim());
    }
}

console.log('Issue #29 & #46: MoE, 429 backoff, OPFS hardening, validation, safetensors, coalescing, timeouts, tokenizer, MTP & parity');
{
    const makeSafetensors = (headerObj, dataBytes = 0) => {
        const json = Buffer.from(JSON.stringify(headerObj));
        const head = Buffer.alloc(8);
        head.writeBigUInt64LE(BigInt(json.length));
        return Buffer.concat([head, json, Buffer.alloc(dataBytes)]);
    };

    // 1. Non-hybrid, non-QK-norm MoE (e.g. Qwen2-MoE style) converts cleanly without dense FFN crash
    {
        const H = 64, nHead = 4, nKv = 2, D = 16, V = 128, L = 1, nExp = 4, inter = 32, shared = 32;
        const cfg = {
            model_type: 'qwen2', hidden_size: H, num_hidden_layers: L,
            num_attention_heads: nHead, num_key_value_heads: nKv, vocab_size: V,
            hidden_act: 'silu', max_position_embeddings: 512, rms_norm_eps: 1e-6, rope_theta: 1e6,
            num_experts: nExp, num_experts_per_tok: 2, moe_intermediate_size: inter,
            shared_expert_intermediate_size: shared, norm_topk_prob: false, tie_word_embeddings: true,
        };
        const p = 'model.layers.0';
        const specs = [
            ['model.embed_tokens.weight', [V, H]],
            ['model.norm.weight', [H]],
            [`${p}.input_layernorm.weight`, [H]],
            [`${p}.post_attention_layernorm.weight`, [H]],
            [`${p}.self_attn.q_proj.weight`, [nHead * D, H]],
            [`${p}.self_attn.k_proj.weight`, [nKv * D, H]],
            [`${p}.self_attn.v_proj.weight`, [nKv * D, H]],
            [`${p}.self_attn.o_proj.weight`, [H, nHead * D]],
            [`${p}.self_attn.q_proj.bias`, [nHead * D]],
            [`${p}.self_attn.k_proj.bias`, [nKv * D]],
            [`${p}.self_attn.v_proj.bias`, [nKv * D]],
            [`${p}.mlp.gate.weight`, [nExp, H]],
            [`${p}.mlp.shared_expert_gate.weight`, [1, H]],
            [`${p}.mlp.shared_expert.gate_proj.weight`, [shared, H]],
            [`${p}.mlp.shared_expert.up_proj.weight`, [shared, H]],
            [`${p}.mlp.shared_expert.down_proj.weight`, [H, shared]],
            [`${p}.mlp.experts.gate_up_proj`, [nExp, 2 * inter, H]],
            [`${p}.mlp.experts.down_proj`, [nExp, H, inter]],
        ];
        const header = { __metadata__: { format: 'pt' } };
        let at = 0;
        for (const [name, shape] of specs) {
            const bytes = shape.reduce((a, b) => a * b, 1) * 2;
            header[name] = { dtype: 'BF16', shape, data_offsets: [at, at + bytes] };
            at += bytes;
        }
        const q2MoeDir = path.join(tmp, 'qwen2-moe');
        fs.mkdirSync(q2MoeDir, { recursive: true });
        fs.writeFileSync(path.join(q2MoeDir, 'config.json'), JSON.stringify(cfg));
        fs.writeFileSync(path.join(q2MoeDir, 'model.safetensors'), makeSafetensors(header, at));
        const r = dirRepo(q2MoeDir);
        const m = await openModel(r, { dtype: 'q8', tokenizer: false });
        const b0 = m.errors.length === 0 ? await m.buffer('block_00.bin') : null;
        const e0 = m.errors.length === 0 ? await m.buffer('block_00.experts.bin') : null;
        await r.close();
        const b0Names = m.manifest?.files['block_00.bin']?.map((e) => e.name) ?? [];
        const routerEntry = m.manifest?.files['block_00.bin']?.find((e) => e.name === 'router');
        ok('non-hybrid non-QK-norm MoE converts cleanly without dense FFN crash and keeps router f32',
            m.errors.length === 0 && Boolean(b0) && Boolean(e0)
            && !b0Names.includes('gate_proj') && routerEntry?.dtype === 'f32' && b0Names.includes('q_bias'),
            m.errors.join('; '));
    }

    // 2. HTTP 429/5xx backoff in httpRepo.range() and body cancellation on error/404
    {
        let attempts = 0, cancelled = 0;
        const t0 = Date.now();
        const backoffFetch = async () => {
            attempts++;
            if (attempts === 1) {
                const body = new ReadableStream({ cancel() { cancelled++; } });
                return new Response(body, { status: 429 });
            }
            return new Response(new Uint8Array([1, 2, 3, 4]), { status: 206, headers: { 'content-length': '4' } });
        };
        const hr = httpRepo('test/backoff', { fetch: backoffFetch, retries: 1 });
        const got = await hr.range('model.safetensors', 0, 3);
        const elapsed = Date.now() - t0;
        ok('httpRepo.range() backs off on HTTP 429 and cancels the error response body',
            attempts === 2 && got.byteLength === 4 && cancelled === 1 && elapsed >= 450,
            `attempts=${attempts}, cancelled=${cancelled}, elapsed=${elapsed}ms`);

        let smallCancelled = 0;
        const notFoundFetch = async () => new Response(new ReadableStream({ cancel() { smallCancelled++; } }), { status: 404 });
        const hr404 = httpRepo('test/nf', { fetch: notFoundFetch, retries: 0 });
        const nfRes = await hr404.text('missing.txt');
        ok('httpRepo.small() cancels 404 response body', nfRes === null && smallCancelled === 1, `cancelled=${smallCancelled}`);
    }

    // 3. OPFS cache hardening: evictions(needed), hashed keys, serialized touch, temp-file write, fallback on errors
    {
        ok('evictions() accounts for incoming needed bytes',
            same(evictions([{ key: 'a', bytes: 40, used: 1 }, { key: 'b', bytes: 40, used: 2 }], 90, 'c', 30), ['a']));

        // In-memory OPFS mock with strict single-writer lock on `used` and `move()` support
        const makeMockOpfs = () => {
            const dirs = new Map();
            const makeFileHandle = (dirMap, name) => {
                const fh = {
                    kind: 'file',
                    async getFile() {
                        const rec = dirMap.get(name);
                        if (!rec) throw Object.assign(new Error('NotFoundError'), { name: 'NotFoundError' });
                        return {
                            size: rec.data.byteLength,
                            lastModified: rec.mtime,
                            slice: (lo, hi) => ({ arrayBuffer: async () => rec.data.slice(lo, hi).buffer }),
                        };
                    },
                    async createWritable() {
                        const existing = dirMap.get(name);
                        if (existing?.locked) throw Object.assign(new Error('NoModificationAllowedError'), { name: 'NoModificationAllowedError' });
                        const rec = existing ?? { data: new Uint8Array(0), mtime: Date.now(), locked: false };
                        rec.locked = true;
                        dirMap.set(name, rec);
                        const chunks = [];
                        return {
                            async write(chunk) {
                                const b = chunk instanceof Uint8Array ? chunk : new TextEncoder().encode(String(chunk));
                                chunks.push(b);
                            },
                            async close() {
                                const total = chunks.reduce((a, c) => a + c.byteLength, 0);
                                const out = new Uint8Array(total);
                                let off = 0;
                                for (const c of chunks) { out.set(c, off); off += c.byteLength; }
                                rec.data = out;
                                rec.mtime = Date.now();
                                rec.locked = false;
                            },
                            async abort() { rec.locked = false; },
                        };
                    },
                    async move(newName) {
                        const rec = dirMap.get(name);
                        if (!rec) throw new Error('missing source');
                        dirMap.delete(name);
                        dirMap.set(newName, rec);
                    },
                };
                return fh;
            };
            const makeDirHandle = (dirMap) => ({
                kind: 'directory',
                async getFileHandle(name, { create = false } = {}) {
                    if (!dirMap.has(name) && !create) throw new Error('NotFound');
                    if (!dirMap.has(name)) dirMap.set(name, { data: new Uint8Array(0), mtime: Date.now(), locked: false });
                    return makeFileHandle(dirMap, name);
                },
                async removeEntry(name) { dirMap.delete(name); },
                async *entries() {
                    for (const k of [...dirMap.keys()]) yield [k, makeFileHandle(dirMap, k)];
                },
            });
            const rootHandle = {
                kind: 'directory',
                async getDirectoryHandle(name, { create = false } = {}) {
                    if (!dirs.has(name) && !create) throw new Error('NotFound');
                    if (!dirs.has(name)) dirs.set(name, new Map());
                    return makeDirHandle(dirs.get(name));
                },
                async removeEntry(name) { dirs.delete(name); },
                async *entries() {
                    for (const [k, m] of [...dirs.entries()]) yield [k, makeDirHandle(m)];
                },
            };
            const storage = {
                async getDirectory() {
                    return {
                        async getDirectoryHandle(name, opts) { return rootHandle; },
                        async removeEntry() { dirs.clear(); },
                    };
                },
                async estimate() { return { quota: 100000 }; },
            };
            return { dirs, storage };
        };

        const mock = makeMockOpfs();
        const origNav = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
        Object.defineProperty(globalThis, 'navigator', { value: { storage: mock.storage }, configurable: true });
        try {
            const oc = opfsCache({ budget: 1000 });
            const longKey = `raw:https://example.org/${'x'.repeat(300)}@0123456789abcdef:q8:c1`;
            const w1 = await oc.create(longKey, 'block_00.bin', 100);
            const dirKeys1 = [...mock.dirs.keys()];
            const hasPartBeforeClose = [...mock.dirs.get(dirKeys1[0]).keys()].some((k) => k.endsWith('.part'));
            await w1.write(new Uint8Array(100));
            await w1.close();
            const dirEntriesAfter = [...mock.dirs.get(dirKeys1[0]).keys()];
            ok('opfsCache hashes long keys to 32-char SHA-256 names and writes via temp .part file',
                dirKeys1[0].length === 32 && hasPartBeforeClose
                && dirEntriesAfter.includes('block_00.bin') && dirEntriesAfter.includes('block_00.bin.ok')
                && !dirEntriesAfter.some((k) => k.endsWith('.part')),
                JSON.stringify({ dirKeys1, hasPartBeforeClose, dirEntriesAfter }));

            // Distinct colliding keys a/b vs a__b map to distinct directories
            const w2 = await oc.create('a/b', 'f.bin', 10); await w2.write(new Uint8Array(10)); await w2.close();
            const w3 = await oc.create('a__b', 'f.bin', 10); await w3.write(new Uint8Array(10)); await w3.close();
            ok('opfsCache avoids key collisions (a/b vs a__b)', mock.dirs.size === 3, `dirs=${mock.dirs.size}`);

            // Concurrent open() + create() on same key serialize touch() without NoModificationAllowedError
            const [hOpen, wConc] = await Promise.all([
                oc.open(longKey, 'block_00.bin', 100),
                oc.create(longKey, 'block_01.bin', 10),
            ]);
            await wConc.write(new Uint8Array(10));
            await wConc.close();
            ok('opfsCache serializes concurrent touch() calls without exclusive-lock contention',
                Boolean(hOpen) && (await hOpen.read(0, 10)).byteLength === 10);

            // Overwriting an existing file when move() rejects existing destination succeeds via remove+move
            const wOver = await oc.create(longKey, 'block_00.bin', 12);
            await wOver.write(new Uint8Array(12).fill(7));
            await wOver.close();
            const hOver = await oc.open(longKey, 'block_00.bin', 12);
            ok('opfsCache overwrites an existing cached file cleanly',
                Boolean(hOver) && (await hOver.read(0, 1))[0] === 7);

            // Engine without FileSystemFileHandle.move() writes via native createWritable swap without copying
            const noMoveDirs = new Map();
            const makeNoMoveFh = (dirMap, name) => ({
                kind: 'file',
                async getFile() {
                    const rec = dirMap.get(name);
                    if (!rec) throw new Error('NotFound');
                    return {
                        size: rec.data.byteLength, lastModified: rec.mtime,
                        slice: (lo, hi) => ({ arrayBuffer: async () => rec.data.slice(lo, hi).buffer }),
                    };
                },
                async createWritable() {
                    const chunks = [];
                    return {
                        async write(c) { chunks.push(c instanceof Uint8Array ? c : new TextEncoder().encode(String(c))); },
                        async close() {
                            const total = chunks.reduce((a, c) => a + c.byteLength, 0);
                            const out = new Uint8Array(total);
                            let off = 0;
                            for (const c of chunks) { out.set(c, off); off += c.byteLength; }
                            dirMap.set(name, { data: out, mtime: Date.now() });
                        },
                        async abort() {},
                    };
                },
            });
            const noMoveRoot = {
                kind: 'directory',
                async getDirectoryHandle(n, { create = false } = {}) {
                    if (!noMoveDirs.has(n) && !create) throw new Error('NotFound');
                    if (!noMoveDirs.has(n)) noMoveDirs.set(n, new Map());
                    const dm = noMoveDirs.get(n);
                    return {
                        kind: 'directory',
                        async getFileHandle(fn, { create: fc = false } = {}) {
                            if (!dm.has(fn) && !fc) throw new Error('NotFound');
                            if (!dm.has(fn)) dm.set(fn, { data: new Uint8Array(0), mtime: Date.now() });
                            return makeNoMoveFh(dm, fn);
                        },
                        async removeEntry(fn) { dm.delete(fn); },
                        async *entries() { for (const k of [...dm.keys()]) yield [k, makeNoMoveFh(dm, k)]; },
                    };
                },
                async removeEntry(n) { noMoveDirs.delete(n); },
                async *entries() {
                    for (const k of [...noMoveDirs.keys()]) yield [k, await noMoveRoot.getDirectoryHandle(k)];
                },
            };
            Object.defineProperty(globalThis, 'navigator', {
                value: { storage: { getDirectory: async () => ({ getDirectoryHandle: async () => noMoveRoot, removeEntry: async () => {} }), estimate: async () => ({ quota: 100000 }) } },
                configurable: true,
            });
            const ocNoMove = opfsCache({ budget: 1000 });
            const wNm = await ocNoMove.create('nm/model', 'f.bin', 8);
            await wNm.write(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]));
            await wNm.close();
            const nmDir = [...noMoveDirs.values()][0];
            const wNmAbort = await ocNoMove.create('nm/model', 'f.bin', 8);
            await wNmAbort.abort();
            const hNm = await ocNoMove.open('nm/model', 'f.bin', 8);
            ok('opfsCache without move() commits via native createWritable without .part copy and preserves cache on abort',
                ![...nmDir.keys()].some((k) => k.endsWith('.part'))
                && Boolean(hNm) && (await hNm.read(0, 4))[3] === 4);
        } finally {
            if (origNav) Object.defineProperty(globalThis, 'navigator', origNav);
            else delete globalThis.navigator;
        }

        // source.js falls back cleanly when cache.open / cache.create / write / close throw
        const repo1 = dirRepo(fixtures.llama);
        const wantBlock = golden.llama.q8.files['block_00.bin'];
        for (const [label, failingCache] of [
            ['cache.create throws SecurityError', {
                open: async () => null,
                create: async () => { throw Object.assign(new Error('incognito'), { name: 'SecurityError' }); },
            }],
            ['cache write throws QuotaExceededError mid-stream', {
                open: async () => null,
                create: async () => ({
                    write: async () => { throw Object.assign(new Error('quota'), { name: 'QuotaExceededError' }); },
                    close: async () => {},
                    abort: async () => {},
                }),
            }],
            ['cache close throws', {
                open: async () => null,
                create: async () => ({
                    write: async () => {},
                    close: async () => { throw new Error('close boom'); },
                    abort: async () => {},
                }),
            }],
        ]) {
            const m = await openModel(repo1, { dtype: 'q8', tokenizer: false, cache: failingCache });
            const buf = await m.buffer('block_00.bin');
            ok(`source.js falls back to uncached streaming when ${label}`, sha(buf) === wantBlock);
        }
        await repo1.close();
    }

    // 4. Validation bypasses: dual RoPE, uniform unsupported layer_types, layer 1..n-1 diff, extra layers, non-layer float dtype
    {
        const baseCfg = {
            model_type: 'llama', hidden_size: 64, num_hidden_layers: 2, num_attention_heads: 4,
            num_key_value_heads: 2, vocab_size: 100, intermediate_size: 128, rms_norm_eps: 1e-6,
            max_position_embeddings: 512, rope_theta: 10000,
        };
        const dualErrs = checkConfig({
            ...baseCfg,
            rope_parameters: { rope_theta: 1000000, rope_type: 'default' },
            rope_scaling: { rope_type: 'yarn', factor: 4 },
        });
        ok('checkConfig validates both rope_parameters and rope_scaling when both are present',
            dualErrs.some((e) => /rope_type 'yarn'/.test(e)), dualErrs.join('; '));

        const r = dirRepo(fixtures.llama);
        const shards = await Shards.open(r);
        const table = shards.table();
        const llamaCfg = await r.json('config.json');
        await r.close();

        const uniformSlide = reasons({ ...llamaCfg, layer_types: ['sliding_attention', 'sliding_attention'] }, table);
        ok('checkSupported rejects uniform unsupported layer_types (sliding_attention)',
            uniformSlide.errors.some((e) => /sliding_attention/.test(e)), uniformSlide.errors.join('; '));

        const layer1Bad = new Map(table);
        layer1Bad.set('model.layers.1.self_attn.q_proj.bias', { dtype: 'BF16', shape: [72] });
        const l1Errs = reasons(llamaCfg, layer1Bad);
        ok('dense non-MoE layer diff catches extra tensors on layer 1 (not just layer 0)',
            l1Errs.errors.some((e) => /layer 1.*q_proj\.bias/.test(e)), l1Errs.errors.join('; '));

        const extraLayer = new Map(table);
        extraLayer.set('model.layers.2.input_layernorm.weight', { dtype: 'BF16', shape: [72] });
        const extraErrs = reasons(llamaCfg, extraLayer);
        ok('checkSupported rejects extra layers >= num_hidden_layers',
            extraErrs.errors.some((e) => /beyond num_hidden_layers/.test(e)), extraErrs.errors.join('; '));

        const quantEmbed = new Map(table);
        quantEmbed.set('model.embed_tokens.weight', { dtype: 'I8', shape: [300, 72] });
        const qeErrs = reasons(llamaCfg, quantEmbed);
        ok('checkSupported rejects non-float dtype on embed_tokens (not just model.layers.*)',
            qeErrs.errors.some((e) => /embed_tokens.*I8/.test(e)), qeErrs.errors.join('; '));
    }

    // 5. Prototype-property safety on untrusted JSON keys
    {
        const crafted = JSON.parse('{"model_type":"constructor","hidden_size":64,"num_hidden_layers":1,"num_attention_heads":4,"vocab_size":100,"intermediate_size":128,"toString":1,"__proto__":1}');
        const cErrs = checkConfig(crafted);
        ok('checkConfig handles constructor/toString/__proto__ keys safely without TypeError',
            cErrs.some((e) => /toString/.test(e)), cErrs.join('; '));
        const dRes = withDefaults({ model_type: 'constructor', hidden_size: 64 });
        ok('withDefaults ignores Object.prototype keys like constructor', dRes.errors.length >= 3, dRes.errors.join('; '));
        const hRes = headline({ config: { model_type: 'toString' }, reasons: ['x'] });
        ok('headline FAR lookup ignores Object.prototype keys like toString', hRes.kind === 'architecture' && hRes.detail === null);
        const decErr = (() => { try { decode(new Uint8Array(8), 'toString'); return null; } catch (e) { return e; } })();
        ok('decode() rejects prototype key toString with permanent error', Boolean(decErr?.permanent), decErr?.message);
        const intShards = new Shards({ range: async () => new Uint8Array(8) },
            new Map([['x', { dtype: 'toString', shape: [1], path: 'model.safetensors', at: 64, bytes: 8 }]]));
        const intErr = await intShards.ints('x').then(() => null, (e) => e);
        ok('Shards.ints() rejects prototype key toString with permanent error', Boolean(intErr?.permanent), intErr?.message);
    }

    // 6. Refcounted shards.pin/unpin & partial-range no-pin
    {
        const r = dirRepo(fixtures['qwen3.5']);
        const m = await openModel(r, { dtype: 'q8', tokenizer: false });
        const sharedKey = 'model.layers.1.self_attn.q_proj.weight';
        await m.shards.pin(sharedKey);
        await m.shards.pin(sharedKey);
        m.shards.unpin([sharedKey]);
        const stillPinned = m.shards.pinned.has(sharedKey);
        m.shards.unpin([sharedKey]);
        const nowUnpinned = !m.shards.pinned.has(sharedKey);
        ok('Shards.pin/unpin are reference-counted so concurrent streams do not evict each other',
            stillPinned && nowUnpinned, `stillPinned=${stillPinned}, nowUnpinned=${nowUnpinned}`);

        // Small partial range on block_01.bin must not pin the shared q_proj tensor
        let sawPin = false;
        const origPin = m.shards.pin.bind(m.shards);
        m.shards.pin = async (k, opts) => { sawPin = true; return origPin(k, opts); };
        await m.buffer('block_01.bin', null, { from: 0, to: 16 });
        ok('small partial range skips pinning large shared tensors', !sawPin && m.shards.pinned.size === 0);
        await r.close();

        // Partial pin failure: when pin A rejects while pin B is still in flight, B must not leak in shards.pinned
        let releasePinB;
        const pinBGate = new Promise((res) => { releasePinB = res; });
        const leakRepo = {
            async range(p) {
                if (p === 'fail.safetensors') throw new Error('boom A');
                await pinBGate;
                return new Uint8Array(16);
            },
        };
        const leakShards = new Shards(leakRepo, new Map([
            ['tA', { dtype: 'F32', shape: [2, 2], path: 'fail.safetensors', at: 0, bytes: 16 }],
            ['tB', { dtype: 'F32', shape: [2, 2], path: 'ok.safetensors', at: 0, bytes: 16 }],
        ]));
        const leakFile = {
            kind: 'tensors', size: 64,
            specs: [
                { name: 'a1', shape: [1, 2], add: 0, parts: [{ key: 'tA', r0: 0, n: 1 }] },
                { name: 'a2', shape: [1, 2], add: 0, parts: [{ key: 'tA', r0: 1, n: 1 }] },
                { name: 'b1', shape: [1, 2], add: 0, parts: [{ key: 'tB', r0: 0, n: 1 }] },
                { name: 'b2', shape: [1, 2], add: 0, parts: [{ key: 'tB', r0: 1, n: 1 }] },
            ],
            entries: [
                { name: 'a1', offset: 0, size: 8 }, { name: 'a2', offset: 8, size: 8 },
                { name: 'b1', offset: 16, size: 8 }, { name: 'b2', offset: 24, size: 8 },
            ],
        };
        const fbPromise = (async () => { for await (const _ of fileBytes(leakShards, leakFile, 'f32')) {} })()
            .then(() => null, (e) => e);
        setTimeout(() => releasePinB(), 20);
        const fbErr = await fbPromise;
        ok('partial pin failure waits for sibling pins to settle and leaks zero pinned tensors',
            Boolean(fbErr) && /boom A/.test(fbErr.message) && leakShards.pinned.size === 0,
            `pinned=${leakShards.pinned.size}, err=${fbErr?.message}`);

        // Shared pin signal isolation: caller A aborting must not fail caller B; both aborting cancels underlying fetch
        let sharedRelease, sharedAborted = false;
        const sharedGate = new Promise((res) => { sharedRelease = res; });
        const sigRepo = {
            async range(p, lo, hi, { signal } = {}) {
                if (p === 'cancel.safetensors') {
                    return new Promise((_, rej) => {
                        signal?.addEventListener('abort', () => { sharedAborted = true; rej(new Error('aborted')); }, { once: true });
                    });
                }
                await sharedGate;
                return new Uint8Array(16);
            },
        };
        const sigShards = new Shards(sigRepo, new Map([
            ['s1', { dtype: 'F32', shape: [2, 2], path: 'ok.safetensors', at: 0, bytes: 16 }],
            ['s2', { dtype: 'F32', shape: [2, 2], path: 'cancel.safetensors', at: 0, bytes: 16 }],
        ]));
        const acA = new AbortController(), acB = new AbortController();
        const pA = sigShards.pin('s1', { signal: acA.signal }).then(() => 'ok', (e) => e.name);
        const pB = sigShards.pin('s1', { signal: acB.signal });
        acA.abort();
        sharedRelease();
        const [resA, resB] = await Promise.all([pA, pB]);
        const bPinned = sigShards.pinned.has('s1');
        sigShards.unpin(['s1']);
        ok('aborting caller A on a shared pin does not abort caller B',
            resA === 'AbortError' && resB === true && bPinned && !sigShards.pinned.has('s1'),
            JSON.stringify({ resA, resB, bPinned, left: sigShards.pinned.size }));

        const acC = new AbortController(), acD = new AbortController();
        const pC = sigShards.pin('s2', { signal: acC.signal }).catch((e) => e.name);
        const pD = sigShards.pin('s2', { signal: acD.signal }).catch((e) => e.name);
        acC.abort();
        const abortedAfterOne = sharedAborted;
        acD.abort();
        await Promise.all([pC, pD]);
        ok('underlying shared pin fetch cancels only once all callers abort', !abortedAfterOne && sharedAborted);

        // Immediate re-pin after the last caller aborts must start a fresh fetch, not join the dying one
        let calls = 0;
        const repinShards = new Shards({
            async range(p, lo, hi, { signal } = {}) {
                calls++;
                if (calls === 1) {
                    return new Promise((_, rej) => {
                        signal?.addEventListener('abort', () => setTimeout(() => rej(new Error('slow abort')), 20), { once: true });
                    });
                }
                return new Uint8Array(16);
            },
        }, new Map([['r1', { dtype: 'F32', shape: [2, 2], path: 'x.safetensors', at: 0, bytes: 16 }]]));
        const ac1 = new AbortController();
        const p1 = repinShards.pin('r1', { signal: ac1.signal }).catch((e) => e.name);
        ac1.abort();
        const p2 = repinShards.pin('r1');
        const [r1, r2] = await Promise.all([p1, p2]);
        repinShards.unpin(['r1']);
        ok('re-pinning immediately after last caller aborts starts a fresh fetch instead of joining the dying one',
            r1 === 'AbortError' && r2 === true && calls === 2, JSON.stringify({ r1, r2, calls }));
    }

    // 7. Stacked MoE reads are coalesced into PIECE-sized ranges (<= 2 requests for 4 experts)
    {
        const inner = dirRepo(fixtures['qwen3-next']);
        let rangeCalls = 0;
        const countingRepo = {
            ...inner,
            async range(p, from, to, opts) { rangeCalls++; return inner.range(p, from, to, opts); },
        };
        const m = await openModel(countingRepo, { dtype: 'q8', tokenizer: false });
        rangeCalls = 0;
        const expBuf = await m.buffer('block_00.experts.bin');
        await inner.close();
        ok('stacked MoE experts coalesce contiguous spans (<= 2 range calls for 4 experts) with golden-identical bytes',
            rangeCalls <= 2 && sha(expBuf) === golden['qwen3-next'].q8.files['block_00.experts.bin'],
            `rangeCalls=${rangeCalls}`);
    }

    // 8. Safetensors bounds & decode() alignment checks
    {
        for (const [label, header] of [
            ['negative shape dimension', { w: { dtype: 'F32', shape: [-1, 4], data_offsets: [0, 0] } }],
            ['non-integer shape dimension', { w: { dtype: 'F32', shape: [1.5], data_offsets: [0, 6] } }],
            ['mismatched byte length vs shape*dtype', { w: { dtype: 'F32', shape: [4], data_offsets: [0, 8] } }],
            ['non-string dtype', { w: { dtype: 123, shape: [1], data_offsets: [0, 4] } }],
        ]) {
            const blob = makeSafetensors(header, 16);
            const err = await readHeader({ range: async (p, lo, hi) => new Uint8Array(blob.subarray(lo, hi + 1)) }, 'model.safetensors')
                .then(() => null, (e) => e);
            ok(`readHeader rejects ${label} as permanent`, Boolean(err?.permanent), err?.message);
        }
        const misErr = (() => { try { decode(new Uint8Array(3), 'F32'); return null; } catch (e) { return e; } })();
        ok('decode() rejects unaligned byteLength as permanent', Boolean(misErr?.permanent), misErr?.message);
    }

    // 9. urlRepo timeout + body retry, ReadAhead abort, held.close() on early exit & buffer({ keep: false })
    {
        let timedOutAborted = false;
        const hangRepo = urlRepo('https://models.example/m', {
            timeoutMs: 40, retries: 0,
            fetch: (u, init) => new Promise((_, rej) => {
                init.signal.addEventListener('abort', () => { timedOutAborted = true; rej(new Error('aborted')); });
            }),
        });
        const tErr = await hangRepo.range('model.safetensors', 0, 7).then(() => null, (e) => e);
        ok('urlRepo enforces request timeout and aborts hanging fetches',
            timedOutAborted && Boolean(tErr) && /no answer in 40 ms/.test(tErr.message), tErr?.message);

        let bodyAttempts = 0;
        const dropBodyRepo = urlRepo('https://models.example/m', {
            retries: 1,
            fetch: async () => {
                bodyAttempts++;
                if (bodyAttempts === 1) {
                    return new Response(new ReadableStream({
                        start(c) { c.enqueue(new Uint8Array([1, 2])); c.error(new Error('stream reset')); },
                    }), { status: 206, headers: { 'content-length': '4' } });
                }
                return new Response(new Uint8Array([1, 2, 3, 4]), { status: 206, headers: { 'content-length': '4' } });
            },
        });
        const retryBuf = await dropBodyRepo.range('model.safetensors', 0, 3);
        ok('urlRepo.range() retries mid-stream body failures inside the retry loop',
            bodyAttempts === 2 && retryBuf.byteLength === 4, `attempts=${bodyAttempts}`);

        let htmlAttempts = 0;
        const htmlRepo = urlRepo('https://models.example/m', {
            retries: 4,
            fetch: async () => {
                htmlAttempts++;
                return new Response('<html>404 Not Found</html>', { status: 200, headers: { 'content-type': 'text/html' } });
            },
        });
        const htmlErr = await htmlRepo.json('config.json').then(() => null, (e) => e);
        ok('urlRepo.json() does not retry invalid JSON / HTML 200 responses',
            htmlAttempts === 1 && Boolean(htmlErr?.permanent) && /invalid JSON/.test(htmlErr.message),
            `attempts=${htmlAttempts}, err=${htmlErr?.message}`);

        // ReadAhead aborts in-flight range signals when fileBytes iterator exits early
        const rInner = dirRepo(fixtures.llama);
        const sInner = await Shards.open(rInner);
        const cfgInner = await rInner.json('config.json');
        const descInner = describe(cfgInner, sInner.table(), { model: 'test', dtype: 'q8' });
        let abortedCount = 0;
        const slowShards = new Shards({
            async range(p, lo, hi, { signal } = {}) {
                if (p === sInner.info('model.layers.0.input_layernorm.weight').path && lo === sInner.info('model.layers.0.input_layernorm.weight').at) {
                    return rInner.range(p, lo, hi);
                }
                return new Promise((res, rej) => {
                    const t = setTimeout(() => rInner.range(p, lo, hi).then(res, rej), 200);
                    signal?.addEventListener('abort', () => {
                        abortedCount++;
                        clearTimeout(t);
                        rej(new Error('aborted'));
                    }, { once: true });
                });
            },
        }, sInner.tensors);
        const it = fileBytes(slowShards, descInner.files['block_00.bin'], 'q8')[Symbol.asyncIterator]();
        await it.next();
        await it.return();
        ok('ReadAhead aborts in-flight range requests on early cancellation', abortedCount > 0, `aborted=${abortedCount}`);
        await rInner.close();

        // source.js calls held.close() on early iterator return AND forwards keep: false in buffer()
        const rSrc = dirRepo(fixtures.llama);
        let heldClosed = false, created = 0;
        const spyCache = {
            async open() {
                return {
                    read: async (lo, hi) => new Uint8Array(hi - lo),
                    close: async () => { heldClosed = true; },
                };
            },
            async create() { created++; return { write: async () => {}, close: async () => {}, abort: async () => {} }; },
        };
        const mHeld = await openModel(rSrc, { dtype: 'q8', tokenizer: false, cache: spyCache });
        const itH = mHeld.stream('block_00.bin')[Symbol.asyncIterator]();
        await itH.next();
        await itH.return();
        ok('source.js closes cached handle in try/finally on early exit', heldClosed === true);

        const spyKeep = {
            open: async () => null,
            create: async () => { created++; return { write: async () => {}, close: async () => {}, abort: async () => {} }; },
        };
        const mKeep = await openModel(rSrc, { dtype: 'q8', tokenizer: false, cache: spyKeep });
        await mKeep.buffer('block_00.bin', null, { keep: false });
        ok('source.js buffer() forwards keep: false and skips cache.create()', created === 0, `created=${created}`);
        await rSrc.close();
    }

    // 10. Strict tokenizerFacts() & hasSafetensors index detection
    {
        const tokRepo = (tok) => ({
            json: async (p) => (p === 'tokenizer.json' ? tok : null),
            text: async () => null,
        });
        const badToks = [
            ['Metaspace pre_tokenizer', { model: { type: 'BPE', vocab: {}, merges: [] }, pre_tokenizer: { type: 'Sequence', pretokenizers: [{ type: 'Metaspace' }] } }],
            ['ByteLevel add_prefix_space', { model: { type: 'BPE', vocab: {}, merges: [] }, pre_tokenizer: { type: 'ByteLevel', add_prefix_space: true } }],
            ['non-Isolated Split', { model: { type: 'BPE', vocab: {}, merges: [] }, pre_tokenizer: { type: 'Sequence', pretokenizers: [{ type: 'Split', behavior: 'Removed', pattern: { Regex: '\\s+' } }, { type: 'ByteLevel', use_regex: false }] } }],
            ['missing vocab/merges', { model: { type: 'BPE' }, pre_tokenizer: { type: 'ByteLevel' } }],
        ];
        for (const [label, tok] of badToks) {
            const facts = await tokenizerFacts(tokRepo(tok));
            ok(`tokenizerFacts rejects ${label}`, facts.problems.length > 0, JSON.stringify(facts.problems));
        }
        ok('hasSafetensors detects model.safetensors.index.json with non-model-* shard names and rejects unindexed shards',
            hasSafetensors(['config.json', 'model.safetensors.index.json', 'consolidated-01.safetensors'])
            && reupload({ id: 'org/x', files: ['config.json', 'model.safetensors.index.json', 'consolidated-01.safetensors'] }) === null
            && !hasSafetensors(['config.json', 'model-00001-of-00002.safetensors']));
    }

    // 11. Optional MTP handling (MoE MTP / missing qwen4 dims) & describe() returning { errors }
    {
        // Hybrid MoE with mtp.fc.weight + MoE mtp.layers.0 (no dense gate_proj) skips MTP cleanly
        const r = dirRepo(fixtures['qwen3.5-moe']);
        const shards = await Shards.open(r);
        const cfg = await r.json('config.json');
        await r.close();
        const t = shards.table();
        const H = cfg.text_config.hidden_size;
        t.set('mtp.fc.weight', { dtype: 'BF16', shape: [H, 2 * H] });
        t.set('mtp.layers.0.mlp.gate.weight', { dtype: 'BF16', shape: [4, H] });
        const dMoeMtp = describe({ ...cfg, text_config: { ...cfg.text_config, mtp_num_hidden_layers: 1 } }, t, { model: 'x', dtype: 'q8' });
        ok('hybrid MoE with MoE MTP skips optional MTP cleanly with a visible warning',
            dMoeMtp.errors.length === 0 && !dMoeMtp.manifest.mtp
            && dMoeMtp.warnings.some((w) => /skipped optional MTP draft head/.test(w)),
            JSON.stringify({ errors: dMoeMtp.errors, warnings: dMoeMtp.warnings }));

        // Hybrid non-MoE with mtp.fc_embedding.weight (no moe/hc/indexer) skips qwen4 MTP cleanly with warning
        const r35 = dirRepo(fixtures['qwen3.5']);
        const s35 = await Shards.open(r35);
        const c35 = await r35.json('config.json');
        await r35.close();
        const t35 = new Map([...s35.table()].filter(([k]) => !k.startsWith('mtp.')));
        t35.set('mtp.fc_embedding.weight', { dtype: 'BF16', shape: [64, 64] });
        const dNoMoeQ4Mtp = describe(c35, t35, { model: 'x', dtype: 'q8' });
        ok('hybrid non-MoE with mtp.fc_embedding.weight skips optional qwen4 MTP with a visible warning',
            dNoMoeQ4Mtp.errors.length === 0 && !dNoMoeQ4Mtp.manifest.mtp
            && dNoMoeQ4Mtp.warnings.some((w) => /skipped optional MTP draft head/.test(w)),
            JSON.stringify({ errors: dNoMoeQ4Mtp.errors, warnings: dNoMoeQ4Mtp.warnings }));

        // Wrong-shaped mtp.fc.weight on hybrid skips optional MTP and warns
        const tBadFc = s35.table();
        tBadFc.set('mtp.fc.weight', { dtype: 'BF16', shape: [64, 64] });
        const dBadFc = describe(c35, tBadFc, { model: 'x', dtype: 'q8' });
        ok('wrong-shaped mtp.fc.weight skips optional MTP and emits a warning naming mtp.fc.weight',
            dBadFc.errors.length === 0 && !dBadFc.manifest.mtp
            && dBadFc.warnings.some((w) => /skipped optional MTP draft head.*mtp\.fc\.weight/.test(w)),
            JSON.stringify({ errors: dBadFc.errors, warnings: dBadFc.warnings }));

        // Corrupt tensor shape (K not divisible by 4 for q8) returns { errors } instead of throwing
        const rL = dirRepo(fixtures.llama);
        const sL = await Shards.open(rL);
        const cL = await rL.json('config.json');
        await rL.close();
        const badShape = sL.table();
        badShape.set('model.layers.0.self_attn.q_proj.weight', { dtype: 'BF16', shape: [72, 71] });
        const dBad = describe(cL, badShape, { model: 'x', dtype: 'q8' });
        ok('describe() returns { errors } on invalid tensor layout/shape instead of throwing',
            Array.isArray(dBad.errors) && dBad.errors.length > 0 && /divisible by 4/.test(dBad.errors[0]),
            JSON.stringify(dBad.errors));
    }

    // 12. tools/convert_hf.py parity: num_local_experts, top-level partial_rotary_factor, dual RoPE, uniform layer_types, layer 1 & extra layers
    {
        const pyBin = fs.existsSync('.venv/bin/python') ? '.venv/bin/python' : 'python3';
        const pyParity = `
import sys, types
sys.path.insert(0, "tools")
for mod, attrs in (
    ("numpy", {"float32": object, "float16": object}),
    ("torch", {}),
    ("transformers", {"AutoConfig": object, "AutoModelForCausalLM": object, "AutoTokenizer": object}),
    ("safetensors", {"safe_open": object}),
):
    try:
        __import__(mod)
    except ModuleNotFoundError:
        m = types.ModuleType(mod)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[mod] = m
import convert_hf

# 1. num_local_experts recognized only when moe_intermediate_size is set
cfg_q3 = types.SimpleNamespace(num_local_experts=8, moe_intermediate_size=64, num_experts_per_tok=2)
assert convert_hf.moe_dims(cfg_q3)["n_exp"] == 8, "num_local_experts with moe_intermediate_size"
cfg_mix = types.SimpleNamespace(num_local_experts=8, num_experts_per_tok=2)
assert convert_hf.moe_dims(cfg_mix) is None, "Mixtral num_local_experts without moe_intermediate_size"

# 2. Top-level partial_rotary_factor propagated in rope_settings
cfg_prf = types.SimpleNamespace(rope_theta=10000.0, partial_rotary_factor=0.25)
_, _, rope = convert_hf.rope_settings(cfg_prf)
assert rope.get("partial_rotary_factor") == 0.25, f"expected 0.25, got {rope}"

# 3. check_supported: dual rope_parameters + rope_scaling, uniform sliding_attention, layer 1 diff, extra layer
base_sd = {
    "model.embed_tokens.weight": None,
    "model.norm.weight": None,
}
for i in range(2):
    for _, s in convert_hf.BLOCK_TENSORS:
        base_sd[f"model.layers.{i}.{s}"] = None

cfg_base = types.SimpleNamespace(
    model_type="llama", hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=2, tie_word_embeddings=True, rope_theta=10000.0,
)
assert convert_hf.check_supported(cfg_base, base_sd, 2, 16) == []

cfg_dual = types.SimpleNamespace(**vars(cfg_base),
    rope_parameters={"rope_theta": 1e6, "rope_type": "default"},
    rope_scaling={"rope_type": "yarn", "factor": 4})
assert any("yarn" in e for e in convert_hf.check_supported(cfg_dual, base_sd, 2, 16)), "dual rope must reject yarn"

assert any("sliding_attention" in e for e in convert_hf.check_supported(cfg_base, base_sd, 2, 16, ["sliding_attention", "sliding_attention"])), "uniform sliding_attention must be rejected"

sd_l1 = dict(base_sd)
sd_l1["model.layers.1.self_attn.q_proj.bias"] = None
assert any("layer 1" in e for e in convert_hf.check_supported(cfg_base, sd_l1, 2, 16)), "layer 1 extra tensor must be caught"

sd_extra = dict(base_sd)
sd_extra["model.layers.2.input_layernorm.weight"] = None
assert any("beyond num_hidden_layers" in e for e in convert_hf.check_supported(cfg_base, sd_extra, 2, 16)), "extra layer >= n_layer must be caught"

# 4. export_mtp() skips incompatible optional MTP heads cleanly (parity with web/hf/ingest.js)
orig_ac = convert_hf.AutoConfig if hasattr(convert_hf, "AutoConfig") else None
import transformers
transformers.AutoConfig = types.SimpleNamespace(
    from_pretrained=lambda m: types.SimpleNamespace(mtp_num_hidden_layers=1, hidden_size=64))
orig_shards = convert_hf.Shards
try:
    convert_hf.Shards = lambda m: {"mtp.fc.weight": None, "mtp.layers.0.mlp.gate.weight": None}
    assert convert_hf.export_mtp("dummy", "/tmp", "q8", 64) is None, "MoE MTP should be skipped cleanly"
    convert_hf.Shards = lambda m: {"mtp.fc_embedding.weight": None}
    assert convert_hf.export_mtp("dummy", "/tmp", "q8", 64) is None, "qwen4 MTP without moe/hc/indexer should be skipped cleanly"
finally:
    convert_hf.Shards = orig_shards

print("PARITY_OK")
`;
        const pyOut = execFileSync(pyBin, ['-c', pyParity], { encoding: 'utf8' });
        ok('tools/convert_hf.py parity: num_local_experts, partial_rotary_factor, dual RoPE, uniform layer_types, layer 1 & extra layers',
            pyOut.includes('PARITY_OK'), pyOut.trim());
    }

    // Bucket 07 fixes: isPinned validation, resolveModel single-fetch redirect,
    // FAR cleanup, and convert.js toF16 path + overflow guard.
    console.log('\n--- bucket 07: isPinned, resolveModel redirect fetch, FAR & toF16');
    {
        const { FAR } = await import('../web/hf/verdict.js');
        const { fileBytes } = await import('../web/hf/convert.js');

        // 1. isPinned() rejects empty/unsafe/unknown-scheme/protocol-relative strings and accepts rooted paths & http(s).
        ok('isPinned rejects empty, javascript:, file://, //host, typoed scheme, and relative strings',
            !isPinned('') && !isPinned('javascript:alert(1)') && !isPinned('file:///etc/passwd')
            && !isPinned('//host/x') && !isPinned('hff:org/model') && !isPinned('weights/local') && !isPinned(null));
        ok('isPinned accepts rooted paths and http(s) URLs',
            isPinned('/weights/model') && isPinned('https://example.com/m') && isPinned('http://127.0.0.1/m'));

        // 2. FAR does not retain stale qwen4_exp_text entry.
        ok('verdict.js FAR does not contain stale qwen4_exp_text', !Object.hasOwn(FAR, 'qwen4_exp_text'));

        // 3. resolveModel() carries prefetched info across redirect hops without double-fetching.
        const infoFetches = new Map();
        const redirectFetch = async (url) => {
            const s = String(url);
            if (s.includes('/api/models/')) {
                const repoId = s.split('/api/models/')[1].split('/revision/')[0];
                infoFetches.set(repoId, (infoFetches.get(repoId) ?? 0) + 1);
                if (repoId === 'copy/gguf-repo') {
                    return new Response(JSON.stringify({
                        sha: '1'.repeat(40),
                        tags: ['gguf', 'base_model:quantized:orig/full-repo'],
                        siblings: [{ rfilename: 'model.gguf' }],
                    }), { status: 200 });
                }
                if (repoId === 'orig/full-repo') {
                    return new Response(JSON.stringify({
                        sha: '2'.repeat(40),
                        tags: ['safetensors'],
                        siblings: [{ rfilename: 'model.safetensors' }, { rfilename: 'config.json' }],
                    }), { status: 200 });
                }
            }
            if (s.includes('config.json')) {
                return new Response(JSON.stringify({ model_type: 'llama' }), { status: 200 });
            }
            return new Response('not found', { status: 404 });
        };
        const resolved = await resolveModel('hf:copy/gguf-repo', { fetch: redirectFetch });
        ok('resolveModel follows redirect and fetches target .info() only once',
            resolved.id === 'orig/full-repo'
            && infoFetches.get('copy/gguf-repo') === 1
            && infoFetches.get('orig/full-repo') === 1,
            JSON.stringify([...infoFetches]));

        // 4. convert.js f16 path (toF16) converts accurately and still throws on overflow >= 65520.
        const fakeShards = (vals) => ({
            info: () => ({ bytes: vals.byteLength, dtype: 'F32' }),
            rows: async () => vals,
            pin: async () => false,
            unpin() {},
        });
        const f16File = {
            kind: 'tensors', size: 8,
            entries: [{ name: 'w', offset: 0, size: 8 }],
            specs: [{ name: 'w', shape: [2, 2], dtype: 'f16', parts: [{ key: 'w', r0: 0, n: 2 }] }],
        };
        const chunks = [];
        for await (const c of fileBytes(fakeShards(new Float32Array([1.0, -2.5, 0.5, 65504.0])), f16File, 'f16')) {
            chunks.push(c);
        }
        const u16 = new Uint16Array(chunks[0].buffer, chunks[0].byteOffset, 4);
        ok('convert.js f16 path produces exact IEEE half bits',
            u16[0] === 0x3c00 && u16[1] === 0xc100 && u16[2] === 0x3800 && u16[3] === 0x7bff,
            Array.from(u16, (x) => x.toString(16)).join(','));
        let ovfErr = null;
        try {
            for await (const _ of fileBytes(fakeShards(new Float32Array([1.0, 70000.0, 0, 0])), f16File, 'f16')) {}
        } catch (e) { ovfErr = e; }
        ok('convert.js f16 path rejects weight overflow >= 65520',
            /overflowed f16/.test(ovfErr?.message ?? ''), ovfErr?.message);
    }

    console.log('\n--- qwen4_moe & tokenizer-compat fallback');
    {
        const { chatFormat } = await import('../web/hf/ingest.js');
        const { asSource } = await import('../web/hf/source.js');
        const { familyOf } = await import('../web/hf/verdict.js');

        ok('verdict.js maps qwen4_moe and qwen4_moe_text to Qwen 4',
            familyOf('qwen4_moe') === 'Qwen 4' && familyOf('qwen4_moe_text') === 'Qwen 4');
        ok('chatFormat distinguishes qwen4 from qwen (Qwen3.8-27B also has reasoning_effort)',
            chatFormat('<|im_start|>system\n{% if enable_thinking %}...{% endif %}<|im_start|>tool\\n') === 'qwen4'
            && chatFormat('<|im_start|>system\n{% if enable_thinking %}{% set reasoning_effort = "high" %}{% endif %}') === 'qwen'
            && chatFormat('<|im_start|>user\n') === 'chatml');

        const compatDir = path.join(tmp, 'qwen4-compat');
        fs.cpSync(fixtures['qwen4-moe'], compatDir, { recursive: true });
        fs.mkdirSync(path.join(compatDir, 'tokenizer-compat'), { recursive: true });
        fs.writeFileSync(path.join(compatDir, 'tokenizer_config.json'), JSON.stringify({
            tokenizer_class: 'Qwen4Tokenizer', eos_token: '<|im_end|>',
        }));
        const compatTok = {
            version: '1.0',
            normalizer: null,
            pre_tokenizer: {
                type: 'Sequence',
                pretokenizers: [
                    { type: 'Split', behavior: 'Isolated', invert: false, pattern: { Regex: '(?i:\'s)|[\\p{L}\\p{M}]+|\\p{N}|\\s+' } },
                    { type: 'ByteLevel', add_prefix_space: false, use_regex: false },
                ],
            },
            model: { type: 'BPE', ignore_merges: true, vocab: { a: 0, b: 1 }, merges: [] },
            added_tokens: [
                { id: 248045, content: '<|im_start|>', special: true },
                { id: 248046, content: '<|im_end|>', special: true },
            ],
        };
        fs.writeFileSync(path.join(compatDir, 'tokenizer-compat', 'tokenizer.json'), JSON.stringify(compatTok));
        fs.writeFileSync(path.join(compatDir, 'tokenizer-compat', 'chat_template.jinja'),
            '{{- "<|im_start|>system\\nReasoning effort is set to high.<|im_end|>\\n" -}}{%- if role == "tool" -%}{{- "<|im_start|>tool\\n" -}}{%- endif -%}');

        const repo = dirRepo(compatDir, 'Qwen/Qwen4-35B-A3B');
        const facts = await tokenizerFacts(repo);
        ok('tokenizerFacts falls back to tokenizer-compat/ for tokenizer.json and chat_template.jinja',
            facts.problems.length === 0
            && facts.tokenizerPath === 'tokenizer-compat/tokenizer.json'
            && facts.chatFormat === 'qwen4'
            && facts.eosTokenId === 248046,
            JSON.stringify(facts));

        const opened = await openModel(repo, { dtype: 'q8', model: 'Qwen/Qwen4-35B-A3B' });
        ok('openModel accepts qwen4_moe with tokenizer-compat/ and sets qwen4 + eos 248046 + sigmoid',
            opened.errors.length === 0
            && opened.warnings.length === 0
            && opened.manifest.arch === 'qwen4_moe_text'
            && opened.manifest.chat_format === 'qwen4'
            && opened.manifest.eos_token_id === 248046
            && opened.manifest.gated_norm_act === 'sigmoid',
            JSON.stringify({ errors: opened.errors, warnings: opened.warnings, arch: opened.manifest?.arch, fmt: opened.manifest?.chat_format, eos: opened.manifest?.eos_token_id }));

        const src = asSource(opened, { ref: 'hf:Qwen/Qwen4-35B-A3B@abc', name: 'Qwen/Qwen4-35B-A3B' });
        const loadedTok = await src.tokenizer();
        ok('asSource.tokenizer() reads from tokenizer-compat/tokenizer.json',
            loadedTok?.model?.ignore_merges === true && loadedTok?.added_tokens?.length === 2);
        await repo.close();
    }
}

console.log('DeepSeek V4.1: FP8 + MXFP4, converted online');
{
    ok('e4m3: 1.0, 448 (largest), 2^-9 (smallest subnormal), -0, NaN codes',
        E4M3[0x38] === 1 && E4M3[0x7e] === 448 && E4M3[0x01] === 2 ** -9 && Object.is(E4M3[0x80], -0)
        && Number.isNaN(E4M3[0x7f]) && Number.isNaN(E4M3[0xff]) && E4M3[0xb8] === -1);
    ok('e8m0: 127 is 1, 0 is 2^-127, 255 is NaN', e8m0(127) === 1 && e8m0(0) === 2 ** -127 && Number.isNaN(e8m0(255)));

    // The hash parameters, against numpy (tools/dsv41_ref.py --engram-golden).
    const realCfg = JSON.parse(fs.readFileSync('docs/dsv41-config.json', 'utf8'));
    const eg = JSON.parse(fs.readFileSync('oracle/dsv41-engram-golden.json', 'utf8'));
    const P = engramPrimes(realCfg.text_config);
    ok('Engram primes and offsets equal the reference\'s', same(P, eg.primes) && same(engramOffsets(P), eg.offsets));
    ok('Engram multipliers equal numpy default_rng(10007 * layer)', same(engramMultipliers(realCfg.text_config), eg.multipliers));
    ok('the buckets sum to the released table sizes',
        same(P.map((l) => l.flat().reduce((a, b) => a + b, 0)), realCfg.text_config.engram_num_embeddings));

    const dir = fixtures['deepseek-v41'];
    const inner = dirRepo(dir);
    let calls = 0;
    const counting = { ...inner, async range(p, from, to, o) { calls++; return inner.range(p, from, to, o); } };
    const m = await openModel(counting, { dtype: 'q8', tokenizer: false });
    ok('opens with no errors or warnings', m.errors?.length === 0 && m.warnings.length === 0, m.errors?.join('; '));
    const man = m.manifest;
    ok('the manifest: arch, MoE, the layer structure, untied head',
        man.arch === 'deepseek_v41' && man.moe_num_experts === 24 && man.n_kv_head === 1 && man.rot_dim === 16
        && same(man.dsv41.compress_ratios, [0, 0, 2, 2, 1, 1]) && same(man.dsv41.kv_source_layers, [2, 4])
        && man.files['lm_head.bin'] && man.tied_lm_head === false);
    const b2 = Object.fromEntries(man.files['block_02.bin'].map((e) => [e.name, e.dtype]));
    const b0 = Object.fromEntries(man.files['block_00.bin'].map((e) => [e.name, e.dtype]));
    ok('FP8 linears become q8; router, indexer, compressor and HC mixes stay f32',
        b2.wq_b === 'q8' && b2.wo_a === 'q8' && b2.idx_wq_b === 'q8' && b2.shared_down === 'q8'
        && b2.router === 'f32' && b2.idx_weights === 'f32' && b2.comp_wgate === 'f32' && b2.hc_attn_fn === 'f32');
    ok('only owners carry a compressor, only index sources an indexer query',
        !('comp_wkv' in b0) && !('idx_wq_b' in b0) && 'comp_wkv' in b2
        && !('comp_wgate' in Object.fromEntries(man.files['block_04.bin'].map((e) => [e.name, 1])))
        && 'idx_wq_b' in Object.fromEntries(man.files['block_05.bin'].map((e) => [e.name, 1]))
        && !('idx_wk' in Object.fromEntries(man.files['block_05.bin'].map((e) => [e.name, 1]))));
    const ex = man.experts.block_03;
    ok('expert records: gate | up | down as mxfp4, 4 KiB aligned',
        ex.slices.map((x) => `${x.name}:${x.dtype}`).join() === 'gate:mxfp4,up:mxfp4,down:mxfp4'
        && ex.record_bytes % 4096 === 0 && ex.slices[0].size === 32 * 64 / 2 && ex.slices[0].scales_size === 32 * 2);
    const tab = man.engram.tables[1];
    const hdr = await readHeader(inner, tab.weight.path);
    const st = hdr.get('layers.3.engram.embed.weight'), ss = hdr.get('layers.3.engram.embed.scale');
    ok('the Engram tables are not converted: the manifest points into their shard',
        !Object.keys(m.files).some((f) => /engram/.test(f)) && tab.layer === 3
        && tab.weight.at === st.at && tab.weight.bytes === st.bytes && tab.scale.at === ss.at && tab.rows === st.shape[0]);

    calls = 0;
    const whole = new Uint8Array(await m.buffer('block_03.experts.bin'));
    ok('24 unstacked experts (144 tensors, in string order) are read in one range request', calls === 1, `${calls} requests`);
    ok('and match the golden bytes', sha(whole) === golden['deepseek-v41'].q8.files['block_03.experts.bin']);
    const rec = ex.record_bytes;
    calls = 0;
    const cut = new Uint8Array(await m.buffer('block_03.experts.bin', null, { from: 9 * rec + 77, to: 12 * rec - 3 }));
    ok('a span of records (experts 9..11, which lie apart in the shard) equals the whole file\'s bytes',
        Buffer.compare(cut, whole.subarray(9 * rec + 77, 12 * rec - 3)) === 0, `${calls} requests`);
    const ac = new AbortController();
    ac.abort();
    let stopped = false;
    try { for await (const _ of fileBytes(m.shards, m.files['block_04.experts.bin'], 'q8', { signal: ac.signal })) { /* */ } }
    catch (e) { stopped = e.name === 'AbortError'; }
    ok('an aborted conversion stops', stopped);
    await inner.close();

    // The real layout, without the bytes: layer 2's shard as its header has
    // it (all 1,152 scales from offset 44,668,888, then all 1,152 weights from
    // 636,624,600, both in string order), one whole experts file converted.
    const names = Array.from({ length: 384 }, (_, e) => String(e)).sort();
    const place = new Map();
    let at = 44668888;
    for (const e of names) for (const w of ['w1', 'w2', 'w3']) { place.set(`${e}.${w}.scale`, at); at += 368640; }
    at = 636624600;
    for (const e of names) for (const w of ['w1', 'w2', 'w3']) { place.set(`${e}.${w}.weight`, at); at += 5898240; }
    const shape = { w1: [2304, 5120], w3: [2304, 5120], w2: [5120, 2304] };
    const realFile = {
        kind: 'experts', count: 384, record: 18800640, size: 384 * 18800640,
        expert: (e) => [['gate', 'w1'], ['up', 'w3'], ['down', 'w2']].map(([name, w]) => ({
            name, shape: shape[w], stored: 'mxfp4', parts: [], raw: { weight: `${e}.${w}.weight`, scale: `${e}.${w}.scale` } })),
    };
    const spans = [];
    let held = 0, peak = 0;
    const fake = {
        info: (key) => ({ path: 'model-00005-of-00048.safetensors', at: place.get(key),
                          bytes: key.endsWith('scale') ? 368640 : 5898240 }),
        async span(p, from, to) { spans.push(to - from); held += to - from; peak = Math.max(peak, held); return new Uint8Array(to - from); },
    };
    let records = 0;
    for await (const r of fileBytes(fake, realFile, 'q8')) { records++; held -= r.byteLength; }
    const total = spans.reduce((a, b) => a + b, 0);
    ok(`a real layer's 2,304 expert tensors in ${spans.length} requests (mean ${(total / spans.length / 2 ** 20).toFixed(1)} MiB, ` +
       `none over 32 MiB, at most ${(peak / 2 ** 20).toFixed(0)} MiB fetched and not yet handed on)`,
        records === 384 && spans.length <= 460 && Math.max(...spans) <= SPAN_MAX && total === 384 * 18800640
        && peak <= 2 * WINDOW_BYTES + 2 * SPAN_MAX,
        JSON.stringify({ requests: spans.length, max: Math.max(...spans), total }));
    const pieces = [{ path: 'a', at: 0, bytes: 10 }, { path: 'a', at: 10 + 2 ** 20, bytes: 5 }, { path: 'a', at: 15 + 2 ** 20 + 2 ** 20 + 1, bytes: 5 },
                    { path: 'b', at: 0, bytes: 5 }, { path: 'a', at: 2 ** 25, bytes: 2 ** 25 + 1 }];
    const sp = planSpans(pieces);
    ok('planSpans joins across a gap up to 1 MiB, not more, never across files, and keeps an oversized piece whole',
        sp.length === 4 && sp[0].pieces.length === 2 && sp[0].to === 15 + 2 ** 20 && sp.some((x) => x.path === 'b')
        && sp.some((x) => x.to - x.from === 2 ** 25 + 1));

    // What it refuses.
    const cfg = JSON.parse(fs.readFileSync(path.join(dir, 'config.json'), 'utf8'));
    const tryCfg = (fn) => {
        const c = structuredClone(cfg);
        fn(c);
        return reasons(c, m.shards.table()).errors;
    };
    const has = (errs, re) => errs.some((e) => re.test(e));
    ok('another quantization_config is refused',
        has(tryCfg((c) => { c.quantization_config.weight_block_size = [128, 128]; }), /quantization_config/));
    ok('another router score is refused', has(tryCfg((c) => { c.text_config.scoring_func = 'sigmoid'; }), /scoring_func/));
    ok('a compress ratio of 4 is refused', has(tryCfg((c) => { c.text_config.compress_ratios[3] = 4; }), /compress_ratios/));
    ok('a consumer layer whose owner has another ratio is refused',
        has(tryCfg((c) => { c.text_config.compress_ratios[3] = 1; }), /layer 3 .* owner/));
    ok('a missing setting is refused, not defaulted', has(tryCfg((c) => { delete c.text_config.index_topk; }), /leaves out index_topk/));
    ok('YaRN with an unknown parameter is refused', has(tryCfg((c) => { c.text_config.rope_scaling.mscale = 1; }), /rope_scaling/));
    ok('an unknown setting is still refused', has(tryCfg((c) => { c.text_config.new_thing = 1; }), /new_thing/));
    const qwenCfg = JSON.parse(fs.readFileSync(path.join(fixtures.llama, 'config.json'), 'utf8'));
    ok('another family does not get DeepSeek\'s keys or its quantization_config',
        has(checkConfig({ ...qwenCfg, o_groups: 8 }), /o_groups/)
        && has(checkConfig({ ...qwenCfg, quantization_config: cfg.quantization_config }), /already quantized/));
    const table = m.shards.table();
    const noScale = new Map(table); noScale.delete('layers.2.ffn.experts.17.w3.scale');
    ok('a missing expert scale is named', has(reasons(cfg, noScale).errors, /layer 2 is missing ffn\.experts\.17\.w3\.scale/));
    const extra = new Map(table); extra.set('layers.1.attn.indexer.wq_b.weight', { dtype: 'F8_E4M3', shape: [64, 32] });
    ok('an indexer on a layer that is not an index source is named', has(reasons(cfg, extra).errors, /layer 1 carries .*indexer/));
    const badDtype = new Map(table); badDtype.set('layers.0.attn.wq_a.weight', { dtype: 'BF16', shape: [32, 64] });
    ok('a dense linear not stored as FP8 is refused', has(reasons(cfg, badDtype).errors, /wq_a\.weight is stored as BF16, expected F8_E4M3/));
    ok('f16 is refused (the experts are MoE)', has(reasons(cfg, table, 'f16').errors, /use q8/));

    // The DSpark draft head: 2 stages built from layer 0's headers (window-only,
    // no Engram), 8 experts each, stage 0's input projection, stage 1's heads.
    {
        const dc = structuredClone(cfg);
        Object.assign(dc.text_config, { dspark_block_size: 3, num_nextn_predict_layers: 2, dspark_target_layer_ids: [3, 4, 5],
            dspark_markov_rank: 32, dspark_n_routed_experts: 8, dspark_num_experts_per_tok: 2, dspark_noise_token_id: 299 });
        dc.text_config.compress_ratios = [0, 0, 2, 2, 1, 1, 0, 0];
        const D = dc.text_config.hidden_size, V = dc.text_config.vocab_size;
        const dt = new Map([...table].filter(([k]) => !k.startsWith('mtp.')));
        for (const s of [0, 1]) {
            for (const [k, v] of table) {
                const mm = /^layers\.0\.(.+)$/.exec(k);
                if (!mm) continue;
                const ex = /^ffn\.experts\.(\d+)\./.exec(mm[1]);
                if (ex && Number(ex[1]) >= 8) continue;
                const shape = /^ffn\.gate\.(weight|bias|bias_vl)$/.test(mm[1]) ? [8, ...v.shape.slice(1)] : v.shape;
                dt.set(`mtp.${s}.${mm[1]}`, { ...v, shape });
            }
        }
        dt.set('mtp.0.main_proj.weight', { dtype: 'F8_E4M3', shape: [D, 3 * D] });
        dt.set('mtp.0.main_proj.scale', { dtype: 'F8_E8M0', shape: [D / 32, 3 * D / 32] });
        dt.set('mtp.0.main_norm.weight', { dtype: 'BF16', shape: [D] });
        dt.set('mtp.1.norm.weight', { dtype: 'BF16', shape: [D] });
        dt.set('mtp.1.markov_head.embed.weight', { dtype: 'BF16', shape: [V, 32] });
        dt.set('mtp.1.markov_head.head.weight', { dtype: 'BF16', shape: [V, 32] });
        dt.set('mtp.1.confidence_head.proj.weight', { dtype: 'BF16', shape: [1, D + 32] });
        const where = (k) => ({ path: 'x', at: 0, bytes: count(dt.get(k).shape) });
        const count = (sh) => sh.reduce((a, b) => a + b, 1);
        const dd = describe(dc, dt, { dtype: 'q8', where });
        const dm = dd.manifest;
        const mtpE = Object.fromEntries((dm?.files['mtp.bin'] ?? []).map((e) => [e.name, e.dtype]));
        ok('DSpark: mtp.bin holds both stages\' block tensors, stage 0\'s main_proj/main_norm, stage 1\'s heads',
            dd.errors.length === 0 && dd.warnings.length === 0 && mtpE['mtp.0.wq_a'] === 'q8' && mtpE['mtp.1.wo_b'] === 'q8'
            && mtpE['mtp.0.main_proj'] === 'q8' && mtpE['mtp.0.main_norm'] === 'f32' && mtpE['mtp.0.router'] === 'f32'
            && mtpE['mtp.1.markov_head'] === 'q8' && mtpE['mtp.1.confidence'] === 'f32' && !('mtp.1.main_proj' in mtpE)
            && !('mtp.0.norm' in mtpE) && !Object.keys(mtpE).some((n) => /comp_|idx_|engram/.test(n)),
            JSON.stringify({ errors: dd.errors, warnings: dd.warnings, mtpE }));
        ok('DSpark: one expert file per stage, 8 mxfp4 records each, and the config in manifest.mtp.dspark',
            dm.experts['mtp.0'].file === 'mtp.0.experts.bin' && dm.experts['mtp.1'].experts === 8
            && dd.files['mtp.1.experts.bin'].count === 8 && dm.experts['mtp.1'].slices[0].dtype === 'mxfp4'
            && same(dm.mtp, { file: 'mtp.bin', draft_vocab: V, dspark: { stages: 2, block_size: 3, noise_token_id: 299,
                target_layers: [3, 4, 5], markov_rank: 32, n_routed_experts: 8, top_k: 2, window: 4,
                prefix: ['mtp.0.', 'mtp.1.'], experts: ['mtp.0', 'mtp.1'] } }),
            JSON.stringify(dm.mtp));
        const miss = new Map(dt); miss.delete('mtp.1.markov_head.head.weight');
        const dMiss = describe(dc, miss, { dtype: 'q8', where });
        ok('DSpark: an incomplete draft head converts the backbone without it, with a warning naming the tensor',
            dMiss.errors.length === 0 && !dMiss.manifest.mtp && !('mtp.bin' in dMiss.files)
            && !Object.keys(dMiss.manifest.experts).some((k) => k.startsWith('mtp'))
            && dMiss.warnings.some((w) => /skipped optional DSpark draft head: mtp\.1 is missing markov_head\.head\.weight/.test(w)),
            JSON.stringify(dMiss.warnings));
        const wide = new Map(dt); wide.set('mtp.0.main_proj.weight', { dtype: 'F8_E4M3', shape: [D, 2 * D] });
        wide.set('mtp.0.main_proj.scale', { dtype: 'F8_E8M0', shape: [D / 32, 2 * D / 32] });
        ok('DSpark: a main_proj that does not take every target layer is skipped with a warning',
            describe(dc, wide, { dtype: 'q8', where }).warnings.some((w) => /main_proj is \[64,128\], expected \[64,192\]/.test(w)));
        const ratio = structuredClone(dc); ratio.text_config.compress_ratios[7] = 1;
        ok('DSpark: a compressed draft stage is skipped with a warning',
            describe(ratio, dt, { dtype: 'q8', where }).warnings.some((w) => /window-only/.test(w)));
        ok('without dspark_block_size, mtp.* tensors are dropped unread (the fixture\'s)',
            !man.mtp && !('mtp.bin' in man.files));
    }

    ok('the release is the original, not a re-quantized copy',
        reupload({ id: 'deepseek-ai/DeepSeek-V4.1-Flash-1214', files: ['model.safetensors.index.json'], config: cfg }) === null
        && reupload({ id: 'x/DeepSeek-V4.1-Flash-1214-FP8', files: ['model.safetensors.index.json'],
                      config: { ...cfg, quantization_config: { quant_method: 'fp8', weight_block_size: [128, 128] } } }) !== null);
    ok('a family the verdicts know', familyOf('deepseek_v41_text') === 'DeepSeek V4.1');
}

fs.rmSync(tmp, { recursive: true, force: true });
console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
