// Live Qwen 4 bring-up driver: one headless tab holds every position of a
// Qwen 4 q8 checkpoint with experts on OPFS disk, prompts itself, and checks
// the success bar: pleRows == rows-per-token * fed tokens, bit-stable greedy
// across a reload, and a decode tok/s print with the store's counters.
// The Chrome profile persists across runs, so the OPFS ingest happens once.
//
//   node tools/liveflash.mjs                                     # Qwen4-35B-A3B (default)
//   node tools/liveflash.mjs --model qwen3.8-flash-next
//   WEIGHTS=weights/tiny-qwen4 QUERY='role=worker&at=0-10&experts=ram&expertram=0.01&expertvram=0.0006' \
//     node tools/liveflash.mjs                                   # offline smoke on the fixture
//
// Serve params default to tools/flashnext-budget.mjs's dry run for the chosen
// model (see docs/runbook-flash-next.md).
import { spawn } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join, resolve } from 'node:path';
// With a healthy driver the discrete card is Chrome's default WebGPU adapter.
// The adapter assertion after boot is the guard against a silent iGPU
// fallback; pinning the Vulkan ICD destabilised Chrome's GPU process, so it
// is not done here (see HANDOFF-qwen4-DE.md).
import { serve } from './harness/serve.mjs';
import { launch } from './harness/cdp.mjs';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);
const argVal = (flag, def) => {
    const i = argv.indexOf(flag);
    return i >= 0 && i + 1 < argv.length ? argv[i + 1] : def;
};
const PRESETS = {
    'qwen4-35b-a3b': {
        weights: 'weights/qwen4-35b-a3b-q8',
        profile: `${process.env.HOME}/.cache/clusterchat-qwen4-35b-profile`,
        expertvram: '1.50',
    },
    'qwen3.8-flash-next': {
        weights: 'weights/qwen3.8-flash-next',
        profile: `${process.env.HOME}/.cache/clusterchat-flashnext-profile`,
        expertvram: '2.57',
    },
};
const MODEL = argVal('--model', process.env.MODEL ?? 'qwen4-35b-a3b');
const preset = PRESETS[MODEL] ?? PRESETS['qwen4-35b-a3b'];
const WEIGHTS = process.env.WEIGHTS ?? preset.weights;
const PROFILE = process.env.PROFILE ?? preset.profile;
const manifest = JSON.parse(readFileSync(join(ROOT, WEIGHTS, 'manifest.json'), 'utf8'));
const POSITIONS = manifest.n_layer + 2;
// The counter's own arithmetic (stage.js): rows injected per fed token.
const ROWS_PER_TOK = manifest.ple
    ? (manifest.ple.ngram_size - 1) * manifest.ple.heads_per_ngram : 0;
// share=0 keeps the pleRows ledger exact: with sharing on, a later turn's
// common prefix is answered from reused pages and its rows are legitimately
// never recomputed, so pleRows falls short of the fed-token sum.
const QUERY = process.env.QUERY ?? `role=worker&at=0-${POSITIONS}&sessions=2&ctx=4096`
    + `&snapslots=2&share=0&experts=disk&expertram=4&expertvram=${preset.expertvram}`;
const PROMPTS = [
    'Write a Python function that returns the n-th Fibonacci number, with a docstring.',
    'Write a Python function that checks whether a string is a palindrome, with a docstring.',
];
const MAX_TOKENS = Number(process.env.MAX_TOKENS ?? 64);

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};

const freePort = () => new Promise(async (res) => {
    const { createServer } = await import('node:net');
    const s = createServer();
    s.listen(0, '127.0.0.1', () => { const { port } = s.address(); s.close(() => res(port)); });
});

const port = await freePort();
const signal = spawn('node', ['signal-server.js'], {
    cwd: ROOT,
    env: { ...process.env, PORT: String(port), WEIGHTS_URL: `/${WEIGHTS}`,
           N_LAYER: String(manifest.n_layer), MIN_BLOCKS: '1' },
    stdio: ['ignore', 'pipe', 'pipe'],
});
await new Promise((res, rej) => {
    let out = '';
    const t = setTimeout(() => rej(new Error(`signal silent:\n${out}`)), 15000);
    signal.stdout.on('data', (d) => { out += d; if (/signaling on ws:/.test(out)) { clearTimeout(t); res(); } });
    signal.on('exit', (c) => rej(new Error(`signal exited ${c}:\n${out}`)));
});
const http = await serve({ root: ROOT, signalPort: port });
const browser = await launch({ profile: PROFILE });
console.log(`signal :${port}, files :${http.port}, profile ${PROFILE}`);
console.log(`weights ${WEIGHTS} (${manifest.n_layer} layers, ple ${ROWS_PER_TOK} rows/tok)`);
console.log(`query: ${QUERY}`);

let lastProgress = 0;
const onConsole = (kind, text) => {
    if (/^\s*PASS/.test(text)) return;
    // Throttle the per-MiB progress spam to one line per 2s.
    if (/MiB|…/.test(text) && Date.now() - lastProgress < 2000) return;
    lastProgress = Date.now();
    console.log(`  [${kind}] ${text.slice(0, 220)}`);
};
const openTab = () => browser.tab(
    `http://localhost:${http.port}/web/dev/harness.html?${QUERY}&wire=bc&label=w0`,
    { onConsole });

// Boot a tab and return it with its boot info; asserts the adapter.
async function boot(tab, what) {
    const t0 = Date.now();
    const info = await tab.eval('window.harness.boot()', { timeout: 3600000 });
    console.log(`${what}: ${((Date.now() - t0) / 1000).toFixed(0)}s ->`,
        JSON.stringify(info).slice(0, 500));
    if (info.error) { process.exitCode = 1; throw new Error(`boot failed: ${info.note}`); }
    console.log(`gpu adapter: ${info.gpu}`);
    if (!process.env.SKIP_ADAPTER_CHECK && !/nvidia/i.test(info.gpu ?? '')) {
        process.exitCode = 1;
        throw new Error(`refusing to run on a non-nvidia adapter: ${info.gpu} — pin the ICD`);
    }
    return info;
}

// One fresh greedy turn; returns the run row plus its wall seconds and the
// conversation length (prompt + reply tokens, for the pleRows ledger).
async function turn(tab, prompt) {
    const t0 = Date.now();
    const r = (await tab.eval(`window.harness.run(${JSON.stringify({
        prompts: [prompt], fresh: true, opts: { maxTokens: MAX_TOKENS, loop: true } })})`,
        { timeout: 1800000 }))[0];
    const wall = (Date.now() - t0) / 1000;
    const s = await tab.eval('window.harness.stats()');
    return { ...r, wall, ctxLen: s.ctxLen, stats: s };
}

let tab = await openTab();
await tab.waitFor('window.harness');
console.log('\n=== boot (the first run ingests the experts into OPFS) ===');
await boot(tab, 'boot');
console.log('\nrunner after boot:',
    JSON.stringify((await tab.eval('window.harness.stats()')).runner).slice(0, 600));

console.log('\n=== turns (cold, then warm) ===');
const runs = [];
for (let i = 0; i < PROMPTS.length; i++) {
    const r = await turn(tab, PROMPTS[i]);
    runs.push(r);
    console.log(`turn ${i} (${i === 0 ? 'cold' : 'warm'}): ok=${r.ok} tokens=${r.ids?.length} `
        + `ctxLen=${r.ctxLen} in ${r.wall.toFixed(1)}s = `
        + `${((r.ids?.length ?? 0) / r.wall).toFixed(2)} tok/s`);
    console.log('  text:', JSON.stringify(r.text ?? r.reply ?? '').slice(0, 300));
    ok(`turn ${i} completed`, r.ok === true, JSON.stringify(r).slice(0, 200));
}

// --- the E success bar ---
const last = runs[runs.length - 1].stats;
const e = last.runner?.experts;
if (e) {
    const toks = runs.reduce((a, r) => a + (r.ids?.length ?? 0), 0);
    const wall = runs.reduce((a, r) => a + r.wall, 0);
    console.log(`\nexperts: cuts=${e.moeCuts} cutMs/cut=${(e.cutMs / Math.max(1, e.moeCuts)).toFixed(2)} `
        + `poolHit%=${(100 * e.poolHits / Math.max(1, e.poolHits + e.poolMisses)).toFixed(1)} `
        + `t1Hits=${e.t1Hits} diskReads=${e.diskReads} diskMiB=${(e.diskBytes / 2 ** 20).toFixed(0)} `
        + `diskWaitMs/tok=${(e.diskWaitMs / Math.max(1, toks)).toFixed(0)} `
        + `regionLoads=${e.regionLoads} P=${e.P} shared=${e.shared} `
        + `vramMiB=${(e.vram / 2 ** 20).toFixed(0)} ramMiB=${(e.ram / 2 ** 20).toFixed(0)}`);
    console.log(`coalesced=${last.runner.coalesced} chunks=${last.runner.coalescedChunks} `
        + `overall tok/s=${(toks / wall).toFixed(2)}`);
    ok('the store cut on every pass', e.moeCuts > 0, `moeCuts=${e.moeCuts}`);
}

if (ROWS_PER_TOK) {
    // Every fed token crosses the PLE block once, the final sampled one
    // included, so a fresh turn feeds exactly ctxLen tokens and the ledger
    // over the turns is sum(ctxLen) — exact only with share=0 (see QUERY):
    // sharing answers a repeated prefix from reused pages, whose rows are
    // legitimately never recomputed.
    const pleRows = last.runner?.pleRows ?? 0;
    const fed = runs.reduce((a, r) => a + r.ctxLen, 0);
    const sharing = !/(^|&)share=0(&|$)/.test(QUERY);
    console.log(`pleRows=${pleRows} = ${pleRows / ROWS_PER_TOK} tokens x ${ROWS_PER_TOK}; `
        + `fed by the ledger: ${fed}${sharing ? ' (sharing on: reuse may skip rows)' : ''}`);
    ok('pleRows is whole tokens', pleRows % ROWS_PER_TOK === 0, `${pleRows} % ${ROWS_PER_TOK}`);
    ok(sharing ? 'pleRows <= rows/tok x fed tokens' : 'pleRows == rows/tok x fed tokens',
        sharing ? pleRows <= ROWS_PER_TOK * fed && pleRows > 0
                : pleRows === ROWS_PER_TOK * fed,
        `${pleRows} vs ${ROWS_PER_TOK} * ${fed}`);
}

console.log('\n=== reload: greedy decode must be bit-stable across boots ===');
await tab.close?.();
tab = await openTab();
await tab.waitFor('window.harness');
await boot(tab, 'reboot');
const again = await turn(tab, PROMPTS[0]);
console.log(`replay: ok=${again.ok} tokens=${again.ids?.length} in ${again.wall.toFixed(1)}s = `
    + `${((again.ids?.length ?? 0) / again.wall).toFixed(2)} tok/s`);
ok('the replay completed', again.ok === true);
ok('greedy ids are bit-stable across the reload',
    JSON.stringify(again.ids) === JSON.stringify(runs[0].ids),
    `first ${JSON.stringify(runs[0].ids?.slice(0, 8))}... again ${JSON.stringify(again.ids?.slice(0, 8))}...`);

await tab.close?.();
await browser.close();
await http.close();
signal.kill();
console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail || process.exitCode ? 1 : 0);
