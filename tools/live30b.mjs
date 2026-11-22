// Milestone C driver: one headless tab holds all 50 positions of
// Qwen3-Coder-30B-A3B q8 with experts on OPFS disk, prompts itself, and
// reports tok/s + the store's counters. The Chrome profile persists across
// runs, so the ~29 GB ingest happens once.
import { spawn } from 'node:child_process';
// With a healthy driver the RTX 3060 is Chrome's default WebGPU adapter
// (every GPU test this session got it). The adapter assertion after boot
// is the guard against a silent iGPU fallback; pinning the Vulkan ICD
// destabilised Chrome's GPU process, so it is not done here.
import { serve } from '/home/lorand/Coding/ClusterChat/tools/harness/serve.mjs';
import { launch } from '/home/lorand/Coding/ClusterChat/tools/harness/cdp.mjs';

const ROOT = '/home/lorand/Coding/ClusterChat';
const SCRATCH = '/tmp/claude-1000/-home-lorand-Coding-ClusterChat/a5f085e7-62d6-4e88-a1de-b6771a59a887/scratchpad';
const PROFILE = `${process.env.HOME}/.cache/clusterchat-30b-profile`;
const WEIGHTS = 'weights/qwen3-coder-30b-a3b';
const QUERY = process.env.QUERY ??
    'role=worker&at=0-50&sessions=2&ctx=4096&experts=disk&expertram=4&expertvram=3';
const PROMPTS = [
    'Write a Python function that returns the n-th Fibonacci number, with a docstring.',
    'Write a Python function that checks whether a string is a palindrome, with a docstring.',
];
const MAX_TOKENS = Number(process.env.MAX_TOKENS ?? 64);

const freePort = () => new Promise(async (res) => {
    const { createServer } = await import('node:net');
    const s = createServer();
    s.listen(0, '127.0.0.1', () => { const { port } = s.address(); s.close(() => res(port)); });
});

const port = await freePort();
const signal = spawn('node', ['signal-server.js'], {
    cwd: ROOT,
    env: { ...process.env, PORT: String(port), WEIGHTS_URL: `/${WEIGHTS}`,
           N_LAYER: '48', MIN_BLOCKS: '1' },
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
console.log(`query: ${QUERY}`);

let lastProgress = 0;
const tab = await browser.tab(
    `http://localhost:${http.port}/web/dev/harness.html?${QUERY}&wire=bc&label=w0`,
    { onConsole: (kind, text) => {
        if (/^\s*PASS/.test(text)) return;
        // Throttle the per-MiB progress spam to one line per 2s.
        if (/MiB|…/.test(text) && Date.now() - lastProgress < 2000) return;
        lastProgress = Date.now();
        console.log(`  [${kind}] ${text.slice(0, 220)}`);
    } });
await tab.waitFor('window.harness');

console.log('\n=== boot (first run ingests ~29 GB of experts into OPFS) ===');
const t0 = Date.now();
const info = await tab.eval('window.harness.boot()', { timeout: 3600000 });
console.log(`boot: ${((Date.now() - t0) / 1000).toFixed(0)}s ->`, JSON.stringify(info).slice(0, 500));
if (info.error) { process.exitCode = 1; throw new Error(`boot failed: ${info.note}`); }
console.log(`gpu adapter: ${info.gpu}`);
if (!/nvidia/i.test(info.gpu ?? '')) { process.exitCode = 1; throw new Error(`refusing to run on a non-nvidia adapter: ${info.gpu} — pin the ICD`); }

const stats0 = await tab.eval('window.harness.stats()');
console.log('\nrunner after boot:', JSON.stringify(stats0.runner).slice(0, 600));

console.log('\n=== prompt ===');
const t1 = Date.now();
const runs = [];
for (let i = 0; i < PROMPTS.length; i++) {
    const tt = Date.now();
    const r = (await tab.eval(`window.harness.run(${JSON.stringify({
        prompts: [PROMPTS[i]], fresh: true, opts: { maxTokens: MAX_TOKENS, loop: true } })})`,
        { timeout: 1800000 }))[0];
    const dt = (Date.now() - tt) / 1000;
    runs.push(r);
    console.log(`turn ${i} (${i === 0 ? 'cold' : 'warm'}): ok=${r.ok} tokens=${r.ids?.length} `
        + `in ${dt.toFixed(1)}s = ${((r.ids?.length ?? 0) / dt).toFixed(2)} tok/s`);
    console.log('  text:', JSON.stringify(r.text ?? r.reply ?? '').slice(0, 300));
}
const wall = 0;
const stats1 = await tab.eval('window.harness.stats()');
console.log('\nrunner after turn:', JSON.stringify(stats1.runner).slice(0, 900));
const e = stats1.runner?.experts;
if (e) {
    const toks = runs[0]?.ids?.length ?? 0;
    console.log(`\nexperts: cuts=${e.moeCuts} cutMs/cut=${(e.cutMs / Math.max(1, e.moeCuts)).toFixed(2)} `
        + `poolHit%=${(100 * e.poolHits / Math.max(1, e.poolHits + e.poolMisses)).toFixed(1)} `
        + `t1Hits=${e.t1Hits} diskReads=${e.diskReads} diskMiB=${(e.diskBytes / 2 ** 20).toFixed(0)} `
        + `diskWaitMs/tok=${(e.diskWaitMs / Math.max(1, toks)).toFixed(0)} `
        + `regionLoads=${e.regionLoads} P=${e.P} vramMiB=${(e.vram / 2 ** 20).toFixed(0)} ramMiB=${(e.ram / 2 ** 20).toFixed(0)}`);
    console.log(`coalesced=${stats1.runner.coalesced} chunks=${stats1.runner.coalescedChunks} tok/s=${(toks / wall).toFixed(2)}`);
}
await tab.close?.();
await browser.close();
await http.close();
signal.kill();
process.exit(0);
