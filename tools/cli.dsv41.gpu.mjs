// End-to-end GPU smoke test for DeepSeek-V4.1 (`weights/.hf-tiny-dsv41`):
//   1. Serves the raw HF release-format fixture via `raw:http://…/.hf-tiny-dsv41:f32`
//      so every peer exercises live online conversion + MXFP4 expert ingest +
//      Engram tokenMap / EngramHasher / shard range reads.
//   2. Records a 2-turn greedy reference conversation on a browser WebGPU worker.
//   3. Replaces the browser worker with a single `clusterchat connect demo --lend max`
//      CLI peer (Dawn WebGPU + `cli/hf-cache.js` + `cli/engram.js`), restarts it
//      once to verify cached weights + cached Engram tables on disk, and checks
//      exact token-for-token parity from:
//        - a browser spectator tab prompting through the CLI's Dawn GPU,
//        - `/v1/chat/completions` Turn 1 + Turn 2 KV continuation,
//        - `/v1/messages` (Anthropic SSE stream).
//   4. Mints a private `#mesh=…&experts=disk` invite and verifies a disk-offloaded
//      CLI peer (`fsExpertDisk` + MXFP4 `ExpertStore` + `cachedEngramReader`)
//      produces the exact same greedy reply.
//
//   timeout 400 node tools/cli.dsv41.gpu.mjs
//   timeout 400 node tools/cli.dsv41.gpu.mjs --pipelined   the CLI peers run with
//       `--pipelined` (pipelined speculation, S4b): the same parity checks

import { randomBytes } from 'node:crypto';
import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { readdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { launch } from './harness/cdp.mjs';
import { serve } from './harness/serve.mjs';

const ROOT = new URL('..', import.meta.url).pathname;
const L = 10; // weights/.hf-tiny-dsv41 has 10 layers (12 positions)
const PROMPTS = ['Tell me about the sea.', 'And the sky?'];
const MAX = 16;

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};

function freePort() {
    return new Promise((res, rej) => {
        const s = createServer();
        s.on('error', rej);
        s.listen(0, '127.0.0.1', () => {
            const p = s.address().port;
            s.close(() => res(p));
        });
    });
}

const sigPort = await freePort();
const http = await serve({ root: ROOT, signalPort: sigPort });
const server = `http://localhost:${http.port}`;
const rawWeights = `raw:${server}/weights/.hf-tiny-dsv41:f32`;

const sig = spawn('node', ['signal-server.js'], {
    cwd: ROOT,
    stdio: ['ignore', 'pipe', 'pipe'],
    env: {
        ...process.env,
        PORT: String(sigPort),
        WEIGHTS_URL: rawWeights,
        N_LAYER: String(L),
        MIN_BLOCKS: '1',
        MODEL_SOURCES: 'hf,raw',
        MODEL_ORIGINS: server,
    },
});
await new Promise((res, rej) => {
    let err = '';
    sig.stderr.on('data', (d) => { err += d; });
    sig.stdout.on('data', (d) => /signaling on ws:/.test(d) && res());
    sig.once('exit', (code) => rej(new Error(`signal-server exited with ${code}:\n${err}`)));
    setTimeout(() => rej(new Error(`signal-server did not start in 30s:\n${err}`)), 30000);
});

const browser = await launch();
let cli = null;
const home = mkdtempSync(join(tmpdir(), 'cc-dsv41-'));
const env = { ...process.env, XDG_CACHE_HOME: `${home}/cache`, XDG_CONFIG_HOME: `${home}/config` };

const open = async (q) => {
    const tab = await browser.tab(`${server}/web/dev/harness.html?${q}`);
    await tab.waitFor('window.harness');
    const info = await tab.eval('window.harness.boot()');
    if (info.error) throw new Error(info.note);
    return tab;
};
const run = (tab) => tab.eval(
    `window.harness.run(${JSON.stringify({ prompts: PROMPTS, fresh: false, opts: { maxTokens: MAX } })})`)
    .then((r) => {
        const bad = r.find((x) => !x.ok);
        if (bad) throw new Error(`harness turn failed: ${bad.error}`);
        return r.map((x) => x.text.trimEnd());
    });
async function covered(tab, timeout = 60000) {
    const until = Date.now() + timeout;
    for (;;) {
        const s = await tab.eval('window.harness.stats()');
        if (s.connected && s.r >= 1) return;
        if (Date.now() > until) throw new Error(`mesh not ready after ${timeout / 1000}s: ${JSON.stringify(s)}`);
        await new Promise((r) => setTimeout(r, 100));
    }
}

async function startCli(targetArg, port, token) {
    const t0 = Date.now();
    const args = ['cli/bin.js', 'connect', targetArg,
        ...(targetArg === 'demo' ? ['--server', server] : []),
        '--port', String(port), '--token', token, '--lend', 'max',
        ...(process.argv.includes('--pipelined') ? ['--pipelined'] : [])];
    const proc = spawn('node', args, { cwd: ROOT, stdio: ['ignore', 'pipe', 'pipe'], env });
    cli = proc;
    let out = '';
    proc.stderr.on('data', (d) => { out += d; });
    await new Promise((res, rej) => {
        const timer = setTimeout(() => rej(new Error(`CLI not lending after 150s:\n${out}`)), 150000);
        proc.stdout.on('data', (d) => {
            out += d;
            if (/gpu\s+lending \d+(\.\d)? [GMK]B/i.test(out)) {
                clearTimeout(timer);
                res();
            }
        });
        proc.once('exit', (code) => {
            clearTimeout(timer);
            rej(new Error(`clusterchat exited with ${code}:\n${out}`));
        });
    });

    // Wait until the CLI peer holds the full 12-position model ([0, L + 2]).
    const api = `http://127.0.0.1:${port}`;
    const auth = { authorization: `Bearer ${token}` };
    const deadline = Date.now() + 120000;
    let st = null;
    while (Date.now() < deadline) {
        st = await fetch(`${api}/clusterchat`, { headers: auth }).then((x) => x.json()).catch(() => null);
        if (st?.lending?.phase === 'lending'
            && st.lending.held?.[0] === 0 && st.lending.held?.[1] === L + 2) {
            break;
        }
        await new Promise((r) => setTimeout(r, 250));
    }
    if (!(st?.lending?.held?.[0] === 0 && st?.lending?.held?.[1] === L + 2)) {
        throw new Error(`CLI did not cover [0, ${L + 2}] within timeout: ${JSON.stringify(st?.lending)}\n${out}`);
    }
    return { out, seconds: (Date.now() - t0) / 1000, status: st };
}

async function stopCli() {
    if (!cli) return;
    const p = cli;
    cli = null;
    await new Promise((res) => {
        p.once('exit', res);
        p.kill('SIGINT');
        setTimeout(() => { try { p.kill('SIGKILL'); } catch {} res(); }, 5000);
    });
}

try {
    // 1. Browser worker reference over raw:.hf-tiny-dsv41:f32
    const w = await open(`role=worker&at=0-${L + 2}&label=w`);
    const s1 = await open('role=spectator&label=s1');
    await covered(s1);
    const want = await run(s1);
    console.log(`browser worker (tiny-dsv41): ${JSON.stringify(want)}`);
    ok('browser worker generated non-empty 2-turn reference', want.length === 2 && want[0].length > 0 && want[1].length > 0);
    await w.close();
    await s1.close();

    // 2. CLI resident peer: cold start stages weights + Engram tables into hf-cache
    const port1 = await freePort();
    const token = randomBytes(16).toString('base64url');
    await startCli('demo', port1, token);

    const hfRoot = join(home, 'cache', 'clusterchat', 'hf');
    const hfDirs = readdirSync(hfRoot);
    const cachedFiles = hfDirs.length ? readdirSync(join(hfRoot, hfDirs[0])) : [];
    ok('cold CLI start cached converted blocks + held Engram tables (layers 1 & 4) on disk',
        ['block_00.bin', 'block_09.bin',
         'engram_L01.weight.bin', 'engram_L01.scale.bin',
         'engram_L04.weight.bin', 'engram_L04.scale.bin'].every((f) => cachedFiles.includes(f)),
        JSON.stringify(cachedFiles));
    await stopCli();

    // 3. Warm CLI restart from disk cache + browser spectator + OpenAI & Anthropic bridges
    const warm = await startCli('demo', port1, token);
    console.log(`cli warm start holding [0, ${L + 2}] in ${warm.seconds.toFixed(1)} s`);
    ok('warm CLI found Dawn GPU and holds full range', /✓ gpu/.test(warm.out) && warm.status.lending.share === 1);

    const s2 = await open('role=spectator&label=s2');
    await covered(s2);
    const gotBrowser = await run(s2);
    ok('browser spectator prompting through CLI Dawn GPU matches browser worker',
        JSON.stringify(gotBrowser) === JSON.stringify(want),
        `got ${JSON.stringify(gotBrowser)} vs want ${JSON.stringify(want)}`);
    await s2.close();

    const api1 = `http://127.0.0.1:${port1}`;
    const auth = { authorization: `Bearer ${token}`, 'content-type': 'application/json' };

    // OpenAI /v1/chat/completions Turn 1
    const r1 = await fetch(`${api1}/v1/chat/completions`, {
        method: 'POST',
        headers: auth,
        body: JSON.stringify({
            messages: [{ role: 'user', content: PROMPTS[0] }],
            temperature: 0,
            max_tokens: MAX,
        }),
    }).then((x) => x.json());
    const c1 = r1.choices?.[0]?.message?.content?.trimEnd();
    ok('OpenAI bridge Turn 1 matches browser worker', c1 === want[0], `got ${JSON.stringify(c1)}`);

    // OpenAI /v1/chat/completions Turn 2 (KV continuation without rewind!)
    const r2 = await fetch(`${api1}/v1/chat/completions`, {
        method: 'POST',
        headers: auth,
        body: JSON.stringify({
            messages: [
                { role: 'user', content: PROMPTS[0] },
                { role: 'assistant', content: r1.choices?.[0]?.message?.content ?? '' },
                { role: 'user', content: PROMPTS[1] },
            ],
            temperature: 0,
            max_tokens: MAX,
        }),
    }).then((x) => x.json());
    const c2 = r2.choices?.[0]?.message?.content?.trimEnd();
    ok('OpenAI bridge Turn 2 KV continuation matches browser worker', c2 === want[1],
        `got ${JSON.stringify(c2)} (cached=${r2.usage?.prompt_tokens_details?.cached_tokens})`);
    ok('Turn 2 reused Turn 1 cached context', (r2.usage?.prompt_tokens_details?.cached_tokens ?? 0) > 0,
        JSON.stringify(r2.usage));

    // Anthropic /v1/messages SSE stream
    const sseText = await fetch(`${api1}/v1/messages`, {
        method: 'POST',
        headers: { ...auth, 'anthropic-version': '2023-06-01' },
        body: JSON.stringify({
            model: 'tiny-dsv41',
            max_tokens: MAX,
            temperature: 0,
            stream: true,
            messages: [{ role: 'user', content: PROMPTS[0] }],
        }),
    }).then((x) => x.text());
    let streamed = '';
    for (const line of sseText.split('\n')) {
        if (!line.startsWith('data: ')) continue;
        const ev = JSON.parse(line.slice(6));
        if (ev.type === 'content_block_delta' && ev.delta?.type === 'text_delta') {
            streamed += ev.delta.text;
        }
    }
    ok('Anthropic /v1/messages SSE stream matches browser worker', streamed.trimEnd() === want[0],
        `got ${JSON.stringify(streamed.trimEnd())}`);

    await stopCli();

    // 4. Private room with `#experts=disk`: MXFP4 ExpertStore disk tier + fsExpertDisk + cachedEngramReader
    const port2 = await freePort();
    const secret = randomBytes(16).toString('base64url');
    const invite = `${server}/chat#mesh=${secret}&experts=disk`;
    await startCli(invite, port2, token);

    const api2 = `http://127.0.0.1:${port2}`;
    const rDisk = await fetch(`${api2}/v1/chat/completions`, {
        method: 'POST',
        headers: auth,
        body: JSON.stringify({
            messages: [{ role: 'user', content: PROMPTS[0] }],
            temperature: 0,
            max_tokens: MAX,
        }),
    }).then((x) => x.json());
    const cDisk = rDisk.choices?.[0]?.message?.content?.trimEnd();
    ok('MXFP4 disk-offloaded CLI peer (#experts=disk) matches resident reply',
        cDisk === want[0], `got ${JSON.stringify(cDisk)}`);
    const expRoot = join(home, 'cache', 'clusterchat', 'experts');
    ok('fsExpertDisk ingested MXFP4 expert files on disk', readdirSync(expRoot).length > 0);
} finally {
    await stopCli();
    await browser.close?.();
    await http.close?.();
    sig.kill('SIGKILL');
    rmSync(home, { recursive: true, force: true });
}

console.log(`\n${pass} passed, ${fail} failed`);
setTimeout(() => process.exit(fail ? 1 : 0), 500);
