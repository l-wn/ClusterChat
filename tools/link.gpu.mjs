// A cluster from a pasted link, end to end, on this machine: the dev site
// (Caddy and the signaling server), the create page in headless Chrome
// checking HuggingFace links, then a private cluster created from one and
// used by several tabs on the one GPU (tools/load.mjs drives the chat page).
// Needs Chrome, Caddy, a GPU and the network.
//
//   node tools/link.gpu.mjs                       the three default links
//   node tools/link.gpu.mjs <link> [<link> ...]   check these; the cluster is
//                                                 made from the last that runs
//   --peers N     tabs that lend the GPU (default 2)
//   --turns N     prompts the one chatting visitor sends (default 2)
//   --shots DIR   save a screenshot of the create page after each check
//
// What it shows: the verdict the create page gives each link, the invite it
// makes, and whether tabs that join by it load the model from its source and
// answer. All tabs share one GPU here, so it says nothing about peers on
// different hardware.

import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import { launch } from './harness/cdp.mjs';

const ROOT = new URL('..', import.meta.url).pathname;
const args = process.argv.slice(2);
const take = (name, def) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args.splice(i, 2)[1] : def; };
const PEERS = Number(take('peers', 2)), TURNS = Number(take('turns', 2)), SHOTS = take('shots', null);
const links = args.length ? args : [
    'mistralai/Mistral-7B-Instruct-v0.2',                               // refused: its tokenizer
    'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF',           // a re-upload: leads to its original
    'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct',                // runs
];
const SITE = 8001, SIGNAL = 8081;

const procs = [];
function run(cmd, argv, env, ready) {
    const p = spawn(cmd, argv, { cwd: ROOT, env: { ...process.env, ...env }, stdio: ['ignore', 'pipe', 'pipe'] });
    procs.push(p);
    let log = '';
    return new Promise((resolve, reject) => {
        const seen = (d) => { log += d; if (ready.test(log)) resolve(p); };
        p.stdout.on('data', seen); p.stderr.on('data', seen);
        p.on('exit', (code) => reject(new Error(`${cmd} exited with ${code}:\n${log}`)));
        setTimeout(() => reject(new Error(`${cmd} did not start:\n${log}`)), 30000);
    });
}
const stop = () => { for (const p of procs) p.kill('SIGTERM'); };
process.on('exit', stop);

await run('node', ['signal-server.js'], { PORT: String(SIGNAL), WEIGHTS_URL: '/weights/tiny-test',
    MIN_BLOCKS: '1', MODEL_SOURCES: 'hf' }, /signaling on/);
// The dev config asks remote visitors for a password; nobody is remote here,
// but Caddy will not start without a well-formed hash.
const hash = execFileSync('caddy', ['hash-password', '--plaintext', 'unused']).toString().trim();
await run('caddy', ['run', '--config', 'Caddyfile.dev'], { SIGNAL_PORT: String(SIGNAL), CHAT_PASS_HASH: hash }, /serving initial configuration|autosaved config|"msg":"serving/);

const chrome = await launch({});
const tab = await chrome.tab(`http://localhost:${SITE}/create`, {});
await tab.waitFor("!document.getElementById('bring').hidden", { timeout: 20000 });
let ran = null;
for (const [i, link] of links.entries()) {
    await tab.eval(`(() => { const el = document.getElementById('link'); el.value = ${JSON.stringify(link)};
        document.getElementById('check').click(); })()`);
    await tab.waitFor("!document.getElementById('check').disabled && !document.getElementById('linkOut').hidden", { timeout: 120000 });
    const out = JSON.parse(await tab.eval(`JSON.stringify({ text: document.getElementById('linkOut').innerText,
        bad: document.getElementById('linkOut').classList.contains('bad'),
        picked: document.querySelector('#models input:checked')?.value ?? null,
        gb: document.getElementById('num')?.textContent ?? null })`));
    console.log(`\n${link}\n  ${out.bad ? 'REFUSED' : 'RUNS'}: ${out.text.replace(/\n+/g, '\n    ')}`);
    if (!out.bad) { console.log(`  picked ${out.picked}, ${out.gb} GB for the group`); ran = out.picked; }
    if (SHOTS) {
        fs.mkdirSync(SHOTS, { recursive: true });
        const { data } = await chrome.browser.send('Page.captureScreenshot', { format: 'png' }, tab.sessionId);
        fs.writeFileSync(`${SHOTS}/create-${i + 1}.png`, Buffer.from(data, 'base64'));
    }
}
if (!ran) { console.log('\nno link ran; no cluster made'); await chrome.close(); stop(); process.exit(1); }

// Create the cluster (lending nothing from this tab) and read the invite.
await tab.eval("document.getElementById('create').click()");
await tab.waitFor("location.pathname === '/chat' && location.hash.startsWith('#mesh=')", { timeout: 20000 });
const invite = await tab.eval('location.hash');
await chrome.close();
console.log(`\ninvite: /chat${invite.slice(0, 32)}…&model=${decodeURIComponent(invite.split('&model=')[1] ?? '')}`);

// Tabs that lend the GPU, then one visitor who chats: the production page,
// driven the way a person would.
console.log(`\n${PEERS} peers and 1 visitor on this GPU:\n`);
const load = spawn('node', ['tools/load.mjs', '--url', `http://localhost:${SITE}/chat?direct=1${invite}`,
    '--contributors', String(PEERS), '--users', '1', '--turns', String(TURNS), '--tokens', '32',
    '--greedy', '--think', '1', '--ramp', '1'], { cwd: ROOT, stdio: 'inherit' });
const code = await new Promise((r) => load.on('exit', r));
stop();
process.exit(code ?? 1);
