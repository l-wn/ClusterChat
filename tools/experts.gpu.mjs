// Headless run of the expert-offload bit-equality suite (web/dev/
// experts.test.js): serves the repo, opens web/dev.html in headless Chrome,
// and fails on any FAIL row in the "expert offload" section. The suite builds
// its own random weights, so no fixture is needed; ?weights= only keeps the
// page's later stages quiet.
//
//   node tools/experts.gpu.mjs

import { serve } from './harness/serve.mjs';
import { launch } from './harness/cdp.mjs';

const ROOT = new URL('..', import.meta.url).pathname;

const srv = await serve({ root: ROOT });
const chrome = await launch({});

let done;
const fin = new Promise((r) => { done = r; });
const rows = [];
let inSection = false;
const tab = await chrome.tab(
    `http://127.0.0.1:${srv.port}/web/dev.html?weights=/weights/tiny-moe`,
    { onConsole: (kind, text) => {
        if (/^--- expert offload/.test(text.trim())) { inSection = true; }
        else if (/^---/.test(text.trim()) && inSection) { done('section done'); inSection = false; }
        if (inSection && /^\s*(PASS|FAIL)/.test(text)) rows.push(text);
        if (/^expert offload tests:/.test(text.trim())) rows.unshift(`  ${text.trim()}`);
        if (kind === 'error' && !/favicon/.test(text)) { rows.push(`ERROR ${text}`); done(text); }
    } });

const end = await Promise.race([fin,
    new Promise((r) => { setTimeout(() => r('TIMEOUT'), 300000); })]);
for (const row of rows) console.log(row.trimEnd());
const bad = rows.filter((r) => /^\s*(FAIL|ERROR)/.test(r));
const ok = end !== 'TIMEOUT' && !bad.length && rows.length > 1;

await tab.close?.();
await chrome.close();
await srv.close();
console.log(ok ? '\nexpert offload: all green' : `\nexpert offload: FAILED (${end})`);
process.exit(ok ? 0 : 1);
