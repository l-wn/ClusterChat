// Headless run of web/dev/kernels.test.js (the dev page's stage 1): serves
// the repo, opens dev.html, scrapes the kernel-test rows, exits nonzero on
// any FAIL/ERROR or a timeout.
//
//   node tools/kernels.gpu.mjs [filter]
//
// `filter` narrows the printed PASS rows (FAILs and the summary always
// print). The dev page runs the full suite either way.
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';
import { serve } from './harness/serve.mjs';
import { launch } from './harness/cdp.mjs';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const FILTER = process.argv[2] ?? '';

const srv = await serve({ root: ROOT });
const chrome = await launch({});

let done;
const fin = new Promise((r) => { done = r; });
const rows = [];
const tab = await chrome.tab(
    `http://127.0.0.1:${srv.port}/web/dev.html?weights=/weights/tiny-test`,
    { onConsole: (kind, text) => {
        if (/^(PASS|FAIL)/.test(text.trim())) rows.push(text.trim());
        if (/^kernel tests:/.test(text.trim())) rows.unshift(text.trim());
        // The page moves on to its next stage once the kernel suite is done.
        if (/^--- architecture smoke/.test(text.trim())) done('kernels done');
        if (kind === 'error' && !/favicon/.test(text)) { rows.push(`ERROR ${text}`); done(text); }
    } });

const end = await Promise.race([fin,
    new Promise((r) => { setTimeout(() => r('TIMEOUT'), 240000); })]);
for (const row of rows) {
    if (!FILTER || row.includes(FILTER) || /^(kernel tests|ERROR|FAIL)/.test(row)) console.log(row);
}
const bad = rows.filter((r) => /^(FAIL|ERROR)/.test(r));
await tab.close?.();
await chrome.close();
await srv.close();
console.log(bad.length || end === 'TIMEOUT' ? `\nFAILED (${end})` : '\nall green');
process.exit(bad.length || end === 'TIMEOUT' ? 1 : 0);
