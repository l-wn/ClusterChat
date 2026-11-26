// Runs a model straight from HuggingFace in headless Chrome: web/dev.html
// with ?weights=hf:<repo>, so the page reads config.json and the safetensors
// headers from the hub, converts each file from byte ranges as it loads it
// (web/hf/), then runs its usual checks and a generation. Needs a GPU, Chrome
// and the network.
//
//   node tools/hf.gpu.mjs                                  SmolLM2-135M, f32
//   node tools/hf.gpu.mjs hf:HuggingFaceTB/SmolLM2-135M:q8
//   node tools/hf.gpu.mjs hf:<org>/<name> --same-as /weights/<dir>
//   node tools/hf.gpu.mjs hf:<org>/<name> --cache        load twice, the second from the browser's cache
//
// --same-as also runs the page on a converted copy of the same checkpoint
// (tools/convert_hf.py's, or tools/hf-convert.mjs's) and requires every
// result row and the generated text to be identical. That is the real test:
// the two loads must put the same bytes on the GPU, so nothing downstream
// may differ, whatever the oracle tolerances make of this GPU.

import { serve } from './harness/serve.mjs';
import { launch } from './harness/cdp.mjs';

const ROOT = new URL('..', import.meta.url).pathname;
const args = process.argv.slice(2);
const sameAt = args.indexOf('--same-as');
const sameAs = sameAt >= 0 ? args.splice(sameAt, 2)[1] : null;
const cacheAt = args.indexOf('--cache');
const useCache = cacheAt >= 0 && args.splice(cacheAt, 1).length > 0;
const ref = args[0] ?? 'hf:HuggingFaceTB/SmolLM2-135M:f32';
// The page looks for a checkpoint's oracle by the last segment of its URL,
// which an hf: reference does not have; SmolLM2's is named here.
const extra = (args[1] ?? (/SmolLM2-135M/.test(ref) ? 'oracle=/oracle/smollm2' : ''))
    + (useCache ? '&hfcache=1' : '');

const srv = await serve({ root: ROOT });
const chrome = await launch({});

async function run(weights) {
    let done;
    const fin = new Promise((r) => { done = r; });
    const rows = [], notes = [];
    const t0 = Date.now();
    const tab = await chrome.tab(
        `http://127.0.0.1:${srv.port}/web/dev.html?weights=${encodeURIComponent(weights)}&${extra}`,
        { onConsole: (kind, text) => {
            // Timings differ run to run; everything else is a result.
            if (/tok\/s|uploaded in|loading | ms\b|\d s\b/.test(text)) notes.push(text);
            else rows.push(text);
            if (/all green|FAILURES above|cannot run on these kernels/.test(text)) done(text);
            if (kind === 'error' && !/favicon/.test(text)) done(`ERROR ${text}`);
        } });
    const end = String(await Promise.race([fin,
        new Promise((r) => { setTimeout(() => r('TIMEOUT'), 600000); })])).trim();
    await tab.close?.();
    return { rows, notes, end, secs: (Date.now() - t0) / 1000 };
}

const hf = await run(ref);
for (const n of hf.notes.filter((t) => /loading |uploaded in|tok\/s/.test(t))) console.log(`  ${n.trim()}`);
const pass = hf.rows.filter((r) => /^\s*PASS/.test(r)).length;
const fail = hf.rows.filter((r) => /^\s*FAIL/.test(r)).length;
console.log(`${ref}: ${pass} rows passed, ${fail} failed; ${hf.end} (${hf.secs.toFixed(1)} s)`);
let ok = /all green|FAILURES above/.test(hf.end) && hf.notes.some((t) => /tok\/s/.test(t));

// --cache: the converted files are kept in the origin private file system, so
// a second load in the same browser must give the same results without
// converting anything.
if (useCache && ok) {
    const warm = await run(ref);
    const at = hf.rows.findIndex((r, i) => r !== warm.rows[i]);
    const time = (r) => r.notes.find((t) => /uploaded in/.test(t))?.trim() ?? '?';
    if (hf.rows.length !== warm.rows.length || at !== -1) {
        ok = false;
        console.log(`the cached load differs at row ${at}:\n  cold: ${hf.rows[at]}\n  warm: ${warm.rows[at]}`);
    } else {
        console.log(`cached load identical: all ${warm.rows.length} rows\n  cold: ${time(hf)}\n  warm: ${time(warm)}`);
    }
}

if (sameAs && ok) {
    const local = await run(sameAs);
    // The two logs name their own source once; everything else must match.
    const strip = (rows) => rows.map((r) => r.replaceAll(ref, '<weights>').replaceAll(sameAs, '<weights>'));
    const a = strip(hf.rows), b = strip(local.rows);
    const at = a.findIndex((r, i) => r !== b[i]);
    if (a.length !== b.length || at !== -1) {
        ok = false;
        console.log(`differs from ${sameAs} at row ${at}:\n  hf:    ${a[at]}\n  local: ${b[at]}`);
    } else {
        console.log(`identical to ${sameAs}: all ${a.length} result rows and the generated text ` +
            `(local run ${local.secs.toFixed(1)} s)`);
    }
} else if (!sameAs && fail) {
    console.log('  rows failed; rerun with --same-as <converted copy> to tell a loading fault from this GPU\'s own drift');
}
console.log(ok ? 'ok' : 'FAILED');
await chrome.close();
await srv.close();
process.exit(ok ? 0 : 1);
