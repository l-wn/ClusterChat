// Headless oracle verification of the tiny MoE fixtures: serves the repo,
// opens web/dev.html's streaming verifier in headless Chrome on each
// checkpoint, and fails on any FAIL row. Needs the fixtures and oracles from
// tools/dump_tiny_moe_oracle.py (committed under oracle/, rebuilt only when
// the fixture recipe changes).
//
//   node tools/verify.gpu.mjs                  # every target below
//   node tools/verify.gpu.mjs tiny-moe         # one target
//
// tolscale=50: the diagnostic per-block tolerances are structural-floor
// bound, not drift bound, for these fixtures — the engine quantizes KV to
// int8 by design and the fixtures' activations make that visible (see
// verify.js). The exact gates (argmax, 20-step greedy) never scale; a real
// wiring bug overshoots even the scaled tolerances by 10-100x.

import { serve } from './harness/serve.mjs';
import { launch } from './harness/cdp.mjs';

const ROOT = new URL('..', import.meta.url).pathname;
const TARGETS = {
    'tiny-moe':   { weights: '/weights/tiny-moe-hf',   oracle: '/oracle/tiny-moe' },
    'tiny-next':  { weights: '/weights/tiny-next-hf',  oracle: '/oracle/tiny-next' },
    // The Qwen3.5 hybrid with routed FFNs (--family qwen3_5_moe).
    'tiny-qwen35moe': { weights: '/weights/tiny-qwen35moe-hf', oracle: '/oracle/tiny-qwen35moe' },
    // The qwen4_exp variants (tools/dump_tiny_qwen4_oracle.py): QSA +
    // hyper-connections, and the full architecture with a PLE layer.
    'tiny-qwen4-qsa': { weights: '/weights/tiny-qwen4-qsa-hf', oracle: '/oracle/tiny-qwen4-qsa' },
    'tiny-qwen4':     { weights: '/weights/tiny-qwen4-hf',     oracle: '/oracle/tiny-qwen4' },
    // The same with output_gate_type "sigmoid", as the published Flash-Next has (--gate sigmoid).
    'tiny-qwen4-sig': { weights: '/weights/tiny-qwen4-sig-hf', oracle: '/oracle/tiny-qwen4-sig' },
    // Qwen4 MoE (transformers >= 5.26 qwen4_moe_text, sigmoid gate, PLE, n_pos = 1,048,576).
    'tiny-qwen4-moe': { weights: '/weights/tiny-qwen4-moe-hf', oracle: '/oracle/tiny-qwen4-moe' },
    // DeepSeek V4.1 (tools/dump_tiny_dsv41_oracle.py): its own page
    // (web/dev/verify-dsv41.js), the f32 conversion (FP8/FP4 widen exactly),
    // and the release-format shards for its Engram rows. Exact tolerances.
    'tiny-dsv41': { page: '/web/dev/dsv41.html', weights: '/weights/tiny-dsv41', hf: '/weights/.hf-tiny-dsv41',
                    oracle: '/oracle/tiny-dsv41' },
    // No q8 target: the tiny model's routing margins (3e-3, chosen so f32
    // checks are sharp) are below q8's noise, so a q8 build routes some
    // tokens elsewhere by design. web/dev/dsv41.html?bisect=<q8 dir> swaps
    // layer 0's tensors for q8 one at a time: each moves it ~0.5%, none is
    // broken (2026-12).
};
const only = process.argv[2];
const names = only ? [only] : Object.keys(TARGETS);

const srv = await serve({ root: ROOT });
const chrome = await launch({});
let failed = 0;

for (const name of names) {
    const t = TARGETS[name];
    if (!t) { console.error(`unknown target ${name}; have ${Object.keys(TARGETS)}`); process.exit(2); }
    console.log(`\n=== ${name}: ${t.weights} vs ${t.oracle}`);
    let done;
    const fin = new Promise((r) => { done = r; });
    const rows = [];
    const tol = t.tolscale ?? 50;
    const win = t.window ? `&window=${t.window}` : '';
    const url = t.page
        ? `http://127.0.0.1:${srv.port}${t.page}?weights=${t.weights}&hf=${t.hf}&oracle=${t.oracle}${t.tol ? `&tol=${t.tol}` : ''}`
        : `http://127.0.0.1:${srv.port}/web/dev.html?weights=${t.weights}`
            + `&stream=1&oracle=${t.oracle}&tolscale=${tol}${win}`;
    const tab = await chrome.tab(url,
        { onConsole: (kind, text) => {
            if (/^\s*(PASS|FAIL|ERROR)/.test(text)) rows.push(text);
            else if (/^(drafter|draft cost|rollback cost|verify pass)/.test(text)) rows.push(`      ${text}`);
            if (/all green|FAILURES above|cannot run on these kernels|^ERROR/.test(text)) done(text);
            if (kind === 'error' && !/favicon/.test(text)) { rows.push(`ERROR ${text}`); done(text); }
        } });
    const end = await Promise.race([fin,
        new Promise((r) => { setTimeout(() => r('TIMEOUT'), 300000); })]);
    for (const row of rows) console.log(`  ${row.trimEnd()}`);
    const bad = rows.filter((r) => /^\s*(FAIL|ERROR)/.test(r));
    if (end === 'TIMEOUT' || bad.length) { failed++; console.log(`  ${name}: FAILED (${end})`); }
    else console.log(`  ${name}: ok`);
    await tab.close?.();
}

await chrome.close();
await srv.close();
console.log(failed ? `\n${failed} target(s) failed` : '\nall targets green');
process.exit(failed ? 1 : 0);
