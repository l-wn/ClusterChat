// Do two GPUs produce the same bits for the same block and input?
//
// For every position of a model (embedding, each block), run the same job on
// the same input rows on two adapters and compare the f16 rows that come out.
// The input to position i is adapter A's output of position i - 1, so errors do
// not accumulate between positions. Then decode greedily on each adapter alone
// and compare the token streams.
//
//   node tools/determinism.gpu.mjs --weights weights/qwen35-0.8b \
//        [--a high-performance] [--b low-power] [--tokens 12] [--decode 24] [--out report.json]
//
// Needs two adapters for a cross-GPU answer (--b same runs both on one).
// Uses Dawn through cli/node_modules/webgpu (cd cli && npm ci).

import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
import { writeFileSync } from 'node:fs';
import { serve } from './harness/serve.mjs';
import { fromF16 } from '../web/f16.js';
import { Runner } from '../web/model/stage.js';
import { loadWeights, loadManifest, dimsFromManifest } from '../web/model/loader.js';

const argv = process.argv.slice(2);
const flag = (n, f) => { const i = argv.indexOf(`--${n}`); return i < 0 ? f : argv[i + 1]; };
const WEIGHTS = flag('weights', 'weights/tiny-test');
const PREF_A = flag('a', 'high-performance');
const PREF_B = flag('b', 'low-power');
const TOKENS = Number(flag('tokens', 12));
const DECODE = Number(flag('decode', 24));
const OUT = flag('out', null);

const require = createRequire(resolve('cli/package.json'));
const mod = await import(pathToFileURL(require.resolve('webgpu')).href);
for (const [k, v] of Object.entries(mod.globals)) globalThis[k] ??= v;
const gpu = mod.create([]);

const open = (pref) => gpu.requestAdapter({ powerPreference: pref });
const adapterA = await open(PREF_A);
const adapterB = PREF_B === 'same' ? adapterA : await open(PREF_B);
if (!adapterA || !adapterB) throw new Error('no WebGPU adapter for that power preference');
const devOf = (a) => a.requestDevice({
    requiredFeatures: a.features.has('shader-f16') ? ['shader-f16'] : [],
    requiredLimits: { maxBufferSize: a.limits.maxBufferSize,
                      maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize },
});
const devA = await devOf(adapterA), devB = await devOf(adapterB);
const label = (a) => `${a.info?.vendor} ${a.info?.architecture} ${a.info?.description || a.info?.device}`.trim();
console.log('A:', label(adapterA));
console.log('B:', label(adapterB));

const http = await serve({ root: '.' });
const baseUrl = `http://127.0.0.1:${http.port}/${WEIGHTS}`;
const manifest = await loadManifest(baseUrl);
const d = dimsFromManifest(manifest);
const L = d.n_layer;
const types = d.layer_types ?? Array(L).fill('attention');
const OPTS = { nMax: 128, tMax: 16, slots: 2, idleMs: 0 };

async function peer(device, lo, hi) {
    const bLo = Math.max(lo - 1, 0), bHi = Math.min(hi - 1, L);
    const w = await loadWeights(device, { baseUrl, manifest, d,
        blocks: [bLo, Math.max(bLo, bHi)], client: lo === 0 || hi === L + 2 });
    return new Runner(device, d, w, { ...OPTS, lo, hi });
}

function diff(a, b) {
    const fa = fromF16(a), fb = fromF16(b);
    let bad = 0, ss = 0, dmax = 0;
    for (let i = 0; i < a.length; i++) {
        ss += fb[i] * fb[i];
        if (a[i] === b[i]) continue;
        bad++;
        dmax = Math.max(dmax, Math.abs(fa[i] - fb[i]));
    }
    const rms = Math.sqrt(ss / a.length);
    if (!(rms > 0) || !Number.isFinite(rms)) throw new Error(`degenerate rows (rms ${rms}): the comparison would prove nothing`);
    return { bad, total: a.length, rel: dmax / rms };
}

// --- per position, same input ---

const ids = Array.from({ length: TOKENS }, (_, i) => (1000 + 37 * i) % d.vocab);
const rows = [];
let hid = null;
console.log('\npos  what                       differing   max error / rms');
for (let pos = 0; pos <= L; pos++) {
    const a = await peer(devA, pos, pos + 1);
    const b = await peer(devB, pos, pos + 1);
    const job = { k: 'job', s: `a${pos}`, pos, past: 0, n: ids.length, ids, opts: {} };
    const ra = await a.run(job, hid);
    const rb = await b.run({ ...job, s: `b${pos}` }, hid);
    const r = diff(rb.hidden, ra.hidden);
    const what = pos === 0 ? 'embedding' : `block ${pos - 1} (${types[pos - 1]})`;
    console.log(String(pos).padEnd(4), what.padEnd(26),
        `${r.bad}/${r.total}`.padStart(10), '  ', r.rel.toExponential(2));
    rows.push({ pos, what, ...r });
    hid = ra.hidden.slice();
    for (const x of [a, b]) { try { await x.release?.(); } catch { /* ignore */ } }
}

// --- the whole model, greedy decode on each adapter alone ---

async function decode(device, tag) {
    const r = await peer(device, 0, L + 2);
    const out = [];
    let past = 0, cur = ids;
    for (let step = 0; step <= DECODE; step++) {
        const o = await r.run({ k: 'job', s: tag, pos: 0, past, n: cur.length, ids: cur,
                                opts: { temperature: 0 } }, null);
        out.push(o.token);
        past += cur.length;
        cur = [o.token];
    }
    return out;
}
const ta = await decode(devA, 'wa');
const tb = await decode(devB, 'wb');
const firstDiff = ta.findIndex((t, i) => t !== tb[i]);
console.log(`\ngreedy decode of ${ta.length} tokens, each adapter alone:`,
    firstDiff < 0 ? 'identical' : `first difference at token ${firstDiff}`);

const report = { a: label(adapterA), b: label(adapterB), weights: WEIGHTS, tokens: TOKENS,
                 positions: rows, decode: { identical: firstDiff < 0, firstDiff, a: ta, b: tb } };
if (OUT) writeFileSync(OUT, JSON.stringify(report, null, 1));
await http.close();
process.exit(0);
