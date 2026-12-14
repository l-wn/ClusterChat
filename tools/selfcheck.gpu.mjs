// The asker's self-check of one hop: re-run it locally and compare.
//
// A session is driven through three peers, each on its own Runner:
//   U = [0, h0)    embedding and the first blocks
//   B = [h0, h1)   the hop under test
//   H = [h1, L+2)  the rest and the head
// For every job, the rows B received (`hin`) and handed on (`hout`) are
// recorded. The checker V, a Runner on its own copy of B's weights, replays the
// same jobs from `hin` and compares its rows with `hout`.
//
// Two adapters give a different-GPU check (--checker low-power). Different GPUs
// do not agree bit for bit (see tools/determinism.gpu.mjs), so a job passes
// when its largest difference is under --tolerance times the rows' rms.
//
//   node tools/selfcheck.gpu.mjs --weights weights/qwen35-0.8b \
//        [--hop 9-13] [--checker low-power] [--tolerance 0.02] [--decode 6]
//
// Prints the honest hop's error, then a sweep of tampered hops. Exit code 0
// when the honest hop passes and every tamper at or above --must-catch (as a
// fraction of rms) is caught.
//
// Needs a GPU. Uses Dawn through cli/node_modules/webgpu (cd cli && npm ci).

import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
import { serve } from './harness/serve.mjs';
import { fromF16 } from '../web/f16.js';
import { Runner } from '../web/model/stage.js';
import { loadWeights, loadManifest, dimsFromManifest } from '../web/model/loader.js';

const argv = process.argv.slice(2);
const flag = (n, f) => { const i = argv.indexOf(`--${n}`); return i < 0 ? f : argv[i + 1]; };
const WEIGHTS = flag('weights', 'weights/tiny-test');
const STEPS = Number(flag('decode', 6));
const TOL = Number(flag('tolerance', 0.02));
const MUST = Number(flag('must-catch', 0.05));
const CHECKER = flag('checker', 'same');

const require = createRequire(resolve('cli/package.json'));
const mod = await import(pathToFileURL(require.resolve('webgpu')).href);
for (const [k, v] of Object.entries(mod.globals)) globalThis[k] ??= v;
const gpu = mod.create([]);
const open = (a) => a.requestDevice({
    requiredFeatures: a.features.has('shader-f16') ? ['shader-f16'] : [],
    requiredLimits: { maxBufferSize: a.limits.maxBufferSize,
                      maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize },
});
const name = (a) => `${a.info?.vendor} ${a.info?.architecture} ${a.info?.description || a.info?.device}`;
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
const device = await open(adapter);
console.log('peers   :', name(adapter));
let cdevice = device;
if (CHECKER !== 'same') {
    const ca = await gpu.requestAdapter({ powerPreference: CHECKER });
    if (!ca) throw new Error(`no WebGPU adapter for --checker ${CHECKER}`);
    console.log('checker :', name(ca));
    cdevice = await open(ca);
}

const http = await serve({ root: '.' });
const baseUrl = `http://127.0.0.1:${http.port}/${WEIGHTS}`;
const manifest = await loadManifest(baseUrl);
const d = dimsFromManifest(manifest);
const L = d.n_layer;                       // blocks; positions are L + 2
const [h0, h1] = flag('hop', null)?.split('-').map(Number)
    ?? [1 + Math.floor(L / 2), 1 + Math.floor(L / 2) + Math.min(4, Math.ceil(L / 2))];
if (!(h0 >= 1 && h1 <= L + 1 && h0 < h1)) throw new Error(`--hop ${h0}-${h1} is outside positions 1..${L + 1}`);
console.log(`hop     : positions [${h0}, ${h1}) = blocks ${h0 - 1}..${h1 - 2}, ${h1 - h0} blocks`);
const OPTS = { nMax: 128, tMax: 16, slots: 2, idleMs: 0 };

async function peer(device, lo, hi) {
    const bLo = Math.max(lo - 1, 0), bHi = Math.min(hi - 1, L);
    const w = await loadWeights(device, { baseUrl, manifest, d,
        blocks: [bLo, Math.max(bLo, bHi)], client: lo === 0 || hi === L + 2 });
    return new Runner(device, d, w, { ...OPTS, lo, hi });
}

const U = await peer(device, 0, h0);
const B = await peer(device, h0, h1);
const H = await peer(device, h1, L + 2);
const V = await peer(cdevice, h0, h1);       // the asker's own copy of B's range

// --- drive a session, recording B's input and output ---

const log = [];
const s = 'sess';
let past = 0, ids = Array.from({ length: 12 }, (_, i) => (1000 + 37 * i) % d.vocab);
for (let step = 0; step <= STEPS; step++) {
    const job = { k: 'job', s, pos: 0, past, n: ids.length, ids, opts: {} };
    const u = await U.run({ ...job, pos: 0 }, null);
    const b = await B.run({ ...job, pos: h0 }, u.hidden);
    const h = await H.run({ ...job, pos: h1 }, b.hidden);
    log.push({ job, hin: u.hidden.slice(), hout: b.hidden.slice() });
    past += ids.length;
    ids = [h.token];
}
console.log(`recorded ${log.length} jobs (${log[0].hout.length} values in the first)`);

// --- the check ---

// Largest difference as a fraction of the rows' rms.
function relErr(a, b) {
    const fa = fromF16(a), fb = fromF16(b);
    let ss = 0, dmax = 0;
    for (let i = 0; i < a.length; i++) {
        ss += fb[i] * fb[i];
        dmax = Math.max(dmax, Math.abs(fa[i] - fb[i]));
    }
    const rms = Math.sqrt(ss / a.length);
    if (!(rms > 0) || !Number.isFinite(rms)) throw new Error(`degenerate rows (rms ${rms})`);
    return dmax / rms;
}

let tag = 0;
async function check(rec) {
    const sid = `v${tag++}`;
    let worst = 0, failed = 0;
    for (const { job, hin, hout } of rec) {
        const v = await V.run({ ...job, s: sid, pos: h0 }, hin);
        const e = relErr(v.hidden, hout);
        worst = Math.max(worst, e);
        if (e > TOL) failed++;
    }
    return { worst, failed };
}

const t0 = performance.now();
const honest = await check(log);
const ms = Math.round(performance.now() - t0);
const fmt = (x) => x.toExponential(2);
console.log(`\nhonest hop : worst error ${fmt(honest.worst)} of rms, `
    + `${honest.failed}/${log.length} jobs over tolerance ${TOL}  (${ms} ms for ${log.length} jobs)`);

// A tampered hop: the largest value of one job moved by `size` times the rows' rms.
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
function f16bits(x) {                       // round to nearest, enough for a test value
    f32[0] = x; const b = u32[0];
    const sign = (b >>> 16) & 0x8000, exp = ((b >>> 23) & 0xff) - 127 + 15, man = b & 0x7fffff;
    if (exp >= 31) return sign | 0x7bff;
    if (exp <= 0) return sign;
    return sign | (exp << 10) | ((man + 0x1000) >> 13);
}
function tamper(size) {
    const e = log[Math.min(2, log.length - 1)];
    const f = fromF16(e.hout);
    let ss = 0; for (const x of f) ss += x * x;
    const rms = Math.sqrt(ss / f.length);
    let at = 0; for (let i = 1; i < f.length; i++) if (Math.abs(f[i]) > Math.abs(f[at])) at = i;
    const bits = e.hout.slice();
    bits[at] = f16bits(f[at] + size * rms);
    return log.map((x) => x === e ? { ...x, hout: bits } : x);
}

console.log('\ntamper size (x rms)   caught');
const missed = [];
for (const size of [0.001, 0.003, 0.005, 0.01, 0.02, 0.05, 0.2, 1]) {
    const r = await check(tamper(size));
    const caught = r.failed > 0;
    console.log(String(size).padEnd(21), caught ? 'yes' : 'no ', `(error ${fmt(r.worst)})`);
    if (!caught && size >= MUST) missed.push(size);
}
// A hop that does nothing: hands its input on unchanged.
const lazy = await check(log.map((x) => ({ ...x, hout: x.hin })));
console.log('lazy (copies input)'.padEnd(21), lazy.failed > 0 ? 'yes' : 'no ', `(error ${fmt(lazy.worst)})`);

const ok = honest.failed === 0 && missed.length === 0 && lazy.failed > 0;
console.log(ok ? `\nPASS: honest hop within ${TOL}, tampering of ${MUST} rms or more caught`
               : `\nFAIL: honest failed ${honest.failed}, missed ${missed}, lazy caught ${lazy.failed > 0}`);
await http.close();
process.exit(ok ? 0 : 1);
