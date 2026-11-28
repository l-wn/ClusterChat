// Stress the expert disk tier the way an offloading peer uses it, and profile
// its memory: web/dev/expert-stress.js (the real ExpertStore in mode 'disk',
// sized by expertHostPlan as the engine sizes it, reading OPFS through the
// real OpfsExpertReader) in headless Chrome, sampled from outside.
//
// Linux only, and only inside a memory-capped scope — the cap is the point
// (it stands in for a full machine) and the guard (an OOM kills the test, not
// your desktop; a killed Chrome GPU process can wedge the NVIDIA driver until
// a reboot):
//
//   systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 \
//       node tools/expert-stress.mjs [--layers 24] [--experts 128] [--rec-mb 4.8] \
//       [--zipf 0.8] [--loc 0.25] [--ram-gb N] [--leave-mb 1500] [--out stress.json]
//
// Phases: cold decode (the files' pages dropped from the OS cache first), warm
// decode, prompts (wide passes through the region), decode after, anon
// pressure from a child in the same cgroup while decoding, released. Prints a
// per-phase profile and a 10 s timeline; --out keeps the raw samples.
//
// The OPFS copy lives in a profile on disk (default ~/.cache/clusterchat-stress
// /profile — NOT /tmp, which is often RAM-backed and would hide the file
// cache) and is reused across runs; delete it when done (~layers x experts x
// rec-mb, 14.4 GiB at the defaults).

import { readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { execFileSync, spawn } from 'node:child_process';
import { join } from 'node:path';
import { serve } from './harness/serve.mjs';
import { launch } from './harness/cdp.mjs';

const arg = (k, def) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : def; };
const LAYERS = +arg('layers', 24), NEXP = +arg('experts', 128), K = 8;
const REC = Math.floor(+arg('rec-mb', 4.8) * 2 ** 20 / 4096) * 4096;
const ZIPF = +arg('zipf', 0.8), LOC = +arg('loc', 0.25);
const RAM = arg('ram-gb') == null ? null : +arg('ram-gb') * 2 ** 30;
const LEAVE = +arg('leave-mb', 1500) * 2 ** 20;
const PROFILE = arg('profile', `${process.env.HOME}/.cache/clusterchat-stress/profile`);
const OUT = arg('out');

const cg = '/sys/fs/cgroup' + readFileSync('/proc/self/cgroup', 'utf8').trim().split(':').pop();
let MAX;
try { MAX = Number(readFileSync(`${cg}/memory.max`, 'utf8')); } catch { MAX = NaN; }
if (!Number.isFinite(MAX)) {
    console.error('run inside a memory-capped scope: systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 node tools/expert-stress.mjs');
    process.exit(2);
}
const G = (b) => (b / 2 ** 30).toFixed(2), MiB = (b) => Math.round(b / 2 ** 20);
const kv = (f) => Object.fromEntries(readFileSync(`${cg}/${f}`, 'utf8').trim().split('\n').map((l) => l.split(' ')).map(([k, v]) => [k, +v]));
const current = () => Number(readFileSync(`${cg}/memory.current`, 'utf8'));
const memAvail = () => +/MemAvailable:\s+(\d+)/.exec(readFileSync('/proc/meminfo', 'utf8'))[1] * 1024;
function chrome() {
    const o = {};
    for (const p of readdirSync('/proc')) {
        if (!/^\d+$/.test(p)) continue;
        let cmd, st;
        try { cmd = readFileSync(`/proc/${p}/cmdline`, 'utf8'); } catch { continue; }
        if (!cmd.includes(PROFILE)) continue;
        try { st = readFileSync(`/proc/${p}/status`, 'utf8'); } catch { continue; }
        const type = /--type=([a-z-]+)/.exec(cmd)?.[1] ?? 'browser';
        const kb = (k) => +(new RegExp(`${k}:\\s+(\\d+)`).exec(st)?.[1] ?? 0) * 1024;
        const x = o[type] ??= { anon: 0, file: 0, shmem: 0 };
        x.anon += kb('RssAnon'); x.file += kb('RssFile'); x.shmem += kb('RssShmem');
    }
    return o;
}
let files = [];
function findFiles() {
    const out = [];
    const walk = (d) => { for (const f of readdirSync(d)) { const p = join(d, f), s = statSync(p);
        if (s.isDirectory()) walk(p); else if (s.size === NEXP * REC) out.push(p); } };
    walk(join(PROFILE, 'Default', 'File System'));
    return out;
}
const cached = () => files.length ? execFileSync('fincore', ['-b', '-n', '-o', 'RES', ...files],
    { encoding: 'utf8' }).trim().split('\n').reduce((a, x) => a + +x, 0) : 0;

// Anon memory in this cgroup, held by a child that volunteers to die first.
let press = null, pressBytes = 0;
function pressTo(bytes) {
    press ??= spawn(process.execPath, ['-e', `
        try { require('fs').writeFileSync('/proc/self/oom_score_adj', '1000'); } catch {}
        const held = []; let n = 0;
        process.stdin.on('data', (d) => { for (const l of String(d).trim().split('\\n')) {
            const want = +l;
            while (n < want) { const b = Buffer.allocUnsafe(64 * 2 ** 20); b.fill(n & 255); held.push(b); n += b.length; }
            while (n > want && held.length) { held.pop(); n -= 64 * 2 ** 20; } } });`],
        { stdio: ['pipe', 'inherit', 'inherit'] });
    press.stdin.write(`${bytes}\n`);
    pressBytes = bytes;
}

// A fixed port: OPFS is per origin, and the expert files are reused across runs.
const srv = await serve({ root: new URL('..', import.meta.url).pathname, port: +arg('port', 8095) });
const b = await launch({ profile: PROFILE });
const t = await b.tab(`http://127.0.0.1:${srv.port}/web/dev/expert-stress.html?driven`);
await t.eval(`import('/web/dev/expert-stress.js').then((m) => { window.ST = m.makeStress(); return 'ok'; })`, { timeout: 60000 });
console.log(`cgroup max ${G(MAX)} GiB; ${LAYERS} layers x ${NEXP} experts x ${(REC / 2 ** 20).toFixed(2)} MiB `
    + `= ${G(LAYERS * NEXP * REC)} GiB of expert files; zipf ${ZIPF}, loc ${LOC} (synthetic routing)`);
const wrote = await t.eval(`ST.setup(${JSON.stringify({ layers: LAYERS, nExp: NEXP, rec: REC })})`, { timeout: 3600000 });
if (wrote) console.log(`wrote ${G(wrote)} GiB of expert files`);
files = findFiles();
if (files.length !== LAYERS) throw new Error(`found ${files.length} expert files in the profile, want ${LAYERS}`);
execFileSync('sync');
execFileSync('python3', ['-I', '-c', `import os,sys
for p in sys.argv[1:]:
    fd=os.open(p,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)`, ...files]);
const opened = JSON.parse(await t.eval(`ST.open(${JSON.stringify({ layers: LAYERS, nExp: NEXP, rec: REC,
    K, zipf: ZIPF, loc: LOC, ramBytes: RAM })}).then(JSON.stringify)`, { timeout: 120000 }));
console.log(`store: P=${opened.P}${opened.shared ? ' (shared layout)' : ''}, ring ${opened.plan.ringSlots} slots, `
    + `reads in flight <= ${MiB(opened.plan.inflightBytes)} MiB, T1 ${MiB(opened.plan.t1Bytes)} MiB; `
    + `its own RAM ~${MiB(opened.hostBytes)} MiB; OS cache holds ${MiB(cached())} MiB of the files (cold)\n`);

const t0 = Date.now(), samples = [], res = [];
let phase = 'open';
const tick = setInterval(() => {
    const s = kv('memory.stat');
    samples.push({ at: Date.now() - t0, phase, current: current(), anon: s.anon, file: s.file, shmem: s.shmem,
        refault: s.workingset_refault_file, avail: memAvail(), press: pressBytes, chrome: chrome(), ev: kv('memory.events') });
}, 500);
const tickRes = setInterval(() => res.push({ at: Date.now() - t0, phase, bytes: cached() }), 2000);
const run = async (name, js) => {
    phase = name;
    const s0 = Date.now();
    await t.eval(js, { timeout: 3600000 });
    const ev = kv('memory.events');
    console.log(`${name.padEnd(16)} ${String(Math.round((Date.now() - s0) / 1000)).padStart(4)} s   cgroup ${G(current())} GiB, `
        + `files cached ${G(cached())} GiB, oom_kill ${ev.oom_kill}`);
};
let failed = null;
try {
    await run('1 cold decode', `ST.decode(100, '1 cold decode')`);
    await run('2 warm decode', `ST.decode(150, '2 warm decode')`);
    await run('3 prompts', `ST.prefill(4, 32, '3 prompts')`);
    await run('4 decode after', `ST.decode(100, '4 decode after')`);
    phase = '5 pressure';
    const dec = t.eval(`ST.decode(1e9, '5 pressure')`, { timeout: 3600000 });
    for (;;) {
        await new Promise((r) => setTimeout(r, 2000));
        const s = kv('memory.stat');
        const room = MAX - LEAVE - (s.anon + s.shmem + (s.kernel ?? 0));
        if (room < 64 * 2 ** 20) break;
        pressTo(pressBytes + Math.min(room, 512 * 2 ** 20));
    }
    await new Promise((r) => setTimeout(r, 20000));
    console.log(`5 pressure       peak ${G(pressBytes)} GiB held by another process, files cached ${G(cached())} GiB, `
        + `oom_kill ${kv('memory.events').oom_kill}`);
    await t.eval('ST.stop = true');
    await dec;
    await t.eval('ST.stop = false');
    press?.kill(); press = null; pressBytes = 0;
    await run('6 released', `ST.decode(120, '6 released')`);
} catch (err) {
    failed = err;
    console.log(`RUN FAILED: ${err.message}`);
}
clearInterval(tick); clearInterval(tickRes);
press?.kill();
let log = [];
try { log = JSON.parse(await t.eval('JSON.stringify(ST.s.log)', { timeout: 20000 })); } catch { /* the tab died */ }
await b.close().catch(() => {});
await srv.close();
if (OUT) writeFileSync(OUT, JSON.stringify({ cfg: { LAYERS, NEXP, REC, ZIPF, LOC, MAX, plan: opened.plan }, t0, samples, res, log }));

// --- the profile ---
const q = (a, p) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.min(s.length - 1, Math.floor(p * s.length))] : NaN; };
console.log('\nphase             n   ms p50    p90  reads/n  read GB/s  files cached GiB   cgroup file/anon/shmem GiB (end)');
for (const ph of [...new Set(log.map((x) => x.phase))]) {
    const L = log.filter((x) => x.phase === ph), S = samples.filter((x) => x.phase === ph), R = res.filter((x) => x.phase === ph);
    const reads = L.reduce((a, x) => a + x.misses, 0), readMs = L.reduce((a, x) => a + x.readMs, 0), e = S.at(-1) ?? {};
    console.log(`${ph.padEnd(16)} ${String(L.length).padStart(3)}${L[0]?.kind === 'prompt' ? 'p' : ' '} `
        + `${q(L.map((x) => x.ms), 0.5).toFixed(0).padStart(7)} ${q(L.map((x) => x.ms), 0.9).toFixed(0).padStart(6)}  `
        + `${(reads / L.length).toFixed(1).padStart(7)}  ${(reads * REC / 1e9 / (readMs / 1000)).toFixed(2).padStart(9)}  `
        + `${R.length ? `${G(R[0].bytes)} -> ${G(R.at(-1).bytes)}` : '-'}`.padEnd(18) + `   ${G(e.file ?? 0)} / ${G(e.anon ?? 0)} / ${G(e.shmem ?? 0)}`);
}
const peak = (f) => Math.max(0, ...samples.map(f));
const own = (s, ph) => s.phase === ph ? s.anon + s.shmem : 0;
const ev = samples.at(-1)?.ev ?? {};
console.log(`\npeaks: cgroup ${G(peak((s) => s.current))} GiB; non-file (anon+shmem) while prompting ${G(peak((s) => own(s, '3 prompts')))} GiB, `
    + `while decoding ${G(peak((s) => own(s, '2 warm decode')))} GiB; GPU process anon+shmem ${G(peak((s) => (s.chrome['gpu-process']?.anon ?? 0) + (s.chrome['gpu-process']?.shmem ?? 0)))} GiB`);
console.log(`cgroup events: oom ${ev.oom ?? 0}, oom_kill ${ev.oom_kill ?? 0}, reclaim at the cap ${ev.max ?? 0}`);
console.log('\ntimeline (10 s)   tok/s  ms/tok  cached  cg.file  cg.anon  pressure  sys.avail  (GiB)');
for (let a = 0; samples.length && a <= samples.at(-1).at; a += 10000) {
    const S = samples.filter((s) => s.at >= a && s.at < a + 10000);
    if (!S.length) continue;
    const L = log.filter((x) => x.kind === 'tok' && x.at - t0 >= a && x.at - t0 < a + 10000);
    const R = res.filter((x) => x.at >= a && x.at < a + 10000).at(-1), s = S.at(-1);
    console.log(`${String(a / 1000).padStart(4)}  ${s.phase.padEnd(15)} ${(L.length / 10).toFixed(1).padStart(4)}  `
        + `${L.length ? q(L.map((x) => x.ms), 0.5).toFixed(0).padStart(6) : '     -'}  ${R ? G(R.bytes).padStart(6) : '     -'}  `
        + `${G(s.file).padStart(7)}  ${G(s.anon).padStart(7)}  ${G(s.press).padStart(8)}  ${G(s.avail).padStart(9)}`);
}
process.exit(failed || (ev.oom_kill ?? 0) > 0 ? 1 : 0);
