// Tables from the benchmarks' request logs (tools/cli.fleet.mjs's JSON
// lines): per run and concurrency level, latency, throughput and errors.
//
//   node tools/cli.report.mjs <log.jsonl>...

import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

export const readLog = (file) => (existsSync(file) ? readFileSync(file, 'utf8') : '').split('\n').filter(Boolean).map((l) => JSON.parse(l));

const pct = (xs, p) => {
    if (!xs.length) return null;
    const s = [...xs].sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.floor(p * s.length))];
};
const f = (x, d = 0) => x == null || !Number.isFinite(x) ? '–' : x.toFixed(d);
const s = (ms) => ms == null ? '–' : (ms / 1000).toFixed(1);

// One row per (run, level).
export function rows(recs) {
    const groups = new Map();
    for (const r of recs) {
        const k = `${r.run ?? ''}\u0000${r.level ?? ''}`;
        if (!groups.has(k)) groups.set(k, []);
        groups.get(k).push(r);
    }
    return [...groups.values()].map((g) => {
        const okd = g.filter((r) => !r.error);
        const ttft = okd.filter((r) => r.prefillMs != null).map((r) => r.queueMs + r.prefillMs);
        const queue = okd.map((r) => r.queueMs);
        // Prefill speed from replies that fed a real prompt.
        const pre = okd.filter((r) => r.prefillMs != null && r.fresh >= 200).map((r) => r.fresh / (r.prefillMs / 1000));
        const dec = okd.filter((r) => r.decodeMs > 0 && r.output > 1).map((r) => (r.output - 1) / (r.decodeMs / 1000));
        const t0 = Math.min(...g.map((r) => r.t0)), t1 = Math.max(...g.map((r) => r.t0 + r.totalMs));
        const out = okd.reduce((a, r) => a + (r.output ?? 0), 0);
        const errs = {};
        for (const r of g) if (r.error) errs[r.error.kind] = (errs[r.error.kind] ?? 0) + 1;
        const fresh = okd.reduce((a, r) => a + (r.fresh ?? 0), 0), cached = okd.reduce((a, r) => a + (r.cached ?? 0), 0);
        // A prompt of one chunk (64 tokens) or less reports the previous prompt's
        // count (route.js decode() returns before resetting it), and cannot
        // have shared anything.
        const sharedT = okd.reduce((a, r) => a + (r.fresh > 64 ? (r.shared ?? 0) : 0), 0);
        return {
            run: g[0].run, level: g[0].level, ctx: g[0].ctx, n: g.length, ok: okd.length,
            queueP50: pct(queue, 0.5), ttftP50: pct(ttft, 0.5), ttftP95: pct(ttft, 0.95),
            prefillTps: pct(pre, 0.5), decodeTps: pct(dec, 0.5),
            totalTps: out / ((t1 - t0) / 1000), out, cachedShare: fresh + cached ? cached / (fresh + cached) : null,
            // Of the tokens sent, the share another chat already had.
            sharedShare: fresh ? sharedT / fresh : null, shared: sharedT,
            errors: errs, problems: g.reduce((a, r) => a + (r.problems?.length ?? 0), 0),
            // Chats the GPUs had dropped, fed again from the start.
            rebuilds: g.reduce((a, r) => a + (r.rebuilds?.length ?? 0), 0),
            rebuiltTokens: g.reduce((a, r) => a + (r.rebuilds ?? []).reduce((b, x) => b + (x.tokens ?? 0), 0), 0),
        };
    });
}

export function table(rs) {
    const head = '| run | level | requests (ok) | queue p50 s | TTFT p50 / p95 s | prefill tok/s | decode tok/s per reply | decode tok/s total | prompt reused | fed tokens shared | rebuilds (tokens) | errors | bad calls |';
    const line = '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|';
    return [head, line, ...rs.map((r) => `| ${r.run ?? ''} | ${r.level ?? ''} | ${r.n} (${r.ok}) | ${s(r.queueP50)} | `
        + `${s(r.ttftP50)} / ${s(r.ttftP95)} | ${f(r.prefillTps)} | ${f(r.decodeTps, 1)} | ${f(r.totalTps, 1)} | `
        + `${r.cachedShare == null ? '–' : `${Math.round(r.cachedShare * 100)}%`} | `
        + `${r.sharedShare == null ? '–' : `${Math.round(r.sharedShare * 100)}% (${r.shared})`} | `
        + `${r.rebuilds ? `${r.rebuilds} (${r.rebuiltTokens})` : '–'} | `
        + `${Object.entries(r.errors).map(([k, v]) => `${k} ${v}`).join(', ') || '–'} | ${r.problems} |`)].join('\n');
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
    const recs = process.argv.slice(2).flatMap(readLog);
    const byCtx = new Map();
    for (const r of recs) {
        const k = r.ctx ?? '';
        if (!byCtx.has(k)) byCtx.set(k, []);
        byCtx.get(k).push(r);
    }
    for (const [ctx, rs] of byCtx) console.log(`\n### ${ctx || 'cluster'}\n\n${table(rows(rs))}`);
    const bad = recs.filter((r) => r.problems?.length || (r.error && r.error.kind !== 'busy'));
    if (bad.length) {
        console.log('\n### errors and malformed calls\n');
        for (const r of bad) console.log(`- ${r.run} L${r.level} s${r.session}: ${r.error ? `${r.error.kind}: ${r.error.message}` : ''}${r.problems?.join('; ') ?? ''}`);
    }
}
