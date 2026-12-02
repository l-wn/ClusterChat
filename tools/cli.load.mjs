// A raw /v1/chat/completions load on a cluster, without an agent: N clients
// at once, each on its own instrumented connect (tools/cli.fleet.mjs), each
// sending a long prompt and then short follow-ups in the same chat. Measures
// the cluster's own limits apart from opencode's.
//
//   node tools/cli.load.mjs '<invite link>' --levels 1,2,4,8 --ctx 16k \
//        [--prompts 1000,4000] [--turns 2] [--max 256] [--log load.jsonl]
//   node tools/cli.load.mjs demo --server http://localhost:8080 ...
//
// Every level starts its clients together and waits for all of them. A
// level where more than half the requests fail ends the ladder.

import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { startFleet, parseArgs } from './cli.fleet.mjs';
import { readLog, rows, table } from './cli.report.mjs';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const args = parseArgs(process.argv.slice(2));
const target = args._[0];
const levels = String(args.levels ?? '1,2,4,8').split(',').map(Number);
const prompts = String(args.prompts ?? '1000,4000').split(',').map(Number);
const turns = Number(args.turns ?? 2), max = Number(args.max ?? 256);
const ctx = args.ctx ?? '';
const log = args.log ?? `load-${Date.now()}.jsonl`;

// Filler that tokenizes like code: the repo's own source, about 3.5
// characters a token. Each client starts at its own offset, so no two
// prompts are the same.
const SOURCE = ['web/engine.js', 'web/net.js', 'web/route.js', 'web/split.js']
    .map((f) => readFileSync(`${ROOT}/${f}`, 'utf8')).join('\n');
const filler = (tokens, seed) => {
    const n = Math.round(tokens * 3.5), at = (seed * 7919) % Math.max(1, SOURCE.length - n);
    return SOURCE.slice(at, at + n);
};
const FOLLOW = ['Now list five ways the code above could fail, one paragraph each.',
                'Rewrite the first function you described with comments on every line.'];

// One streamed request. Resolves { status, ttft, text, error }.
async function ask(url, token, messages) {
    const t0 = performance.now();
    const headers = { 'content-type': 'application/json', ...(token ? { authorization: `Bearer ${token}` } : {}) };
    const res = await fetch(`${url}/v1/chat/completions`, { method: 'POST', headers,
        body: JSON.stringify({ model: 'x', stream: true, max_tokens: max, temperature: 0, messages }) });
    if (!res.ok) return { status: res.status, error: (await res.json().catch(() => ({}))).error?.message ?? res.statusText };
    let text = '', ttft = null, error = null, buf = '';
    const dec = new TextDecoder();
    for await (const part of res.body) {
        buf += dec.decode(part, { stream: true });
        let i;
        while ((i = buf.indexOf('\n\n')) >= 0) {
            const ev = buf.slice(0, i); buf = buf.slice(i + 2);
            const data = ev.split('\n').find((l) => l.startsWith('data: '))?.slice(6);
            if (!data || data === '[DONE]') continue;
            const j = JSON.parse(data);
            if (j.error) { error = j.error.message; continue; }
            const t = j.choices?.[0]?.delta?.content;
            if (t) { ttft ??= performance.now() - t0; text += t; }
        }
    }
    return { status: res.status, ttft, text, error };
}

async function client(url, token, i, level) {
    const out = [];
    for (const size of prompts) {
        const messages = [{ role: 'user', content: `${filler(size, i * 31 + level * 7 + size)}\n\nExplain what the code above does, in detail, as a numbered list.` }];
        for (let t = 0; t < turns; t++) {
            const r = await ask(url, token, messages);
            out.push(r);
            if (r.error) break;
            messages.push({ role: 'assistant', content: r.text }, { role: 'user', content: FOLLOW[t % FOLLOW.length] });
        }
    }
    return out;
}

const fleet = await startFleet({ target, server: args.server ?? null, n: Math.max(...levels), log,
    tag: () => ({ run: 'load', ctx }) });
console.log(`${fleet.infos.length} clients on ${fleet.infos[0].model}, ${fleet.infos[0].ctx}-token context, `
    + `${fleet.infos.filter((x) => x.ready).length} linked`);
try {
    for (const level of levels) {
        // The level goes in the log through the fleet's tag, which is fixed
        // per process, so it is set by marking the lines after the fact.
        const before = readLog(log).length;
        const t0 = Date.now();
        const res = (await Promise.all(fleet.infos.slice(0, level).map((x, i) => client(x.url, x.token, i, level)))).flat();
        markLevel(log, before, level);
        const failed = res.filter((r) => r.error).length;
        console.log(`\nlevel ${level}: ${res.length} requests, ${failed} failed, ${((Date.now() - t0) / 1000).toFixed(0)} s`);
        console.log(table(rows(readLog(log).slice(before))));
        if (failed > res.length / 2) { console.log('more than half failed: stopping'); break; }
    }
} finally {
    await fleet.stop();
}

function markLevel(file, from, level) {
    const recs = readLog(file);
    for (const r of recs.slice(from)) r.level = level;
    writeFileSync(file, recs.map((r) => JSON.stringify(r)).join('\n') + '\n');
}
