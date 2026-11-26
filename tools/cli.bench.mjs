// The whole benchmark on the rented GPUs, one private cluster per context
// length, every one run the same way:
//
//   1. a new private cluster with that context and --sessions chats in memory,
//      each peer pinned to its share of the model (tools/vast.mjs), and wait
//      until both say ready
//   2. opencode: every task at 1 session (correctness)
//   3. opencode: --levels sessions at once, one connect each (fan-out),
//      stopping at the first level where most tasks fail
//   4. opencode: --shared sessions through one connect
//   5. raw load, --load-levels clients (tools/cli.load.mjs)
//
// then both peers back on the public demo. nvidia-smi is sampled every 30 s
// throughout. Everything lands in --out, one directory per context, and
// <out>/report.md has every table.
//
//   ssh -N -p <port> -L 19222:localhost:9222 -L 19223:localhost:9223 root@<host>
//   node tools/cli.bench.mjs --ssh "-p <port> root@<host>" --out bench \
//        [--ctx 16384,32768,8192] [--sessions 32] [--levels 2,4,8] [--shared 4]
//        [--load-levels 1,4,8,16] [--tasks fix,read,add,rename,shell]
//        [--ladder-tasks fix,shell] [--timeout 600] [--timeout-per-session 300] [--keep]
//        [--steps correctness,ladder,shared,load]   which steps to run, for every context
//
// --invite <link> uses a cluster that is already up and ready for the first
// context instead of creating one. --keep leaves the peers on the last cluster. tools/vast.mjs's options
// (--ports, --split, --limit, --site) pass through.

import { spawn } from 'node:child_process';
import { mkdirSync, writeFileSync, appendFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from './cli.fleet.mjs';
import * as vast from './vast.mjs';
import { readLog, rows, table } from './cli.report.mjs';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const args = parseArgs(process.argv.slice(2));
vast.configure(args);
const list = (v, d) => String(v ?? d).split(',').filter(Boolean);
const ctxs = list(args.ctx, '16384,32768,8192').map(Number);
const sessions = Number(args.sessions ?? 32);
const levels = list(args.levels, '2,4,8').map(Number);
const shared = Number(args.shared ?? 4);
const loadLevels = list(args['load-levels'], '1,4,8,16');
const tasks = list(args.tasks, 'fix,read,add,rename,shell').join(',');
const ladderTasks = list(args['ladder-tasks'], 'fix,shell').join(',');
const timeout = String(args.timeout ?? 600), perSession = String(args['timeout-per-session'] ?? 300);
const steps = new Set(list(args.steps, 'correctness,ladder,shared,load'));
const out = args.out ?? `bench-${Date.now()}`;
mkdirSync(out, { recursive: true });

const label = (ctx) => `${Math.round(ctx / 1024)}k`;
const log = (s) => { const line = `[${new Date().toISOString().slice(11, 19)}] ${s}`; console.log(line); appendFileSync(join(out, 'bench.log'), line + '\n'); };

// A child script, its output teed to <file>. Resolves its exit code.
function run(script, argv, file) {
    return new Promise((resolve) => {
        const p = spawn('node', [join(ROOT, 'tools', script), ...argv], { cwd: ROOT, stdio: ['ignore', 'pipe', 'pipe'] });
        const tee = (d) => { process.stdout.write(d); appendFileSync(file, d); };
        p.stdout.on('data', tee);
        p.stderr.on('data', tee);
        p.once('exit', resolve);
    });
}

// nvidia-smi every 30 s into <dir>/gpus.log while `fn` runs.
async function sampled(dir, fn) {
    let on = true;
    const loop = (async () => {
        while (on) {
            appendFileSync(join(dir, 'gpus.log'), `${new Date().toISOString()}\n${vast.gpus()}\n`);
            for (let i = 0; i < 30 && on; i++) await new Promise((r) => setTimeout(r, 1000));
        }
    })();
    try { return await fn(); } finally { on = false; await loop; }
}

const report = ['# opencode on ClusterChat: Qwen3.8-27B on 2 × RTX 3090', ''];
try {
    for (const ctx of ctxs) {
        const name = label(ctx), dir = join(out, name);
        mkdirSync(dir, { recursive: true });
        let invite, status;
        if (args.invite && ctx === ctxs[0]) {
            invite = args.invite;
            status = await vast.status();
            log(`${name}: using the cluster at the given invite`);
        } else {
            log(`${name}: creating a private cluster, ${ctx}-token context, ${sessions} chats in memory`);
            ({ invite, status } = await vast.create({ ctx, sessions }));
        }
        writeFileSync(join(dir, 'cluster.json'), JSON.stringify({ ctx, sessions, invite, status }, null, 2));
        log(`${name}: ready\n${status.gpus}`);

        await sampled(dir, async () => {
            const oc = (sub, extra) => run('cli.opencode.mjs', [invite, '--ctx', name, '--timeout', timeout, '--timeout-per-session', perSession,
                '--out', join(dir, sub), ...extra], join(dir, `${sub}.txt`));
            let failedAll = false;
            if (steps.has('correctness')) {
                log(`${name}: opencode correctness, 1 session`);
                await oc('opencode-1', ['--levels', '1', '--tasks', tasks]);
                const first = readLog(join(dir, 'opencode-1', 'tasks.jsonl'));
                if (first.length && first.every((t) => !t.pass)) {
                    log(`${name}: every task failed at 1 session; skipping the ladder and shared runs`);
                    failedAll = true;
                }
            }
            if (steps.has('ladder') && !failedAll) {
                log(`${name}: opencode ladder ${levels.join(', ')}`);
                await oc('opencode-ladder', ['--levels', levels.join(','), '--tasks', ladderTasks, '--stop-on-fail']);
            }
            if (steps.has('shared') && !failedAll) {
                log(`${name}: opencode, ${shared} sessions through one connect`);
                await oc('opencode-shared', ['--levels', String(shared), '--tasks', ladderTasks, '--shared']);
            }
            if (steps.has('load')) {
                // Prompts that leave room for the reply and a follow-up.
                const prompts = [2000, 6000, 12000].filter((n) => n < ctx * 0.6).join(',');
                log(`${name}: raw load ${loadLevels.join(', ')}, prompts ${prompts}`);
                await run('cli.load.mjs', [invite, '--ctx', name, '--levels', loadLevels.join(','), '--prompts', prompts,
                    '--turns', '2', '--max', '256', '--log', join(dir, 'load.jsonl')], join(dir, 'load.txt'));
            }
        });

        report.push(...section(name, dir, ctx));
        writeFileSync(join(out, 'report.md'), report.join('\n'));
        log(`${name}: done`);
    }
} catch (err) {
    log(`failed: ${err.stack ?? err.message}`);
} finally {
    if (!args.keep) {
        log('moving both peers back to the public demo');
        await vast.move(vast.demoUrl()).then((s) => log(`demo:\n${s.gpus}`), (err) => log(`demo: ${err.message}`));
    }
    writeFileSync(join(out, 'report.md'), report.join('\n'));
    log(`report: ${join(out, 'report.md')}`);
    process.exit(0);
}

function section(name, dir, ctx) {
    const reqs = ['opencode-1', 'opencode-ladder', 'opencode-shared'].map((s) => join(dir, s, 'requests.jsonl'))
        .filter(existsSync).flatMap(readLog);
    const taskRecs = ['opencode-1', 'opencode-ladder', 'opencode-shared'].map((s) => join(dir, s, 'tasks.jsonl'))
        .filter(existsSync).flatMap(readLog);
    const load = existsSync(join(dir, 'load.jsonl')) ? readLog(join(dir, 'load.jsonl')) : [];
    const byLevel = new Map();
    for (const t of taskRecs) {
        const k = `${t.run} ${t.level}`;
        if (!byLevel.has(k)) byLevel.set(k, []);
        byLevel.get(k).push(t);
    }
    const tasksTable = ['| run | sessions | tasks passed | median task s | timeouts | opencode errors |', '|---|---:|---:|---:|---:|---|',
        ...[...byLevel.values()].map((g) => {
            const s = g.map((t) => t.wallMs).sort((a, b) => a - b)[Math.floor(g.length / 2)];
            const errs = [...new Set(g.flatMap((t) => t.errors.map((e) => e.slice(0, 60))))];
            return `| ${g[0].run} | ${g[0].level} | ${g.filter((t) => t.pass).length}/${g.length} | ${(s / 1000).toFixed(0)} | `
                + `${g.filter((t) => t.timedOut).length} | ${errs.join('; ') || '–'} |`;
        })];
    return [`## ${name} (${ctx}-token context)`, '', '### opencode tasks', '', ...tasksTable, '',
        '### opencode requests', '', table(rows(reqs)), '', '### raw load', '', load.length ? table(rows(load)) : '(not run)', ''];
}
