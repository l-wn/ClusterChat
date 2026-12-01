// opencode on a cluster: real agent tasks in a throwaway repo, run with
// `opencode run`, checked afterwards, at 1, 2, 4, … sessions at once.
//
//   node tools/cli.opencode.mjs '<invite link>' --ctx 16k --levels 1,2,4,8 \
//        [--tasks fix,read,add,rename,shell] [--timeout 600] [--shared] [--out dir]
//        [--timeout-per-session 300]   added to --timeout for each session running
//        [--ports 4750,4751]   use connects already serving on these ports
//        [--stop-on-fail]     end the ladder at the first level where most tasks fail
//   node tools/cli.opencode.mjs demo --server http://localhost:8080 ...
//
// Each session gets its own instrumented connect (tools/cli.fleet.mjs), as
// separate users would; --shared points every session at one connect
// instead, as one person running several opencodes would. Each session runs
// the tasks in turn, starting at a different one, in its own copy of the repo.
//
// Writes <out>/requests.jsonl (one line per request, tools/cli.fleet.mjs) and
// <out>/tasks.jsonl (one line per task), and prints both tables.

import { spawn, execFileSync } from 'node:child_process';
import { mkdirSync, rmSync, writeFileSync, readFileSync, existsSync, appendFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { startFleet, parseArgs } from './cli.fleet.mjs';
import { readLog, rows, table } from './cli.report.mjs';
import { readBridgeToken } from '../cli/config.js';

const ROOT = fileURLToPath(new URL('..', import.meta.url));

// --- The repo ---

const BASE = {
    'package.json': '{ "type": "module" }\n',
    'src/math.js': 'export function add(a, b) {\n    return a + b;\n}\n\nexport function mul(a, b) {\n    return a * b;\n}\n',
    'src/text.js': "// A URL slug: lower case, words joined by single dashes.\nexport function slugify(s) {\n    return s.toLowerCase().trim()\n        .replace(/[^a-z0-9]+/g, '-')\n        .replace(/^-+|-+$/g, '');\n}\n",
    'src/users.js': "const USERS = { 1: 'ada', 2: 'grace' };\n\nexport function fetchUser(id) {\n    if (!(id in USERS)) throw new Error(`no user ${id}`);\n    return { id, name: USERS[id] };\n}\n",
    'src/api.js': "import { fetchUser } from './users.js';\n\nexport function greet(id) {\n    return `hello, ${fetchUser(id).name}`;\n}\n",
    'src/count.js': "import { readdirSync, readFileSync } from 'node:fs';\n\nfor (const f of readdirSync(new URL('.', import.meta.url)).sort()) {\n    const n = readFileSync(new URL(f, import.meta.url), 'utf8').split('\\n').length - 1;\n    console.log(`${f} ${n}`);\n}\n",
    'test.js': "import assert from 'node:assert';\nimport { add, mul } from './src/math.js';\nimport { slugify } from './src/text.js';\nimport { fetchUser } from './src/users.js';\nimport { greet } from './src/api.js';\n\nassert.equal(add(2, 3), 5);\nassert.equal(mul(2, 3), 6);\nassert.equal(slugify(' Hi there '), 'hi-there');\nassert.equal(fetchUser(1).name, 'ada');\nassert.equal(greet(2), 'hello, grace');\nconsole.log('all tests pass');\n",
};

const sh = (dir, cmd, args) => {
    try { return { ok: true, out: execFileSync(cmd, args, { cwd: dir, encoding: 'utf8', stdio: 'pipe', timeout: 20000 }) }; } catch (err) { return { ok: false, out: `${err.stdout ?? ''}${err.stderr ?? ''}` }; }
};
const read = (dir, f) => existsSync(join(dir, f)) ? readFileSync(join(dir, f), 'utf8') : '';
const testsPass = (dir) => sh(dir, 'node', ['test.js']).ok;

// Each task: what it sets up on top of BASE, the prompt, and a check of the
// repo and the agent's last text afterwards. Prompts say what to do, not how.
export const TASKS = {
    fix: {
        setup: { 'src/math.js': BASE['src/math.js'].replace('a + b', 'a - b') },
        prompt: 'Run node test.js, find the bug that makes it fail and fix it so the tests pass.',
        check: (dir) => testsPass(dir) && /a \+ b|b \+ a/.test(read(dir, 'src/math.js')),
    },
    read: {
        prompt: 'What does slugify in src/text.js return for the input "  Hello, World! 2024 "? Read the code, then give the exact return value.',
        check: (dir, text) => /(^|[^\w-])hello-world-2024([^\w-]|$)/.test(text),
    },
    add: {
        prompt: 'Add a function clamp(x, lo, hi) to src/math.js that returns x limited to the range lo..hi, export it, add asserts for it to test.js and run node test.js to check.',
        check: (dir) => {
            if (!testsPass(dir) || !/clamp/.test(read(dir, 'test.js'))) return false;
            return sh(dir, 'node', ['--input-type=module', '-e',
                "import { clamp } from './src/math.js'; if (clamp(5,0,3)!==3||clamp(-1,0,3)!==0||clamp(2,0,3)!==2) process.exit(1);"]).ok;
        },
    },
    rename: {
        prompt: 'Rename the function fetchUser to loadUser everywhere in this project, including its imports and the tests, then run node test.js.',
        check: (dir) => testsPass(dir) && !/fetchUser/.test(['src/users.js', 'src/api.js', 'test.js'].map((f) => read(dir, f)).join(''))
            && /export function loadUser/.test(read(dir, 'src/users.js')),
    },
    shell: {
        prompt: 'Run node src/count.js, save exactly what it prints to a new file counts.txt, then add the line "# line counts" as the first line of counts.txt.',
        check: (dir) => {
            const want = sh(dir, 'node', ['src/count.js']).out.trim();
            const got = read(dir, 'counts.txt').trim().split('\n');
            return got[0].trim() === '# line counts' && got.slice(1).join('\n').trim() === want;
        },
    },
};

function makeRepo(dir, task) {
    rmSync(dir, { recursive: true, force: true });
    for (const [f, text] of Object.entries({ ...BASE, ...task.setup })) {
        mkdirSync(join(dir, f, '..'), { recursive: true });
        writeFileSync(join(dir, f), text);
    }
    sh(dir, 'git', ['init', '-q']);
    sh(dir, 'git', ['add', '-A']);
    sh(dir, 'git', ['-c', 'user.email=bench@localhost', '-c', 'user.name=bench', 'commit', '-qm', 'start']);
}

// The provider config `clusterchat setup opencode` writes, for `port`.
function config(dir, port) {
    const out = execFileSync('node', [`${ROOT}/cli/bin.js`, 'setup', 'opencode', '--port', String(port)], { encoding: 'utf8' });
    writeFileSync(join(dir, 'opencode.json'), out);
    return JSON.parse(out).model;
}

// One `opencode run`. Resolves what its JSON event stream says.
function runTask(dir, model, prompt, timeoutS) {
    const t0 = Date.now();
    return new Promise((resolve) => {
        const p = spawn('opencode', ['run', '--standalone', '--auto', '--format', 'json', '-m', model, prompt],
            { cwd: dir, stdio: ['ignore', 'pipe', 'pipe'],
              // opencode finds its project from $PWD, not its working directory.
              env: { ...process.env, PWD: dir, OPENCODE_DISABLE_AUTOUPDATE: '1' } });
        let out = '', err = '', timedOut = false;
        p.stdout.on('data', (d) => { out += d; });
        p.stderr.on('data', (d) => { err += d; });
        const timer = setTimeout(() => { timedOut = true; p.kill('SIGTERM'); setTimeout(() => p.kill('SIGKILL'), 5000); }, timeoutS * 1000);
        p.once('exit', (code) => {
            clearTimeout(timer);
            const evs = out.split('\n').filter(Boolean).map((l) => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean);
            const tools = evs.filter((e) => e.type === 'tool_use');
            const texts = evs.filter((e) => e.part?.type === 'text').map((e) => e.part.text);
            const errors = evs.filter((e) => e.type === 'error' || e.error).map((e) => JSON.stringify(e.error ?? e).slice(0, 300));
            resolve({ code, timedOut, wallMs: Date.now() - t0, steps: evs.filter((e) => e.type === 'step_finish').length,
                tools: tools.map((e) => e.part.tool), toolErrors: tools.filter((e) => e.part.state?.status === 'error')
                    .map((e) => `${e.part.tool}: ${String(e.part.state.error ?? '').slice(0, 200)}`),
                errors, text: texts.at(-1) ?? '', stderr: err.slice(-1500) });
        });
    });
}

// --- The ladder ---

const args = parseArgs(process.argv.slice(2));
if (process.argv[1] === fileURLToPath(import.meta.url)) await main();

async function main() {
    const levels = String(args.levels ?? '1').split(',').map(Number);
    const names = String(args.tasks ?? Object.keys(TASKS).join(',')).split(',');
    // Prefill is shared by every session, so a task gets longer the more run.
    const timeoutS = Number(args.timeout ?? 600), perSession = Number(args['timeout-per-session'] ?? 0), ctx = args.ctx ?? '', shared = !!args.shared;
    const out = args.out ?? `opencode-${Date.now()}`;
    const run = args.run ?? (shared ? 'opencode-shared' : 'opencode');
    mkdirSync(out, { recursive: true });
    const reqLog = join(out, 'requests.jsonl'), taskLog = join(out, 'tasks.jsonl');

    // --ports: connects someone else started (another machine, through a
    // tunnel). Their request logs stay with them.
    const fleet = args.ports ? await (async () => {
        const ports = String(args.ports).split(',').map(Number);
        const infos = await Promise.all(ports.map((p) => {
            const token = process.env.CLUSTERCHAT_TOKEN || readBridgeToken('127.0.0.1', p);
            return fetch(`http://127.0.0.1:${p}/clusterchat`, {
                headers: token ? { authorization: `Bearer ${token}` } : {},
            }).then((r) => r.json());
        }));
        return { infos, ports, stop: async () => {} };
    })() : await startFleet({ target: args._[0], server: args.server ?? null, n: shared ? 1 : Math.max(...levels),
        base: Number(args.port ?? 4750), log: reqLog, tag: () => ({ run, ctx }) });
    console.log(`${fleet.infos.length} connect${fleet.infos.length > 1 ? 's' : ''} on ${fleet.infos[0].model}, `
        + `${fleet.infos[0].ctx}-token context, ${fleet.infos.filter((x) => x.ready).length} linked`);
    try {
        for (const level of levels) {
            const before = readLog(reqLog).length, t0 = Date.now();
            const results = (await Promise.all(Array.from({ length: level }, async (_, s) => {
                const port = fleet.ports[shared ? 0 : s], res = [];
                for (let k = 0; k < names.length; k++) {
                    const name = names[(k + s) % names.length], task = TASKS[name];
                    const dir = join(out, 'repos', `L${level}-s${s}-${name}`);
                    makeRepo(dir, task);
                    const model = config(dir, port);
                    const start = Date.now();
                    const r = await runTask(dir, model, task.prompt, timeoutS + perSession * level);
                    const rec = { run, ctx, level, session: s, task: name, pass: !r.timedOut && !!task.check(dir, r.text),
                                  start, ...r };
                    appendFileSync(taskLog, JSON.stringify(rec) + '\n');
                    console.log(`  L${level} s${s} ${name}: ${rec.pass ? 'pass' : 'FAIL'} ${(r.wallMs / 1000).toFixed(0)} s, `
                        + `${r.steps} steps, ${r.tools.length} tool calls${r.timedOut ? ', timed out' : ''}`
                        + `${r.errors.length ? `, errors: ${r.errors.join(' | ')}` : ''}`);
                    res.push(rec);
                }
                return res;
            }))).flat();
            // Each request line gets its level, and its task when the port
            // had one session.
            const recs = readLog(reqLog);
            for (const r of recs.slice(before)) {
                r.level = level;
                if (!shared) r.task = results.find((t) => t.session === r.session && r.t0 >= t.start && r.t0 <= t.start + t.wallMs)?.task;
            }
            writeFileSync(reqLog, recs.map((r) => JSON.stringify(r)).join('\n') + '\n');
            console.log(`\nlevel ${level}: ${results.filter((r) => r.pass).length}/${results.length} tasks passed, `
                + `${((Date.now() - t0) / 1000).toFixed(0)} s\n${table(rows(recs.slice(before)))}\n`);
            if (args['stop-on-fail'] && results.filter((r) => r.pass).length < results.length / 2) {
                console.log('most tasks failed: stopping the ladder');
                break;
            }
        }
    } finally {
        await fleet.stop();
    }
    console.log(taskTable(readLog(taskLog)));
}

export function taskTable(recs) {
    const lines = ['| level | session | task | result | time s | steps | tool calls | tool errors | errors |', '|---:|---:|---|---|---:|---:|---:|---:|---|'];
    for (const r of recs) {
        lines.push(`| ${r.level} | ${r.session} | ${r.task} | ${r.pass ? 'pass' : r.timedOut ? 'timeout' : 'fail'} | ${(r.wallMs / 1000).toFixed(0)} | `
            + `${r.steps} | ${r.tools.length} | ${r.toolErrors.length} | ${r.errors.map((e) => e.slice(0, 80)).join('; ') || '–'} |`);
    }
    return lines.join('\n');
}
