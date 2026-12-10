// Shared parts of the cluster benchmarks (tools/cli.load.mjs,
// tools/cli.opencode.mjs): instrumented `clusterchat connect` processes, and a
// local cluster to develop against.
//
// An instrumented connect is `clusterchat connect` (cli/bin.js) without the
// screen, plus one JSON line per request in a log file:
//
//   { tag, port, agent, t0, queueMs, prefillMs, decodeMs, fresh, cached,
//     input, output, shared, stop, calls, text, problems, error }
//
//   queueMs    from the request reaching the client to it having a seat:
//              the client's own queue (one reply at a time), tokenizing,
//              and the mesh's seat
//   prefillMs  from the seat to the engine's first token: the prefill of
//              `fresh` new tokens, plus the first token's decode
//   decodeMs   from the first token to the last, for `output - 1` tokens
//   shared     of `fresh`, tokens the mesh did not compute because another
//              chat had them (probe hit or reused chunk)
//   problems   what is wrong with the reply's tool calls (see check())
//
// A connect process is one peer, and one peer holds one seat, so N replies at
// once need N processes. startFleet() starts them on consecutive ports.
//
//   node tools/cli.fleet.mjs serve <invite link | demo> [--server url]
//        --port 4750 --log file.jsonl [--tag json]
//   node tools/cli.fleet.mjs local [--weights weights/qwen3.5-4b-q8]
//        [--ctx 16384] [--sessions 8]       a local cluster on this GPU

import { spawn } from 'node:child_process';
import { appendFileSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const SELF = fileURLToPath(import.meta.url);

// cli/bin.js's SAMPLING, which it does not export.
const SAMPLING = { temp: 0.7, topP: 1, topK: 40, rep: 1, freq: 0, pres: 0, ngram: 0, prof: 0, spec: true };

// --- One instrumented connect ---

async function serveMain(args) {
    const { parseTarget, join } = await import('../cli/join.js');
    const { makeCluster } = await import('../cli/core.js');
    const { listen } = await import('../cli/http.js');
    const { saveBridgeToken, clearBridgeToken } = await import('../cli/config.js');
    const version = JSON.parse(readFileSync(`${ROOT}/cli/package.json`, 'utf8')).version;

    const target = parseTarget(args._[0], { server: args.server ?? null });
    const port = Number(args.port);
    const tag = args.tag ? JSON.parse(args.tag) : {};
    // Rebuilds of the current reply's chat: a parked chat whose KV the GPUs
    // gave to another (`resume`), or a peer that left (`repair`).
    let rebuilds = [];
    const onEvent = (type, d) => { if (type === 'repair') rebuilds.push({ reason: d.reason, tokens: d.tokens, message: d.message }); };
    const { engine, template, info } = await join(target, { client: `clusterchat/${version}`, onEvent });

    // One reply at a time per process, so the timing of the current one is
    // one slot.
    let gen = null;
    const generate = engine.generate.bind(engine);
    engine.generate = async function* (prompt, opts) {
        const g = { t0: performance.now(), first: null, end: null };
        gen = g;
        try {
            for await (const c of generate(prompt, opts)) { g.first ??= performance.now(); yield c; }
        } finally { g.end = performance.now(); }
    };

    const { samplingDefaults } = await import('../web/prompt.js');
    const preset = template ? samplingDefaults(template.format, false) : null;
    const cluster = makeCluster({ engine, template, info, sampling: preset ? { ...SAMPLING, ...preset } : SAMPLING });
    const chat = cluster.chat;
    let agent = null;
    const timed = { ...cluster, info, async *chat(req) {
        const t0 = performance.now(), wall = Date.now();
        const rec = { ...tag, port, agent, t0: wall, msgs: req.messages.length,
                      tools: (req.tools ?? []).length, maxTokens: req.maxTokens };
        let tStart = null, text = '';
        const calls = [];
        gen = null;
        rebuilds = [];
        try {
            for await (const ev of chat(req)) {
                if (ev.type === 'start') { tStart = performance.now(); Object.assign(rec, { fresh: ev.tokens, cached: ev.cached }); }
                else if (ev.type === 'text') text += ev.text;
                else if (ev.type === 'call') calls.push({ name: ev.name, args: ev.args });
                else if (ev.type === 'end') Object.assign(rec, { stop: ev.stop, input: ev.usage.input, output: ev.usage.output, shared: ev.usage.shared ?? 0 });
                yield ev;
            }
        } catch (err) {
            rec.error = { kind: err.kind ?? 'crash', message: err.message };
            throw err;
        } finally {
            const end = performance.now();
            rec.queueMs = Math.round((tStart ?? end) - t0);
            if (gen?.first != null) {
                rec.prefillMs = Math.round(gen.first - gen.t0);
                rec.decodeMs = Math.round((gen.end ?? end) - gen.first);
            }
            rec.totalMs = Math.round(end - t0);
            rec.calls = calls.map((c) => c.name);
            if (rebuilds.length) rec.rebuilds = rebuilds;
            rec.text = text.slice(0, 400);
            rec.problems = check(req, text, calls);
            appendFileSync(args.log, JSON.stringify(rec) + '\n');
        }
    } };

    const srv = await listen(timed, {
        port, host: '127.0.0.1',
        token: args.token ?? (process.env.CLUSTERCHAT_TOKEN || null),
        onChat: (r) => { agent = r.agent; return { event() {}, fail() {}, close() {} }; },
    });
    saveBridgeToken('127.0.0.1', port, srv.token);
    console.log(`serving http://127.0.0.1:${port} ${JSON.stringify({ model: info.model, id: info.id, ctx: info.ctx, sessions: engine.net.sessions, gpus: info.gpus, ready: info.ready, token: srv.token })}`);
    // For diagnosing links: every 5 s on stderr, this peer's id and, for each
    // GPU peer, its range, whether our link to it is open and the bytes queued
    // on it. TURN hosts once, without credentials.
    const net = engine.net;
    console.warn(`ice: ${(net.ice ?? []).flatMap((x) => [x.urls].flat()).map((u) => String(u).replace(/\?.*/, '')).join(' ')}`);
    let lastLine = '';
    setInterval(() => {
        const peers = net.peers.filter((p) => p.hi > p.lo).map((p) => {
            const ch = net.links.get(p.id)?.ch;
            return `${p.id}[${p.lo}-${p.hi}]:${ch?.readyState ?? 'none'}/${ch?.bufferedAmount ?? '-'}`;
        }).join(' ');
        const line = `me ${net.id} online ${net.online} connected ${net.connected} · ${peers}`;
        if (line !== lastLine) { console.warn(line); lastLine = line; }
    }, 5000).unref();
    const leave = () => { clearBridgeToken('127.0.0.1', port); engine.drop(); setTimeout(() => process.exit(0), 200); };
    process.once('SIGINT', leave);
    process.once('SIGTERM', leave);
}

// What is wrong with a reply's tool calls, as short strings.
export function check(req, text, calls) {
    const out = [];
    if (/<\/?tool_call>|<function=|<parameter=/.test(text)) out.push('tool-call markup in the text');
    const tools = new Map((req.tools ?? []).map((t) => [t.name, t.schema ?? {}]));
    for (const c of calls) {
        const schema = tools.get(c.name);
        if (!schema) { out.push(`unknown tool ${c.name}`); continue; }
        for (const k of schema.required ?? []) if (!(k in c.args)) out.push(`${c.name}: missing ${k}`);
        for (const [k, v] of Object.entries(c.args)) {
            const p = schema.properties?.[k];
            if (!p) { out.push(`${c.name}: unknown parameter ${k}`); continue; }
            const want = p.type, got = Array.isArray(v) ? 'array' : v === null ? 'null' : typeof v;
            const fits = !want || [want].flat().some((w) => w === got || (w === 'integer' && got === 'number'));
            if (!fits) out.push(`${c.name}.${k}: ${got}, not ${want}`);
        }
    }
    return out;
}

// --- Several ---

// Start `n` instrumented connects to `target` on ports base, base + 1, …
// Resolves once every one is serving and linked. `tag(i)` is merged into
// each request's line.
export async function startFleet({ target, server = null, n, base = 4750, log, tag = () => ({}),
                                   linkWaitMs = 60000 }) {
    const procs = [];
    const stop = async () => {
        for (const p of procs) p.kill('SIGINT');
        await Promise.all(procs.map((p) => new Promise((r) => { if (p.exitCode != null) r(); else { p.once('exit', r); setTimeout(r, 3000); } })));
    };
    try {
        const infos = await Promise.all(Array.from({ length: n }, (_, i) => {
            const args = [SELF, 'serve', target, '--port', String(base + i), '--log', log,
                '--tag', JSON.stringify({ session: i, ...tag(i) }), ...(server ? ['--server', server] : [])];
            const p = spawn('node', args, { cwd: ROOT, stdio: ['ignore', 'pipe', 'pipe'] });
            procs.push(p);
            let out = '', err = '';
            // The connect's warnings (links backed up, acks late, repairs),
            // timestamped, next to the request log.
            p.stderr.on('data', (d) => {
                err += d;
                const at = new Date().toISOString().slice(11, 23);
                appendFileSync(`${log}.${base + i}.stderr`, String(d).split('\n').filter(Boolean).map((l) => `${at} ${l}`).join('\n') + '\n');
            });
            return new Promise((res, rej) => {
                p.stdout.on('data', (d) => {
                    out += d;
                    const m = /serving (\S+) (\{.*\})/.exec(out);
                    if (m) res({ url: m[1], ...JSON.parse(m[2]) });
                });
                p.once('exit', (code) => rej(new Error(`connect ${i} exited with ${code}:\n${out}${err}`)));
            });
        }));
        // join() waits 30 s for a link; a fleet of new peers can take longer.
        const t0 = Date.now();
        for (const info of infos) {
            while (Date.now() - t0 < linkWaitMs) {
                const r = await fetch(`${info.url}/clusterchat`, {
                    headers: info.token ? { authorization: `Bearer ${info.token}` } : {},
                }).then((x) => x.json()).catch(() => null);
                if (r?.ready) { info.ready = true; break; }
                await new Promise((r) => setTimeout(r, 500));
            }
        }
        return { infos, ports: infos.map((x) => Number(new URL(x.url).port)), stop };
    } catch (err) {
        await stop();
        throw err;
    }
}

// --- A local cluster ---

// The repo's signal server with `weights` as its global mesh, the static
// files behind one origin, and one headless Chrome tab holding the whole
// model on this machine's GPU. `connect demo --server <server>` joins it.
export async function localCluster({ weights = 'weights/qwen3.5-4b-q8', ctx = 16384, sessions = 8,
                                     chats = null } = {}) {
    const { launch } = await import('./harness/cdp.mjs');
    const { serve } = await import('./harness/serve.mjs');
    const L = JSON.parse(readFileSync(`${ROOT}/${weights}/manifest.json`, 'utf8')).n_layer;
    const sigPort = 18000 + Math.floor(Math.random() * 1000);
    const sig = spawn('node', ['signal-server.js'], { cwd: ROOT, stdio: ['ignore', 'pipe', 'pipe'],
        env: { ...process.env, PORT: String(sigPort), WEIGHTS_URL: `/${weights}`,
               MESH_CTX: String(ctx), MESH_SESSIONS: String(sessions),
               ...(chats && { MAX_CHATS: String(chats) }) } });
    let sigLog = '';
    sig.stdout.on('data', (d) => { sigLog += d; });
    sig.stderr.on('data', (d) => { sigLog += d; });
    await new Promise((res, rej) => {
        sig.stdout.on('data', () => /signaling on ws:/.test(sigLog) && res());
        sig.once('exit', (c) => rej(new Error(`signal server exited with ${c}:\n${sigLog}`)));
    });
    const http = await serve({ root: ROOT, signalPort: sigPort });
    const server = `http://localhost:${http.port}`;
    const browser = await launch();
    const close = async () => { await browser.close?.(); http.close?.(); sig.kill('SIGKILL'); };
    try {
        const tab = await browser.tab(`${server}/web/dev/harness.html?role=worker&at=0-${L + 2}&label=gpu&sessions=${sessions}`);
        await tab.waitFor('window.harness');
        const info = await tab.eval('window.harness.boot()');
        if (info.error) throw new Error(info.note);
        return { server, info, tab, close, log: () => sigLog };
    } catch (err) {
        await close();
        throw err;
    }
}

// --- Command line ---

export function parseArgs(argv) {
    const args = { _: [] };
    for (let i = 0; i < argv.length; i++) {
        const m = /^--([\w-]+)$/.exec(argv[i]);
        if (m) args[m[1]] = argv[i + 1] != null && !argv[i + 1].startsWith('--') ? argv[++i] : true;
        else args._.push(argv[i]);
    }
    return args;
}

if (process.argv[1] === SELF) {
    const args = parseArgs(process.argv.slice(2));
    const cmd = args._.shift();
    if (cmd === 'serve') await serveMain(args);
    else if (cmd === 'local') {
        const c = await localCluster({ weights: args.weights, ctx: Number(args.ctx ?? 16384),
                                       sessions: Number(args.sessions ?? 8) });
        console.log(`local cluster: ${c.server} (${JSON.stringify(c.info)})`);
        console.log(`  node tools/cli.fleet.mjs serve demo --server ${c.server} --port 4750 --log x.jsonl`);
        process.once('SIGINT', async () => { await c.close(); process.exit(0); });
    } else {
        console.error('usage: node tools/cli.fleet.mjs serve <target> --port n --log file | local');
        process.exit(1);
    }
}
