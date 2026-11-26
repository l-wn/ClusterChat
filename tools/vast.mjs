// Drive the GPU peers on a rented box (setup-gpu-peer.sh) from here: answer
// the welcome popup, move them to a new private cluster or back to the demo,
// and report what they and their cards are doing. Talks to each peer's
// Chrome over DevTools through an SSH tunnel:
//
//   ssh -N -p <port> -L 19222:localhost:9222 -L 19223:localhost:9223 root@<host>
//
//   node tools/vast.mjs status
//   node tools/vast.mjs demo                     both peers on the public demo
//   node tools/vast.mjs rejoin <url> --peer 1    restart one peer into <url>
//   node tools/vast.mjs create --ctx 16384 --sessions 32 [--chats n]
//                                                a new private cluster, created
//                                                by the first peer and joined
//                                                by the rest. Prints the invite.
//
// Options: --ports 19222,19223  --ssh "-p 40222 root@host"  --limit 20gb
//          --site https://clusterchat.io  --modules /  --page /chat
//          --split 66 | no      pin each peer to an even share of this many
//                               positions with the page's ?at=, so the model
//                               loads in one pass and every run splits it the
//                               same way (66: Qwen3.8-27B). `no`: the server
//                               places them and they grow.
//          --contribute no      join without lending (for testing this file)
//          --peer-env "A=1 B=2;A=3 B=4"   each peer's setup-gpu-peer.sh
//                               environment, in --ports order. With it (and
//                               --ssh), every move restarts both Chromes
//                               first, so no page's GPU memory is left over
//                               from the last cluster. Default: the vast box's
//                               two 3090s at PCI 02:00.0 and 03:00.0.
//
// Imported, configure() takes the same options as an object.

import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import WebSocket from 'ws';
import { parseArgs } from './cli.fleet.mjs';

const cfg = {};
export function configure(o = {}) {
    Object.assign(cfg, {
        ports: String(o.ports ?? '19222,19223').split(',').map(Number),
        ssh: o.ssh ? String(o.ssh).split(' ') : null,
        site: o.site ?? 'https://clusterchat.io',
        limit: o.limit ?? '20gb',
        // Where the page's modules are: the root on the deployed site
        // (dist/), /web/ on a dev server.
        modules: o.modules ?? '/',
        // The peer page: /chat on the site, /web/peer.html on a dev server.
        page: o.page ?? '/chat',
        split: o.split === 'no' ? null : Number(o.split ?? 66),
        contribute: o.contribute !== 'no',
        peerEnv: String(o['peer-env'] ?? o.peerEnv ?? 'DRI_PRIME=pci-0000_02_00_0 PORT=9222 STATE=~/.chattorrent-peer0;'
            + 'DRI_PRIME=pci-0000_03_00_0 PORT=9223 STATE=~/.chattorrent-peer1').split(';').filter(Boolean),
    });
    return cfg;
}
configure();

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export const demoUrl = () => `${cfg.site}${cfg.page}?direct=1`;

// Peer i's share of the positions, as ?at=lo-hi.
function at(i) {
    if (!cfg.split) return '';
    const n = cfg.ports.length, lo = Math.round(i * cfg.split / n), hi = Math.round((i + 1) * cfg.split / n);
    return `&at=${lo}-${hi}`;
}
const withAt = (url, i) => { const [a, h] = url.split('#'); return `${a}${at(i)}${h ? `#${h}` : ''}`; };

// The peer's page tab on DevTools `port`, as { url, eval(expr), close() }.
async function page(port) {
    const targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
    const t = targets.find((x) => x.type === 'page' && x.url.includes(cfg.page)) ?? targets.find((x) => x.type === 'page');
    if (!t) throw new Error(`no page on DevTools port ${port}`);
    const ws = new WebSocket(t.webSocketDebuggerUrl, { maxPayload: 64 << 20 });
    await new Promise((res, rej) => { ws.once('open', res); ws.once('error', rej); });
    let next = 1;
    const waiting = new Map();
    ws.on('message', (d) => {
        const m = JSON.parse(d);
        if (m.id && waiting.has(m.id)) { waiting.get(m.id)(m); waiting.delete(m.id); }
    });
    const send = (method, params = {}) => new Promise((res) => {
        const id = next++;
        waiting.set(id, res);
        ws.send(JSON.stringify({ id, method, params }));
    });
    return {
        url: t.url,
        async eval(expression) {
            const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
            if (r.error) throw new Error(r.error.message);
            if (r.result.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description ?? r.result.exceptionDetails.text);
            return r.result.result.value;
        },
        // A load driven from DevTools: no race with the page's own timers.
        navigate: (url) => send('Page.navigate', { url }),
        close: () => ws.close(),
    };
}

// What the page shows: its status line, context, and whether it is lending
// and still downloading (the contribute band, web/peer.js's showLending()).
const STATE = `(() => {
    const t = (id) => document.getElementById(id)?.innerText?.trim() ?? null;
    const lending = document.getElementById('contribBtn')?.classList.contains('off') === false;
    return { url: location.href, status: t('status'), ctx: t('ctx'), lending, speed: t('speed') };
})()`;

async function state(port) {
    const p = await page(port).catch(() => null);
    if (!p) return null;
    try { return await p.eval(STATE); } catch { return null; } finally { p.close(); }
}

// Point the tab at `url` with the welcome popup already answered, and, for
// the creator, the cluster's settings where the page reads them. The storage
// is written from a page on the site (the modules live there), then the tab
// loads `url` afresh through about:blank, so a change of hash alone still
// reloads. Throws unless the tab ends up on `url`.
async function go(port, url, { creator = null } = {}) {
    let p = await page(port);
    if (!p.url.startsWith(cfg.site)) {
        // A page on the site that is not the chat, so the tab joins nothing.
        await p.navigate(`${cfg.site}/about`);
        p.close();
        await sleep(4000);
        p = await page(port);
    }
    await p.eval(`(async () => {
        const { joinedKey } = await import(${JSON.stringify(cfg.modules + 'welcome.js')});
        const room = await import(${JSON.stringify(cfg.modules + 'room.js')});
        const secret = room.readInvite(new URL(${JSON.stringify(url)}).hash) || null;
        localStorage.setItem('chattorrent.welcome.v1', JSON.stringify({ v: 1, agreed: true,
            contribute: ${cfg.contribute}, limit: ${JSON.stringify(cfg.contribute ? cfg.limit : '')} }));
        sessionStorage.setItem(joinedKey(secret), '1');
        const c = ${JSON.stringify(creator)};
        if (c && secret) {
            sessionStorage.setItem(room.creatorKey(secret), '1');
            if (c.ctx) sessionStorage.setItem(room.ctxKey(secret), String(c.ctx));
            if (c.sessions) sessionStorage.setItem(room.sessionsKey(secret), String(c.sessions));
            if (c.chats) sessionStorage.setItem(room.chatsKey(secret), String(c.chats));
        }
        return true;
    })()`);
    await p.navigate('about:blank');
    await sleep(1000);
    await p.navigate(url);
    p.close();
    await sleep(3000);
    const q = await page(port);
    q.close();
    const at = q.url;
    if (at !== url) throw new Error(`peer ${port} is on ${at}, not ${url}`);
}

// Wait until `until(state)` holds for the tab, printing each new state.
// Resolves the state, or null after `ms`.
async function wait(port, until, ms) {
    const t0 = Date.now();
    let last = null;
    while (Date.now() - t0 < ms) {
        await sleep(5000);
        const s = await state(port);
        if (!s) continue;
        const line = `${s.status} · ${s.ctx} · ${s.lending ? `lending ${s.speed}` : 'not lending'}`;
        if (line !== last) { console.log(`  ${port}: ${line}`); last = line; }
        if (until(s)) return s;
    }
    console.log(`  ${port}: gave up after ${ms / 1000} s`);
    return null;
}
// Joined and, if lending, claimed: lending and past "starting up".
const joined = (s) => !/starting up/.test(s.status ?? 'starting up') && (!cfg.contribute || s.lending);
// The cluster can answer: the page's status is "ready".
const ready = (s) => s.status === 'ready';

export function gpus() {
    if (!cfg.ssh) return '(no --ssh: no nvidia-smi)';
    try {
        return execFileSync('ssh', [...cfg.ssh, 'nvidia-smi --query-gpu=index,pci.bus_id,memory.used,memory.total,utilization.gpu --format=csv,noheader'],
            { encoding: 'utf8', timeout: 20000, stdio: ['ignore', 'pipe', 'ignore'] }).trim();
    } catch (err) { return `nvidia-smi failed: ${err.message.split('\n')[0]}`; }
}

export async function status() {
    const tabs = [];
    for (const port of cfg.ports) tabs.push({ port, ...(await state(port) ?? { error: 'no page' }) });
    return { tabs, gpus: gpus() };
}

// Every peer to `url`: the first as the creator (`creator` is its settings,
// null for the demo), the rest once it has claimed. Resolves when every tab
// says ready, or throws after `readyMs`.
export async function move(url, creator = null, { readyMs = 1800000 } = {}) {
    // All leave first, so the creator's join is the one that opens the
    // room, and start with empty GPUs.
    for (const [i, port] of cfg.ports.entries()) {
        if (cfg.ssh) { await restart(i); continue; }
        const p = await page(port);
        await p.navigate('about:blank');
        p.close();
    }
    for (const [i, port] of cfg.ports.entries()) {
        const u = withAt(url, i);
        await go(port, u, { creator: i === 0 ? creator : null });
        console.log(`peer ${port} → ${u}`);
        await wait(port, joined, 300000);
    }
    for (const port of cfg.ports) {
        if (!await wait(port, ready, readyMs)) throw new Error(`peer ${port} is not ready after ${readyMs / 1000} s`);
    }
    return status();
}

// Restart peer i's Chrome on a neutral page, so its GPU holds nothing.
// Chrome frees a page's GPU buffers lazily, and a new page that loads
// before they go can run out of memory with half the card free.
export async function restart(i) {
    if (!cfg.ssh || !cfg.peerEnv[i]) return;
    const env = `${cfg.peerEnv[i]} MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1 CHAT_PASS=`;
    execFileSync('ssh', [...cfg.ssh, `${env} ./setup-gpu-peer.sh stop >/dev/null 2>&1; `
        + `${env} ./setup-gpu-peer.sh start ${cfg.site}/about >/dev/null 2>&1`], { stdio: 'ignore', timeout: 60000 });
    for (let t = 0; t < 30; t++) {
        await sleep(1000);
        if (await page(cfg.ports[i]).then((p) => { p.close(); return true; }, () => false)) return;
    }
    throw new Error(`peer ${cfg.ports[i]}'s Chrome did not come back`);
}

// One peer, alone, to `url` (a cluster the others are already in), pinned to
// its share. Resolves once it says ready.
export async function rejoin(i, url, { readyMs = 1800000 } = {}) {
    await restart(i);
    const u = withAt(url, i);
    await go(cfg.ports[i], u);
    console.log(`peer ${cfg.ports[i]} → ${u}`);
    if (!await wait(cfg.ports[i], ready, readyMs)) throw new Error(`peer ${cfg.ports[i]} is not ready`);
    return status();
}

// A new private cluster. Resolves { invite, status }.
export async function create({ ctx = 16384, sessions = 32, chats = null } = {}) {
    const { webcrypto } = await import('node:crypto');
    globalThis.crypto ??= webcrypto;    // Node 18
    const secret = (await import('../web/room.js')).newSecret();
    const st = await move(`${cfg.site}${cfg.page}?direct=1#mesh=${secret}`, { ctx, sessions, chats });
    return { invite: `${cfg.site}${cfg.page}#mesh=${secret}`, status: st };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
    const args = parseArgs(process.argv.slice(2));
    configure(args);
    const cmd = args._[0];
    if (cmd === 'status') console.log(JSON.stringify(await status(), null, 2));
    else if (cmd === 'rejoin') console.log(JSON.stringify(await rejoin(Number(args.peer ?? 1), args._[1]), null, 2));
    else if (cmd === 'demo') console.log(JSON.stringify(await move(demoUrl()), null, 2));
    else if (cmd === 'create') {
        const r = await create({ ctx: Number(args.ctx ?? 16384), sessions: Number(args.sessions ?? 32),
                                 chats: args.chats ? Number(args.chats) : null });
        console.log(`${JSON.stringify(r.status, null, 2)}\n\ninvite: ${r.invite}`);
    } else {
        console.error('usage: node tools/vast.mjs status | demo | create --ctx n --sessions n');
        process.exit(1);
    }
    process.exit(0);
}
