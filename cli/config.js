// What this machine chose for each cluster: whether to lend its GPU and how
// much. Kept in $XDG_CONFIG_HOME/clusterchat/clusters.json (or
// ~/.config/clusterchat), readable by this user only, and keyed by a hash of
// the invite, so the file never holds a cluster's secret.

import { createHash, randomBytes } from 'node:crypto';
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';

const configDir = () => join(process.env.XDG_CONFIG_HOME ?? join(homedir(), '.config'), 'clusterchat');
const configFile = () => join(configDir(), 'clusters.json');

// The key for a target from join.js's parseTarget().
export const clusterKey = (target) => createHash('sha256')
    .update(target.demo ? `demo ${target.server}` : `${target.server}${target.hash}`).digest('hex').slice(0, 24);

function readAll() {
    try { return JSON.parse(readFileSync(configFile(), 'utf8')); } catch { return {}; }
}

// { lend: boolean, gb: number | null } or null if this cluster was never asked.
export function savedChoice(target) {
    return readAll()[clusterKey(target)] ?? null;
}

// Never throws: a choice that cannot be kept is asked again next time.
export function saveChoice(target, choice) {
    try {
        const dir = configDir();
        const all = readAll();
        all[clusterKey(target)] = { ...choice, at: new Date().toISOString() };
        mkdirSync(dir, { recursive: true, mode: 0o700 });
        writeFileSync(join(dir, 'clusters.json'), JSON.stringify(all, null, 2) + '\n', { mode: 0o600 });
    } catch { /* asked again next time */ }
}

// Local HTTP bridge bearer tokens, readable by this user only (0700 dir / 0600 file).
// `ensureBridgeToken()` keeps a stable per-user token in `bridge.token` so
// `opencode.json` and local scripts stay valid across `connect` restarts.
// `saveBridgeToken()` / `readBridgeToken()` / `clearBridgeToken()` handle
// per-endpoint overrides (e.g. `--token` or `CLUSTERCHAT_TOKEN`), matching
// loopback host aliases (`127.0.0.1`, `localhost`, `::1`, `0.0.0.0`, `::`).
const normalizeHost = (host) => String(host ?? '').replace(/^\[|\]$/g, '').toLowerCase();
const LOOPBACK_ALIASES = ['127.0.0.1', 'localhost', '::1', '0.0.0.0', '::'];
const isLocalAlias = (h) => LOOPBACK_ALIASES.includes(h) || /^127(?:\.\d{1,3}){3}$/.test(h);

const userTokenFile = (dir = configDir()) => join(dir, 'bridge.token');

const tokenFile = (host, port, dir = configDir()) => {
    const key = createHash('sha256').update(`${normalizeHost(host)}:${port}`).digest('hex').slice(0, 24);
    return join(dir, `bridge-${key}.token`);
};

export function ensureBridgeToken(dir = configDir()) {
    const file = userTokenFile(dir);
    try {
        const existing = readFileSync(file, 'utf8').trim();
        if (existing) return existing;
    } catch (err) {
        if (err?.code !== 'ENOENT') throw err;
    }
    const token = randomBytes(24).toString('base64url');
    mkdirSync(dir, { recursive: true, mode: 0o700 });
    try {
        writeFileSync(file, `${token}\n`, { mode: 0o600, flag: 'wx' });
        return token;
    } catch (err) {
        if (err?.code !== 'EEXIST') throw err;
        const raced = readFileSync(file, 'utf8').trim();
        if (raced) return raced;
        writeFileSync(file, `${token}\n`, { mode: 0o600 });
        return token;
    }
}

export function saveBridgeToken(host, port, token, dir = configDir()) {
    mkdirSync(dir, { recursive: true, mode: 0o700 });
    writeFileSync(tokenFile(host, port, dir), `${token}\n`, { mode: 0o600 });
}

export function readBridgeToken(host, port, dir = configDir()) {
    const h = normalizeHost(host);
    const candidates = isLocalAlias(h) ? [...new Set([h, ...LOOPBACK_ALIASES])] : [h];
    for (const cand of candidates) {
        try {
            const t = readFileSync(tokenFile(cand, port, dir), 'utf8').trim();
            if (t) return t;
        } catch { /* try next */ }
    }
    try {
        const t = readFileSync(userTokenFile(dir), 'utf8').trim();
        if (t) return t;
    } catch { /* no user token yet */ }
    return null;
}

export function clearBridgeToken(host, port, dir = configDir()) {
    try { rmSync(tokenFile(host, port, dir), { force: true }); } catch { /* best-effort */ }
}
