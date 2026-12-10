// The private clusters this browser has been in, so someone can go back to
// one without keeping its link. localStorage, never sent anywhere: an
// entry holds the invite (without the inviter's name), the cluster's tag,
// the model's name and, for a cluster this browser started, the limits it
// chose on the create page. site/js/landing.js reads the same key.

import { readInvite, cleanName } from './room.js';

export const RECENTS_KEY = 'clusterchat.recents.v1';
export const MAX_RECENTS = 8;

const TAG_RE = /^[0-9a-f]{6}$/;
const MODEL_NAME_MAX = 80;
const CONFIG_FIELDS = ['ctx', 'snaps', 'chats', 'sessions'];

const defaultStorage = () => { try { return globalThis.localStorage ?? null; } catch { return null; } };

// The invite in `hash` as it is stored: a leading '#', no `&from=`. Null for
// the public mesh and for anything readInvite() rejects.
export function canonicalHash(hash) {
    try {
        if (readInvite(hash) == null) return null;
    } catch {
        return null;
    }
    return `#${String(hash).replace(/^#/, '').replace(/&from=[^&]*$/, '')}`;
}

function cleanConfig(c) {
    if (!c || typeof c !== 'object') return null;
    const out = {};
    for (const k of CONFIG_FIELDS) {
        const n = c[k];
        out[k] = Number.isInteger(n) && n >= 1 ? n : null;
    }
    return out;
}

// An entry as stored, or null when it is not one.
function clean(e) {
    if (!e || typeof e !== 'object' || !TAG_RE.test(e.tag ?? '')) return null;
    const hash = canonicalHash(e.hash);
    if (!hash) return null;
    return {
        hash,
        tag: e.tag,
        modelName: [...String(e.modelName ?? '')].slice(0, MODEL_NAME_MAX).join(''),
        from: cleanName(e.from),
        createdByMe: !!e.createdByMe,
        lastUsed: Number.isFinite(e.lastUsed) ? e.lastUsed : 0,
        config: e.createdByMe ? cleanConfig(e.config) : null,
    };
}

// Newest first. [] when storage is blocked or holds something else.
export function loadRecents(storage = defaultStorage()) {
    let raw;
    try { raw = JSON.parse(storage?.getItem(RECENTS_KEY) ?? '[]'); } catch { return []; }
    if (!Array.isArray(raw)) return [];
    const seen = new Set();
    return raw.map(clean).filter((e) => e && !seen.has(e.tag) && seen.add(e.tag))
        .sort((a, b) => b.lastUsed - a.lastUsed);
}

function write(list, storage) {
    try { storage?.setItem(RECENTS_KEY, JSON.stringify(list)); } catch { /* not kept */ }
    return list;
}

// Adds or refreshes one cluster, keyed by its tag, and returns the list.
// What is known from an earlier visit (that this browser started it, its
// limits, who invited you) is kept when this visit does not know it.
export function saveRecent(entry, storage = defaultStorage(), now = Date.now()) {
    const list = loadRecents(storage);
    const old = list.find((e) => e.tag === entry?.tag);
    const next = clean({
        ...entry,
        createdByMe: !!(entry?.createdByMe || old?.createdByMe),
        config: entry?.config ?? old?.config ?? null,
        from: cleanName(entry?.from) || old?.from || '',
        modelName: entry?.modelName || old?.modelName || '',
        lastUsed: now,
    });
    if (!next) return list;
    return write([next, ...list.filter((e) => e.tag !== next.tag)].slice(0, MAX_RECENTS), storage);
}

export function removeRecent(tag, storage = defaultStorage()) {
    return write(loadRecents(storage).filter((e) => e.tag !== tag), storage);
}

export function clearRecents(storage = defaultStorage()) {
    try { storage?.removeItem(RECENTS_KEY); } catch { /* blocked */ }
}

export function findRecent(tag, storage = defaultStorage()) {
    return loadRecents(storage).find((e) => e.tag === tag) ?? null;
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

// "just now", "5m ago", "2h ago", "Yesterday", "3d ago", then "Nov 12".
export function relativeTime(ts, now = Date.now()) {
    const s = Math.max(0, (now - ts) / 1000);
    if (s < 60) return 'just now';
    if (s < 3600) return `${Math.floor(s / 60)}m ago`;
    if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
    if (s < 2 * 86400) return 'Yesterday';
    if (s < 7 * 86400) return `${Math.floor(s / 86400)}d ago`;
    const d = new Date(ts);
    return `${MONTHS[d.getMonth()]} ${d.getDate()}`;
}
