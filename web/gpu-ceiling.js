// Learned per-GPU VRAM ceilings, persisted in bytes rather than position count
// so a cap learned on one model or context length transfers cleanly to another.
//
// Pure and DOM-free at import time so Node unit tests and the serving worker
// can import the policy helpers directly, while the main thread wires
// `createCeilingStore()` to localStorage.

export const CEILING_STORAGE_KEY = 'chattorrent.gpu-ceiling.v1';

// Headroom left under the last whole-holding pass that succeeded before a GPU
// device loss or out-of-memory error. 15% gives room for background apps, KV
// growth and driver fragmentation without sitting one block below the cliff.
export const CEILING_HEADROOM = 0.85;

// Learned ceilings expire so a one-off crash while another heavy app was open
// does not permanently handicap the GPU.
export const CEILING_TTL_MS = 14 * 24 * 60 * 60 * 1000;

// Fallback key when a browser hides adapter identity (e.g. Firefox, Safari,
// Brave). localStorage is already per-machine and per-origin, so a fixed key
// still protects that device across reloads.
export const DEFAULT_GPU_KEY = 'default';

const UNIDENTIFIED_RE = /^unidentified gpu\b/i;

// The GPU WebGPU chose, as a printable string. On a laptop the compositor and
// WebGPU can use different GPUs. Kept here (and re-exported by kernels.js) so
// lightweight pages like create.html can compute the same gpuKey without
// loading the WGSL shader module.
//
// `adapter.info` is the current API and `requestAdapterInfo()` the older async
// one. Either may return blank fields.
export async function adapterLabel(adapter) {
    if (!adapter) return 'unidentified GPU (the browser reports nothing)';
    const info = adapter.info
        ?? (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : null);
    const parts = [info?.description, info?.device, info?.vendor, info?.architecture]
        .filter((v) => v && String(v).trim());
    const seen = [...new Set(parts.map(String))];
    return seen.length ? seen.join(' · ') : 'unidentified GPU (the browser reports nothing)';
}

// Normalize an adapter label (and optional extra qualifier such as a WebGL
// renderer string) into a stable key. Falls back to DEFAULT_GPU_KEY when the
// browser exposes no usable adapter identity.
export function gpuFingerprint(label, extra = null) {
    const clean = (v) => String(v ?? '').trim().replace(/\s+/g, ' ').toLowerCase();
    const parts = [extra, label]
        .map(clean)
        .filter((s) => s && !UNIDENTIFIED_RE.test(s));
    const unique = [...new Set(parts)];
    return unique.length ? unique.join(' | ') : DEFAULT_GPU_KEY;
}

// Safe byte ceiling derived from the last known-good VRAM footprint.
export function safeCeilingBytes(lastGoodBytes, headroom = CEILING_HEADROOM) {
    if (!(lastGoodBytes > 0) || !Number.isFinite(lastGoodBytes)) return Infinity;
    const factor = Number.isFinite(headroom) && headroom > 0 && headroom <= 1
        ? headroom : CEILING_HEADROOM;
    return Math.max(1, Math.floor(lastGoodBytes * factor));
}

// Shrink a reload range `[lo, hi)` from the high end until its estimated VRAM
// footprint fits `ceilingBytes`. Returns `null` if even `minBlocks` exceeds the
// ceiling or `hi <= lo`.
export function trimRangeToCeiling([lo, hi], ceilingBytes,
                                   { minBlocks = 1, costOf, fixedBytes = 0 } = {}) {
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo) return null;
    const floor = Math.max(1, minBlocks || 1);
    if (!Number.isFinite(ceilingBytes)) return hi - lo >= floor ? [lo, hi] : null;
    if (typeof costOf !== 'function') return hi - lo >= floor ? [lo, hi] : null;

    let end = hi;
    const totalFor = (to) => {
        let sum = Math.max(0, fixedBytes);
        for (let p = lo; p < to; p++) sum += Math.max(0, costOf(p, lo, to));
        return sum;
    };
    while (end - lo > floor && totalFor(end) > ceilingBytes) end--;
    if (end - lo < floor) return null;
    return [lo, end];
}

function validRecord(rec, now) {
    if (!rec || typeof rec !== 'object') return false;
    if (!(rec.safeBytes > 0) || !Number.isFinite(rec.safeBytes)) return false;
    if (!(rec.at > 0) || !Number.isFinite(rec.at)) return false;
    return now - rec.at < CEILING_TTL_MS;
}

// Persist learned ceilings in a Storage-compatible backend (localStorage on the
// main thread, or an in-memory map in tests). Never throws when storage is
// unavailable or full.
export function createCeilingStore(storage = null, { key = CEILING_STORAGE_KEY } = {}) {
    const store = storage ?? (() => {
        try { return globalThis.localStorage ?? null; }
        catch { return null; }
    })();

    function loadRaw() {
        if (!store) return {};
        try {
            const parsed = JSON.parse(store.getItem(key));
            if (parsed && typeof parsed === 'object' && parsed.v === 1
                && parsed.adapters && typeof parsed.adapters === 'object') {
                return { ...parsed.adapters };
            }
        } catch { /* corrupt or blocked storage */ }
        return {};
    }

    function saveRaw(adapters) {
        if (!store) return;
        try {
            store.setItem(key, JSON.stringify({ v: 1, adapters }));
        } catch { /* quota or blocked storage */ }
    }

    function pruned(now) {
        const raw = loadRaw();
        const live = {};
        let dropped = false;
        for (const [k, rec] of Object.entries(raw)) {
            if (validRecord(rec, now)) live[k] = rec;
            else dropped = true;
        }
        if (dropped) saveRaw(live);
        return live;
    }

    return {
        all(now = Date.now()) {
            return pruned(now);
        },

        get(gpuKey, now = Date.now()) {
            if (!gpuKey) return null;
            return pruned(now)[gpuKey] ?? null;
        },

        record(gpuKey, { lastGoodBytes, failedBytes = 0, reason = 'device-lost',
                         headroom = CEILING_HEADROOM } = {}, now = Date.now()) {
            const k = gpuKey || DEFAULT_GPU_KEY;
            const computed = safeCeilingBytes(lastGoodBytes, headroom);
            if (!Number.isFinite(computed)) return null;
            const live = pruned(now);
            const prev = live[k];
            // Keep an existing stricter cap without refreshing its TTL, so
            // repeated non-tightening events cannot extend expiry indefinitely.
            if (prev && prev.safeBytes <= computed) return prev;
            const rec = {
                safeBytes: computed,
                lastGoodBytes,
                failedBytes: failedBytes > 0 ? failedBytes : (prev?.failedBytes ?? 0),
                reason,
                at: now,
            };
            live[k] = rec;
            saveRaw(live);
            return rec;
        },

        clear(gpuKey) {
            if (!gpuKey) return;
            const raw = loadRaw();
            if (!(gpuKey in raw)) return;
            delete raw[gpuKey];
            saveRaw(raw);
        },

        clearAll() {
            if (!store) return;
            try { store.removeItem(key); } catch { /* ignore */ }
        },
    };
}
