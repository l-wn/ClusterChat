// Which cached models to drop when the cache of converted files is over its
// budget. Shared by the browser's cache (opfs-cache.js) and the CLI's
// (cli/hf-cache.js), which differ only in how they list and delete.
//
// The unit is a model: one key (repo, commit, dtype, converter version) and
// all its files. Models go least recently used first, and the one being
// written now is never dropped, so a model larger than the budget still loads.

// 32 GiB: a peer holds its own blocks of a model, not the model, so this is
// several models' worth for most. A page also never takes more than half of
// what the browser offers the origin.
export const DEFAULT_BUDGET = 32 * 1024 ** 3;

// entries: [{ key, bytes, used }], used a timestamp. Returns the keys to
// delete, oldest first, so that what remains (plus `needed` incoming bytes)
// fits `budget`.
export function evictions(entries, budget, keep = null, needed = 0) {
    let total = entries.reduce((a, e) => a + e.bytes, 0) + Math.max(0, needed);
    const out = [];
    for (const e of [...entries].sort((a, b) => a.used - b.used)) {
        if (total <= budget) break;
        if (e.key === keep) continue;
        out.push(e.key);
        total -= e.bytes;
    }
    return out;
}
