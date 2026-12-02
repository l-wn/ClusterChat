// Tests for web/gpu-ceiling.js: GPU fingerprinting, headroom math, range
// trimming, and localStorage-backed persistence with TTL and strictness rules.
//
//   node tools/gpu-ceiling.test.mjs

import {
    CEILING_STORAGE_KEY,
    CEILING_HEADROOM,
    CEILING_TTL_MS,
    DEFAULT_GPU_KEY,
    adapterLabel,
    gpuFingerprint,
    safeCeilingBytes,
    trimRangeToCeiling,
    createCeilingStore,
} from '../web/gpu-ceiling.js';

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};

function memoryStorage() {
    const map = new Map();
    return {
        getItem: (k) => (map.has(k) ? map.get(k) : null),
        setItem: (k, v) => { map.set(k, String(v)); },
        removeItem: (k) => { map.delete(k); },
        map,
    };
}

console.log('gpuFingerprint');
{
    ok('normalizes case and whitespace',
        gpuFingerprint('  NVIDIA ·  Ampere ') === 'nvidia · ampere');
    ok('combines extra WebGL renderer with adapter label without duplicating',
        gpuFingerprint('nvidia · ampere', 'NVIDIA GeForce RTX 3060') === 'nvidia geforce rtx 3060 | nvidia · ampere');
    ok('deduplicates identical extra and label',
        gpuFingerprint('Apple M4', 'apple m4') === 'apple m4');
    ok('falls back to DEFAULT_GPU_KEY for blank or unidentified GPU label (Firefox/Safari/Brave)',
        gpuFingerprint('') === DEFAULT_GPU_KEY
        && gpuFingerprint(null) === DEFAULT_GPU_KEY
        && gpuFingerprint('unidentified GPU (the browser reports nothing)') === DEFAULT_GPU_KEY);
    ok('adapterLabel formats adapter.info fields without duplicating and handles empty/null adapters',
        (await adapterLabel({ info: { vendor: 'nvidia', architecture: 'ada', device: '', description: '' } })) === 'nvidia · ada'
        && (await adapterLabel({ info: { vendor: 'apple', architecture: 'apple' } })) === 'apple'
        && (await adapterLabel(null)).startsWith('unidentified GPU'));
}

console.log('\nsafeCeilingBytes & trimRangeToCeiling');
{
    const gib = 2 ** 30;
    ok('applies default 15% headroom',
        safeCeilingBytes(20 * gib) === Math.floor(20 * gib * CEILING_HEADROOM));
    ok('invalid or zero lastGoodBytes yields Infinity',
        safeCeilingBytes(0) === Infinity && safeCeilingBytes(-5) === Infinity && safeCeilingBytes(NaN) === Infinity);

    // 4 positions costing 100 each + 100 fixed = 500 total.
    const costOf = () => 100;
    ok('trims from high end until total fits ceiling',
        JSON.stringify(trimRangeToCeiling([1, 5], 350, { minBlocks: 1, costOf, fixedBytes: 100 }))
        === JSON.stringify([1, 3]));
    ok('never trims below minBlocks (clamps at floor)',
        JSON.stringify(trimRangeToCeiling([1, 5], 150, { minBlocks: 2, costOf, fixedBytes: 100 }))
        === JSON.stringify([1, 3]));
    ok('returns null when input range is already narrower than minBlocks',
        trimRangeToCeiling([1, 2], 500, { minBlocks: 2, costOf, fixedBytes: 0 }) === null);
    ok('passes through unchanged when ceiling is Infinity',
        JSON.stringify(trimRangeToCeiling([1, 5], Infinity, { minBlocks: 1, costOf, fixedBytes: 100 }))
        === JSON.stringify([1, 5]));
}

console.log('\ncreateCeilingStore');
{
    const mem = memoryStorage();
    const store = createCeilingStore(mem);
    const t0 = 1_700_000_000_000;
    const key = gpuFingerprint('NVIDIA · Ampere');

    ok('empty store returns null and empty map',
        store.get(key, t0) === null && Object.keys(store.all(t0)).length === 0);

    const rec1 = store.record(key, { lastGoodBytes: 10_000, failedBytes: 11_000, reason: 'device-lost' }, t0);
    ok('records safeBytes with 15% headroom',
        rec1.safeBytes === 8500 && rec1.lastGoodBytes === 10_000 && rec1.failedBytes === 11_000
        && rec1.reason === 'device-lost', JSON.stringify(rec1));
    ok('persists under versioned storage key', Boolean(mem.getItem(CEILING_STORAGE_KEY)));
    ok('reads back before TTL', store.get(key, t0 + CEILING_TTL_MS - 1)?.safeBytes === 8500);

    // Recording a looser ceiling does not relax an unexpired stricter cap or refresh its TTL.
    const rec2 = store.record(key, { lastGoodBytes: 12_000, failedBytes: 13_000, reason: 'device-lost' }, t0 + 1000);
    ok('retains stricter unexpired safeBytes without refreshing TTL',
        rec2.safeBytes === 8500 && rec2.lastGoodBytes === 10_000 && rec2.at === t0,
        JSON.stringify(rec2));

    // Recording a stricter ceiling tightens it.
    const rec3 = store.record(key, { lastGoodBytes: 8_000, failedBytes: 9_000, reason: 'oom' }, t0 + 2000);
    ok('tightens safeBytes when a fresh session fails lower',
        rec3.safeBytes === 6800 && rec3.reason === 'oom', JSON.stringify(rec3));

    // Expired entry is ignored and pruned.
    const expiredAt = t0 + 2000 + CEILING_TTL_MS + 1;
    ok('expires after CEILING_TTL_MS', store.get(key, expiredAt) === null);
    ok('prunes expired entry from storage on read',
        Object.keys(JSON.parse(mem.getItem(CEILING_STORAGE_KEY)).adapters).length === 0);

    // Clear single key vs clearAll.
    store.record('gpu-a', { lastGoodBytes: 1000 }, t0);
    store.record('gpu-b', { lastGoodBytes: 2000 }, t0);
    store.clear('gpu-a');
    ok('clear(key) drops only that GPU', store.get('gpu-a', t0) === null && store.get('gpu-b', t0)?.safeBytes === 1700);
    store.clearAll();
    ok('clearAll() empties store', Object.keys(store.all(t0)).length === 0);

    // Blocked storage never throws.
    const broken = createCeilingStore({
        getItem() { throw new Error('SecurityError'); },
        setItem() { throw new Error('QuotaExceededError'); },
        removeItem() { throw new Error('SecurityError'); },
    });
    ok('survives blocked/throwing storage silently',
        broken.get('x', t0) === null && broken.record('x', { lastGoodBytes: 1000 }, t0)?.safeBytes === 850);
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
