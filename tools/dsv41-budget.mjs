// DeepSeek-V4.1-Flash mesh dry run: what each CLI peer of an N-peer split
// needs in VRAM, RAM and disk, and a rough decode speed, so the rental list
// is computed instead of guessed (docs/deepseek-v41.md, PLAN M0).
//
//   node tools/dsv41-budget.mjs                       # N = 5..10, 15 GiB usable VRAM
//   node tools/dsv41-budget.mjs --peers 8 --usable 22 --ctx 16384 --sessions 2
//
// Until split.js / model.js price this family (M4), the sizes here come
// straight from the tensor shapes in the release's safetensors headers, in the
// stored formats ClusterChat will use: dense FP8 -> Q8 (group 64, f32 scale),
// routed experts MXFP4 passthrough (4 KiB-aligned gate|up|down records),
// small tensors f32, KV in int8 rows with one f32 scale per 32. Rewire this to
// costDims/offloadBlockBytes once those exist, as flashnext-budget.mjs does.
//
// Cut points are the v1 mesh rule: a peer boundary may only sit before an
// index-source layer (or before layer 1), so per-token top-k never crosses a hop.

import { readFileSync } from 'node:fs';

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};

const GiB = 2 ** 30, MiB = 2 ** 20;
const gib = (n) => `${(n / GiB).toFixed(1)}`;
const argv = process.argv.slice(2);
const arg = (flag, def) => {
    const i = argv.indexOf(flag);
    return i >= 0 && i + 1 < argv.length ? argv[i + 1] : def;
};
const CONFIG = arg('--config', 'docs/dsv41-config.json');
const USABLE = Number(arg('--usable', '15')) * GiB;     // a 16 GB card, after the driver
const CTX = Number(arg('--ctx', '16384'));
const SESSIONS = Number(arg('--sessions', '2'));
const PEERS = arg('--peers', null);
// Placeholder for activation scratch until model.js prices this family:
// prefill chunk of 64 rows x q [64 x 512] f32 dominates (~8 MiB), plus the
// indexer score rows (64 x ctx f32) and the q8 matmul staging.
const SCRATCH = 512 * MiB;
// Bandwidths for the speed estimate (per peer, worst case: every routed expert misses the VRAM pool).
const RAM_GBPS = Number(arg('--ram-gbps', '8'));      // pinned host RAM -> GPU upload
const DISK_GBPS = Number(arg('--disk-gbps', '3'));    // NVMe -> host

const raw = JSON.parse(readFileSync(new URL(`../${CONFIG}`, import.meta.url), 'utf8'));
const t = raw.text_config ?? raw;
const D = t.hidden_size, NL = t.num_hidden_layers, NE = t.n_routed_experts, K = t.num_experts_per_tok;
const INTER = t.moe_intermediate_size, HD = t.head_dim, H = t.num_attention_heads;
const QR = t.q_lora_rank, OR = t.o_lora_rank, OG = t.o_groups, HC = t.hc_mult;
const ratio = t.compress_ratios.slice(0, NL);
const kvSrc = t.kv_source_layer_ids, idxSrc = t.index_source_layer_ids;
const engram = t.engram_layer_ids;

const q8 = (out, inn) => out * inn + out * Math.ceil(inn / 64) * 4;
const f32 = (n) => n * 4;
const mx4 = (out, inn) => out * inn / 2 + out * inn / 32;   // e2m1 nibbles + one e8m0 byte per 32
const EXPERT = Math.ceil((2 * mx4(INTER, D) + mx4(D, INTER)) / 4096) * 4096;
const kvRow = (w) => w + Math.ceil(w / 32) * 4;              // int8 + f32 scale per 32

ok('one expert record = 18,800,640 B (3 x (5,898,240 + 368,640) from the headers)', EXPERT === 18800640,
    `${EXPERT}`);

// Resident (GPU) bytes of one layer's non-routed-expert weights.
function layerBytes(L) {
    let b = q8(QR, D) + q8(H * HD, QR) + q8(HD, D) + q8(OG * OR, H * HD / OG) + q8(D, OG * OR);
    b += q8(INTER, D) * 2 + q8(D, INTER);                    // shared expert
    b += f32(2 * D + QR + HD + H);                           // norms + sinks
    b += f32(NE * D + NE);                                   // router + bias (kept f32)
    b += f32(2 * ((2 + HC) * HC * HC * D + (2 + HC) * HC + 3));   // hc fn/base/scale x2
    if (kvSrc.includes(L)) {
        b += f32(HD * D) * (ratio[L] > 1 ? 2 : 1) + f32(HD); // compressor wkv (+ wgate) + norm
        b += f32(t.index_head_dim * HD + t.index_head_dim);  // indexer wk + k_norm
    }
    if (idxSrc.includes(L)) b += q8(t.index_n_heads * t.index_head_dim, QR) + f32(t.index_n_heads * D);
    if (engram.includes(L)) {
        const cols = (t.engram_max_ngram_size - 1) * t.engram_n_heads * t.engram_head_dim;
        b += q8(D * (HC + 1), cols) + f32(2 * HC * D);
    }
    return b;
}
const END = q8(t.vocab_size, D);                             // embed or head, Q8
// The owner whose compressed store layer L reads (null for window-only layers).
const ownerOf = (L) => ratio[L] ? Math.max(...kvSrc.filter((s) => s <= L)) : null;

// Per-session state of a peer holding layers [a, b): window rings, plus one
// mirror (or the original) of every compressed store a held layer reads.
function stateBytes(a, b, ctx) {
    let s = (b - a) * t.sliding_window * kvRow(HD);
    const owners = new Set();
    for (let L = a; L < b; L++) if (ownerOf(L) != null) owners.add(ownerOf(L));
    for (const o of owners) {
        const rows = Math.ceil(ctx / ratio[o]);
        s += rows * (kvRow(HD) + kvRow(t.index_head_dim));
        if (ratio[o] > 1) s += f32(2 * ratio[o] * HD);       // partial-group carry
    }
    return s;
}

// Units between allowed cut points.
const CUTS = [0, 1, ...idxSrc.filter((x) => x > 1), NL];
const units = CUTS.slice(0, -1).map((a, i) => [a, CUTS[i + 1]]);
ok('cut points are increasing and cover 0..40', CUTS.every((c, i) => !i || c > CUTS[i - 1]) && CUTS.at(-1) === NL);
ok('every owner precedes or equals the first index source of its group',
    kvSrc.every((o) => idxSrc.includes(o)));

// Contiguous partition of units into n peers minimizing the most layers on one peer.
function partition(n) {
    const U = units.length;
    const memo = new Map();
    const best = (i, k) => {
        if (k === 1) return { cost: units[U - 1][1] - units[i][0], cuts: [] };
        const key = `${i},${k}`;
        if (memo.has(key)) return memo.get(key);
        let r = { cost: Infinity, cuts: [] };
        for (let j = i + 1; j <= U - k + 1 - 0 && j < U; j++) {
            const here = units[j][0] - units[i][0];
            const rest = best(j, k - 1);
            const c = Math.max(here, rest.cost);
            if (c < r.cost) r = { cost: c, cuts: [j, ...rest.cuts] };
        }
        memo.set(key, r);
        return r;
    };
    const { cuts } = best(0, n);
    const bounds = [0, ...cuts.map((j) => units[j][0]), NL];
    return bounds.slice(0, -1).map((a, i) => [a, bounds[i + 1]]);
}

const engramDisk = (L) => {
    const i = engram.indexOf(L);
    return t.engram_num_embeddings[i] * (t.engram_head_dim + t.engram_head_dim / 32);
};

function plan(n) {
    const peers = partition(n).map(([a, b], i) => {
        const nl = b - a;
        let resident = 0;
        for (let L = a; L < b; L++) resident += layerBytes(L);
        if (i === 0) resident += END;
        if (i === n - 1) resident += END;
        const states = stateBytes(a, b, CTX) * SESSIONS;
        const base = resident + states + SCRATCH;
        const pMin = Math.max(K, Math.ceil(NE / nl));
        const P = Math.floor((USABLE - base) / nl / EXPERT);
        const experts = nl * NE * EXPERT;
        const engramB = engram.filter((L) => L >= a && L < b).reduce((s, L) => s + engramDisk(L), 0);
        const missBytes = nl * K * EXPERT;                    // per decoded token, all misses
        return { a, b, nl, resident, states, base, pMin, P, fits: P >= pMin,
                 floor: base + pMin * nl * EXPERT, experts, engramB,
                 msRam: missBytes / (RAM_GBPS * 1e9) * 1e3,
                 msDisk: missBytes / (DISK_GBPS * 1e9) * 1e3 };
    });
    return peers;
}

{
    // Totals cross-check against the release: 40 x 384 experts ~ 289 GB on disk.
    const all = plan(1)[0];
    ok('experts total 288.8 GB (40 x 384 x 18.8 MB)', Math.abs(all.experts / 1e9 - 288.77) < 0.1,
        `${(all.experts / 1e9).toFixed(2)} GB`);
    ok('engram tables ~ 101.5 GB each (shards 47/48 hold 101,535,150,936 B incl. wkv)',
        Math.abs(engramDisk(1) / 1e9 - 101.38) < 0.1, `${(engramDisk(1) / 1e9).toFixed(2)}`);
}

console.log(`\nctx ${CTX}, ${SESSIONS} sessions, ${gib(USABLE)} GiB usable VRAM per peer; `
    + `worst-case decode = every routed expert misses the VRAM pool`);
const Ns = PEERS ? [Number(PEERS)] : [5, 6, 7, 8, 9, 10];
for (const n of Ns) {
    const peers = plan(n);
    const msRam = peers.reduce((s, p) => s + p.msRam, 0);
    const msDisk = peers.reduce((s, p) => s + p.msDisk + p.msRam, 0);
    console.log(`\n${n} peers — worst-case ${(1000 / msRam).toFixed(2)} tok/s experts in RAM, `
        + `${(1000 / msDisk).toFixed(2)} tok/s experts on disk (+ network hops)`);
    console.log('| peer | layers | resident | states | VRAM floor | P/min | fits | experts (RAM or disk) | engram disk |');
    console.log('|-----:|--------|---------:|-------:|-----------:|------:|:----:|----------------------:|------------:|');
    peers.forEach((p, i) => console.log(`| ${i} | ${p.a}-${p.b - 1} (${p.nl}) | ${gib(p.resident)} GiB `
        + `| ${(p.states / MiB).toFixed(0)} MiB | ${gib(p.floor)} GiB | ${Math.max(0, p.P)}/${p.pMin} `
        + `| ${p.fits ? 'YES' : 'no'} | ${gib(p.experts)} GiB | ${p.engramB ? gib(p.engramB) + ' GiB' : '-'} |`));
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
