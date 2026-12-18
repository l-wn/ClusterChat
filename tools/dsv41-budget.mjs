// DeepSeek-V4.1-Flash mesh dry run: what each CLI peer of an N-peer split
// needs in VRAM, RAM and disk, and a rough decode speed, so the rental list
// is computed instead of guessed (docs/deepseek-v41.md, PLAN M0/M4).
//
//   node tools/dsv41-budget.mjs                       # N = 5..10, 15 GiB usable VRAM
//   node tools/dsv41-budget.mjs --peers 8 --usable 22 --ctx 16384 --sessions 2
//   node tools/dsv41-budget.mjs --usable 22 --plan 'ua:38-42:64:58,se4:15-17:128:58:ram,...'
//       price an explicit placement: name:lo-hi (positions, as clusterchat --at;
//       hi exclusive):RAM GB:free disk GiB[:ram = Engram tables held in RAM].
//       Checks that the slices tile the model and hold the DSpark span, and each
//       box's disk (converted files) and RAM (expert page cache + overhead +
//       Engram tables in RAM).
//
// Builds the exact ClusterChat manifest via web/hf/dsv41.js describeDsv41
// (from docs/dsv41-config.json, or --manifest <file>) and prices every peer
// through web/split.js and web/model/dsv41.js (costDims, offloadBlockBytes,
// endBytes, dsRangeStateBytes, dsScratchBytes).
//
// A peer boundary may sit before any block: a hop carries the upstream state
// its blocks read (owner rows, candidate mask, index top-k) in its side
// payload (web/model/dsv41-side.js).

import './stub-gpu.mjs';
import { readFileSync } from 'node:fs';
import { describeDsv41 } from '../web/hf/dsv41.js';
import { dimsFromManifest } from '../web/model/loader.js';
import { dsScratchBytes } from '../web/model/dsv41.js';
import { T_MAX } from '../web/route.js';
import {
    costDims, endBytes, blockWeightBytes, offloadBlockBytes, expertFileBytes,
    dsExpertRecordBytes, dsRangeStateBytes, mtpBytes,
} from '../web/split.js';

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};

const GiB = 2 ** 30, MiB = 2 ** 20;
const gib = (n) => `${(n / GiB).toFixed(1)}`;
const mib = (n) => `${(n / MiB).toFixed(0)}`;
const argv = process.argv.slice(2);
const arg = (flag, def) => {
    const i = argv.indexOf(flag);
    return i >= 0 && i + 1 < argv.length ? argv[i + 1] : def;
};
const CONFIG = arg('--config', 'docs/dsv41-config.json');
const MANIFEST = arg('--manifest', null);
const USABLE = Number(arg('--usable', '15')) * GiB;     // 15 GiB (~16 GB card); use 22 for RTX 3090
const CTX = Number(arg('--ctx', '16384'));
const SESSIONS = Number(arg('--sessions', '2'));
const PEERS = arg('--peers', null);
const F16_KV = arg('--f32-kv', null) == null;           // CLI / Dawn has shader-f16
// Vulkan / WebGPU maxStorageBufferBindingSize ceiling (~4 GiB).
const MAX_BIND = Number(arg('--max-bind-gib', '4')) * GiB - 4;
// Bandwidths for the worst-case speed estimate (every routed expert misses the VRAM pool).
const RAM_GBPS = Number(arg('--ram-gbps', '12'));       // PCIe 4.0 host upload -> GPU
const DISK_GBPS = Number(arg('--disk-gbps', '3'));      // NVMe -> host

// Synthesize the checkpoint's tensor header map from config.json so
// describeDsv41 produces the exact real manifest offline.
function buildManifestFromConfig(raw) {
    const t = raw.text_config ?? raw;
    const D = t.hidden_size, NL = t.num_hidden_layers, V = t.vocab_size;
    const H = t.num_attention_heads, HD = t.head_dim, INTER = t.moe_intermediate_size;
    const NE = t.n_routed_experts, QR = t.q_lora_rank, OR = t.o_lora_rank, OG = t.o_groups;
    const keys = new Map();
    const put = (k, dtype, shape) => keys.set(k, { dtype, shape });
    const fp8 = (k, out, inn) => {
        put(`${k}.weight`, 'F8_E4M3', [out, inn]);
        put(`${k}.scale`, 'F8_E8M0', [out / 32, inn / 32]);
    };
    const fp4 = (k, out, inn) => {
        put(`${k}.weight`, 'I8', [out, inn / 2]);
        put(`${k}.scale`, 'F8_E8M0', [out, inn / 32]);
    };
    put('embed.weight', 'BF16', [V, D]);
    put('norm.weight', 'BF16', [D]);
    put('head.weight', 'BF16', [V, D]);
    const whereMap = new Map();
    // Layer L's tensors under prefix p (a DSpark stage: p = mtp.<s>, L past
    // the backbone, so window-only, with its own expert count).
    const layer = (p, L, nExp) => {
        put(`${p}.attn_norm.weight`, 'BF16', [D]);
        put(`${p}.ffn_norm.weight`, 'BF16', [D]);
        for (const s of ['attn', 'ffn']) {
            put(`${p}.hc_${s}_fn`, 'F32', [24, 4 * D]);
            put(`${p}.hc_${s}_base`, 'F32', [24]);
            put(`${p}.hc_${s}_scale`, 'F32', [3]);
        }
        put(`${p}.attn.attn_sink`, 'F32', [H]);
        put(`${p}.attn.q_norm.weight`, 'BF16', [QR]);
        put(`${p}.attn.kv_norm.weight`, 'BF16', [HD]);
        fp8(`${p}.attn.wq_a`, QR, D);
        fp8(`${p}.attn.wq_b`, H * HD, QR);
        fp8(`${p}.attn.wkv`, HD, D);
        fp8(`${p}.attn.wo_a`, OG * OR, (H * HD) / OG);
        fp8(`${p}.attn.wo_b`, D, OG * OR);
        if (t.kv_source_layer_ids.includes(L)) {
            put(`${p}.attn.compressor.wkv.weight`, 'BF16', [HD, D]);
            if (t.compress_ratios[L] > 1) put(`${p}.attn.compressor.wgate.weight`, 'BF16', [HD, D]);
            put(`${p}.attn.compressor.norm.weight`, 'BF16', [HD]);
            put(`${p}.attn.indexer.wk.weight`, 'BF16', [t.index_head_dim, HD]);
            put(`${p}.attn.indexer.k_norm.weight`, 'BF16', [t.index_head_dim]);
        }
        if (t.index_source_layer_ids.includes(L)) {
            fp8(`${p}.attn.indexer.wq_b`, t.index_n_heads * t.index_head_dim, QR);
            put(`${p}.attn.indexer.weights_proj.weight`, 'BF16', [t.index_n_heads, D]);
        }
        put(`${p}.ffn.gate.weight`, 'BF16', [nExp, D]);
        put(`${p}.ffn.gate.bias`, 'F32', [nExp]);
        put(`${p}.ffn.gate.bias_vl`, 'F32', [nExp]);
        fp8(`${p}.ffn.shared_experts.w1`, INTER, D);
        fp8(`${p}.ffn.shared_experts.w3`, INTER, D);
        fp8(`${p}.ffn.shared_experts.w2`, D, INTER);
        if (t.engram_layer_ids.includes(L)) {
            const i = t.engram_layer_ids.indexOf(L);
            const rows = t.engram_num_embeddings[i], W = t.engram_head_dim;
            const cols = (t.engram_max_ngram_size - 1) * t.engram_n_heads * W;
            put(`${p}.engram.embed.weight`, 'F8_E4M3', [rows, W]);
            put(`${p}.engram.embed.scale`, 'F8_E8M0', [rows, W / 32]);
            whereMap.set(`${p}.engram.embed.weight`, { path: `shard-eng-${L}.safetensors`, at: 0, bytes: rows * W });
            whereMap.set(`${p}.engram.embed.scale`, { path: `shard-eng-${L}.safetensors`, at: rows * W, bytes: rows * (W / 32) });
            put(`${p}.engram.q_weight`, 'BF16', [4, D]);
            put(`${p}.engram.k_weight`, 'BF16', [4, D]);
            fp8(`${p}.engram.wkv`, 5 * D, cols);
        }
        for (let e = 0; e < nExp; e++) {
            fp4(`${p}.ffn.experts.${e}.w1`, INTER, D);
            fp4(`${p}.ffn.experts.${e}.w3`, INTER, D);
            fp4(`${p}.ffn.experts.${e}.w2`, D, INTER);
        }
    };
    for (let L = 0; L < NL; L++) layer(`layers.${L}`, L, NE);
    // The DSpark draft head (mtp.*), as the release ships it.
    const stages = t.dspark_block_size ? t.num_nextn_predict_layers : 0;
    for (let s = 0; s < stages; s++) {
        const p = `mtp.${s}`;
        layer(p, NL + s, t.dspark_n_routed_experts || NE);
        if (s === 0) {
            fp8(`${p}.main_proj`, D, t.dspark_target_layer_ids.length * D);
            put(`${p}.main_norm.weight`, 'BF16', [D]);
        }
        if (s === stages - 1) {
            put(`${p}.norm.weight`, 'BF16', [D]);
            put(`${p}.markov_head.embed.weight`, 'BF16', [V, t.dspark_markov_rank]);
            put(`${p}.markov_head.head.weight`, 'BF16', [V, t.dspark_markov_rank]);
            put(`${p}.confidence_head.proj.weight`, 'BF16', [1, D + t.dspark_markov_rank]);
        }
    }
    const out = describeDsv41(raw, t, keys, {
        model: 'deepseek-ai/DeepSeek-V4.1-Flash-1214',
        dtype: 'q8',
        tok: { chatFormat: 'deepseek_v41', eosTokenId: 1 },
        where: (k) => whereMap.get(k),
    });
    if (out.errors.length) throw new Error(out.errors.join('; '));
    if (out.warnings.length) throw new Error(out.warnings.join('; '));
    return out.manifest;
}

const raw = JSON.parse(readFileSync(new URL(`../${CONFIG}`, import.meta.url), 'utf8'));
const manifest = MANIFEST
    ? JSON.parse(readFileSync(MANIFEST, 'utf8'))
    : buildManifestFromConfig(raw);
const cd = costDims(manifest);
const fullD = dimsFromManifest(manifest);

const NL = cd.n_layer, NE = cd.moe.nExp, K = cd.moe.K, D = cd.hidden, INTER = cd.moe.inter;
const EXPERT = dsExpertRecordBytes(cd);
const SLICE_DATA = (INTER * D) / 2;
const SEL_BYTES = T_MAX * K * 4;
const SCRATCH = dsScratchBytes(fullD, T_MAX, CTX);
const EMBED = endBytes(cd, 'embed');
const HEAD = endBytes(cd, 'head');
// The DSpark drafter, held by the head peer (mtp.bin + one expert file per
// stage, each stage one window ring per session).
const DS = cd.mtp?.dspark;
const DRAFT = DS ? {
    stages: DS.stages, K: DS.top_k, nExp: DS.n_routed_experts,
    dense: cd.stored.mtp - cd.stored.mtpExperts, experts: cd.stored.mtpExperts,
    states: mtpBytes(cd, { sessions: SESSIONS, f16: F16_KV }) - cd.stored.mtp,
} : null;

// Cross-check split.js's formula fallback against the manifest's stored file sizes.
{
    const noFiles = costDims({ ...manifest, files: undefined, experts: undefined });
    let exact = true;
    for (let L = 0; L < NL; L++) {
        const storedRes = cd.stored.blocks[L];
        const formulaRes = blockWeightBytes(noFiles, { index: L }) - expertFileBytes(noFiles, L);
        if (storedRes !== formulaRes) {
            exact = false;
            console.log(`  mismatch layer ${L}: stored ${storedRes} vs formula ${formulaRes}`);
        }
    }
    const minRes = Math.min(...cd.stored.blocks) / MiB;
    const maxRes = Math.max(...cd.stored.blocks) / MiB;
    ok(`manifest resident q8 blocks = ${minRes.toFixed(0)}–${maxRes.toFixed(0)} MiB/layer (formula matches all ${NL} layers)`,
        exact && Math.round(minRes) === 175 && Math.round(maxRes) === 361,
        `${minRes.toFixed(1)}–${maxRes.toFixed(1)} MiB`);
    ok('one expert record = 18,800,640 B (3 x (5,898,240 + 368,640))',
        EXPERT === 18800640 && expertFileBytes(cd, 0) === NE * 18800640, `${EXPERT}`);
    ok(`384-expert region slice (${mib(NE * SLICE_DATA)} MiB) fits 4 GiB storage binding limit`,
        NE * SLICE_DATA <= MAX_BIND, `${mib(NE * SLICE_DATA)} MiB`);
    const sumBlocks = Array.from({ length: NL }, (_, L) =>
        offloadBlockBytes(cd, { nMax: CTX, sessions: SESSIONS, index: L, f16: F16_KV }))
        .reduce((a, b) => a + b, 0);
    const wantBlocks = cd.stored.blocks.reduce((a, b) => a + b, 0)
        + dsRangeStateBytes(cd, 0, NL, { nMax: CTX, tMax: T_MAX, f16: F16_KV }) * SESSIONS;
    if (DRAFT) {
        ok(`DSpark drafter: mtp.bin ${mib(DRAFT.dense)} MiB + ${DRAFT.stages} x ${DRAFT.nExp} expert records `
            + `(${gib(DRAFT.experts)} GiB), on the head peer`,
            DRAFT.experts === DRAFT.stages * DRAFT.nExp * EXPERT
            && cd.stored.mtpExperts === Object.keys(manifest.experts).filter((k) => k.startsWith('mtp.'))
                .reduce((a, k) => a + manifest.experts[k].size, 0),
            `${DRAFT.experts} vs ${DRAFT.stages * DRAFT.nExp * EXPERT}`);
    }
    ok('offloadBlockBytes sum == stored resident blocks + dsRangeStateBytes * sessions',
        Math.round(sumBlocks) === Math.round(wantBlocks), `${sumBlocks} vs ${wantBlocks}`);
}

const engram = cd.ds.engram?.layers ?? [];
// The partition's units: single blocks.
const units = Array.from({ length: NL }, (_, L) => [L, L + 1]);

const engramDisk = (L) => {
    const tab = manifest.engram?.tables?.find((x) => x.layer === L);
    return tab ? tab.weight.bytes + tab.scale.bytes : 0;
};

// Resident weights + states + scratch + minimum feasible expert VRAM for a
// peer holding layers [a, b), plus embed (if a === 0) and head (if b === NL).
function peerStats(a, b) {
    const nl = b - a;
    let resident = 0;
    for (let L = a; L < b; L++) resident += cd.stored.blocks[L];
    if (a === 0) resident += EMBED;
    if (b === NL) resident += HEAD;
    let states = dsRangeStateBytes(cd, a, b, { nMax: CTX, tMax: T_MAX, f16: F16_KV }) * SESSIONS;
    // The head peer holds the DSpark drafter: its dense weights and window
    // rings always, its experts resident if all of them fit, else K slots
    // per stage in the expert store.
    const draft = b === NL && DRAFT ? DRAFT : null;
    // ...and, not holding position 0, its own copy of the embedding (the
    // drafter embeds its block; split.js mtpBytes `wte`).
    if (draft) { resident += draft.dense + (a === 0 ? 0 : EMBED); states += draft.states; }
    const base = resident + states + SCRATCH;
    const draftMin = draft ? draft.stages * draft.K * EXPERT : 0;
    const experts = nl * NE * EXPERT + (draft ? draft.experts : 0);
    const free = USABLE - base - draftMin;

    const maxSlotsPerBuf = Math.floor(MAX_BIND / SLICE_DATA);
    const regionBytes = NE * EXPERT;
    // 1. All experts fit resident in VRAM (when NE <= maxSlotsPerBuf).
    const canResident = NE <= maxSlotsPerBuf && free + draftMin >= experts;
    // 2. Plain offload layout: per-layer pool of P slots + 1 shared 384-expert region.
    const plainP = Math.min(NE, maxSlotsPerBuf,
        Math.floor((free - SEL_BYTES - regionBytes) / nl / EXPERT));
    // 3. Shared offload layout: one table of P * nl slots aliasing the region.
    const sharedCap = Math.floor(maxSlotsPerBuf / nl);
    const sharedP = Math.min(NE, sharedCap, Math.floor((free - SEL_BYTES) / nl / EXPERT));
    const sharedMin = Math.max(K, Math.ceil(NE / nl));
    const sharedFits = sharedP >= sharedMin && sharedCap >= sharedMin;

    let layout, P, pMin, floor;
    // Shared floor (lowest possible VRAM when sharedCap >= sharedMin), else plain floor.
    const minExpertVram = draftMin + (sharedCap >= sharedMin
        ? SEL_BYTES + sharedMin * nl * EXPERT
        : SEL_BYTES + regionBytes + K * nl * EXPERT);
    floor = base + minExpertVram;

    if (canResident) {
        layout = 'resident';
        P = NE;
        pMin = K;
    } else if (plainP >= K) {
        layout = 'plain';
        P = plainP;
        pMin = K;
    } else if (sharedFits) {
        layout = 'shared';
        P = sharedP;
        pMin = sharedMin;
    } else {
        layout = 'none';
        P = Math.max(0, Math.max(plainP, sharedCap >= sharedMin ? sharedP : 0));
        pMin = sharedCap >= sharedMin ? sharedMin : K;
    }

    const fits = layout !== 'none';
    const engramB = engram.filter((L) => L >= a && L < b).reduce((s, L) => s + engramDisk(L), 0);
    const missBytes = layout === 'resident' ? 0 : nl * K * EXPERT;
    return {
        a, b, nl, resident, states, base, layout, pMin, P, fits, floor, experts, engramB, draft: !!draft,
        msRam: missBytes / (RAM_GBPS * 1e9) * 1e3,
        msDisk: missBytes / (DISK_GBPS * 1e9) * 1e3,
    };
}

// Contiguous partition of blocks into n peers minimizing (maxPeerFloor, sumFloorSq)
// so end-table (+673 MiB) and Engram (+159 MiB) peers are balanced cleanly.
function partition(n) {
    const U = units.length;
    const memo = new Map();
    const better = (x, y) => (x.peak !== y.peak ? x.peak < y.peak : x.sq < y.sq);
    const best = (i, k) => {
        const a = units[i][0];
        if (k === 1) {
            // The drafter reads the target layers' inputs where it runs: the
            // head peer holds them (placement rule, HANDOFF-dsv41-mtp.md).
            if (DS && a > Math.min(...DS.target_layers)) return { peak: Infinity, sq: Infinity, cuts: [] };
            const st = peerStats(a, NL);
            // Weight by both floor and expert volume so excess peers split 8-layer blocks into 4+4.
            const metric = st.floor + st.nl * 0.25 * GiB;
            return { peak: metric, sq: metric * metric, cuts: [] };
        }
        const key = `${i},${k}`;
        if (memo.has(key)) return memo.get(key);
        let r = { peak: Infinity, sq: Infinity, cuts: [] };
        for (let j = i + 1; j <= U - k + 1 && j < U; j++) {
            const b = units[j][0];
            const st = peerStats(a, b);
            const metric = st.floor + st.nl * 0.25 * GiB;
            const rest = best(j, k - 1);
            const cand = {
                peak: Math.max(metric, rest.peak),
                sq: metric * metric + rest.sq,
                cuts: [j, ...rest.cuts],
            };
            if (better(cand, r)) r = cand;
        }
        memo.set(key, r);
        return r;
    };
    const { cuts } = best(0, n);
    const bounds = [0, ...cuts.map((j) => units[j][0]), NL];
    return bounds.slice(0, -1).map((a, i) => [a, bounds[i + 1]]);
}

function plan(n) {
    return partition(n).map(([a, b]) => peerStats(a, b));
}

{
    const allExperts = Array.from({ length: NL }, (_, L) => expertFileBytes(cd, L)).reduce((a, b) => a + b, 0);
    ok('experts total 288.8 GB (40 x 384 x 18.8 MB)', Math.abs(allExperts / 1e9 - 288.78) < 0.1,
        `${(allExperts / 1e9).toFixed(2)} GB`);
    ok('engram tables ~ 101.4 GB each (shards 47/48 hold 101,535,150,936 B incl. wkv)',
        Math.abs(engramDisk(1) / 1e9 - 101.38) < 0.1, `${(engramDisk(1) / 1e9).toFixed(2)}`);
}

// --plan: an explicit placement, one box per entry, in ring order.
const PLAN = arg('--plan', null);
const OVERHEAD_GB = Number(arg('--overhead-gb', '6'));     // process + Dawn + upload buffers
if (PLAN) {
    const NPOS = NL + 2;
    const boxes = PLAN.split(',').map((e) => {
        const [name, range, ram, disk, eng] = e.split(':');
        const [lo, hi] = range.split('-').map(Number);
        return { name, lo, hi, ram: Number(ram), disk: Number(disk), engRam: eng === 'ram' };
    }).sort((x, y) => x.lo - y.lo);
    console.log(`\nplan: ${boxes.length} boxes, ${NPOS} positions (0 embed, block i = i + 1, ${NPOS - 1} head), `
        + `ctx ${CTX}, ${SESSIONS} sessions, ${F16_KV ? 'f16' : 'f32'} stores`);
    let at = 0, tiles = true;
    for (const b of boxes) { if (b.lo !== at) tiles = false; at = b.hi; }
    ok(`slices tile positions 0–${NPOS - 1} exactly`, tiles && at === NPOS,
        boxes.map((b) => `${b.lo}-${b.hi}`).join(' '));
    const span = DS ? [Math.min(...DS.target_layers) + 1, NPOS] : null;
    const headBox = boxes.find((b) => b.hi === NPOS);
    if (span) ok(`DSpark span (positions ${span[0]}–${span[1] - 1}) on one box (${headBox?.name})`,
        headBox && headBox.lo <= span[0]);
    console.log('| box | --at | blocks | VRAM floor | layout | P | experts | disk need / free | RAM need / box | engram |');
    console.log('|-----|------|--------|-----------:|:------:|--:|--------:|----------------:|---------------:|--------|');
    for (const b of boxes) {
        const a = Math.max(0, b.lo - 1), z = Math.min(NL, b.hi - 1);
        const st = peerStats(a, z);
        // On disk: the converted files this box holds (resident + experts,
        // the drafter's on the head box; the end tables are in `resident`).
        const diskB = st.resident + st.experts;
        const engL = engram.filter((L) => L >= a && L < z);
        const engB = engL.reduce((s, L) => s + engramDisk(L), 0);
        const ramB = st.experts + OVERHEAD_GB * GiB + (b.engRam ? engB : 0);
        const diskNeed = diskB + (b.engRam ? 0 : engB);
        ok(`${b.name}: disk ${gib(diskNeed)} of ${b.disk} GiB, RAM ${(ramB / 1e9).toFixed(0)} of ${b.ram} GB`,
            st.fits && diskNeed <= b.disk * GiB * 0.95 && ramB <= b.ram * 1e9);
        console.log(`| ${b.name} | ${b.lo}-${b.hi} | ${z > a ? `${a}-${z - 1}` : '-'}${st.draft ? ' +DSpark' : ''} `
            + `| ${gib(st.floor)} GiB | ${st.layout} | ${st.P} | ${gib(st.experts)} GiB `
            + `| ${gib(diskNeed)} / ${b.disk} GiB | ${(ramB / 1e9).toFixed(0)} / ${b.ram} GB `
            + `| ${engL.length ? `L${engL.join(',L')} ${b.engRam ? 'in RAM' : 'on disk'} ${gib(engB)} GiB` : '-'} |`);
    }
    console.log(`\n${pass} passed, ${fail} failed`);
    process.exit(fail ? 1 : 0);
}

console.log(`\nctx ${CTX}, ${SESSIONS} sessions (${F16_KV ? 'f16' : 'f32'} stores), scratch ${mib(SCRATCH)} MiB, `
    + `${gib(USABLE)} GiB usable VRAM/peer; worst-case decode = every non-resident routed expert misses`);
const Ns = PEERS ? [Number(PEERS)] : [5, 6, 7, 8, 9, 10];
for (const n of Ns) {
    const peers = plan(n);
    const msRam = peers.reduce((s, p) => s + p.msRam, 0);
    const msDisk = peers.reduce((s, p) => s + p.msDisk + p.msRam, 0);
    const ramTok = msRam > 0 ? `${(1000 / msRam).toFixed(2)} tok/s` : 'all resident';
    const diskTok = msDisk > 0 ? `${(1000 / msDisk).toFixed(2)} tok/s` : 'all resident';
    console.log(`\n${n} peers — worst-case ${ramTok} experts in RAM, ${diskTok} experts on disk (+ network hops)`);
    console.log('| peer | layers | resident | states | VRAM floor | layout | P/min | fits | experts (RAM/disk) | engram disk |');
    console.log('|-----:|--------|---------:|-------:|-----------:|:------:|------:|:----:|-------------------:|------------:|');
    peers.forEach((p, i) => console.log(`| ${i} | ${p.a}-${p.b - 1} (${p.nl})${p.draft ? ' +DSpark' : ''} | ${gib(p.resident)} GiB `
        + `| ${mib(p.states)} MiB | ${gib(p.floor)} GiB | ${p.layout} | ${p.P}/${p.pMin} `
        + `| ${p.fits ? 'YES' : 'no'} | ${p.layout === 'resident' ? '0 (in VRAM)' : gib(p.experts) + ' GiB'} `
        + `| ${p.engramB ? gib(p.engramB) + ' GiB' : '-'} |`));
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
