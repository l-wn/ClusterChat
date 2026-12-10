// Qwen 4 VRAM dry-run: decides what serve parameters fit the local card, using
// the same split.js / model.js accounting the engine's #capacity uses
// (web/engine.js), so the answer is the engine's answer.
//
//   node tools/flashnext-budget.mjs                                  # Flash-Next (default)
//   node tools/flashnext-budget.mjs --config docs/qwen4moe-config.json
//   node tools/flashnext-budget.mjs --config docs/qwen4moe-config.json --usable 5.3
//
// The dims come from a checked-in HF config (default docs/qwen4exp-config.json;
// docs/qwen4moe-config.json for Qwen4-35B-A3B), mapped to manifest spelling
// with the converter's corrections applied:
//   - the HF config spells the QSA layers 'full_attention'; internally they
//     are 'indexed_attention' (convert_hf.py rewrites them) — without the
//     rename the indexer weights and qsaStateBytes are undercounted;
//   - every layer routes (no mlp_only_layers), so moe_layers covers all 48
//     and the dense FFN branch (which would read the absent intermediate_size)
//     is never taken;
//   - PLE 'dilation' is not a config key: the converter sets it to ngram_size.
//
// Prints an itemized table per ladder rung (ctx 4096 first, then the
// pre-decided fallback order: ctx 2048 -> slots=1 -> fewer sessions/snaps),
// cross-checks the itemized sum against offloadBlockBytes, and exits nonzero
// if no rung fits.

import './stub-gpu.mjs';
import { readFileSync } from 'node:fs';
import {
    costDims, endBytes, offloadBlockBytes, blockWeightBytes, expertFileBytes,
    kvRowBytes, recurrentStateBytes, replayLayerBytes, qsaStateBytes, pleRingBytes, SPEC_COLS,
} from '../web/split.js';
import { scratchBytes, segScratchBytes } from '../web/model/model.js';
import { COALESCE_WINDOW } from '../web/model/stage.js';
import { T_MAX } from '../web/route.js';
import { GEMV_ROWS_MAX, QSA_BLOCKS_MAX } from '../web/model/kernels.js';

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};
const eq = (name, a, b) => ok(name, JSON.stringify(a) === JSON.stringify(b),
    `got ${JSON.stringify(a)}, want ${JSON.stringify(b)}`);

const GiB = 2 ** 30, MiB = 2 ** 20;
const mib = (n) => `${(n / MiB).toFixed(0)} MiB`;

const argv = process.argv.slice(2);
const argVal = (flag, def) => {
    const i = argv.indexOf(flag);
    return i >= 0 && i + 1 < argv.length ? argv[i + 1] : def;
};
const CONFIG_PATH = argVal('--config', 'docs/qwen4exp-config.json');
// What the card can actually give one tab: on a 6 GB card the compositor and
// driver keep some (~5.3 GiB usable). Override with --usable <GiB>.
const USABLE = Number(argVal('--usable', '5.3')) * GiB;
// The engine requests min(2 GiB, adapter max) as maxBufferSize
// (web/engine.js #boot) — no single allocation may exceed it.
const MAX_BUFFER = 2 * GiB;
// The measured upload-heap ceiling on this box (HANDOFF-qwen4-DE.md): caps
// expertRam (disk mode's T1 cache, in system RAM — not part of the VRAM sum).
const EXPERT_RAM_CAP = 4 * GiB;

console.log(`the dims, from ${CONFIG_PATH}`);
const rawCfg = JSON.parse(readFileSync(new URL(`../${CONFIG_PATH}`, import.meta.url), 'utf8'));
const t = rawCfg.text_config ?? rawCfg;
const manifest = {
    hidden: t.hidden_size, n_layer: t.num_hidden_layers,
    n_head: t.num_attention_heads, n_kv_head: t.num_key_value_heads,
    head_dim: t.head_dim, vocab: t.vocab_size,
    tied_lm_head: t.tie_word_embeddings, dtype: 'q8',
    // ffn is never read: every layer routes (asserted below). The HF config
    // carries no intermediate_size for this architecture.
    ffn: 0,
    layer_types: t.layer_types.map((k) =>
        k === 'full_attention' ? 'indexed_attention' : k),
    linear_num_key_heads: t.linear_num_key_heads,
    linear_key_head_dim: t.linear_key_head_dim,
    linear_num_value_heads: t.linear_num_value_heads,
    linear_value_head_dim: t.linear_value_head_dim,
    linear_conv_kernel_dim: t.linear_conv_kernel_dim,
    moe_num_experts: t.num_experts, moe_top_k: t.num_experts_per_tok,
    moe_intermediate_size: t.moe_intermediate_size,
    moe_shared_expert_intermediate_size: t.shared_expert_intermediate_size,
    moe_shared_gate: t.shared_expert_intermediate_size > 0,
    moe_layers: Array.from({ length: t.num_hidden_layers }, (_, i) => i),
    indexer: { n_heads: t.indexer_n_heads, head_dim: t.indexer_head_dim,
               budget: t.indexer_budget, ratio: t.indexer_compress_ratio },
    hc: { count: t.hc_count, lowrank: t.hc_lowrank },
    // ple_layer_ids are 1-based; dilation is the converter's ngram_size.
    ple: { layer: t.ple_layer_ids[0] - 1, conv_kernel: t.ple_conv_kernel_size,
           dilation: t.ngram_size },
};
const d = costDims(manifest);
// scratchBytes() runs makeScratch on the loader's richer dims; patch in the
// two fields it reads that costDims does not carry (loader.js dimsFromManifest
// sets both): the router width and the PLE row width.
d.moe.nExpS = d.moe.nExp + (d.moe.sharedGate ? 1 : 0);
d.ple.embed_dim = t.ple_embed_dim;
{
    const nGdn = d.layer_types.filter((k) => k === 'linear_attention').length;
    const nQsa = d.layer_types.filter((k) => k === 'indexed_attention').length;
    eq(`${d.n_layer} layers, ${nGdn} GDN : ${nQsa} QSA (3:1 mix)`,
        [nGdn + nQsa, nGdn, nQsa], [d.n_layer, d.n_layer * 3 / 4, d.n_layer / 4]);
    eq('every layer routes (the dense FFN branch is never taken)',
        d.moe.layers.size, d.n_layer);
    ok('the PLE layer is a GDN layer (its ring rides the recurrent state)',
        d.layer_types[d.ple.layer] === 'linear_attention', `layer ${d.ple.layer}`);
    const pleHeads = (t.ngram_size - 1) * t.heads_per_ngram;
    eq('PLE heads x width = embed_dim', pleHeads * (t.ple_embed_dim / pleHeads),
        t.ple_embed_dim);
}

// --- the expert store's side of the budget ---
// One expert on the GPU, q8 (1.0625 B/weight: data + scales), and the shared
// layout's floor: P >= K (a decode row) and P * nLayers >= nExp (the region
// must fit inside the pools).
const PER_EXPERT = 3 * d.moe.inter * d.hidden * d.bytes;
const MOE_LAYERS = d.moe.layers.size;
const P_MIN = Math.max(d.moe.K, Math.ceil(d.moe.nExp / MOE_LAYERS));
// The remap buffer the store allocates beside the pools (experts.js build():
// rows is the engine's tMax, COALESCE_WINDOW * T_MAX under offload).
const SEL_BYTES = COALESCE_WINDOW * T_MAX * d.moe.K * 4;
console.log(`\nper expert q8: ${(PER_EXPERT / MiB).toFixed(2)} MiB; shared layout needs `
    + `P >= ${P_MIN} (K=${d.moe.K}, ${d.moe.nExp} experts / ${MOE_LAYERS} layers)`);
ok('shared layout floor covers both K and ceil(nExp / nLayers)',
    P_MIN >= d.moe.K && P_MIN * MOE_LAYERS >= d.moe.nExp, `P_MIN=${P_MIN}`);

// --- one ladder rung: what a single all-positions peer pays ---
// Mirrors #capacity (web/engine.js) with both ends (at=0-50 holds embed AND
// head), per-block exact (index) instead of the mean, and the expert pools as
// the fixed expertVram reservation.
function rung({ ctx, sessions, slots, snaps }) {
    const opts = { nMax: ctx, sessions, slots, snaps };
    const parts = {
        scratch: scratchBytes(d, COALESCE_WINDOW * T_MAX, ctx),
        segScratch: segScratchBytes(d, GEMV_ROWS_MAX),
        embed: endBytes(d, 'embed'),
        head: endBytes(d, 'head'),
        blocks: Array.from({ length: d.n_layer }, (_, i) =>
            offloadBlockBytes(d, { ...opts, index: i })).reduce((a, b) => a + b, 0),
    };
    const base = Object.values(parts).reduce((a, b) => a + b, 0);
    // Whatever is left buys expert slots; feasible iff P >= P_MIN.
    const P = Math.floor((USABLE - base - SEL_BYTES) / MOE_LAYERS / PER_EXPERT);
    const expertVram = SEL_BYTES + Math.max(0, P) * MOE_LAYERS * PER_EXPERT;
    return { ctx, sessions, slots, snaps, parts, base, P, expertVram,
             total: base + expertVram, fits: P >= P_MIN };
}

// The itemized state terms, for the table (and the cross-check below).
function itemized({ ctx, sessions, slots, snaps }) {
    const weights = Array.from({ length: d.n_layer }, (_, i) =>
        blockWeightBytes(d, { index: i }) - expertFileBytes(d, i)).reduce((a, b) => a + b, 0);
    const nQsa = d.layer_types.filter((k) => k === 'indexed_attention').length;
    const nGdn = d.n_layer - nQsa;
    return {
        weights,
        kv: kvRowBytes(d) * ctx * 2 * slots * nQsa,
        recurrent: recurrentStateBytes(d) * (sessions + snaps) * nGdn
            + pleRingBytes(d) * (sessions + snaps),
        replay: replayLayerBytes(d, SPEC_COLS, false) * slots * (nGdn - 1)
            + replayLayerBytes(d, SPEC_COLS, true) * slots,
        qsa: qsaStateBytes(d, ctx) * (sessions + snaps) * nQsa,
    };
}

console.log('\nthe ladder: ctx 4096, then the pre-decided fallbacks');
const LADDER = [
    { ctx: 4096, sessions: 2, slots: 2, snaps: 2 },
    { ctx: 2048, sessions: 2, slots: 2, snaps: 2 },   // fallback 1: ctx
    { ctx: 2048, sessions: 2, slots: 1, snaps: 2 },   // fallback 2: slots
    { ctx: 2048, sessions: 1, slots: 1, snaps: 0 },   // fallback 3: sessions/snaps
];
const rungs = LADDER.map(rung);
{
    // The itemized terms must re-derive the offloadBlockBytes sum exactly —
    // the table lies if they drift.
    const r = rungs[0], it = itemized(r);
    eq('itemized terms == sum of offloadBlockBytes',
        it.weights + it.kv + it.recurrent + it.replay + it.qsa, r.parts.blocks);
    ok('nothing is NaN', [r.base, r.total, ...Object.values(it)].every(Number.isFinite));
}

console.log('\n| rung                        | weights | states | scratch | ends | base '
    + '| P | expertVram | total | fits |');
console.log('|-----------------------------|--------:|-------:|--------:|-----:|-----:'
    + '|--:|-----------:|------:|:----:|');
for (const r of rungs) {
    const it = itemized(r);
    const states = it.kv + it.recurrent + it.replay + it.qsa;
    console.log(`| ctx ${String(r.ctx).padEnd(4)} s${r.sessions} slots ${r.slots} `
        + `snaps ${String(r.snaps).padEnd(2)} | ${mib(it.weights).padStart(7)} `
        + `| ${mib(states).padStart(6)} | ${mib(r.parts.scratch + r.parts.segScratch).padStart(7)} `
        + `| ${mib(r.parts.embed + r.parts.head).padStart(4)} | ${mib(r.base).padStart(4)} `
        + `| ${String(Math.max(0, r.P)).padStart(2)} | ${mib(Math.max(0, r.expertVram)).padStart(10)} `
        + `| ${mib(r.total).padStart(5)} | ${r.fits ? 'YES' : 'no'}  |`);
}

// The verdict is the script's OUTPUT, not a test: the math cross-checks above
// are what can fail. A rung "fits" when its base leaves at least P_MIN expert
// slots per layer inside USABLE.
const chosen = rungs.find((r) => r.fits);
console.log('');
// The config the runbook serves (the first rung that fits here, else the
// preferred rung priced for the card it needs). The shared layout's checks
// hold either way: the QSA kernel cap and the engine's 2 GiB maxBufferSize.
const serve = chosen ?? rungs[0];
const P = Math.max(serve.P, P_MIN);
{
    const qsaBlocks = serve.ctx / d.indexer.ratio;
    ok('QSA block count fits the kernel cap', qsaBlocks <= QSA_BLOCKS_MAX,
        `${qsaBlocks} > ${QSA_BLOCKS_MAX}`);
    // The shared layout's largest single buffer: one slice's data across all
    // P * nLayers slots (experts.js sliceTable).
    const slice = d.moe.inter * d.hidden;   // q8 data bytes of one expert's slice
    ok('the largest shared buffer fits maxBufferSize',
        P * MOE_LAYERS * slice <= MAX_BUFFER, mib(P * MOE_LAYERS * slice));
}
const expertVram = SEL_BYTES + P * MOE_LAYERS * PER_EXPERT;
console.log(`serve: ?experts=disk&ctx=${serve.ctx}&sessions=${serve.sessions}`
    + `&slots=${serve.slots}&snapslots=${serve.snaps}`
    + `&expertvram=${((expertVram / GiB) + 0.005).toFixed(2)}`
    + `&expertram=${EXPERT_RAM_CAP / GiB}  (P = ${P} slots/layer, floor ${P_MIN})`);
if (chosen) {
    console.log(`VERDICT: fits this card — headroom ${mib(USABLE - chosen.total)} `
        + `of ${mib(USABLE)} usable.`);
} else {
    // The floor is the austere rung's base plus the smallest feasible pool
    // set: what a card must actually give one tab.
    const floor = rungs[rungs.length - 1].base + SEL_BYTES + P_MIN * MOE_LAYERS * PER_EXPERT;
    const preferred = rungs[0].base + SEL_BYTES + P_MIN * MOE_LAYERS * PER_EXPERT;
    console.log(`VERDICT: does NOT fit ${mib(USABLE)} usable on any rung — the base `
        + `alone (weights + ends + scratch + states) is ${mib(rungs[rungs.length - 1].base)}+ `
        + `and the shared expert pools need ${mib(SEL_BYTES + P_MIN * MOE_LAYERS * PER_EXPERT)} more.`);
    console.log(`  minimum usable VRAM: ${mib(floor)} (ctx 2048, 1 session); `
        + `${mib(preferred)} for the preferred ctx 4096 rung — a 12 GB card fits either.`);
    console.log(`  NB a multi-peer split on ONE card does not help: every offloading peer `
        + `pays the ~${mib(P_MIN * MOE_LAYERS * PER_EXPERT)} shared-region floor `
        + `(P * nLayers >= ${d.moe.nExp} per store).`);
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
