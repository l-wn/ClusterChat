// Writes web/hf/known-good.json: HuggingFace models that pass the create
// page's full check (web/hf/source.js hfModel, the same code the page runs),
// with what the page needs to offer one instead of a model that cannot run
// (web/hf/verdict.js suggest): name, family, parameter count, active
// parameters for a MoE model, and the graphics card memory the create page
// would show at the default chat length.
//
//   node tools/known-good.mjs            # needs network; reads configs and headers, no weights
//
// A seed that no longer passes is dropped with its reason. The list's order
// is kept: with nothing to compare sizes against, the page offers the first
// entries, so put the safest small picks first.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { hfModel } from '../web/hf/source.js';
import { costDims, modelBytes, expertsTotalBytes, positions, DEFAULT_CTX, SNAP_SLOTS } from '../web/split.js';
import { dimsFromManifest } from '../web/model/loader.js';
import { claimCost } from '../web/model/budget.js';
import { familyOf } from '../web/hf/verdict.js';

const SEEDS = [
    'Qwen/Qwen3-4B-Instruct-2507',
    'Qwen/Qwen3-30B-A3B-Instruct-2507',
    'Qwen/Qwen3.5-4B',
    'Qwen/Qwen3-0.6B',
    'Qwen/Qwen3-1.7B',
    'Qwen/Qwen3.5-0.8B',
    'Qwen/Qwen3.5-2B',
    'Qwen/Qwen3-4B',
    'Qwen/Qwen3-8B',
    'Qwen/Qwen3.5-9B',
    'Qwen/Qwen3-14B',
    'Qwen/Qwen3.5-27B',
    'Qwen/Qwen3-32B',
    'Qwen/Qwen3-Coder-30B-A3B-Instruct',
    'Qwen/Qwen3.5-35B-A3B',
    'Qwen/Qwen3-Next-80B-A3B-Instruct',
    'Qwen/Qwen3.8-Flash-Next',
    'Qwen/Qwen3.5-122B-A10B',
    'Qwen/Qwen2.5-7B-Instruct',
    'Qwen/Qwen2.5-Coder-7B-Instruct',
    'HuggingFaceTB/SmolLM2-1.7B-Instruct',
];

const OUT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'web', 'hf', 'known-good.json');
const GIB = 2 ** 30;

// "30B-A3B" says its active size; otherwise estimate it from the experts'
// share of the bytes (q8 stores ~1.06 bytes a weight).
function activeOf(id, d, params) {
    const m = /[-_]A(\d+(?:\.\d+)?)B\b/i.exec(id);
    if (m) return Number(m[1]) * 1e9;
    if (!d.moe || !params) return null;
    const expertParams = expertsTotalBytes(d) / (d.bytes ?? 1.0625);
    return Math.round(params - expertParams * (1 - d.moe.K / d.moe.nExp));
}

const out = [];
for (const id of SEEDS) {
    try {
        const model = await hfModel(`hf:${id}:q8`);
        const man = model.manifest;
        const d = costDims(man);
        // A MoE model as the create page prices it: what one computer must
        // lend to hold it all with experts offloaded (budget.js claimCost).
        const ctx = Math.min(DEFAULT_CTX, man.n_pos ?? Infinity);
        const cost = d.moe ? claimCost(dimsFromManifest(man), { ctx, snaps: SNAP_SLOTS, offload: true }) : null;
        const gib = (cost ? cost.fixed + positions(d.n_layer) * cost.per
            : modelBytes(d, { nMax: ctx, snaps: SNAP_SLOTS })) / GIB;
        const info = await model.repo.info();
        const params = info.params ?? null;
        const config = await model.repo.json('config.json');
        const family = familyOf(config?.text_config?.model_type ?? config?.model_type);
        out.push({ id, name: id.split('/').pop(), family,
            params, active: d.moe ? activeOf(id, d, params) : null, gib: Math.round(gib * 10) / 10 });
        console.log(`  ok    ${id}  ${out.at(-1).gib} GB`);
    } catch (e) {
        console.log(`  drop  ${id}: ${(e.verdict?.title ?? e.message).slice(0, 160)}`);
    }
}
fs.writeFileSync(OUT, JSON.stringify(out, null, 1) + '\n');
console.log(`\n${out.length} of ${SEEDS.length} written to ${path.relative(process.cwd(), OUT)}`);
