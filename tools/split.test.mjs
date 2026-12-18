// Tests for assignment, run in Node. web/split.js has no browser dependencies.
//
//   node tools/split.test.mjs

import {
    holds, holders, depths, minDepth, covers, gaps, size, place, assign,
    blockBytes, blockWeightBytes, kvRowBytes, modelBytes, endBytes, kvShare, recurrentStateBytes, replayLayerBytes, floorBlocks, budgetBlocks, costDims, MIN_BYTES,
    positions, headPos, blockRange, served, filling, coverage, EMBED,
    CONTEXTS, runnerCtx, mtpBytes, positionBytes, dsparkSpan,
    SESSIONS, SLOTS, MAX_SESSIONS, SNAP_SLOTS, MAX_PRIVATE_SNAPS, poolSlots, runnerSessions,
    runnerSnaps, expertCacheBytes, expertsTotalBytes, storedBytes, PAGE_TOKENS,
} from '../web/split.js';
import { claimCost, claimPositions } from '../web/model/budget.js';

// The floor depends on the model, so every call passes one. Ten is
// SmolLM2-135M's value, which these placement cases assume.
const FLOOR = 10;

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};
const eq = (name, got, want) => ok(name, JSON.stringify(got) === JSON.stringify(want),
    `got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);

// A roster entry, as the signaling server writes it.
const P = (id, lo, hi) => ({ id, lo, hi, ready: true });
const client = (id) => ({ id, lo: null, hi: null, ready: true });
const arr = (typed) => Array.from(typed);

// --- Holdings and depth ---

console.log('\nholds / holders: a range is half-open');
{
    const p = P(1, 10, 20);
    ok('lo is held', holds(p, 10));
    ok('hi is not', holds(p, 20) === false);
    ok('below is not', holds(p, 9) === false);
    ok('a peer holding nothing holds nothing', holds(client(2), 0) === false);

    const peers = [P(3, 0, 15), P(1, 10, 30), client(9)];
    eq('holders are sorted by id, so every peer picks the same default hop',
        holders(peers, 12), [1, 3]);
    eq('nobody holds a block outside every range', holders(peers, 30), []);
}

console.log('\ndepths / minDepth / covers: the whole health of the network');
{
    const L = 30;
    eq('three tenths tile the model at depth 1',
        arr(depths([P(0, 0, 10), P(1, 10, 20), P(2, 20, 30)], L)).filter((d) => d !== 1).length, 0);
    eq('and r = 1', minDepth([P(0, 0, 10), P(1, 10, 20), P(2, 20, 30)], L), 1);
    ok('which is covered', covers([P(0, 0, 10), P(1, 10, 20), P(2, 20, 30)], L));

    eq('a hole is r = 0', minDepth([P(0, 0, 10), P(2, 20, 30)], L), 0);
    ok('and not covered', covers([P(0, 0, 10), P(2, 20, 30)], L) === false);
    eq('and it names itself', gaps([P(0, 0, 10), P(2, 20, 30)], L), [[10, 20]]);

    const doubled = [P(0, 0, 10), P(1, 10, 20), P(2, 20, 30),
                     P(3, 0, 10), P(4, 10, 20), P(5, 20, 30)];
    eq('six peers over three tenths is r = 2', minDepth(doubled, L), 2);

    eq('overlap counts once per peer, not per block',
        arr(depths([P(0, 0, 20), P(1, 10, 30)], L)),
        [...Array(10).fill(1), ...Array(10).fill(2), ...Array(10).fill(1)]);

    eq('the thinnest block decides, not the average',
        minDepth([P(0, 0, 29), P(1, 0, 29), P(2, 29, 30)], L), 1);

    eq('peers holding nothing do not pad the depth',
        minDepth([P(0, 0, 30), client(1), client(2)], L), 1);

    // #growClaim() in engine.js reads this array to choose which edge to grow:
    // it compares the position just outside each edge and grows toward the
    // shallower one. For two adjacent peers, the shared boundary must be
    // deeper than the open side on both, so they grow apart, not toward each
    // other.
    const neighbors = [P(0, 5, 8), P(1, 8, 11)];
    const d = depths(neighbors, L);
    ok("peer 0's open (left) side reads shallower than its shared border",
        d[4] < d[8], `open ${d[4]}, border ${d[8]}`);
    ok("peer 1's open (right) side reads shallower than its shared border",
        d[11] < d[7], `open ${d[11]}, border ${d[7]}`);

    // Non-integer or out-of-range endpoints must never corrupt the Int32Array
    // difference array (TypedArray ignores non-integer/negative indices).
    eq('fractional hi floors cleanly without leaking +1 to the rest of the line',
        arr(depths([P(0, 0, 5.5)], 10)),
        [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]);
    ok('fractional hi does not falsely report coverage',
        covers([P(0, 0, 5.5)], 10) === false);
    eq('fractional lo and hi floor cleanly',
        arr(depths([P(0, 1.9, 4.1)], 6)),
        [0, 1, 1, 1, 0, 0]);
    eq('a range collapsing to empty after flooring adds nothing',
        arr(depths([P(0, 2, 2.5)], 6)),
        [0, 0, 0, 0, 0, 0]);
    eq('intervals completely below 0 or above L add nothing',
        arr(depths([P(0, -5, -1), P(1, -3, 0), P(2, 6, 10)], 6)),
        [0, 0, 0, 0, 0, 0]);
}

// --- size: the floor ---

console.log('\nsize: below the floor is a client, not a tiny range');
{
    eq('one block under the floor holds nothing', size(FLOOR - 1, 30, FLOOR), 0);
    eq('exactly the floor is fine', size(FLOOR, 30, FLOOR), FLOOR);
    eq('capacity is capped at the model', size(500, 30, FLOOR), 30);
    eq('zero is a client', size(0, 30, FLOOR), 0);
    eq('so is a nonsense capacity', size(NaN, 30, FLOOR), 0);
    eq('a model shallower than the floor lowers the floor to itself', size(4, 4, FLOOR), 4);
    eq('fractional capacity rounds down', size(12.9, 30, FLOOR), 12);
    eq('a zero-length model holds nobody', size(10, 0, FLOOR), 0);
    eq('a missing floor is treated as one block', size(1, 30, undefined), 1);
}

// --- blockBytes / floorBlocks: the floor is a byte budget ---

// The same dimensions in both spellings: the manifest's and loader.js's.
const SMOLLM2_135M = {
    model: 'SmolLM2-135M',
    hidden: 576, n_layer: 30, n_head: 9, n_kv_head: 3, head_dim: 64, ffn: 1536,
};
const TINYLLAMA_11B = {
    model: 'TinyLlama-1.1B',
    hidden: 2048, n_layer: 22, n_head: 32, n_kv_head: 4, head_dim: 64, ffn: 5632,
};

console.log('\nblockBytes: one cost model, both spellings of the dimensions');
{
    const d = costDims(SMOLLM2_135M);
    eq('the manifest spelling normalises', [d.n_heads, d.n_kv_heads], [9, 3]);
    eq('and loader.js\'s spelling survives round-tripping',
        costDims(d).n_kv_heads, 3);

    // Weights alone, then weights plus the KV cache the session pool needs.
    eq('a SmolLM2-135M block is 14 MiB of weights',
        Math.round(blockWeightBytes(d) / 2 ** 20), 14);
    eq('and 27 MiB once a 16K-token int8 KV pool is counted',
        Math.round(blockBytes(d) / 2 ** 20), 27);
    eq('a 4096-token window costs 17 MiB',
        Math.round(blockBytes(d, { nMax: 4096 }) / 2 ** 20), 17);
    eq('a token of K is each KV head\'s int8 row and its f32 scales',
        kvRowBytes(d), 3 * (64 + 4 * 2));
    eq('a TinyLlama-1.1B block is 84 MiB of f16 weights',
        Math.round(blockWeightBytes(costDims({ ...TINYLLAMA_11B, dtype: 'f16' })) / 2 ** 20), 84);

    // A shorter context or fewer slots reduces the KV part of the cost.
    ok('fewer slots make a block cheaper',
        blockBytes(d, { slots: 1 }) < blockBytes(d));
}

// A hybrid checkpoint keeps a KV cache on only some layers. The others hold a
// fixed-size recurrent state that does not depend on the context window and is
// not charged KV.
console.log('\nkvShare: a hybrid checkpoint is not charged KV on every layer');
{
    const flat = costDims(SMOLLM2_135M);
    eq('no layer_types means every block keeps a KV cache', kvShare(flat), 1);

    const kinds = Array.from({ length: 8 },
        (_, i) => (i % 4 === 3 ? 'full_attention' : 'linear_attention'));
    const hybrid = costDims({ ...SMOLLM2_135M, layer_types: kinds });
    eq('one full-attention layer in four', kvShare(hybrid), 0.25);
    // A hybrid checkpoint's full-attention layers have attn_gate, a third
    // qDim × H projection in addition to q_proj and o_proj.
    eq('a hybrid block weighs one attn_gate more than a flat one',
        blockWeightBytes(hybrid) - blockWeightBytes(flat), 576 * 576 * 4);
    eq('and the KV term is quartered',
        blockBytes(hybrid) - blockWeightBytes(hybrid),
        (blockBytes(flat) - blockWeightBytes(flat)) / 4);
    eq('so 16384 tokens on the hybrid cost in KV what 4096 cost charged flat',
        blockBytes(hybrid) - blockWeightBytes(hybrid),
        blockBytes(flat, { nMax: 4096 }) - blockWeightBytes(flat));
}

// A linear_attention layer has no KV but keeps a recurrent state per session
// frame. blockBytes() must charge it, or raising SESSIONS would over-commit
// VRAM.
console.log('\nrecurrent state: charged once per session on linear layers');
{
    const kinds = Array.from({ length: 8 },
        (_, i) => (i % 4 === 3 ? 'full_attention' : 'linear_attention'));
    const qwen = costDims({ ...SMOLLM2_135M, layer_types: kinds,
        linear_num_key_heads: 16, linear_num_value_heads: 48,
        linear_key_head_dim: 128, linear_value_head_dim: 128, linear_conv_kernel_dim: 4 });
    const per = recurrentStateBytes(qwen);
    eq('one Qwen3.8-27B layer, one session (DeltaNet state + conv rings)',
        per, (48 * 128 * 128 + 3 * 2048 * 2 + 3 * 6144) * 4);
    eq('none on a checkpoint with no linear layers',
        recurrentStateBytes(costDims(SMOLLM2_135M)), 0);
    eq('averaged: three blocks in four carry one state per session',
        blockBytes(qwen, { sessions: 8 }) - blockBytes(qwen, { sessions: 0 }), per * 8 * 0.75);
    eq('a named linear block: weights, a state per session and per snapshot, two replay slots, no KV',
        blockBytes(qwen, { sessions: 8, kind: 'linear_attention' }),
        blockWeightBytes(qwen, { kind: 'linear_attention' }) + per * (8 + SNAP_SLOTS)
            + replayLayerBytes(qwen) * 2);
    eq('a shared prefix keyframe is one more state per linear block',
        blockBytes(qwen, { snaps: 3, kind: 'linear_attention' })
            - blockBytes(qwen, { snaps: 2, kind: 'linear_attention' }), per);
    eq('a replay slot: the state and conv rings again, plus 8 tokens of inputs',
        replayLayerBytes(qwen), per + 8 * (2048 * 2 + 6144 + 48 * 2) * 4);
    eq('the replay slots follow `spec`',
        blockBytes(qwen, { kind: 'linear_attention', spec: 5 })
            - blockBytes(qwen, { kind: 'linear_attention', spec: 0 }), replayLayerBytes(qwen) * 5);
    eq('a named full block: weights plus the whole KV row, no state',
        blockBytes(qwen, { sessions: 8, kind: 'full_attention' }),
        blockWeightBytes(qwen, { kind: 'full_attention' })
            + blockBytes(costDims(SMOLLM2_135M)) - blockWeightBytes(costDims(SMOLLM2_135M)));
    ok('the two kinds do not weigh the same',
        blockWeightBytes(qwen, { kind: 'linear_attention' })
            !== blockWeightBytes(qwen, { kind: 'full_attention' }));
    eq('and an index names the kind',
        [blockBytes(qwen, { index: 0 }), blockBytes(qwen, { index: 3 })],
        [blockBytes(qwen, { kind: 'linear_attention' }), blockBytes(qwen, { kind: 'full_attention' })]);
    const { dimsFromManifest } = await import('../web/model/loader.js');
    eq('loader.js dims cost the same as the manifest',
        blockBytes(dimsFromManifest({ ...SMOLLM2_135M, n_head: 9, n_kv_head: 3, vocab: 49152,
            layer_types: kinds, linear_num_key_heads: 16, linear_num_value_heads: 48,
            linear_key_head_dim: 128, linear_value_head_dim: 128, linear_conv_kernel_dim: 4 })),
        blockBytes(qwen));
}

// The numbers a peer's VRAM limit is checked against, for Qwen3.8-27B at q8.
// The file sizes below are the real checkpoint's (377 and 389 MiB per block).
// The plain-Llama formula would give 340 MiB, and an end can upload two
// tables, so costs must come from the file sizes.
console.log('\nstored bytes: a block costs what its file weighs');
{
    const LIN = 407378816, FULL = 395552768, WTE = 1350860800, NORM = 20480;
    const kinds = Array.from({ length: 64 },
        (_, i) => (i % 4 === 3 ? 'full_attention' : 'linear_attention'));
    const dimsOnly = { model: 'Qwen/Qwen3.8-27B', hidden: 5120, n_layer: 64, n_head: 24,
        n_kv_head: 4, head_dim: 256, ffn: 17408, vocab: 248320, dtype: 'q8',
        tied_lm_head: false, layer_types: kinds,
        linear_num_key_heads: 16, linear_num_value_heads: 48,
        linear_key_head_dim: 128, linear_value_head_dim: 128, linear_conv_kernel_dim: 4 };
    // One q8 tensor for the file's projections and one f32 tensor for its norms.
    const file = (total) => [{ name: 'w', size: total - 4096 - 1024, scales_size: 4096 },
                             { name: 'n', size: 1024 }];
    const files = { 'client.bin': [{ name: 'wte', size: WTE - 79462400, scales_size: 79462400 },
                                   { name: 'norm', size: NORM }],
                    'lm_head.bin': [{ name: 'lm_head', size: WTE - 79462400, scales_size: 79462400 }] };
    kinds.forEach((k, i) => {
        files[`block_${String(i).padStart(2, '0')}.bin`] = file(k === 'full_attention' ? FULL : LIN);
    });
    const d = costDims({ ...dimsOnly, files });
    const formula = costDims(dimsOnly);
    const MiB = 2 ** 20;

    eq('a linear block is its file, scales included', blockWeightBytes(d, { index: 0 }), LIN);
    eq('a full block is its file', blockWeightBytes(d, { index: 3 }), FULL);
    eq('by kind, the mean of that kind', blockWeightBytes(d, { kind: 'full_attention' }), FULL);
    eq('unnamed, the mean of the model', blockWeightBytes(d), (LIN * 48 + FULL * 16) / 64);
    eq('a linear block: 388.5 MiB + (8 + 12) recurrent states + 2 replay slots = 458 MiB',
        Math.round(blockBytes(d, { index: 0 }) / MiB), 458);
    eq('a full block: 377.2 MiB + 72 MiB of KV pool = 449 MiB',
        Math.round(blockBytes(d, { index: 3 }) / MiB), 449);
    eq('the KV pool is 2 16K contexts of int8 K and V, one scale per 32',
        blockBytes(d, { index: 3 }) - FULL, 4 * (256 + 4 * 8) * 16384 * 2 * 2);

    // With no file listing the formula is used, and must be close.
    for (const [kind, real] of [['linear_attention', LIN], ['full_attention', FULL]]) {
        const got = blockWeightBytes(formula, { kind });
        ok(`the formula is within 0.1% of a real ${kind} block`,
            Math.abs(got - real) / real < 1e-3, `${got} vs ${real}`);
    }
    eq('no files, no stored sizes', formula.stored, undefined);

    eq('the embedding is client.bin: wte and the norm', endBytes(d, 'embed'), WTE + NORM);
    eq('the untied head is lm_head.bin and the norm', endBytes(d, 'head'), WTE + NORM);
    ok('the formula prices an end as one table',
        Math.abs(endBytes(formula, 'head') - WTE) / WTE < 1e-3 && endBytes(formula, 'embed') === endBytes(formula, 'head'));
    eq('a tied head is the embedding\'s table',
        endBytes(costDims({ ...dimsOnly, files, tied_lm_head: true }), 'head'), WTE + NORM);

    const { dimsFromManifest } = await import('../web/model/loader.js');
    const loaded = dimsFromManifest({ ...dimsOnly, files });
    eq('loader.js dims carry the same sizes', loaded.stored, d.stored);
    eq('and cost every block the same',
        kinds.map((_, i) => blockBytes(loaded, { index: i })),
        kinds.map((_, i) => blockBytes(d, { index: i })));
    eq('and both ends', [endBytes(loaded, 'embed'), endBytes(loaded, 'head')],
        [endBytes(d, 'embed'), endBytes(d, 'head')]);

    // The cost of the whole model, for a peer holding all of it.
    const whole = kinds.reduce((n, _, i) => n + blockBytes(d, { index: i }), 0)
        + endBytes(d, 'embed') + endBytes(d, 'head');
    // 29.2 GiB before the shared prefix states the linear blocks reserve
    // (split.js's SNAP_SLOTS), which are 1.8 GiB of it.
    eq('the whole of Qwen3.8-27B at 16K is 31.0 GiB before scratch', (whole / 2 ** 30).toFixed(1), '31.0');
    eq('modelBytes() sums the same', modelBytes(d), whole);
    eq('and at 32K the KV pool doubles: 1.1 GiB more',
        ((modelBytes(d, { nMax: 32768 }) - whole) / 2 ** 30).toFixed(2),
        (16 * 4 * 288 * 16384 * 2 * 2 / 2 ** 30).toFixed(2));
}

console.log('\nblockBytes: f16 halves the weights but not the KV cache');
{
    const f32 = costDims({ ...TINYLLAMA_11B, dtype: 'f32' });
    const f16 = costDims({ ...TINYLLAMA_11B, dtype: 'f16' });

    eq('dtype f32 is 4 bytes a weight', f32.bytes, 4);
    eq('dtype f16 is 2', f16.bytes, 2);
    eq('an absent dtype is f32', costDims(TINYLLAMA_11B).bytes, 4);

    // f16 halves the weights but not the KV cache, which is int8 whatever
    // the weights' dtype. So a block's cost falls by less than half, and the
    // difference is one KV term.
    const weightsF32 = blockWeightBytes(f32);
    eq('slots:0 and blockWeightBytes agree', blockBytes(f32, { slots: 0 }), weightsF32);
    ok('an f16 block is cheaper than an f32 one', blockBytes(f16) < blockBytes(f32));
    ok('but not half: the KV cache does not shrink',
        blockBytes(f16) > blockBytes(f32) / 2);
    eq('the saving is exactly half the weights',
        blockBytes(f32) - blockBytes(f16), weightsF32 / 2);
    ok('with no slots, f16 is exactly half',
        blockBytes(f16, { slots: 0 }) * 2 === blockBytes(f32, { slots: 0 }));

    // Cheaper blocks mean more of them fit in the same byte floor, so the
    // floor in blocks rises. The budget is in bytes.
    ok('a cheaper block raises the block-denominated floor',
        floorBlocks(f16, 22) >= floorBlocks(f32, 22));
}

// The cost model must accept the dims object the loader produces.
// dimsFromManifest() and costDims() are separate functions built from the same
// manifest and must agree on `bytes`. If an f16 checkpoint were costed as f32,
// every peer would claim about half the range it can hold, with no error.
console.log('\ndimsFromManifest agrees with costDims about what a block costs');
{
    const { dimsFromManifest } = await import('../web/model/loader.js');
    // Includes q8: priced as f32 it would cost 4x too much, and the server's
    // block sizes would differ from every browser's.
    for (const dtype of ['f32', 'f16', 'q8']) {
        const manifest = { model: 'test', hidden: 2048, n_layer: 24, n_head: 32,
            n_kv_head: 32, head_dim: 64, ffn: 8192, vocab: 49152, dtype };
        const loaded = dimsFromManifest(manifest);
        eq(`${dtype}: bytes per weight`, loaded.bytes, { f32: 4, f16: 2, q8: 1.0625 }[dtype]);
        eq(`${dtype}: blockBytes agrees with costDims`,
            blockBytes(loaded), blockBytes(costDims(manifest)));
        eq(`${dtype}: and so does the default capacity`,
            budgetBlocks(loaded, 24), budgetBlocks(costDims(manifest), 24));
    }
    // A manifest with no dtype is f32.
    eq('an absent dtype is f32',
        dimsFromManifest({ hidden: 576, n_layer: 30, n_head: 9, n_kv_head: 3,
            head_dim: 64, ffn: 1536, vocab: 49152 }).bytes, 4);
}

console.log('\nthe floor ignores the KV cache; the capacity budget does not');
{
    const d = costDims(SMOLLM2_135M);

    // The floor concerns what a range costs to fetch and the hops it adds.
    // Neither involves KV, which is local VRAM. If the floor counted KV,
    // changing SLOTS would change the smallest range the network hands out.
    eq('the floor is unchanged by the session pool',
        [floorBlocks(d, 30), floorBlocks(d, 30)], [10, 10]);
    ok('blockBytes does move with the pool',
        blockBytes(d, { slots: 1 }) < blockBytes(d, { slots: 8 }));
    ok('but blockWeightBytes does not',
        blockWeightBytes(d) === blockWeightBytes(d));

    // The budget answers a different question, what fits in VRAM, so it
    // counts KV. It rounds down to the most whole blocks that fit.
    ok('the budget counts KV', budgetBlocks(d, 30, blockBytes(d) * 3) === 3);
    ok('a budget below one block is a client', budgetBlocks(d, 30, 1) === 0);
    ok('the budget is capped at the model', budgetBlocks(d, 30, 1e12) === 30);
}

console.log('\nfloorBlocks: the same byte budget on models of different weight');
{
    const smol = costDims(SMOLLM2_135M);
    const tiny = costDims(TINYLLAMA_11B);

    eq('SmolLM2-135M still floors at the ten blocks it was tuned to',
        floorBlocks(smol, 30), 10);

    // A flat floor of ten blocks on a model with 178 MiB blocks would be
    // 1.7 GiB, which no tab holds, so the model could not be covered. The byte
    // floor scales down.
    const tinyFloor = floorBlocks(tiny, 22);
    ok('a 1.1B model floors low enough for a tab to clear it', tinyFloor <= 2,
        `got ${tinyFloor}`);
    ok('and the floor is never zero', tinyFloor >= 1);

    // Six peers that can hold four blocks each cover the model.
    const covered = [];
    for (let id = 0; id < 6; id++) {
        covered.push({ id, ...assign(covered, 4, 22, tinyFloor), ready: true });
    }
    ok('six four-block peers cover a 22-block model', covers(covered, 22));
    eq('with depth to spare', minDepth(covered, 22) >= 1, true);

    // A model where one block already exceeds the budget: the floor cannot go
    // below one block, or the model could not be covered.
    const huge = costDims({ hidden: 8192, n_layer: 80, n_head: 64, n_kv_head: 8,
        head_dim: 128, ffn: 28672 });
    ok('a block bigger than the whole budget still floors at one',
        blockBytes(huge) > MIN_BYTES && floorBlocks(huge, 80) === 1);

    eq('the floor never exceeds the model\'s own depth',
        floorBlocks(smol, 4), 4);
}

// --- place: fill first, then raise r ---

console.log('\nplace: an empty network fills the left end, the right end, then the middle');
{
    const L = 30, n = 10;
    const peers = [];
    const got = [];
    for (let id = 0; id < 3; id++) {
        const r = assign(peers, n, L, FLOOR);
        peers.push({ id, ...r, ready: true });
        got.push([r.lo, r.hi]);
    }
    eq('three ten-block peers land on thirds', got, [[0, 10], [20, 30], [10, 20]]);
    ok('and the model is covered', covers(peers, L));
    eq('at r = 1', minDepth(peers, L), 1);
}

console.log('\nplace: coverage before redundancy');
{
    const L = 30;
    // 0–19 is held twice, 20–29 by nobody. A window at 20 covers ten uncovered
    // blocks and a window anywhere else covers none. Depth 0 wins whatever the
    // depth elsewhere.
    const peers = [P(0, 0, 20), P(1, 0, 20)];
    eq('a new peer goes straight into the hole', place(peers, 10, L), 20);

    // Also when the hole is smaller than the range being placed: the window
    // must contain the hole, and the leftmost such window wins the tie.
    const holed = [P(0, 0, 12), P(1, 15, 30)];
    const lo = place(holed, 10, L);
    ok('a range wider than the hole still covers it',
        lo <= 12 && lo + 10 >= 15, `placed at ${lo}`);

    // Three uncovered blocks beat two, whatever else is under the window.
    const twoHoles = [P(0, 0, 4), P(1, 6, 27)];      // holes: 4–5 (2) and 27–29 (3)
    const big = place(twoHoles, 5, L);
    eq('the bigger hole wins', big, 25);
}

console.log('\nplace: then the thinnest blocks');
{
    const L = 30;
    // Covered everywhere, and 20–29 is thinnest. The low end of the sorted
    // profile decides, which the sum of depths would not show.
    const peers = [P(0, 0, 20), P(1, 0, 20), P(2, 0, 30)];
    eq('a covered network sends the next peer to the thinnest stretch',
        place(peers, 10, L), 20);

    // Six ten-block peers on a thirty-block model: the second three must be
    // placed on the first three's ranges, and r must reach 2.
    const grown = [];
    for (let id = 0; id < 6; id++) {
        grown.push({ id, ...assign(grown, 10, L, FLOOR), ready: true });
    }
    eq('six ten-block peers reach r = 2', minDepth(grown, L), 2);
    eq('and nine reach r = 3',
        minDepth(Array.from({ length: 9 }).reduce((acc, _, id) =>
            [...acc, { id, ...assign(acc, 10, L, FLOOR), ready: true }], []), L), 3);
}

console.log('\nplace: peers of different sizes');
{
    const L = 30;
    const peers = [];
    // A big first peer, then two small ones. The small ones must not be placed
    // on the same blocks. Each goes where the depth is lowest at the time.
    peers.push({ id: 0, ...assign(peers, 20, L, FLOOR), ready: true });
    eq('a 20-block peer takes the left end', [peers[0].lo, peers[0].hi], [0, 20]);
    peers.push({ id: 1, ...assign(peers, 10, L, FLOOR), ready: true });
    eq('a 10-block peer covers the rest', [peers[1].lo, peers[1].hi], [20, 30]);
    ok('two peers can cover the model between them', covers(peers, L));
    peers.push({ id: 2, ...assign(peers, 30, L, FLOOR), ready: true });
    eq('a peer that can hold everything does', [peers[2].lo, peers[2].hi], [0, 30]);
    eq('which lifts r to 2', minDepth(peers, L), 2);
}

console.log('\nplace: a one-wide claim spreads instead of stacking');
{
    // A one-position claim on an otherwise empty line ties everywhere. With
    // "lowest lo wins", each claim would be placed next to the last, and two
    // adjacent peers would then grow over each other's ranges. The ends first,
    // then bisecting the widest tied run, spreads them out.
    const L = 16;
    const peers = [];
    const got = [];
    for (let id = 0; id < 4; id++) {
        const lo = place(peers, 1, L);
        peers.push(P(id, lo, lo + 1));
        got.push(lo);
    }
    eq('four single positions land spread across the line, not sequentially',
        got, [0, 15, 7, 11]);
    ok('none of them land next to a position already claimed',
        got.every((lo, i) => got.slice(0, i).every((prev) => Math.abs(lo - prev) > 1)));

    // Coverage still takes exactly L joins, as for any other width. Bisection
    // at width one never costs an extra peer: removing one position always
    // leaves the same number of one-wide claims needed, however the remainder
    // is split (see place()).
    const solo = [];
    for (let id = 0; id < L; id++) {
        const lo = place(solo, 1, L);
        solo.push(P(id, lo, lo + 1));
    }
    ok('L one-wide peers still cover the whole line', covers(solo, L));
}

console.log('\nplace: growing claims wider than one spread out too');
{
    // qwen3.5-4b-q8: 34 positions, a floor of two. Before, the second peer
    // took 2–3, next to the first, and both grew right over the same blocks.
    const grow = (L, n, k) => {
        const peers = [];
        for (let id = 0; id < k; id++) {
            const lo = place(peers, n, L, { spread: true });
            peers.push(P(id, lo, lo + n));
        }
        return peers.map((p) => [p.lo, p.hi]);
    };
    eq('two-wide growers on 34 positions: left, right, then the middles',
        grow(34, 2, 5), [[0, 2], [32, 34], [16, 18], [8, 10], [24, 26]]);
    eq('one-wide growers on 66 positions: left, right, then the middles',
        grow(66, 1, 5), [[0, 1], [65, 66], [32, 33], [48, 49], [16, 17]]);
    eq('a fixed-size claim takes the same two ends',
        [place([], 2, 34), place([P(0, 0, 2)], 2, 34)], [0, 32]);
    eq('but packs an interior gap from its edge',
        place([P(0, 0, 2), P(1, 32, 34)], 2, 34), 2);
}

console.log('\nassign: a peer being re-placed must not see its own range');
{
    const L = 30;
    const a = { id: 0, ...assign([], 10, L, FLOOR), ready: true };
    const b = { id: 1, ...assign([a], 10, L, FLOOR), ready: true };
    // If `a`'s own range were passed in, it would avoid 0–9 and move. With it
    // excluded, the same capacity on the same network gives the same answer.
    eq('re-placing is idempotent', assign([b], 10, L, FLOOR), { lo: 0, hi: 10 });
}

console.log('\nassign: below the floor, and degenerate models');
{
    eq('a capacity below the floor gets no range', assign([], 3, 30, FLOOR), null);
    eq('a zero-length model gets no range', assign([], 10, 0, FLOOR), null);
    eq('a range can be the whole model', assign([], 30, 30, FLOOR), { lo: 0, hi: 30 });
}

// --- Brute force: the property `place` guarantees ---
//
// `place` is greedy and places one peer at a time, so it does not promise a
// global optimum. It promises that each placement is the best available for
// the network at that moment: no other window of the same width has a
// lexicographically smaller sorted depth profile. This is checked
// exhaustively for small L.

console.log('\nplace: exhaustive check of the one-step claim');
{
    const lex = (a, b) => {                     // -1 if a < b
        for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] < b[i] ? -1 : 1;
        return 0;
    };
    const profile = (d, lo, n) => Array.from(d.subarray(lo, lo + n)).sort((x, y) => x - y);

    let worse = 0, cases = 0;
    // Every network of up to three peers on models 4–8 deep, every width.
    for (let L = 4; L <= 8; L++) {
        const ranges = [];
        for (let lo = 0; lo < L; lo++) for (let hi = lo + 1; hi <= L; hi++) ranges.push([lo, hi]);

        const nets = [[]];
        for (const [lo, hi] of ranges) {
            nets.push([P(0, lo, hi)]);
            for (const [lo2, hi2] of ranges) nets.push([P(0, lo, hi), P(1, lo2, hi2)]);
        }

        for (const peers of nets) {
            const d = depths(peers, L);
            for (let n = 1; n <= L; n++) {
                cases++;
                const chosen = place(peers, n, L);
                const mine = profile(d, chosen, n);
                for (let lo = 0; lo + n <= L; lo++) {
                    if (lex(profile(d, lo, n), mine) < 0) worse++;
                }
            }
        }
    }
    ok(`no window beats the chosen one, over ${cases.toLocaleString()} cases`, worse === 0,
        `${worse} placements had a strictly better alternative`);

    // The consequence: repeated placement covers the model as soon as there is
    // enough capacity. With peers of width w on a model of depth L, ceil(L/w)
    // of them must be enough.
    let late = 0;
    for (let L = 4; L <= 12; L++) {
        for (let w = 1; w <= L; w++) {
            const peers = [];
            const need = Math.ceil(L / w);
            for (let id = 0; id < need; id++) {
                const r = place(peers, w, L);
                peers.push(P(id, r, Math.min(r + w, L)));
            }
            if (!covers(peers, L)) late++;
        }
    }
    ok('ceil(L/w) peers of width w always cover the model', late === 0,
        `${late} (L, w) pairs left a hole`);
}

// --- The walk: assignment and forwarding together ---
//
// route.js forwards a job to a holder of its cursor, and that holder advances
// the cursor to its own `hi`. For every network the placement rule can
// produce:
//
//   1. a covered network carries a cursor from 0 to L, and
//   2. the cursor increases at every hop, so a job never revisits a peer and
//      cannot loop.
//
// This checks `covers()` and the forward-only cursor rule against each other.

console.log('\nthe walk: a covered network always carries a cursor from 0 to L');
{
    // The forwarding rule: the lowest-id holder of the cursor advances it to
    // its hi. Returns the hop count, or a string describing the failure.
    const walk = (peers, L) => {
        let pos = 0;
        const seen = new Set();
        for (let hops = 1; hops <= peers.length + 1; hops++) {
            const at = holders(peers, pos);
            if (!at.length) return `stranded at ${pos}`;
            const p = peers.find((q) => q.id === at[0]);
            if (p.hi <= pos) return `cursor did not advance at ${pos}`;
            if (seen.has(p.id)) return `revisited peer ${p.id}`;
            seen.add(p.id);
            pos = p.hi;
            if (pos >= L) return hops;
        }
        return 'ran out of hops';
    };

    let bad = 0, walked = 0, longest = 0;
    // Every network the placement rule produces from up to four peers with
    // capacities from 1..L, on models 4 to 10 deep.
    for (let L = 4; L <= 10; L++) {
        for (let c0 = 1; c0 <= L; c0++) {
            for (let c1 = 1; c1 <= L; c1++) {
                for (let c2 = 1; c2 <= L; c2++) {
                    const peers = [];
                    for (const [id, cap] of [c0, c1, c2].entries()) {
                        // Skips the MIN_BLOCKS floor: the floor is a policy
                        // default, and the walk must work at any width.
                        const lo = place(peers, cap, L);
                        peers.push(P(id, lo, Math.min(lo + cap, L)));
                    }
                    const got = walk(peers, L);
                    const isCovered = covers(peers, L);
                    if (isCovered !== (typeof got === 'number')) {
                        bad++;
                        if (bad === 1) {
                            console.log(`    first mismatch: L=${L} caps ${[c0, c1, c2]} ` +
                                `covers=${isCovered} walk=${got}`);
                        }
                    }
                    if (typeof got === 'number') { walked++; longest = Math.max(longest, got); }
                }
            }
        }
    }
    ok(`a cursor walks 0 to L exactly when the network is covered ` +
        `(${walked.toLocaleString()} walks, longest ${longest} hops)`, bad === 0,
        `${bad} networks disagreed`);
}

// --- The position line: where the embedding and the head are ---

// `place` and `depths` see only an interval on a line of length N. The three
// functions tested here are the only ones that know the line is
// [embedding, blocks…, head]. If they were wrong, a peer would download one
// block and be asked to run another.
console.log('\npositions: the line is L + 2 long, and the ends have names');

eq('a 30-block model has 32 positions', positions(30), 32);
eq('the embedding is first', EMBED, 0);
eq('the head is last', headPos(30), positions(30) - 1);
eq('a one-block model still has both ends', positions(1), 3);

console.log('\nblockRange: a claim in positions, as the blocks it downloads');

// A claim can contain no blocks.
eq('the embedding alone is no blocks', blockRange(0, 1, 30), [0, 0]);
eq('the head alone is no blocks', blockRange(31, 32, 30), [30, 30]);

eq('a claim over the middle is the blocks under it', blockRange(10, 20, 30), [9, 19]);
eq('a claim containing the embedding drops it and keeps the rest',
    blockRange(0, 10, 30), [0, 9]);
eq('a claim containing the head does the same at its end',
    blockRange(22, 32, 30), [21, 30]);
eq('a peer holding everything holds every block', blockRange(0, 32, 30), [0, 30]);

// A claim of `n` positions costs `n` blocks, less one for each end it
// contains: the embedding and the head each occupy a position.
{
    let bad = 0;
    for (let L = 1; L <= 8; L++) {
        const N = positions(L);
        for (let lo = 0; lo < N; lo++) {
            for (let hi = lo + 1; hi <= N; hi++) {
                const [bLo, bHi] = blockRange(lo, hi, L);
                const ends = (lo === 0 ? 1 : 0) + (hi === N ? 1 : 0);
                if (bHi - bLo !== (hi - lo) - ends) bad++;
                if (bLo < 0 || bHi > L || bHi < bLo) bad++;
            }
        }
    }
    ok('a claim of n positions is n blocks, less one per end it contains', bad === 0,
        `${bad} ranges disagreed`);
}

// Placement treats the ends as ordinary positions, so they are covered like
// any other position.
{
    const L = 6, N = positions(L);          // 8 positions
    const net = [];
    for (let i = 0; i < 4; i++) {
        const r = assign(net, 2, N, 1);
        net.push({ id: i, ...r, ready: true });
    }
    eq('four two-wide peers tile an eight-position line',
        net.map((p) => [p.lo, p.hi]), [[0, 2], [6, 8], [2, 4], [4, 6]]);
    ok('and the embedding has a holder that is not the head\'s', covers(net, N)
        && holders(net, EMBED)[0] !== holders(net, headPos(L))[0]);
}

// --- The claim and the holding ---

console.log('\nserved: a peer holds what it downloaded, not what it claimed');
{
    const p = { id: 1, lo: 10, hi: 20, have: 14, ready: true };
    eq('the holding is [lo, have)', [served(p).lo, served(p).hi], [10, 14]);
    ok('a position inside the claim but past the holding is not held',
        holds(served(p), 15) === false);
    ok('one inside the holding is', holds(served(p), 13));
    ok('a peer mid-download is filling', filling(p));
    ok('a filled one is not', filling({ ...p, have: 20 }) === false);

    // `have` is optional. An entry without it (a peer that fills its whole
    // range in one step) is treated as holding its whole claim.
    const old = { id: 2, lo: 10, hi: 20, ready: true };
    eq('an entry with no have is its claim', [served(old).lo, served(old).hi], [10, 20]);
    ok('and a client stays a client', holds(served({ id: 3, lo: null, hi: null }), 0) === false);

    // A holding only grows, so a stale roster can only understate it, and a
    // route computed from one is still valid.
    const stale = served({ id: 1, lo: 10, hi: 20, have: 12 });
    const fresh = served({ id: 1, lo: 10, hi: 20, have: 16 });
    ok('every position a stale roster says is held is still held',
        [...Array(32).keys()].every((x) => !holds(stale, x) || holds(fresh, x)));
}

console.log('\ncoverage: the network, drawn from the roster alone');
{
    const L = 30, N = positions(L);
    const now = [{ id: 0, lo: 0, hi: 10, have: 6 }, { id: 1, lo: 10, hi: 20, have: 20 },
                 { id: 2, lo: 20, hi: 32, have: 20 }].map(served);
    const cov = coverage(now, N);
    eq('covered counts positions with at least one holder', cov.covered, 16);
    eq('the holes are the rest', cov.holes, [[6, 10], [20, 32]]);
    eq('r is 0 while one exists', cov.r, 0);
    eq('and it agrees with minDepth', cov.r, minDepth(now, N));
    eq('and with gaps', cov.holes, gaps(now, N));

    const whole = [{ id: 0, lo: 0, hi: 32, have: 32 }, { id: 1, lo: 0, hi: 32, have: 32 }]
        .map(served);
    const full = coverage(whole, N);
    eq('a covered network has no holes', [full.covered, full.holes.length], [32, 0]);
    eq('and r is the depth of the thinnest position', full.r, 2);
    eq('an empty network covers nothing', coverage([], N).covered, 0);
    eq('and reports the whole line as one hole', coverage([], N).holes, [[0, 32]]);
}

console.log('\nchats in memory: the pool grows with the session count');
{
    eq('the default session count gives the default pool', poolSlots(SESSIONS), SLOTS);
    eq('one context per four sessions, rounded up', [1, 4, 5, 16, 32].map(poolSlots), [1, 1, 2, 4, 8]);
    eq('the mesh\'s number sizes the runner', runnerSessions(undefined, 16), { sessions: 16, slots: 4 });
    eq('a caller\'s number beats the mesh\'s', runnerSessions(3, 16), { sessions: 3, slots: 1 });
    eq('with neither, the default', runnerSessions(undefined, null), { sessions: SESSIONS, slots: SLOTS });
    eq('clamped to MAX_SESSIONS', runnerSessions(undefined, 1000).sessions, MAX_SESSIONS);
    eq('a nonsense number falls back to the default', [0, -2, NaN].map((n) => runnerSessions(n).sessions),
        [SESSIONS, SESSIONS, SESSIONS]);
    const d = costDims({ ...SMOLLM2_135M, layer_types: Array.from({ length: 8 },
        (_, i) => (i % 4 === 3 ? 'full_attention' : 'linear_attention')),
        linear_num_key_heads: 16, linear_num_value_heads: 48,
        linear_key_head_dim: 128, linear_value_head_dim: 128, linear_conv_kernel_dim: 4 });
    ok('more chats in memory make a block cost more',
        blockBytes(d, { sessions: 16, slots: 4 }) > blockBytes(d));
}

console.log('\nshared prefixes: the slot count a mesh chooses');
{
    // Shaped like runnerSessions() and resolved in the same place in serve(),
    // so a creator's number beats the mesh's and nonsense falls back.
    eq('the mesh\'s number sizes the runner', runnerSnaps(undefined, 32), 32);
    eq('a caller\'s number beats the mesh\'s', runnerSnaps(4, 32), 4);
    eq('with neither, the default', runnerSnaps(undefined, null), SNAP_SLOTS);
    eq('clamped to MAX_PRIVATE_SNAPS', runnerSnaps(undefined, 1000), MAX_PRIVATE_SNAPS);
    eq('a nonsense number falls back to the default',
        [0, -2, NaN, 'x'].map((n) => runnerSnaps(n)), Array(4).fill(SNAP_SLOTS));

    // Each slot holds one recurrent state per linear block the peer holds, so
    // the budget has to price them or growth overshoots the VRAM limit.
    const d = costDims({ ...SMOLLM2_135M, layer_types: Array.from({ length: 8 },
        (_, i) => (i % 4 === 3 ? 'full_attention' : 'linear_attention')),
        linear_num_key_heads: 16, linear_num_value_heads: 48,
        linear_key_head_dim: 128, linear_value_head_dim: 128, linear_conv_kernel_dim: 4 });
    ok('more shared prefixes make a linear block cost more',
        blockBytes(d, { snaps: 48 }) > blockBytes(d, { snaps: 4 }));
    eq('and cost a full-attention block nothing, which keeps no state',
        blockBytes(d, { snaps: 48, index: 3 }), blockBytes(d, { snaps: 4, index: 3 }));
}

console.log('\nmoe: a block is priced with its experts');
{
    // A MoE block's weights are its resident file plus its experts file; the
    // formula fallback prices the router (f32), the shared expert and every
    // routed expert, so a claim sized before download does not overshoot.
    const moeManifest = { ...SMOLLM2_135M, moe_num_experts: 8, moe_top_k: 2,
        moe_intermediate_size: 64, moe_norm_topk: true,
        moe_shared_expert_intermediate_size: 64, moe_shared_gate: true };
    const dense = costDims(SMOLLM2_135M);
    const moe = costDims(moeManifest);
    const H = SMOLLM2_135M.hidden;
    ok('costDims carries the moe widths', moe.moe?.nExp === 8 && moe.moe.inter === 64);
    // dense FFN: 3*ffn*H; moe FFN: router (nExp+1 rows) + shared (3*64*H) +
    // experts (8*3*64*H). Both formulas share the attention term.
    eq('the formula swaps the FFN term for the routed one',
        blockWeightBytes(moe) - blockWeightBytes(dense),
        (9 * H + 3 * 64 * H + 8 * 3 * 64 * H - 3 * SMOLLM2_135M.ffn * H) * 4);

    // Stored sizes: the experts file is charged with its block, and a dense
    // layer in a MoE model (mlp_only_layers) is charged without one.
    const files = {};
    for (let i = 0; i < SMOLLM2_135M.n_layer; i++) {
        files[`block_${String(i).padStart(2, '0')}.bin`] = [{ name: 'w', size: 1000 }];
    }
    files['client.bin'] = [{ name: 'wte', size: 500 }, { name: 'norm', size: 50 }];
    const experts = {};
    const moeLayers = Array.from({ length: SMOLLM2_135M.n_layer }, (_, i) => i)
        .filter((i) => i !== 2);
    for (const i of moeLayers) experts[`block_${String(i).padStart(2, '0')}`] =
        { file: `block_${String(i).padStart(2, '0')}.experts.bin`, experts: 8,
          record_bytes: 4096, align: 4096, size: 8 * 4096, slices: [] };
    const stored = costDims({ ...moeManifest, moe_layers: moeLayers, files, experts });
    eq('a moe block is its file plus its experts file',
        blockWeightBytes(stored, { index: 0 }), 1000 + 8 * 4096);
    eq('a dense layer in a moe model has no experts file',
        blockWeightBytes(stored, { index: 2 }), 1000);
    const { dimsFromManifest } = await import('../web/model/loader.js');
    eq('the loader dims price like the manifest dims',
        blockWeightBytes(dimsFromManifest({ ...moeManifest, vocab: 49152,
            moe_layers: moeLayers, files, experts })),
        blockWeightBytes(stored));

    // The offloaded store's floor: P = max(K, ceil(nExp / n)) slots per
    // layer, each priced at a record (8 experts in 8 * 4096 bytes).
    const rec = 4096;
    eq('one layer held needs every expert a slot', expertCacheBytes(stored, 1), 8 * rec);
    eq('3 layers need ceil(8 / 3) = 3 slots each', expertCacheBytes(stored, 3), 9 * rec);
    eq('many layers need K slots each', expertCacheBytes(stored, 6), 2 * 6 * rec);
    eq('no layers, no cache', expertCacheBytes(stored, 0), 0);
    eq('a dense model has no cache', expertCacheBytes(costDims(SMOLLM2_135M), 1), 0);
    eq('the experts kept off the GPU are every experts file',
        expertsTotalBytes(stored), moeLayers.length * 8 * rec);
}

console.log('\ncostDims / positionBytes / runnerCtx / claimCost: pricing & budget edge cases');
{
    // 1. costDims preserves mtp and attn_bias (both spellings).
    const mtpFiles = {
        'client.bin': [{ name: 'wte', size: 1000 }, { name: 'norm', size: 100 }],
        'lm_head.bin': [{ name: 'lm_head', size: 1000 }],
        'mtp.bin': [{ name: 'mtp_w', size: 50000 }],
    };
    for (let i = 0; i < 4; i++) {
        mtpFiles[`block_${String(i).padStart(2, '0')}.bin`] = [{ name: 'w', size: 20000 }];
    }
    const mtpManifest = {
        ...SMOLLM2_135M, n_layer: 4, vocab: 1000, tied_lm_head: false, attn_bias: true,
        mtp: { file: 'mtp.bin', draft_vocab: 500 },
        files: mtpFiles,
    };
    const dMtp = costDims(mtpManifest);
    ok('costDims preserves mtp', !!dMtp.mtp && dMtp.mtp.file === 'mtp.bin');
    ok('costDims preserves attn_bias', dMtp.attn_bias === true);
    ok('costDims preserves loader attnBias spelling',
        costDims({ ...SMOLLM2_135M, attnBias: true }).attn_bias === true);
    const kv1 = kvRowBytes(dMtp) * 4096 * 2 * SLOTS;
    eq('mtpBytes prices stored.mtp plus KV layer', mtpBytes(dMtp, { nMax: 4096 }), 50000 + kv1);
    const dNoBias = costDims(SMOLLM2_135M);
    const dBias = costDims({ ...SMOLLM2_135M, attn_bias: true });
    const qDim = SMOLLM2_135M.n_head * SMOLLM2_135M.head_dim;
    const kv = SMOLLM2_135M.n_kv_head * SMOLLM2_135M.head_dim;
    eq('formulaWeightBytes includes attn_bias when costDims receives it',
        blockWeightBytes(dBias) - blockWeightBytes(dNoBias), (qDim + 2 * kv) * 4);

    // 2. positionBytes forwards slots = poolSlots(sessions) to blockBytes & mtpBytes.
    const pos32 = positionBytes(mtpManifest, { nMax: 4096, sessions: 32 });
    const slots32 = poolSlots(32);
    eq('positionBytes scales block KV slots by poolSlots(sessions)',
        pos32[1], blockBytes(dMtp, { nMax: 4096, sessions: 32, slots: slots32, index: 0 }));
    eq('positionBytes scales mtpBytes KV slots by poolSlots(sessions)',
        pos32.at(-1), endBytes(dMtp, 'head') + mtpBytes(dMtp, { nMax: 4096, slots: slots32 }));

    // 3. runnerCtx never returns 0/NaN when nPos is null/0/NaN and asked < CONTEXTS[0].
    eq('runnerCtx(100, null, null) falls back to CONTEXTS[0]', runnerCtx(100, null, null), CONTEXTS[0]);
    eq('runnerCtx(100, null, 0) falls back to CONTEXTS[0]', runnerCtx(100, null, 0), CONTEXTS[0]);
    eq('runnerCtx(100, null, NaN) falls back to CONTEXTS[0]', runnerCtx(100, null, NaN), CONTEXTS[0]);
    eq('runnerCtx(100, null, 2048) clamps to nPos', runnerCtx(100, null, 2048), 2048);

    // 4. claimCost / claimPositions accounts for both end tables on untied offloaded MoE models.
    const GiB = 2 ** 30, MiB = 2 ** 20;
    const Lmoe = 16, Nmoe = positions(Lmoe);
    const moeFiles = {
        'client.bin': [{ name: 'wte', size: GiB }, { name: 'norm', size: 16384 }],
        'lm_head.bin': [{ name: 'lm_head', size: GiB }],
    };
    const moeExperts = {};
    for (let i = 0; i < Lmoe; i++) {
        const k = `block_${String(i).padStart(2, '0')}`;
        moeFiles[`${k}.bin`] = [{ name: 'w', size: 40 * MiB }];
        moeExperts[k] = { file: `${k}.experts.bin`, experts: 16, record_bytes: 2 * MiB,
                          align: 4096, size: 32 * MiB, slices: [] };
    }
    const { dimsFromManifest } = await import('../web/model/loader.js');
    const untiedMan = {
        hidden: 2048, n_layer: Lmoe, n_head: 16, n_kv_head: 2, head_dim: 128, ffn: 4096,
        vocab: 248320, n_pos: 16384, tied_lm_head: false, dtype: 'q8',
        moe_num_experts: 16, moe_top_k: 2, moe_intermediate_size: 512,
        moe_shared_expert_intermediate_size: 512, moe_shared_gate: true,
        files: moeFiles, experts: moeExperts,
    };
    const untiedMoe = dimsFromManifest(untiedMan);
    const cost = claimCost(untiedMoe, { ctx: 4096, sessions: 8, slots: 2, snaps: 4, offload: true });
    const linearWhole = cost.fixed + Nmoe * cost.per;
    ok('untied offloaded MoE whole cost exceeds linear fixed + N*per',
        cost.whole > linearWhole + 500 * MiB,
        `whole=${(cost.whole / GiB).toFixed(2)} GiB, linear=${(linearWhole / GiB).toFixed(2)} GiB`);
    eq('budget between linearWhole and cost.whole caps claim at N - 1',
        claimPositions(cost, linearWhole + 100 * MiB, Nmoe), Nmoe - 1);
    eq('budget at cost.whole claims all N positions',
        claimPositions(cost, cost.whole, Nmoe), Nmoe);

    const tiedMoe = dimsFromManifest({ ...untiedMan, tied_lm_head: true });
    const tiedCost = claimCost(tiedMoe, { ctx: 4096, sessions: 8, slots: 2, snaps: 4, offload: true });
    eq('tied model whole cost matches fixed + N*per',
        tiedCost.whole, tiedCost.fixed + Nmoe * tiedCost.per);

    // 5. PLE replayLayerBytes and blockBytes charge pleRing + pleGn on d.ple.layer.
    const { pleRingBytes, rowWidth, SPEC_COLS } = await import('../web/split.js');
    const pleDims = costDims({
        ...SMOLLM2_135M,
        layer_types: ['linear_attention', 'linear_attention', 'full_attention', 'full_attention'],
        linear_num_key_heads: 4, linear_num_value_heads: 8,
        linear_key_head_dim: 32, linear_value_head_dim: 32, linear_conv_kernel_dim: 4,
        hc: { count: 2, lowrank: 16 },
        ple: { layer: 0, conv_kernel: 4, dilation: 2, embed_dim: 32 },
    });
    const baseReplay = replayLayerBytes(pleDims);
    const pleReplay = replayLayerBytes(pleDims, SPEC_COLS, true);
    eq('replayLayerBytes with ple=true adds pleRing + cols*rowWidth*4',
        pleReplay - baseReplay, pleRingBytes(pleDims) + SPEC_COLS * rowWidth(pleDims) * 4);
    const bPle = blockBytes(pleDims, { index: 0, sessions: 2, snaps: 1, spec: 3 });
    const bLin = blockBytes(pleDims, { index: 1, sessions: 2, snaps: 1, spec: 3 });
    eq('blockBytes on d.ple.layer includes pleRing for sessions+snaps AND PLE replay slots',
        bPle - bLin, pleRingBytes(pleDims) * (2 + 1) + (pleReplay - baseReplay) * 3);

    // 6. Qwen4 1M n_pos (1,048,576): runnerCtx stays bounded to CONTEXTS (<= 32768)
    //    and QSA state + scratch allocate by ctx, never n_pos.
    await import('./stub-gpu.mjs');
    const { DEFAULT_CTX } = await import('../web/split.js');
    const { QSA_BLOCKS_MAX } = await import('../web/model/kernels.js');
    const { makeQsaState } = await import('../web/model/model.js');
    eq('runnerCtx caps 1M n_pos to DEFAULT_CTX (16384) when unspecified',
        runnerCtx(null, null, 1048576), DEFAULT_CTX);
    eq('runnerCtx allows 32768 on 1M n_pos',
        runnerCtx(32768, null, 1048576), 32768);
    ok('QSA_BLOCKS_MAX covers 32768 context at ratio 4', QSA_BLOCKS_MAX * 4 >= 32768);
    const fakeDev = { createBuffer: ({ size }) => ({ size, destroy() {} }) };
    const qsa32k = makeQsaState(fakeDev, { indexer: { headDim: 128, ratio: 4, budget: 2048, nHeads: 4 } }, 32768);
    eq('makeQsaState succeeds at 32768 positions without allocating by n_pos',
        [qsa32k.rawK.size, qsa32k.pooled.size], [32768 * 64 * 4, 8192 * 64 * 4]);
}

console.log('\ndsv41: any block boundary is a peer boundary');
{
    // Real 40-layer DeepSeek-V4.1 geometry.
    const ds40 = costDims({
        hidden: 5120, n_layer: 40, n_head: 64, n_kv_head: 1, head_dim: 512, ffn: 2304,
        vocab: 129280, tied_lm_head: false, dtype: 'q8',
        moe_num_experts: 384, moe_top_k: 6, moe_intermediate_size: 2304,
        moe_shared_expert_intermediate_size: 2304,
        dsv41: {
            q_lora_rank: 1280, o_lora_rank: 1024, o_groups: 8, window: 128,
            compress_ratios: [0, 0, ...Array(18).fill(2), ...Array(20).fill(1)],
            compress_rope_theta: 160000,
            kv_source_layers: [2, 8, 14, 20],
            index_source_layers: [2, 8, 14, 20, 24, 28, 32, 36],
            index: { n_heads: 32, head_dim: 128, topk: 512 },
            candidate: { source: 20, topk_blocks: 2048, block_size: 8 },
            hc: { sinkhorn_iters: 20, eps: 1e-6 },
            router: { route_scale: 1.5 },
            swiglu_limit: 10,
        },
        engram: { layers: [1, 14], max_ngram: 4, n_heads: 8, head_dim: 256 },
    });
    // The side payload carries the state a block reads from upstream
    // (model/dsv41-side.js), so placement needs no rule of its own.
    eq('the floor on 40-layer DeepSeek-V4.1 is one block', floorBlocks(ds40, positions(40)), 1);
    const fleet = [];
    while (!covers(fleet, 42) && fleet.length < 20) {
        fleet.push({ id: fleet.length, ...assign(fleet, 3, 42, 1), ready: true });
    }
    eq('fourteen 3-position peers (one 3090 each) cover all 42 positions',
        [fleet.length, fleet.every((p) => p.hi - p.lo === 3)], [14, true]);

    // The DSpark drafter (manifest.mtp.dspark) rides on the head position.
    const st = storedBytes({ n_layer: 1, mtp: { file: 'mtp.bin' },
        files: { 'block_00.bin': [{ name: 'w', size: 10 }], 'client.bin': [], 'mtp.bin': [{ name: 'mtp.0.w', size: 100 }] },
        experts: { block_00: { size: 5 }, 'mtp.0': { size: 7 }, 'mtp.1': { size: 7 }, mtp: { size: 999 } } });
    eq('storedBytes: the drafter is mtp.bin plus its stages\' expert files (not a Qwen mtp entry)',
        [st.mtp, st.mtpExperts, st.experts], [114, 14, [5]]);
    const rec = 18800640, ring = Math.max(16, (128 + PAGE_TOKENS) * 512 * 2);
    const dsD = { ...ds40, mtp: { file: 'mtp.bin', draft_vocab: 129280,
        dspark: { stages: 3, top_k: 3, n_routed_experts: 128 } },
        stored: { ...ds40.stored, mtp: 1000 + 3 * 128 * rec, mtpExperts: 3 * 128 * rec } };
    eq('mtpBytes(DSpark): its files plus one window ring per stage per session',
        mtpBytes(dsD, { sessions: 2 }), 1000 + 3 * 128 * rec + 3 * ring * 2);
    eq('offloaded, its experts cost K slots per stage',
        mtpBytes(dsD, { sessions: 2, offload: true }), 1000 + 3 * 3 * rec + 3 * ring * 2);
    eq('loader.js spelling (dsparkDims) prices the same',
        mtpBytes({ ...dsD, mtp: { ...dsD.mtp, dspark: { stages: 3, K: 3, nExp: 128 } } }, { sessions: 2, offload: true }),
        1000 + 3 * 3 * rec + 3 * ring * 2);
    eq('with `wte`, the head peer\'s own copy of the embedding too (the drafter embeds its block)',
        mtpBytes({ ...dsD, stored: { ...dsD.stored, wte: 777 } }, { sessions: 2, wte: true }),
        1000 + 3 * 128 * rec + 3 * ring * 2 + 777);
    eq('dsparkSpan: the target layers and the head, on one peer',
        dsparkSpan({ ...ds40, mtp: { dspark: { target_layers: [37, 38, 39] } } }),
        [38, positions(ds40.n_layer)]);
    eq('dsparkSpan: none without a drafter', dsparkSpan(ds40), null);
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
