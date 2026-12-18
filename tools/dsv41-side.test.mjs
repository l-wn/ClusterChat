// The DeepSeek V4.1 side payload (web/model/dsv41-side.js): what crosses a
// peer boundary, its framing, and the boundary log's re-chunking for replay.
// Pure: no GPU.
//
//   node tools/dsv41-side.test.mjs

import './stub-gpu.mjs';
import { costDims, dsSideRowBytes } from '../web/split.js';
import { sideNeed, hasSide, topkSourceAt, parseSide, packSide, logSide, compSpan }
    from '../web/model/dsv41-side.js';

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};
const eq = (name, got, want) => ok(name, JSON.stringify(got) === JSON.stringify(want),
    `\n        got  ${JSON.stringify(got)}\n        want ${JSON.stringify(want)}`);
const throws = (name, fn, re) => {
    try { fn(); ok(name, false, '(did not throw)'); } catch (e) { ok(name, re.test(e.message), `got ${e.message}`); }
};

const dsv41 = (n, ratios, owners, sources, cand, extra) => costDims({
    n_layer: n, n_head: 4, n_kv_head: 1, ffn: 64, tied_lm_head: false, dtype: 'f32',
    moe_num_experts: 16, moe_top_k: 3, moe_intermediate_size: 64, moe_shared_expert_intermediate_size: 64,
    ...extra,
    dsv41: {
        q_lora_rank: 64, o_lora_rank: 32, o_groups: 2, window: 8, compress_ratios: ratios,
        compress_rope_theta: 160000, kv_source_layers: owners, index_source_layers: sources,
        candidate: cand, hc: { sinkhorn_iters: 20, eps: 1e-6 }, router: { route_scale: 1.5 },
        swiglu_limit: 10, ...extra.dsv41,
    },
});

// The release's layout: window-only 0-1, ratio 2 for 2-19, ratio 1 for 20-39.
const ds40 = dsv41(40, [0, 0, ...Array(18).fill(2), ...Array(20).fill(1)],
    [2, 8, 14, 20], [2, 8, 14, 20, 24, 28, 32, 36], { source: 20, topk_blocks: 2048, block_size: 8 },
    { hidden: 5120, head_dim: 512, vocab: 129280,
      dsv41: { index: { n_heads: 32, head_dim: 128, topk: 512 } } });

// tiny-dsv41's: sources 2, 5, 7, 9; 3, 4, 6 and 8 reuse a top-k.
const ds10 = dsv41(10, [0, 0, 2, 2, 2, 1, 1, 1, 1, 1], [2, 5], [2, 5, 7, 9],
    { source: 5, topk_blocks: 3, block_size: 2 },
    { hidden: 128, head_dim: 64, vocab: 259, dsv41: { index: { n_heads: 8, head_dim: 32, topk: 4 } } });

console.log('\nsideNeed: what crosses each boundary of the release');
{
    const need = (pos) => sideNeed(ds40, pos);
    eq('the ends carry nothing', [need(1), need(41)].map(hasSide), [false, false]);
    eq('before source 2: nothing (it owns its store and makes its own top-k)', hasSide(need(3)), false);
    eq('before 3: owner 2\'s rows and source 2\'s top-k',
        need(4), { owners: [2], needCand: false, topk: true });
    eq('before 8 (an owner and source): nothing', hasSide(need(9)), false);
    eq('before 21: owner 20, its candidate mask and source 20\'s top-k',
        need(22), { owners: [20], needCand: true, topk: true });
    eq('before source 24: owner 20 and the mask, no top-k',
        need(25), { owners: [20], needCand: true, topk: false });
    eq('the top-k source feeding block 3 is 2, block 25 is 24', [topkSourceAt(ds40, 3), topkSourceAt(ds40, 25)], [2, 24]);
    eq('window-only blocks then a source: no upstream top-k', topkSourceAt(ds40, 0), -1);
}

// A side for tiny-dsv41's boundary before block 6: owner 5's rows, its
// mask, and source 5's top-k. `past` 3, 2 tokens: owner 5 (ratio 1) adds
// rows 3..4.
const HD = 64, IX = 32, K = 4;
const rowsOf = (n, w, seed) => Uint16Array.from({ length: n * w }, (_, i) => (i * 31 + seed) & 0x7bff);
const sample = (past, T, seed = 0) => {
    const { j0, n } = compSpan(1, past, T);
    return {
        owners: [{ o: 5, j0, n, compU16: rowsOf(n, HD, seed), idxKU16: rowsOf(n, IX, seed + 7) }],
        keep: { words: 1, u32: Uint32Array.from({ length: T }, (_, t) => 0b101 << (t + seed)) },
        topk: Int32Array.from({ length: T * K }, (_, i) => (i % K === K - 1 ? -1 : i + seed)),
    };
};

console.log('\npackSide / parseSide: the wire round trip');
{
    const need = sideNeed(ds10, 7);
    eq('tiny-dsv41 before block 6 needs owner 5, the mask and the top-k',
        need, { owners: [5], needCand: true, topk: true });
    const s = sample(3, 2);
    const { meta, bytes } = packSide(2, s.owners, s.keep, s.topk);
    eq('the meta names the rows, the mask width and the top-k width',
        meta, { owners: [{ o: 5, j0: 3, n: 2 }], keepWords: 1, topk: K, topk16: true });
    // At an odd offset, as a datachannel fragment may land: parse copies.
    const odd = new Uint8Array(bytes.byteLength + 1);
    odd.set(bytes, 1);
    const h = { pos: 7, past: 3, side: meta };
    const got = parseSide(ds10, h, odd.subarray(1), 2, need);
    const o5 = got.owners.get(5);
    eq('owner rows come back exactly', [[...o5.compU16], [...o5.idxKU16]],
        [[...s.owners[0].compU16], [...s.owners[0].idxKU16]]);
    eq('so do the mask and the top-k', [[...got.keep.u32], [...got.topk]], [[...s.keep.u32], [...s.topk]]);
    throws('a top-k of the wrong width is refused',
        () => parseSide(ds10, { ...h, side: { ...meta, topk: K - 1 } }, bytes, 2, need), /top-k rows need 4/);
    throws('short bytes are refused', () => parseSide(ds10, h, bytes.subarray(0, bytes.byteLength - 4), 2, need),
        /side payload is/);
    throws('a missing side is refused', () => parseSide(ds10, { pos: 7, past: 3 }, null, 2, need),
        /needs a side payload/);
    eq('nothing needed, nothing parsed', parseSide(ds10, { pos: 3, past: 0 }, null, 2, sideNeed(ds10, 3)), null);

    // The top-k goes as u16 (half its i32 bytes) while every id fits, and
    // as i32 once one does not; both come back as the same Int32Array.
    const big = Int32Array.from(s.topk, (v, i) => (i === 1 ? 70000 : v));
    const wide = packSide(2, s.owners, s.keep, big);
    eq('an id past 0xFFFE keeps the top-k i32', [wide.meta.topk16, wide.bytes.byteLength - bytes.byteLength],
        [undefined, 2 * K * 2]);
    eq('and it round-trips', [...parseSide(ds10, { ...h, side: wide.meta }, wide.bytes, 2, need).topk], [...big]);
}

console.log('\ndsSideRowBytes: the most side bytes one row carries (route.js prefill window)');
{
    // The release at 16k: owner 20's row (512 + 128 f16), its mask
    // (16384 / (8 x 32) words) and the u16 top-k (512 x 2) before block 21.
    eq('the release at 16k', dsSideRowBytes(ds40, 16384), (512 + 128) * 2 + 64 * 4 + 512 * 2);
    eq('past 64k rows the top-k is i32', dsSideRowBytes(ds40, 131072) - dsSideRowBytes(ds40, 32768),
        (512 - 128) * 4 + 512 * 2);
}

console.log('\nlogSide / sliceSide: a replay re-chunks the logged side');
{
    const need = sideNeed(ds10, 7);
    const log = {};
    const jobs = [[0, 3], [3, 1], [4, 1]].map(([past, T], i) => ({ past, T, s: sample(past, T, i) }));
    for (const { past, T, s } of jobs) logSide(log, ds10, need, s, past, T, { nMax: 16, chunk: 2 });
    // What one 5-token job would have carried: the three joined.
    const cat = (f) => jobs.flatMap(({ s }) => [...f(s)]);
    const whole = packSide(5,
        [{ o: 5, j0: 0, n: 5, compU16: Uint16Array.from(cat((s) => s.owners[0].compU16)),
           idxKU16: Uint16Array.from(cat((s) => s.owners[0].idxKU16)) }],
        { words: 1, u32: Uint32Array.from(cat((s) => s.keep.u32)) },
        Int32Array.from(cat((s) => s.topk)));
    const sliced = log.sliceSide(0, 5);
    eq('logged as 3 + 1 + 1, it slices back as one chunk of 5', sliced.meta, whole.meta);
    eq('byte for byte', [...sliced.bytes], [...whole.bytes]);
    const tail = log.sliceSide(3, 2), again = packSide(2,
        [{ o: 5, j0: 3, n: 2, compU16: Uint16Array.from(cat((s) => s.owners[0].compU16).slice(3 * HD)),
           idxKU16: Uint16Array.from(cat((s) => s.owners[0].idxKU16).slice(3 * IX)) }],
        { words: 1, u32: Uint32Array.from(cat((s) => s.keep.u32).slice(3)) },
        Int32Array.from(cat((s) => s.topk).slice(3 * K)));
    eq('and any later slice is the same rows', [...tail.bytes], [...again.bytes]);
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
