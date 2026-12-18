// What a tab's claim costs in GPU memory: one sum, shared by the engine
// (which sizes a claim with it) and by every page that tells a person how
// much to lend (the create page, the join screen, the invite card). They
// disagreed once: the pages priced a MoE model at 6 GB and the engine needed
// 8.4 GB to claim all of it, so lending "what it needs" held 60% of it.

import { GEMV_ROWS_MAX } from './kernels.js';
import { scratchBytes, segScratchBytes } from './model.js';
import { COALESCE_WINDOW } from './stage.js';
import { T_MAX } from '../route.js';
import { blockBytes, offloadBlockBytes, expertCacheBytes, endBytes, mtpBytes, positions,
         claimPositions, DEFAULT_CTX, SLOTS, SESSIONS, SNAP_SLOTS } from '../split.js';

export { claimPositions };

// The least an offloading tab's expert store is given when the page set no
// `?expertVram=`. The store's floor for the layers held (split.js
// expertCacheBytes) can be higher, and then wins.
export const EXPERT_VRAM = 2 ** 30;

// A claim of n positions costs `fixed + n * per`.
//
// The range is not known when a claim is sized, so blocks are priced at their
// mean cost and one end is assumed (a claim short of the whole model holds at
// most one). `fixed` is what a tab pays whatever it holds: the scratch, an
// end table, and under offload the expert store's reservation.
//
// `offload`: the tab keeps a MoE model's routed experts in RAM or on disk.
// It reserves the store's pools and region once (plus a coalescing-wide
// scratch), and each MoE block then costs its resident price minus the
// experts file the store parks. A store sized to the claim (`expertVram`
// null) is priced as its one-layer floor (nExp slots) up front plus K slots
// per MoE block: nExp + K * n >= max(K, ceil(nExp / n)) * n, the slots the
// store takes, whatever n turns out to be. Ignored on a dense model.
//
// `d` is loader.js's dimsFromManifest(): the scratch needs every dimension.
export function claimCost(d, { ctx = DEFAULT_CTX, sessions = SESSIONS, slots = SLOTS, snaps = SNAP_SLOTS,
                               offload = false, expertVram = null, batch = true } = {}) {
    const off = !!(offload && d.moe);
    const auto = off && expertVram == null;
    const cache1 = auto ? expertCacheBytes(d, 1) : 0;
    const embed = endBytes(d, 'embed');
    const head = endBytes(d, 'head');
    const ds = !!d.ds;
    const base = scratchBytes(d, off && !ds ? COALESCE_WINDOW * T_MAX : T_MAX, ctx)
        + (batch && !ds ? segScratchBytes(d, GEMV_ROWS_MAX) : 0)
        + (off ? expertVram ?? Math.max(EXPERT_VRAM, cache1) : 0);
    const fixed = base + Math.max(embed, head);
    const per = (off ? offloadBlockBytes : blockBytes)(d, { nMax: ctx, sessions, slots, snaps })
        + (auto ? cache1 * d.moe.K / d.moe.nExp * d.moe.layers.size / d.n_layer : 0);
    // Whole-model claims hold L blocks plus both end tables. On an untied
    // model both tables live in VRAM, which can exceed `fixed + (L + 2) * per`
    // by `min(embed, head) - 2 * per` (notably under MoE expert offload).
    // DeepSeek V4.1's DSpark drafter rides with the head (the head peer holds
    // it), so a whole-model claim pays for it; a partial claim's `fixed`
    // does not, or every peer would reserve it.
    const drafter = d.mtp?.dspark ? mtpBytes(d, { sessions, offload: off }) : 0;
    const ends = (d.tied_lm_head === false ? embed + head : Math.max(embed, head)) + drafter;
    const whole = Math.max(fixed + positions(d.n_layer) * per, base + ends + d.n_layer * per);
    return { fixed, per, whole };
}
