// A MoE cluster's per-person settings: how much of the GPU memory a person
// lends is expert cache, and where the experts themselves wait (on disk or in
// RAM). The join screen (welcome.js) and the Your GPU drawer (peer.js) show
// the same two rows, built here, and peer.js turns the answer into
// engine.serve()'s `experts` option with resolveExperts().
//
// Light on purpose: welcome.js is on the create page too, so this imports
// nothing. The engine's figures (its RAM allowance, what a byte of RAM-held
// expert really costs) come in as arguments.

const GIB = 2 ** 30;

// Where a tab on Auto keeps its experts: in RAM when they fit what it lends
// to them, each byte counted at `uploadCost` real bytes (experts.js
// UPLOAD_COST), else on disk. engine.js #fill decides with this same
// function, so what a page previews is what the tab does.
export function autoMode(expertBytes, ramBytes, uploadCost) {
    return expertBytes * uploadCost <= ramBytes ? 'ram' : 'disk';
}

// What a share of experts needs, and where: { where: 'disk' | 'ram', bytes }.
// `mode` is the person's choice ('auto', 'disk', 'ram').
export function shareNeed(mode, expertBytes, ramBytes, uploadCost) {
    const where = mode === 'ram' || mode === 'disk' ? mode : autoMode(expertBytes, ramBytes, uploadCost);
    return { where, bytes: where === 'ram' ? expertBytes * uploadCost : expertBytes };
}

// engine.serve()'s `experts` for a tab, or null when it does not offload.
//
//   url        this tab's own address (?experts=, ?expertRam=, ?expertVram=):
//              { mode, ramBytes, vramBytes }, each undefined/null when absent.
//              A development override, and it wins.
//   personal   the person's answer on the join screen: { experts, expertGb },
//              each null for "as the cluster has it".
//   link       the invite: { mode, floorGb }. `floorGb` is the least expert
//              cache the cluster's creator asked each computer to keep.
//   ramPledge  bytes of RAM to lend when the person chose RAM themselves.
//
// The person's choices apply only in a cluster whose link asks for
// offloading: a dense cluster, or one made to hold its experts on the GPU,
// has nothing for them to tune. Their cache is never below the link's floor.
export function resolveExperts({ url = {}, personal = {}, link = {}, ramPledge = undefined } = {}) {
    const offloads = !!link.mode && link.mode !== 'resident';
    const own = offloads && ['auto', 'disk', 'ram'].includes(personal?.experts) ? personal.experts : null;
    const mode = url.mode ?? own ?? link.mode ?? null;
    if (!mode) return null;
    const gb = offloads ? Math.max(link.floorGb ?? 0, personal?.expertGb ?? 0) : 0;
    return {
        mode,
        ramBytes: url.ramBytes ?? (url.mode == null && own === 'ram' ? ramPledge : undefined),
        vramBytes: url.vramBytes ?? (gb > 0 ? gb * GIB : undefined),
    };
}

// The expert cache slider's stops, in GiB. The first is the cluster's floor,
// or null ("Auto": sized to what the tab holds) when it set none; the rest
// rise a GiB at a time from the least the store can work with to `maxGb`.
export function cacheStops({ floorGb = null, minGb = 1, maxGb = 16 } = {}) {
    const stops = [floorGb ?? null];
    for (let g = Math.max(minGb, Math.floor(floorGb ?? 0) + 1); g <= maxGb; g++) stops.push(g);
    return stops;
}

const gbText = (bytes) => {
    const g = bytes / GIB;
    return `${g >= 10 ? Math.round(g) : +g.toFixed(1)} GB`;
};

// The two rows, in `root` (an empty container). Returns:
//   update({ moe, expertBytes })   `moe` is peer.js's description of the
//                                  cluster ({ floorGb, minGb, maxGb,
//                                  ramAutoBytes, uploadCost }); `expertBytes`
//                                  the experts of the pieces the tab would
//                                  hold, for the second row's readout.
//   value                          { experts, expertGb }, null for "as the
//                                  cluster has it" (Auto, the floor).
//   set(value)                     without calling back.
//   preset(floorGb)                the link's floor, shown until update().
// onChange(value) is called when the person changes either row.
export function moeRows(root, { onChange = () => {} } = {}) {
    const doc = root.ownerDocument;
    const el = (tag, cls, text) => {
        const e = doc.createElement(tag);
        if (cls) e.className = cls;
        if (text != null) e.textContent = text;
        return e;
    };
    const id = `moe${Math.random().toString(36).slice(2, 8)}`;

    const cacheRow = el('div', 'moe-row');
    cacheRow.title = 'How much of the memory you lend holds experts in use, instead of pieces of the model. '
        + 'More cache, fewer pieces.';
    const cacheLabel = el('label', 'moe-name', 'Expert cache');
    cacheLabel.htmlFor = `${id}c`;
    const range = Object.assign(el('input'), { type: 'range', id: `${id}c`, min: '0', max: '1', step: '1', value: '0' });
    const cacheOut = el('output', 'moe-val', 'Auto');
    cacheOut.htmlFor = `${id}c`;
    cacheRow.append(cacheLabel, range, cacheOut);

    const liveRow = el('div', 'moe-row');
    liveRow.title = 'Most of this model waits off the graphics card. Auto keeps it in RAM when it fits, '
        + 'else on disk.';
    const liveLabel = el('span', 'moe-name', 'Experts live');
    liveLabel.id = `${id}l`;
    const seg = el('div', 'moe-seg');
    seg.setAttribute('role', 'radiogroup');
    seg.setAttribute('aria-labelledby', liveLabel.id);
    const buttons = [['auto', 'Auto'], ['disk', 'Disk'], ['ram', 'RAM']].map(([v, text]) => {
        const b = Object.assign(el('button', '', text), { type: 'button' });
        b.dataset.v = v;
        b.setAttribute('role', 'radio');
        b.addEventListener('click', () => { experts = v === 'auto' ? null : v; show(); onChange(value()); });
        return b;
    });
    seg.append(...buttons);
    const liveOut = el('output', 'moe-val', '');
    // Under a RAM figure: why it is so much more than the experts' own size.
    const liveNote = el('p', 'moe-note', '');
    liveNote.hidden = true;
    liveRow.append(liveLabel, seg, liveOut, liveNote);
    root.replaceChildren(cacheRow, liveRow);

    let stops = [null], experts = null, expertGb = null, last = null, ready = false;
    const value = () => ({ experts, expertGb });
    // The stop a cache of `gb` sits on: the first that is at least it.
    const stopOf = (gb) => {
        if (gb == null) return 0;
        const i = stops.findIndex((s, k) => k > 0 && s >= gb);
        return i < 0 ? stops.length - 1 : i;
    };
    function show() {
        const i = stopOf(expertGb);
        // A remembered cache below this cluster's floor is the floor.
        if (expertGb != null && stops[0] != null && expertGb <= stops[0]) expertGb = null;
        // A floor at the top of the scale leaves one stop: the bar reads full
        // and does not move, rather than sitting empty at its left end.
        const only = ready && stops.length === 1;
        range.max = String(only ? 1 : stops.length - 1);
        range.value = String(only ? 1 : expertGb == null ? 0 : i);
        range.disabled = only || !ready;
        const shown = expertGb ?? stops[0];
        cacheOut.textContent = shown == null ? 'Auto' : `${shown} GB`;
        for (const b of buttons) {
            const on = b.dataset.v === (experts ?? 'auto');
            b.setAttribute('aria-checked', String(on));
            b.classList.toggle('on', on);
        }
        liveNote.hidden = true;
        liveRow.classList.remove('noted');
        if (!last?.expertBytes) { liveOut.textContent = ''; return; }
        const need = shareNeed(experts ?? 'auto', last.expertBytes, last.moe.ramAutoBytes, last.moe.uploadCost);
        liveOut.textContent = `${gbText(need.bytes)} of ${need.where === 'ram' ? 'RAM' : 'disk'}`;
        if (need.where === 'ram') {
            liveNote.textContent = `${gbText(last.expertBytes)} × ${last.moe.uploadCost} browser overhead`;
            liveNote.hidden = false;
            liveRow.classList.add('noted');
        }
    }
    range.addEventListener('input', () => {
        if (stops.length === 1) return;
        const i = Number(range.value);
        expertGb = i === 0 ? null : stops[i];
        show();
        onChange(value());
    });
    show();
    return {
        get value() { return value(); },
        set(v) { experts = v?.experts ?? null; expertGb = v?.expertGb ?? null; show(); },
        // Before the model's sizes are known (they come with its manifest,
        // which can take a while from HuggingFace): the rows show already,
        // with the link's floor and the cache bar waiting.
        preset(floorGb) { if (!ready) { stops = [floorGb ?? null]; show(); } },
        update({ moe, expertBytes = 0 }) {
            ready = true;
            last = { moe, expertBytes };
            stops = cacheStops(moe);
            show();
        },
    };
}
