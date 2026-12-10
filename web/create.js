// The create page (create.html): start a private cluster. The card on the
// left holds the model and the graphics card memory the group needs, and
// counts up or down as options change. Every option shows its own size and
// what it would add or save against what is picked now. "Create cluster"
// saves the choices, makes the invite and opens the chat in it, past the
// pre-join screen.
//
// A MoE model is priced as its peers serve it: offloaded. Its routed experts
// (most of its bytes, few used per token) wait in RAM or on disk, and each
// person's GPU keeps a cache of the ones in use (split.js expertCacheBytes),
// so the card shows the graphics card memory apart from what is kept off it,
// and the invite asks every joiner to offload (`&experts=auto`, web/room.js).
//
// The models on offer are checkpoint.json's `models`. The chosen one goes in
// the invite link (`&model=<id>`, web/room.js), so the cluster keeps it even
// after the signaling server restarts.

import { newSecret, cleanName, nameKey, creatorKey, chatsKey, ctxKey, snapsKey, LEGACY_MODEL, isModelRef } from './room.js';
import { parseModelRef, setToken, baseModels } from './hf/repo.js';
import { quickCheck } from './hf/source.js';
import { suggest, paramsLabel, isMoe, FAMILIES, browseUrl, badge, matchKnown, countLabel } from './hf/verdict.js';
// Models that pass the full check, to offer instead of one that cannot run
// (written by tools/known-good.mjs).
import KNOWN_GOOD from './hf/known-good.json' with { type: 'json' };
import { openSource } from './model/sources.js';
import { storedBytes, costDims, modelBytes, endBytes, blockWeightBytes, expertsTotalBytes, expertCacheFloor, positions, poolSlots, CONTEXTS, DEFAULT_CTX, SNAP_SLOTS, SESSIONS, MAX_PRIVATE_SNAPS } from './split.js';
import { dimsFromManifest } from './model/loader.js';
import { claimCost } from './model/budget.js';
import { saveChoice, joinedKey, allowDangerReload } from './welcome.js';
import { DEFAULT_GB } from './lend.js';
import { createCeilingStore } from './gpu-ceiling.js';
import { detectGpu, createHardwareStore, HIGH_VRAM_WARN_GB } from './gpu-detect.js';
import { mountHardwareCard, mountDangerZone } from './gpu-ui.js';

const $ = (id) => document.getElementById(id);
const GIB = 2 ** 30;
const SNAPS = [4, 12, 24, 48].filter((n) => n <= MAX_PRIVATE_SNAPS);
// What one person is assumed to lend when counting who else is needed.
const PER_PERSON_GB = 8;

// GiB per model, keyed `${ctx}_${snaps}`: modelBytes() on each manifest. These
// are the figures from the last time they were worked out, shown until the
// manifests load (or if they cannot).
const SIZES = {
    'qwen3.8-27b': { '4096_4': 30.1, '4096_12': 31.2, '4096_24': 33, '4096_48': 36.5, '8192_4': 30.4, '8192_12': 31.5, '8192_24': 33.3, '8192_48': 36.8, '16384_4': 31, '16384_12': 32.1, '16384_24': 33.9, '16384_48': 37.4, '32768_4': 32.2, '32768_12': 33.3, '32768_24': 35.1, '32768_48': 38.6 },
    'qwen4-35b-a3b': { '4096_4': 6.5, '4096_12': 7.1, '4096_24': 7.9, '4096_48': 9.7, '8192_4': 6.7, '8192_12': 7.4, '8192_24': 8.4, '8192_48': 10.5, '16384_4': 7.2, '16384_12': 8, '16384_24': 9.4, '16384_48': 12, '32768_4': 8.1, '32768_12': 9.4, '32768_24': 11.3, '32768_48': 15.2 },
    'qwen3.5-4b': { '4096_4': 6.1, '4096_12': 6.5, '4096_24': 7.1, '4096_48': 8.3, '8192_4': 6.3, '8192_12': 6.7, '8192_24': 7.2, '8192_48': 8.4, '16384_4': 6.6, '16384_12': 7, '16384_24': 7.6, '16384_48': 8.7, '32768_4': 7.2, '32768_12': 7.6, '32768_24': 8.2, '32768_48': 9.4 },
};
// GiB of chat memory (the KV cache) inside each model's smallest SIZES entry:
// what the shortest chat length and fewest prefixes reserve on top of the
// weights. The model's own figure is that entry less this, so the model tile
// and the "Model weights" line show weights alone and the chat length line
// carries all of the chat memory. Worked out with SIZES, by sizesOf().
const CHAT0 = { 'qwen3.8-27b': 2.4, 'qwen4-35b-a3b': 1.1, 'qwen3.5-4b': 0.9 };
const chat0 = (id) => CHAT0[id] ?? 0;

// MoE models' expert figures, in GiB, by id: `cache`, what each person
// lending keeps on their GPU before any of the model's pieces (the expert
// cache, the working memory and an end table: budget.js's `fixed`; the SIZES
// above include one person's), and `off`, the experts kept in RAM or on disk
// across the group. A dense model has no entry.
const MOE = {
    'qwen4-35b-a3b': { cache: 2, off: 31.9, fixed0: 1, pieces: 1, auto: 2, minGb: 2 },
};

// What the signaling server says (/sources.json): which models may be brought
// by link, and how many chats each computer keeps in memory in a new private
// cluster (MESH_SESSIONS), which the chat memory is priced at. Without it the
// figure was for 8 chats on a server that gives 16.
const server = (async () => {
    try { return await (await fetch('/sources.json')).json(); } catch { return {}; }
})();
let sessions = SESSIONS;
const serverSessions = server.then((s) => {
    if (Number.isInteger(s.sessions) && s.sessions >= 1) sessions = s.sessions;
});
// The expert cache the creator set for the chosen MoE model (state.expert,
// GiB each computer), or 0: each computer sizes its own ("Auto"), and for
// every other model.
const expertSet = (id) => (id === state.model && MOE[id] && state.expert ? state.expert : 0);
// What each person keeps before any of the model's pieces. With a set cache
// that is the cache itself and the working memory (`fixed0`).
const cacheOf = (id) => {
    const m = MOE[id];
    if (!m) return 0;
    return expertSet(id) ? m.fixed0 + expertSet(id) : m.cache;
};

// The words on each model's tile. A model checkpoint.json adds without an
// entry here gets its name only.
const BLURBS = {
    'qwen3.8-27b': { sub: 'Our strongest. Best for coding and agents.', tag: 'Recommended' },
    'qwen4-35b-a3b': { sub: 'Sparse 35B MoE (3B active). Experts offload to disk or RAM.' },
    'qwen3.5-4b': { sub: 'Light and quick. One laptop can run it.' },
};
const CTX_WORDS = { 4096: 'Quick questions', 8192: 'Everyday chat', 16384: 'Long documents', 32768: 'Whole codebases' };
const SNAP_WORDS = { 4: 'Just chatting', 12: 'One agent', 24: 'A few agents', 48: 'Many agents' };
const CAPS = [
    { v: '', name: 'No limit', sub: 'As many as join' },
    { v: 2, name: '2', sub: 'chats' }, { v: 4, name: '4', sub: 'chats' }, { v: 8, name: '8', sub: 'chats' },
];

// Every model offered: { id, name, sub, tag }. The two hosted ones until
// checkpoint.json says otherwise.
let models = [
    { id: 'qwen3.8-27b', name: 'Qwen3.8-27B', ...BLURBS['qwen3.8-27b'] },
    { id: 'qwen3.5-4b', name: 'Qwen3.5-4B', ...BLURBS['qwen3.5-4b'] },
];
const state = { model: LEGACY_MODEL, ctx: DEFAULT_CTX, snaps: SNAP_SLOTS, cap: '', expert: 0 };
const ceilingStore = createCeilingStore();
const hardwareStore = createHardwareStore();
let gpu = null;
let userPickedModel = false;

const k = (n) => (n >= 1024 && n % 1024 === 0 ? `${n / 1024}K` : n >= 1024 ? `${+(n / 1024).toFixed(1)}K` : String(n));
// The chat lengths model `id` can have: the longest is its own limit.
const ctxsOf = (id) => {
    const t = SIZES[id];
    if (!t) return [];
    const suffix = `_${SNAPS[0]}`;
    return Object.keys(t)
        .filter((key) => key.endsWith(suffix))
        .map((key) => Number(key.slice(0, -suffix.length)))
        .filter((n) => Number.isFinite(n) && n > 0)
        .sort((a, b) => a - b);
};
// A model's size at a chat length it may not reach: its longest instead.
function gb(id, ctx, snaps) {
    const t = SIZES[id];
    const fit = ctxsOf(id).filter((n) => n <= ctx).at(-1) ?? ctxsOf(id)[0];
    return t[`${fit}_${snaps}`];
}
// A set expert cache replaces what Auto reserves for experts (`auto`).
const size = (s) => gb(s.model, s.ctx, s.snaps)
    + (expertSet(s.model) ? expertSet(s.model) - MOE[s.model].auto : 0);
// A full bar: the biggest setup on offer.
const fullGb = () => Math.max(...models.flatMap((m) => Object.values(SIZES[m.id])));

// One radio tile. Its price fills in on every render.
function card(group, o) {
    const el = document.createElement('label');
    el.className = 'choice' + (group === 'model' ? ' model' : '');
    el.dataset.group = group;
    el.dataset.value = o.v;
    const input = Object.assign(document.createElement('input'),
        { type: 'radio', name: group, value: String(o.v), checked: String(state[group]) === String(o.v) });
    input.addEventListener('change', () => {
        if (group === 'model') userPickedModel = true;
        state[group] = group === 'model' || group === 'cap' ? o.v : Number(o.v);
        if (group === 'model') showCtx();
        render();
    });
    const info = Object.assign(document.createElement('span'), { className: 'info' });
    if (o.tag) info.append(Object.assign(document.createElement('span'), { className: 'tag', textContent: o.tag }));
    info.append(Object.assign(document.createElement('span'), { className: 'name', textContent: o.name }));
    if (o.sub) info.append(Object.assign(document.createElement('span'), { className: 'sub', textContent: o.sub }));
    el.append(input, info);
    if (group !== 'cap') {
        const price = Object.assign(document.createElement('span'), { className: 'price' });
        price.dataset.price = '';
        el.append(price);
    }
    return el;
}

function showModels() {
    $('models').replaceChildren(...models.map((m) => card('model', { v: m.id, name: m.name, sub: m.sub, tag: m.tag })));
}
// The chat lengths the chosen model can have; a longer pick drops to its longest.
function showCtx() {
    const offered = ctxsOf(state.model);
    if (!offered.includes(state.ctx)) state.ctx = offered.filter((n) => n <= state.ctx).at(-1) ?? offered[0];
    $('ctx').replaceChildren(...offered.map((n) => card('ctx',
        { v: n, name: k(n), sub: CTX_WORDS[n] ?? '', tag: n === DEFAULT_CTX ? 'Popular' : '' })));
}
function showSnaps() {
    $('snaps').replaceChildren(...SNAPS.map((n) => card('snaps',
        { v: n, name: String(n), sub: SNAP_WORDS[n] ?? '', tag: n === SNAP_SLOTS ? 'Popular' : '' })));
}
showModels();
showCtx();
showSnaps();
$('cap').replaceChildren(...CAPS.map((o) => card('cap', o)));

// What an option is on its own (the model's weights, or what that chat
// length or prefix count adds over the smallest), and what picking it would
// change, in brackets.
function priceCards() {
    const now = size(state);
    const own = (g, v) => {
        const id = g === 'model' ? v : state.model, low = ctxsOf(id)[0];
        if (g === 'model') return gb(id, low, SNAPS[0]) - chat0(id);
        if (g === 'ctx') return gb(id, v, SNAPS[0]) - gb(id, low, SNAPS[0]) + chat0(id);
        return gb(id, state.ctx, v) - gb(id, state.ctx, SNAPS[0]);
    };
    document.querySelectorAll('[data-price]').forEach((p) => {
        const el = p.closest('.choice'), g = el.dataset.group;
        const v = g === 'model' ? el.dataset.value : Number(el.dataset.value);
        const d = size({ ...state, [g]: v }) - now, o = own(g, v);
        p.classList.remove('more', 'less');
        let rel = '';
        if (String(state[g]) !== String(v)) {
            if (Math.abs(d) < 0.05) rel = '(+0 GB)';
            else { rel = `(${d > 0 ? '+' : '−'}${Math.abs(d).toFixed(1)} GB)`; p.classList.add(d > 0 ? 'more' : 'less'); }
        }
        p.replaceChildren(
            Object.assign(document.createElement('span'), { className: 'rel', textContent: rel }),
            Object.assign(document.createElement('span'), { className: 'abs', textContent: o >= 0.05 ? `${o.toFixed(1)} GB` : '' }));
        // A MoE model's experts wait in RAM or on disk across the group: as
        // much a requirement as the graphics card memory above it, which
        // stays the headline.
        const moe = g === 'model' ? MOE[v] : null;
        if (moe) p.append(Object.assign(document.createElement('span'),
            { className: 'disk', textContent: `+ ${moe.off.toFixed(1)} GB on disk` }));
    });
}

// The model's name in the box: a break allowed after each hyphen or
// underscore (repo names are long runs of them), and a smaller size the
// longer it is. The mini bar's copy is cut with an ellipsis instead (CSS).
function showName(name) {
    const el = $('boxModel');
    if (el.dataset.full === name) return;
    el.dataset.full = name;
    el.replaceChildren(...name.split(/(?<=[-_])/).flatMap((part, i) =>
        i ? [document.createElement('wbr'), part] : [part]));
    el.dataset.size = name.length > 26 ? 's' : name.length > 16 ? 'm' : '';
    el.title = $('miniModel').title = name;
    $('miniModel').textContent = name;
}

// Count the big number from where it was to where it is going.
let shown = size(state), raf = 0;
function tweenTo(target) {
    cancelAnimationFrame(raf);
    const from = shown, t0 = performance.now(), dur = 500;
    const step = (t) => {
        const p = Math.min(1, (t - t0) / dur), e = 1 - (1 - p) ** 3;
        shown = from + (target - from) * e;
        $('num').textContent = shown.toFixed(1);
        $('miniNum').textContent = `${shown.toFixed(1)} GB`;
        if (p < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
}

let last = size(state);
function render() {
    showMoe();
    const total = size(state), low = ctxsOf(state.model)[0];
    const moe = MOE[state.model], cache = cacheOf(state.model);
    // Auto prices some expert cache into each piece (`pieces`); a set cache
    // is all in the per-person line.
    const withBase = gb(state.model, low, SNAPS[0]);
    // The weights alone: the smallest setup less the chat memory in it, which
    // the chat length line shows with whatever a longer chat adds.
    const base = withBase - (moe?.cache ?? 0) - (expertSet(state.model) ? moe.pieces : 0) - chat0(state.model);
    const withCtx = gb(state.model, state.ctx, SNAPS[0]);
    const ctxAdd = withCtx - withBase + chat0(state.model), snapAdd = gb(state.model, state.ctx, state.snaps) - withCtx;
    const name = models.find((m) => m.id === state.model)?.name ?? state.model;

    showName(name);
    $('stack').style.width = `${Math.min(100, (total / fullGb()) * 100)}%`;
    $('segBase').style.flexGrow = base;
    $('segCtx').style.flexGrow = ctxAdd;
    $('segSnap').style.flexGrow = snapAdd;
    $('segCache').style.flexGrow = cache;
    $('lnBase').textContent = `${base.toFixed(1)} GB`;
    $('liCache').hidden = $('liExp').hidden = !moe;
    if (moe) {
        $('lnCache').textContent = `+ ${cache.toFixed(1)} GB`;
        $('lnExp').textContent = `${moe.off.toFixed(1)} GB`;
    }
    $('lnCtx').textContent = ctxAdd < 0.05 ? 'included' : `+ ${ctxAdd.toFixed(1)} GB`;
    $('lnSnap').textContent = snapAdd < 0.05 ? 'included' : `+ ${snapAdd.toFixed(1)} GB`;
    $('lnCtxL').textContent = k(state.ctx);
    $('lnSnapL').textContent = state.snaps;

    const d = total - last;
    if (Math.abs(d) >= 0.05) {
        const chip = $('delta');
        chip.textContent = `${d > 0 ? '+' : '−'}${Math.abs(d).toFixed(1)} GB`;
        chip.classList.toggle('down', d < 0);
        chip.classList.remove('show'); void chip.offsetWidth; chip.classList.add('show');
        const n = $('num'); n.classList.remove('bump'); void n.offsetWidth; n.classList.add('bump');
    }
    last = total;
    tweenTo(total);
    priceCards();
    renderLend();

    const cur = (key, t) => { const el = document.querySelector(`[data-cur="${key}"]`); if (el) el.textContent = t; };
    cur('models', name);
    cur('ctx', `${k(state.ctx)} tokens`);
    cur('snaps', `${state.snaps} prefixes`);
    cur('cap', state.cap ? `${state.cap} chats` : 'No limit');
    cur('moe', state.expert ? `${state.expert} GB+ cache` : 'Auto');
    cur('name', $('name').value.trim() || 'Not set');
}

// How much of it you cover, and who else it takes: you in purple, then a
// grey person per PER_PERSON_GB still missing.
const PERSON = '<circle cx="12" cy="7" r="4"/><path d="M4 21c0-4.4 3.6-8 8-8s8 3.6 8 8"/>';
let drawn = 0;
function drawCrowd(lend, others) {
    const max = 14, n = Math.min(others, max);
    const you = `<svg viewBox="0 0 24 24" class="me${lend ? '' : ' idle'}"><title>You</title>${PERSON}</svg>`;
    const them = Array.from({ length: n }, (_, i) =>
        `<svg viewBox="0 0 24 24" class="${i >= drawn ? 'pop' : ''}">${PERSON}</svg>`).join('');
    $('crowd').innerHTML = you + them + (others > max ? `<span class="more">+${others - max}</span>` : '');
    drawn = n;
}
// On a MoE model everyone who serves also keeps an expert cache, so what a
// card covers of the rest is what is left of it after its own cache.
function renderLend() {
    const cache = cacheOf(state.model), shared = size(state) - cache;
    const lend = $('lend').disabled ? 0 : Number($('lend').value);
    const overSafe = !!(gpu && !gpu.needsHardwarePick && lend > gpu.safeMaxGb);
    const highWarn = lend > HIGH_VRAM_WARN_GB;
    $('lendOut').textContent = $('lend').disabled
        ? (gpu?.needsHardwarePick ? 'Pick GPU above' : "Can't lend")
        : lend ? `${lend} GB` : 'Nothing';
    $('lend').classList.toggle('over-safe', overSafe || highWarn);
    createDanger.setHighWarning(lend);
    $('create').classList.toggle('danger-cta', overSafe || highWarn);
    $('createMini').classList.toggle('danger-cta', overSafe || highWarn);
    // The button says what it commits: a cluster started with no GPU waits
    // empty until others join.
    // Until the GPU is known, no claim either way.
    $('create').textContent = !gpu ? 'Create cluster'
        : overSafe ? `Create cluster & lend ${lend} GB (risky)`
        : lend ? `Create cluster & lend ${lend} GB` : 'Create cluster (without GPU)';
    $('createMini').textContent = gpu && lend ? `Create · ${lend} GB` : 'Create';

    const each = PER_PERSON_GB - cache;
    const rest = Math.max(0, shared - Math.max(0, lend - cache));
    if (rest > 0 && each <= 0) {
        drawCrowd(lend, 0);
        $('cover').innerHTML = `<b>Each person needs a card over ${cache.toFixed(1)} GB</b>, `
            + 'to hold their part of the model beside its expert cache and working memory.';
        return;
    }
    const people = rest === 0 ? 0 : Math.ceil(rest / each);
    drawCrowd(lend, people);
    const autoNote = lend ? ` Uses up to ${lend} GB — stops automatically once the cluster covers the model.` : '';
    const lowVramNudge = rest > 0 && gpu && !gpu.needsHardwarePick && (gpu.state === 'integrated' || gpu.safeMaxGb < 8)
        ? ' Invite peers to pool memory rather than pushing past your safe cap.'
        : '';
    if (gpu?.needsHardwarePick) {
        $('cover').innerHTML = `<b>You (not lending) + ${people} ${people === 1 ? 'person' : 'people'}</b> with ${PER_PERSON_GB} GB cards to cover ${rest.toFixed(1)} GB. Pick your GPU memory above to include your own GPU.`;
        return;
    }
    $('cover').innerHTML = rest === 0
        ? `<b>You can run it all yourself.</b> Invite people to make it faster.${autoNote}`
        : `<b>You${lend ? '' : ' (not lending)'} + ${people} ${people === 1 ? 'person' : 'people'}</b> with ${PER_PERSON_GB} GB cards to cover the other ${rest.toFixed(1)} GB`
          + (cache ? `, after the ${cache.toFixed(1)} GB each keeps for its expert cache and working memory.` : '.')
          + autoNote + lowVramNudge;
}
// MoE settings: shown for a MoE model only. The expert cache slider's first
// stop is Auto (each computer sizes its own, as before there was a choice);
// the rest are GiB from the least the model's expert store can work with
// (`minGb`) up to EXPERT_MAX_GB. A model change goes back to Auto, since the
// least differs by model.
const EXPERT_MAX_GB = 16;
let moeFor = null;
function showMoe() {
    const moe = MOE[state.model];
    $('moe').hidden = !moe;
    if (moeFor !== state.model || !moe) {
        moeFor = state.model;
        state.expert = 0;
        $('expert').value = '0';
    }
    if (moe) $('expert').max = String(Math.max(1, EXPERT_MAX_GB - moe.minGb + 1));
    $('expertOut').textContent = state.expert ? `${state.expert} GB` : 'Auto';
}
$('expert').addEventListener('input', () => {
    const v = Number($('expert').value), moe = MOE[state.model];
    state.expert = v && moe ? moe.minGb + v - 1 : 0;
    render();
});

const createGpuCard = mountHardwareCard($('createGpu'), {
    hardwareStore,
    onPick: () => { $('zeroNudge').hidden = true; refreshCreateGpu(); },
});
const createDanger = mountDangerZone($('createDanger'), {
    onToggle: (checked) => {
        if (!gpu || !gpu.canLend || gpu.needsHardwarePick) return;
        const hi = checked ? gpu.hardMaxGb : gpu.safeMaxGb;
        $('lend').max = String(hi);
        if (!checked && Number($('lend').value) > gpu.safeMaxGb) {
            $('lend').value = String(gpu.safeMaxGb);
        }
        $('createMax').textContent = checked ? `${hi} GB max (risky)` : `${gpu.safeMaxGb} GB safe`;
        renderLend();
    },
});

// Auto-select Qwen3.5-4B when the visitor's hardware is under 12 GB safe VRAM,
// integrated, masked, or cannot lend — unless they already picked a model.
function maybeAutoSelectModel(report) {
    if (userPickedModel || !report) return;
    const smallModel = models.find((m) => m.id === 'qwen3.5-4b');
    if (!smallModel) return;
    const lowHardware = !report.canLend || report.needsHardwarePick
        || report.state === 'integrated' || report.safeMaxGb < 12;
    if (lowHardware && state.model !== smallModel.id) {
        state.model = smallModel.id;
        showModels();
        showCtx();
    }
}

// Set once the visitor moves the slider: from then on it is their choice.
let userMovedLend = false;

function applyCreateGpu(report) {
    gpu = report;
    createGpuCard.update(report);
    createDanger.update(report);
    maybeAutoSelectModel(report);

    if (!report.canLend) {
        $('lend').disabled = true;
        $('lend').value = '0';
        $('createMax').textContent = 'Unavailable';
    } else if (report.needsHardwarePick) {
        $('lend').disabled = true;
        $('lend').value = '0';
        $('createMax').textContent = 'Pick GPU above';
    } else {
        const unlocked = createDanger.isUnlocked();
        const hi = unlocked ? report.hardMaxGb : report.safeMaxGb;
        $('lend').disabled = false;
        $('lend').max = String(hi);
        // A GPU that can lend starts at its safe limit, so a new cluster
        // does not start empty by accident; the button names the amount.
        // It follows the safe limit (a new tier pick included) until the
        // visitor moves it; then their choice, even 0, is kept and only
        // clamped down if it exceeds the new ceiling.
        if (!userMovedLend && report.safeMaxGb > 0) {
            $('lend').value = String(report.safeMaxGb);
        } else if (Number($('lend').value) > hi) {
            $('lend').value = String(hi);
        }
        $('createMax').textContent = unlocked ? `${hi} GB max (risky)` : `${report.safeMaxGb} GB safe`;
    }
    render();
}

function refreshCreateGpu() {
    detectGpu({ ceilingStore, hardwareStore }).then(applyCreateGpu);
}

$('lend').max = String(DEFAULT_GB);
$('lend').addEventListener('input', () => {
    userMovedLend = true;
    $('zeroNudge').hidden = true;
    renderLend();
});
$('name').addEventListener('input', render);
render();
refreshCreateGpu();

// GiB for every chat length and prefix count a model can have, from its
// manifest, or null when the manifest lists no files to price. Await
// serverSessions first: the chat memory is priced at the server's count.
//
// On a MoE model this is what one person must lend to hold all of it with
// experts offloaded, by the sum the engine sizes a claim with (budget.js
// claimCost), so lending the figure shown claims the whole model. It was the
// pieces' total before, which left out what the engine reserves up front.
// MOE[id] gets that reservation, which every further person pays again.
function sizesOf(man, id) {
    if (!storedBytes(man)) return null;
    const dims = costDims(man), t = {};
    const slots = poolSlots(sessions);
    const off = dims.moe ? expertsTotalBytes(dims) : 0;
    const full = off ? dimsFromManifest(man) : null;
    const N = positions(dims.n_layer);
    let each = 0, fixed0 = 0, pieces = 0;
    const ctxList = CONTEXTS.filter((c) => !man.n_pos || c <= man.n_pos);
    const offered = ctxList.length ? ctxList : (man.n_pos > 0 ? [man.n_pos] : [CONTEXTS[0]]);
    for (const n of offered) {
        for (const s of SNAPS) {
            if (full) {
                const c = claimCost(full, { ctx: n, sessions, slots, snaps: s, offload: true });
                t[`${n}_${s}`] = c.whole / GIB;
                each = Math.max(each, c.fixed);
                // The same claim with the cache set by the creator: `fixed0`
                // is what a person keeps beside it, `pieces` the cache Auto
                // prices into the pieces instead.
                const c0 = claimCost(full, { ctx: n, sessions, slots, snaps: s, offload: true, expertVram: 0 });
                fixed0 = Math.max(fixed0, c0.fixed);
                pieces = N * (c.per - c0.per);
            } else {
                t[`${n}_${s}`] = modelBytes(dims, { nMax: n, snaps: s, sessions, slots }) / GIB;
            }
        }
    }
    // The chat memory in the smallest setup: its price less the weights, as
    // the chat page counts them (peer.js positionWeights()).
    let weights = endBytes(dims, 'embed') + endBytes(dims, 'head') + (dims.stored?.mtp ?? 0);
    for (let i = 0; i < dims.n_layer; i++) weights += blockWeightBytes(dims, { index: i });
    CHAT0[id] = Math.max(0, modelBytes(dims, { nMax: offered[0], snaps: SNAPS[0], sessions, slots }) - weights) / GIB;
    if (off) {
        // The least a set cache may be: the store's floor for any number of
        // layers a computer might hold (split.js expertCacheBytes), with room
        // for its selection buffer.
        const floor = expertCacheFloor(full);
        MOE[id] = { cache: each / GIB, off: off / GIB, fixed0: fixed0 / GIB, pieces: pieces / GIB,
                    auto: (each - fixed0 + pieces) / GIB, minGb: Math.ceil(floor * 1.05 / GIB) };
    }
    else delete MOE[id];
    return t;
}

// A model brought by link: the field under the tiles. The link is resolved
// here, in the browser (the repo's config and file headers, no weights):
// whether these kernels can run it, with every reason if not; the original
// when the link was a re-upload; and its size, from the manifest that
// yields. What goes into the invite is the pinned reference, so everyone who
// joins loads exactly this model (web/model/sources.js, web/room.js).
let catalog = models;
const UNVERIFIED = 'This kind of model has not been compared with its reference implementation here. '
    + 'It loads and runs, but its answers may be subtly or badly wrong with no error shown.';
const out = (html, bad = false) => {
    const el = $('linkOut');
    el.innerHTML = html;
    el.classList.toggle('bad', bad);
    el.hidden = false;
};
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
async function bring() {
    const text = $('link').value.trim();
    if (!text) return;
    let id;
    try {
        id = parseModelRef(text).id;
    } catch {
        return out('That does not look like a HuggingFace model. Paste its page address, or <code>owner/name</code>.', true);
    }
    $('check').disabled = true;
    out(`Reading ${esc(id)} from HuggingFace…`);
    try {
        const source = await openSource(`hf:${id}:q8`);
        const man = await source.manifest();
        await serverSessions;
        const t = sizesOf(man, source.ref);
        if (!t) throw new Error('its files could not be sized');
        SIZES[source.ref] = t;
        const name = man.model.split('/').pop();
        // A family not compared with its reference runs, with a warning: it
        // can answer wrongly without any error.
        const unverified = source.warnings.length > 0;
        models = [...catalog, { id: source.ref, name, sub: `From HuggingFace · ${man.model}`,
                                ...(unverified && { tag: '⚠ Unverified' }) }];
        userPickedModel = true;
        state.model = source.ref;
        showModels();
        showCtx();
        render();
        out(`<b>${esc(name)} can run.</b> ${source.notice ? `${esc(source.notice)}. ` : ''}`
            + 'Everyone who joins downloads their part of it from HuggingFace.'
            + (unverified ? `<p class="warn"><b>⚠ Not verified.</b> ${esc(UNVERIFIED)}</p>` : ''));
    } catch (err) {
        out(await refusal(id, err), true);
    } finally {
        $('check').disabled = false;
    }
}
// A model that cannot run: why, in one line (web/hf/verdict.js headline),
// every reason folded away, and models that do run instead. Models this one
// names as its base are offered first if a cheap check passes; then the
// known-good ones closest in size.
const RELATED_MS = 5000;
async function refusal(id, err) {
    const reasons = err.reasons ?? [err.message];
    const v = err.verdict ?? { title: reasons[0] ?? err.message, detail: null };
    const bases = baseModels(err.info?.tags).map((b) => b.id)
        .filter((b, i, all) => b !== id && all.indexOf(b) === i).slice(0, 2);
    const checked = await Promise.all(bases.map((b) => Promise.race([quickCheck(b),
        new Promise((r) => setTimeout(() => r({ ok: false }), RELATED_MS))])));
    const related = bases.map((b, i) => ({ b, r: checked[i] })).filter(({ r }) => r.ok)
        .map(({ b, r }) => ({ id: b, name: b.split('/').pop(), params: r.info?.params ?? null }));
    const picks = suggest({ id, params: err.info?.params ?? null, moe: isMoe(err.config), related }, KNOWN_GOOD, KNOWN_GOOD.length + 2);
    const meta = (p) => [p.by === 'related' ? 'its base model' : p.by === 'named' ? 'named in its id' : '', paramsLabel(p), p.gib ? `${p.gib} GB` : '']
        .filter(Boolean).join(' · ');
    // "X can't run here yet (only published in FP8, …; architecture … not
    // supported by the kernels)": the reasons in brackets, as one sentence.
    const why = [v.title, v.also].filter(Boolean)
        .map((t, i) => (i ? t : t.charAt(0).toLowerCase() + t.slice(1)).replace(/\.$/, '')).join('; ');
    // The heading is the toggle: why on the left, "All N reasons ⌄" on the
    // right, the full list opening underneath.
    return `<details class="r-reasons"><summary><span class="r-head">`
        + `<span class="r-title"><b>${esc(id.split('/').pop())} can't run here yet</b> <span class="r-why">(${esc(why)})</span></span>`
        + (v.detail ? `<span class="r-detail">${esc(v.detail)}</span>` : '')
        + `</span><span class="r-toggle">${reasons.length === 1 ? 'The reason' : `All ${reasons.length} reasons`}<i class="r-chev"></i></span></summary>`
        + `<ul>${reasons.map((r) => `<li>${esc(r)}</li>`).join('')}</ul></details>`
        + (picks.length ? `<p class="r-sub">Similar ones that run:</p><ul class="picks">${picks.map((p) =>
            `<li><span class="p-name">${esc(p.name)}</span><span class="p-meta">${esc(meta(p))}</span>`
            + `<button type="button" class="use" data-use="${esc(p.id)}">Use</button></li>`).join('')}</ul>` : '');
}
// Use: load that one instead.
$('linkOut').addEventListener('click', (e) => {
    const use = e.target.closest('[data-use]');
    if (use) { $('link').value = use.dataset.use; bring(); }
});

// HuggingFace's own model list, one link per family these kernels run, so
// people find a link to paste there (the list filters on model_type tags).
$('browseChips').replaceChildren(...FAMILIES.filter((f) => !/experimental/.test(f.name)).map((f) =>
    Object.assign(document.createElement('a'), { className: 'chip', textContent: f.name,
        title: `Browse ${f.name} models on HuggingFace`,
        href: browseUrl(f.types[0]), target: '_blank', rel: 'noopener noreferrer' })));

$('check').addEventListener('click', bring);

// Search as you type: a dropdown under the field, the known-good models
// that match first (instant), then HuggingFace's own search by downloads.
// Each result is badged from its listing's tags alone (verdict.js badge),
// so a keystroke costs one request; picking one runs the full check. A
// pasted link is checked at once.
const SEARCH_MS = 200, SEARCH_MAX = 8;
const KNOWN = new Set(KNOWN_GOOD.map((e) => e.id));
const list = $('linkList');
let searchTimer = 0, searchAbort = null, results = [], active = -1;

const looksLikeLink = (text) => /huggingface\.co\//i.test(text) || /^hf:/.test(text);
function closeList() {
    list.hidden = true;
    $('link').setAttribute('aria-expanded', 'false');
    $('link').removeAttribute('aria-activedescendant');
    active = -1;
}
function pick(i) {
    const r = results[i];
    if (!r) return;
    $('link').value = r.id;
    closeList();
    bring();
}
function mark(i) {
    active = i;
    list.querySelectorAll('[role="option"]').forEach((el, j) => el.setAttribute('aria-selected', String(j === i)));
    const el = list.children[i];
    if (el) { $('link').setAttribute('aria-activedescendant', el.id); el.scrollIntoView({ block: 'nearest' }); }
}
function showList() {
    if (!results.length) { closeList(); return; }
    list.innerHTML = results.map((r, i) => {
        const slash = r.id.indexOf('/');
        const label = slash >= 0
            ? `<span class="o-owner">${esc(r.id.slice(0, slash))}/</span>${esc(r.id.slice(slash + 1))}`
            : esc(r.id);
        return `<li role="option" id="opt${i}" aria-selected="false" data-i="${i}">`
            + `<span class="o-name">${label}</span>`
            + (r.meta ? `<span class="o-meta">${esc(r.meta)}</span>` : '')
            + `<span class="badge ${r.badge.kind}"${r.badge.original ? ` title="Loads ${esc(r.badge.original)}"` : ''}>${esc(r.badge.label)}</span></li>`;
    }).join('');
    list.hidden = false;
    $('link').setAttribute('aria-expanded', 'true');
    active = -1;
}
const SEARCH_TAGS = ['text-generation', 'image-text-to-text'];
async function search(q) {
    searchAbort?.abort();
    const local = matchKnown(q, KNOWN_GOOD).slice(0, 4).map((e) => ({ id: e.id, badge: badge(e, KNOWN),
        meta: [paramsLabel(e), e.gib ? `${e.gib} GB` : ''].filter(Boolean).join(' · ') }));
    results = local;
    showList();
    const ctl = searchAbort = new AbortController();
    try {
        // Both tags: a model that also reads images is listed under
        // image-text-to-text only, and searching text-generation alone hid
        // Qwen3.8-Flash-Next behind twenty re-uploads of it. A tag that
        // fails to answer leaves the other's results.
        const lists = await Promise.all(SEARCH_TAGS.map(async (tag) => {
            const u = new URL('https://huggingface.co/api/models');
            for (const [k, v] of [['search', q], ['pipeline_tag', tag], ['sort', 'downloads'], ['limit', '20']])
                u.searchParams.set(k, v);
            try {
                const got = await (await fetch(u, { signal: ctl.signal })).json();
                return Array.isArray(got) ? got : [];
            } catch (e) {
                if (e.name === 'AbortError') throw e;
                console.info(`create: search for ${tag} failed`, e);
                return [];
            }
        }));
        if (ctl !== searchAbort || $('link').value.trim() !== q) return;
        // One list, most downloaded first, as each tag's own list is.
        const found = lists.flat().sort((a, b) => (b?.downloads ?? 0) - (a?.downloads ?? 0));
        const seen = new Set(local.map((r) => r.id));
        const rank = { runs: 0, likely: 1, original: 2, no: 3 };
        const more = found.filter((m) => m?.id && !seen.has(m.id) && seen.add(m.id))
            .map((m) => ({ id: m.id, badge: badge({ id: m.id, tags: m.tags ?? [] }, KNOWN),
                           meta: m.downloads ? `${countLabel(m.downloads)} downloads` : '' }))
            // Ones that should run first, HuggingFace's order within each.
            .map((r, i) => ({ r, i })).sort((a, b) => rank[a.r.badge.kind] - rank[b.r.badge.kind] || a.i - b.i)
            .map(({ r }) => r);
        results = [...local, ...more].slice(0, SEARCH_MAX);
        showList();
    } catch (e) {
        if (e.name !== 'AbortError') console.info('create: search failed', e);
    }
}
$('link').addEventListener('input', (e) => {
    clearTimeout(searchTimer);
    const q = $('link').value.trim();
    if (e.inputType === 'insertFromPaste' && looksLikeLink(q)) { closeList(); bring(); return; }
    if (q.length < 2 || looksLikeLink(q)) { searchAbort?.abort(); closeList(); return; }
    searchTimer = setTimeout(() => search(q), SEARCH_MS);
});
$('link').addEventListener('keydown', (e) => {
    const open = !list.hidden && results.length;
    if (e.key === 'ArrowDown' && open) { e.preventDefault(); mark(Math.min(active + 1, results.length - 1)); }
    else if (e.key === 'ArrowUp' && open) { e.preventDefault(); mark(Math.max(active - 1, 0)); }
    else if (e.key === 'Escape' && open) { e.preventDefault(); closeList(); }
    else if (e.key === 'Enter') {
        e.preventDefault();
        if (open && active >= 0) pick(active);
        else { closeList(); bring(); }
    }
});
// mousedown, not click: it lands before the field's blur closes the list.
list.addEventListener('mousedown', (e) => {
    const li = e.target.closest('[data-i]');
    if (li) { e.preventDefault(); pick(Number(li.dataset.i)); }
});
$('link').addEventListener('blur', () => setTimeout(closeList, 0));
// Offered only where the server takes it (MODEL_SOURCES). A server that does
// not answer is an older one, or a dev setup with no route: not offered.
(async () => {
    try {
        const { sources } = await server;
        if (!sources?.includes('hf')) return;
        try { setToken(localStorage.getItem('hf_token')); } catch { /* storage blocked */ }
        $('bring').hidden = false;
    } catch { /* not offered */ }
})();

// The models checkpoint.json offers, each priced from its own manifest.
(async () => {
    let cfg;
    try {
        cfg = await (await fetch('/checkpoint.json')).json();
    } catch (err) {
        console.info('create: using the built-in model sizes', err);
        return;
    }
    const list = Array.isArray(cfg.models) && cfg.models.length ? cfg.models
        : [{ id: LEGACY_MODEL, name: 'Qwen3.8-27B', url: cfg.url }];
    const offered = list.filter((m) => typeof m?.id === 'string' && typeof m.url === 'string');
    await Promise.all(offered.map(async (m) => {
        try {
            const man = await (await fetch(`${m.url.replace(/\/$/, '')}/manifest.json`)).json();
            await serverSessions;
            const t = sizesOf(man, m.id);
            if (t) SIZES[m.id] = t;
        } catch (err) {
            console.info(`create: no manifest for ${m.id}`, err);
        }
    }));
    // A model with no size, from its manifest or the table above, is left out.
    const priced = offered.filter((m) => SIZES[m.id]);
    if (!priced.length) return;
    catalog = priced.map((m) => ({ id: m.id, name: m.name ?? m.id, ...BLURBS[m.id] }));
    // A model already brought by link stays on offer.
    models = [...catalog, ...models.filter((m) => isModelRef(m.id))];
    if (!models.some((m) => m.id === state.model)) state.model = models[0].id;
    maybeAutoSelectModel(gpu);
    showModels();
    showCtx();
    render();
})();

function create({ confirmedZero = false } = {}) {
    const lend = $('lend').disabled ? 0 : Number($('lend').value);
    // A browser that hides its GPU can't lend until a tier is picked. Say
    // so once, rather than start a cluster that waits empty.
    if (lend === 0 && gpu?.needsHardwarePick && !confirmedZero) {
        $('zeroNudge').hidden = false;
        $('createGpu').scrollIntoView({ behavior: 'smooth', block: 'center' });
        $('createGpu').querySelector('button, select, input')?.focus({ preventScroll: true });
        return;
    }
    const secret = newSecret();
    const store = (fn) => { try { fn(); } catch { /* not kept */ } };
    store(() => sessionStorage.setItem(creatorKey(secret), '1'));
    store(() => sessionStorage.setItem(joinedKey(secret), '1'));
    // Chats at once: the cluster's limit on replies at once (blank: none).
    if (Number.isInteger(state.cap) && state.cap >= 1) store(() => sessionStorage.setItem(chatsKey(secret), String(state.cap)));
    store(() => sessionStorage.setItem(ctxKey(secret), String(state.ctx)));
    // Shared prefix slots each peer keeps: what lets several agents prompting
    // at once reuse each other's prefill instead of repeating it.
    store(() => sessionStorage.setItem(snapsKey(secret), String(state.snaps)));
    store(() => sessionStorage.setItem(nameKey(secret), cleanName($('name').value)));
    // The creator is not shown the join screen, so an answer about another
    // cluster's experts is not carried into this one.
    if (lend > 0 && gpu && !gpu.needsHardwarePick && lend > gpu.safeMaxGb && createDanger.isUnlocked()) {
        allowDangerReload(gpu.gpuKey, lend);
    }
    saveChoice({ ...(lend ? { contribute: true, limit: `${lend}gb` } : { contribute: false, limit: '' }),
                 experts: null, expertGb: null });
    // LEGACY_MODEL's links name no model, as every link did before there
    // was a choice (web/room.js).
    // A model brought by link is named by its reference, percent-encoded.
    const model = isModelRef(state.model) ? encodeURIComponent(state.model) : state.model;
    // A MoE model's joiners offload its experts (engine.js 'auto' mode).
    location.href = `/chat#mesh=${secret}${state.model !== LEGACY_MODEL ? `&model=${model}` : ''}`
        + (MOE[state.model] ? `&experts=auto${state.expert ? `&expertVram=${state.expert}` : ''}` : '');
}
$('create').addEventListener('click', () => create());
$('createMini').addEventListener('click', () => create());
$('zeroGo').addEventListener('click', () => create({ confirmedZero: true }));

// A model handed over from the landing page's picker (/create?model=owner/name):
// put it in the box and check it, as picking it from the search here would.
const handed = new URLSearchParams(location.search).get('model');
if (handed) {
    $('link').value = handed;
    bring();
}
