// The pre-join screen: peer.html's <dialog id="welcome">, full screen. It asks
// how much GPU memory to lend, grounded in detected hardware (gpu-detect.js)
// with a finite safe limit and a friction-gated Danger Zone. Pressing "Join
// and chat" is the visitor's agreement to the terms. askWelcome() resolves
// with the answer, and peer.js does not open the GPU before that.
//
// The model bar shows the cluster being joined, one cell per piece. The
// pieces this tab would hold at the amount on the slider are previewed in
// violet the way a real join gets them (lend.js's previewRange()). peer.js
// sends the cluster as a `cluster` event on document.
//
// The public demo has a limit on people chatting (signal-server.js's
// MAX_PEOPLE). At it, the card says so and Join waits until a spot frees.
// A visitor lending their GPU can still join, to lend, and chats once a spot
// frees. A tab turned away at the limit on tabs sees the same card while
// net.js retries.
//
// A browser that can't lend (no WebGPU, no adapter, or only a software one)
// gets the slider locked at zero and a line saying why. A browser that hides
// its GPU (Firefox, Safari, Brave) asks the visitor to pick their GPU memory
// tier before unlocking the lending slider (chatting without lending stays
// open).
//
// It shows each time a tab arrives at a private cluster, and not when that
// tab reloads. The public demo never shows it: the tab joins without lending,
// and lending starts from the Contribute drawer. Answering marks the cluster
// joined for the tab (joinedKey, in sessionStorage). The create page marks
// its new cluster joined itself. The last answer is kept in localStorage
// (KEY) as the slider's starting point, and the Contribute drawer changes it
// with saveChoice().

import { readInvite, inviteFrom, inviteExperts, inviteExpertVram } from './room.js';
import { depths, holding } from './split.js';
import { lendSlider, previewRange, cellsFor, limitGb, DEFAULT_GB } from './lend.js';
import { moeRows } from './moe-settings.js';
import { createCeilingStore } from './gpu-ceiling.js';
import { detectGpu, createHardwareStore, HIGH_VRAM_WARN_GB } from './gpu-detect.js';
import { mountHardwareCard, mountDangerZone } from './gpu-ui.js';

const KEY = 'chattorrent.welcome.v1';

function load() {
    try {
        const v = JSON.parse(localStorage.getItem(KEY));
        return v && typeof v === 'object' && v.agreed ? v : null;
    } catch {
        return null;
    }
}

function save(v) {
    try { localStorage.setItem(KEY, JSON.stringify(v)); } catch { /* the slider starts at the default */ }
}

// A short, non-reversible label for a cluster's secret (FNV-1a), so the
// clusters this tab joined can be recognised without storing secrets.
function label(secret) {
    let h = 0x811c9dc5;
    for (let i = 0; i < secret.length; i++) h = Math.imul(h ^ secret.charCodeAt(i), 0x01000193);
    return (h >>> 0).toString(16).padStart(8, '0');
}

// Set in this tab once it has joined the cluster with `secret` (null: the
// public demo).
export const joinedKey = (secret) => `chattorrent:joined:${secret ? label(secret) : 'public'}`;

// One-shot sessionStorage token authorizing a single reload/navigation above
// safeMaxGb (still bounded by hardMaxGb) after the user explicitly checked the
// Danger Zone checkbox in Your GPU or on /create. Ordinary reloads never carry
// this token and clamp strictly to safeMaxGb.
const DANGER_RELOAD_KEY = 'chattorrent:danger-reload';

export function allowDangerReload(gpuKey, limitGbVal) {
    if (!gpuKey || !(limitGbVal > 0)) return;
    try {
        sessionStorage.setItem(DANGER_RELOAD_KEY, JSON.stringify({ gpuKey, limitGb: Math.round(limitGbVal) }));
    } catch { /* ignore */ }
}

export function consumeDangerReload() {
    try {
        const raw = sessionStorage.getItem(DANGER_RELOAD_KEY);
        sessionStorage.removeItem(DANGER_RELOAD_KEY);
        if (!raw) return null;
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed.gpuKey === 'string' && Number.isFinite(parsed.limitGb)) return parsed;
    } catch { /* ignore */ }
    return null;
}

// Save a GPU choice: the Contribute drawer's, or the create page's.
// `limit` is a finite value for the "Lend up to" field ("4gb"), or "" only
// when `contribute` is false.
//
// `experts` and `expertGb` are a MoE cluster's per-person settings
// (moe-settings.js), null for "as the cluster has it". Left out, the last
// answer stands.
export function saveChoice({ contribute, limit, experts, expertGb }) {
    const v = load() ?? {};
    save({ ...v, v: 1, agreed: true, contribute, limit: limit ?? v.limit ?? '',
           experts: experts !== undefined ? experts : v.experts ?? null,
           expertGb: expertGb !== undefined ? expertGb : v.expertGb ?? null });
}

// Resolves with { contribute: boolean, limit: string, experts, expertGb }.
export function askWelcome() {
    let secret = null;
    try { secret = readInvite(location.hash); } catch { /* peer.js reports a bad link */ }
    const saved = load();
    const joined = (() => { try { return sessionStorage.getItem(joinedKey(secret)) === '1'; } catch { return false; } })();
    if (saved && joined) {
        return Promise.resolve({ contribute: !!saved.contribute, limit: saved.limit ?? '',
                                 experts: saved.experts ?? null, expertGb: saved.expertGb ?? null,
                                 fromReload: true, dangerConfirmed: false });
    }
    // The public demo opens straight into the chat, without lending: a
    // stranger following the link sees what it is before being asked for
    // anything. Lending is the Contribute button's (the Your GPU drawer),
    // which saves its choice and reloads, so the tab is marked joined here
    // and the saved choice is reset to "not lending" first, so a choice
    // remembered from another tab or cluster does not open the GPU on that
    // reload unasked. The terms are linked under the composer instead.
    if (!secret) {
        saveChoice({ contribute: false });
        try { sessionStorage.setItem(joinedKey(null), '1'); } catch { /* skipped again on reload */ }
        return Promise.resolve({ contribute: false, limit: '', experts: saved?.experts ?? null,
                                 expertGb: saved?.expertGb ?? null, fromReload: false, dangerConfirmed: false });
    }

    const $ = (id) => document.getElementById(id);
    const dlg = $('welcome');
    const barEl = $('previewBar');
    const ceilingStore = createCeilingStore();
    const hardwareStore = createHardwareStore();

    // The cluster: `L` pieces, the other computers' claims ({ lo, hi, have }),
    // the server's minimum claim `floor`, and `capacity(gb)`, how many pieces
    // this tab would hold at `gb`.
    let info = null;
    let gpu = null;
    let noGpu = false;
    let userMovedSlider = false;

    // A MoE cluster's own settings, under Advanced: how much of what is lent
    // is expert cache, and where the experts wait. They start at the last
    // answer, and the rows clamp a remembered cache up to this cluster's
    // floor. Shown once the cluster is known to be one.
    let choice = { experts: saved?.experts ?? null, expertGb: saved?.expertGb ?? null };
    const rows = moeRows($('moeRows'), { onChange: (v) => { choice = v; render(); } });
    rows.set(choice);
    // The link already says whether this is such a cluster (the create page
    // puts &experts= in a MoE cluster's links), so Advanced shows at once
    // and does not pop in when the model's manifest arrives. peer.js's word
    // (info.moe) replaces the guess once the sizes are known.
    const linkMoe = (() => {
        try {
            const mode = inviteExperts(location.hash);
            if (!mode || mode === 'resident' || new URLSearchParams(location.search).has('experts')) return false;
            rows.preset(inviteExpertVram(location.hash));
            return true;
        } catch { return false; }
    })();
    $('moeAdv').hidden = !linkMoe;

    // The lobby: the cluster's name, who invited this person (named in the
    // link), and how many are connected.
    $('lobbyName').textContent = secret ? 'Private cluster' : 'Public demo';
    const inviter = secret ? inviteFrom(location.hash) : '';
    if (inviter) {
        $('lobbyInvite').textContent = `${inviter} invited you`;
        $('lobbyInvite').hidden = false;
    }
    function renderLobby() {
        const crowd = info.crowd ?? [];
        const lending = crowd.filter((c) => c.lending).length;
        if (info.name) $('lobbyName').textContent = info.name;
        $('lobbyLine').textContent = crowd.length
            ? `${crowd.length} connection${crowd.length === 1 ? '' : 's'} (${lending} lending)`
            : "Nobody else is here yet. You'd be the first.";
    }

    const activeGb = () => (slider.locked ? 0 : slider.value);

    // Whether Join can be pressed: not while the demo is full, unless the
    // visitor joins to lend. Also reflects Danger Zone / high-VRAM styling.
    function renderGate() {
        const go = $('welcomeYes');
        const gb = activeGb();
        const atLimit = info?.maxPeople != null && info.people >= info.maxPeople;
        const blocked = !!info?.full || (atLimit && !gb);
        const overSafe = !!(gpu && !gpu.needsHardwarePick && gb > gpu.safeMaxGb);
        const risky = overSafe || gb > HIGH_VRAM_WARN_GB;
        go.disabled = blocked;
        go.classList?.toggle?.('danger-cta', !blocked && risky);
        go.textContent = blocked ? 'Full, waiting for a spot'
            : atLimit ? (overSafe ? `Join & lend ${gb} GB (risky)` : 'Join and lend')
            : overSafe ? `Join & lend ${gb} GB (risky)`
            : 'Join and chat';
        if (info?.full) {
            $('lobbyLine').textContent = "The public demo is full right now. You'll get in when a spot opens.";
        } else if (atLimit) {
            $('lobbyLine').textContent = `Full right now: ${info.people} of ${info.maxPeople} people are chatting. `
                + (gb ? 'You can lend your GPU now and chat once a spot frees up.'
                    : 'Wait until a spot frees up.');
        }
    }

    function render() {
        const gb = activeGb();
        danger.setHighWarning(gb);
        renderGate();
        if (!info || !info.L) {
            if (noGpu) {
                $('previewCaption').textContent = "This browser can't lend its GPU, but you can still chat. "
                    + 'To lend, use desktop Chrome, Edge or Safari 26.';
            } else if (gpu?.needsHardwarePick) {
                $('previewCaption').textContent = 'Pick your GPU memory above to unlock lending, or join without lending to chat.';
            }
            return;
        }
        renderLobby();
        const { L, peers } = info;
        const cells = cellsFor(barEl, L);
        const pct = (n) => Math.round((n / L) * 100);

        // What runs now (downloaded pieces) and what is reserved (claims).
        const held = depths(peers.map((p) => ({ lo: p.lo, hi: p.have ?? p.hi })).filter(holding), L);
        const canConfigMoe = !noGpu && !gpu?.needsHardwarePick;
        const moe = canConfigMoe ? info.moe ?? null : null;
        $('moeAdv').hidden = !canConfigMoe || !(moe || (linkMoe && info.modelGb == null));
        const range = gb ? previewRange(peers.filter(holding), held, L, info.floor,
                                        info.capacity(gb, moe ? choice : undefined)) : null;
        const [lo, hi] = range ?? [0, 0];
        if (moe) {
            // The experts of the pieces previewed: what the second row prices.
            let bytes = 0;
            for (let x = lo; x < hi; x++) bytes += moe.expertBytes[x] ?? 0;
            rows.update({ moe, expertBytes: bytes });
            choice = rows.value;
        }

        let now = 0, withYou = 0;
        for (let x = 0; x < L; x++) {
            const mine = x >= lo && x < hi;
            if (held[x]) now++;
            if (held[x] || mine) withYou++;
            const state = mine ? 'you' : held[x] >= 2 ? 'deep' : held[x] === 1 ? 'thin' : 'empty';
            if (cells[x].dataset.state !== state) cells[x].dataset.state = state;
        }

        // GB of the model held with this tab, of the whole model.
        // Only the percentage until the manifest gives the sizes.
        const gbAt = (x) => info.pieceGb?.[x] ?? info.modelGb / L;
        let haveGb = 0;
        for (let x = 0; x < L; x++) if (held[x] || (x >= lo && x < hi)) haveGb += gbAt(x);
        $('modelPct').textContent = info.modelGb == null ? `${pct(withYou)}%`
            : `${pct(withYou)}% (${Math.round(haveGb)}/${Math.round(info.modelGb)} GB)`;
        barEl.classList.toggle('full', withYou === L);
        const n = hi - lo;
        // Missing pieces another computer has claimed and is downloading.
        const claimed = depths(peers.filter(holding), L);
        let missing = 0, coming = 0;
        for (let x = 0; x < L; x++) {
            if (held[x] || (x >= lo && x < hi)) continue;
            missing++;
            if (claimed[x]) coming++;
        }

        if (noGpu) {
            $('previewCaption').textContent = "This browser can't lend its GPU, but you can still chat. "
                + 'To lend, use desktop Chrome, Edge or Safari 26.';
        } else if (gpu?.needsHardwarePick) {
            $('previewCaption').textContent = 'Pick your GPU memory above to unlock lending, or click Join and chat to chat without lending.';
        } else if (!n && gb > 0) {
            $('previewCaption').textContent = `${gb} GB is below this model's minimum share. Invite peers to pool memory, or chat without lending.`;
        } else if (!n) {
            $('previewCaption').textContent = now === L
                ? 'The cluster holds the whole model. You can chat without lending.'
                : `${pct(now)}% held. Chat starts once the cluster holds all of it.`;
        } else {
            const coverageLine = withYou === L && now < L
                ? 'With you, the cluster holds the whole model.'
                : withYou === L
                    ? `You'd hold ${pct(n)}% as a second copy, so people can leave safely.`
                    : missing === coming
                        ? `${withYou > now ? `You'd add ${pct(withYou - now)}%.` : `You'd hold a second copy of ${pct(n)}%.`} `
                          + 'The rest is downloading on another computer.'
                        : `You'd add ${pct(withYou - now)}%. It still needs ${100 - pct(withYou)}% more.`;
            const lowVramHint = withYou < L && missing > coming && gpu
                && (gpu.state === 'integrated' || gpu.safeMaxGb < (info.needGb ?? 0))
                ? ' Invite others to pool memory rather than pushing past your safe cap.'
                : '';
            $('previewCaption').textContent = `${coverageLine} Uses up to ${gb} GB — stops automatically once the cluster covers the model.${lowVramHint}`;
        }
    }

    // A first visit starts at 0: chat only, lending is opt-in. A returning
    // lender starts from their saved finite limit (clamped to safeMaxGb once
    // GPU detection resolves; legacy saved `limit: ''` clamps to safeMaxGb).
    const wantsSavedLend = !!(saved && saved.contribute);
    const savedGb = wantsSavedLend ? limitGb(saved.limit) : null;
    const start = wantsSavedLend ? (savedGb ?? DEFAULT_GB) : 0;
    const slider = lendSlider({
        bar: $('lendBar'), fill: $('lendYou'), handle: $('lendHandle'), out: $('lendOut'),
        value: start, hi: Math.max(DEFAULT_GB, start),
        onChange: () => { userMovedSlider = true; render(); },
    });

    const ac = new AbortController();
    let answered = false;

    const hwCard = mountHardwareCard($('welcomeGpu'), {
        hardwareStore,
        onPick: () => refreshGpu({ fromPick: true }),
    });
    const danger = mountDangerZone($('welcomeDanger'), {
        onToggle: (checked) => {
            if (!gpu || !gpu.canLend || gpu.needsHardwarePick) return;
            const hi = checked ? gpu.hardMaxGb : gpu.safeMaxGb;
            const nextVal = checked ? slider.value : Math.min(slider.value, gpu.safeMaxGb);
            slider.setRange({ hi, value: nextVal, dangerFrom: gpu.safeMaxGb });
            const maxEl = $('welcomeMax');
            if (maxEl) maxEl.textContent = checked ? `${hi} GB max (risky)` : `${gpu.safeMaxGb} GB safe`;
            render();
        },
    });

    function applyGpu(report, { initial = false, fromPick = false } = {}) {
        if (answered) return;
        const wasMasked = !!gpu?.needsHardwarePick;
        gpu = report;
        noGpu = !report.canLend;
        hwCard.update(report);
        danger.update(report);
        const maxEl = $('welcomeMax');

        if (!report.canLend) {
            $('moeAdv').hidden = true;
            slider.lock("Can't lend");
            if (maxEl) maxEl.textContent = 'Unavailable';
        } else if (report.needsHardwarePick) {
            $('moeAdv').hidden = true;
            slider.lock('Pick GPU first');
            if (maxEl) maxEl.textContent = 'Pick GPU above';
        } else {
            const unlocked = danger.isUnlocked();
            const hi = unlocked ? report.hardMaxGb : report.safeMaxGb;
            let targetVal;
            if (fromPick && wasMasked) {
                // User just unlocked lending by picking their GPU tier: start
                // at their safe limit (or saved finite limit) so the preview
                // responds immediately.
                targetVal = Math.min(report.safeMaxGb, savedGb ?? report.safeMaxGb);
            } else if (initial && !userMovedSlider) {
                // Fresh visits stay at 0; returning lenders clamp to safeMaxGb
                // (including legacy saved "No limit" `limit: ''`).
                targetVal = wantsSavedLend
                    ? Math.min(savedGb ?? report.safeMaxGb, report.safeMaxGb)
                    : 0;
            } else {
                targetVal = Math.min(slider.value, hi);
            }
            if (slider.locked) slider.unlock(targetVal);
            slider.setRange({ hi, value: targetVal, dangerFrom: report.safeMaxGb });
            if (maxEl) maxEl.textContent = unlocked ? `${hi} GB max (risky)` : `${report.safeMaxGb} GB safe`;
        }
        render();
    }

    function refreshGpu(opts = {}) {
        detectGpu({ ceilingStore, hardwareStore }).then((r) => applyGpu(r, opts));
    }
    refreshGpu({ initial: true });

    document.addEventListener('cluster', (e) => {
        if (!e.detail?.L && !e.detail?.full) return;
        info = e.detail;
        render();
    }, { signal: ac.signal });

    // Escape would close a modal <dialog> without an answer, so the cancel
    // event is prevented. Before the page has had a click, Chrome closes the
    // dialog without firing cancel, so a close with no answer reopens it.
    dlg.addEventListener('cancel', (e) => e.preventDefault(), { signal: ac.signal });
    dlg.addEventListener('close', () => { if (!answered) dlg.showModal(); }, { signal: ac.signal });

    return new Promise((resolve) => {
        $('welcomeYes').addEventListener('click', () => {
            const gb = activeGb();
            const dangerConfirmed = !!(gpu && !gpu.needsHardwarePick && gb > gpu.safeMaxGb && danger.isUnlocked());
            const answer = {
                ...(gb ? { contribute: true, limit: `${gb}gb` } : { contribute: false, limit: '' }),
                // Asked only in a MoE cluster; elsewhere the last answer stands.
                ...(info?.moe && !noGpu && !gpu?.needsHardwarePick ? choice : {}),
            };
            answered = true;
            ac.abort();
            saveChoice(answer);
            try { sessionStorage.setItem(joinedKey(secret), '1'); } catch { /* shown again on reload */ }
            dlg.close();
            resolve({ experts: null, expertGb: null, ...answer, fromReload: false, dangerConfirmed });
        }, { signal: ac.signal });
        dlg.showModal();
    });
}
