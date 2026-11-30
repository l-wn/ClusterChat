// The pre-join screen: peer.html's <dialog id="welcome">, full screen. It asks
// how much GPU memory to lend, and pressing "Join and chat" is the visitor's
// agreement to the terms. askWelcome() resolves with the answer, and peer.js
// does not open the GPU before that.
//
// The model bar shows the cluster being joined, one cell per piece. The
// pieces this tab would hold at the amount on the slider are previewed in
// violet the way a real join gets them (lend.js's previewRange()). peer.js
// sends the cluster as a `cluster` event on document.
//
// The public demo has a limit on people chatting (signal-server.js's
// MAX_PEOPLE). At it, the card says so and Join waits until a spot frees.
// A visitor lending their GPU can still join, to lend, and chats once a spot
// frees. A tab turned away
// at the limit on tabs sees the same card while net.js retries.
//
// A browser that can't lend (no WebGPU, no adapter, or only a software one)
// gets the slider locked at zero and a line saying why.
//
// It shows each time a tab arrives at a cluster, and not when that tab
// reloads: answering marks the cluster joined for the tab (joinedKey, in
// sessionStorage). The create page marks its new cluster joined itself. The
// last answer is kept in localStorage (KEY) as the slider's starting point,
// and the Contribute drawer changes it with saveChoice().

import { readInvite, inviteFrom, inviteExperts, inviteExpertVram } from './room.js';
import { depths, holding } from './split.js';
import { lendSlider, previewRange, cellsFor, limitGb, DEFAULT_GB, MAX_GB } from './lend.js';
import { moeRows } from './moe-settings.js';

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

// Save a GPU choice: the Contribute drawer's, or the create page's.
// `limit` is a value for the "Lend up to" field ("4gb"; "" means no limit).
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

// Whether this browser can lend its GPU. Asking for an adapter does not open
// the GPU, so this runs before the visitor has agreed to anything.
async function canLend() {
    if (!navigator.gpu) return false;
    try {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        return !!adapter && !(adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter);
    } catch {
        return false;
    }
}

// Resolves with { contribute: boolean, limit: string, experts, expertGb }.
export function askWelcome() {
    let secret = null;
    try { secret = readInvite(location.hash); } catch { /* peer.js reports a bad link */ }
    const saved = load();
    const joined = (() => { try { return sessionStorage.getItem(joinedKey(secret)) === '1'; } catch { return false; } })();
    if (saved && joined) {
        return Promise.resolve({ contribute: !!saved.contribute, limit: saved.limit ?? '',
                                 experts: saved.experts ?? null, expertGb: saved.expertGb ?? null });
    }

    const $ = (id) => document.getElementById(id);
    const dlg = $('welcome');
    const barEl = $('previewBar');

    // The cluster: `L` pieces, the other computers' claims ({ lo, hi, have }),
    // the server's minimum claim `floor`, and `capacity(gb)`, how many pieces
    // this tab would hold at `gb`.
    let info = null;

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

    // Whether Join can be pressed: not while the demo is full, unless the
    // visitor joins to lend.
    function renderGate() {
        const go = $('welcomeYes');
        const atLimit = info.maxPeople != null && info.people >= info.maxPeople;
        const blocked = info.full || (atLimit && !slider.value);
        go.disabled = blocked;
        go.textContent = blocked ? 'Full, waiting for a spot'
            : atLimit ? 'Join and lend' : 'Join and chat';
        if (info.full) {
            $('lobbyLine').textContent = "The public demo is full right now. You'll get in when a spot opens.";
        } else if (atLimit) {
            $('lobbyLine').textContent = `Full right now: ${info.people} of ${info.maxPeople} people are chatting. `
                + (slider.value ? 'You can lend your GPU now and chat once a spot frees up.'
                    : 'Wait until a spot frees up.');
        }
    }

    function render() {
        if (!info) return;
        if (!info.L) { renderGate(); return; }
        renderLobby();
        renderGate();
        const { L, peers } = info;
        const cells = cellsFor(barEl, L);
        const pct = (n) => Math.round((n / L) * 100);
        const gb = slider.value;

        // What runs now (downloaded pieces) and what is reserved (claims).
        const held = depths(peers.map((p) => ({ lo: p.lo, hi: p.have ?? p.hi })).filter(holding), L);
        const moe = noGpu ? null : info.moe ?? null;
        $('moeAdv').hidden = noGpu || !(moe || (linkMoe && info.modelGb == null));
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
        $('previewCaption').textContent = !n
            ? (now === L ? 'The cluster holds the whole model. You can chat without lending.'
                : `${pct(now)}% held. Chat starts once the cluster holds all of it.`)
            : withYou === L && now < L ? 'With you, the cluster holds the whole model.'
            : withYou === L ? `You'd hold ${pct(n)}% as a second copy, so people can leave safely.`
            : missing === coming
                ? `${withYou > now ? `You'd add ${pct(withYou - now)}%.` : `You'd hold a second copy of ${pct(n)}%.`} ` +
                  'The rest is downloading on another computer.'
            : `You'd add ${pct(withYou - now)}%. It still needs ${100 - pct(withYou)}% more.`;
        if (noGpu) {
            $('previewCaption').textContent = "This browser can't lend its GPU, but you can still chat. "
                + 'To lend, use desktop Chrome, Edge or Safari 26.';
        }
    }

    // A first visit starts at 0: chat only, lending is opt-in. A saved
    // "No limit" (`limit: ''` with `contribute: true`) starts at MAX_GB rather
    // than dropping back down to DEFAULT_GB.
    const start = saved
        ? (saved.contribute ? (String(saved.limit ?? '').trim() === '' ? MAX_GB : limitGb(saved.limit) ?? DEFAULT_GB) : 0)
        : 0;
    const slider = lendSlider({
        bar: $('lendBar'), fill: $('lendYou'), handle: $('lendHandle'), out: $('lendOut'),
        value: start, onChange: render,
    });
    const ac = new AbortController();
    let answered = false;
    let noGpu = false;
    canLend().then((ok) => {
        if (ok || answered) return;
        noGpu = true;
        $('moeAdv').hidden = true;
        slider.lock();
        $('lendOut').textContent = "Can't lend";
        render();
    });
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
            const gb = slider.value;
            const answer = {
                ...(gb ? { contribute: true, limit: `${gb}gb` } : { contribute: false, limit: '' }),
                // Asked only in a MoE cluster; elsewhere the last answer stands.
                ...(info?.moe && !noGpu ? choice : {}),
            };
            answered = true;
            ac.abort();
            saveChoice(answer);
            try { sessionStorage.setItem(joinedKey(secret), '1'); } catch { /* shown again on reload */ }
            dlg.close();
            resolve({ experts: null, expertGb: null, ...answer });
        }, { signal: ac.signal });
        dlg.showModal();
    });
}
