// The four ways in on the landing page.
//
// The browser card is a tilted sheet where a question is typed into the
// message box, sent up into the chat and answered, turn after turn. With
// reduced motion or without JavaScript it shows the whole conversation.
//
// The rig and the agent cards are text-mode animations: a frame(t) per
// scene gives the lines for a time t in its loop, so the loop and the
// reduced-motion still share one picture. A line is a list of [text, class]
// pieces, padded to W columns. Scripted, never a real cluster.
//
// A list of tabs picks which screen the stage shows; they take turns on
// their own until someone picks one. Everything pauses while off screen.
// A classic script, not a module, so the page also works opened from disk.

(() => {
const W = 30;
const FPS_MS = 80;

const len = (line) => line.reduce((n, [s]) => n + [...s].length, 0);
const pad = (line) => {
    const n = W - len(line);
    return n > 0 ? [...line, [' '.repeat(n), '']] : line;
};
const rep = (ch, n) => ch.repeat(Math.max(0, n));
const span = (t, a, b) => Math.max(0, Math.min(1, (t - a) / (b - a)));
const take = (s, n) => [...s].slice(0, Math.max(0, Math.floor(n))).join('');
const blink = (t) => Math.floor(t / 450) % 2 === 0;
const num = (n) => Math.round(n).toLocaleString('en-US');
const meter = (w, fill, cls = 'k-sig') => {
    const n = Math.round(Math.max(0, Math.min(1, fill)) * w);
    return [[rep('━', n), cls], [rep('─', w - n), 'k-faint']];
};

// --- Headless GPUs: lend a GPU box from its shell ---
//
// Only the lending: the command, the download of its share, then the
// tokens it serves to the cluster.

const CMD1 = 'npx clusterchat@latest', CMD2 = "connect '…' --lend";

function terminal(t) {
    const all = CMD1.length + CMD2.length;
    const typed = span(t, 300, 1700) * all;
    const joined = t > 2100;
    const dl = span(t, 2600, 5800);                        // the rig's share
    const ready = dl >= 1;
    const served = ready ? span(t, 6200, 10800) * 3412 : 0;
    const cursor = (on) => [on && blink(t) ? '▍' : '', 'k-sig'];
    return [
        [['$ ', 'k-faint'], [take(CMD1, typed), ''], cursor(typed < CMD1.length)],
        [['  ', ''], [take(CMD2, typed - CMD1.length), ''], cursor(typed >= CMD1.length && typed < all)],
        [],
        joined ? (ready ? [['● lending 9 GB', 'k-ok'], [' to the cluster', 'k-dim']] : [['○ joining', 'k-dim']]) : [],
        [],
        joined ? meter(28, dl) : [],
        joined ? (ready ? [[num(served), 'k-b'], [' tokens served', 'k-dim']]
            : [[`downloading ${(dl * 9).toFixed(1)} / 9 GB`, 'k-dim']]) : [],
    ];
}

// --- Coding agents: an opencode session on the cluster ---
//
// Two prompts typed into the box, each sent up into the session, where the
// reply streams and the tool calls come in. The session keeps its last
// SESSION lines, so older ones scroll off the top.

const SESSION = 7;
const P1 = 'add retries to fetch()', P2 = 'now add a test';
const SENT1 = 1900, SENT2 = 8600;
// [time it appears, line]; a line with a "stream" streams its text in.
const SAID = [
    [SENT1, [['┃ ', 'oc-accent'], [P1, 'oc-b']]],
    [SENT1 + 400, { stream: "I'll read it first.", ms: 900 }],
    [SENT1 + 1700, [['→ ', 'oc-tool'], ['Read ', ''], ['src/fetch.ts', 'oc-dim']]],
    [SENT1 + 2500, [['→ ', 'oc-tool'], ['Edit ', ''], ['src/fetch.ts ', 'oc-dim'], ['+12 ', 'oc-add'], ['−3', 'oc-del']]],
    [SENT1 + 3300, { stream: 'Added backoff, 3 retries.', ms: 1000 }],
    [SENT2, []],
    [SENT2, [['┃ ', 'oc-accent'], [P2, 'oc-b']]],
    [SENT2 + 500, [['→ ', 'oc-tool'], ['Write ', ''], ['src/fetch.test.ts', 'oc-dim']]],
    [SENT2 + 1300, [['→ ', 'oc-tool'], ['Bash ', ''], ['npm test', 'oc-dim']]],
    [SENT2 + 2300, [['✓ ', 'oc-add'], ['14 passed', '']]],
];

function opencode(t) {
    const said = SAID.filter(([at]) => t >= at).map(([at, l]) => l.stream
        ? [[take(l.stream, span(t, at, at + l.ms) * l.stream.length), '']] : l);
    const session = said.slice(-SESSION);
    while (session.length < SESSION) session.unshift([]);
    // The prompt box: what is being typed, empty while the reply runs.
    const typing = t < SENT1 ? take(P1, span(t, 200, 1600) * P1.length)
        : t >= 6600 && t < SENT2 ? take(P2, span(t, 6800, 8200) * P2.length) : '';
    const busy = t >= SENT1 && t < 6600 || t >= SENT2 && t < SENT2 + 2500;
    return [
        ...session,
        [],
        [['┃ ', 'oc-accent'], ['> ', 'oc-dim'], [typing, ''], [!busy && blink(t) ? '▍' : '', 'oc-accent']],
        [['┃', 'oc-accent']],
        [['Build ', 'oc-accent'], ['Qwen3.5-9B ', ''], ['clusterchat', 'oc-dim'],
            busy ? [' ' + '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'[Math.floor(t / 80) % 10], 'oc-tool'] : ['', '']],
    ];
}

const SCENES = {
    terminal: { frame: terminal, loop: 12000, still: 11200, start: 280 },
    opencode: { frame: opencode, loop: 13500, still: 12500, start: 180 },
};

// --- Painting ---

const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const panels = [];

for (const el of document.querySelectorAll('pre.ascii[data-scene]')) {
    const scene = SCENES[el.dataset.scene];
    if (!scene) continue;
    const rows = Math.max(...[0, 0.25, 0.5, 0.75, 0.99].map((f) => scene.frame(f * scene.loop).length));
    panels.push({
        el, loop: scene.loop, still: scene.still, start: scene.start ?? 0,
        paint(t) {
            const lines = scene.frame(t);
            while (lines.length < rows) lines.push([]);
            el.innerHTML = lines.map((l) => pad(l).map(([s, c]) => c ? `<span class="${c}">${esc(s)}</span>` : esc(s)).join('')).join('\n');
        },
    });
}

// --- Browser: a question typed into the box, sent up, answered ---
//
// The exchanges take turns for ever. Each one: type the question, send it
// into the chat, a moment's wait, then the answer streams word by word.
// The chat keeps the last few lines; older ones leave over the top.

const CHAT = [
    ['What is KV caching?', "It keeps past tokens' keys and values, so each new token only computes itself."],
    ['Write a haiku about GPUs.', 'Four fans hum as one / borrowed memory, shared light / the answer arrives'],
    ['Plan three days in Lisbon.', 'Day 1: Alfama and the castle. Day 2: Belém and pastéis. Day 3: a train to Sintra.'],
];
const TYPE_MS = 55, SEND_MS = 350, THINK_MS = 650, WORD_MS = 110, HOLD_MS = 1900;
const turnMs = ([q, a]) => q.length * TYPE_MS + SEND_MS + THINK_MS + a.split(' ').length * WORD_MS + HOLD_MS;
const CHAT_LOOP = CHAT.reduce((n, x) => n + turnMs(x), 0);

const sheet = document.querySelector('.sheet-browser');
const log = sheet?.querySelector('.chat-log');
const input = sheet?.querySelector('.sh-input');
if (log && input) {
    const you = (q) => `<p><span class="k-dim">you</span> ${esc(q)}</p>`;
    const ai = (a, cursor) => `<p><span class="k-sig">ai</span>&nbsp; ${esc(a)}${cursor ? '<span class="k-sig">▍</span>' : ''}</p>`;
    const placeholder = '<span class="k-faint">Message…</span>';
    panels.push({
        el: log, loop: Infinity, still: null,
        // t counts up for ever; the turn is t's place in the loop, and the
        // turns before it (wrapping round) are the history above it.
        paint(t) {
            let at = t % CHAT_LOOP, i = 0;
            while (at >= turnMs(CHAT[i])) { at -= turnMs(CHAT[i]); i++; }
            const [q, a] = CHAT[i];
            const prev = CHAT[(i + CHAT.length - 1) % CHAT.length];
            const typed = Math.min(q.length, Math.floor(at / TYPE_MS));
            const sent = at >= q.length * TYPE_MS + SEND_MS;
            const from = q.length * TYPE_MS + SEND_MS + THINK_MS;
            const words = a.split(' ');
            const shown = Math.max(0, Math.min(words.length, Math.floor((at - from) / WORD_MS)));
            const writing = sent && shown < words.length;
            let html = you(prev[0]) + ai(prev[1]);
            if (sent) html += you(q) + ai(words.slice(0, shown).join(' '), writing && blink(t));
            log.innerHTML = html;
            input.innerHTML = sent || !typed ? placeholder
                : `${esc(q.slice(0, typed))}<span class="k-sig">${blink(t) ? '▍' : ' '}</span>`;
        },
    });
}

// --- Hugging Face: the create page's picker, small, and real ---
//
// Until someone clicks into it, it plays itself: "qwen" typed, the dropdown,
// the MoE picked, and the memory it needs built up bar by bar as /create
// shows it (its figures for Qwen4-35B-A3B at the defaults, 16K chat length
// and 12 shared prefixes: web/create.js SIZES, CHAT0 and MOE).
//
// Clicked, it is a real search, as /create's: the known-good models that
// match first (instant), then HuggingFace's own search by downloads, each
// badged from its tags (web/hf/verdict.js). A pick is checked here as
// /create checks it, from its config and file headers, and its memory
// played in as /create's bar shows it, then handed to /create?model=; or
// refused with why and known-good models that do run.

const hfStage = document.querySelector('.stage-hf');
let hfManual = false;
if (hfStage) {
    const $q = (sel) => hfStage.querySelector(sel);
    const input = $q('.mc-input'), list = $q('.mc-list'), reading = $q('.mc-reading');
    const box = $q('.mc-box'), num = $q('.mc-num'), fit = $q('.mc-fit'), result = $q('.mc-result');
    const mini = $q('.mini-create'), caret = $q('.mc-caret');

    // The drawn caret: at the input's cursor, measured in the input's own
    // font. It shows while the demo plays and while the field has focus,
    // and is solid while it moves, as a real caret is.
    const ruler = document.createElement('canvas').getContext('2d');
    let caretAt = -1;
    function placeCaret(show) {
        caret.hidden = !show;
        if (!show) return;
        const cs = getComputedStyle(input);
        ruler.font = `${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
        const end = input.selectionStart ?? input.value.length;
        const x = input.offsetLeft + ruler.measureText(input.value.slice(0, end)).width - input.scrollLeft;
        if (x !== caretAt) {
            caretAt = x;
            caret.style.left = `${Math.min(x, input.offsetLeft + input.clientWidth)}px`;
            caret.style.animation = 'none'; void caret.offsetWidth; caret.style.animation = '';
        }
    }
    // Large and centred while empty; up at the top once something is typed.
    const lift = (up) => mini.classList.toggle('is-up', up);
    const PER_CARD = 8;
    // The scripted copies in the page are for no JavaScript; from here on
    // the card under the field (.mc-result) shows every pick, the demo's too.
    box.hidden = true;
    reading.hidden = true;

    // --- The breakdown card: /create's memory bar, played in ---
    //
    // While a model is read the card shows its name over a shimmering bar.
    // Then the figures go in: the lines open under the bar, the bar grows
    // part by part in /create's colours, and the total counts up with it.
    // Every move is a CSS transition (site.css .mc-*), so it runs at the
    // screen's own rate; the count is a requestAnimationFrame tween.
    const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const k = (n) => (n >= 1024 && n % 1024 === 0 ? `${n / 1024}K` : String(n));
    const gbs = (x) => `${x.toFixed(1)} GB`;
    const plus = (x) => (x < 0.05 ? 'included' : `+ ${x.toFixed(1)} GB`);
    let numRaf = 0;
    function tweenNum(el, to, ms) {
        cancelAnimationFrame(numRaf);
        if (calm) { el.textContent = to.toFixed(1); return; }
        const t0 = performance.now();
        const step = (now) => {
            const p = Math.min(1, (now - t0) / ms), e = 1 - (1 - p) ** 3;
            el.textContent = (to * e).toFixed(1);
            if (p < 1) numRaf = requestAnimationFrame(step);
        };
        numRaf = requestAnimationFrame(step);
    }
    function showResult(on) {
        if (!on) { cancelAnimationFrame(numRaf); result.classList.remove('is-shown'); result.hidden = true; return; }
        if (!result.hidden && result.classList.contains('is-shown')) return;
        result.hidden = false;
        void result.offsetWidth;
        result.classList.add('is-shown');
    }
    function loading(name, id) {
        cancelAnimationFrame(numRaf);
        result.innerHTML = `<p class="mc-label">Reading ${esc(id)} from HuggingFace…</p>`
            + `<div class="mc-head"><b>${esc(name)}</b><span class="mc-total"><span class="mc-num">0.0</span> GB</span></div>`
            + '<div class="mc-track is-loading"><span class="seg-base"></span><span class="seg-ctx"></span>'
            + '<span class="seg-snap"></span><span class="seg-cache"></span></div>'
            + '<div class="mc-grow"><div class="mc-grow-in"></div></div>';
        showResult(true);
    }
    // Who covers it, as /create's "who else it takes" at nothing lent: on a
    // MoE every card also keeps its own expert cache.
    function fitText(d) {
        // In tenths, as the card shows them, so 8.0 GB is one 8 GB card.
        const r1 = (x) => Math.round(x * 10) / 10;
        const cache = r1(d.parts[3]), each = PER_CARD - cache, shared = r1(d.total) - cache;
        if (each <= 0) return `<b class="mc-bad">Each card needs over ${cache.toFixed(1)} GB</b> to hold its part beside its expert cache.`;
        const n = Math.max(1, Math.ceil(shared / each - 1e-9));
        return `<b>${n === 1 ? `One ${PER_CARD} GB card covers it.` : `${n} × ${PER_CARD} GB cards cover it.`}</b>`;
    }
    function play(d, { warn = '', go = '' } = {}) {
        const track = result.querySelector('.mc-track');
        if (!track) return;
        result.querySelector('.mc-label').textContent = 'Graphics card memory your group needs';
        result.querySelector('.mc-head b').textContent = d.name;
        const [base, ctx, snap, cache] = d.parts;
        result.querySelector('.mc-grow-in').innerHTML = '<ul class="mc-lines">'
            + `<li><i class="seg-base"></i>Model weights<span>${gbs(base)}</span></li>`
            + `<li><i class="seg-ctx"></i>Chat length <small>${k(d.ctx)}</small><span>${plus(ctx)}</span></li>`
            + `<li><i class="seg-snap"></i>Shared prefixes <small>${d.snaps}</small><span>${plus(snap)}</span></li>`
            + (d.moe ? `<li><i class="seg-cache"></i>Expert cache and working memory <small>each person</small><span>${plus(cache)}</span></li>`
                + `<li class="mc-off"><i></i>Experts, in RAM or on disk <small>not on graphics cards</small><span>${gbs(d.off)}</span></li>` : '')
            + `</ul>${warn}<div class="mc-foot"><p class="mc-fit">${fitText(d)}</p>${go}</div>`;
        track.classList.remove('is-loading');
        const segs = [...track.children];
        const items = [...result.querySelectorAll('.mc-lines li, .mc-grow-in > :not(.mc-lines)')];
        // Two frames: the lines and the empty bar are laid out before
        // anything moves, so every transition starts from its beginning.
        requestAnimationFrame(() => requestAnimationFrame(() => {
            result.querySelector('.mc-grow').classList.add('is-open');
            const STEP = 240;
            d.parts.forEach((p, i) => {
                segs[i].style.transitionDelay = `${i * STEP}ms`;
                segs[i].style.width = `${(p / d.total) * 100}%`;
            });
            items.forEach((el, i) => { el.style.transitionDelay = `${150 + i * 90}ms`; el.classList.add('is-in'); });
            tweenNum(result.querySelector('.mc-num'), d.total, 3 * STEP + 900);
        }));
    }

    // --- The demo ---
    //
    // /create's figures for Qwen4-35B-A3B at its defaults, 16K chat length
    // and 12 shared prefixes (web/create.js SIZES, CHAT0 and MOE).
    const REPO = 'Qwen/Qwen4-35B-A3B', Q = 'qwen';
    const QWEN = { name: 'Qwen4-35B-A3B', parts: [3.4, 1.8, 0.8, 2.0], total: 8.0, off: 31.9, ctx: 16384, snaps: 12, moe: true };
    let demoStage = '';
    panels.push({
        el: hfStage, loop: 13500, still: 12500, start: 1300,
        // The first 1.5 s are the empty bar, large in the middle, blinking.
        paint(raw) {
            if (hfManual) return;
            const t = raw - 1500;
            const picked = t >= 3300;
            input.value = picked ? REPO : take(Q, span(t, 0, 1000) * Q.length);
            input.setSelectionRange?.(input.value.length, input.value.length);
            lift(input.value !== '');
            placeCaret(true);
            list.hidden = !(t >= 1500 && !picked);
            [...list.children].forEach((o, i) => o.classList.toggle('on', i === 0 && t >= 2500));
            // The card's turns, each started once as the demo reaches it.
            const stage = t < 3300 ? 'search' : t < 4300 ? 'reading' : t < 11800 ? 'card' : 'gone';
            if (stage === demoStage) return;
            demoStage = stage;
            if (stage === 'search') showResult(false);
            else if (stage === 'reading') loading(QWEN.name, REPO);
            else if (stage === 'card') { if (!result.querySelector('.mc-track')) loading(QWEN.name, REPO); play(QWEN); }
            else result.classList.remove('is-shown');
        },
    });

    // The real search. Its modules and list load on the first click.
    let lib = null;
    const load = () => lib ??= Promise.all([
        import('/hf/verdict.js'),
        fetch('/hf/known-good.json').then((r) => r.json()),
    ]).then(([v, known]) => ({ v, known, ids: new Set(known.map((e) => e.id)) }));
    let results = [], active = -1, timer = 0, abort = null, V = null;

    function takeOver() {
        if (hfManual) return;
        hfManual = true;
        stopCycle();
        input.value = '';
        lift(false);
        list.hidden = true; list.innerHTML = '';
        ++checking;
        demoStage = 'manual';
        showResult(false);
        result.setAttribute('aria-live', 'polite');
        load().catch(() => {});
    }
    const close = () => { list.hidden = true; input.setAttribute('aria-expanded', 'false'); input.removeAttribute('aria-activedescendant'); active = -1; };
    function mark(i) {
        active = i;
        [...list.children].forEach((el, j) => el.setAttribute('aria-selected', String(j === i)));
        if (list.children[i]) input.setAttribute('aria-activedescendant', list.children[i].id);
    }
    function show() {
        if (!results.length) {
            list.innerHTML = '<li class="mc-empty" role="option" aria-disabled="true">No models match</li>';
        } else {
            list.innerHTML = results.map((r, i) => {
                const slash = r.id.indexOf('/');
                const name = slash >= 0 ? `<span class="mc-owner">${esc(r.id.slice(0, slash + 1))}</span>${esc(r.id.slice(slash + 1))}` : esc(r.id);
                return `<li role="option" id="mcOpt${i}" aria-selected="false" data-i="${i}"><span class="mc-name">${name}</span>`
                    + (r.meta ? `<span class="mc-meta">${esc(r.meta)}</span>` : '')
                    + `<span class="mc-badge ${r.badge.kind}">${esc(r.badge.label)}</span></li>`;
            }).join('');
        }
        list.hidden = false;
        input.setAttribute('aria-expanded', 'true');
        active = -1;
    }
    async function search(q) {
        abort?.abort();
        const { v, known, ids } = await load();
        V = v;
        const local = v.matchKnown(q, known).slice(0, 4).map((e) => ({ id: e.id, entry: e, badge: v.badge(e, ids),
            meta: [v.paramsLabel(e), e.gib ? `${e.gib} GB` : ''].filter(Boolean).join(' · ') }));
        results = local;
        if (input.value.trim() === q) show();
        const ctl = abort = new AbortController();
        try {
            const lists = await Promise.all(['text-generation', 'image-text-to-text'].map(async (tag) => {
                const u = new URL('https://huggingface.co/api/models');
                for (const [k, val] of [['search', q], ['pipeline_tag', tag], ['sort', 'downloads'], ['limit', '20']]) u.searchParams.set(k, val);
                try { const got = await (await fetch(u, { signal: ctl.signal })).json(); return Array.isArray(got) ? got : []; }
                catch (e) { if (e.name === 'AbortError') throw e; return []; }
            }));
            if (ctl !== abort || input.value.trim() !== q) return;
            const seen = new Set(local.map((r) => r.id));
            const rank = { runs: 0, likely: 1, original: 2, no: 3 };
            const more = lists.flat().sort((a, b) => (b?.downloads ?? 0) - (a?.downloads ?? 0))
                .filter((m) => m?.id && !seen.has(m.id) && seen.add(m.id))
                .map((m, i) => ({ id: m.id, i, badge: v.badge({ id: m.id, tags: m.tags ?? [] }, ids),
                                  meta: m.downloads ? `${v.countLabel(m.downloads)} downloads` : '' }))
                .sort((a, b) => rank[a.badge.kind] - rank[b.badge.kind] || a.i - b.i);
            results = [...local, ...more].slice(0, 6);
            show();
        } catch (e) { /* aborted by the next keystroke */ }
    }
    // If the full read fails for a known-good model (offline, say), the
    // figure its list entry carries: /create's tile, before chat memory.
    function need({ name, gib, sub }) {
        const cards = Math.max(1, Math.ceil(gib / PER_CARD));
        return `<p class="mc-label">Graphics card memory, before chat</p>`
            + `<div class="mc-head"><b>${esc(name)}</b><span class="mc-total"><span class="mc-num">${gib.toFixed(1)}</span> GB</span></div>`
            + (sub ? `<p class="mc-sub">${esc(sub)}</p>` : '')
            + `<p class="mc-note"><b>${cards === 1 ? `One ${PER_CARD} GB card` : `About ${cards} × ${PER_CARD} GB cards`} cover${cards === 1 ? 's' : ''} it.</b> Chat memory comes on top: pick the chat length on the next page.</p>`;
    }
    const goTo = (id) => `<a class="mc-go" href="/create?model=${encodeURIComponent(id)}">Build a cluster with it →</a>`;

    // The create page's own check, here: the repo's config and file headers
    // (no weights) through the same loader (model/sources.js), sized as
    // create.js sizesOf() and render() size it at the page's defaults (the
    // longest chat length up to 16K, 12 shared prefixes), or why it cannot
    // run and what does (hf/verdict.js), as create.js refusal().
    const GIB = 2 ** 30;
    let deps = null, checking = 0;
    const loadDeps = () => deps ??= Promise.all([
        import('/model/sources.js'), import('/split.js'), import('/model/loader.js'), import('/model/budget.js'),
    ]);
    function sizeUp(man, sp, dimsFromManifest, claimCost) {
        const dims = sp.costDims(man);
        const sessions = sp.SESSIONS, slots = sp.poolSlots(sessions);
        const SN = [4, 12, 24, 48].filter((n) => n <= sp.MAX_PRIVATE_SNAPS);
        const ctxList = sp.CONTEXTS.filter((c) => !man.n_pos || c <= man.n_pos);
        const offered = ctxList.length ? ctxList : (man.n_pos > 0 ? [man.n_pos] : [sp.CONTEXTS[0]]);
        const off = dims.moe ? sp.expertsTotalBytes(dims) : 0;
        const full = off ? dimsFromManifest(man) : null;
        const t = {};
        let each = 0;
        for (const n of offered) for (const sn of SN) {
            if (full) {
                const c = claimCost(full, { ctx: n, sessions, slots, snaps: sn, offload: true });
                t[`${n}_${sn}`] = c.whole / GIB;
                each = Math.max(each, c.fixed);
            } else t[`${n}_${sn}`] = sp.modelBytes(dims, { nMax: n, snaps: sn, sessions, slots }) / GIB;
        }
        let weights = sp.endBytes(dims, 'embed') + sp.endBytes(dims, 'head') + (dims.stored?.mtp ?? 0);
        for (let i = 0; i < dims.n_layer; i++) weights += sp.blockWeightBytes(dims, { index: i });
        const chat0 = Math.max(0, sp.modelBytes(dims, { nMax: offered[0], snaps: SN[0], sessions, slots }) - weights) / GIB;
        const ctx = offered.includes(sp.DEFAULT_CTX) ? sp.DEFAULT_CTX : offered.filter((c) => c <= sp.DEFAULT_CTX).pop() ?? offered[0];
        const snaps = SN.includes(sp.SNAP_SLOTS) ? sp.SNAP_SLOTS : SN[0];
        const low = offered[0], cache = each / GIB, g = (n, sn) => t[`${n}_${sn}`];
        return {
            parts: [g(low, SN[0]) - cache - chat0, g(ctx, SN[0]) - g(low, SN[0]) + chat0, g(ctx, snaps) - g(ctx, SN[0]), cache],
            total: g(ctx, snaps), off: off / GIB, ctx, snaps, moe: !!off,
        };
    }
    async function check(id, fallback = null) {
        const mine = ++checking;
        loading(id.split('/').pop(), id);
        try {
            const [{ openSource }, sp, { dimsFromManifest }, { claimCost }] = await loadDeps();
            const source = await openSource(`hf:${id}:q8`);
            const man = await source.manifest();
            if (!sp.storedBytes(man)) throw new Error('its files could not be sized');
            const d = sizeUp(man, sp, dimsFromManifest, claimCost);
            if (mine !== checking) return;
            const warn = source.warnings.length
                ? '<p class="mc-note mc-warn"><b>⚠ Not verified.</b> This kind of model has not been compared with its reference here: it runs, but its answers may be subtly wrong.</p>' : '';
            play({ name: man.model.split('/').pop(), ...d }, { warn, go: goTo(id) });
        } catch (err) {
            if (mine !== checking) return;
            if (fallback) { result.innerHTML = need(fallback) + goTo(id); return; }
            const { v, known } = await load();
            const reasons = err.reasons ?? [err.message];
            const verdict = err.verdict ?? { title: reasons[0] ?? err.message };
            const why = [verdict.title, verdict.also].filter(Boolean)
                .map((x, i) => (i ? x : x.charAt(0).toLowerCase() + x.slice(1)).replace(/\.$/, '')).join('; ');
            const picks = v.suggest({ id, params: err.info?.params ?? null, moe: v.isMoe(err.config) }, known, 2);
            result.innerHTML = `<p class="mc-label">Can't run yet</p>`
                + `<div class="mc-head"><b>${esc(id.split('/').pop())}</b></div>`
                + `<p class="mc-note">${esc(id.split('/').pop())} can't run here yet: ${esc(why)}.</p>`
                + (picks.length ? `<p class="mc-note">These do: ${picks.map((x) =>
                    `<button type="button" class="mc-alt" data-id="${esc(x.id)}">${esc(x.name ?? x.id.split('/').pop())}</button>`).join(' ')}</p>` : '')
                // A gated repo runs once HuggingFace lets you in: /create takes a token.
                + (/401|gated|token/i.test(why) ? `<a class="mc-go" href="/create?model=${encodeURIComponent(id)}">Add a token on the create page →</a>` : '');
        }
    }

    function pick(i) {
        const r = results[i];
        if (!r) return;
        input.value = r.id;
        lift(true);
        placeCaret(document.activeElement === input);
        close();
        const e = r.entry;
        check(r.id, e ? { name: e.name, gib: e.gib,
            sub: [V?.paramsLabel(e), e.active ? 'experts wait in RAM or on disk' : ''].filter(Boolean).join(' · ') } : null);
    }
    // A suggestion under a refusal: pick that known-good model.
    result.addEventListener('click', async (ev) => {
        const alt = ev.target.closest('.mc-alt');
        if (!alt) return;
        const { v, known, ids } = await load();
        const e = known.find((k) => k.id === alt.dataset.id);
        if (!e) return;
        results = [{ id: e.id, entry: e, badge: v.badge(e, ids) }];
        pick(0);
    });

    input.addEventListener('pointerdown', takeOver);
    input.addEventListener('focus', () => { takeOver(); placeCaret(true); });
    input.addEventListener('blur', () => { if (hfManual) placeCaret(false); });
    for (const type of ['keyup', 'click', 'select']) input.addEventListener(type, () => placeCaret(document.activeElement === input));
    document.addEventListener('selectionchange', () => { if (document.activeElement === input) placeCaret(true); });
    input.addEventListener('input', () => {
        lift(input.value !== '');
        placeCaret(true);
        ++checking;
        showResult(false);
        clearTimeout(timer);
        const q = input.value.trim();
        if (!q) { close(); return; }
        timer = setTimeout(() => search(q), 200);
    });
    input.addEventListener('keydown', (e) => {
        const n = results.length;
        if (e.key === 'ArrowDown' && n) { e.preventDefault(); mark((active + 1) % n); }
        else if (e.key === 'ArrowUp' && n) { e.preventDefault(); mark((active - 1 + n) % n); }
        else if (e.key === 'Enter' && !list.hidden) { e.preventDefault(); pick(active >= 0 ? active : 0); }
        else if (e.key === 'Escape') close();
    });
    list.addEventListener('mousedown', (e) => e.preventDefault());   // keep the field focused
    list.addEventListener('click', (e) => {
        const li = e.target.closest('li[data-i]');
        if (li) pick(Number(li.dataset.i));
    });
}

// --- The list: tabs that pick what the stage shows ---
//
// Click an item (or arrow through the tabs) to show its screen. Until
// someone does, the tabs take turns on their own, each for about as long
// as its animation runs, but only while the section is on screen.

const tabs = [...document.querySelectorAll('.surface-tab')];
const items = tabs.map((t) => t.closest('.surface-item'));
let active = Math.max(0, tabs.findIndex((t) => t.getAttribute('aria-selected') === 'true'));
// A screen about to show, started from its first frame (set under Running),
// so it never shows the finished frame it was parked on while away.
let rewind = null, park = null;
// The screens share one grid cell and crossfade (site.css .is-stacked): no
// gap between them, no wait. The old one drifts the way the list moved and
// the new one glides in from the other side. Without JavaScript the first
// screen shows and the others stay hidden, as the page has them.
const screens = tabs.map((t) => document.getElementById(t.getAttribute('aria-controls')));
const stage = document.querySelector('.surface-stage');
stage?.classList.add('is-stacked');
screens.forEach((sc, j) => {
    sc.hidden = false;
    sc.classList.toggle('is-active', j === active);
    sc.inert = j !== active;
});
function select(i, focus = false) {
    if (i === active) { if (focus) tabs[i].focus(); return; }
    const down = i > active;
    const from = screens[active], to = screens[i];
    active = i;
    tabs.forEach((t, j) => {
        const on = j === i;
        t.setAttribute('aria-selected', String(on));
        t.tabIndex = on ? 0 : -1;
        items[j].classList.toggle('is-active', on);
    });
    if (focus) tabs[i].focus();
    // Every other screen: away, and out of the tab order.
    screens.forEach((sc, j) => { if (j !== i) { sc.inert = true; } });
    from.style.setProperty('--y', down ? '-6px' : '6px');
    from.style.setProperty('--s', '1');
    from.classList.remove('is-active');
    park?.(from);
    // The new one: put where it glides from, with no transition, then in.
    to.classList.add('is-set');
    to.style.setProperty('--y', down ? '8px' : '-8px');
    to.style.setProperty('--s', '.985');
    void to.offsetWidth;
    to.classList.remove('is-set');
    to.inert = false;
    to.classList.add('is-active');
    rewind?.(to);
}
let cycling = tabs.length > 1;
const DWELL = [14000, 11500, 13500, 13000];
let cycleTimer = null;
const stopCycle = () => { cycling = false; clearTimeout(cycleTimer); cycleTimer = null; };
items.forEach((item, j) => item.addEventListener('click', (e) => {
    // A link or a command inside the item is used, not a reason to switch.
    if (e.target.closest('a, code') && j === active) return;
    stopCycle();
    select(j);
}));
document.querySelector('.surface-list')?.addEventListener('keydown', (e) => {
    const n = tabs.length;
    const to = { ArrowDown: active + 1, ArrowRight: active + 1, ArrowUp: active - 1, ArrowLeft: active - 1, Home: 0, End: n - 1 }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    stopCycle();
    select((to + n) % n, true);
});

// --- Running ---

if (!('IntersectionObserver' in window)) return;
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const state = new Map(panels.map((p) => [p, { on: false, t0: 0 }]));
for (const p of panels) if (p.still != null) p.paint(p.still);

let timer = null;
const tick = () => {
    const now = performance.now();
    for (const [p, st] of state) if (st.on) p.paint(p.loop === Infinity ? now - st.t0 : (now - st.t0) % p.loop);
};
const wake = () => {
    const any = !still && !document.hidden && [...state.values()].some((st) => st.on);
    if (any && !timer) timer = setInterval(tick, FPS_MS);
    if (!any && timer) { clearInterval(timer); timer = null; }
};
// A panel runs while its screen is the one showing and the stage is in
// view. The stacked screens all share the stage's place, so it is watched
// once, and which screen shows is the tabs' business (select()).
const shownScreen = (p) => screens.find((sc) => sc.contains(p.el));
let inView = false;
const io = new IntersectionObserver(([e]) => {
    inView = e.isIntersecting;
    for (const [p, st] of state) {
        const sc = shownScreen(p);
        const on = inView && (!sc || sc.classList.contains('is-active'));
        // Each time it comes into view it starts from the beginning.
        if (on && !st.on && !still) { st.t0 = performance.now() - (p.start ?? 0); p.paint(p.start ?? 0); }
        if (!on && st.on && p.still != null) p.paint(p.still);
        st.on = on;
    }
    wake();
}, { threshold: 0.3 });
if (stage) io.observe(stage);
if (!still) rewind = (screen) => {
    if (!inView) return;
    const now = performance.now();
    for (const [p, st] of state) {
        if (!screen.contains(p.el)) continue;
        const at = p.start ?? 0;
        st.t0 = now - at; st.on = true;
        p.paint(at);
    }
    wake();
};
// The screen going holds its frame while it fades (no jump to the end).
park = (screen) => {
    for (const [p, st] of state) if (screen.contains(p.el)) st.on = false;
    wake();
};
document.addEventListener('visibilitychange', wake);

// The tabs' own turns: only while the section is in view and the page is
// shown, never with reduced motion.
const sw = document.querySelector('.surface-switch');
let swOn = false;
const turn = () => {
    clearTimeout(cycleTimer); cycleTimer = null;
    if (!cycling || still || !swOn || document.hidden) return;
    cycleTimer = setTimeout(() => { select((active + 1) % tabs.length); turn(); }, DWELL[active] ?? 10000);
};
if (sw) new IntersectionObserver(([e]) => { swOn = e.isIntersecting; turn(); }, { threshold: 0.4 }).observe(sw);
document.addEventListener('visibilitychange', turn);
})();
