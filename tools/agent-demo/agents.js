// The coding-agent demo: four GPUs hold one model, four developers run coding
// agents on it at once, and one GPU leaves mid-task. Scripted, never the real
// model; the tasks are tools/cli.opencode.mjs's. render(t) draws the whole
// scene for a time t in the loop, so render.mjs can step it frame by frame.
// The look is the landing page's demo (site/js/landing.js, site/site.css).

(() => {
const N = 32;                   // pieces of the model shown
const MODEL_GB = 27;
const LOOP_MS = 25000;
const LEAVE_AT = 12000;         // Ana closes her laptop
const SLOW = 1.6;               // the model's share of each task, stretched against the typing
const DOWNLOAD_MS = 1600;
const PASS_MS = 1400;           // one token's trip through the pieces
const GLOW_W = 5;

// Ben's share covers Ana's, so her pieces are held twice when she goes.
const GPUS = [
    { name: "Ana's laptop", at: 200, range: [13, 19], lend: 3 },
    { name: "Ben's gaming PC", at: 650, range: [12, 32], lend: 12 },
    { name: 'Lab PC 3', at: 400, range: [0, 13], lend: 8 },
    { name: "Mia's desktop", at: 900, range: [6, 21], root: 20, lend: 10 },
];
const ANA = 0;

const { connect, TASKS } = Term;
const TERMS = [
    { who: 'sam@laptop ~/shop', tool: 'opencode', at: 2400, steps: [...connect('opencode'), ...TASKS.fix] },
    { who: 'kai@laptop ~/shop', tool: 'claude', at: 2900, steps: [...connect('claude'), ...TASKS.rename] },
    { who: 'lea@laptop ~/shop', tool: 'opencode', at: 3400, steps: [...connect('opencode'), ...TASKS.add] },
    { who: 'tom@laptop ~/shop', tool: 'claude', at: 3900, steps: [...connect('claude'), { wait: 2600 }, ...TASKS.read] },
].map((term) => Term.layout(term, SLOW));

const CAPTIONS = [0, 2400, 6000, LEAVE_AT];
const clamp01 = (x) => Math.max(0, Math.min(1, x));
const smooth = (x) => { const k = clamp01(x); return k * k * (3 - 2 * k); };

function holdingAt(p, i, t) {
    if (t < p.at || (i === ANA && t >= LEAVE_AT)) return null;
    const [lo, hi] = p.range;
    const root = p.root ?? Math.floor((lo + hi) / 2);
    const k = smooth((t - p.at) / DOWNLOAD_MS);
    const from = root - (root - lo) * k;
    const to = root + 1 + (hi - root - 1) * k;
    return { from, hi: to, of: hi - lo };
}
const holds = (h, x) => h && x >= Math.ceil(h.from - 1e-6) && x < Math.floor(h.hi + 1e-6);

function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
}

function cellRow(cls) {
    const wrap = el('div', `dbar ${cls}`);
    const row = wrap.appendChild(el('div', 'dcells'));
    const cells = Array.from({ length: N }, () => row.appendChild(el('i')));
    const glows = TERMS.map(() => wrap.appendChild(el('span', 'dglow')));
    return { wrap, cells, glows };
}
function glowAt(bar, k, x, alpha = 1) {
    const g = bar.glows[k];
    g.style.opacity = x == null ? 0 : alpha;
    if (x != null) g.style.left = `${((x - GLOW_W / 2) / N) * 100}%`;
}

// The landing page's slow violet wave over a full cluster bar, by hand so a
// frame depends only on t.
function wave(t, i) {
    const p = (((t - i * 28) % 3200) + 3200) % 3200 / 3200;
    const a = p < 0.7 ? 0 : p < 0.8 ? (p - 0.7) / 0.1 : (1 - p) / 0.2;
    return `inset 0 0 0 40px rgba(112, 34, 214, ${(a * 0.55).toFixed(3)})`;
}

function start(root) {
    const $ = (sel) => root.querySelector(sel);
    const flag = $('#demoFlag');
    const captions = [...root.querySelectorAll('#demoCaptions li')];
    const cluster = cellRow('dbar-cluster');
    $('#demoCells').replaceWith(cluster.wrap);

    const gpus = GPUS.map((p) => {
        const f = $('#gpus').appendChild(el('div', 'gpu'));
        const bar = f.appendChild(el('div', 'dframe-bar'));
        bar.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="2" y="3" width="20" height="13" rx="2"/><path d="M8 21h8M12 16v5"/></svg>';
        bar.append(el('span', '', p.name));
        const busy = bar.appendChild(el('span', 'dbusy'));
        const hold = f.appendChild(el('div', 'dframe-hold'));
        const line = hold.appendChild(el('div', 'dhold-line'));
        line.append(el('span', '', `Lending ${p.lend} GB`));
        const count = line.appendChild(el('span', '', ''));
        const pieces = cellRow('dbar-own');
        hold.appendChild(pieces.wrap);
        return { f, busy, count, pieces };
    });

    const terms = TERMS.map((term) => Term.mount($('#terms'), term));

    function render(t) {
        const held = GPUS.map((p, i) => holdingAt(p, i, t));
        const depth = new Int8Array(N);
        held.forEach((h) => { for (let x = 0; x < N; x++) if (holds(h, x)) depth[x]++; });
        const lending = held.filter(Boolean).length;
        let covered = 0;
        cluster.cells.forEach((c, x) => {
            if (depth[x]) covered++;
            const s = depth[x] ? 'held' : '';
            if (c.dataset.state !== s) c.dataset.state = s;
        });
        const full = covered === N;
        cluster.cells.forEach((c, x) => { c.style.boxShadow = full ? wave(t, x) : ''; });
        flag.textContent = full ? `Running · ${lending} GPUs` : `Needs ${Math.ceil(((N - covered) / N) * MODEL_GB)} GB`;
        flag.dataset.state = full ? 'ok' : 'busy';

        // Each agent that is generating sends a glow along the pieces, run
        // by one of the GPUs holding the piece it is at.
        const work = new Array(GPUS.length).fill(0);
        TERMS.forEach((term, k) => {
            const g = full ? Term.generating(term, t) : null;
            const x = g ? (((t - g.step.t0 + k * 350) % PASS_MS) / PASS_MS) * (N + GLOW_W) - GLOW_W / 2 : null;
            glowAt(cluster, k, x, g?.alpha);
            const at = x == null ? -1 : Math.max(0, Math.min(N - 1, Math.floor(x)));
            const holders = at < 0 ? [] : held.map((h, i) => (holds(h, at) ? i : -1)).filter((i) => i >= 0);
            const runner = holders.length ? holders[k % holders.length] : -1;
            if (runner >= 0) work[runner]++;
            gpus.forEach((fr, i) => glowAt(fr.pieces, k, i === runner ? x : null, g?.alpha));
        });

        gpus.forEach((fr, i) => {
            const p = GPUS[i], h = held[i];
            const closed = i === ANA && t >= LEAVE_AT;
            fr.f.classList.toggle('waiting', t < p.at);
            fr.f.classList.toggle('closed', closed);
            fr.busy.classList.toggle('on', work[i] > 0);
            let mine = 0;
            fr.pieces.cells.forEach((c, x) => {
                const own = holds(h, x);
                if (own) mine++;
                const s = closed ? '' : own ? 'you' : depth[x] ? 'held' : '';
                if (c.dataset.state !== s) c.dataset.state = s;
            });
            fr.count.textContent = closed ? 'closed' : t < p.at ? 'opening…'
                : t < p.at + DOWNLOAD_MS ? `downloading ${Math.round(((h.hi - h.from) / h.of) * 100)}%`
                : `${mine} pieces`;
        });

        TERMS.forEach((term, k) => {
            const warn = t >= LEAVE_AT && t < LEAVE_AT + 2200 && term.asked < LEAVE_AT && term.end > LEAVE_AT;
            terms[k](t, warn ? 'a GPU left · rerouted' : t < term.at ? '' : `${lending} GPUs`, warn);
        });

        let cap = 0;
        CAPTIONS.forEach((at, i) => { if (t >= at) cap = i; });
        captions.forEach((li, i) => li.classList.toggle('now', i === cap));
    }

    window.renderAt = render;
    window.LOOP_MS = LOOP_MS;
    const still = new URLSearchParams(location.search).get('t');
    if (still != null) { render(Number(still)); return; }
    if (navigator.webdriver) { render(0); return; }
    let t0 = null;
    const frame = (now) => {
        t0 ??= now;
        render((now - t0) % LOOP_MS);
        requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
}

start(document.getElementById('demo'));
})();
