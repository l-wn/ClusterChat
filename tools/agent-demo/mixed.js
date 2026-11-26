// The landing page's demo (site/js/landing.js) with two of its four people
// coding instead of chatting: Ben runs opencode and Mia runs Claude Code, each
// in a terminal on a machine that also lends its GPU from a browser tab.
// Same people, shares and story: Ben's share grows, Ana closes her laptop
// mid-reply, the rest carry on and Mia starts after. Scripted, never the real
// model. render(t) draws the whole scene for a time t, for render.mjs.

(() => {
const N = 32;
const MODEL_GB = 27;
const LOOP_MS = 21000;
const LEAVE_AT = 10200;
const DOWNLOAD_MS = 2300;
const PASS_MS = 1400;
const GLOW_W = 5;
const { connect, TASKS } = Term;

// As landing.js, except Ben and Mia have a terminal (`term`) for a chat.
const PEOPLE = [
    {
        name: "Ana's laptop", at: 300, range: [13, 19], lend: 3,
        q: 'Write a short poem about LAN parties.', askAt: 5400, startAt: 6000, wordMs: 240,
        a: 'Cables snake across the floor, / four towers humming by the door. / Pizza cooling, ' +
           'screens aglow, / one more round before we go. / Dawn comes creeping through the blinds, / ' +
           'still we play, and no one minds.',
    },
    {
        name: "Ben's gaming PC", at: 1500, range: [21, 32], lend: 12,
        grow: { at: 5200, to: [12, 32], ms: 4800 },
        term: { who: 'ben@pc ~/shop', tool: 'opencode', at: 4300, steps: [...connect('opencode'), ...TASKS.fix] },
    },
    {
        name: 'Lab PC 3', at: 900, range: [0, 13], lend: 8,
        q: 'Give me three causes of the First World War.', askAt: 4200, startAt: 4800, wordMs: 205,
        a: 'First, alliances: an attack on one country pulled its partners in. Second, militarism: ' +
           'the great powers had been racing to build armies and navies. Third, nationalism, which ' +
           'the assassination of Archduke Franz Ferdinand in Sarajevo set alight.',
    },
    {
        name: "Mia's desktop", at: 2200, range: [6, 21], root: 20, lend: 10,
        term: { who: 'mia@desktop ~/shop', tool: 'claude', at: 6500, steps: [...connect('claude'), ...TASKS.rename] },
    },
];
for (const p of PEOPLE) {
    if (p.term) { Term.layout(p.term); continue; }
    p.words = p.a.split(' ');
    p.endAt = p.startAt + p.words.length * p.wordMs;
}
const ANA = 0;

const CAPTIONS = [0, 4200, LEAVE_AT, LEAVE_AT + 1200];
const clamp01 = (x) => Math.max(0, Math.min(1, x));
const smooth = (x) => { const k = clamp01(x); return k * k * (3 - 2 * k); };

function holdingAt(p, i, t) {
    if (t < p.at || (i === ANA && t >= LEAVE_AT)) return null;
    const [lo, hi] = p.range;
    const root = p.root ?? Math.floor((lo + hi) / 2);
    const k = smooth((t - p.at) / DOWNLOAD_MS);
    if (!p.grow || t < p.grow.at) {
        const from = root - (root - lo) * k;
        const to = root + 1 + (hi - root - 1) * k;
        return { from, hi: to, have: to, of: hi - lo };
    }
    const g = smooth((t - p.grow.at) / p.grow.ms);
    const from = lo - (lo - p.grow.to[0]) * g;
    const to = hi + (p.grow.to[1] - hi) * g;
    return { from, hi: to, have: to, of: to - from };
}
const holds = (h, x) => h && x >= Math.ceil(h.from - 1e-6) && x < Math.floor(h.have + 1e-6);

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
    const glows = PEOPLE.map(() => wrap.appendChild(el('span', 'dglow')));
    return { wrap, cells, glows };
}
function glowAt(bar, k, x, alpha = 1) {
    const g = bar.glows[k];
    g.style.opacity = x == null ? 0 : alpha;
    if (x != null) g.style.left = `${((x - GLOW_W / 2) / N) * 100}%`;
}
// The cluster bar's slow violet wave, by hand so a frame depends only on t.
function wave(t, i) {
    const p = ((((t - i * 28) % 3200) + 3200) % 3200) / 3200;
    const a = p < 0.7 ? 0 : p < 0.8 ? (p - 0.7) / 0.1 : (1 - p) / 0.2;
    return `inset 0 0 0 40px rgba(112, 34, 214, ${(a * 0.55).toFixed(3)})`;
}

// Whether person k's request is being worked on at t: when the glow for it
// started, and how bright it is.
function working(p, k, t) {
    if (p.term) {
        const g = Term.generating(p.term, t);
        return g && { from: g.step.t0, alpha: g.alpha };
    }
    const closed = k === ANA && t >= LEAVE_AT;
    return !closed && t >= p.startAt && t < p.endAt ? { from: p.startAt, alpha: 1 } : null;
}

function start(root) {
    const $ = (sel) => root.querySelector(sel);
    const flag = $('#demoFlag');
    const captions = [...root.querySelectorAll('#demoCaptions li')];
    const cluster = cellRow('dbar-cluster');
    $('#demoCells').replaceWith(cluster.wrap);

    const frames = PEOPLE.map((p) => {
        const f = el('div', `dframe${p.term ? ' coding' : ''}`);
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
        $('#demoFrames').appendChild(f);
        const fr = { f, busy, count, pieces, shown: -1 };
        if (p.term) {
            fr.draw = Term.mount(f, p.term);
        } else {
            const body = f.appendChild(el('div', 'dframe-body'));
            fr.q = body.appendChild(el('div', 'dq', p.q));
            fr.a = body.appendChild(el('div', 'da'));
            fr.text = fr.a.appendChild(document.createTextNode(''));
            fr.caret = fr.a.appendChild(el('span', 'dcaret'));
            fr.meta = body.appendChild(el('div', 'dmeta', ''));
        }
        return fr;
    });

    const setText = (node, s) => { if (node.textContent !== s) node.textContent = s; };

    function render(t) {
        const held = PEOPLE.map((p, i) => holdingAt(p, i, t));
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

        // Each request being worked on sends a glow along the pieces, run by
        // one of the computers holding the piece it is at.
        const work = new Array(PEOPLE.length).fill(0);
        PEOPLE.forEach((p, k) => {
            const w = full ? working(p, k, t) : null;
            const x = w ? (((t - w.from + k * 350) % PASS_MS) / PASS_MS) * (N + GLOW_W) - GLOW_W / 2 : null;
            glowAt(cluster, k, x, w?.alpha);
            const at = x == null ? -1 : Math.max(0, Math.min(N - 1, Math.floor(x)));
            const holders = at < 0 ? [] : held.map((h, i) => (holds(h, at) ? i : -1)).filter((i) => i >= 0);
            const runner = holders.length ? holders[k % holders.length] : -1;
            if (runner >= 0) work[runner]++;
            frames.forEach((fr, i) => glowAt(fr.pieces, k, i === runner ? x : null, w?.alpha));
        });
        setText(flag, full ? `Running · ${lending} GPUs` : `Needs ${Math.ceil(((N - covered) / N) * MODEL_GB)} GB`);
        flag.dataset.state = full ? 'ok' : 'busy';

        frames.forEach((fr, i) => {
            const p = PEOPLE[i], h = held[i];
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
            const loading = h && t < p.at + DOWNLOAD_MS;
            setText(fr.count, closed ? 'closed' : t < p.at ? 'opening…'
                : loading ? `downloading ${Math.round(((h.have - h.from) / h.of) * 100)}%`
                : `${mine} pieces`);

            if (p.term) {
                const warn = t >= LEAVE_AT && t < LEAVE_AT + 2200 && p.term.asked < LEAVE_AT && p.term.end > LEAVE_AT;
                fr.draw(t, warn ? 'a GPU left · rerouted' : t < p.term.at ? '' : `${lending} GPUs`, warn);
                return;
            }
            fr.q.hidden = t < p.askAt;
            fr.a.hidden = t < p.startAt - 200;
            const until = closed ? Math.min(t, LEAVE_AT) : t;
            const k = until < p.startAt ? 0 : Math.min(p.words.length, Math.floor((until - p.startAt) / p.wordMs) + 1);
            if (k !== fr.shown) { fr.shown = k; fr.text.data = p.words.slice(0, k).join(' '); }
            const done = t >= p.endAt && !closed;
            fr.caret.hidden = done || closed || t < p.startAt;
            setText(fr.meta, closed ? 'Laptop closed.' : done ? `via ${lending} GPUs · ${Math.round(1000 / p.wordMs)} words/s`
                : t >= p.startAt ? 'Writing…' : '');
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
