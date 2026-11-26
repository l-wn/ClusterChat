// A scripted terminal running a coding agent on a cluster, shared by the two
// demos here (agents.js, mixed.js). A terminal's script is a list of steps run
// one after another from `at`:
//   cmd   typed at the prompt          out   printed (cls: ok, dim)
//   tab   switch to the agent's tab    user  the request, typed
//   gen   the model working (ms)       say   the model's text, word by word
//   tool  a tool call it made          run   the tool running locally (ms)
//   res   a tool's output (cls: res, ok, bad, add, del)
//   wait  nothing for ms
// Everything is a function of t, so a frame depends only on its time.

window.Term = (() => {
const INVITE = "'https://clusterchat.io/chat#mesh=k7Qp…'";
const FADE_MS = 350;
const clamp01 = (x) => Math.max(0, Math.min(1, x));
const esc = (x) => x.replace(/&/g, '&amp;').replace(/</g, '&lt;');
const CARET = '<span class="tcaret"></span>';

// `clusterchat connect` in its own tab, then over to the agent's tab.
const connect = (tool, gpus = 4) => [
    { cmd: `npx clusterchat@latest connect ${INVITE}`, ms: 900 },
    { wait: 250 },
    { out: '✓ joined    clusterchat.io · lab-night', cls: 'ok' },
    { wait: 200 },
    { out: `✓ linked    ${gpus} GPUs serving · 1.2 s`, cls: 'ok' },
    { out: '✓ serving   http://127.0.0.1:4747', cls: 'ok' },
    { wait: 350 },
    { tab: tool },
];

// The tasks tools/cli.opencode.mjs benchmarks, as the agent would go about them.
const TASKS = {
    fix: [
        { user: 'Run node test.js, find the bug that makes it fail and fix it.', ms: 700 },
        { gen: 1500, first: true },
        { tool: 'Bash', arg: 'node test.js' }, { run: 400, what: 'tests' },
        { res: 'AssertionError: -1 == 5', cls: 'bad' },
        { gen: 700 },
        { say: 'add() subtracts. Fixing src/math.js.', wordMs: 120 },
        { gen: 500 },
        { tool: 'Edit', arg: 'src/math.js' },
        { res: '-   return a - b;', cls: 'del' }, { res: '+   return a + b;', cls: 'add' },
        { gen: 800 },
        { tool: 'Bash', arg: 'node test.js' }, { run: 400, what: 'tests' },
        { res: 'all tests pass', cls: 'ok' },
        { gen: 500 },
        { say: 'Fixed: add() in src/math.js used a - b. Tests pass.', wordMs: 120 },
    ],
    rename: [
        { user: 'Rename fetchUser to loadUser everywhere, then run node test.js.', ms: 700 },
        { gen: 1700, first: true },
        { tool: 'Grep', arg: 'fetchUser' }, { run: 250, what: 'grep' },
        { res: '3 files', cls: 'res' },
        { gen: 700 },
        { tool: 'Edit', arg: 'src/users.js' },
        { res: '-export function fetchUser(id) {', cls: 'del' },
        { res: '+export function loadUser(id) {', cls: 'add' },
        { gen: 650 },
        { tool: 'Edit', arg: 'src/api.js' }, { res: '2 lines changed', cls: 'res' },
        { gen: 650 },
        { tool: 'Edit', arg: 'test.js' }, { res: '2 lines changed', cls: 'res' },
        { gen: 700 },
        { tool: 'Bash', arg: 'node test.js' }, { run: 400, what: 'tests' },
        { res: 'all tests pass', cls: 'ok' },
        { gen: 500 },
        { say: 'Renamed fetchUser to loadUser in 3 files. Tests pass.', wordMs: 120 },
    ],
    add: [
        { user: 'Add clamp(x, lo, hi) to src/math.js, test it and run the tests.', ms: 700 },
        { gen: 1500, first: true },
        { tool: 'Read', arg: 'src/math.js' }, { run: 200, what: 'read' },
        { res: '7 lines', cls: 'res' },
        { gen: 1200 },
        { tool: 'Edit', arg: 'src/math.js' },
        { res: '+export function clamp(x, lo, hi) {', cls: 'add' },
        { res: '+  return Math.min(Math.max(x,lo),hi);', cls: 'add' },
        { res: '+}', cls: 'add' },
        { gen: 1000 },
        { tool: 'Edit', arg: 'test.js' },
        { res: '+assert.equal(clamp(5, 0, 3), 3);', cls: 'add' },
        { res: '+assert.equal(clamp(-1, 0, 3), 0);', cls: 'add' },
        { gen: 700 },
        { tool: 'Bash', arg: 'node test.js' }, { run: 400, what: 'tests' },
        { res: 'all tests pass', cls: 'ok' },
        { gen: 500 },
        { say: 'Added clamp() to src/math.js with two asserts. Tests pass.', wordMs: 120 },
    ],
    read: [
        { user: 'What does slugify in src/text.js return for "  Hello, World! 2024 "?', ms: 800 },
        { gen: 1600, first: true },
        { tool: 'Read', arg: 'src/text.js' }, { run: 200, what: 'read' },
        { res: '6 lines', cls: 'res' },
        { gen: 1400 },
        { say: 'It returns "hello-world-2024". The input is lower-cased and trimmed, each run of other characters becomes one dash, and dashes left at the ends are dropped.', wordMs: 150 },
    ],
};

// Give every step its [t0, t1). `slow` stretches the model's share (gen and
// say) against the typing.
function layout(term, slow = 1) {
    term.steps = term.steps.map((s) => ({ ...s }));    // TASKS are shared
    let t = term.at;
    for (const s of term.steps) {
        if (s.say) s.wordMs *= slow;
        const ms = s.ms ?? (s.gen && s.gen * slow) ?? s.run ?? s.wait ?? (s.say ? s.say.split(' ').length * s.wordMs : 0);
        s.t0 = t; s.t1 = t + ms; t = s.t1;
        if (s.tool || s.res || s.out) t += 120;      // a beat between printed lines
    }
    term.end = t;
    term.asked = term.steps.find((s) => s.user).t0;
    return term;
}

// Whether the model is working for this terminal at t, and how brightly
// its glow shows (it fades in and out at each end).
function generating(term, t) {
    for (const s of term.steps) {
        if (t >= s.t0 && t < s.t1 && (s.gen || s.say)) {
            return { alpha: Math.min(1, (t - s.t0) / FADE_MS, (s.t1 - t) / FADE_MS) * 0.6 + 0.4, step: s };
        }
    }
    return null;
}

function lines(term, t) {
    const shell = [], agent = [];
    let onAgent = false;
    for (const s of term.steps) {
        if (t < s.t0) break;
        const k = clamp01((t - s.t0) / Math.max(1, s.t1 - s.t0));
        const typing = t < s.t1;
        if (s.cmd) shell.push(['', `<span class="p">$ </span>${esc(s.cmd.slice(0, Math.ceil(s.cmd.length * k)))}${typing ? CARET : ''}`]);
        else if (s.out) shell.push([s.cls, esc(s.out)]);
        else if (s.tab) onAgent = true;
        else if (s.user) agent.push(['user', esc(s.user.slice(0, Math.ceil(s.user.length * k))) + (typing ? CARET : '')]);
        else if (s.tool) agent.push(['tool', `<b>${s.tool}</b> ${esc(s.arg)}`]);
        else if (s.res) agent.push([s.cls === 'res' || s.cls === 'ok' || s.cls === 'bad' ? `res ${s.cls}` : s.cls, esc(s.res)]);
        else if (s.say) {
            const words = s.say.split(' ');
            const n = typing ? Math.floor((t - s.t0) / s.wordMs) + 1 : words.length;
            agent.push(['say', esc(words.slice(0, n).join(' ')) + (typing ? CARET : '')]);
        }
    }
    if (t < term.at) shell.push(['', `<span class="p">$ </span>${CARET}`]);
    return { onAgent, html: (onAgent ? agent : shell).map(([c, h]) => `<div class="tl ${c}">${h}</div>`).join('') };
}

// The status line's left side: [class, text].
function status(term, t) {
    if (t < term.at) return ['', ' '];
    if (t < term.steps.find((s) => s.tab).t0) return ['', 'clusterchat'];
    if (t >= term.end) return ['done', '✓ done'];
    const s = term.steps.findLast((x) => t >= x.t0) ?? {};
    return s.gen ? ['busy', s.first ? '● reading prompt' : '● thinking']
        : s.say ? ['busy', '● writing']
        : s.run ? ['', `running ${s.what}`]
        : s.tool || s.res ? ['busy', '● thinking']
        : ['', term.tool];
}

// Build a terminal inside `parent`. The returned draw(t, right, warn) paints
// it at t, with `right` on the right of its status line.
function mount(parent, term) {
    const el = (tag, cls, text) => {
        const e = document.createElement(tag);
        if (cls) e.className = cls;
        if (text != null) e.textContent = text;
        return e;
    };
    const f = parent.appendChild(el('div', 'term'));
    const tabs = f.appendChild(el('div', 'ttabs'));
    tabs.append(el('span', 'who', term.who));
    const tabA = tabs.appendChild(el('span', 'ttab', 'connect'));
    const tabB = tabs.appendChild(el('span', 'ttab', term.tool));
    const body = f.appendChild(el('div', 'tbody'));
    const bar = f.appendChild(el('div', 'tstatus'));
    const left = bar.appendChild(el('span', 's'));
    const right = bar.appendChild(el('span', 'g'));
    let shown = '';
    return (t, rightText, warn = false) => {
        const { onAgent, html } = lines(term, t);
        tabA.classList.toggle('on', !onAgent);
        tabB.classList.toggle('on', onAgent);
        if (html !== shown) { shown = html; body.innerHTML = html; }
        body.scrollTop = body.scrollHeight;
        const [cls, text] = status(term, t);
        left.className = `s ${cls}`;
        left.textContent = text;
        right.className = `g${warn ? ' warn' : ''}`;
        right.textContent = rightText;
    };
}

return { INVITE, TASKS, connect, layout, generating, mount };
})();
