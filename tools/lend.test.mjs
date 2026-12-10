// Tests web/lend.js's finite slider (dynamic hi, lock/unlock, dangerFrom) and
// web/welcome.js's GPU detection & cleanup wiring.
//
//   node tools/lend.test.mjs

import { lendSlider, limitGb, previewRange, MAX_GB, DEFAULT_GB } from '../web/lend.js';
import { askWelcome, allowDangerReload, consumeDangerReload } from '../web/welcome.js';
import { resetProbeCache } from '../web/gpu-detect.js';
import { webcrypto } from 'node:crypto';
import { newSecret } from '../web/room.js';
globalThis.crypto ??= webcrypto;

let pass = 0, fail = 0;
const eq = (name, got, want) => {
    if (got === want) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`); }
};

// The least DOM lendSlider() touches: text, a width, some attributes, a class
// list, and keydown/pointer listeners it never has to receive here.
const el = () => ({
    textContent: '',
    style: { setProperty(k, v) { this[k] = v; } },
    attrs: {},
    classes: new Set(),
    keydown: null,
    setAttribute(k, v) { this.attrs[k] = v; },
    removeAttribute(k) { delete this.attrs[k]; },
    addEventListener(type, fn) { if (type === 'keydown') this.keydown = fn; },
    focus() {},
    getBoundingClientRect() { return { left: 0, width: 100 }; },
    classList: {
        add(c) { this.owner.classes.add(c); },
        remove(c) { this.owner.classes.delete(c); },
        toggle(c, on) { if (on) this.owner.classes.add(c); else this.owner.classes.delete(c); },
    },
});
const wire = (opts = {}) => {
    const bar = el(), fill = el(), handle = el(), out = el();
    bar.classList.owner = bar;
    const seen = [];
    const slider = lendSlider({ bar, fill, handle, out, onChange: (gb) => seen.push(gb), ...opts });
    const key = (k) => handle.keydown({ key: k, preventDefault() {} });
    return { slider, bar, fill, handle, out, seen, key };
};

console.log('\nthe pre-join slider: 0 to finite hi, 0 meaning "do not lend"');
{
    const { slider, out, fill, key } = wire({ value: DEFAULT_GB });
    eq('starts at the value given', slider.value, DEFAULT_GB);
    eq('shows it', out.textContent, `${DEFAULT_GB} GB`);
    eq('fills to its share of the track', fill.style.width, `${(DEFAULT_GB / MAX_GB) * 100}%`);
    key('Home');
    eq('Home is none', slider.value, 0);
    eq('and says so', out.textContent, 'None');
    key('End');
    eq('End is the finite top (never Infinity)', slider.value, MAX_GB);
    key('ArrowRight');
    eq('and does not go past it', slider.value, MAX_GB);
    key('PageDown');
    eq('PageDown steps by four', slider.value, MAX_GB - 4);
}

console.log('\nthe drawer slider: lo = 1, finite dynamic hi, no "No limit" stop');
{
    const { slider, out, bar, handle, key } = wire({ lo: 1, hi: 9, dangerFrom: 9, value: 8 });
    eq('the top of the range is finite hi', handle.attrs['aria-valuemax'], '9');
    eq('and the bottom is lo', handle.attrs['aria-valuemin'], '1');
    eq('starts where it was told', slider.value, 8);
    key('Home');
    eq('Home is the lowest offered, not zero', slider.value, 1);
    key('End');
    eq('End is finite hi', slider.value, 9);
    eq('shown in GB', out.textContent, '9 GB');
    eq('not marked over-safe at safeMax', bar.classes.has('over-safe'), false);

    // Unlock Danger Zone to 12 GB while safeMax stays 9 GB.
    slider.setMax(12, { dangerFrom: 9 });
    eq('aria-valuemax updates dynamically', handle.attrs['aria-valuemax'], '12');
    eq('has-danger marker appears', bar.classes.has('has-danger'), true);
    key('End');
    eq('End reaches hardMax', slider.value, 12);
    eq('over-safe class marks values past dangerFrom', bar.classes.has('over-safe'), true);

    // Collapsing Danger Zone clamps value back to safeMax.
    slider.setMax(9, { dangerFrom: 9 });
    eq('clamps back to safeMax', slider.value, 9);
    eq('over-safe class clears', bar.classes.has('over-safe'), false);
}

console.log('\nInfinity clamps to finite hi, and lo === hi avoids NaN');
{
    const { slider } = wire({ lo: 1, hi: 6, value: Infinity });
    eq('Infinity clamps to hi', slider.value, 6);
    const single = wire({ lo: 1, hi: 1, value: 1 });
    eq('lo === hi renders 100% width without NaN', single.fill.style.width, '100%');
}

console.log('\nset() brings a value in from elsewhere and does not call back');
{
    const { slider, out, seen, key } = wire({ lo: 1, hi: 16, value: 4 });
    slider.set(12);
    eq('the knob moves', slider.value, 12);
    eq('the label follows', out.textContent, '12 GB');
    eq('and onChange is not called', seen.length, 0);
    slider.set(Infinity);
    eq('Infinity clamps to hi', slider.value, 16);
    slider.set(0);
    eq('below the lowest offered is clamped', slider.value, 1);
    key('ArrowRight');
    eq('a real change still calls back', seen.join(), '2');
}

console.log('\nlock() pins it and unlock() restores it cleanly');
{
    const { slider, bar, out, handle, key } = wire({ value: 8, hi: 12 });
    slider.lock('Pick GPU first');
    eq('locked to none', slider.value, 0);
    eq('shows custom locked label', out.textContent, 'Pick GPU first');
    eq('and marked', bar.classes.has('locked'), true);
    key('End');
    eq('keys do nothing after', slider.value, 0);
    slider.set(10);
    eq('nor does set()', slider.value, 0);
    slider.unlock(6);
    eq('unlock restores value', slider.value, 6);
    eq('unlock restores label', out.textContent, '6 GB');
    eq('removes locked class', bar.classes.has('locked'), false);
    eq('restores tabIndex', handle.tabIndex, 0);
}

console.log('\nlimitGb reads back what the slider wrote');
eq('"8gb"', limitGb('8gb'), 8);
eq('"8 GiB"', limitGb('8 GiB'), 8);
eq('blank is reported as null', limitGb(''), null);
eq('and so is nonsense', limitGb('lots'), null);

console.log('\npreviewRange places a growing claim the way the server does');
{
    // qwen3.5-4b-q8: 34 positions, a floor of two. The preview has to match
    // the server's placement: the left end first, then the right end, not
    // positions 2–3 next to the first peer.
    const L = 34, held = new Array(L).fill(0);
    const J = JSON.stringify;
    eq('the first peer starts at the left end', J(previewRange([], held, L, 2, 2)), J([0, 2]));
    eq('the second starts at the right end',
        J(previewRange([{ lo: 0, hi: 2 }], held, L, 2, 2)), J([32, 34]));
    eq('the third starts in the middle of the gap',
        J(previewRange([{ lo: 0, hi: 2 }, { lo: 32, hi: 34 }], held, L, 2, 2)), J([16, 18]));
    eq('and a second peer lending more grows left from the right end',
        J(previewRange([{ lo: 0, hi: 2 }], held, L, 2, 6)), J([28, 34]));
}

console.log('\nwelcome.js: clamps legacy saved "No limit" to safeMaxGb, locks masked browsers, cleans up cluster listener');
{
    const makeDomEl = () => {
        const listeners = new Map();
        const node = {
            textContent: '',
            hidden: false,
            disabled: false,
            open: false,
            checked: false,
            style: { width: '', setProperty(k, v) { this[k] = v; } },
            dataset: {},
            attrs: {},
            children: [],
            get childElementCount() { return this.children.length; },
            classList: {
                _set: new Set(),
                add(c) { this._set.add(c); },
                remove(c) { this._set.delete(c); },
                toggle(c, on) { if (on) this._set.add(c); else this._set.delete(c); },
                contains(c) { return this._set.has(c); },
            },
            setAttribute(k, v) { this.attrs[k] = v; },
            removeAttribute(k) { delete this.attrs[k]; },
            getBoundingClientRect() { return { left: 0, width: 100 }; },
            focus() {},
            showModal() { this.open = true; },
            close() { this.open = false; },
            replaceChildren(...c) { this.children = c; },
            append(...c) { this.children.push(...c); },
            addEventListener(type, fn, opts) {
                if (!listeners.has(type)) listeners.set(type, new Set());
                listeners.get(type).add(fn);
                opts?.signal?.addEventListener('abort', () => listeners.get(type)?.delete(fn));
            },
            dispatch(type, ev = {}) {
                for (const fn of [...(listeners.get(type) ?? [])]) fn(ev);
            },
            listenerCount(type) { return listeners.get(type)?.size ?? 0; },
        };
        return node;
    };

    const runWelcome = async ({ renderer, savedEntry, hash = `#mesh=${newSecret()}` }) => {
        resetProbeCache();
        const byId = {};
        for (const id of ['welcome', 'previewBar', 'moeRows', 'moeAdv', 'lobbyName', 'lobbyInvite',
                          'lobbyLine', 'welcomeYes', 'modelPct', 'previewCaption',
                          'lendBar', 'lendYou', 'lendHandle', 'lendOut',
                          'welcomeGpu', 'welcomeDanger', 'welcomeMax']) {
            byId[id] = makeDomEl();
        }
        const docListeners = new Map();
        const mockDoc = {
            getElementById: (id) => byId[id],
            createElement: (tag) => {
                if (tag === 'canvas') {
                    return {
                        getContext: () => ({
                            RENDERER: 0x1F01,
                            VENDOR: 0x1F00,
                            getExtension: (name) => name === 'WEBGL_debug_renderer_info'
                                ? { UNMASKED_RENDERER_WEBGL: 0x9246, UNMASKED_VENDOR_WEBGL: 0x9245 }
                                : { loseContext() {} },
                            getParameter: (p) => (p === 0x9246 || p === 0x1F01 ? renderer : 'Vendor'),
                        }),
                    };
                }
                return makeDomEl();
            },
            addEventListener(type, fn, opts) {
                if (!docListeners.has(type)) docListeners.set(type, new Set());
                docListeners.get(type).add(fn);
                opts?.signal?.addEventListener('abort', () => docListeners.get(type)?.delete(fn));
            },
            dispatch(type, ev) {
                for (const fn of [...(docListeners.get(type) ?? [])]) fn(ev);
            },
        };
        for (const n of Object.values(byId)) n.ownerDocument = mockDoc;

        const ls = new Map();
        if (savedEntry) ls.set('chattorrent.welcome.v1', JSON.stringify(savedEntry));
        const ss = new Map();
        const prev = {
            document: globalThis.document,
            location: globalThis.location,
            localStorage: globalThis.localStorage,
            sessionStorage: globalThis.sessionStorage,
            navigator: globalThis.navigator,
        };
        globalThis.document = mockDoc;
        globalThis.location = { hash, search: '' };
        globalThis.localStorage = { getItem: (k) => ls.get(k) ?? null, setItem: (k, v) => ls.set(k, v) };
        globalThis.sessionStorage = { getItem: (k) => ss.get(k) ?? null, setItem: (k, v) => ss.set(k, v) };
        Object.defineProperty(globalThis, 'navigator', {
            value: { gpu: { requestAdapter: async () => ({ info: { vendor: 'nvidia', architecture: 'ada', isFallbackAdapter: false } }) } },
            configurable: true,
        });
        try {
            const answerP = askWelcome();
            // Let async detectGpu() resolve.
            await new Promise((r) => setTimeout(r, 10));
            return { byId, docListeners, mockDoc, answerP, ls, ss, restore: () => {
                globalThis.document = prev.document;
                globalThis.location = prev.location;
                globalThis.localStorage = prev.localStorage;
                globalThis.sessionStorage = prev.sessionStorage;
                Object.defineProperty(globalThis, 'navigator', { value: prev.navigator, configurable: true });
                resetProbeCache();
            } };
        } catch (err) {
            globalThis.document = prev.document;
            globalThis.location = prev.location;
            globalThis.localStorage = prev.localStorage;
            globalThis.sessionStorage = prev.sessionStorage;
            Object.defineProperty(globalThis, 'navigator', { value: prev.navigator, configurable: true });
            resetProbeCache();
            throw err;
        }
    };

    // Case 1: Discrete RTX 4070 (12 GB -> safe 9 GB) clamps legacy saved "No limit" (limit: '') to 9 GB.
    {
        const ctx = await runWelcome({
            renderer: 'ANGLE (NVIDIA, NVIDIA GeForce RTX 4070 Direct3D11 vs_5_0 ps_5_0, D3D11)',
            savedEntry: { v: 1, agreed: true, contribute: true, limit: '' },
        });
        try {
            eq('legacy saved "No limit" clamps to detected safeMaxGb (9 GB on RTX 4070)',
                ctx.byId.lendOut.textContent, '9 GB');
            let capCalls = 0;
            const clusterEv = {
                detail: {
                    L: 4, peers: [], floor: 1, name: 'Public demo', crowd: [], running: false,
                    full: false, people: 0, maxPeople: 16, needGb: 4, modelGb: 4, pieceGb: [1, 1, 1, 1],
                    moe: null, capacity: () => { capCalls++; return 2; },
                },
            };
            ctx.mockDoc.dispatch('cluster', clusterEv);
            eq('cluster event before joining renders preview', capCalls, 1);

            ctx.byId.welcomeYes.dispatch('click');
            const answer = await ctx.answerP;
            eq('welcome resolves with finite GB limit', answer.limit, '9gb');
            eq('cluster listener removed on dialog close', ctx.docListeners.get('cluster')?.size ?? 0, 0);

            ctx.mockDoc.dispatch('cluster', clusterEv);
            eq('cluster events after dialog close no longer run placement math', capCalls, 1);
        } finally {
            ctx.restore();
        }
    }

    // Case 2: Masked browser (Firefox ", or similar") locks lending slider until tier pick, while allowing chat-only join.
    {
        const ctx = await runWelcome({
            renderer: 'ANGLE (NVIDIA, NVIDIA GeForce GTX 980 Direct3D11 vs_5_0 ps_5_0), or similar',
            savedEntry: null,
        });
        try {
            eq('masked browser locks lending slider with prompt text',
                ctx.byId.lendBar.classList.contains('locked') && ctx.byId.lendOut.textContent === 'Pick GPU first',
                true);
            eq('masked browser keeps Join and chat enabled for chat-only', ctx.byId.welcomeYes.disabled, false);
            ctx.byId.welcomeYes.dispatch('click');
            const answer = await ctx.answerP;
            eq('joining without picking GPU resolves as chat-only (contribute: false)', answer.contribute, false);
            eq('interactive join marks fromReload=false', answer.fromReload, false);
        } finally {
            ctx.restore();
        }
    }

    // Case 2b: The public demo skips the screen and joins chat-only, even
    // for a browser that lent before, and marks the tab joined so the
    // Contribute drawer's reload keeps its choice.
    {
        const ctx = await runWelcome({
            renderer: 'ANGLE (NVIDIA, NVIDIA GeForce RTX 4070 Direct3D11 vs_5_0 ps_5_0, D3D11)',
            savedEntry: { v: 1, agreed: true, contribute: true, limit: '6gb' },
            hash: '',
        });
        try {
            eq('public demo does not open the dialog', ctx.byId.welcome.open, false);
            const answer = await ctx.answerP;
            eq('public demo joins without lending', answer.contribute, false);
            eq('public demo marks the tab joined', ctx.ss.get('chattorrent:joined:public'), '1');
            const kept = JSON.parse(ctx.ls.get('chattorrent.welcome.v1'));
            eq('public demo resets the saved choice to not lending', kept.contribute, false);
            eq('public demo keeps the remembered limit', kept.limit, '6gb');
        } finally {
            ctx.restore();
        }
    }

    // Case 3: One-shot danger reload token is consumed on read.
    {
        const ss = new Map();
        const prevSS = globalThis.sessionStorage;
        globalThis.sessionStorage = {
            getItem: (k) => ss.get(k) ?? null,
            setItem: (k, v) => ss.set(k, v),
            removeItem: (k) => ss.delete(k),
        };
        try {
            allowDangerReload('gpu-a', 11);
            const first = consumeDangerReload();
            const second = consumeDangerReload();
            eq('allowDangerReload stores token read once by consumeDangerReload',
                first?.gpuKey === 'gpu-a' && first?.limitGb === 11 && second === null, true);
        } finally {
            globalThis.sessionStorage = prevSS;
        }
    }
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
