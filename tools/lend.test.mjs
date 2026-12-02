// Tests web/lend.js's slider: the range it offers, the "no limit" stop past
// the top, and set() bringing a value in from elsewhere without calling back.
// The slider is pure DOM plus a callback, so four stub elements are enough.
//
//   node tools/lend.test.mjs

import { lendSlider, limitGb, MAX_GB, DEFAULT_GB } from '../web/lend.js';
import { askWelcome } from '../web/welcome.js';

let pass = 0, fail = 0;
const eq = (name, got, want) => {
    if (got === want) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`); }
};

// The least DOM lendSlider() touches: text, a width, some attributes, a class
// list, and keydown/pointer listeners it never has to receive here.
const el = () => ({
    textContent: '',
    style: {},
    attrs: {},
    classes: new Set(),
    keydown: null,
    setAttribute(k, v) { this.attrs[k] = v; },
    addEventListener(type, fn) { if (type === 'keydown') this.keydown = fn; },
    focus() {},
    getBoundingClientRect() { return { left: 0, width: 100 }; },
    classList: { add(c) { this.owner.classes.add(c); }, remove(c) { this.owner.classes.delete(c); } },
});
const wire = (opts = {}) => {
    const bar = el(), fill = el(), handle = el(), out = el();
    bar.classList.owner = bar;
    const seen = [];
    const slider = lendSlider({ bar, fill, handle, out, onChange: (gb) => seen.push(gb), ...opts });
    const key = (k) => handle.keydown({ key: k, preventDefault() {} });
    return { slider, bar, fill, handle, out, seen, key };
};

console.log('\nthe pre-join slider: 0 to MAX_GB, 0 meaning "do not lend"');
{
    const { slider, out, fill, key } = wire({ value: DEFAULT_GB });
    eq('starts at the value given', slider.value, DEFAULT_GB);
    eq('shows it', out.textContent, `${DEFAULT_GB} GB`);
    eq('fills to its share of the track', fill.style.width, `${(DEFAULT_GB / MAX_GB) * 100}%`);
    key('Home');
    eq('Home is none', slider.value, 0);
    eq('and says so', out.textContent, 'None');
    key('End');
    eq('End is the top', slider.value, MAX_GB);
    key('ArrowRight');
    eq('and does not go past it', slider.value, MAX_GB);
    key('PageDown');
    eq('PageDown steps by four', slider.value, MAX_GB - 4);
}

console.log('\nthe drawer slider: lo = 1, and one stop past the top for "no limit"');
{
    const { slider, out, handle, key } = wire({ lo: 1, open: true, value: 8 });
    eq('the top of the range is one past MAX_GB', handle.attrs['aria-valuemax'], String(MAX_GB + 1));
    eq('and the bottom is lo', handle.attrs['aria-valuemin'], '1');
    eq('starts where it was told', slider.value, 8);
    key('Home');
    eq('Home is the lowest offered, not zero', slider.value, 1);
    key('End');
    eq('End is no limit', slider.value, Infinity);
    eq('and says so', out.textContent, 'No limit');
    eq('read out as no limit too', handle.attrs['aria-valuetext'], 'no limit');
    key('ArrowLeft');
    eq('stepping back off it lands on MAX_GB', slider.value, MAX_GB);
    eq('shown in GB again', out.textContent, `${MAX_GB} GB`);
}

console.log('\nInfinity in, Infinity out');
{
    const { slider, out } = wire({ lo: 1, open: true, value: Infinity });
    eq('an unlimited starting value reaches the top stop', slider.value, Infinity);
    eq('shown as no limit', out.textContent, 'No limit');
}
{
    const { slider } = wire({ lo: 1, value: Infinity });
    eq('without `open` it clamps to MAX_GB instead', slider.value, MAX_GB);
}

console.log('\nset() brings a value in from elsewhere and does not call back');
{
    const { slider, out, seen, key } = wire({ lo: 1, open: true, value: 4 });
    slider.set(12);
    eq('the knob moves', slider.value, 12);
    eq('the label follows', out.textContent, '12 GB');
    eq('and onChange is not called', seen.length, 0);
    slider.set(Infinity);
    eq('Infinity reaches the top stop', slider.value, Infinity);
    slider.set(0);
    eq('below the lowest offered is clamped', slider.value, 1);
    key('ArrowRight');
    eq('a real change still calls back', seen.join(), '2');
}

console.log('\nlock() pins it to the low end for good');
{
    const { slider, bar, key } = wire({ value: 8 });
    slider.lock();
    eq('locked to none', slider.value, 0);
    eq('and marked', bar.classes.has('locked'), true);
    key('End');
    eq('keys do nothing after', slider.value, 0);
    slider.set(16);
    eq('nor does set()', slider.value, 0);
}

console.log('\nlimitGb reads back what the slider wrote');
eq('"8gb"', limitGb('8gb'), 8);
eq('"8 GiB"', limitGb('8 GiB'), 8);
eq('blank is no limit, reported as null', limitGb(''), null);
eq('and so is nonsense', limitGb('lots'), null);

console.log('\nIssue #41 & #53: welcome.js saved "No limit" starts at MAX_GB and cleans up cluster listener');
{
    const makeDomEl = () => {
        const listeners = new Map();
        const node = {
            textContent: '',
            hidden: false,
            disabled: false,
            open: false,
            style: { width: '', setProperty() {} },
            dataset: {},
            children: [],
            get childElementCount() { return this.children.length; },
            classList: {
                _set: new Set(),
                add(c) { this._set.add(c); },
                remove(c) { this._set.delete(c); },
                toggle(c, on) { if (on) this._set.add(c); else this._set.delete(c); },
            },
            setAttribute() {},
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

    const byId = {};
    for (const id of ['welcome', 'previewBar', 'moeRows', 'moeAdv', 'lobbyName', 'lobbyInvite',
                      'lobbyLine', 'welcomeYes', 'modelPct', 'previewCaption',
                      'lendBar', 'lendYou', 'lendHandle', 'lendOut']) {
        byId[id] = makeDomEl();
    }
    const docListeners = new Map();
    const mockDoc = {
        getElementById: (id) => byId[id],
        createElement: () => makeDomEl(),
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

    const ls = new Map([['chattorrent.welcome.v1', JSON.stringify({ v: 1, agreed: true, contribute: true, limit: '' })]]);
    const ss = new Map();
    const prev = {
        document: globalThis.document,
        location: globalThis.location,
        localStorage: globalThis.localStorage,
        sessionStorage: globalThis.sessionStorage,
        navigator: globalThis.navigator,
    };
    globalThis.document = mockDoc;
    globalThis.location = { hash: '', search: '' };
    globalThis.localStorage = { getItem: (k) => ls.get(k) ?? null, setItem: (k, v) => ls.set(k, v) };
    globalThis.sessionStorage = { getItem: (k) => ss.get(k) ?? null, setItem: (k, v) => ss.set(k, v) };
    Object.defineProperty(globalThis, 'navigator', {
        value: { gpu: { requestAdapter: async () => ({ info: { isFallbackAdapter: false } }) } },
        configurable: true,
    });
    try {
        const answerP = askWelcome();
        eq('saved "No limit" (limit: "") initializes welcome slider at MAX_GB instead of DEFAULT_GB',
            byId.lendOut.textContent, `${MAX_GB} GB`);
        let capCalls = 0;
        const clusterEv = {
            detail: {
                L: 4, peers: [], floor: 1, name: 'Public demo', crowd: [], running: false,
                full: false, people: 0, maxPeople: 16, needGb: 4, modelGb: 4, pieceGb: [1, 1, 1, 1],
                moe: null, capacity: () => { capCalls++; return 2; },
            },
        };
        mockDoc.dispatch('cluster', clusterEv);
        eq('cluster event before joining renders preview', capCalls, 1);

        byId.welcomeYes.dispatch('click');
        await answerP;
        eq('cluster listener removed on dialog close', docListeners.get('cluster')?.size ?? 0, 0);

        mockDoc.dispatch('cluster', clusterEv);
        eq('cluster events after dialog close no longer run placement math', capCalls, 1);
    } finally {
        globalThis.document = prev.document;
        globalThis.location = prev.location;
        globalThis.localStorage = prev.localStorage;
        globalThis.sessionStorage = prev.sessionStorage;
        Object.defineProperty(globalThis, 'navigator', { value: prev.navigator, configurable: true });
    }
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
