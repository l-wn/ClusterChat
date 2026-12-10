// Tests web/recents.js: the private clusters this browser remembers.
//
//   node tools/recents.test.mjs

import { webcrypto } from 'node:crypto';
globalThis.crypto ??= webcrypto;

import { RECENTS_KEY, MAX_RECENTS, canonicalHash, loadRecents, saveRecent, removeRecent, clearRecents,
         findRecent, relativeTime } from '../web/recents.js';

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};
const eq = (name, got, want) => ok(name, JSON.stringify(got) === JSON.stringify(want),
    `got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);

class Mem {
    constructor() { this.m = new Map(); }
    getItem(k) { return this.m.has(k) ? this.m.get(k) : null; }
    setItem(k, v) { this.m.set(k, String(v)); }
    removeItem(k) { this.m.delete(k); }
}
const Throwing = { getItem() { throw new Error('blocked'); }, setItem() { throw new Error('blocked'); },
                   removeItem() { throw new Error('blocked'); } };

const S = 'AAAAAAAAAAAAAAAAAAAAAA';
const S2 = 'BBBBBBBBBBBBBBBBBBBBBB';

console.log('\ncanonicalHash');
eq('strips from', canonicalHash(`#mesh=${S}&model=qwen3.5-4b&from=Ana`), `#mesh=${S}&model=qwen3.5-4b`);
eq('keeps experts and expertVram',
    canonicalHash(`#mesh=${S}&model=qwen3.5-4b&experts=auto&expertVram=4&from=Ana`),
    `#mesh=${S}&model=qwen3.5-4b&experts=auto&expertVram=4`);
eq('adds the #', canonicalHash(`mesh=${S}`), `#mesh=${S}`);
eq('public mesh is rejected', canonicalHash(''), null);
eq('a damaged secret is rejected', canonicalHash('#mesh=short'), null);
eq('an extra parameter is rejected', canonicalHash(`#mesh=${S}&evil=1`), null);
eq('a damaged expertVram is rejected', canonicalHash(`#mesh=${S}&experts=auto&expertVram=x`), null);
eq('non-strings are rejected', canonicalHash(undefined), null);

console.log('\nsave and load');
{
    const st = new Mem();
    saveRecent({ hash: `#mesh=${S}&from=Ana`, tag: 'aaaaaa', modelName: 'Qwen3.5-4B', from: 'Ana',
                 createdByMe: true, config: { ctx: 16384, snaps: 4, chats: null, sessions: 2 } }, st, 1000);
    saveRecent({ hash: `#mesh=${S2}`, tag: 'bbbbbb', modelName: 'Other' }, st, 2000);
    let list = loadRecents(st);
    eq('newest first', list.map((e) => e.tag), ['bbbbbb', 'aaaaaa']);
    eq('hash is canonical', list[1].hash, `#mesh=${S}`);
    eq('config kept', list[1].config, { ctx: 16384, snaps: 4, chats: null, sessions: 2 });
    eq('an invitee has no config', list[0].config, null);

    saveRecent({ hash: `#mesh=${S}`, tag: 'aaaaaa', modelName: 'Qwen3.5-4B', createdByMe: false }, st, 3000);
    list = loadRecents(st);
    eq('revisit moves to the top', list.map((e) => e.tag), ['aaaaaa', 'bbbbbb']);
    eq('no duplicate', list.length, 2);
    ok('createdByMe kept', list[0].createdByMe);
    eq('config kept on revisit', list[0].config?.ctx, 16384);
    eq('from kept on revisit', list[0].from, 'Ana');
    eq('lastUsed bumped', list[0].lastUsed, 3000);
    eq('findRecent', findRecent('bbbbbb', st)?.modelName, 'Other');
    eq('findRecent misses', findRecent('cccccc', st), null);

    eq('a bad hash is not saved', saveRecent({ hash: '#nope', tag: 'cccccc' }, st).length, 2);
    eq('a bad tag is not saved', saveRecent({ hash: `#mesh=${S}`, tag: 'XYZ' }, st).length, 2);

    eq('removeRecent', removeRecent('aaaaaa', st).map((e) => e.tag), ['bbbbbb']);
    clearRecents(st);
    eq('clearRecents', loadRecents(st), []);
}
{
    const st = new Mem();
    for (let i = 0; i < MAX_RECENTS + 3; i++) {
        const secret = `${'C'.repeat(20)}${String(i).padStart(2, '0')}`;
        saveRecent({ hash: `#mesh=${secret}`, tag: i.toString(16).padStart(6, '0'), modelName: `m${i}` }, st, i);
    }
    const list = loadRecents(st);
    eq('capped', list.length, MAX_RECENTS);
    eq('keeps the newest', list[0].modelName, `m${MAX_RECENTS + 2}`);
}

console.log('\nbad storage');
{
    const st = new Mem();
    st.setItem(RECENTS_KEY, '{not json');
    eq('corrupt JSON gives []', loadRecents(st), []);
    st.setItem(RECENTS_KEY, '{"a":1}');
    eq('a non-array gives []', loadRecents(st), []);
    st.setItem(RECENTS_KEY, JSON.stringify([{ hash: '#mesh=bad', tag: 'aaaaaa' }, null,
        { hash: `#mesh=${S}`, tag: 'bbbbbb', lastUsed: 5 }]));
    eq('bad entries dropped', loadRecents(st).map((e) => e.tag), ['bbbbbb']);
    eq('throwing storage loads []', loadRecents(Throwing), []);
    eq('throwing storage saves quietly', saveRecent({ hash: `#mesh=${S}`, tag: 'aaaaaa' }, Throwing).length, 1);
    clearRecents(Throwing);
    ok('throwing storage clears quietly', true);
    eq('no storage loads []', loadRecents(null), []);
}

console.log('\nrelativeTime');
{
    const now = new Date(2026, 11, 10, 12).getTime();
    eq('just now', relativeTime(now - 30e3, now), 'just now');
    eq('minutes', relativeTime(now - 5 * 60e3, now), '5m ago');
    eq('59 minutes', relativeTime(now - 3599e3, now), '59m ago');
    eq('hours', relativeTime(now - 2 * 3600e3, now), '2h ago');
    eq('yesterday', relativeTime(now - 30 * 3600e3, now), 'Yesterday');
    eq('days', relativeTime(now - 3 * 86400e3, now), '3d ago');
    eq('a date', relativeTime(new Date(2026, 10, 12).getTime(), now), 'Nov 12');
    eq('the future is now', relativeTime(now + 1e4, now), 'just now');
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
