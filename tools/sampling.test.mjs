// Tests web/model/sampling.js in Node: the repetition penalties, and the
// property the mesh's greedy comparisons depend on, that with the penalties
// off the sampler is exact argmax / top-k.
//
// Pure functions with no weights and no GPU, so this always runs.
//
//   node tools/sampling.test.mjs

import { penaltyState, sampleFromLogitsRow, sampleFromCandidates, candidatesFor, clampSampling, LIMITS,
         TOPK_MAX } from '../web/model/sampling.js';

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};
const eq = (name, got, want) => ok(name, JSON.stringify(got) === JSON.stringify(want),
    `got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);

const row = (o) => { const r = new Float32Array(8); r.set(o); return r; };

console.log('\npenaltyState: counts');
{
    eq('nothing repeated says nothing at all', penaltyState([1, 2, 3]), {});
    eq('repeats are counted, singletons dropped',
        penaltyState([1, 2, 1, 3, 1, 2]).pen, [[1, 3], [2, 2]]);
    // 9 is the most repeated id in the whole context but is outside the
    // window, so it is not in the summary.
    eq('the window is the tail, not the whole context',
        penaltyState([9, 9, 9, 1, 2, 1], { window: 3 }).pen, [[1, 2]]);
    eq('top caps how many ids ride along',
        penaltyState([1, 1, 2, 2, 3, 3], { top: 2 }).pen.length, 2);
    eq('top 0 asks for no counts at all',
        penaltyState([1, 1, 2, 2], { top: 0 }).pen, undefined);
    eq('skip keeps an id out of the counts entirely',
        penaltyState([1, 1, 2, 2], { skip: [1] }).pen, [[2, 2]]);
}

console.log('\npenaltyState: the no-repeat n-gram ban');
{
    eq('off by default', penaltyState([1, 2, 3, 1, 2]).ban, undefined);
    // "1 2" occurred before and was followed by 3, so 3 is banned next.
    eq('a repeated prefix bans what followed it last time',
        penaltyState([1, 2, 3, 4, 1, 2], { ngram: 3 }).ban, [3]);
    eq('a prefix seen twice with different continuations bans both',
        penaltyState([1, 2, 3, 1, 2, 4, 1, 2], { ngram: 3 }).ban, [3, 4]);
    eq('a prefix that has never recurred bans nothing',
        penaltyState([1, 2, 3, 4, 5, 6], { ngram: 3 }).ban, undefined);
    eq('the suffix does not count as its own earlier occurrence',
        penaltyState([1, 2], { ngram: 3 }).ban, undefined);
    eq('a longer n needs a longer match',
        penaltyState([1, 2, 3, 4, 1, 2], { ngram: 4 }).ban, undefined);
    // An end-of-turn id is in the history after the first turn (wrapTurn
    // feeds `<|im_end|>` back in). Banning it would stop a long reply from
    // ending.
    eq('skip keeps eos out of the ban',
        penaltyState([7, 1, 2, 9, 7, 1, 2], { ngram: 4, skip: [9] }).ban, undefined);
    eq('…and it would be banned without skip',
        penaltyState([7, 1, 2, 9, 7, 1, 2], { ngram: 4 }).ban, [9]);
}

console.log('\nsampleFromLogitsRow: off is off');
{
    const r = row([0, 5, 1, 0, 0, 0, 0, 0]);
    eq('greedy argmax with no opts', sampleFromLogitsRow(r), 1);
    eq('greedy argmax is unmoved by a summary it was not told to use',
        sampleFromLogitsRow(r, { pen: [[1, 9]] }), 1);
    eq('rep 1.0 / freq 0 / pres 0 changes nothing',
        sampleFromLogitsRow(r, { pen: [[1, 9]], rep: 1.0, freq: 0, pres: 0 }), 1);
}

console.log('\nsampleFromLogitsRow: penalties move the pick');
{
    const r = row([0, 5, 4.5, 0, 0, 0, 0, 0]);
    eq('presence alone can hand the token to the runner-up',
        sampleFromLogitsRow(r, { pen: [[1, 1]], pres: 1 }), 2);
    eq('frequency scales with the count',
        sampleFromLogitsRow(r, { pen: [[1, 2]], freq: 0.3 }), 2);
    eq('a small frequency penalty on a single occurrence is not enough',
        sampleFromLogitsRow(r, { pen: [[1, 1]], freq: 0.3 }), 1);
    eq('the multiplicative rep penalty works',
        sampleFromLogitsRow(r, { pen: [[1, 1]], rep: 1.2 }), 2);
    eq('ban is absolute, whatever the logit says',
        sampleFromLogitsRow(r, { ban: [1] }), 2);
    eq('a banned token stays banned under sampling too',
        sampleFromLogitsRow(row([0, 100, 0, 0, 0, 0, 0, 0]),
            { ban: [1], temp: 1, topK: 1 }) !== 1, true);
}

console.log('\nsampleFromLogitsRow: the frequency penalty saturates');
{
    // Without a cap, `freq * count` in a looping reply would push every real
    // candidate down and let eos (exempt from penalties) win, ending the reply
    // mid-sentence. Token 1 leads token 2 by 5 logits. A capped penalty cannot
    // close that gap, however often token 1 has repeated.
    ok('a huge count cannot bury a token 5 logits ahead',
        sampleFromLogitsRow(row([0, 5, 0, 0, 0, 0, 0, 0]),
            { pen: [[1, 1000]], freq: 0.4 }) === 1);
    // An uncapped penalty would: 0.4 * 1000 = 400.
    ok('but a 1.5-logit gap still yields, which is the point of having one at all',
        sampleFromLogitsRow(row([0, 1.4, 0, 0, 0, 0, 0, 0]),
            { pen: [[1, 1000]], freq: 0.4 }) !== 1);
    // The presence penalty is flat and bounded by its input range, so adding
    // it keeps the total bounded.
    ok('presence still stacks on top of a saturated frequency penalty',
        sampleFromLogitsRow(row([0, 1.6, 0, 0, 0, 0, 0, 0]),
            { pen: [[1, 1000]], freq: 0.4, pres: 0.2 }) !== 1);
}

// opts arrives in a job header from any peer, and the head peer runs it.
console.log('\nclampSampling: a job cannot ask for more than LIMITS');
{
    const c = clampSampling({ temp: 1e9, topK: 99999.7, rep: -3, freq: NaN, pres: '1' });
    eq('every number is held to its range, and garbage falls back to the default',
        [c.temp, c.topK, c.rep, c.freq, c.pres],
        [LIMITS.temp[1], LIMITS.topK[1], LIMITS.rep[0], 0, 0]);
    eq('topK is a whole number', clampSampling({ topK: 3.9 }).topK, 3);
    eq('ban keeps only integer ids inside the vocabulary',
        clampSampling({ ban: [1, -1, 2.5, 8, 'x', 7] }, 8).ban, [1, 7]);
    eq('ban is capped', clampSampling({ ban: new Array(1e5).fill(0) }).ban.length, LIMITS.ban);
    eq('pen drops malformed pairs and count === 0',
        clampSampling({ pen: [[1, 2], [9, 1], [2, -1], [4, 0], 3, [3, 1]] }, 8).pen,
        [[1, 2], [3, 1]]);
    eq('pen deduplicates by token id keeping max count',
        clampSampling({ pen: [[1, 2], [2, 3], [1, 5], [1, 1], [2, 2]] }, 8).pen,
        [[1, 5], [2, 3]]);
    eq('pen is capped',
        clampSampling({ pen: Array.from({ length: 1e4 }, (_, i) => [i, 1]) }).pen.length, LIMITS.pen);
    eq('tiny positive temp below 1e-6 clamps to greedy 0',
        [clampSampling({ temp: 1e-39 }).temp, clampSampling({ temp: 5e-7 }).temp,
         clampSampling({ temp: 1e-6 }).temp],
        [0, 0, 1e-6]);

    // Duplicate pen pairs must not bypass PEN_CAP = 1.5.
    const dupPen = Array.from({ length: 64 }, () => [1, 100]);
    eq('64 duplicate pen pairs cannot bypass PEN_CAP',
        sampleFromLogitsRow(row([0, 5, 0, 0, 0, 0, 0, 0]), { pen: dupPen, freq: 0.4 }), 1);

    // Tiny positive temp and small temp on large logits must not overflow to NaN / vocab - 1.
    eq('temp=1e-39 falls back to greedy argmax (never vocab - 1)',
        sampleFromLogitsRow(row([0, 10, 1, 0, 0, 0, 0, -5]), { temp: 1e-39 }), 1);
    eq('candidatesFor treats temp=1e-39 as greedy (1 candidate)',
        candidatesFor({ temp: 1e-39 }, 100), 1);
    eq('temp=1e-6 on large logits does not overflow Float32 to vocab - 1',
        sampleFromLogitsRow(row([1000, 999, 0, 0, 0, 0, 0, -10]), { temp: 1e-6 }), 0);

    // Non-finite logits (NaN / Inf) must not poison topK or softmax, and +Infinity keeps its meaning.
    eq('NaN logit does not break topK or force vocab - 1',
        sampleFromLogitsRow(row([NaN, 5, 1, 0, 0, 0, 0, -2]), { temp: 0.7, topK: 1 }), 1);
    eq('+Infinity logit wins over finite logits (not inverted to -Infinity)',
        [sampleFromLogitsRow(row([NaN, Infinity, 3, 1, 0, 0, 0, 0]), { temp: 0 }),
         sampleFromLogitsRow(row([NaN, Infinity, 3, 1, 0, 0, 0, 0]), { temp: 0.7, topK: 2 }),
         sampleFromLogitsRow(row([NaN, Infinity, 3, 1, 0, 0, 0, 0]), { temp: 0.7 })],
        [1, 1, 1]);
    ok('multiple +Infinity logits sample only among +Infinity tokens without NaN',
        [1, 3].includes(sampleFromLogitsRow(row([0, Infinity, 5, Infinity, 0, 0, 0, 0]), { temp: 1.0 })));
    eq('all-NaN row skips banned token 0 and returns first unbanned token',
        [sampleFromLogitsRow(row([NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN]), { temp: 0, ban: [0] }),
         sampleFromLogitsRow(row([NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN]), { temp: 0.8, topK: 4, ban: [0, 1] })],
        [1, 2]);
    eq('all-NaN (unbanned) or literally-all-banned row returns token 0 cleanly',
        [sampleFromLogitsRow(row([NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN]), { temp: 0.8, topK: 4 }),
         sampleFromLogitsRow(row([1, 2, 3, 4, 5, 6, 7, 8]), { temp: 0.8, ban: [0, 1, 2, 3, 4, 5, 6, 7] })],
        [0, 0]);

    // top-k is O(vocab · k), so an unbounded k would freeze a peer.
    const V = 150_000;
    const big = new Float32Array(V);
    for (let i = 0; i < V; i++) big[i] = Math.sin(i * 12.9898) * 10;
    const t0 = performance.now();
    sampleFromLogitsRow(big, { temp: 1, topK: 99999 });
    const ms = performance.now() - t0;
    ok(`topK 99999 on a ${V}-token row is cheap (${ms.toFixed(0)} ms)`, ms < 1000);
}

console.log('\nsampleFromCandidates: the raw top-M give the full row\'s token');
{
    // The GPU hands the head only the raw top-M logits (candidatesFor), and
    // the head must pick the token the full row would. Math.random is
    // replaced by a seeded sequence, replayed for both paths.
    let seed = 12345;
    const next = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
    const real = Math.random;
    const V = 3001;                                 // not a multiple of 1024
    let cases = 0, same = 0, fellBack = 0, first = null, wrongShort = 0;
    for (let c = 0; c < 3000; c++) {
        const row = new Float32Array(V);
        // Peaky logits, like a real head: a few tall values over noise.
        for (let i = 0; i < V; i++) row[i] = (next() - 0.5) * 4;
        for (let j = 0; j < 30; j++) row[Math.floor(next() * V)] += next() * 12;
        const byValue = Array.from(row.keys()).sort((a, b) => row[b] - row[a] || a - b);
        const pick = (n, from) => Array.from({ length: n }, () => byValue[Math.floor(next() * from)]);
        const kind = c % 6;
        const opts = {
            temp: kind === 0 ? 0 : [0.3, 0.7, 1, 1.5][c % 4],
            topK: [1, 5, 40, 200][c % 4],
            rep: kind >= 2 ? 1 + next() : 1,
            freq: kind >= 3 ? next() * 2 : 0,
            pres: kind >= 3 ? next() * 2 : 0,
            // Penalized and banned ids from inside and around the top.
            pen: kind >= 2 ? pick(1 + (c % 30), 120).map((id) => [id, 1 + (c % 5)]) : undefined,
            ban: kind >= 4 ? pick(1 + (c % 8), 60) : undefined,
        };
        const M = candidatesFor(opts, V);
        if (M == null) { fellBack++; continue; }
        const top = byValue.slice(0, M);
        // The control: k candidates only, ignoring the penalized ones.
        const k = opts.temp <= 0 ? 1 : opts.topK;
        const short = byValue.slice(0, k);
        const s0 = next() * 4294967296 >>> 0;
        seed = s0; Math.random = next;
        const want = sampleFromLogitsRow(row, opts);
        seed = s0;
        const got = sampleFromCandidates(top, top.map((i) => row[i]), opts, V);
        seed = s0;
        const tooFew = sampleFromCandidates(short, short.map((i) => row[i]), opts, V);
        Math.random = real;
        cases++;
        if (got === want) same++;
        else first ??= { c, opts, got, want, M };
        if (tooFew !== want) wrongShort++;
    }
    ok(`control: with only k candidates, ${wrongShort} of ${cases} tokens differ`, wrongShort > 0);
    ok(`every one of ${cases} random rows and settings gives the same token`, same === cases,
        JSON.stringify(first));
    eq('none needed the whole row (each has a top-k or is greedy)', fellBack, 0);
    // Greedy with no penalties needs one candidate: the GPU's argmax.
    eq('greedy, no penalties: one candidate', candidatesFor({ temp: 0 }, V), 1);
    eq('top-k 40 with 3 penalized ids and 2 banned: 45',
        candidatesFor({ temp: 0.7, topK: 40, pres: 0.1, pen: [[1, 1], [2, 1], [3, 1]], ban: [4, 5] }, V), 45);
    eq('a banned id that is also penalized counts once',
        candidatesFor({ temp: 0.7, topK: 40, pres: 0.1, pen: [[1, 1]], ban: [1] }, V), 41);
    eq('penalties that are off add nothing',
        candidatesFor({ temp: 0.7, topK: 40, pen: [[1, 1], [2, 1]] }, V), 40);
    eq('temp > 0 with no top-k needs the whole row', candidatesFor({ temp: 0.7, topK: 0 }, V), null);
    eq('more than TOPK_MAX candidates needs the whole row',
        candidatesFor({ temp: 0.7, topK: 40, ban: Array.from({ length: TOPK_MAX }, (_, i) => i) }, 1e6), null);
}

console.log('\ntopP (nucleus sampling)');
{
    eq('clampSampling defaults topP to 1 and clamps [0, 1]',
        [clampSampling({}).topP, clampSampling({ topP: 0.95 }).topP,
         clampSampling({ topP: -0.5 }).topP, clampSampling({ topP: 1.5 }).topP,
         clampSampling({ topP: NaN }).topP],
        [1, 0.95, 0, 1, 1]);
    eq('candidatesFor with topK + topP still uses GPU top-M candidates',
        candidatesFor({ temp: 1.0, topK: 20, topP: 0.95 }, 248320), 20);
    eq('candidatesFor with topP only (topK=0) needs the whole row',
        candidatesFor({ temp: 1.0, topK: 0, topP: 0.95 }, 248320), null);

    // Logits [10, 8, 0, 0]: at temp=1, probs ~ [0.8808, 0.1192, ~4e-5, ~4e-5].
    // With topP = 0.5, only token 0 survives (cum = 0.8808 >= 0.5).
    const r = row([10, 8, 0, 0]);
    const real = Math.random;
    let only0 = true;
    for (const u of [0, 0.25, 0.5, 0.75, 0.999999]) {
        Math.random = () => u;
        if (sampleFromLogitsRow(r, { temp: 1, topP: 0.5 }) !== 0) only0 = false;
    }
    Math.random = real;
    ok('topP=0.5 keeps only token 0 when its probability is 0.88', only0);

    // With topP = 0.95, tokens 0 and 1 survive (0.8808 + 0.1192 = 0.9999 >= 0.95),
    // and tokens 2, 3 are excluded even at u = 0.999999.
    const seen = new Set();
    for (const u of [0, 0.5, 0.89, 0.99, 0.999999]) {
        Math.random = () => u;
        seen.add(sampleFromLogitsRow(r, { temp: 1, topP: 0.95 }));
    }
    Math.random = real;
    eq('topP=0.95 samples from {0, 1} and excludes low-mass tail {2, 3}',
        [...seen].sort((a, b) => a - b), [0, 1]);

    // sampleFromCandidates with topK + topP matches sampleFromLogitsRow bit-for-bit.
    const V = 64;
    const big = new Float32Array(V);
    for (let i = 0; i < V; i++) big[i] = Math.sin(i * 3.17) * 4;
    const byVal = Array.from({ length: V }, (_, i) => i).sort((a, b) => big[b] - big[a]);
    const opts = { temp: 0.7, topK: 20, topP: 0.8, pres: 1.5, pen: [[byVal[0], 1], [byVal[1], 2]] };
    const M = candidatesFor(opts, V);
    const top = byVal.slice(0, M);
    let match = true;
    for (const u of [0.01, 0.2, 0.5, 0.85, 0.99]) {
        Math.random = () => u;
        const want = sampleFromLogitsRow(big, opts);
        Math.random = () => u;
        const got = sampleFromCandidates(top, top.map((i) => big[i]), opts, V);
        if (got !== want) match = false;
    }
    Math.random = real;
    ok('sampleFromCandidates matches sampleFromLogitsRow with Qwen4 non-thinking preset (temp/topK/topP/pres)', match);
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
