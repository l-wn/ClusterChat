// Tests the Runner's position arithmetic in Node, against this property:
//
//   A chain of peers covering the position line dispatches the same work as a
//   single tab, in the same order.
//
// web/chat.html runs `wte`, then blocks 0..L-1, then the final norm and the LM
// head. If a mesh of peers runs the same list in the same order, the split is
// correct: the kernels, the block code and the sampler are shared with the
// single-tab path and are checked against the oracle. What remains to test is
// which weights are bound at which cursor, which is index arithmetic and needs
// no GPU.
//
// The test uses a stub device that records the buffers each dispatch binds.
// Every weight tensor is a tagged marker, and the tag sequence a walk produces
// is compared with the single-tab one. No WebGPU, WebRTC or browser.
//
//   node tools/stage.test.mjs

import { Runner, MAX_QUEUE, MAX_SESSION_QUEUE, COALESCE_WINDOW } from '../web/model/stage.js';
import { adoptPages, freePages } from '../web/model/model.js';
import { makeMxfp4Storage, mxfp4Of } from '../web/model/kernels-dsv41.js';
import { fromF16 } from '../web/f16.js';
import { pleRingBytes, qsaStateBytes, recurrentStateBytes, replayLayerBytes, rowWidth, positions, blockRange } from '../web/split.js';
import { device, D, L, N, SINGLE, BLOCK_TENSORS, marker, weightsFor, pieceFor,
         resetTrace, takeTrace, makeGpu, DH, LAYER_TYPES, hybridWeightsFor, hybridPieceFor } from './stub-gpu.mjs';

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};
const eq = (name, got, want) => ok(name, JSON.stringify(got) === JSON.stringify(want),
    `\n        got  ${JSON.stringify(got)}\n        want ${JSON.stringify(want)}`);

// The stub device, the tiny model and the weight markers are in
// tools/stub-gpu.mjs, which tools/mesh.test.mjs also uses, so both suites
// share one definition of what a peer holding [lo, hi) has loaded.

// `idleMs: 0` throughout this suite. These tests cover the mechanics of
// eviction: which session's KV is taken, and what happens to that session. At
// the default IDLE_MS a session whose last job just ran cannot be evicted, and
// the newcomer is refused. Refusal has its own tests below ("a peer at
// capacity refuses").
const runner = (lo, hi, slots = 1) =>
    new Runner(device, D, weightsFor(lo, hi), { lo, hi, nMax: 16, tMax: 4, slots, idleMs: 0 });

// Walk a cursor from 0 to N across a chain of runners, as route.js's route()
// does: pass the job to the runner that holds the cursor. Only running blocks
// moves the cursor.
async function walk(cuts, { session = 's', T = 1, past = 0 } = {}) {
    const chain = [];
    for (let i = 0; i < cuts.length - 1; i++) chain.push(runner(cuts[i], cuts[i + 1]));

    resetTrace();
    let pos = 0, hidden = null, token;
    let hops = 0;
    while (pos < N) {
        const r = chain.find((x) => x.holds(pos));
        if (!r) throw new Error(`nobody holds position ${pos}`);
        const h = { k: 'job', s: session, pos, past, n: T, ids: Array(T).fill(1), opts: {} };
        const out = await r.run(h, hidden);
        hidden = out.hidden ?? null;
        token = out.token ?? token;
        // Where the Runner stopped, not where its range ends. A session has
        // its own cut, and after growth the two differ.
        pos = out.at;
        if (++hops > N + 2) throw new Error('the cursor stopped advancing');
    }
    return { trace: takeTrace(), token, hops };
}

// ---

console.log('\none peer holding everything: the reference trace');
{
    const { trace, hops } = await walk([0, N]);
    eq('a single peer dispatches wte, every block, norm, head', trace, SINGLE);
    eq('in one hop', hops, 1);
}

console.log('\nthe ends are positions: a peer can hold one and no blocks');
{
    const embed = runner(0, 1);
    eq('an embedding-only peer loads no blocks', embed.w.layers.length, 0);
    ok('and runs the gather', embed.embed === true && embed.head === false);

    const head = runner(N - 1, N);
    eq('a head-only peer loads no blocks', head.w.layers.length, 0);
    ok('and runs the norm and the LM head', head.head === true && head.embed === false);

    const { trace } = await walk([0, 1, N - 1, N]);
    eq('the two ends and one middle peer still reproduce it', trace, SINGLE);
}

console.log('\nevery way of cutting the line: the split must be invisible');
{
    // 2^(N-1) arrangements: each interior position is or is not a cut.
    let bad = 0, arrangements = 0, worst = 0;
    for (let mask = 0; mask < 1 << (N - 1); mask++) {
        const cuts = [0];
        for (let x = 1; x < N; x++) if (mask & (1 << (x - 1))) cuts.push(x);
        cuts.push(N);
        const { trace, hops } = await walk(cuts, { session: `s${mask}` });
        arrangements++;
        worst = Math.max(worst, hops);
        if (JSON.stringify(trace) !== JSON.stringify(SINGLE)) bad++;
    }
    ok(`every chain dispatches the single-tab list (${arrangements} arrangements, ` +
        `longest ${worst} hops)`, bad === 0, `${bad} disagreed`);
}

console.log('\nentering at an interior cursor: overlap is what this is for');
{
    // A peer holding [2, 7) that receives a job at 4 must run positions 4..6
    // (blocks 3..5), not everything it holds. Otherwise the job would re-run
    // blocks whose KV rows are already written.
    const r = runner(2, 7);
    resetTrace();
    await r.run({ k: 'job', s: 'interior', pos: 4, past: 0, n: 1, opts: {} },
        new Float32Array(D.hidden));
    eq('a cursor at 4 runs only the blocks from there on', takeTrace(), ['L3', 'L4', 'L5']);

    resetTrace();
    await r.run({ k: 'job', s: 'whole', pos: 2, past: 0, n: 1, opts: {} },
        new Float32Array(D.hidden));
    eq('and a cursor at its own lo runs all of them', takeTrace(),
        ['L1', 'L2', 'L3', 'L4', 'L5']);
}

console.log('\nthe checks that keep a stale route from being answered');
{
    const r = runner(2, 5);
    const threw = await r.run({ k: 'job', s: 'x', pos: 6, past: 0, n: 1, opts: {} },
        new Float32Array(D.hidden)).then(() => null, (e) => e.message);
    ok('a cursor outside the range is refused', /position 6 is not held here/.test(threw),
        `got ${threw}`);

    const short = await r.run({ k: 'job', s: 'y', pos: 2, past: 0, n: 2, opts: {} },
        new Float32Array(D.hidden)).then(() => null, (e) => e.message);
    ok('a payload of the wrong length is refused', /expected 16/.test(short), `got ${short}`);

    const cold = await r.run({ k: 'job', s: 'never-seen', pos: 2, past: 4, n: 1, opts: {} },
        new Float32Array(D.hidden)).then(() => null, (e) => e.message);
    ok('a session with history but no cache is refused, not answered cold',
        /no longer cached here/.test(cold), `got ${cold}`);
}

console.log('\nwarmup: entered at lo, so every position held is exercised');
{
    for (const [lo, hi, want] of [
        [0, N, SINGLE],
        [0, 1, ['wte']],
        [N - 1, N, ['norm', 'head']],
        [3, 6, ['L2', 'L3', 'L4']],
    ]) {
        resetTrace();
        await runner(lo, hi).warmup();
        eq(`warmup of [${lo}, ${hi}) touches what it holds`, takeTrace(), want);
    }
}

console.log("\nlastJobAt: a warm-up is not real traffic");
{
    // #growClaim() in engine.js reads lastJobAt to delay a growth step while
    // this peer is serving jobs. A warm-up pass, which growth itself runs,
    // must not count as a job.
    const r = runner(0, N);
    eq('a freshly built Runner has done no real work yet', r.lastJobAt, 0);
    await r.warmup();
    eq('and warming up does not count as real work', r.lastJobAt, 0);
    await r.run({ k: 'job', s: 'real', pos: 0, past: 0, n: 1, ids: [1], opts: {} }, null);
    ok('but an ordinary job does', r.lastJobAt > 0);
}

// --- append: a range loaded one position at a time ---

console.log('\nappend: filling a claim one position at a time');
{
    const r = new Runner(device, D, { layers: [] },
        { lo: 0, hi: N, have: 0, nMax: 16, tMax: 4, slots: 1, idleMs: 0 });

    ok('an empty Runner holds nothing', r.holds(0) === false);
    r.append(pieceFor(0));
    ok('and serves the embedding as soon as it lands', r.holds(0) && !r.holds(1));
    for (let p = 1; p < 4; p++) r.append(pieceFor(p));
    eq('have is the leading edge of the download', r.have, 4);
    ok('a position past it is not held yet', r.holds(4) === false);

    // A Runner loaded one position at a time must behave the same as one given
    // the same range at once.
    for (let p = 4; p < N; p++) r.append(pieceFor(p));
    resetTrace();
    await r.run({ k: 'job', s: 'g', pos: 0, past: 0, n: 1, ids: [1], opts: {} }, null);
    eq('a fully appended Runner dispatches the single-tab list', takeTrace(), SINGLE);

    // The KV cache is sized for the whole claim from the start, so an appended
    // block indexes rows that already exist and nothing is reallocated.
    eq('and its cache was allocated for the claim, not the first block',
        r.free.length + r.live.size, 1);
}

console.log('\nappend: positions arrive in order, and only in order');
{
    const r = new Runner(device, D, { layers: [] },
        { lo: 2, hi: 5, have: 2, nMax: 16, tMax: 4, slots: 1, idleMs: 0 });
    const threw = (f) => { try { f(); return null; } catch (e) { return e.message; } };

    ok('a block where a block belongs is fine', threw(() => r.append(pieceFor(2))) === null);
    ok('the embedding cannot be appended in the middle',
        /needs its tensors/.test(threw(() => r.append({ wte: marker('wte') }))));
    r.append(pieceFor(3));
    r.append(pieceFor(4));
    ok('and a full range has nothing left to take',
        /nothing left to append/.test(threw(() => r.append(pieceFor(5)))));
}

// --- growLeft/growRight/prepend: widening a claim that is being served ---

console.log('\ngrowLeft/growRight: a claim widening one position at a time');
{
    // Start in the middle of the line and grow outward in both directions, as
    // #growClaim() in engine.js does, until the whole model is held. At every
    // step, growth must add a KV block only when the new position is a block,
    // not at either end.
    const mid = Math.floor(N / 2);
    const r = new Runner(device, D, weightsFor(mid, mid + 1),
        { lo: mid, hi: mid + 1, nMax: 16, tMax: 4, slots: 1, idleMs: 0 });

    while (r.lo > 0 || r.hi < N) {
        if (r.lo > 0) {
            const addsBlock = r.lo > 1, before = r.blocks, newLo = r.lo - 1;
            const reserved = r.growLeft();
            eq('growLeft() itself never touches blocks: prepend() commits it',
                r.blocks, before);
            r.prepend(pieceFor(newLo), reserved);
            eq(`prepend onto position ${newLo} ${addsBlock ? 'adds' : 'adds no'} a block`,
                r.blocks, before + (addsBlock ? 1 : 0));
            ok(`and moved lo to ${newLo}`, r.lo === newLo);
        }
        if (r.hi < N) {
            const addsBlock = r.hi < N - 1, before = r.blocks, newPos = r.hi;
            r.growRight();
            eq(`growRight onto position ${newPos} ${addsBlock ? 'adds' : 'adds no'} a block`,
                r.blocks, before + (addsBlock ? 1 : 0));
            r.append(pieceFor(newPos));
            ok(`append moved have to ${newPos + 1}`, r.have === newPos + 1);
        }
    }

    resetTrace();
    await r.run({ k: 'job', s: 'grown', pos: 0, past: 0, n: 1, ids: [1], opts: {} }, null);
    eq('a Runner grown from the middle out dispatches the single-tab list', takeTrace(), SINGLE);
    eq('and holds every block exactly once', r.blocks, L);
}

console.log('\nthe two ends add no KV block when a claim grows into them');
{
    const r = runner(1, N - 1, 1);      // every position except the embedding and the head
    const before = r.blocks;

    r.prepend(pieceFor(0), r.growLeft());
    eq('growing into position 0 (the embedding) adds no block', r.blocks, before);
    ok('and it is now held', r.embed === true);

    r.growRight();
    r.append(pieceFor(N - 1));
    eq('growing into the head adds no block', r.blocks, before);
    ok('and it is now held', r.head === true);
}

console.log("\ngrowing must not disturb a live session's cache");
{
    // One slot with a live session, then the claim grows on both edges. Growth
    // must update the live session's frame, which is in `live`, not in `free`.
    const r = runner(2, 5, 1);
    const job = (s, past) => ({ k: 'job', s, pos: 2, past, n: 1, ids: [1], opts: {} });
    await r.run(job('live', 0), new Float32Array(D.hidden));
    ok('the session is live, not idle', r.live.has('live') && r.free.length === 0);

    const before = r.blocks;
    r.growRight();
    r.append(pieceFor(5));
    r.prepend(pieceFor(1), r.growLeft());
    eq('both edges added a block', r.blocks, before + 2);

    const after = await r.run(job('live', 1), new Float32Array(D.hidden))
        .then(() => null, (e) => e.message);
    ok('the live session survives growth on both edges', after === null, `got ${after}`);
    eq("its cache grew to match the wider claim", r.live.get('live').K.length, r.blocks);
}

// --- The cut: growth must not affect a session that is already running ---

console.log('\nwarming up must not evict a live chat');
{
    // One slot with a live session, then a block is appended. Warming the new
    // block uses its own cache, so the live session stays cached.
    const r = runner(1, 7, 1);
    r.have = 3;
    const job = (s, past) => ({ k: 'job', s, pos: 1, past, n: 1, ids: [1], opts: {} });
    await r.run(job('live', 0), new Float32Array(D.hidden));

    r.have = 4;
    await r.warmup(3);

    const after = await r.run(job('live', 1), new Float32Array(D.hidden))
        .then(() => null, (e) => e.message);
    ok('the live session survives a warm-up next to it', after === null, `got ${after}`);
    eq('and the pool still holds exactly its one session', r.live.size, 1);
}

console.log('\nthe cut: new blocks only ever serve new sessions');
{
    // A peer that claimed positions 1–6 and has downloaded up to 4. The KV
    // cache is sized for the whole claim, so growth changes only `w.layers`,
    // and setting `have` simulates a partial download, as Runner.append() does
    // when the loader fills a range step by step.
    // Four slots, so the sessions below coexist. Eviction is tested in the
    // next block.
    const r = runner(1, 7, 4);
    r.have = 4;

    const job = (s, past = 0) =>
        ({ k: 'job', s, pos: 1, past, n: 1, ids: [1], opts: {} });
    const run = async (s, past = 0, want) => {
        resetTrace();
        const out = await r.run(job(s, past), new Float32Array(D.hidden), want);
        return { at: out.at, trace: takeTrace() };
    };

    const first = await run('a');
    eq('a session runs what its peer holds when it arrives', first.trace, ['L0', 'L1', 'L2']);
    eq('and exits at the holding boundary', first.at, 4);

    // Two more blocks are loaded.
    r.have = 6;

    const again = await run('a', 1);
    eq('the same session still runs exactly those blocks', again.trace, ['L0', 'L1', 'L2']);
    eq('and still exits where it did', again.at, 4);

    const fresh = await run('b');
    eq('a new session gets the new blocks', fresh.trace, ['L0', 'L1', 'L2', 'L3', 'L4']);
    eq('and exits further along', fresh.at, 6);

    // A router asking for an earlier exit gets it, which is how a peer routes
    // around a hole at its own boundary. Asking for more than the peer holds
    // is clamped.
    const short = await run('c', 0, 3);
    eq('a shorter exit than the holding is honoured', [short.trace, short.at], [['L0', 'L1'], 3]);
    const over = await run('d', 0, 99);
    eq('one past the holding is clamped to it', over.at, 6);

    // An existing cut overrides the proposal, whether it asks for more or less.
    const later = await run('c', 1, 6);
    eq('a pinned session ignores a later proposal', [later.trace, later.at], [['L0', 'L1'], 3]);
}

console.log('\nthe cut is evicted with the KV it describes');
{
    const r = runner(1, 7);          // slots: 1, so the second session evicts the first
    r.have = 4;
    const run = async (s, past = 0) => (await r.run(
        { k: 'job', s, pos: 1, past, n: 1, ids: [1], opts: {} },
        new Float32Array(D.hidden))).at;

    eq('a session pins its cut', await run('a'), 4);
    r.have = 7;
    eq('another evicts it', await run('b'), 7);
    // 'a' is gone from both maps. A job for it with past > 0 would throw. With
    // past 0 it is a new session.
    eq('and the evicted one is a new session, not a stale cut', await run('a'), 7);
}

console.log('\nthe boundary log: the rows handed downstream, kept');
{
    const H = D.hidden;
    const job = (s, past, n, opts = {}) =>
        ({ k: 'job', s, pos: 0, past, n, ids: Array(n).fill(1), opts: {}, ...opts });

    const r = runner(0, 4, 2);       // two slots, so the sessions below coexist
    eq('a Runner that has handed nothing over holds no log', r.logs.size, 0);

    await r.run(job('a', 0, 2), null);
    // route.js looks the log up by boundary: a repair starts from a broken
    // hand-off at a boundary, and `routes` and `upstream` use the same key. A
    // log keyed by the entry cursor (0 here) could not be found.
    eq('the log is keyed by the cursor the rows leave at, not the one they arrived at',
        [...r.logs.get('a').keys()], [4]);
    eq('and its length is the rows fed so far', r.logs.get('a').get(4).len, 2);

    await r.run(job('a', 2, 3), null);
    eq('which grows with the context', r.logs.get('a').get(4).len, 5);

    // rewind() drops the tail of the enqueuer's history when a turn is cut, so
    // the next job arrives at a lower `past` and overwrites those rows in the
    // downstream KV caches. The log must shrink to match.
    await r.run(job('a', 1, 1), null);
    eq('and falls again when a job arrives at a lower past', r.logs.get('a').get(4).len, 2);

    // The stub GPU reads back zeros, so to check the offset the array is
    // filled with a marker value first, and the test checks which slice the
    // run overwrote. Writing at 0 and not at `past * hidden` would make a
    // replay feed a peer the wrong prefix.
    const log = r.logs.get('a').get(4);
    log.rows.fill(7);
    await r.run(job('a', 2, 2), null);
    ok('rows land at past * hidden',
        log.rows.subarray(0, 2 * H).every((x) => x === 7)
        && log.rows.subarray(2 * H, 4 * H).every((x) => x === 0));

    // The log grows on demand and is not allocated for all of nMax. A
    // 4096-token window would otherwise cost 84 MiB of host RAM per session
    // per boundary, even for a twenty-token chat. Growing copies into a larger
    // array, and the existing rows must be preserved, or a replay would feed a
    // peer zeros.
    const big = new Runner(device, D, weightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 1024, tMax: 4, slots: 1, idleMs: 0 });
    await big.run(job('g', 0, 4), null);
    const glog = big.logs.get('g').get(4);
    const startCap = glog.rows.length / H;
    ok('a fresh log is a chunk, not the whole window',
        startCap < 1024, `got ${startCap}`);
    glog.rows.fill(7, 0, 4 * H);          // mark the rows that must be preserved

    for (let past = 4; past < startCap + 4; past += 4) await big.run(job('g', past, 4), null);
    ok('it grew once the context passed the chunk',
        glog.rows.length / H > startCap, `still ${glog.rows.length / H}`);
    ok('and never past the window', glog.rows.length / H <= 1024);
    ok('the rows written before the growth are still there',
        glog.rows.subarray(0, 4 * H).every((x) => x === 7));
    eq('and len still counts the whole context', glog.len, startCap + 4);

    // Nothing is downstream of the head, so it keeps no log.
    const tail = runner(4, N);
    await tail.run({ k: 'job', s: 'a', pos: 4, past: 0, n: 1, opts: {} },
                   new Float32Array(H));
    eq('a peer holding the head keeps no log', tail.logs.size, 0);

    const warm = runner(0, 4);
    await warm.warmup();
    eq('and a warm-up leaves none behind', warm.logs.size, 0);

    await r.run(job('b', 0, 1), null);
    eq('two sessions on one peer keep separate logs', [...r.logs.keys()], ['a', 'b']);
}

console.log('\nthe log is evicted with the KV it describes');
{
    const r = runner(0, 4);          // slots: 1, so the second session evicts the first
    const run = (s) => r.run({ k: 'job', s, pos: 0, past: 0, n: 1, ids: [1], opts: {} }, null);

    await run('a');
    ok('a session logs what it handed over', r.logs.has('a'));
    await run('b');
    // Eviction drops the log with the frame. A replay from it would only help
    // for one hop, since the next job throws here with no cache. Dropping logs
    // with frames also bounds their memory, because `live` is capped at
    // `slots`.
    ok('and loses it with its cut when a third chat evicts it', !r.logs.has('a'));
    eq('while the session that evicted it keeps its own', [...r.logs.keys()], ['b']);
}

console.log('\nreplay: the KV is written, nothing is sampled');
{
    const H = D.hidden;
    const r = runner(0, N);
    const job = (s, past, n, opts = {}) =>
        ({ k: 'job', s, pos: 0, past, n, ids: Array(n).fill(1), opts: {}, ...opts });

    resetTrace();
    const done = await r.run(job('a', 0, 2, { replay: true }), null);
    const trace = takeTrace();

    eq('a replay reaching the end of the line advances the cursor', done.at, N);
    ok('and returns neither a token nor hidden state: the third shape route.js reads',
        done.token === undefined && done.hidden === undefined);
    // The norm and the LM head are not dispatched at all. That matmul is
    // hidden x vocab, the widest in the model, and a replay does not use its
    // output.
    eq('having dispatched no norm and no LM head', trace, ['wte', ...SINGLE.slice(1, 1 + L)]);
    eq('and it keeps no log, being the end of the line', r.logs.size, 0);

    // The replay wrote its KV rows, so an ordinary job continuing from there
    // finds a cache.
    const next = await r.run(job('a', 2, 1), null);
    eq('but the KV rows it came to write are there for the job that follows',
        next.token !== undefined, true);

    // A replay differs only at the end of the line. A middle peer must hand it
    // on, or the caches after it are not rebuilt.
    const mid = runner(0, 4);
    const on = await mid.run(job('b', 0, 2, { replay: true }), null);
    ok('a replay stopping short of the end is an ordinary job',
        on.at === 4 && on.hidden?.length === 2 * H);
    eq('and is logged like one', mid.logs.get('b').get(4).len, 2);
}

console.log('\na prefill chunk: the KV is written, nothing is sampled');
{
    const gpu = makeGpu();
    const r = new Runner(gpu.device, D, weightsFor(0, N), { lo: 0, hi: N, nMax: 64, tMax: 8, slots: 2, idleMs: 0 });
    const job = (s, past, n, extra = {}) =>
        ({ k: 'job', s, pos: 0, past, n, ids: Array(n).fill(1), ...extra });
    const reads = [];
    gpu.setFill((n) => { reads.push(n); return null; });
    gpu.resetTrace();
    const done = await r.run(job('a', 0, 8, { fill: true }), null);
    gpu.setFill(null);
    eq('a prefill chunk reaching the end of the line advances the cursor', done.at, N);
    ok('and comes back `filled`, with neither a token nor hidden state',
        done.filled === true && done.token === undefined && done.hidden === undefined);
    eq('having dispatched no norm and no LM head', gpu.takeTrace(), ['wte', ...SINGLE.slice(1, 1 + L)]);
    eq('and read nothing back', reads, []);
    const next = await r.run(job('a', 8, 3, { opts: { temp: 0 } }), null);
    ok('the job after it finds the KV rows it wrote', next.token !== undefined);

    const mid = new Runner(gpu.device, D, weightsFor(0, 4), { lo: 0, hi: 4, nMax: 64, tMax: 8, slots: 2, idleMs: 0 });
    const on = await mid.run(job('b', 0, 2, { fill: true }), null);
    ok('a prefill chunk stopping short of the end is an ordinary job',
        on.at === 4 && on.hidden?.length === 2 * D.hidden && !on.filled);
    let err = null;
    await r.run(job('c', 0, 3, { fill: true, drafts: [1, 1] }), null).catch((e) => { err = e; });
    ok('and one carrying drafts is refused', /cannot carry drafts/.test(err?.message ?? ''), err?.message);
}

console.log('\nafter a capacity refusal, the same prompt\'s next chunk is refused too, not cold');
{
    // Four pages of four tokens. Chat `a` holds three and is not idle, so
    // chat `b` gets one page and is refused for the next. Its chunk after
    // that, already sent, finds the cache behind it.
    const r = new Runner(device, D, weightsFor(0, N), { lo: 0, hi: N, nMax: 16, tMax: 4, slots: 1,
                                                        sessions: 3, pageTokens: 4, idleMs: 1e6 });
    const job = (s, past, n = 4) => ({ k: 'job', s, pos: 0, past, n, ids: Array(n).fill(1), opts: {} });
    for (let p = 0; p < 12; p += 4) await r.run(job('a', p), null);
    await r.run(job('b', 0), null);
    const err = (j) => r.run(j, null).then(() => null, (e) => e);
    const page = await err(job('b', 4));
    ok('a chunk that needs a page none is free for is refused for capacity', page?.busy === true, page?.message);
    const cold = r.counts.cold;
    const next = await err(job('b', 8));
    ok('the chunk after it is refused for capacity too', next?.busy === true, next?.message);
    eq('and not counted cold', r.counts.cold, cold);
    const other = await err(job('c', 4));
    ok('a chat with no refusal here is still cold', other && !other.busy && /no longer cached/.test(other.message),
        other?.message);
    const behind = await err(job('b', 0));
    ok('and a job of the refused chat at or below its cache is not refused for it', behind === null || !behind.busy,
        behind?.message);
}

// --- Timing: model/gpuprof.js on the job path ---

console.log('\ntiming: a profiled job dispatches exactly what an unprofiled one does');
{
    // Each level uses its own stub GPU, so the pass counts below are per run.
    const job = (s, prof) => ({ k: 'job', s, pos: 0, past: 0, n: 1, ids: [1], opts: {}, prof });
    for (const [prof, timestamps] of [[0, true], [1, true], [2, true], [1, false], [2, false]]) {
        const gpu = makeGpu({ timestamps });
        const r = new Runner(gpu.device, D, weightsFor(0, N), { lo: 0, hi: N, nMax: 16, tMax: 4, slots: 1, idleMs: 0 });
        gpu.resetTrace();
        const out = await r.run(job(`p${prof}`, prof), null);
        const what = `prof ${prof}${timestamps ? '' : ', no timestamp-query'}`;
        eq(`${what}: the single-tab list`, gpu.takeTrace(), SINGLE);
        const PH = ['queue', 'encode', 'submit', 'wait', 'copy', 'sample'];
        ok(`${what}: phases present and non-negative`,
            PH.every((p) => typeof out.phases?.[p] === 'number' && out.phases[p] >= 0)
            && out.phases.dispatches > 0, `got ${JSON.stringify(out.phases)}`);

        const dispatches = out.phases.dispatches;
        if (prof === 0) {
            ok(`${what}: no profile, one untimed pass`, out.gpu === undefined
                && gpu.passes.opened === 1 && gpu.passes.timed === 0);
        } else if (prof === 1) {
            ok(`${what}: one pass, timed only if it can be`,
                gpu.passes.opened === 1 && gpu.passes.timed === (timestamps ? 1 : 0)
                && gpu.passes.resolved === (timestamps ? 1 : 0) && out.gpu.ts === timestamps);
        } else if (timestamps) {
            ok(`${what}: one timed pass per dispatch`,
                gpu.passes.opened === dispatches && gpu.passes.timed === dispatches,
                `${JSON.stringify(gpu.passes)} for ${dispatches} dispatches`);
        } else {
            ok(`${what}: nothing to time, so the pass is not split`,
                gpu.passes.opened === 1 && gpu.passes.timed === 0);
        }

        if (prof === 2) {
            const names = Object.keys(out.gpu.kernels);
            const count = Object.values(out.gpu.kernels).reduce((a, k) => a + k.n, 0);
            eq(`${what}: every dispatch filed once`, count, dispatches);
            ok(`${what}: filed under the kind of layer it ran in`,
                names.includes('embed/gather_embed') && names.includes('full/add_inplace')
                && names.includes(`head/matmul f32 ${D.hidden}→${D.vocab}`)
                && names.includes(`head/rmsnorm ${D.hidden}`)
                && !names.some((n) => n.startsWith('head/') && n.includes('attn')),
                `got ${JSON.stringify(names)}`);
            ok(`${what}: gpu ms only when there were timestamps`,
                Object.values(out.gpu.kernels).every((k) => (k.gpuMs === null) === !timestamps
                    && k.cpuMs >= 0));
        }
    }

    // A second profiled job on the same device reuses the pool without growing
    // it, and resolves.
    const gpu = makeGpu({ timestamps: true });
    const r = new Runner(gpu.device, D, weightsFor(0, N), { lo: 0, hi: N, nMax: 16, tMax: 4, slots: 1, idleMs: 0 });
    await r.run(job('again', 2), null);
    const second = await r.run({ ...job('again', 2), past: 1 }, null);
    ok('a second profiled job on the device reads back too', second.gpu?.kernels !== undefined);
}

console.log('\ntiming: nothing is profiled that nobody is waiting on');
{
    const gpu = makeGpu({ timestamps: true });
    const r = new Runner(gpu.device, D, weightsFor(0, N), { lo: 0, hi: N, nMax: 16, tMax: 4, slots: 1, idleMs: 0 });
    const replay = await r.run({ k: 'job', s: 'rp', pos: 0, past: 0, n: 1, ids: [1], opts: {},
                                 replay: true, prof: 2 }, null);
    ok('a replay returns no profile and opens no timed pass',
        replay.gpu === undefined && gpu.passes.timed === 0);
    await r.warmup();
    ok('nor does a warm-up', gpu.passes.timed === 0);

    const mid = new Runner(gpu.device, D, weightsFor(0, 4), { lo: 0, hi: 4, nMax: 16, tMax: 4, slots: 1, idleMs: 0 });
    const out = await mid.run({ k: 'job', s: 'mid', pos: 0, past: 0, n: 1, ids: [1], opts: {} }, null);
    ok('a peer that hands on logs instead of sampling',
        out.phases.log >= 0 && out.phases.sample === undefined);
}

console.log('\nthe page pool: pages are per peer, frames are per session');
{
    // nMax 16 clamps the page to 16 tokens, so one page is one session's whole
    // window and the pool holds `slots` pages. With three frames and one page,
    // pages run out before frames do.
    const r = new Runner(device, D, weightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 16, tMax: 4, slots: 1, sessions: 3, idleMs: 0 });
    const job = (s, past, n = 1) => r.run(
        { k: 'job', s, pos: 0, past, n, ids: Array(n).fill(1), opts: {} }, null);

    eq('the pool is sized slots x pages-per-session', r.pool.nPages, 1);
    eq('a page is clamped to the window', r.pool.pageTokens, 16);
    eq('and there are more frames than pages', r.free.length, 3);

    await job('a', 0);
    eq('the first session takes the only page', r.pool.free.length, 0);
    eq('and one frame', r.free.length, 2);

    await job('b', 0);
    eq('a second session finds a free frame but no page, so it takes the page',
        [r.pool.free.length, r.live.size], [0, 1]);

    let err = null;
    await job('a', 1).catch((e) => { err = e; });
    ok('and the session whose pages went is cold, not silently answered',
        /no longer cached here/.test(err?.message ?? ''), `got ${err?.message}`);

    await r.release('b');
    eq('releasing gives the page back to the pool', r.pool.free.length, 1);
    eq('and the frame back to its own pool', r.free.length, 3);

    // A context wider than one page: two pages, and the table must list both.
    const wide = new Runner(device, D, weightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 32, tMax: 4, slots: 2, sessions: 1, pageTokens: 16, idleMs: 0 });
    eq('a wider window is more pages per session', wide.maxPages, 2);
    eq('and the pool still holds slots x that', wide.pool.nPages, 4);
    await wide.run({ k: 'job', s: 'w', pos: 0, past: 0, n: 4,
                     ids: [1, 1, 1, 1], opts: {} }, null);
    eq('a job inside the first page takes one', wide.live.get('w').owned.length, 1);
    // Fed contiguously: a job may not start past the rows the cache holds.
    for (let past = 4; past <= 20; past += 4) {
        await wide.run({ k: 'job', s: 'w', pos: 0, past, n: 4,
                         ids: [1, 1, 1, 1], opts: {} }, null);
    }
    eq('a job past the page boundary takes the next',
        wide.live.get('w').owned.length, 2);
    ok('and the two pages are distinct physical pages',
        new Set(wide.live.get('w').owned).size === 2);
}

console.log('\ncontent-addressing the pages a prompt fills');
{
    // pageTokens 16 against tMax 4: four chunks fill a page, so the hash that
    // keys a page is the one on the chunk that ends on its boundary. That is
    // the arithmetic the real cluster never exercises (there a chunk is a page)
    // and the one most likely to be got wrong.
    const r = new Runner(device, D, weightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 32, tMax: 4, slots: 2, sessions: 2, pageTokens: 16,
          idleMs: 0, peerId: 'p1' });
    // `hash` is the enqueuer's chain value; route.js checks it against the ids.
    // Here it is whatever the test says it is.
    const job = (s, past, n = 4, hash) => r.run(
        { k: 'job', s, pos: 0, past, n, ids: Array(n).fill(1), opts: {},
          ...(hash && { hash }) }, null);
    const feed = async (s, from, to, tag) => {
        for (let past = from; past < to; past += 4) {
            await job(s, past, 4, (past + 4) % 16 === 0 ? `${tag}${past + 4}` : undefined);
        }
    };

    await feed('a', 0, 12, 'h');
    eq('a page is not keyed before it is whole', r.pool.index.size, 0);
    await feed('a', 12, 16, 'h');
    eq('the chunk that ends on the boundary keys the page', r.pool.index.size, 1);
    eq('and it is counted', r.counts.indexed, 1);
    const page0 = r.live.get('a').owned[0];
    eq('under a key naming the ids, the cut and this peer',
        [...r.pool.index.keys()], [`h16:4@p1:-#0`]);
    eq('pointing at the page the session filled', r.pool.index.get('h16:4@p1:-#0'), page0);
    eq('and the reverse map agrees', r.pool.byPage[page0], 'h16:4@p1:-#0');

    // A rewind: the next job starts inside a page that is already whole, so
    // whatever the key said is no longer in there.
    await job('a', 8, 4);
    eq('a job that rewrites a whole page drops its entry', r.pool.index.size, 0);
    eq('counted as dropped, not as never indexed', r.counts.indexDropped, 1);
    eq('and the page is still the session\'s', r.live.get('a').owned[0], page0);

    // Releasing does NOT drop the entry. This is the property the whole design
    // turns on: an idle chat's pages keep their content, so a rebuild can be
    // handed them back instead of re-feeding the context.
    await feed('a', 12, 16, 'g');
    eq('the page is keyed again', r.pool.index.size, 1);
    await r.release('a');
    eq('releasing a session keeps its pages addressable', r.pool.index.size, 1);
    ok('and the page is back in the pool', r.pool.free.includes(page0));
    eq('with nobody holding it', r.pool.refs[page0], 0);

    // Taking it for another session does drop it: the bytes are about to go.
    // One page in the pool, so the second session must have that one.
    const tight = new Runner(device, D, weightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 16, tMax: 4, slots: 1, sessions: 2, idleMs: 0, peerId: 'p1' });
    const tightFeed = async (sess, tag) => {
        for (let past = 0; past < 16; past += 4) {
            await tight.run({ k: 'job', s: sess, pos: 0, past, n: 4, ids: [1, 1, 1, 1], opts: {},
                              ...(past === 12 && { hash: `${tag}16` }) }, null);
        }
    };
    await tightFeed('a', 'g');
    eq('one session, one page, one entry', tight.pool.index.size, 1);
    await tight.release('a');
    eq('still addressable after release', tight.pool.index.size, 1);
    await tightFeed('b', 'z');
    eq('but the page handed to another session holds only its entry',
        [...tight.pool.index.keys()], ['z16:4@p1:-#0']);
}

console.log('\nsharing a prefix on a hybrid checkpoint: recurrent keyframes');
{
    // A Gated DeltaNet layer has no position axis: its state folds in
    // everything fed so far, so a prefix cannot be paged out of it. What is
    // shareable is the whole state at one position — and because the state is
    // overwritten as a prompt feeds, the copy has to be taken on the way past.
    //
    // So it is taken every `snapEvery` chunks, like keyframes in a video. No
    // one has to know in advance where two prompts will diverge: a later one
    // adopts the deepest keyframe at or below its own divergence and re-feeds
    // the rest. Here snapEvery 4 against tMax 4 puts a keyframe every 16
    // tokens, which is also this Runner's page size.
    const r = new Runner(device, DH, hybridWeightsFor(0, LAYER_TYPES.length + 1),
        { lo: 0, hi: LAYER_TYPES.length + 1, nMax: 32, tMax: 4, slots: 2, sessions: 3,
          pageTokens: 16, idleMs: 0, peerId: 'p', snapEvery: 4 });
    const hashes = ['h4', 'h8', 'h12', 'h16'];
    const feed = async (id) => {
        for (let past = 0; past < 16; past += 4) {
            await r.run({ k: 'job', s: id, pos: 0, past, n: 4, ids: [1, 1, 1, 1], opts: {},
                          ...(past === 12 && { hash: 'h16' }) }, null);
        }
    };
    const probe = (id) => r.probe({ k: 'probe', s: id, pos: 0, hashes },
                                  LAYER_TYPES.length + 1);

    const bare = r.vramBytes;
    await feed('a');
    eq('the first prompt keys its pages', r.pool.index.size, 1);
    eq('and copies the state aside on the way past, unasked', r.counts.snapped, 1);
    ok('which costs one recurrent state per linear block this peer holds',
        r.vramBytes > bare, `${bare} -> ${r.vramBytes}`);

    // The point of keyframes: the *next* prompt adopts. Nothing had to ask
    // first, so no prompt pays in full to teach the peer where to copy.
    eq('so the very next prompt is offered the whole page, in chunks', probe('b'), 4);
    await r.run({ k: 'job', s: 'b', pos: 0, past: 16, n: 4, ids: [1, 1, 1, 1], opts: {},
                  adopt: 4 }, null);
    eq('and starts from it', [r.counts.adopted, r.counts.snapAdopted], [1, 1]);
    eq('with the pages the first prompt filled', r.live.get('b').owned[0],
        r.live.get('a').owned[0]);
    // A linear block demands exact continuation (#checkFed), so the seeded
    // `fed` and the restored state have to agree, or this throws.
    await r.run({ k: 'job', s: 'b', pos: 0, past: 20, n: 4, ids: [1, 1, 1, 1], opts: {} }, null);
    eq('and continues from there', r.live.get('b').owned.length, 2);
}

{
    // A prefix that diverges above the deepest keyframe is offered as far as
    // the keyframe below it, and the prompt re-feeds the rest. That is the
    // whole trade: at most `snapEvery` chunks of work instead of needing a
    // snapshot at the exact position two prompts differ.
    const r = new Runner(device, DH, hybridWeightsFor(0, LAYER_TYPES.length + 1),
        { lo: 0, hi: LAYER_TYPES.length + 1, nMax: 64, tMax: 4, slots: 2, sessions: 3,
          pageTokens: 16, idleMs: 0, peerId: 'p', snapEvery: 4 });
    // 32 tokens: two pages, so keyframes at 16 and 32.
    const feed = async (id, to) => {
        for (let past = 0; past < to; past += 4) {
            await r.run({ k: 'job', s: id, pos: 0, past, n: 4, ids: [1, 1, 1, 1], opts: {},
                          ...((past + 4) % 16 === 0 && { hash: `h${past + 4}` }) }, null);
        }
    };
    await feed('a', 32);
    eq('two keyframes, one per page boundary', r.counts.snapped, 2);

    // A prompt sharing only the first page and a bit: it offers 4 chunks, the
    // keyframe at 16, not the 8 its pages would allow.
    eq('a prefix shared only to the first keyframe is offered that far',
        r.probe({ k: 'probe', s: 'b', pos: 0, hashes: ['h4', 'h8', 'h12', 'h16', 'x20'] },
                LAYER_TYPES.length + 1), 4);
    eq('and one sharing both pages is offered both',
        r.probe({ k: 'probe', s: 'c', pos: 0,
                  hashes: ['h4', 'h8', 'h12', 'h16', 'h20', 'h24', 'h28', 'h32'] },
                LAYER_TYPES.length + 1), 8);
}

console.log('\nserving a duplicate chunk from a recent result');
for (const [label, dims, weights] of [['dense', D, weightsFor(0, 4)],
                                      ['hybrid', DH, hybridWeightsFor(0, LAYER_TYPES.length + 1)]]) {
    // Four agents with the same tool block start at once: nobody is ahead, so
    // nothing can be adopted, and every one of them would prefill the same
    // chunks. A peer keeps what each chunk produced — its pages, the recurrent
    // state after it, and the rows it handed on — under the chain hash that
    // names the whole prefix. The second session's chunk is then answered from
    // that, and runs no pass at all.
    const gpu = makeGpu();
    const hi = dims === D ? 4 : LAYER_TYPES.length + 1;
    const r = new Runner(gpu.device, dims, weights,
        // pageTokens 4 against tMax 4, as PAGE_TOKENS and T_MAX both being 64
        // makes it in production: one chunk is exactly one page, so a chunk can
        // be reused whole. A chunk narrower than a page shares one with its
        // neighbours and cannot be.
        { lo: 0, hi, nMax: 32, tMax: 4, slots: 3, sessions: 3, pageTokens: 4,
          idleMs: 0, peerId: 'p' });
    const chunk = (id, past, hash) => r.run(
        { k: 'job', s: id, pos: 0, past, n: 4, ids: [1, 1, 1, 1], opts: {}, fill: true,
          ...(hash && { hash }) }, null);
    const feed = async (id) => {
        for (let past = 0; past < 16; past += 4) await chunk(id, past, `h${past + 4}`);
    };

    await feed('a');
    const page = r.live.get('a').owned[0];
    eq(`${label}: the first session keyed a page per chunk`, r.pool.index.size, 4);
    eq(`${label}: and nothing was reused for it`, r.counts.reused, 0);

    // The same chunks again, as a second session in lockstep would send them.
    // Only the one that completes a page can be reused: the three before it do
    // not end on a page boundary, so there is nothing keyed to answer them from.
    gpu.resetTrace();
    await feed('b');
    eq(`${label}: every one of its chunks runs no pass at all`, gpu.takeTrace(), []);
    eq(`${label}: all four are counted as reused`,
        [r.counts.reused, r.counts.reusedPages], [4, 4]);
    eq(`${label}: and points at the page the first session filled`,
        r.live.get('b').owned[0], page);
    eq(`${label}: which both sessions now hold`, r.pool.refs[page], 2);
    eq(`${label}: with its blocks fed where a real pass would have left them`,
        r.live.get('b').fed.get(0), 16);

    // The next chunk continues normally, which is what proves `fed` and the
    // restored state agree: a linear_attention block refuses anything else.
    await chunk('b', 16, undefined);
    eq(`${label}: so the session continues from there`, r.live.get('b').owned.length, 5);
    ok(`${label}: and that chunk did run`, gpu.takeTrace().length > 0);
}

{
    // A recent entry is dropped before a keyframe, however badly ranked. The
    // two answer different questions, and writing one per chunk would
    // otherwise evict every keyframe within a few chunks and leave a session
    // starting later with nothing to adopt.
    const r = new Runner(device, DH, hybridWeightsFor(0, LAYER_TYPES.length + 1),
        { lo: 0, hi: LAYER_TYPES.length + 1, nMax: 64, tMax: 4, slots: 2, sessions: 2,
          pageTokens: 16, idleMs: 0, peerId: 'p', snapEvery: 1, snapSlots: 2 });
    // snapEvery 1 against pageTokens 16 and tMax 4: every page boundary is a
    // keyframe, so fill both slots with keyframes first.
    for (let past = 0; past < 32; past += 4) {
        await r.run({ k: 'job', s: 'a', pos: 0, past, n: 4, ids: [1, 1, 1, 1], opts: {},
                      fill: true, ...((past + 4) % 16 === 0 && { hash: `h${past + 4}` }) }, null);
    }
    eq('two keyframes fill the pool', [r.snaps.size, [...r.snaps.values()]
        .filter((x) => x.keyframe).length], [2, 2]);
    ok('and a third prefix cannot evict one of them',
        [...r.snaps.values()].every((x) => x.keyframe));
}

console.log('\nthe probe: how far a prefix is held, and the lease on it');
{
    // pageTokens 16 against tMax 4: four chunks fill a page, so the chunk whose
    // hash keys a page is the fourth, and a probe that answers "one page" must
    // answer "four chunks". That is the arithmetic a real cluster never
    // exercises, where a chunk is exactly a page.
    const r = new Runner(device, D, weightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 32, tMax: 4, slots: 2, sessions: 2, pageTokens: 16,
          idleMs: 0, peerId: 'p1' });
    const job = (s, past, n = 4, hash, extra = {}) => r.run(
        { k: 'job', s, pos: 0, past, n, ids: Array(n).fill(1), opts: {},
          ...(hash && { hash }), ...extra }, null);
    const feed = async (s, from, to, tag) => {
        for (let past = from; past < to; past += 4) {
            await job(s, past, 4, (past + 4) % 16 === 0 ? `${tag}${past + 4}` : undefined);
        }
    };
    // The hashes the enqueuer would send for a prompt of this many chunks.
    const hashes = (tag, chunks) => Array.from({ length: chunks },
        (_, i) => `${tag}${(i + 1) * 4}`);
    const probe = (s, hs, extra = {}) => r.probe({ k: 'probe', s, pos: 0, hashes: hs,
                                                   ...extra }, 4);

    await feed('a', 0, 16, 'h');
    eq('one page is keyed', r.pool.index.size, 1);
    const page0 = r.live.get('a').owned[0];

    eq('a probe over the chunks that filled it answers all four',
        probe('b', hashes('h', 4)), 4);
    eq('leaving the page leased, so nothing can take it', r.pool.refs[page0], 2);
    ok('and out of the pool', !r.pool.free.includes(page0));
    eq('counted', r.counts.probed, 1);

    // The run must be contiguous from page 0: a prompt resumes at one
    // position, so a gap cannot be skipped.
    eq('a probe whose first page is unknown answers 0', probe('c', hashes('z', 4)), 0);
    // Fewer chunks than fill a page is no page at all, and the answer is in
    // chunks, so it must land where a page boundary and a chunk boundary meet.
    eq('and so does one that stops short of a page boundary',
        probe('d', hashes('h', 3)), 0);
    eq('a probe answering nothing leases nothing', r.leases.size, 1);

    // The lease is what makes the window between the answer and the first
    // chunk safe. Without it #pagesFor could hand the page to another session
    // between the two, and the adopt would read a page holding someone else.
    await r.release('a');
    eq('releasing the filler leaves the lease holding the page', r.pool.refs[page0], 1);
    ok('so it is still not in the pool', !r.pool.free.includes(page0));

    // The adopt. `past` is the chunk count times tMax, which is the page count
    // times pageTokens — the same position counted two ways.
    await job('b', 16, 4, undefined, { adopt: 4 });
    eq('the adopting session got the page itself', r.live.get('b').owned[0], page0);
    eq('and the lease is consumed, leaving the frame the only holder',
        [r.pool.refs[page0], r.leases.size], [1, 0]);
    eq('counted as a page handed over', r.counts.adopted, 1);
    // Seeded to the adopted length at admission, then advanced by the job
    // itself. Without the seeding #checkFed would see a block holding nothing
    // and refuse the job as a cache that is gone.
    eq('with its blocks fed past the pages it adopted', r.live.get('b').fed.get(0), 20);
    await job('b', 20, 4);
    eq('and the session continues from there', r.live.get('b').owned.length, 2);
}

{
    // An adopt nobody promised. The header names a chunk count, never pages:
    // the pages come from the lease this peer's own probe left, so a count with
    // no lease behind it, or one longer than the lease, is refused.
    //
    // Refused for capacity, not as a cold cache: nothing repairs or rebuilds a
    // `busy`, where a cold refusal would have the enqueuer rebuild the whole
    // prefix the adopt was there to skip.
    const r = new Runner(device, D, weightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 64, tMax: 4, slots: 2, sessions: 2, pageTokens: 16,
          idleMs: 0, peerId: 'p1' });
    const fill = async (s) => {
        for (let past = 0; past < 16; past += 4) {
            await r.run({ k: 'job', s, pos: 0, past, n: 4, ids: [1, 1, 1, 1], opts: {},
                          ...(past === 12 && { hash: 'h16' }) }, null);
        }
    };
    const job = (s, past, extra = {}) => r.run(
        { k: 'job', s, pos: 0, past, n: 4, ids: [1, 1, 1, 1], opts: {}, ...extra }, null);
    await fill('a');

    let err = null;
    await job('b', 16, { adopt: 4 }).catch((e) => { err = e; });
    ok('an adopt with no lease is refused', err !== null, `${err?.message}`);
    ok('for capacity, which nothing repairs or rebuilds', err?.busy === true);
    eq('counted as a refused adopt', r.counts.adoptRefused, 1);
    ok('and the session took no frame', !r.live.has('b'));

    eq('a probe leaves a lease for one page',
        r.probe({ k: 'probe', s: 'b', pos: 0, hashes: ['h4', 'h8', 'h12', 'h16'] }, 4), 4);
    err = null;
    await job('b', 32, { adopt: 8 }).catch((e) => { err = e; });
    ok('an adopt longer than the lease is refused too', err?.busy === true, `${err?.message}`);
    ok('and the lease is left for the job that fits it', r.leases.has('b'));
}

{
    // A live session beats a probe that may never turn into a prompt. One page
    // in the pool, leased by a probe: an arriving session must still be able to
    // run, and the enqueuer that probed falls back to sending its prefix.
    const r = new Runner(device, D, weightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 16, tMax: 4, slots: 1, sessions: 2, idleMs: 0, peerId: 'p1' });
    for (let past = 0; past < 16; past += 4) {
        await r.run({ k: 'job', s: 'a', pos: 0, past, n: 4, ids: [1, 1, 1, 1], opts: {},
                      ...(past === 12 && { hash: 'h16' }) }, null);
    }
    const page = r.live.get('a').owned[0];
    await r.release('a');
    eq('the only page is in the pool', r.pool.free, [page]);
    eq('a probe takes it', r.probe({ k: 'probe', s: 'b', pos: 0,
                                     hashes: ['h4', 'h8', 'h12', 'h16'] }, 4), 4);
    eq('out of the pool', r.pool.free.length, 0);

    await r.run({ k: 'job', s: 'c', pos: 0, past: 0, n: 1, ids: [1], opts: {} }, null);
    eq('a session with nowhere else to go gets it anyway', r.live.get('c').owned[0], page);
    eq('and the lease is gone', r.leases.size, 0);
}

{
    // Two frames holding one page, and one of them rewinds into it.
    // #indexPages keeps the index honest, but nothing there stops the rows
    // being overwritten under a chat that is reading them, and #checkFed's
    // full-attention branch permits exactly that. This is the only place
    // `refs` is load-bearing rather than bookkeeping.
    const r = new Runner(device, D, weightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 32, tMax: 4, slots: 3, sessions: 3, pageTokens: 16,
          idleMs: 0, peerId: 'p1' });
    const feed = async (s, from, to, extra = {}) => {
        for (let past = from; past < to; past += 4) {
            await r.run({ k: 'job', s, pos: 0, past, n: 4, ids: [1, 1, 1, 1], opts: {},
                          ...(past + 4 === 16 && { hash: 'h16' }), ...extra }, null);
        }
    };
    await feed('a', 0, 16);
    const page = r.live.get('a').owned[0];
    eq('a probe answers from the page the first chat still holds',
        r.probe({ k: 'probe', s: 'b', pos: 0, hashes: ['h4', 'h8', 'h12', 'h16'] }, 4), 4);
    await r.run({ k: 'job', s: 'b', pos: 0, past: 16, n: 4, ids: [1, 1, 1, 1], opts: {},
                  adopt: 4 }, null);
    eq('two live frames now hold it', r.pool.refs[page], 2);

    let err = null;
    await feed('a', 8, 12).catch((e) => { err = e; });
    ok('a rewind into a page another chat holds is refused',
        err !== null && /another chat holds/.test(err.message ?? ''), `${err?.message}`);
    ok('as a cold cache, which rebuilds', !err?.busy);

    // A replay re-feeds rows from the boundary log, which are the same bytes
    // by construction, so it cannot corrupt a co-holder and is allowed.
    err = null;
    await feed('a', 8, 12, { replay: true }).catch((e) => { err = e; });
    eq('where a replay of the same rows is not', err, null);

    // And once the co-holder lets go, the rewind is fine again.
    await r.release('b');
    eq('the page is held once more', r.pool.refs[page], 1);
    err = null;
    await feed('a', 8, 12).catch((e) => { err = e; });
    eq('so the rewind goes through', err, null);
}

{
    // A speculating session must not adopt a page a plain prompt filled.
    // #mtpCache hands the draft head the trunk's page table, so physical page
    // `p` addresses the draft head's rows at slot `p` too, and a page filled
    // without the draft head holds nothing there. A hit-rate filter rather
    // than a correctness one, but it belongs in the key either way.
    const gpu = makeGpu();
    const { marker: mk } = await import('./stub-gpu.mjs');
    const r = new Runner(gpu.device, { ...D, mtp: { file: 'mtp.bin', draftVocab: 20 } },
        weightsFor(0, 4), { lo: 0, hi: 4, nMax: 32, tMax: 4, slots: 2, sessions: 2,
                            pageTokens: 16, idleMs: 0, peerId: 'p1' });
    r.attachMtp({ ...Object.fromEntries(['input_layernorm', 'q_proj', 'k_proj', 'v_proj',
        'o_proj', 'post_attention_layernorm', 'gate_proj', 'up_proj', 'down_proj', 'enorm',
        'hnorm', 'fc_e', 'fc_h', 'mtp_norm', 'embed_draft', 'head_draft']
        .map((n) => [n, mk('M')])), kind: 'full_attention', draftVocab: 20, bytes: 5000 });
    for (let past = 0; past < 16; past += 4) {
        await r.run({ k: 'job', s: 'a', pos: 0, past, n: 4, ids: [1, 1, 1, 1], opts: {},
                      ...(past === 12 && { hash: 'h16' }) }, null);
    }
    const hashes = ['h4', 'h8', 'h12', 'h16'];
    eq('a plain prompt adopts it', r.probe({ k: 'probe', s: 'b', pos: 0, hashes }, 4), 4);
    eq('and a speculating one does not',
        r.probe({ k: 'probe', s: 'c', pos: 0, hashes, mtp: true }, 4), 0);

}

{
    // The other way round, which is the half a live run found missing: a
    // speculating prompt keys its pages apart, so only a probe that says it
    // speculates too can find them. A probe that leaves the flag off looks up
    // a key nothing ever wrote, and then no prefix is ever shared on a cluster
    // whose clients all speculate — which is every clusterchat CLI client,
    // since cli/bin.js's sampling sets `spec: true` with no way to turn it off.
    const gpu = makeGpu();
    const { marker: mk } = await import('./stub-gpu.mjs');
    const r = new Runner(gpu.device, { ...D, mtp: { file: 'mtp.bin', draftVocab: 20 } },
        weightsFor(0, 4), { lo: 0, hi: 4, nMax: 32, tMax: 4, slots: 2, sessions: 2,
                            pageTokens: 16, idleMs: 0, peerId: 'p1' });
    r.attachMtp({ ...Object.fromEntries(['input_layernorm', 'q_proj', 'k_proj', 'v_proj',
        'o_proj', 'post_attention_layernorm', 'gate_proj', 'up_proj', 'down_proj', 'enorm',
        'hnorm', 'fc_e', 'fc_h', 'mtp_norm', 'embed_draft', 'head_draft']
        .map((n) => [n, mk('M')])), kind: 'full_attention', draftVocab: 20, bytes: 5000 });
    for (let past = 0; past < 16; past += 4) {
        await r.run({ k: 'job', s: 'a', pos: 0, past, n: 4, ids: [1, 1, 1, 1], opts: {},
                      mtp: true, ...(past === 12 && { hash: 'm16' }) }, null);
    }
    const hashes = ['m4', 'm8', 'm12', 'm16'];
    eq('a speculating prompt adopts what a speculating prompt filled',
        r.probe({ k: 'probe', s: 'b', pos: 0, hashes, mtp: true }, 4), 4);
    eq('and a plain one does not', r.probe({ k: 'probe', s: 'c', pos: 0, hashes }, 4), 0);
}

{
    // The free list is a queue, not a stack. A stack would hand out the page a
    // chat just released first, which is exactly the hot shared prefix, and the
    // index would be destroyed as fast as it was filled.
    // Three pages and three sessions, so the pool is empty before anything is
    // released: every page that comes back was released, and the order is the
    // only thing under test.
    const r = new Runner(device, D, weightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 16, tMax: 4, slots: 3, sessions: 3, idleMs: 0 });
    const job = (s) => r.run({ k: 'job', s, pos: 0, past: 0, n: 1, ids: [1], opts: {} }, null);
    await job('a'); await job('b'); await job('c');
    eq('the pool is empty', r.pool.free.length, 0);
    const [pa, pb] = [r.live.get('a').owned[0], r.live.get('b').owned[0]];
    await r.release('a');
    await r.release('b');                    // freed after a, so it waits longer
    await job('d');
    eq('the page freed longest ago comes back first', r.live.get('d').owned[0], pa);
    await job('e');
    eq('then the next oldest', r.live.get('e').owned[0], pb);
}

{
    // Refcounts: two frames can hold one page, and it goes back to the pool
    // once, when the last of them lets go. adoptPages is the primitive the read
    // side uses; this is where the primitive itself is checked.
    const r = new Runner(device, D, weightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 16, tMax: 4, slots: 2, sessions: 2, idleMs: 0 });
    await r.run({ k: 'job', s: 'a', pos: 0, past: 0, n: 1, ids: [1], opts: {} }, null);
    const frame = r.live.get('a'), page = frame.owned[0];
    const other = r.free[0];
    ok('adopting a page another frame holds', adoptPages(device, r.pool, other, [page]));
    eq('leaves both holding it', r.pool.refs[page], 2);
    ok('and it is not in the pool', !r.pool.free.includes(page));
    eq('with the same physical page in both tables', other.owned, [page]);

    freePages(r.pool, other);
    eq('one letting go is not enough', r.pool.refs[page], 1);
    ok('so it stays out of the pool', !r.pool.free.includes(page));
    freePages(r.pool, frame);
    eq('the last one gives it back', r.pool.refs[page], 0);
    eq('exactly once', r.pool.free.filter((x) => x === page).length, 1);
    eq('and the pool is whole again', new Set(r.pool.free).size, r.pool.nPages);

    // A page nobody holds is adopted straight off the free list.
    const back = r.free[1] ?? r.free[0];
    back.owned.length = 0;
    ok('adopting a free page', adoptPages(device, r.pool, back, [page]));
    ok('takes it out of the pool', !r.pool.free.includes(page));
    eq('so refs > 0 and "not free" stay the same statement', r.pool.refs[page], 1);
    ok('a page out of range is refused whole', !adoptPages(device, r.pool, r.free[0] ?? back,
                                                          [0, r.pool.nPages + 5]));
}

{
    // A hop that crosses no block writes no KV at all: a head-only or
    // embedding-only claim has an empty pool. Its append test passes vacuously,
    // so without this guard it would key a page holding nothing, and the
    // symmetry the read side depends on would be false on any mesh whose last
    // hop is the head.
    const head = new Runner(device, D, weightsFor(N - 1, N),
        { lo: N - 1, hi: N, nMax: 16, tMax: 4, slots: 1, idleMs: 0, peerId: 'h' });
    eq('a head-only claim holds no paged layers', head.pool.K.length, 0);
    for (let past = 0; past < 16; past += 4) {
        await head.run({ k: 'job', s: 'a', pos: N - 1, past, n: 4, opts: {},
                         ...(past === 12 && { hash: 'x16' }) },
                       new Float32Array(4 * D.hidden));
    }
    eq('and keys nothing', [head.pool.index.size, head.counts.indexed], [0, 0]);
}

{
    // A page from a range crossing a linear_attention block *is* keyed: it
    // holds the full_attention rows, which are a pure function of the ids and
    // the path whatever else the range contains. What a linear block cannot
    // give back is handled on the read side, where probe() will not offer the
    // prefix without a snapshot of the recurrent state at the same position.
    const r = new Runner(device, DH, hybridWeightsFor(0, LAYER_TYPES.length + 1),
        { lo: 0, hi: LAYER_TYPES.length + 1, nMax: 16, tMax: 4, slots: 1,
          idleMs: 0, peerId: 'p' });
    ok('this checkpoint has a linear_attention block',
        LAYER_TYPES.includes('linear_attention'));
    for (let past = 0; past < 16; past += 4) {
        await r.run({ k: 'job', s: 'a', pos: 0, past, n: 4, ids: [1, 1, 1, 1], opts: {},
                      ...(past === 12 && { hash: 'h16' }) }, null);
    }
    eq('its page is keyed anyway', [r.pool.index.size, r.counts.indexed], [1, 1]);
    const hashes = ['h4', 'h8', 'h12', 'h16'];
    // The state is copied aside at every chunk, so an identical chunk running
    // right now can be answered from it. But a *probe* jumps a prompt to a
    // position, which only a keyframe can answer: keyframes here are every 64
    // tokens (the default spacing times this Runner's tMax) and nMax is 16, so
    // no pass lands on one and the prefix is not offered.
    eq('the state is copied aside anyway, for a chunk running right now',
        r.counts.snapped, 1);
    eq('but a probe will not offer it with no keyframe to jump to',
        r.probe({ k: 'probe', s: 'b', pos: 0, hashes }, LAYER_TYPES.length + 1), 0);
}

{
    // Growth splices a new, zero-filled layer buffer into the pool, so every
    // existing page now holds nothing for it. No per-page record can say
    // "valid for 15 of 16 layers", so the index goes.
    const r = new Runner(device, D, weightsFor(2, 5),
        { lo: 2, hi: 5, have: 5, nMax: 16, tMax: 4, slots: 1, idleMs: 0, peerId: 'p' });
    for (let past = 0; past < 16; past += 4) {
        await r.run({ k: 'job', s: 'a', pos: 2, past, n: 4,
                      ...(past === 12 && { hash: 'h16', path: ['2@up'] }) },
                    new Float32Array(4 * D.hidden));
    }
    eq('a page is keyed', r.pool.index.size, 1);
    eq('its key carries the cuts above it', [...r.pool.index.keys()], ['h16:2@up,5@p:-#0']);
    r.prepend(pieceFor(1), r.growLeft());
    eq('growing left clears the index', r.pool.index.size, 0);
    ok('and the reverse map with it', r.pool.byPage.every((k) => k === null));

    for (let past = 16; past < 32; past += 4) {
        await r.run({ k: 'job', s: 'b', pos: 1, past: past - 16, n: 4,
                      ...(past === 28 && { hash: 'g16' }) },
                    new Float32Array(4 * D.hidden));
    }
    const was = r.pool.index.size;
    r.growRight();
    eq('and so does growing right', [was > 0, r.pool.index.size], [true, 0]);
}

{
    // The index is bounded by the pool: a page holds one content, so only one
    // key can name it. No cap to tune, and no GPU memory at stake.
    const r = new Runner(device, D, weightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 16, tMax: 4, slots: 2, sessions: 2, idleMs: 0, peerId: 'p' });
    const vram = r.vramBytes;
    for (let i = 0; i < 12; i++) {
        const s = `s${i}`;
        for (let past = 0; past < 16; past += 4) {
            await r.run({ k: 'job', s, pos: 0, past, n: 4, ids: [1, 1, 1, 1], opts: {},
                          ...(past === 12 && { hash: `h${i}` }) }, null);
        }
    }
    ok('many prompts never take the index past the pool',
        r.pool.index.size <= r.pool.nPages, `${r.pool.index.size} of ${r.pool.nPages}`);
    eq('every entry agrees with the reverse map', r.pool.index.size,
        r.pool.byPage.filter((k) => k !== null).length);
    eq('and the index costs no GPU memory', r.vramBytes, vram);
}

{
    // ?share=0 turns it off: nothing is keyed, so no chat can ever be handed
    // another's KV on this peer.
    const r = new Runner(device, D, weightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 16, tMax: 4, slots: 1, idleMs: 0, share: false, peerId: 'p' });
    for (let past = 0; past < 16; past += 4) {
        await r.run({ k: 'job', s: 'a', pos: 0, past, n: 4, ids: [1, 1, 1, 1], opts: {},
                      ...(past === 12 && { hash: 'h16' }) }, null);
    }
    eq('share: false keys nothing', [r.pool.index.size, r.counts.indexed], [0, 0]);
}

console.log('\na peer at capacity refuses instead of robbing a live chat');
{
    // The default policy: one frame, held by a session that has just run. The
    // new session is refused and the existing one keeps its cache. Under plain
    // LRU the new session would take the cache, and the existing one would
    // fail on its next job, mid-reply.
    // `waitMs: 0` gives an immediate refusal. Waiting is tested further down.
    const r = new Runner(device, D, weightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 16, tMax: 4, slots: 1, idleMs: 60_000, waitMs: 0 });
    const job = (s, past, n = 1) => r.run(
        { k: 'job', s, pos: 0, past, n, ids: Array(n).fill(1), opts: {} }, null);

    await job('a', 0);
    let err = null;
    await job('b', 0).catch((e) => { err = e; });
    ok('the second chat is refused', /no session free/.test(err?.message ?? ''),
        `got ${err?.message}`);
    ok('and told to try again', /try again/.test(err?.message ?? ''));
    ok('marked as capacity, not failure, so nothing repairs it', err?.busy === true);
    eq('it is counted as a refusal, not an eviction',
        [r.counts.refused, r.counts.evicted], [1, 0]);

    // The existing session still has its cache.
    const again = await job('a', 1);
    ok('the chat that was already here keeps running', again.token !== undefined
        || again.hidden !== undefined);
    eq('and nothing went cold', r.counts.cold, 0);

    // After it is released, another session can take the frame.
    await r.release('a');
    err = null;
    await job('b', 0).catch((e) => { err = e; });
    ok('after the incumbent ends, the waiting chat is admitted', err === null,
        `got ${err?.message}`);
    eq('with no eviction anywhere in the story', r.counts.evicted, 0);
}

console.log('\nan idle chat is still reclaimed, so a lost `free` costs a frame briefly');
{
    // An idle session is reclaimed. Without this, a tab that closed without a
    // clean `free` (a dropped message, a truncated walk, a repaired-away peer)
    // would hold a frame forever. `idleMs` is short enough here for the
    // reclaim to happen within the test.
    const r = new Runner(device, D, weightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 16, tMax: 4, slots: 1, idleMs: 20 });
    const job = (s, past, n = 1) => r.run(
        { k: 'job', s, pos: 0, past, n, ids: Array(n).fill(1), opts: {} }, null);

    await job('gone', 0);
    await new Promise((res) => setTimeout(res, 40));
    let err = null;
    await job('new', 0).catch((e) => { err = e; });
    ok('an abandoned chat is evicted once it has gone quiet', err === null,
        `got ${err?.message}`);
    eq('as an eviction, which is what it is', [r.counts.evicted, r.counts.refused], [1, 0]);
}

console.log('\na chat with no frame waits in line for one, first come first served');
{
    const sleep = (ms) => new Promise((res) => setTimeout(res, ms));
    const make = (opts) => {
        const r = new Runner(device, D, weightsFor(0, 4),
            { lo: 0, hi: 4, nMax: 16, tMax: 4, slots: 1, ...opts });
        const order = [];
        const job = (s, past, n = 1) => r.run(
            { k: 'job', s, pos: 0, past, n, ids: Array(n).fill(1), opts: {} }, null)
            .then((x) => { order.push(`${s}@${past}`); return x; },
                  (e) => { order.push(`${s}@${past}!`); throw e; });
        return { r, job, order };
    };

    // One frame, held by a chat that goes idle. `b` and `c` wait in line and
    // are served in arrival order, each as soon as the frame is idle. If they
    // were refused and retried on timers, either could get the frame first.
    {
        const { r, job, order } = make({ idleMs: 40, waitMs: 2000 });
        await job('a', 0);
        const b = job('b', 0), c = job('c', 0);
        await sleep(10);
        eq('nobody is refused, and nobody is admitted over a chat that just ran',
            [r.counts.refused, r.counts.evicted, r.waiting.length], [0, 0, 2]);
        await Promise.all([b, c]);
        eq('they are served in the order they came', order, ['a@0', 'b@0', 'c@0']);
        eq('each taking the frame from a chat that had gone idle',
            [r.counts.evicted, r.counts.refused, r.counts.waited], [2, 0, 2]);
        await sleep(30);
        ok('and the line is empty, with its timer stopped',
            r.waiting.length === 0 && r.waitTimer === undefined);
    }

    // An active chat keeps its frame, and its tokens are not delayed by the
    // waiting session.
    {
        const { r, job, order } = make({ idleMs: 60, waitMs: 2000 });
        await job('a', 0);
        const b = job('b', 0);
        for (let i = 1; i <= 4; i++) { await sleep(20); await job('a', i); }
        eq('the incumbent ran on while the newcomer waited', order, ['a@0', 'a@1', 'a@2', 'a@3', 'a@4']);
        eq('with nothing cold and nothing evicted', [r.counts.cold, r.counts.evicted], [0, 0]);
        await b;
        eq('and the newcomer is served once it stops', order.at(-1), 'b@0');
    }

    // A chat whose next job waits in the queue longer than `idleMs` is not
    // idle. Under load the queue gets that long, and a newcomer ahead of it in
    // the queue must not take its frame, or its job fails cold at the front.
    {
        const { r, job, order } = make({ idleMs: 40, waitMs: 2000 });
        await job('a', 0);
        r.schedule(() => sleep(80));                  // a busy GPU, longer than idleMs
        const b = job('b', 0);                        // the newcomer, first in line
        let err = null;
        await job('a', 1).catch((e) => { err = e; });
        ok('a chat queued past idleMs keeps its frame', err === null, `got ${err?.message}`);
        eq('nothing cold and nothing evicted while it waited', [r.counts.cold, r.counts.evicted], [0, 0]);
        await b;
        eq('the newcomer waits and is served once the chat goes quiet', order, ['a@0', 'a@1', 'b@0']);
    }

    // Jobs of one waiting session stay in order. A replay sends its chunks
    // without waiting for answers, and the later chunks must not be rejected
    // as uncached.
    {
        const { r, job, order } = make({ idleMs: 40, waitMs: 2000 });
        await job('a', 0);
        const all = Promise.all([job('b', 0, 2), job('b', 2, 2), job('b', 4)]);
        await sleep(10);
        eq('all three wait', r.waiting.length, 3);
        await all;
        eq('and run in the order they were sent', order.slice(1), ['b@0', 'b@2', 'b@4']);
        eq('as one admission', [r.counts.waited, r.counts.admitted, r.counts.cold], [3, 2, 0]);
    }

    // A released frame is taken immediately, without waiting for the timer.
    {
        const { r, job } = make({ idleMs: 60_000, waitMs: 2000 });
        await job('a', 0);
        const t0 = performance.now();
        const b = job('b', 0);
        await sleep(10);
        await r.release('a');
        await b;
        ok('a released frame goes straight to the head of the line', performance.now() - t0 < 200,
            `took ${(performance.now() - t0).toFixed(0)}ms`);
        eq('with no eviction', r.counts.evicted, 0);
    }

    // The wait is bounded. After `waitMs` the job is refused with `busy`.
    {
        const { r, job } = make({ idleMs: 60_000, waitMs: 40 });
        await job('a', 0);
        let err = null;
        const t0 = performance.now();
        await job('b', 0).catch((e) => { err = e; });
        ok('a chat that waits too long is refused as busy',
            err?.busy === true && /no session free/.test(err.message), `got ${err?.message}`);
        ok('after its wait, not before', performance.now() - t0 >= 35);
        eq('the incumbent untouched', [r.counts.evicted, r.counts.refused, r.waiting.length], [0, 1, 0]);
        ok('and still running', (await job('a', 1)) !== undefined);
    }

    // A chat that ends while waiting is removed from the line.
    {
        const { r, job } = make({ idleMs: 60_000, waitMs: 2000 });
        await job('a', 0);
        let err = null;
        const b = job('b', 0).catch((e) => { err = e; });
        await sleep(10);
        await r.release('b');
        await b;
        ok('its job is answered, not left waiting', /ended while it waited/.test(err?.message ?? ''),
            `got ${err?.message}`);
        eq('and the line is empty', r.waiting.length, 0);
    }
}

// Every field of a job header comes from another peer and is validated.
console.log('\na job that does not fit the buffers is refused before any dispatch');
{
    const r = runner(0, N);
    const bad = async (h) => {
        resetTrace();
        let err = null;
        await r.run({ k: 'job', s: 'x', pos: 0, past: 0, opts: {}, ...h }, null)
            .catch((e) => { err = e; });
        return err !== null && takeTrace().length === 0;
    };
    ok('n = 0', await bad({ n: 0, ids: [] }));
    ok('n past tMax', await bad({ n: 5, ids: [1, 1, 1, 1, 1] }));
    ok('n not an integer', await bad({ n: 1.5, ids: [1] }));
    ok('a negative past', await bad({ n: 1, past: -1, ids: [1] }));
    ok('fewer ids than n', await bad({ n: 2, ids: [1] }));
    ok('a negative id', await bad({ n: 1, ids: [-1] }));
    ok('ids that are not integers', await bad({ n: 1, ids: ['1'] }));
    ok('and a well-formed job still runs',
        (await r.run({ k: 'job', s: 'y', pos: 0, past: 0, n: 1, ids: [1], opts: {} }, null))
            .token !== undefined);
}

console.log('\na flooded runner refuses with `busy` instead of queueing without end');
{
    const r = runner(0, N);
    const job = (s = 'f') => r.run({ k: 'job', s, pos: 0, past: 0, n: 1, ids: [1], opts: {} }, null)
        .then(() => null, (e) => e);
    // Queued synchronously, so none has finished when the next arrives.
    const one = await Promise.all(Array.from({ length: MAX_SESSION_QUEUE + 3 }, () => job()));
    eq(`one session: everything past ${MAX_SESSION_QUEUE} jobs is refused as busy`,
        one.filter((e) => e?.busy).length, 3);
    const many = await Promise.all(Array.from({ length: MAX_QUEUE + 3 }, (_, i) => job(`s${i}`)));
    eq(`many sessions: everything past ${MAX_QUEUE} sessions is refused as busy`,
        many.filter((e) => e?.busy).length, 3);
    ok('and a job after the backlog drains runs', (await job()) === null);
}

console.log('\nrecurrent state cannot be rewound: a job must continue exactly where the last ended');
{
    // Gated DeltaNet folds every row it is fed into one state with no position
    // axis, so a tail cannot be overwritten as with KV. A job at a lower
    // `past` would run on top of rows the enqueuer has dropped. The Runner
    // counts the rows each block holds and refuses a job that does not match,
    // with the same error as an evicted cache, so it is handled the same way.
    const gpu = makeGpu();
    const hy = (lo, hi, opts = {}) => new Runner(gpu.device, DH, hybridWeightsFor(lo, hi),
        { lo, hi, nMax: 64, tMax: 8, slots: 2, idleMs: 0, ...opts });
    const ids = (n) => Array(n).fill(1);
    const at0 = (s, past, n) => ({ k: 'job', s, pos: 0, past, n, ids: ids(n), opts: {} });
    const refusal = (p) => p.then(() => null, (e) => e?.message ?? String(e));

    const r = hy(0, N);
    gpu.resetTrace();
    await r.run(at0('a', 0, 4), null);
    ok('the hybrid stub really runs linear blocks', gpu.takeTrace().includes('R0'));

    const cold = r.counts.cold;
    const back = await refusal(r.run(at0('a', 2, 1), null));
    ok('a job below what a linear block holds is refused',
        /no longer cached here/.test(back ?? ''), `got ${back}`);
    eq('and counted as a cold cache', r.counts.cold, cold + 1);
    const ahead = await refusal(r.run(at0('a', 6, 1), null));
    ok('and so is one above it', /no longer cached here/.test(ahead ?? ''), `got ${ahead}`);
    ok('while the exact continuation runs', (await refusal(r.run(at0('a', 4, 2), null))) === null);

    // Block 1 is full_attention: position 2, alone.
    const full = hy(2, 3);
    const mid = (s, past, n) => ({ k: 'job', s, pos: 2, past, n, opts: {} });
    await full.run(mid('f', 0, 4), new Float32Array(4 * DH.hidden));
    ok('a full_attention block still takes a rewind, overwriting its tail',
        (await refusal(full.run(mid('f', 2, 1), new Float32Array(DH.hidden)))) === null);
    const gap = await refusal(full.run(mid('f', 9, 1), new Float32Array(DH.hidden)));
    ok('but never a job past the rows it holds, which were never written',
        /no longer cached here/.test(gap ?? ''), `got ${gap}`);

    // Recurrent state can only be restarted from past 0.
    const linear = LAYER_TYPES.filter((k) => k === 'linear_attention').length;
    let cleared = gpu.passes.cleared;
    ok('a job at past 0 on a live frame is taken',
        (await refusal(r.run(at0('a', 0, 3), null))) === null);
    eq('and clears the state of every linear block it crosses first',
        gpu.passes.cleared - cleared, linear * 4);
    ok('after which it continues from the new length',
        (await refusal(r.run(at0('a', 3, 1), null))) === null);

    cleared = gpu.passes.cleared;
    await r.run(at0('fresh', 0, 2), null);
    eq('a fresh frame has nothing to clear', gpu.passes.cleared - cleared, 0);

    // The row counts belong to the session and are reset with the frame.
    await r.release('a');
    ok('a released session re-admitted from 0 starts counting again',
        (await refusal(r.run(at0('a', 0, 2), null))) === null
        && (await refusal(r.run(at0('a', 2, 1), null))) === null);

    const one = hy(0, N, { slots: 1 });
    await one.run(at0('x', 0, 6), null);
    await one.run(at0('y', 0, 2), null);            // evicts x, takes its frame
    ok('an evicting session inherits none of the counts in the frame it takes',
        (await refusal(one.run(at0('y', 2, 1), null))) === null);
}

console.log('\na job the head fed itself must continue exactly, on every kind of block');
{
    // Full attention accepts a rewind from the enqueuer. For a job fed by the
    // head, a `past` below the rows held is a duplicate, and one above them is
    // a gap.
    const r = new Runner(device, D, weightsFor(0, N), { lo: 0, hi: N, nMax: 64, tMax: 8, slots: 2, idleMs: 0 });
    const job = (past, n, auto) => ({ k: 'job', s: 'a', pos: 0, past, n, ids: Array(n).fill(1), opts: {}, auto });
    const refusal = (p) => p.then(() => null, (e) => e);
    await r.run(job(0, 4, false), null);
    await r.run(job(4, 1, true), null);
    ok('the exact continuation runs', r.live.has('a'));
    const dup = await refusal(r.run(job(3, 1, true), null));
    ok('a duplicate from behind is refused as stale', dup?.stale === true, `got ${dup?.message}`);
    const hole = await refusal(r.run(job(9, 1, true), null));
    ok('a job from beyond what is held is refused as cold, not stale',
        /no longer cached/.test(hole?.message ?? '') && !hole?.stale, `got ${hole?.message}`);
    ok('while the enqueuer may still rewind, from anywhere below',
        (await refusal(r.run(job(2, 1, false), null))) === null);
    ok('and a fresh start from 0 by the head is no rewind either',
        (await refusal(r.run(job(0, 1, true), null)))?.stale === true);
}

console.log('\nspeculative verify: the next job keeps a prefix of the verify, per session');
{
    // A verify job's ids are the last sampled token and its drafts. The head
    // samples every row and accepts drafts while they match. The stub reads
    // back zero logits, so greedy sampling always gives token 0: drafts of 0
    // are accepted and drafts of 1 are not.
    const gpu = makeGpu();
    const hy = (lo, hi, opts = {}) => new Runner(gpu.device, DH, hybridWeightsFor(lo, hi),
        { lo, hi, nMax: 64, tMax: 8, slots: 4, sessions: 4, idleMs: 60000, ...opts });
    const verify = (s, past, drafts, extra = {}) => ({ k: 'job', s, pos: 0, past,
        n: drafts.length + 1, ids: [0, ...drafts], drafts, opts: {}, auto: true, ...extra });
    const plain = (s, past, n = 1, extra = {}) => ({ k: 'job', s, pos: 0, past, n,
        ids: Array(n).fill(0), opts: {}, ...extra });
    const refusal = (p) => p.then(() => null, (e) => e);

    const r = hy(0, N, { specSlots: 2 });
    await r.run(plain('a', 0, 4), null);
    const rej = await r.run(verify('a', 4, [1, 1, 1]), null);
    eq('a rejected first draft returns one token, the sample', rej.tokens, [0]);
    const acc = await refusal(r.run(plain('a', 4, 1), null));
    ok('the enqueuer may not rewind to the verify\'s base without rb', acc !== null);
    ok('the next job keeps 1 of the 4 rows and runs',
        (await refusal(r.run(plain('a', 5, 1, { auto: true }), null))) === null);
    ok('and the one after continues from there',
        (await refusal(r.run(plain('a', 6, 1, { auto: true }), null))) === null);

    const all = await r.run(verify('a', 7, [0, 0, 0]), null);
    eq('every draft accepted returns all of them and one more', all.tokens, [0, 0, 0, 0]);
    ok('keeping every row needs no rollback and runs',
        (await refusal(r.run(plain('a', 11, 1, { auto: true }), null))) === null);

    await r.run(verify('a', 12, [0, 1, 1]), null);
    const dup = await refusal(r.run(verify('a', 12, [0, 1, 1]), null));
    ok('a duplicate of a verify job is stale', dup?.stale === true, `got ${dup?.message}`);
    const past = await refusal(r.run(plain('a', 17, 1, { auto: true }), null));
    ok('a job beyond the verify\'s rows is cold', /no longer cached/.test(past?.message ?? ''),
        `got ${past?.message}`);
    ok('rb lets a re-sent plain job roll back to the verify\'s base',
        (await refusal(r.run(plain('a', 12, 1, { auto: true, rb: true }), null))) === null);
    ok('after which the session continues from there',
        (await refusal(r.run(plain('a', 13, 1, { auto: true }), null))) === null);

    // Sessions interleave: a's verify, b's verify, then each rolls back its own.
    await r.run(plain('b', 0, 3), null);
    await r.run(verify('a', 14, [1, 1]), null);
    await r.run(verify('b', 3, [0, 0, 1, 1]), null);
    ok('interleaved: a keeps 2 of its 3 rows',
        (await refusal(r.run(plain('a', 16, 1, { auto: true }), null))) === null);
    ok('interleaved: b keeps 3 of its 5 rows',
        (await refusal(r.run(plain('b', 6, 1, { auto: true }), null))) === null);
    eq('each holds its own replay slot', r.specLive.size, 2);

    // With every slot leased, a third session's verify is refused before
    // anything changes, and its plain re-send runs.
    await r.run(plain('c', 0, 2), null);
    const before = gpu.passes.cleared;
    const no = await refusal(r.run(verify('c', 2, [0, 0]), null));
    ok('no slot free: the verify is refused as nospec', no?.nospec === true, `got ${no?.message}`);
    eq('and counted', r.counts.nospec, 1);
    ok('the session is as it was: the plain job from the same past runs',
        (await refusal(r.run(plain('c', 2, 1, { auto: true }), null))) === null);
    eq('nothing was cleared on the way', gpu.passes.cleared - before, 0);

    await r.release('a');
    eq('a released session returns its slot', r.specFree.length, 1);
    ok('which the next verify takes',
        (await refusal(r.run(verify('c', 3, [0]), null))) === null && r.specLive.has('c'));
    const bytes = r.vramBytes;
    ok('replay slots and the GPU sampling buffers are counted in vramBytes',
        r.specFree.length + r.specLive.size === 2 && bytes > 0 && r.topk !== null
        && r.specReadback === null);

    // Full attention needs no replay, but takes the same window.
    const full = hy(2, 3);
    const mid = (past, n, extra = {}) => ({ k: 'job', s: 'f', pos: 2, past, n, opts: {}, ...extra });
    await full.run(mid(0, 4), new Float32Array(4 * DH.hidden));
    await full.run(mid(4, 4, { drafts: [1, 1, 1], auto: true }), new Float32Array(4 * DH.hidden));
    ok('a full_attention block takes the next job inside the window, fed by the head',
        (await refusal(full.run(mid(6, 1, { auto: true }), new Float32Array(DH.hidden)))) === null);
    eq('and leases no slot', full.specLive.size, 0);

    // A session idle for idleMs with nothing queued gives its slot to a new
    // verify. Its next job inside its last verify is refused as cold (so the
    // enqueuer rebuilds), never dropped as a duplicate.
    {
        const t = hy(0, N, { specSlots: 1, idleMs: 0 });
        await t.run(plain('old', 0, 3), null);
        await t.run(verify('old', 3, [1, 1, 1]), null);
        await t.run(plain('new', 0, 2), null);
        ok('an idle session\'s slot is taken by the next verify',
            (await refusal(t.run(verify('new', 2, [0, 0]), null))) === null && t.specLive.has('new')
            && !t.specLive.has('old'));
        const late = await refusal(t.run(plain('old', 4, 1, { auto: true }), null));
        ok('the robbed session\'s next job is refused as cold, not dropped as stale',
            /no longer cached/.test(late?.message ?? '') && !late?.stale, `got ${late?.message}`);
    }

    const bad = await refusal(r.run({ ...verify('c', 4, [0]), drafts: [0, 0] }, null));
    ok('a verify whose drafts do not fit its ids is refused', /draft ids/.test(bad?.message ?? ''),
        `got ${bad?.message}`);
}

console.log('\nGPU sampling: the head reads back candidates, not logits rows');
{
    // The stub's readback hook sees each readback's size. A head job reads
    // back M (value, index) pairs per sampled row (sampling.js candidatesFor),
    // except when a row needs the whole logits row.
    const gpu = makeGpu();
    const r = new Runner(gpu.device, D, weightsFor(0, N), { lo: 0, hi: N, nMax: 64, tMax: 8, slots: 2, idleMs: 0 });
    const sizes = [];
    const watch = () => gpu.setFill((n) => { sizes.push(n); return null; });
    const job = (past, n, opts, extra = {}) =>
        ({ k: 'job', s: 'a', pos: 0, past, n, ids: Array(n).fill(1), opts, ...extra });

    watch(); await r.run(job(0, 4, { temp: 0 }), null);
    eq('greedy, no penalties: one pair (8 bytes)', sizes.pop(), 8);
    // The stub's vocabulary is 33, so top-k needs k < 33.
    watch(); await r.run(job(4, 1, { temp: 0.7, topK: 10, pres: 0.1, pen: [[3, 2], [5, 1]] }), null);
    eq('top-k 10 with 2 penalized ids: 12 pairs', sizes.pop(), 12 * 8);
    watch(); await r.run(job(5, 1, { temp: 0.7, topK: 40 }), null);
    eq('a top-k at or above the vocabulary is no top-k: the whole row', sizes.pop(), D.vocab * 4);
    watch(); await r.run(job(6, 1, { temp: 0.7, topK: 0 }), null);
    eq('temp > 0 with no top-k: the whole logits row', sizes.pop(), D.vocab * 4);
    // A verify job: every row, at the largest M any row needs.
    watch(); await r.run(job(7, 3, { temp: 0.7, topK: 5 }, { drafts: [0, 0], auto: true,
        rowOpts: [{ temp: 0.7, topK: 5, ban: [1, 2, 3] }, { temp: 0.7, topK: 5 }] }), null);
    eq('a verify of 3 rows, one with 3 banned ids: 3 rows of 8 pairs', sizes.pop(), 3 * 8 * 8);
    ok('the head made its sampling buffers once', r.topk !== null && r.specReadback === null);
}

console.log('\nthe MTP draft head: a head holding it drafts after the sample');
{
    const gpu = makeGpu();
    const { marker: mk } = await import('./stub-gpu.mjs');
    const r = new Runner(gpu.device, { ...DH, mtp: { file: 'mtp.bin', draftVocab: 20 } },
        hybridWeightsFor(0, N), { lo: 0, hi: N, nMax: 64, tMax: 8, slots: 2, idleMs: 0 });
    const names = ['input_layernorm', 'q_proj', 'k_proj', 'v_proj', 'o_proj', 'post_attention_layernorm',
                   'gate_proj', 'up_proj', 'down_proj', 'enorm', 'hnorm', 'fc_e', 'fc_h', 'mtp_norm',
                   'embed_draft', 'head_draft'];
    const before = r.vramBytes;
    r.attachMtp({ ...Object.fromEntries(names.map((n) => [n, mk('M')])), kind: 'full_attention',
                  draftVocab: 20, bytes: 5000 });
    ok('attaching it is counted in vramBytes', r.vramBytes > before + 5000);
    const job = (past, n, extra = {}) => ({ k: 'job', s: 'a', pos: 0, past, n, ids: Array(n).fill(3), opts: {}, ...extra });
    gpu.resetTrace();
    const plain = await r.run(job(0, 4), null);
    ok('a job not flagged mtp runs no MTP work and drafts nothing',
        plain.mtp === undefined && !gpu.takeTrace().includes('M'));
    gpu.resetTrace();
    const filled = await r.run(job(4, 2, { mtp: true }), null);
    ok('a job flagged mtp fills the head\'s KV (its layer runs)', gpu.takeTrace().includes('M'));
    ok('but drafts only for a loop with speculation on', filled.mtp === undefined);
    const drafted = await r.run(job(6, 1, { mtp: true, auto: true, loop: { id: 1, left: 5, spec: true } }), null);
    ok(`a speculative loop job comes back with ${drafted.mtp?.length} drafts`,
        Array.isArray(drafted.mtp) && drafted.mtp.length === 7, JSON.stringify(drafted.mtp));
    gpu.resetTrace();
    const pre = await r.run(job(7, 8, { mtp: true, fill: true }), null);
    ok('a prefill chunk fills the head\'s KV too, and drafts nothing',
        pre.filled === true && gpu.takeTrace().includes('M') && pre.mtp === undefined);
    // nMax is 64: after a sample at 60, drafts fit at 61 and 62 only.
    for (let p = 15; p < 60; p += 8) await r.run(job(p, Math.min(8, 60 - p), { mtp: true }), null);
    const far = await r.run(job(60, 1, { mtp: true, auto: true, loop: { id: 1, left: 5, spec: true } }), null);
    eq('the drafts stop short of the context window', far.mtp?.length, 2);
}

// A VRAM limit is checked against vramBytes, so it must equal what was
// allocated on the GPU. The stub counts bytes created and not destroyed. The
// weights are markers, so they are counted by the `bytes` their upload
// reported, as in loader.js.
console.log('\nvramBytes: what a Runner counts is what it allocated');
{
    const { hybridPieceFor } = await import('./stub-gpu.mjs');
    const piece = (p) => Object.assign(hybridPieceFor(p), { bytes: 1000 + p });
    const gpu = makeGpu();
    const base = gpu.allocated();
    const r = new Runner(gpu.device, DH, { layers: [] },
        { lo: 3, hi: 5, have: 3, nMax: 16, tMax: 4, slots: 2, sessions: 3, pageTokens: 4, idleMs: 0 });
    let weights = 0;
    const agrees = (when) => eq(`${when}: counted is allocated`,
        r.vramBytes - weights, gpu.allocated() - base);

    agrees('a fresh claim, nothing downloaded');
    ok('and that is not nothing: the pool, the frames and the scratch',
        r.vramBytes > r.pool.bytes && r.pool.bytes > 0 && r.scratch.bytes > 0);
    for (const p of [3, 4]) { r.append(piece(p)); weights += 1000 + p; }
    agrees('filled');
    eq('the weights are counted as the loader measured them', r.weightBytes, weights);

    await r.warmup();
    const uniforms = gpu.allocated() - base - (r.vramBytes - weights);
    ok('a warm-up cache is counted too', r.warm?.bytes > 0);

    // Grow one position at a time on both sides, over linear and full blocks,
    // out to both ends. `uniforms` is what the kernels cached during the
    // warm-up pass. It is not the Runner's and does not change after this.
    while (r.lo > 0 || r.hi < N) {
        if (r.lo > 0) {
            const p = r.lo - 1;
            r.prepend(piece(p), r.growLeft());
            weights += 1000 + p;
            eq(`grown left onto position ${p}: counted is allocated`,
                r.vramBytes - weights, gpu.allocated() - base - uniforms);
        }
        if (r.hi < N) {
            const p = r.hi;
            r.growRight();
            r.append(piece(p));
            weights += 1000 + p;
            eq(`grown right onto position ${p}: counted is allocated`,
                r.vramBytes - weights, gpu.allocated() - base - uniforms);
        }
    }
    ok('growth destroyed the warm-up cache it replaced', r.warm === null);
    eq('the whole model: every piece counted once', r.weightBytes, weights);
}

// What route.js reports in its acks: the positions this peer runs per token
// for its active chats, and how long a position takes.
console.log('\nload: the work a peer reports for routing');
{
    const r = new Runner(device, D, weightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 16, tMax: 4, slots: 2, idleMs: 0 });
    const job = (s, past, want, n = 1) => r.run(
        { k: 'job', s, pos: 0, past, n, ids: Array(n).fill(1), opts: {} }, null, want);
    eq('an idle peer has no load', r.load, 0);
    eq('and no measured speed yet', r.msPerPos, null);
    await job('a', 0, 3, 2);
    ok('a prefill does not set the speed', r.msPerPos === null);
    await job('a', 2, 3);
    eq('a chat cut at 3 adds three positions', r.load, 3);
    ok('and a decode token measures the speed', r.msPerPos > 0, `${r.msPerPos}`);
    await job('b', 0, 2);
    eq('a second chat adds its own', r.load, 5);
    await r.release('a');
    eq('a chat that ended no longer counts', r.load, 2);
}
{
    const r = new Runner(device, D, weightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 16, tMax: 4, slots: 2, idleMs: 0 });
    await r.warmup(0, 1);
    eq('the first warm-up compiles shaders and sets no speed', r.msPerPos, null);
    await r.warmup(1, 2);
    ok('later warm-ups give a first estimate', r.msPerPos > 0, `${r.msPerPos}`);
    r.msPerPos = 1000;                     // so the replacement below is visible
    await r.run({ k: 'job', s: 'a', pos: 0, past: 0, n: 1, ids: [1], opts: {} }, null, 2);
    ok('and the first decode token replaces it', r.msPerPos < 1000, `${r.msPerPos}`);
}

// --- Batching: several sessions' jobs in one pass ---

console.log('\nbatching: jobs queued together run as one pass');
{
    const H = D.hidden;
    // Its own stub GPU, so the pass count is this test's alone. The middle
    // of the line: no embedding, no head, so every job hands on rows.
    const mk = (opts = {}) => {
        const gpu = makeGpu();
        const r = new Runner(gpu.device, D, weightsFor(1, N - 1),
                             { lo: 1, hi: N - 1, nMax: 16, tMax: 4, slots: 4, sessions: 4, idleMs: 0, ...opts });
        return { r, gpu };
    };
    const job = (s, { pos = 1, past = 0, n = 1 } = {}) => ({ k: 'job', s, pos, past, n, opts: {} });
    const rows = (n) => new Float32Array(n * H);
    // A readback whose row i holds i + 1 everywhere, so each job's rows say
    // where in the pass they were.
    const numbered = (bytes) => {
        const out = new Float32Array(bytes / 4);
        for (let i = 0; i < out.length; i++) out[i] = Math.floor(i / H) + 1;
        return out;
    };
    const firstOf = (res) => fromF16(res.hidden)[0];

    {
        const { r, gpu } = mk();
        const before = gpu.passes.opened;
        gpu.setFill(numbered);
        const [a, b, c] = await Promise.all(['a', 'b', 'c'].map((s) => r.run(job(s), rows(1))));
        eq('three sessions queued at once run in one pass', gpu.passes.opened - before, 1);
        eq('each job gets its own row back', [a, b, c].map(firstOf), [1, 2, 3]);
        eq('the batch is counted', [r.counts.batched, r.counts.batchedJobs], [1, 3]);
        eq('and reported in each job\'s phases', [a, b, c].map((x) => x.phases.batch), [3, 3, 3]);
        eq('each job keeps its own boundary log',
           ['a', 'b', 'c'].map((s) => fromF16(r.logs.get(s).get(N - 1).rows.subarray(0, H))[0]), [1, 2, 3]);
    }
    {
        const { r, gpu } = mk({ batchRows: 1 });
        const before = gpu.passes.opened;
        await Promise.all(['a', 'b', 'c'].map((s) => r.run(job(s), rows(1))));
        eq('batchRows 1 runs one pass per job', gpu.passes.opened - before, 3);
        eq('and counts no batch', r.counts.batched, 0);
    }
    {
        const { r, gpu } = mk();
        const before = gpu.passes.opened;
        gpu.setFill(numbered);
        const runs = [r.run(job('a'), rows(1)), r.run(job('cold', { past: 3 }), rows(1)),
                      r.run(job('b'), rows(1))];
        const got = await Promise.allSettled(runs);
        eq('a job that cannot run leaves the batch', got.map((x) => x.status),
           ['fulfilled', 'rejected', 'fulfilled']);
        ok('with its own error', /no longer cached/.test(got[1].reason?.message), got[1].reason?.message);
        eq('the others still share one pass', gpu.passes.opened - before, 1);
        eq('and get their rows', [got[0].value, got[2].value].map(firstOf), [1, 2]);
    }
    {
        const { r, gpu } = mk();
        const before = gpu.passes.opened;
        const runs = [r.run(job('a'), rows(1)), r.run(job('b'), rows(1)),
                      r.release('gone'), r.run(job('c'), rows(1))];
        await Promise.all(runs);
        eq('nothing passes a task with no session', gpu.passes.opened - before, 2);
    }
    {
        const { r, gpu } = mk();
        const before = gpu.passes.opened;
        const order = [];
        const runs = [r.run(job('a'), rows(1)).then(() => order.push('a0')),
                      r.run(job('a', { past: 1 }), rows(1)).then(() => order.push('a1')),
                      r.run(job('b'), rows(1)).then(() => order.push('b'))];
        await Promise.all(runs);
        eq('a session\'s second job waits for the next pass', gpu.passes.opened - before, 2);
        eq('and runs after its first', order.indexOf('a0') < order.indexOf('a1'), true);
        eq('the session continues where the first job left it', r.live.get('a').fed.get(1), 2);
    }
    {
        const { r, gpu } = mk();
        const before = gpu.passes.opened;
        await Promise.all([r.run(job('a', { pos: 1 }), rows(1)), r.run(job('b', { pos: 2 }), rows(1)),
                           r.run(job('c', { pos: 1 }), rows(1))]);
        eq('only jobs entering at the same cursor share a pass', gpu.passes.opened - before, 2);
    }
    {
        const { r, gpu } = mk();
        const before = gpu.passes.opened;
        await Promise.all([r.run(job('a', { n: 2 }), rows(2)), r.run(job('b', { n: 2 }), rows(2)),
                           r.run(job('c', { n: 1 }), rows(1))]);
        eq('a pass carries at most batchRows rows (here tMax, 4)', gpu.passes.opened - before, 2);
    }
    {
        // Ends at the head: each job samples its own row. Greedy with no
        // penalties reads back one (value, index) pair per row.
        const gpu = makeGpu();
        const r = new Runner(gpu.device, D, weightsFor(1, N),
                             { lo: 1, hi: N, nMax: 16, tMax: 4, slots: 4, sessions: 4, idleMs: 0 });
        const greedy = (s) => ({ k: 'job', s, pos: 1, past: 0, n: 1, opts: { temp: 0, topK: 0 } });
        const before = gpu.passes.opened;
        gpu.setFill((bytes) => {
            const out = new Float32Array(bytes / 4);
            const ids = new Uint32Array(out.buffer);
            for (let i = 0; i < bytes / 8; i++) ids[i * 2 + 1] = 5 + i;
            return out;
        });
        const got = await Promise.all(['a', 'b', 'c'].map((s) => r.run(greedy(s), rows(1))));
        eq('jobs at the head share a pass', gpu.passes.opened - before, 1);
        eq('and each samples its own row', got.map((x) => x.token), [5, 6, 7]);
    }
    {
        // Past 8 rows: a pass takes up to batchRows (here tMax, 16) rows.
        const gpu = makeGpu();
        const r = new Runner(gpu.device, D, weightsFor(1, N - 1),
                             { lo: 1, hi: N - 1, nMax: 32, tMax: 16, slots: 12, sessions: 12, idleMs: 0 });
        const before = gpu.passes.opened;
        gpu.setFill(numbered);
        const ids = Array.from({ length: 12 }, (_, i) => `s${i}`);
        const got = await Promise.all(ids.map((s) => r.run(job(s), rows(1))));
        eq('twelve one-row jobs share one pass', gpu.passes.opened - before, 1);
        eq('each gets its own row', got.map(firstOf), ids.map((_, i) => i + 1));
        eq('batchRows follows tMax up to GEMV_ROWS_MAX', r.batchRows, 16);
    }
    {
        // Replays and profiled jobs run alone.
        const { r, gpu } = mk();
        const before = gpu.passes.opened;
        await Promise.all([r.run(job('a'), rows(1)), r.run({ ...job('b'), replay: true }, rows(1)),
                           r.run({ ...job('c'), prof: 1 }, rows(1))]);
        eq('replays and profiled jobs are not batched', gpu.passes.opened - before, 3);
    }
}

console.log('\ncoalesced prefill: single segment (no this.seg overflow / null crash) and mtpBatchIds sizing');
{
    // A minimal offload store stub: enables #coalesce() without altering block
    // dispatch when held() is false.
    const stubExperts = () => ({ held: () => false, bytes: { vram: 0 } });
    // Wraps a stub GPU to fail loudly on out-of-bounds queue.writeBuffer calls
    // and track whether any buffer belonging to a Runner's `this.seg` is bound.
    const checkedGpu = () => {
        const gpu = makeGpu();
        const segBufs = new Set();
        let segBound = 0;
        const origBind = gpu.device.createBindGroup.bind(gpu.device);
        gpu.device.createBindGroup = (desc) => {
            for (const e of desc.entries ?? []) {
                if (segBufs.has(e.resource?.buffer)) segBound++;
            }
            return origBind(desc);
        };
        gpu.device.queue.writeBuffer = (buf, offset, data) => {
            const bytes = data.byteLength ?? data.length * 4;
            if (offset < 0 || offset + bytes > buf.size) {
                throw new RangeError(`writeBuffer OOB: offset ${offset} + ${bytes} > size ${buf.size}`);
            }
        };
        const watchSeg = (seg, scratch) => {
            if (!seg) return;
            const shared = new Set(Object.values(scratch ?? {}));
            for (const v of Object.values(seg)) {
                if (v && typeof v === 'object' && 'size' in v && !shared.has(v)) segBufs.add(v);
            }
        };
        return { gpu, watchSeg, segBound: () => segBound };
    };
    const mtpWeights = () => ({
        ...Object.fromEntries(['input_layernorm', 'q_proj', 'k_proj', 'v_proj',
            'o_proj', 'post_attention_layernorm', 'gate_proj', 'up_proj', 'down_proj', 'enorm',
            'hnorm', 'fc_e', 'fc_h', 'mtp_norm', 'embed_draft', 'head_draft']
            .map((n) => [n, marker('M')])),
        kind: 'full_attention', draftVocab: 20, bytes: 5000,
    });

    // 1. Default batchRows (32) with 64-row chunks (tMax = 256) and MTP attached:
    // coalesced chunks collapse into one segment on this.scratch (never touching
    // this.seg), and mtpBatchIds fits all tMax rows without writeBuffer OOB.
    {
        const { gpu, watchSeg, segBound } = checkedGpu();
        const dm = { ...D, mtp: { file: 'mtp.bin', draftVocab: 20 } };
        const chunk = 64, tMax = COALESCE_WINDOW * chunk;
        const r = new Runner(gpu.device, dm, weightsFor(0, N),
            { lo: 0, hi: N, nMax: 512, tMax, chunkTokens: chunk, slots: 2, sessions: 2,
              pageTokens: chunk, idleMs: 0, peerId: 'off' });
        watchSeg(r.seg, r.scratch);
        r.attachExperts(stubExperts());
        r.attachMtp(mtpWeights());
        eq('mtpBatchIds is sized to tMax floats', r.mtpBatchIds.size, tMax * 4);
        const before = gpu.passes.opened;
        const jobs = Array.from({ length: COALESCE_WINDOW }, (_, c) =>
            r.run({ k: 'job', s: 's', pos: 0, past: c * chunk, n: chunk,
                    ids: Array(chunk).fill(1), fill: true, mtp: true, opts: {} }, null));
        await Promise.all(jobs);
        eq('four 64-row prefill chunks coalesce into one pass', gpu.passes.opened - before, 1);
        eq('counted as coalesced', [r.counts.coalesced, r.counts.coalescedChunks], [1, COALESCE_WINDOW]);
        eq('collapsed single segment never touches this.seg', segBound(), 0);
    }

    // 2. batchRows === 1 (?batch=0): this.seg is null; coalescing must not crash.
    {
        const { gpu } = checkedGpu();
        const chunk = 64, tMax = COALESCE_WINDOW * chunk;
        const r = new Runner(gpu.device, DH, hybridWeightsFor(0, LAYER_TYPES.length + 1),
            { lo: 0, hi: LAYER_TYPES.length + 1, nMax: 512, tMax, chunkTokens: chunk,
              batchRows: 1, slots: 2, sessions: 2, pageTokens: chunk, idleMs: 0, peerId: 'off' });
        eq('batchRows 1 leaves this.seg null', r.seg, null);
        r.attachExperts(stubExperts());
        const before = gpu.passes.opened;
        await Promise.all([0, 1].map((c) =>
            r.run({ k: 'job', s: 's', pos: 0, past: c * chunk, n: chunk,
                    ids: Array(chunk).fill(1), fill: true, opts: {} }, null)));
        eq('coalesced hybrid prefill with batchRows 1 runs in one pass without crashing',
            gpu.passes.opened - before, 1);
    }
}

console.log('\ncoalesced prefill: a chain broken by a refused chunk never shares a pass');
{
    // A re-sent prompt over rows the session already holds: the middle chunk
    // is refused, so the one behind it no longer chains after the first. The
    // two must run as separate passes — as two segments of one pass they
    // would go through this.seg, which is null here and too small otherwise.
    const gpu = makeGpu();
    const chunk = 4, tMax = COALESCE_WINDOW * chunk;
    const r = new Runner(gpu.device, D, weightsFor(0, N),
        { lo: 0, hi: N, nMax: 64, tMax, chunkTokens: chunk, batchRows: 1,
          slots: 2, sessions: 2, pageTokens: chunk, idleMs: 0, peerId: 'off' });
    r.attachExperts({ held: () => false, bytes: { vram: 0 } });
    const fillAt = (c, ids = [1, 1, 1, 1]) => r.run({ k: 'job', s: 's', pos: 0, past: c * chunk,
        n: chunk, ids, fill: true, opts: {} }, null);
    for (let c = 0; c < 3; c++) await fillAt(c);
    const before = gpu.passes.opened;
    const res = await Promise.allSettled([fillAt(0), fillAt(1, [1, 1, 1]), fillAt(2)]);
    eq('the first and last chunks run, the malformed one is refused',
        res.map((x) => x.status), ['fulfilled', 'rejected', 'fulfilled']);
    eq('as two passes, not two segments of one', gpu.passes.opened - before, 2);
}

console.log('\nprefix sharing under offload: chunkTokens is separate from tMax');
{
    // Offloading peer: tMax = COALESCE_WINDOW * chunkTokens (16), chunkTokens = 4,
    // pageTokens = 4 — mirrors engine.js's tMax = 256, chunkTokens = 64, pageTokens = 64.
    const chunk = 4, tMax = COALESCE_WINDOW * chunk;
    const r = new Runner(device, DH, hybridWeightsFor(0, LAYER_TYPES.length + 1),
        { lo: 0, hi: LAYER_TYPES.length + 1, nMax: 64, tMax, chunkTokens: chunk,
          slots: 2, sessions: 3, pageTokens: chunk, idleMs: 0, peerId: 'off', snapEvery: 2 });
    const hashes = ['h4', 'h8', 'h12', 'h16'];
    for (let c = 0; c < 4; c++) {
        await r.run({ k: 'job', s: 'a', pos: 0, past: c * chunk, n: chunk,
                      ids: [1, 1, 1, 1], fill: true, hash: hashes[c], opts: {} }, null);
    }
    const keyframes = [...r.snaps.entries()].filter(([, v]) => v.keyframe).map(([k]) => k);
    eq('keyframes land every snapEvery * chunkTokens (8 and 16), not snapEvery * tMax',
        keyframes.length, 2);
    ok('hasPrefix finds page 0 via chunkTokens',
        r.hasPrefix({ k: 'probe', s: 'b', pos: 0, hashes }, LAYER_TYPES.length + 1));
    eq('probe returns 4 chunks (all 4 pages), not 0 or 1',
        r.probe({ k: 'probe', s: 'b', pos: 0, hashes }, LAYER_TYPES.length + 1), 4);
    await r.run({ k: 'job', s: 'b', pos: 0, past: 4 * chunk, n: chunk,
                  ids: [1, 1, 1, 1], adopt: 4, opts: {} }, null);
    eq('adoptable accepts past === adopt * chunkTokens and restores pages + snapshot',
        [r.counts.adopted, r.counts.snapAdopted], [4, 1]);
}

console.log('\ncoalesced hybrid prefill: no future recurrent state under earlier keys, stops at keyframes');
{
    const stubExperts = () => ({ held: () => false, bytes: { vram: 0 } });
    const chunk = 4, tMax = COALESCE_WINDOW * chunk;

    // 1. Coalescing 3 chunks before any keyframe indexes all 3 KV pages, but only
    // snapshots the last chunk (whose position matches the cache's recurrent state).
    {
        const gpu = makeGpu();
        const r = new Runner(gpu.device, DH, hybridWeightsFor(0, LAYER_TYPES.length + 1),
            { lo: 0, hi: LAYER_TYPES.length + 1, nMax: 64, tMax, chunkTokens: chunk,
              slots: 2, sessions: 3, pageTokens: chunk, idleMs: 0, peerId: 'off', snapEvery: 4 });
        r.attachExperts(stubExperts());
        const hashes = ['h4', 'h8', 'h12'];
        await Promise.all(hashes.map((hash, c) =>
            r.run({ k: 'job', s: 'a', pos: 0, past: c * chunk, n: chunk,
                    ids: [1, 1, 1, 1], fill: true, hash, opts: {} }, null)));
        eq('all 3 chunks coalesced into one pass',
            [r.counts.coalesced, r.counts.coalescedChunks], [1, 3]);
        eq('all 3 KV pages are indexed', r.pool.index.size, 3);
        eq('only the last coalesced chunk is snapshotted (never earlier chunks)',
            r.counts.snapped, 1);
        eq('only h12 exists in snaps',
            [...r.snaps.keys()].map((k) => k.split(':')[0]), ['h12']);
        // A concurrent session hitting h4 must not reuse a future recurrent state.
        await r.run({ k: 'job', s: 'b', pos: 0, past: 0, n: chunk,
                      ids: [1, 1, 1, 1], fill: true, hash: 'h4', opts: {} }, null);
        eq('earlier chunk h4 is not reused with future recurrent state', r.counts.reused, 0);
    }

    // 2. #coalesce stops right after a keyframe boundary (snapEvery = 2 -> kf = 8),
    // so both keyframes (8 and 16) are captured accurately at the end of their passes.
    {
        const gpu = makeGpu();
        const r = new Runner(gpu.device, DH, hybridWeightsFor(0, LAYER_TYPES.length + 1),
            { lo: 0, hi: LAYER_TYPES.length + 1, nMax: 64, tMax, chunkTokens: chunk,
              slots: 2, sessions: 3, pageTokens: chunk, idleMs: 0, peerId: 'off', snapEvery: 2 });
        r.attachExperts(stubExperts());
        const hashes = ['h4', 'h8', 'h12', 'h16'];
        const before = gpu.passes.opened;
        await Promise.all(hashes.map((hash, c) =>
            r.run({ k: 'job', s: 'a', pos: 0, past: c * chunk, n: chunk,
                    ids: [1, 1, 1, 1], fill: true, hash, opts: {} }, null)));
        eq('4 chunks split at keyframe boundary 8 into 2 coalesced passes',
            gpu.passes.opened - before, 2);
        eq('both keyframes h8 and h16 are captured, neither intermediate chunk is',
            [...r.snaps.keys()].map((k) => k.split(':')[0]), ['h8', 'h16']);
        ok('both captured snapshots are marked as keyframes',
            [...r.snaps.values()].every((s) => s.keyframe));
        eq('probe offers the first keyframe when diverging after chunk 2',
            r.probe({ k: 'probe', s: 'b', pos: 0, hashes: ['h4', 'h8', 'x12'] },
                LAYER_TYPES.length + 1), 2);
        eq('and offers both keyframes when matching all 4 chunks',
            r.probe({ k: 'probe', s: 'c', pos: 0, hashes }, LAYER_TYPES.length + 1), 4);
    }

    // 3. When the lead chunk itself lands on a keyframe boundary, #coalesce does
    // not merge the next chunk past it.
    {
        const gpu = makeGpu();
        const r = new Runner(gpu.device, DH, hybridWeightsFor(0, LAYER_TYPES.length + 1),
            { lo: 0, hi: LAYER_TYPES.length + 1, nMax: 64, tMax, chunkTokens: chunk,
              slots: 2, sessions: 3, pageTokens: chunk, idleMs: 0, peerId: 'off', snapEvery: 2 });
        r.attachExperts(stubExperts());
        await r.run({ k: 'job', s: 'a', pos: 0, past: 0, n: chunk,
                      ids: [1, 1, 1, 1], fill: true, hash: 'h4', opts: {} }, null);
        const before = gpu.passes.opened;
        await Promise.all([1, 2, 3].map((c) =>
            r.run({ k: 'job', s: 'a', pos: 0, past: c * chunk, n: chunk,
                    ids: [1, 1, 1, 1], fill: true, hash: `h${(c + 1) * chunk}`, opts: {} }, null)));
        eq('lead at keyframe 8 runs alone, then chunks 12 and 16 coalesce',
            gpu.passes.opened - before, 2);
        eq('both keyframes h8 and h16 are snapshotted',
            [...r.snaps.entries()].filter(([, v]) => v.keyframe).map(([k]) => k.split(':')[0]),
            ['h8', 'h16']);
    }
}

console.log('\nprefix-adopted boundary logs never record past a missing prefix');
{
    const r = new Runner(device, D, weightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 32, tMax: 4, slots: 2, sessions: 2, pageTokens: 4,
          idleMs: 0, peerId: 'p1' });
    for (let past = 0; past < 8; past += 4) {
        await r.run({ k: 'job', s: 'a', pos: 0, past, n: 4, ids: [1, 1, 1, 1],
                      hash: `h${past + 4}`, opts: {} }, null);
    }
    eq('probe offers 2 chunks', r.probe({ k: 'probe', s: 'b', pos: 0, hashes: ['h4', 'h8'] }, 4), 2);
    await r.run({ k: 'job', s: 'b', pos: 0, past: 8, n: 4, ids: [1, 1, 1, 1],
                  adopt: 2, opts: {} }, null);
    eq('adopting at past > 0 creates no gapped boundary log', r.logs.get('b'), undefined);
    await r.run({ k: 'job', s: 'b', pos: 0, past: 12, n: 2, ids: [1, 1], opts: {} }, null);
    eq('continuing after adopt still creates no gapped boundary log', r.logs.get('b'), undefined);

    // Rebuilding from position 0 restores contiguous logging from row 0.
    await r.release('b');
    await r.run({ k: 'job', s: 'b', pos: 0, past: 0, n: 4, ids: [1, 1, 1, 1], opts: {} }, null);
    eq('after rebuild from past 0, boundary log records contiguously',
        r.logs.get('b')?.get(4)?.len, 4);
}

console.log('\ngrowth on QSA + PLE models keeps frame.qsa, pleRing, warm cache, and vramBytes exact');
{
    const qsaTypes = ['linear_attention', 'indexed_attention', 'full_attention',
                      'linear_attention', 'indexed_attention', 'full_attention'];
    const DQ = {
        ...DH,
        layer_types: qsaTypes,
        ple: { layer: 0, conv_kernel: 4, dilation: 2, embed_dim: 4, ngram_size: 2, heads_per_ngram: 1 },
        indexer: { nHeads: 1, headDim: 8, budget: 8, ratio: 4, blockTopk: 2 },
    };
    const qsaPiece = (p) => {
        if (p === 0 || p === N - 1) return pieceFor(p);
        const kind = qsaTypes[p - 1];
        if (kind === 'linear_attention') return hybridPieceFor(1); // linear tensors
        return { kind, ...pieceFor(2) }; // full/indexed tensors with q_proj
    };
    const qsaWeights = (lo, hi) => {
        const w = { layers: [] };
        for (let p = Math.max(lo, 1); p < Math.min(hi, N - 1); p++) w.layers.push(qsaPiece(p));
        if (lo === 0) w.wte = marker('wte');
        if (hi === N) { w.norm = marker('norm'); w.lm_head = marker('head'); }
        return w;
    };

    const destroyed = new Set();
    const gpu = makeGpu();
    const origCreate = gpu.device.createBuffer;
    gpu.device.createBuffer = (desc) => {
        const b = origCreate(desc);
        const origDestroy = b.destroy;
        b.destroy = () => { destroyed.add(b); origDestroy(); };
        return b;
    };
    const r = new Runner(gpu.device, DQ, qsaWeights(3, 5),
        { lo: 3, hi: 5, nMax: 16, tMax: 4, slots: 2, sessions: 2, pageTokens: 4, idleMs: 0 });
    eq('initial allocated bytes match vramBytes before any kernel uniforms', gpu.allocated(), r.vramBytes);
    await r.warmup();
    let uniforms = gpu.allocated() - r.vramBytes;
    ok('warm cache allocated before growth', r.warm !== null);

    // Grow left onto block 1 (indexed_attention), then block 0 (linear_attention + PLE).
    const res1 = r.growLeft();
    r.prepend(qsaPiece(2), res1);
    ok('prepend indexed_attention drops warm cache without leaking', r.warm === null);
    eq('after prepend indexed_attention: allocated - uniforms === vramBytes',
        gpu.allocated() - uniforms, r.vramBytes);
    eq('after prepend indexed_attention: frame.qsa aligned',
        r.free[0].qsa.map(Boolean), [true, false, false]);

    await r.warmup(); // recreate warm cache with indexed_attention (rawK/pooled)
    uniforms = gpu.allocated() - r.vramBytes;
    const warmQsa1 = r.warm.qsa[0];
    const res0 = r.growLeft();
    r.prepend(qsaPiece(1), res0);
    ok('prepend destroyed warm QSA rawK and pooled buffers',
        destroyed.has(warmQsa1.rawK) && destroyed.has(warmQsa1.pooled));
    eq('after prepend PLE linear_attention: allocated - uniforms === vramBytes',
        gpu.allocated() - uniforms, r.vramBytes);
    ok('PLE linear_attention frame entry has pleRing', !!r.free[0].recurrent[0]?.pleRing);
    eq('after prepend PLE: frame.qsa shifted and aligned',
        r.free[0].qsa.map(Boolean), [false, true, false, false]);

    // Recreate warm cache (now has both pleRing and QSA rawK/pooled), then grow right
    // onto block 4 (indexed_attention) and block 5 (full_attention).
    await r.warmup();
    uniforms = gpu.allocated() - r.vramBytes;
    const warmPle = r.warm.recurrent[0]?.pleRing;
    const warmQsa2 = r.warm.qsa[1];
    ok('warm cache has pleRing and qsa before growRight', !!warmPle && !!warmQsa2?.rawK);
    r.growRight();
    r.append(qsaPiece(5));
    ok('growRight destroyed warm pleRing and QSA buffers',
        destroyed.has(warmPle) && destroyed.has(warmQsa2.rawK) && destroyed.has(warmQsa2.pooled));
    eq('after growRight indexed_attention: allocated - uniforms === vramBytes',
        gpu.allocated() - uniforms, r.vramBytes);
    eq('after growRight indexed_attention: frame.qsa aligned',
        r.free[0].qsa.map(Boolean), [false, true, false, false, true]);

    r.growRight();
    r.append(qsaPiece(6));
    eq('after growRight full_attention: allocated - uniforms === vramBytes',
        gpu.allocated() - uniforms, r.vramBytes);
    eq('after growRight full_attention: frame.qsa aligned',
        r.free[0].qsa.map(Boolean), [false, true, false, false, true, false]);
    const expectedFrameBytes = Math.max(r.maxPages * 4, 16)
        + 2 * recurrentStateBytes(DQ) + pleRingBytes(DQ)
        + 2 * qsaStateBytes(DQ, r.maxPages * r.pageTokens);
    eq('frame.bytes matches exact sum of recurrent + pleRing + qsa', r.free[0].bytes, expectedFrameBytes);

    // Rollback helpers: cancelGrowLeft, cancelGrowRight, undoPrepend, undoAppend.
    const gpu2 = makeGpu();
    const r2 = new Runner(gpu2.device, DQ, qsaWeights(3, 5),
        { lo: 3, hi: 5, nMax: 16, tMax: 4, slots: 2, sessions: 2, pageTokens: 4, idleMs: 0 });
    const baseAlloc = gpu2.allocated(), baseVram = r2.vramBytes;

    const cRes = r2.growLeft();
    ok('growLeft allocates buffers before cancel', gpu2.allocated() > baseAlloc);
    r2.cancelGrowLeft(cRes);
    eq('cancelGrowLeft frees every reserved buffer', gpu2.allocated(), baseAlloc);
    eq('cancelGrowLeft leaves vramBytes unchanged', r2.vramBytes, baseVram);

    r2.growRight();
    ok('growRight mutates hi/blocks/allocated before cancel',
        r2.hi === 6 && r2.blocks === 3 && gpu2.allocated() > baseAlloc);
    r2.cancelGrowRight();
    eq('cancelGrowRight restores allocated bytes', gpu2.allocated(), baseAlloc);
    eq('cancelGrowRight restores vramBytes', r2.vramBytes, baseVram);
    eq('cancelGrowRight restores hi/blocks/frame arrays',
        [r2.hi, r2.blocks, r2.free[0].recurrent.length, r2.free[0].qsa.length], [5, 2, 2, 2]);

    const uLeft = r2.growLeft();
    r2.prepend(qsaPiece(2), uLeft);
    r2.undoPrepend(qsaPiece(2));
    eq('undoPrepend restores allocated, vramBytes, lo, blocks, blockLo',
        [gpu2.allocated(), r2.vramBytes, r2.lo, r2.blocks, r2.blockLo],
        [baseAlloc, baseVram, 3, 2, 2]);

    r2.growRight();
    r2.append(qsaPiece(5));
    r2.undoAppend(qsaPiece(5));
    eq('undoAppend restores allocated, vramBytes, hi, have, blocks',
        [gpu2.allocated(), r2.vramBytes, r2.hi, r2.have, r2.blocks],
        [baseAlloc, baseVram, 5, 5, 2]);
}

console.log('\n#snapClear sweeps leased snapshots so adopting jobs never read destroyed buffers');
{
    const destroyed = new Set();
    const gpu = makeGpu();
    const origCreate = gpu.device.createBuffer;
    gpu.device.createBuffer = (desc) => {
        const b = origCreate(desc);
        const origDestroy = b.destroy;
        b.destroy = () => { destroyed.add(b); origDestroy(); };
        return b;
    };
    const r = new Runner(gpu.device, DH, hybridWeightsFor(0, 5),
        { lo: 0, hi: 5, nMax: 32, tMax: 4, slots: 2, sessions: 2, pageTokens: 4,
          idleMs: 0, peerId: 'p1', snapEvery: 1 });
    await r.run({ k: 'job', s: 'a', pos: 0, past: 0, n: 4, ids: [1, 1, 1, 1],
                  hash: 'h4', opts: {} }, null);
    eq('probe leases snapshot for session b',
        r.probe({ k: 'probe', s: 'b', pos: 0, hashes: ['h4'] }, 5), 1);
    ok('lease exists before growth', r.leases.has('b'));

    r.growRight();
    r.append(hybridPieceFor(5));
    eq('growth sweeps leases before destroying snapshots', r.leases.size, 0);

    gpu.takeMoves();
    let adoptErr = null;
    try {
        await r.run({ k: 'job', s: 'b', pos: 0, past: 4, n: 4, ids: [1, 1, 1, 1],
                      adopt: 1, opts: {} }, null);
    } catch (e) { adoptErr = e; }
    ok('adopting after growth is refused as busy', !!adoptErr?.busy, adoptErr?.message);
    const badCopies = gpu.takeMoves().filter((m) => m.src && destroyed.has(m.src));
    eq('zero copyBufferToBuffer calls from destroyed snapshot buffers', badCopies.length, 0);
}

console.log('\n#specSlot and #snapSlot handle concurrent growth during async popErrorScope');
{
    const trackScoped = (gpu) => {
        const scoped = [], destroyed = new Set();
        let inScope = false;
        const origCreate = gpu.device.createBuffer;
        gpu.device.createBuffer = (desc) => {
            const b = origCreate(desc);
            if (inScope) scoped.push(b);
            const origDestroy = b.destroy;
            b.destroy = () => { destroyed.add(b); origDestroy(); };
            return b;
        };
        const origPush = gpu.device.pushErrorScope;
        gpu.device.pushErrorScope = (f) => { inScope = true; return origPush(f); };
        return { scoped, destroyed, stopScope: () => { inScope = false; } };
    };

    // #specSlot race: growRight fires while #specSlot awaits popErrorScope().
    const gpu1 = makeGpu();
    const tr1 = trackScoped(gpu1);
    let racedSpec = false, firstAttemptBufs = [];
    const origPop1 = gpu1.device.popErrorScope;
    const r1 = new Runner(gpu1.device, DH, hybridWeightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 32, tMax: 8, slots: 2, sessions: 2, pageTokens: 4, idleMs: 0 });
    gpu1.device.popErrorScope = async () => {
        tr1.stopScope();
        if (!racedSpec) {
            racedSpec = true;
            firstAttemptBufs = tr1.scoped.splice(0);
            r1.growRight();
            r1.append(hybridPieceFor(4));
        }
        return origPop1();
    };
    await r1.run({ k: 'job', s: 's1', pos: 0, past: 0, n: 2, ids: [1, 2], drafts: [2], opts: {} }, null);
    const specSlot = r1.specLive.get('s1');
    ok('spec slot rebuilt after concurrent growRight', racedSpec && specSlot?.layers.length === r1.blocks);
    ok('every stale specSlot buffer from the raced attempt was destroyed',
        firstAttemptBufs.length > 0 && firstAttemptBufs.every((b) => tr1.destroyed.has(b)));

    // #snapSlot race: growRight fires while #snapSlot awaits popErrorScope().
    const gpu2 = makeGpu();
    const tr2 = trackScoped(gpu2);
    let racedSnap = false, staleSnapBufs = [];
    const origPop2 = gpu2.device.popErrorScope;
    const r2 = new Runner(gpu2.device, DH, hybridWeightsFor(0, 4),
        { lo: 0, hi: 4, nMax: 32, tMax: 4, slots: 2, sessions: 2, pageTokens: 4,
          idleMs: 0, peerId: 'p1', snapEvery: 1 });
    gpu2.device.popErrorScope = async () => {
        tr2.stopScope();
        if (!racedSnap) {
            racedSnap = true;
            staleSnapBufs = tr2.scoped.splice(0);
            r2.growRight();
            r2.append(hybridPieceFor(4));
        }
        return origPop2();
    };
    await r2.run({ k: 'job', s: 's2', pos: 0, past: 0, n: 4, ids: [1, 1, 1, 1],
                   hash: 'h4', opts: {} }, null);
    ok('snapSlot discarded stale snapshot after concurrent growRight', racedSnap && r2.snaps.size === 0);
    ok('every stale snapSlot buffer from the raced attempt was destroyed',
        staleSnapBufs.length > 0 && staleSnapBufs.every((b) => tr2.destroyed.has(b)));
}

console.log('\nBucket 06: PLE speculative replay, forwardIds readback, conv1d/QSA, dynamic uniforms, and WGSL guards');
{
    const K = await import('../web/model/kernels.js');
    const M = await import('../web/model/model.js');
    const G = await import('../web/model/generate.js');
    const { makeGpuProf } = await import('../web/model/gpuprof.js');
    const { SPEC_COLS, rowWidth } = await import('../web/split.js');

    // --- Issue #10: PLE replay layer allocation, snapshot/restore order, and cleanup ---
    {
        const pleTypes = ['linear_attention', 'linear_attention', 'full_attention',
                          'linear_attention', 'full_attention', 'full_attention'];
        const DP = {
            ...DH,
            layer_types: pleTypes,
            ple: { layer: 0, conv_kernel: 4, dilation: 2, embed_dim: 4, ngram_size: 2, heads_per_ngram: 1 },
        };
        const pleTensors = {
            ple_key: marker('ple_key'), ple_norm_key: marker('ple_norm_key'),
            ple_value: marker('ple_value'), ple_norm_query: marker('ple_norm_query'),
            ple_norm_conv: marker('ple_norm_conv'), ple_conv: marker('ple_conv'),
        };
        const plePiece = (p) => {
            if (p === 0 || p === N - 1) return pieceFor(p);
            const b = p - 1;
            const kind = pleTypes[b];
            if (kind === 'linear_attention') {
                const base = hybridPieceFor(1);
                return b === 0 ? { ...base, ...pleTensors } : base;
            }
            return { kind, ...pieceFor(2) };
        };
        const pleWeights = (lo, hi) => {
            const w = { layers: [] };
            for (let p = Math.max(lo, 1); p < Math.min(hi, N - 1); p++) w.layers.push(plePiece(p));
            if (lo === 0) w.wte = marker('wte');
            if (hi === N) { w.norm = marker('norm'); w.lm_head = marker('head'); }
            return w;
        };

        const destroyed = new Set();
        const gpu = makeGpu();
        const origCreate = gpu.device.createBuffer;
        gpu.device.createBuffer = (desc) => {
            const b = origCreate(desc);
            const origDestroy = b.destroy;
            b.destroy = () => { destroyed.add(b); origDestroy(); };
            return b;
        };

        // Runner holding PLE layer 0: verify allocates pleRing & pleGn in replay slot and counts exact bytes.
        const r = new Runner(gpu.device, DP, pleWeights(0, 3),
            { lo: 0, hi: 3, nMax: 16, tMax: 8, slots: 2, sessions: 2, pageTokens: 4, idleMs: 0 });
        const pleData = (n) => new Float32Array(n * DP.ple.embed_dim);
        await r.run({ k: 'job', s: 'p1', pos: 0, past: 0, n: 2, ids: [1, 2], drafts: [2], opts: {} },
                    null, undefined, pleData(2));
        const slot = r.specLive.get('p1');
        ok('PLE spec slot layer 0 has pleRing and pleGn', !!slot?.layers[0]?.pleRing && !!slot?.layers[0]?.pleGn);
        ok('non-PLE linear layer 1 replay omits pleRing', !slot?.layers[1]?.pleRing);
        eq('PLE spec slot bytes include pleRing and pleGn',
            slot.bytes, replayLayerBytes(DP, SPEC_COLS, true) + replayLayerBytes(DP, SPEC_COLS, false));

        // Release slot and shrink/grow: verify pleRing and pleGn are destroyed without leaking.
        const rp0 = slot.layers[0];
        await r.release('p1');
        r.growRight();
        ok('growRight destroyed free PLE replay slot pleRing and pleGn',
            destroyed.has(rp0.pleRing) && destroyed.has(rp0.pleGn));

        // Direct block() call: verify restorePleSpec runs BEFORE causal_conv1d and snapPleSpec runs on verify.
        const dispatches = [];
        const gpu2 = makeGpu();
        const origEnc = gpu2.device.createCommandEncoder;
        gpu2.device.createCommandEncoder = (desc) => {
            const e = origEnc(desc);
            const origBegin = e.beginComputePass;
            e.beginComputePass = (pdesc) => {
                const p = origBegin(pdesc);
                let lastBufs = null;
                return {
                    ...p,
                    setBindGroup(i, g) { lastBufs = g.__bufs; return p.setBindGroup(i, g); },
                    dispatchWorkgroups(x, y, z) { dispatches.push({ bufs: lastBufs, x, y, z }); return p.dispatchWorkgroups(x, y, z); },
                };
            };
            return e;
        };
        const origBG = gpu2.device.createBindGroup;
        gpu2.device.createBindGroup = (desc) => {
            const bg = origBG(desc);
            bg.__bufs = desc.entries.map((e) => e.resource?.buffer);
            return bg;
        };

        const s = M.makeScratch(gpu2.device, DP, 8, 16);
        const rc = M.makeRecurrentState(gpu2.device, DP, true);
        const rp = M.makeReplayLayer(gpu2.device, DP, SPEC_COLS, true);
        const w = pleWeights(0, 3);
        const cache = { recurrent: [rc, null] };

        // Reject keep=1 + snap=true on same job: restorePleSpec must copy rp.pleRing -> rc.pleRing and
        // replay rp.pleGn into rc.pleRing BEFORE snapPleSpec copies rc.pleRing -> rp.pleRing and BEFORE ple_conv.
        dispatches.length = 0;
        const enc = gpu2.device.createCommandEncoder();
        K.withPass(enc, (pass) => M.block(gpu2.device, pass, DP, w, 0, cache, s, 2, 0,
            { replay: [rp], keep: 1, snap: true }));
        const idxRestoreRing = dispatches.findIndex((d) => d.bufs?.[0] === rp.pleRing && d.bufs?.[1] === rc.pleRing);
        const idxReplayGn = dispatches.findIndex((d) => d.bufs?.[0] === rc.pleRing && d.bufs?.[1] === rp.pleGn);
        const idxSnapRing = dispatches.findIndex((d) => d.bufs?.[0] === rc.pleRing && d.bufs?.[1] === rp.pleRing);
        const idxSnapGn = dispatches.findIndex((d) => d.bufs?.[0] === s.pleGn && d.bufs?.[1] === rp.pleGn);
        const idxPleConv = dispatches.findIndex((d) => d.bufs?.[1] === w.layers[0].ple_conv);
        ok('PLE restore runs before replay, snap, and causal_conv1d',
            idxRestoreRing >= 0 && idxReplayGn > idxRestoreRing && idxSnapRing > idxReplayGn
            && idxSnapGn > idxSnapRing && idxPleConv > idxSnapGn,
            `indices: restore=${idxRestoreRing} replay=${idxReplayGn} snap=${idxSnapRing} snapGn=${idxSnapGn} conv=${idxPleConv}`);

        // Missing pleRing on replay layer throws loudly instead of silently corrupting.
        const badRp = M.makeReplayLayer(gpu2.device, DP, SPEC_COLS, false);
        let threw = false;
        try {
            const enc2 = gpu2.device.createCommandEncoder();
            K.withPass(enc2, (pass) => M.block(gpu2.device, pass, DP, w, 0, cache, s, 2, 0,
                { replay: [badRp], snap: true }));
        } catch (e) { threw = /pleRing/.test(e.message); }
        ok('pleInject throws when replay layer lacks pleRing', threw);
    }

    // --- Issue #13: forwardIds exact slice, bounds validation, try/finally unmap, readF32 ---
    {
        const gpu = makeGpu();
        const w = weightsFor(0, N);
        const cache = M.makeCache(gpu.device, D, 32);
        // hidden=8, T_max=8 -> T_max*RW = 64 > vocab=33 -> s.readback is oversized (256 B > 132 B).
        const s = M.makeScratch(gpu.device, D, 8, 32);
        ok('s.readback is larger than one logits row', s.readback.size > D.vocab * K.F32);

        const got = await G.forwardIds(gpu.device, D, w, cache, s, [1, 2], 0);
        eq('forwardIds slices exact d.vocab floats from oversized s.readback', got.length, D.vocab);

        // Bounds checks on empty and oversized ids.
        let emptyErr = null, bigErr = null, genEmptyErr = null;
        try { await G.forwardIds(gpu.device, D, w, cache, s, [], 0); } catch (e) { emptyErr = e; }
        try { await G.forwardIds(gpu.device, D, w, cache, s, new Array(9).fill(1), 0); } catch (e) { bigErr = e; }
        try { await G.generate(gpu.device, D, w, cache, s, []); } catch (e) { genEmptyErr = e; }
        ok('forwardIds rejects empty ids with RangeError', emptyErr instanceof RangeError);
        ok('forwardIds rejects ids.length > s.ids capacity with RangeError', bigErr instanceof RangeError);
        ok('generate rejects empty promptIds with RangeError', genEmptyErr instanceof RangeError);

        // try/finally unmap on forwardIds when getMappedRange throws.
        let unmapped = 0;
        const origGet = s.readback.getMappedRange;
        const origUnmap = s.readback.unmap;
        s.readback.getMappedRange = () => { throw new Error('boom'); };
        s.readback.unmap = () => { unmapped++; origUnmap.call(s.readback); };
        let mapThrew = false;
        try { await G.forwardIds(gpu.device, D, w, cache, s, [1], 0); } catch { mapThrew = true; }
        s.readback.getMappedRange = origGet;
        s.readback.unmap = origUnmap;
        ok('forwardIds unmaps s.readback in finally on exception', mapThrew && unmapped === 1);

        // readF32: byteLength === 0 and try/finally unmap + destroy on throw.
        eq('readF32(0) returns empty Float32Array', (await K.readF32(gpu.device, s.x, 0)).length, 0);
        let rfUnmapped = 0, rfDestroyed = 0;
        const origBuf = gpu.device.createBuffer;
        gpu.device.createBuffer = (desc) => {
            const b = origBuf(desc);
            b.getMappedRange = () => { throw new Error('readF32 boom'); };
            b.unmap = () => { rfUnmapped++; };
            const d0 = b.destroy;
            b.destroy = () => { rfDestroyed++; d0(); };
            return b;
        };
        let rfThrew = false;
        try { await K.readF32(gpu.device, s.x, 16); } catch { rfThrew = true; }
        gpu.device.createBuffer = origBuf;
        ok('readF32 unmaps and destroys staging buffer in finally on exception',
            rfThrew && rfUnmapped === 1 && rfDestroyed === 1);
    }

    // --- Issue #23: causalConv1d hasHist indexing & qsaIndex rot_dim fallback ---
    {
        const histSrc = K.causalConv1dSrc(true, 1);
        const noHistSrc = K.causalConv1dSrc(false, 1);
        ok('causalConv1dSrc(true) indexes x relative to t, not u.T_past + t',
            histSrc.includes('let rel = i32(t)') && !histSrc.includes('u.T_past + t'));
        ok('causalConv1dSrc(false) retains absolute u.T_past + t indexing',
            noHistSrc.includes('i32(u.T_past + t)'));

        for (const badRot of [undefined, 0, -2, 3, 18]) {
            let pThrew = false, kThrew = false;
            try { K.qsaPrepSrc(16, 2, badRot, 1e-6); } catch (e) { pThrew = e instanceof RangeError; }
            try { K.qsaPoolSrc(16, 4, badRot, 1e-6); } catch (e) { kThrew = e instanceof RangeError; }
            ok(`qsaPrepSrc/qsaPoolSrc reject invalid ROT=${badRot}`, pThrew && kThrew);
        }

        // qsaIndex succeeds when d.rot_dim is undefined (falls back to d.head_dim).
        const gpu = makeGpu();
        const dqNoRot = {
            ...D, n_layer: 1, layer_types: ['indexed_attention'],
            indexer: { nHeads: 1, headDim: 8, budget: 8, ratio: 4, blockTopk: 2 },
        };
        delete dqNoRot.rot_dim;
        const w = { layers: [{
            kind: 'indexed_attention', ...weightsFor(0, N).layers[0],
            indexer_qk_proj: marker('ix_proj'), indexer_q_norm: marker('ix_qn'), indexer_k_norm: marker('ix_kn'),
        }] };
        const cache = M.makeCache(gpu.device, dqNoRot, 16, 1, 0);
        const s = M.makeScratch(gpu.device, dqNoRot, 4, 16);
        const enc = gpu.device.createCommandEncoder();
        K.withPass(enc, (pass) => M.block(gpu.device, pass, dqNoRot, w, 0, cache, s, 2, 0));
        ok('qsaIndex runs cleanly when d.rot_dim is undefined', true);
    }

    // --- Issue #27: Dynamic uniform ring, static bind groups, decode axes, tiled 64x64, buffer retirement ---
    {
        const gpu = makeGpu();
        const dev = gpu.device;
        const bglSpecs = [];
        const dynCalls = [];
        const wgCalls = [];
        const destroyedBufs = new Set();
        const origCreate = dev.createBuffer;
        dev.createBuffer = (desc) => {
            const b = origCreate(desc);
            const d0 = b.destroy;
            b.destroy = () => { destroyedBufs.add(b); d0(); };
            return b;
        };
        dev.createBindGroupLayout = (desc) => { bglSpecs.push(desc); return { desc }; };
        dev.createPipelineLayout = (desc) => ({ desc });
        const origEnc = dev.createCommandEncoder;
        dev.createCommandEncoder = (desc) => {
            const e = origEnc(desc);
            const origBegin = e.beginComputePass;
            e.beginComputePass = (pdesc) => {
                const p = origBegin(pdesc);
                return {
                    ...p,
                    setBindGroup(i, g, offsets) { dynCalls.push(offsets ?? null); return p.setBindGroup(i, g); },
                    dispatchWorkgroups(x, y, z) { wgCalls.push([x, y, z]); return p.dispatchWorkgroups(x, y, z); },
                };
            };
            return e;
        };

        const Q = K.makeStorage(dev, 64 * 4);
        const KV = K.makeStorage(dev, 4096 * 4);
        const SC = K.makeStorage(dev, 4096 * 4);
        const OUT = K.makeStorage(dev, 64 * 4);
        const BIAS = K.makeStorage(dev, 64 * 4);

        // Step 1 builds bind groups; steps 2..6 with changing T_past/T_act must build ZERO new bind groups!
        const runDecode = (past) => {
            const enc = dev.createCommandEncoder();
            K.withPass(enc, (pass) => {
                K.storeKV(dev, pass, Q, KV, 1, past, 256, 1, 16, { theta: 1e4, rotDim: 16 });
                K.rope(dev, pass, Q, 2, 1, 16, past, 1, 0, 1e4, undefined, 16);
                K.qkScoresGQA(dev, pass, Q, KV, SC, 1, past + 1, 256, 16, 2, 2);
                K.kBiasScores(dev, pass, Q, BIAS, SC, 1, past + 1, 16, 2, 2, { theta: 1e4, rotDim: 16 });
                K.causalSoftmax(dev, pass, SC, 1, past + 1, past, 2);
                K.attnAVGQA(dev, pass, SC, KV, OUT, 1, past + 1, 256, 16, 2, 2);
            });
        };
        runDecode(10);
        const builtAfter1 = K.counters().bindGroupsBuilt;
        for (let p = 11; p <= 20; p++) runDecode(p);
        const builtAfter20 = K.counters().bindGroupsBuilt;
        eq('bindGroupsBuilt stays static across decode steps with dynamic uniforms',
            builtAfter20, builtAfter1);
        ok('dynamic uniform layouts use hasDynamicOffset: true',
            bglSpecs.some((s) => s.entries.some((e) => e.buffer?.hasDynamicOffset === true)));
        ok('setBindGroup receives dynamic offset arrays',
            dynCalls.some((o) => Array.isArray(o) && o.length === 1 && o[0] % 256 === 0));

        // Check decode dispatch geometry: qk_scores(T_new=1, T_act=200) -> (ceil(200/64)=4, 1, 2),
        // attn_av(T_new=1, D=64, nHeads=4) -> (ceil(64/16)=4, 1, 4).
        wgCalls.length = 0;
        const encG = dev.createCommandEncoder();
        K.withPass(encG, (pass) => {
            K.qkScoresGQA(dev, pass, Q, KV, SC, 1, 200, 256, 64, 2, 2);
            K.attnAVGQA(dev, pass, SC, KV, OUT, 1, 200, 256, 64, 4, 2);
            K.matmulNobias(dev, pass, Q, KV, OUT, 70, 64, 130);
        });
        eq('qkScoresGQA decode dispatches (ceil(T_act/64), 1, nHeads)', wgCalls[0], [4, 1, 2]);
        eq('attnAVGQA dispatches (ceil(D/16), T_new, nHeads)', wgCalls[1], [4, 1, 4]);
        eq('matmulNobias tiled dispatches (ceil(N/64), ceil(M/64), 1)', wgCalls[2], [3, 2, 1]);

        // RoPE table resize retires and destroys the replaced buffer safely.
        const tbl1 = K.ropeTable(dev, 8, 10000, 100);
        const tbl2 = K.ropeTable(dev, 8, 10000, 300);
        ok('ropeTable returns a new buffer on growth', tbl1 !== tbl2);
        await new Promise((r) => setTimeout(r, 0));
        ok('replaced ropeTable buffer is destroyed after work completes', destroyedBufs.has(tbl1));

        // Uniform LRU eviction retires and destroys evicted buffers safely.
        const firstU = K.uniform(dev, K.u4(999999, 0, 0, 0));
        const limit = K.cacheStats(dev).uniformLimit;
        for (let i = 1; i <= limit + 2; i++) K.uniform(dev, K.u4(999999, i, 0, 0));
        await new Promise((r) => setTimeout(r, 0));
        ok('evicted uniform buffer is destroyed after work completes', destroyedBufs.has(firstU));

        // Dynamic uniform ring grows cleanly instead of wrapping inside one unsubmitted pass.
        {
            const gpuRing = makeGpu();
            const rDev = gpuRing.device;
            const ringWrites = new Map();
            const ringDestroyed = new Set();
            let ringBufs = [];
            const origC = rDev.createBuffer;
            rDev.createBuffer = (desc) => {
                const b = origC(desc);
                if (desc.size >= 2048 * 256) ringBufs.push(b);
                const d0 = b.destroy;
                b.destroy = () => { ringDestroyed.add(b); d0(); };
                return b;
            };
            rDev.queue.writeBuffer = (buf, off) => {
                const key = `${ringBufs.indexOf(buf)}:${off}`;
                ringWrites.set(key, (ringWrites.get(key) ?? 0) + 1);
            };
            const sc = K.makeStorage(rDev, 64);
            const encOver = rDev.createCommandEncoder();
            // Record 2100 distinct T_past values inside ONE unsubmitted pass (> initial 2048 slots).
            K.withPass(encOver, (pass) => {
                for (let step = 0; step < 2100; step++) {
                    K.causalSoftmax(rDev, pass, sc, 1, step + 1, step, 1);
                }
            });
            const anyOverwrite = [...ringWrites.values()].some((count) => count > 1);
            ok('dynUniform grows on >2048 unique slots in one pass without overwriting any slot',
                ringBufs.length === 2 && ringBufs[1].size === ringBufs[0].size * 2 && !anyOverwrite);
            await new Promise((r) => setTimeout(r, 0));
            ok('outgrown dynUniform ring buffer is safely retired and destroyed',
                ringDestroyed.has(ringBufs[0]) && !ringDestroyed.has(ringBufs[1]));

            // If maxBufferSize forbids doubling, dynUniform throws RangeError instead of silently wrapping.
            const gpuCap = makeGpu();
            gpuCap.device.limits = { maxBufferSize: 2048 * 256 };
            const sc2 = K.makeStorage(gpuCap.device, 64);
            let capErr = null;
            try {
                const encCap = gpuCap.device.createCommandEncoder();
                K.withPass(encCap, (pass) => {
                    for (let step = 0; step < 2049; step++) {
                        K.causalSoftmax(gpuCap.device, pass, sc2, 1, step + 1, step, 1);
                    }
                });
            } catch (e) { capErr = e; }
            ok('dynUniform throws RangeError if growth exceeds maxBufferSize', capErr instanceof RangeError);
        }

        // gpuprof level 2 forwards dynamic offsets cleanly through setBindGroup.
        const profOffsets = [];
        const devProf = {
            ...dev,
            features: new Set(),
            createCommandEncoder: () => ({
                beginComputePass: () => ({
                    setPipeline() {},
                    setBindGroup(_i, _g, offs) { profOffsets.push(offs); },
                    dispatchWorkgroups() {},
                    end() {},
                }),
                finish: () => ({}),
            }),
        };
        const prof = makeGpuProf(devProf, 2);
        const pEnc = devProf.createCommandEncoder();
        K.withPass(pEnc, (pass) => K.causalSoftmax(devProf, pass, SC, 1, 16, 15, 2), 'prof', prof);
        ok('gpuprof level 2 forwards dynamicOffsets to underlying setBindGroup',
            profOffsets.length === 1 && Array.isArray(profOffsets[0]) && profOffsets[0].length === 1);
    }

    // --- Issue #42: checkDims MOE_EXPERTS_MAX, uploadQ8 padding, matmulNobias K%4, copyF32(0), 2D dispatches ---
    {
        const badMoe = { ...D, moe: { nExp: K.MOE_EXPERTS_MAX + 1, K: 2, inter: 16 } };
        ok('checkDims rejects moe.nExp > MOE_EXPERTS_MAX',
            M.checkDims(badMoe).some((p) => p.includes('MOE') || p.includes('nExp')));

        // Load-time q8 K % 4 check in loader.js checkManifest.
        const { checkManifest } = await import('../web/model/loader.js');
        const badQ8Manifest = {
            hidden: 6, n_layer: 1, n_head: 1, n_kv_head: 1, head_dim: 6, ffn: 8,
            vocab: 16, n_pos: 32, dtype: 'q8', tied_lm_head: true,
        };
        ok('checkManifest rejects q8 tied lm_head with hidden % 4 !== 0 at load time',
            checkManifest(badQ8Manifest).some((p) => p.includes('q8 tied lm_head')));

        // uploadQ8 pads unaligned byte lengths to a multiple of 4 for writeBuffer.
        const writeLens = [];
        const gpu = makeGpu();
        const origWrite = gpu.device.queue.writeBuffer;
        gpu.device.queue.writeBuffer = (buf, off, data) => {
            writeLens.push(data.byteLength);
            return origWrite(buf, off, data);
        };
        const q8Unaligned = K.uploadQ8(gpu.device, new Uint8Array(5), new Float32Array(1), 32);
        ok('uploadQ8 pads 5-byte data to 8 bytes (multiple of 4)', writeLens[0] === 8);

        // matmulNobias throws RangeError on q8 weights when K % 4 !== 0.
        let q8Err = null;
        const encQ8 = gpu.device.createCommandEncoder();
        try {
            K.withPass(encQ8, (pass) => K.matmulNobias(gpu.device, pass, q8Unaligned, q8Unaligned, q8Unaligned, 1, 6, 4));
        } catch (e) { q8Err = e; }
        ok('matmulNobias throws RangeError on q8 when K % 4 !== 0', q8Err instanceof RangeError);

        // Zero-length ops emit 0 dispatches (no NaN workgroups), and huge N stays <= 65535 per dimension.
        const wg = [];
        const origEnc = gpu.device.createCommandEncoder;
        gpu.device.createCommandEncoder = () => ({
            beginComputePass: () => ({
                setPipeline() {}, setBindGroup() {}, end() {},
                dispatchWorkgroups(x, y, z) { wg.push([x, y, z]); },
            }),
            finish: () => ({}),
        });
        const buf = K.makeStorage(gpu.device, 64);
        const encZ = gpu.device.createCommandEncoder();
        K.withPass(encZ, (pass) => {
            K.copyF32(gpu.device, pass, buf, buf, 0);
            K.addInplace(gpu.device, pass, buf, buf, 0);
            K.roundF16(gpu.device, pass, buf, 0);
            K.siluMul(gpu.device, pass, buf, buf, buf, 0);
            K.sigmoidMul(gpu.device, pass, buf, buf, buf, 0);
            K.zeroF32(gpu.device, pass, buf, 0);
            K.addBias(gpu.device, pass, buf, buf, 0, 8);
            K.hcWrite(gpu.device, pass, buf, buf, buf, 0, 8, 4);
            K.hcExpand(gpu.device, pass, buf, buf, 0, 8, 4);
            K.rmsnorm(gpu.device, pass, buf, buf, buf, 0, 8);
        });
        eq('zero-length ops record 0 dispatches (no NaN workgroups)', wg.length, 0);

        // Huge N = 20_000_000 (78,125 workgroups > 65,535) and rmsnorm T = 70_000 (> 65,535).
        const encBig = gpu.device.createCommandEncoder();
        K.withPass(encBig, (pass) => {
            K.addInplace(gpu.device, pass, buf, buf, 20_000_000);
            K.roundF16(gpu.device, pass, buf, 20_000_000);
            K.siluMul(gpu.device, pass, buf, buf, buf, 20_000_000);
            K.sigmoidMul(gpu.device, pass, buf, buf, buf, 20_000_000);
            K.zeroF32(gpu.device, pass, buf, 20_000_000);
            K.addBias(gpu.device, pass, buf, buf, 4000, 5000);
            K.hcWrite(gpu.device, pass, buf, buf, buf, 1024, 5120, 4);
            K.hcExpand(gpu.device, pass, buf, buf, 1024, 5120, 4);
            K.rmsnorm(gpu.device, pass, buf, buf, buf, 70_000, 128);
        });
        ok('all large elementwise and rmsnorm dispatches stay within 65,535 workgroups per dimension',
            wg.length === 9 && wg.every(([x, y, z]) =>
                Number.isInteger(x) && Number.isInteger(y) && x >= 1 && x <= 65535 && y >= 1 && y <= 65535 && z >= 1));
    }

    // Bucket 07 fixes: readback unmap on prof.map() failure, mapkick unmap throw,
    // gpuprof unsigned 64-bit timestamps, attend kBias+sel rejection, rectangular
    // o_proj in randomWeights/weightBudget, getPipeline entry key & round_f16 rne16.
    console.log('\n--- bucket 07: readback unmap, mapkick, gpuprof, model & kernels');
    {
        const { mapRead } = await import('../web/model/mapkick.js');
        const { makeGpuProf } = await import('../web/model/gpuprof.js');

        // 1. Runner #pass() unmaps readback when prof?.map() rejects so the next job succeeds.
        {
            const gpu = makeGpu();
            const dTiny = {
                hidden: 8, n_layer: 1, n_heads: 2, n_kv_heads: 2, head_dim: 4,
                ffn: 16, vocab: 16, n_pos: 32, group: 1, rms_eps: 1e-5, rope_theta: 10000,
                tied_lm_head: true,
            };
            // Enable timestamp-query on stub device, enforce WebGPU mapped-state invariant
            // on MAP_READ buffers, and fail the first profiler mapAsync.
            gpu.device.features = new Set(['timestamp-query']);
            let failProfOnce = true;
            const origCreate = gpu.device.createBuffer.bind(gpu.device);
            gpu.device.createQuerySet = ({ count }) => ({ count, destroy() {} });
            gpu.device.createBuffer = (desc) => {
                const buf = origCreate(desc);
                if (desc.usage & GPUBufferUsage.MAP_READ) {
                    const isProfMap = desc.size === 4096 * 8;
                    const origMap = buf.mapAsync.bind(buf);
                    const origUnmap = buf.unmap.bind(buf);
                    let mapped = false;
                    buf.mapAsync = async (...args) => {
                        if (isProfMap && failProfOnce) {
                            failProfOnce = false;
                            throw new Error('prof map failed');
                        }
                        if (mapped) throw new Error('buffer is already mapped');
                        await origMap(...args);
                        mapped = true;
                    };
                    buf.unmap = () => { mapped = false; origUnmap(); };
                }
                return buf;
            };
            const w = M.randomWeights(gpu.device, dTiny, 7);
            const r = new Runner(gpu.device, dTiny, w, { lo: 0, hi: 3, have: 3, nMax: 16, tMax: 8, slots: 2, idleMs: 0 });
            let failed = null;
            try {
                await r.run({ k: 'job', s: 's1', pos: 0, past: 0, n: 1, ids: [1], opts: { temp: 0 }, prof: 1 }, null);
            } catch (e) { failed = e; }
            ok('Runner #pass rejects when prof.map() fails', /prof map failed/.test(failed?.message ?? ''), failed?.message);
            // Subsequent job must succeed without "buffer is already mapped" error.
            const next = await r.run({ k: 'job', s: 's2', pos: 0, past: 0, n: 1, ids: [2], opts: { temp: 0 } }, null);
            ok('readback buffer was unmapped on prof.map() failure so next job succeeds',
                typeof next.token === 'number' && Number.isInteger(next.token), JSON.stringify(next));
        }

        // 2. mapkick: if k.buf.unmap() throws, k.dead is set, k.p is cleared, and mapRead still succeeds.
        {
            let kickMaps = 0;
            const fakeDev = {
                createBuffer: () => ({
                    mapAsync: () => { kickMaps++; return Promise.resolve(); },
                    unmap: () => { throw new Error('kick unmap failed'); },
                }),
            };
            let realMapped = 0;
            const realBuf = {
                mapAsync: () => new Promise((res) => setTimeout(() => { realMapped++; res(); }, 10)),
            };
            await mapRead(fakeDev, realBuf, 0, 16, true);
            await mapRead(fakeDev, realBuf, 0, 16, true);
            ok('mapRead recovers cleanly when kick unmap() throws and disables further kicks',
                realMapped === 2 && kickMaps === 1, `realMapped=${realMapped}, kickMaps=${kickMaps}`);
        }

        // 3. gpuprof: unsigned 64-bit timestamps with bit 63 set report positive durations, not 0.
        {
            const highTs = (1n << 63n) + 1_000_000n;
            const endTs = highTs + 2_500_000n; // +2.5 ms
            const dev = {
                features: new Set(['timestamp-query']),
                createQuerySet: ({ count }) => ({ count }),
                createBuffer: ({ size }) => {
                    const ab = new ArrayBuffer(size);
                    return {
                        _ab: ab,
                        mapAsync: async () => {},
                        getMappedRange: (off, len) => ab.slice(off, off + len),
                        unmap: () => {},
                    };
                },
            };
            const prof = makeGpuProf(dev, 1);
            const enc = {
                beginComputePass: () => ({ end() {} }),
                resolveQuerySet() {},
                copyBufferToBuffer(_src, _sOff, dst) {
                    const u64 = new BigUint64Array(dst._ab);
                    u64[0] = highTs;
                    u64[1] = endTs;
                },
            };
            const p = prof.pass(enc, 'test');
            p.end();
            prof.finish(enc);
            await prof.map();
            const res = prof.collect();
            ok('gpuprof decodes bit-63 timestamps as unsigned and reports 2.5ms',
                res.gpuMs === 2.5, `got ${JSON.stringify(res)}`);
        }

        // 4. model.js: attend() rejects kBias combined with QSA sel.
        {
            const gpu = makeGpu();
            const dQsaBias = {
                hidden: 8, n_layer: 1, n_heads: 2, n_kv_heads: 2, head_dim: 4,
                ffn: 16, vocab: 16, n_pos: 32, group: 1, rms_eps: 1e-5, rope_theta: 10000,
                rot_dim: 4, attnBias: true, layer_types: ['indexed_attention'],
                indexer: { nHeads: 1, headDim: 4, budget: 4, ratio: 2, blockTopk: 2 },
            };
            const w = M.randomWeights(gpu.device, dQsaBias, 11);
            const L0 = w.layers[0];
            L0.kind = 'indexed_attention';
            L0.q_bias = K.makeStorage(gpu.device, 8 * 4);
            L0.k_bias = K.makeStorage(gpu.device, 8 * 4);
            L0.v_bias = K.makeStorage(gpu.device, 8 * 4);
            L0.indexer_qk_proj = K.makeStorage(gpu.device, 8 * 8 * 4);
            L0.indexer_q_norm = K.makeStorage(gpu.device, 4 * 4);
            L0.indexer_k_norm = K.makeStorage(gpu.device, 4 * 4);
            const cache = M.makeCache(gpu.device, dQsaBias, 32);
            const scratch = M.makeScratch(gpu.device, dQsaBias, 8, 32);
            let kBiasSelErr = null;
            const enc = gpu.device.createCommandEncoder();
            try {
                // T_past + T_new = 6 > budget + ratio - 1 = 5 so qsaIndex returns non-null sel.
                K.withPass(enc, (pass) => M.block(gpu.device, pass, dQsaBias, w, 0, cache, scratch, 1, 5));
            } catch (e) { kBiasSelErr = e; }
            ok('attend() rejects k_bias combined with QSA sparse selection (sel)',
                /k_bias.*sel|sparse/i.test(kBiasSelErr?.message ?? ''), kBiasSelErr?.message);
            ok('checkDims rejects attnBias + indexer at load time',
                M.checkDims(dQsaBias).some((p) => /attn_bias.*indexed_attention/i.test(p)),
                JSON.stringify(M.checkDims(dQsaBias)));
        }

        // 4b. model.js: checkDims handles full_attention + indexed_attention hybrids (hybrid=true, linear=undefined)
        // and validates uniform linear_attention (hybrid=false, linear set).
        {
            const { dimsFromManifest } = await import('../web/model/loader.js');
            const dIdxHybrid = dimsFromManifest({
                hidden: 8, n_layer: 2, n_head: 2, n_kv_head: 2, head_dim: 4, ffn: 16, vocab: 16,
                weight_layout: 'out_in', layer_types: ['full_attention', 'indexed_attention'],
                indexer: { n_heads: 1, head_dim: 4, budget: 4, ratio: 2 },
            });
            eq('checkDims passes on full_attention + indexed_attention hybrid without throwing',
                M.checkDims(dIdxHybrid), []);

            const dUniformLinBad = dimsFromManifest({
                hidden: 8, n_layer: 2, n_head: 2, n_kv_head: 2, head_dim: 4, ffn: 16, vocab: 16,
                weight_layout: 'out_in', layer_types: ['linear_attention', 'linear_attention'],
                linear_num_key_heads: 2, linear_num_value_heads: 3,
                linear_key_head_dim: 4, linear_value_head_dim: 4, linear_conv_kernel_dim: 4,
            });
            ok('checkDims validates linear.nV % linear.nK on uniform linear_attention',
                M.checkDims(dUniformLinBad).some((p) => /not divisible/.test(p)),
                JSON.stringify(M.checkDims(dUniformLinBad)));
        }

        // 5. model.js: randomWeights() and weightBudget() use n_heads * head_dim for o_proj.
        {
            const gpu = makeGpu();
            const dRect = {
                hidden: 8, n_layer: 2, n_heads: 4, n_kv_heads: 2, head_dim: 4,
                ffn: 16, vocab: 32, tied_lm_head: true, bytes: 4,
            }; // qDim = 16 !== hidden = 8
            const rw = M.randomWeights(gpu.device, dRect, 3);
            eq('randomWeights o_proj uses H * (n_heads * head_dim) bytes',
                rw.layers[0].o_proj.size, dRect.hidden * dRect.n_heads * dRect.head_dim * 4);
            const wb = M.weightBudget(dRect);
            const qDim = dRect.n_heads * dRect.head_dim, kvDim = dRect.n_kv_heads * dRect.head_dim;
            const wantParams = dRect.vocab * dRect.hidden + dRect.hidden
                + dRect.n_layer * (2 * dRect.hidden + 2 * qDim * dRect.hidden + 2 * kvDim * dRect.hidden + 3 * dRect.ffn * dRect.hidden);
            eq('weightBudget counts rectangular o_proj width (n_heads * head_dim)', wb.params, wantParams);
        }

        // 6. kernels.js: getPipeline keys on entry point as well as code; round_f16 reuses rne16.
        {
            let created = [];
            const fakeDev = {
                createShaderModule: ({ code }) => ({ code }),
                createComputePipeline: ({ compute: { entryPoint } }) => {
                    const p = { entryPoint };
                    created.push(entryPoint);
                    return p;
                },
            };
            const pA = K.getPipeline(fakeDev, 'fn a() {} fn b() {}', 'a');
            const pB = K.getPipeline(fakeDev, 'fn a() {} fn b() {}', 'b');
            const pA2 = K.getPipeline(fakeDev, 'fn a() {} fn b() {}', 'a');
            ok('getPipeline caches distinct pipelines per entry point on identical WGSL code',
                pA !== pB && pA === pA2 && created.join(',') === 'a,b', created.join(','));
            ok('KERNEL.round_f16 delegates to shared rne16() helper',
                K.KERNEL.round_f16.includes('fn rne16(') && K.KERNEL.round_f16.includes('rne16(a[i])'));
        }

        // 7. Issue #40: Runner.cuts does not leak on probe misses, expired leases,
        // malformed headers, cold/busy refusals, or waiting timeouts.
        {
            const gpu = makeGpu();
            const r = new Runner(gpu.device, D, weightsFor(0, 4),
                { lo: 0, hi: 4, nMax: 32, tMax: 4, slots: 1, sessions: 1,
                  pageTokens: 4, idleMs: 60_000, waitMs: 0, leaseMs: 15, peerId: 'p' });

            // Probe misses across many unique session IDs must not populate r.cuts.
            for (let i = 0; i < 50; i++) {
                eq(`probe miss ${i}`, r.probe({ k: 'probe', s: `miss-${i}`, pos: 0, hashes: ['nope'] }, 4), 0);
            }
            eq('Issue #40: probe misses never populate Runner.cuts', r.cuts.size, 0);

            // Malformed headers must fail validation before inserting into r.cuts.
            for (const bad of [
                { k: 'job', s: 'bad-n', pos: 0, past: 0, n: 0, ids: [], opts: {} },
                { k: 'job', s: 'bad-ids', pos: 0, past: 0, n: 2, ids: [1], opts: {} },
                { k: 'job', s: 'bad-past', pos: 0, past: -1, n: 1, ids: [1], opts: {} },
                { k: 'job', s: 'cold-s', pos: 0, past: 4, n: 1, ids: [1], opts: {} },
            ]) {
                let err = null;
                try { await r.run(bad, null, 4); } catch (e) { err = e; }
                ok(`Issue #40: rejected ${bad.s} without adding cut`, err !== null && !r.cuts.has(bad.s));
            }
            eq('Issue #40: Runner.cuts stays empty after malformed/cold rejections', r.cuts.size, 0);

            // Admit one active session so its page is indexed and the single session frame is busy.
            await r.run({ k: 'job', s: 'live-1', pos: 0, past: 0, n: 4, ids: [1, 2, 3, 4],
                          hash: 'h4', opts: {} }, null, 4);
            eq('Issue #40: live session has its cut recorded', r.cuts.size, 1);

            // Busy refusal (waitMs: 0) must not leak into r.cuts.
            let busyErr = null;
            try {
                await r.run({ k: 'job', s: 'busy-1', pos: 0, past: 0, n: 1, ids: [1], opts: {} }, null, 4);
            } catch (e) { busyErr = e; }
            ok('Issue #40: busy refusal does not leak into Runner.cuts',
                busyErr?.busy === true && !r.cuts.has('busy-1'));

            // Probe hit creates a lease + cut, and lease expiry sweeps both.
            eq('Issue #40: probe hit leases the indexed page',
                r.probe({ k: 'probe', s: 'probe-exp', pos: 0, hashes: ['h4'] }, 4), 1);
            ok('Issue #40: active probe lease holds its cut', r.cuts.has('probe-exp'));
            await new Promise((res) => setTimeout(res, 25));
            // Next probe triggers #sweepLeases() -> cleans up expired lease & cut.
            r.probe({ k: 'probe', s: 'probe-sweep', pos: 0, hashes: ['other'] }, 4);
            eq('Issue #40: expired probe lease sweeps its cut from Runner.cuts',
                r.cuts.has('probe-exp'), false);
            eq('Issue #40: Runner.cuts holds only the live session', r.cuts.size, 1);

            // Waiting timeout must not leak into r.cuts (even when a probe preceded it).
            const rWait = new Runner(gpu.device, D, weightsFor(0, 4),
                { lo: 0, hi: 4, nMax: 32, tMax: 4, slots: 1, sessions: 1,
                  pageTokens: 4, idleMs: 60_000, waitMs: 20, leaseMs: 60_000, peerId: 'p' });
            await rWait.run({ k: 'job', s: 'holder', pos: 0, past: 0, n: 4, ids: [1, 2, 3, 4],
                              hash: 'h4', opts: {} }, null, 4);
            let waitErr = null;
            try {
                await rWait.run({ k: 'job', s: 'waiter', pos: 0, past: 0, n: 1, ids: [1], opts: {} }, null, 4);
            } catch (e) { waitErr = e; }
            ok('Issue #40: waiting timeout rejects busy and does not leak into Runner.cuts',
                waitErr?.busy === true && !rWait.cuts.has('waiter') && rWait.cuts.size === 1);
        }

        // --- Issue #32: clearRecurrent zeroes every recurrent GPU buffer (S, histQ/K/V, pleRing) ---
        {
            const gpu = makeGpu();
            const cleared = [];
            let submits = 0;
            const origEnc = gpu.device.createCommandEncoder.bind(gpu.device);
            gpu.device.createCommandEncoder = (desc) => {
                const enc = origEnc(desc);
                enc.clearBuffer = (buf) => { cleared.push(buf); };
                return enc;
            };
            const origSubmit = gpu.device.queue.submit.bind(gpu.device.queue);
            gpu.device.queue.submit = (cbs) => { submits++; origSubmit(cbs); };

            const DH = {
                ...D,
                n_layer: 2,
                hybrid: true,
                layer_types: ['linear_attention', 'full_attention'],
                linear: { nK: 2, nV: 2, Dk: 4, Dv: 4, K4: 4, keyDim: 8, valueDim: 8, group: 1 },
                ple: { layer: 0, conv_kernel: 3, dilation: 1, hidden: 8 },
            };
            const hybridCache = M.makeCache(gpu.device, DH, 16);
            M.clearRecurrent(gpu.device, hybridCache);
            const rc0 = hybridCache.recurrent[0];
            ok('Issue #32: clearRecurrent clears S, histQ, histK, histV, and pleRing',
                [rc0.S, rc0.histQ, rc0.histK, rc0.histV, rc0.pleRing].every((b) => cleared.includes(b)));
            eq('Issue #32: clearRecurrent submits once for hybrid cache', submits, 1);

            // Attention-only cache submits nothing.
            cleared.length = 0;
            submits = 0;
            const attnCache = M.makeCache(gpu.device, D, 16);
            M.clearRecurrent(gpu.device, attnCache);
            eq('Issue #32: clearRecurrent is a no-op on non-hybrid cache', [cleared.length, submits], [0, 0]);
        }
    }
}

// --- bucket 08: DeepSeek-V4.1 (d.ds) isolated Runner path ---
console.log('\n--- bucket 08: DeepSeek-V4.1 (d.ds) Runner path');
{
    const fp4Dummy = makeGpu();
    const fp4Marker = (tag) => {
        const b = makeMxfp4Storage(fp4Dummy.device, 64, 16);
        b.__tag = tag;
        mxfp4Of(b).scales.__tag = tag;
        return b;
    };

    // 4-layer tiny DeepSeek-V4.1 topology:
    //   L0: window-only (ratio 0)
    //   L1: ratio-1 owner + source + Engram layer 0 + candidate source
    //   L2: consumer of L1 (ratio 1, non-owner, non-source: reuses L1's top-k)
    //   L3: ratio-2 owner + source + Engram layer 1
    const DS_L = 4;
    const DS_N = positions(DS_L); // 6 positions: 0=wte, 1..4=L0..L3, 5=head
    const DDS = {
        hidden: 32,
        n_layer: DS_L,
        n_heads: 2,
        n_kv_heads: 1,
        head_dim: 32,
        rot_dim: 16,
        ffn: 64,
        vocab: 37,
        n_pos: 64,
        group: 1,
        rms_eps: 1e-6,
        rope_theta: 10000,
        tied_lm_head: false,
        moe: { nExp: 4, K: 2, inter: 32, sharedInter: 32, topkProb: false },
        ds: {
            qLora: 32,
            oLora: 16,
            oGroups: 2,
            window: 8,
            compTheta: 100000,
            yarn: { factor: 4, beta_fast: 32, beta_slow: 1, mscale: 1, mscale_all_dim: 1,
                    original_max_position_embeddings: 16 },
            ratios: [0, 1, 1, 2],
            owners: [1, 3],
            sources: [1, 3],
            ownerOf: [-1, 1, 1, 3],
            sourceOf: [-1, 1, 1, 3],
            index: { nh: 2, dim: 32, topk: 4 },
            cand: { bs: 2, topk: 2, source: 1 },
            hc: { n: 4, iters: 4, eps: 1e-6 },
            routeScale: 2.5,
            swigluLimit: 7.0,
            engram: { layers: [1, 3], cols: 4, width: 8 },
        },
    };
    const DS_RW = rowWidth(DDS); // 4 * 32 + 24 = 152

    const dsBlock = (b) => {
        const tag = `L${b}`;
        const base = ['attn_norm', 'hc_attn_fn', 'hc_attn_base', 'hc_attn_scale',
                      'wq_a', 'q_norm', 'wq_b', 'wkv', 'kv_norm', 'attn_sink', 'wo_a', 'wo_b',
                      'ffn_norm', 'hc_ffn_fn', 'hc_ffn_base', 'hc_ffn_scale',
                      'router', 'router_bias', 'shared_gate', 'shared_up', 'shared_down'];
        const obj = Object.fromEntries(base.map((k) => [k, marker(tag)]));
        if (DDS.ds.owners.includes(b)) {
            for (const k of ['comp_wkv', 'comp_norm', 'idx_wk', 'idx_k_norm']) obj[k] = marker(tag);
            if (DDS.ds.ratios[b] > 1) obj.comp_wgate = marker(tag);
        }
        if (DDS.ds.sources.includes(b)) {
            obj.idx_wq_b = marker(tag);
            obj.idx_weights = marker(tag);
        }
        if (DDS.ds.engram.layers.includes(b)) {
            for (const k of ['engram_wkv', 'engram_q', 'engram_k']) obj[k] = marker(`E${b}`);
        }
        obj.experts = { gate: fp4Marker(tag), up: fp4Marker(tag), down: fp4Marker(tag) };
        return obj;
    };

    const dsWeightsFor = (lo, hi) => {
        const [bLo, bHi] = blockRange(lo, hi, DS_L);
        const w = { layers: [] };
        for (let b = bLo; b < bHi; b++) w.layers.push(dsBlock(b));
        if (lo === 0) w.wte = marker('wte');
        if (hi === DS_N) { w.norm = marker('norm'); w.lm_head = marker('head'); }
        return w;
    };

    const dsPieceFor = (p) => p === 0 ? { wte: marker('wte') }
        : p === DS_N - 1 ? { norm: marker('norm'), lm_head: marker('head') }
        : dsBlock(p - 1);

    const dsEngFor = (T) => [
        new Float32Array(T * DDS.ds.engram.cols * DDS.ds.engram.width),
        new Float32Array(T * DDS.ds.engram.cols * DDS.ds.engram.width),
    ];

    const DS_SINGLE = ['wte', 'L0', 'E1', 'L1', 'L2', 'E3', 'L3', 'norm', 'head'];

    // 1. Exact vramBytes tracking and clean destroy()
    {
        const gpu = makeGpu();
        const r = new Runner(gpu.device, DDS, dsWeightsFor(0, DS_N),
            { lo: 0, hi: DS_N, nMax: 16, tMax: 4, sessions: 2, idleMs: 0 });
        eq('d.ds initial allocated bytes match vramBytes', gpu.allocated(), r.vramBytes);
        eq('d.ds pool stub reports zero bytes and pages', [r.pool.bytes, r.pool.nPages], [0, 0]);
        eq('d.ds probe returns 0 and hasPrefix returns false',
            [r.probe({ k: 'probe', s: 'x', pos: 0, hashes: ['h'] }, DS_N), r.hasPrefix('h')], [0, false]);
        r.destroy();
        eq('d.ds destroy frees every Runner buffer', gpu.allocated(), 0);
    }

    // 2. Single-Runner full pass, warmup, Engram validation, and verify jobs
    {
        const gpu = makeGpu();
        const r = new Runner(gpu.device, DDS, dsWeightsFor(0, DS_N),
            { lo: 0, hi: DS_N, nMax: 16, tMax: 4, sessions: 1, idleMs: 0 });
        await r.warmup();
        eq('d.ds warmup does not count as real traffic', r.lastJobAt, 0);

        // Missing Engram rows on an Engram layer must be rejected.
        const noEng = await r.run({ k: 'job', s: 's1', pos: 0, past: 0, n: 2, ids: [1, 2], opts: {} },
            null, DS_N, null).then(() => null, (e) => e.message);
        ok('d.ds refuses missing Engram rows when holding an Engram layer',
            /Engram block at 2 needs 2 n-gram rows/.test(noEng), `got ${noEng}`);

        // A verify job runs (no nospec refusal): the head samples every row.
        const ver = await r.run({ k: 'job', s: 'v0', pos: 0, past: 0, n: 2, ids: [1, 2],
            drafts: [3], opts: { temperature: 0 } }, null, DS_N, dsEngFor(2)).then((v) => v, (e) => e);
        ok('d.ds runs a verify job and answers its tokens', Array.isArray(ver?.tokens) && ver.tokens.length === 1,
            ver?.message ?? JSON.stringify(ver));
        await r.release('v0');

        gpu.resetTrace();
        const out = await r.run({ k: 'job', s: 's1', pos: 0, past: 0, n: 3, ids: [1, 2, 3],
            opts: { temperature: 0 } }, null, DS_N, dsEngFor(3));
        eq('d.ds single peer dispatches wte, L0..L3 (with E1, E3), norm, head',
            gpu.takeTrace(), DS_SINGLE);
        ok('d.ds head returns sampled token at DS_N', out.at === DS_N && Number.isInteger(out.token));

        // A job past the rows held is refused; one below them is a rewind.
        const badPast = await r.run({ k: 'job', s: 's1', pos: 0, past: 4, n: 1, ids: [4],
            opts: { temperature: 0 } }, null, DS_N, dsEngFor(1)).then(() => null, (e) => e);
        ok('d.ds refuses a job past the rows held',
            /holds 3 rows, the job continues from 4/.test(badPast?.message),
            `got ${badPast?.message}`);
        const back = await r.run({ k: 'job', s: 's1', pos: 0, past: 2, n: 1, ids: [3],
            opts: { temperature: 0 } }, null, DS_N, dsEngFor(1)).then((v) => v, (e) => e);
        ok('d.ds rewinds a job below the rows held (rollback)', back?.at === DS_N, back?.message);

        const step2 = await r.run({ k: 'job', s: 's1', pos: 0, past: 3, n: 1, ids: [4],
            opts: { temperature: 0 } }, null, DS_N, dsEngFor(1));
        eq('d.ds sequential decode step advances cleanly', step2.at, DS_N);
        r.destroy();
    }

    // 3. Multi-Runner cursor walk with [T, 4*D + 24] f16 boundary hand-offs
    {
        const cuts = [0, 1, 3, 4, DS_N]; // [0,1)=wte, [1,3)=L0..L1, [3,4)=L2 (consumer of L1!), [4,6)=L3+head
        const gpus = cuts.slice(0, -1).map(() => makeGpu());
        const chain = cuts.slice(0, -1).map((lo, i) =>
            new Runner(gpus[i].device, DDS, dsWeightsFor(lo, cuts[i + 1]),
                { lo, hi: cuts[i + 1], nMax: 16, tMax: 4, sessions: 1, idleMs: 0 }));

        // Consumer-only peer [3, 4) holds L2 whose owner is L1: warmup must still work
        // because makeDsCache allocates mirror stores for referenced upstream owners.
        for (const r of chain) await r.warmup();

        for (const g of gpus) g.resetTrace();
        const T = 2;
        let pos = 0, hidden = null, token = null, side = null, sides = 0;
        while (pos < DS_N) {
            const idx = chain.findIndex((r) => r.holds(pos));
            const r = chain[idx];
            // Only supply the Engram entries this hop actually holds!
            const eng = [
                r.holds(2) ? dsEngFor(T)[0] : null,
                r.holds(4) ? dsEngFor(T)[1] : null,
            ];
            const h = { k: 'job', s: 'walk', pos, past: 0, n: T, ids: [5, 6],
                        opts: { temperature: 0 }, ...(side && { side: side.meta }) };
            if (pos === 3) {
                // L2 reads owner L1's compressed rows and L1's top-k:
                // without the side the hop cannot run.
                const bare = await r.run({ ...h, side: undefined }, hidden, cuts[idx + 1], eng)
                    .then(() => null, (e) => e.message);
                ok('d.ds hop into a consumer of an upstream owner refuses a missing side',
                    /needs a side payload/.test(bare), `got ${bare}`);
            }
            const out = await r.run(h, hidden, cuts[idx + 1], eng, side?.bytes ?? null);
            side = out.side ?? null;
            if (side) {
                sides++;
                eq(`hop exiting at ${out.at} ships owner 1's ${T} compressed rows and L1's top-k`,
                    [side.meta.owners.map(({ o, j0, n }) => [o, j0, n]), side.meta.topk],
                    [[[1, 0, T]], DDS.ds.index.topk]);
            }
            if (out.hidden) {
                eq(`hop exiting at ${out.at} packs ${T} * ${DS_RW} f16 boundary elements`,
                    out.hidden.length, T * DS_RW);
                hidden = fromF16(out.hidden);
            } else {
                hidden = null;
            }
            token = out.token ?? token;
            pos = out.at;
        }
        const combined = gpus.flatMap((g) => g.takeTrace());
        eq('d.ds multi-Runner walk dispatches identical weight list to single peer',
            combined, DS_SINGLE);
        ok('d.ds multi-Runner walk finishes with sampled token', Number.isInteger(token));
        eq('d.ds only the hop into L2 (a consumer of L1) ships a side', sides, 1);

        // A decode step ships only the new compressed row (j0 = T).
        const h1 = await chain[0].run({ k: 'job', s: 'walk', pos: 0, past: T, n: 1, ids: [7],
            opts: { temperature: 0 } }, null, 1, [null, null]);
        const h2 = await chain[1].run({ k: 'job', s: 'walk', pos: 1, past: T, n: 1, ids: [7],
            opts: { temperature: 0 } }, fromF16(h1.hidden), 3, [dsEngFor(1)[0], null]);
        eq('d.ds a decode hop ships owner 1\'s one new row', h2.side.meta.owners, [{ o: 1, j0: T, n: 1 }]);

        // The boundary log keeps the side at absolute positions, so a replay
        // re-chunks it: [0, T + 1) is the walk's side and the decode's, joined.
        const log = chain[1].logs.get('walk').get(3);
        const all = log.sliceSide(0, T + 1);
        eq('d.ds the boundary log slices the side of both jobs as one',
            all.meta.owners, [{ o: 1, j0: 0, n: T + 1 }]);
        const rowB = DDS.head_dim * 2, keyB = DDS.ds.index.dim * 2;
        const joined = [...log.sliceSide(0, T).bytes.subarray(0, T * rowB),
                        ...h2.side.bytes.subarray(0, rowB)];
        eq('d.ds and its compressed rows are the ones shipped, in order',
            [...all.bytes.subarray(0, (T + 1) * rowB)], joined);
        // L2 reuses L1's top-k, so a top-k row per token follows; no mask
        // (no masked source reads L1's store downstream).
        const k = DDS.ds.index.topk;
        ok('d.ds followed by the indexer keys, then a top-k row per token',
            all.meta.keepWords === 0 && all.meta.topk === k
                && all.meta.topk16 === true
                && all.bytes.byteLength === (T + 1) * (rowB + keyB) + Math.ceil((T + 1) * k * 2 / 4) * 4,
            JSON.stringify({ meta: all.meta, bytes: all.bytes.byteLength }));

        // A replacement for [3, 4) rebuilt from the log alone (route.js
        // replay()) then takes the live job after it.
        const gR = makeGpu();
        const fresh = new Runner(gR.device, DDS, dsWeightsFor(3, 4),
            { lo: 3, hi: 4, nMax: 16, tMax: 4, sessions: 1, idleMs: 0 });
        await fresh.warmup();
        const H = DS_RW;
        const rep = await fresh.run({ k: 'job', s: 'walk', pos: 3, past: 0, n: T, replay: true,
            side: log.sliceSide(0, T).meta }, fromF16(log.rows.subarray(0, T * H)), 4, null,
            log.sliceSide(0, T).bytes);
        eq('d.ds a replayed chunk with its side rebuilds the replacement', rep.at, 4);
        const live = await fresh.run({ k: 'job', s: 'walk', pos: 3, past: T, n: 1,
            opts: { temperature: 0 }, side: h2.side.meta }, fromF16(h2.hidden), 4, null, h2.side.bytes);
        eq('d.ds and the live decode job continues on it', live.at, 4);
        fresh.destroy();
        for (const r of chain) r.destroy();
    }

    // 4. Incremental fill and bidirectional growth / rollback keep vramBytes exact
    {
        const gpu = makeGpu();
        const r = new Runner(gpu.device, DDS, { layers: [] },
            { lo: 2, hi: 4, have: 2, nMax: 16, tMax: 4, sessions: 1, idleMs: 0 });
        eq('d.ds empty Runner [2,4) have=2 vramBytes matches allocated', gpu.allocated(), r.vramBytes);
        r.append(dsPieceFor(2));
        r.append(dsPieceFor(3));
        eq('d.ds filled [2,4) vramBytes matches allocated', gpu.allocated(), r.vramBytes);

        // Grow left onto position 1 (L0) and cancel/undo/commit.
        r.growLeft();
        r.cancelGrowLeft();
        eq('d.ds cancelGrowLeft leaves lo at 2', r.lo, 2);
        r.growLeft();
        r.prepend(dsPieceFor(1));
        eq('d.ds prepend L0 updates lo and keeps vramBytes exact', [r.lo, gpu.allocated()], [1, r.vramBytes]);
        r.undoPrepend();
        eq('d.ds undoPrepend restores lo=2 and frees L0 cache', [r.lo, gpu.allocated()], [2, r.vramBytes]);
        r.growLeft();
        r.prepend(dsPieceFor(1));
        r.growLeft();
        r.prepend(dsPieceFor(0));

        // Grow right onto positions 4 (L3) and 5 (head) with undoAppend check.
        r.growRight();
        r.cancelGrowRight();
        eq('d.ds cancelGrowRight leaves hi at 4', r.hi, 4);
        r.growRight();
        r.append(dsPieceFor(4));
        eq('d.ds growRight+append L3 keeps vramBytes exact', [r.have, gpu.allocated()], [5, r.vramBytes]);
        r.undoAppend();
        eq('d.ds undoAppend restores hi=4 and frees L3 cache', [r.hi, r.have, gpu.allocated()], [4, 4, r.vramBytes]);
        r.growRight();
        r.append(dsPieceFor(4));
        r.growRight();
        r.append(dsPieceFor(5));
        eq('d.ds grown [0, 6) keeps vramBytes exact', [r.lo, r.have, gpu.allocated()], [0, DS_N, r.vramBytes]);

        gpu.resetTrace();
        await r.run({ k: 'job', s: 'grown', pos: 0, past: 0, n: 2, ids: [1, 2],
            opts: { temperature: 0 } }, null, DS_N, dsEngFor(2));
        eq('d.ds Runner grown from middle out dispatches full DS_SINGLE trace',
            gpu.takeTrace(), DS_SINGLE);
        r.destroy();
    }

    // 5. Verify jobs and W-deep rollback (stage.js #dsSeek). The stub does no
    // arithmetic (the numerics are web/dev/verify-dsv41.js's), so this checks
    // the control: which starts are accepted and which refused (and how),
    // that a start inside a ratio-2 group restores L3's carry from its
    // checkpoints (the copy binds the checkpoint ring, then the carry), and
    // that every peer of a chain rewinds on `past` alone, its boundary log
    // following.
    {
        const W = 4;
        const gpu = makeGpu();
        const r = new Runner(gpu.device, DDS, dsWeightsFor(0, DS_N),
            { lo: 0, hi: DS_N, nMax: 32, tMax: 4, sessions: 1, idleMs: 0, specDepth: W });
        eq('d.ds rollback checkpoints are in vramBytes', gpu.allocated(), r.vramBytes);
        const frame = r.free[0];
        ok('d.ds a ratio-2 owner gets a checkpoint ring of W + 2 rows, a ratio-1 owner none',
            frame.ck[3]?.rows === W + 2 && !frame.ck[1], JSON.stringify(Object.keys(frame.ck)));
        eq('d.ds the window ring has max(tMax, W) slots past the window', frame.ring, DDS.ds.window + W);
        frame.ck[3].kv.__tag = 'ck.kv'; frame.ck[3].g.__tag = 'ck.g';
        frame.pend[3].kv.__tag = 'pend.kv'; frame.pend[3].g.__tag = 'pend.g';
        const restores = (trace) => trace.filter((t, i) => t === 'ck.kv' && trace[i + 1] === 'pend.kv').length
            + trace.filter((t, i) => t === 'ck.g' && trace[i + 1] === 'pend.g').length;
        const job = (past, ids, extra = {}) => r.run({ k: 'job', s: 'v', pos: 0, past, n: ids.length, ids,
            opts: { temperature: 0 }, ...extra }, null, DS_N, dsEngFor(ids.length)).then((v) => v, (e) => e);

        await job(0, [1, 2, 3]);                       // positions 0..2: L3 carries row 2
        // The stub's logits are zeros, so every row samples token 0: drafts
        // [0, 9, 9] keep two rows (0 accepted, then 0 against 9).
        gpu.resetTrace();
        const v = await job(3, [5, 0, 9, 9], { drafts: [0, 9, 9] });
        eq('d.ds a verify of 4 rows samples until the first mismatch', v.tokens, [0, 0]);
        ok('d.ds and leaves a checkpoint of its rows (no restore)', restores(gpu.takeTrace()) === 0);
        const fr = r.live.get('v');
        eq('d.ds the frontier is the verify\'s end', [fr.hi, fr.fed.get(3)], [7, 7]);
        // Kept 2: the next job starts at 5, inside the group (4, 5).
        const seeks0 = r.counts.seeks ?? 0;
        const n1 = await job(5, [0]);
        ok('d.ds the job at past + kept (5, inside a ratio-2 group) runs', n1?.at === DS_N, n1?.message);
        eq('d.ds it rewound once and restored L3\'s carry (kv and gate, one row)',
            [(r.counts.seeks ?? 0) - seeks0, restores(gpu.takeTrace())], [1, 2]);
        eq('d.ds the carry after it is (5 + 1) % 2', fr.pendN[3], 0);
        // A rewind to an even start (a group boundary) restores no rows.
        await job(6, [0, 0]);
        gpu.resetTrace();
        const n2 = await job(6, [1]);
        ok('d.ds a rewind onto a group boundary runs', n2?.at === DS_N, n2?.message);
        eq('d.ds and copies no carry rows', [restores(gpu.takeTrace()), fr.pendN[3]], [0, 1]);

        // W one-row frames streamed, then a rewind W deep: allowed.
        for (let p = 7; p < 7 + W; p++) await job(p, [9]);
        const wDeep = await job(7, [1]);
        ok(`d.ds a rewind exactly W = ${W} deep runs`, wDeep?.at === DS_N, wDeep?.message);
        for (let p = 8; p < 8 + W; p++) await job(p, [9]);
        const tooDeep = await job(7, [1]);
        ok('d.ds a rewind W + 1 deep is refused, loudly (deep), as no longer cached',
            tooDeep?.deep === true && /past the rollback depth 4/.test(tooDeep.message), tooDeep?.message);
        eq('d.ds and the refusal changed nothing', [fr.hi, fr.fed.get(0)], [12, 12]);
        // cpos: the settled watermark. A frame carrying cpos 10 forbids any
        // later start at or below it.
        const c1 = await job(12, [1], { cpos: 10 });
        ok('d.ds a job carrying cpos runs', c1?.at === DS_N, c1?.message);
        const belowFloor = await job(10, [1]);
        ok('d.ds a rewind to the settled watermark is refused',
            belowFloor?.deep === true && /settled watermark 10/.test(belowFloor.message), belowFloor?.message);
        const atFloor = await job(11, [1]);
        ok('d.ds a rewind to cpos + 1 runs', atFloor?.at === DS_N, atFloor?.message);
        // epoch: a job of an older epoch than the session's is fenced.
        await job(12, [1], { epoch: 3 });
        const fenced = await job(13, [1], { epoch: 2 });
        ok('d.ds a job of an older epoch is refused fenced', fenced?.fenced === true, fenced?.message);
        eq('d.ds and changed nothing', fr.hi, 13);
        // The head's own loop (auto) never rewinds: behind is a duplicate.
        const dup = await job(12, [1], { auto: true });
        ok('d.ds an auto job behind the frontier is a stale duplicate', dup?.stale === true, dup?.message);
        // A restart from 0 clears the watermark.
        const re = await job(0, [1, 2]);
        ok('d.ds a restart from 0 runs and clears the watermark', re?.at === DS_N && fr.floor === 0, re?.message);
        r.destroy();
    }

    // 6. A chain: a verify job crosses every peer with its side payload, the
    // next job starts inside it, and each peer rewinds on `past` alone. The
    // boundary log is truncated to the kept rows plus the new job's.
    {
        const cuts = [0, 3, 4, DS_N];   // [0,3)=wte,L0,L1  [3,4)=L2 (consumer)  [4,6)=L3+head
        const gpus = cuts.slice(0, -1).map(() => makeGpu());
        const chain = cuts.slice(0, -1).map((lo, i) =>
            new Runner(gpus[i].device, DDS, dsWeightsFor(lo, cuts[i + 1]),
                { lo, hi: cuts[i + 1], nMax: 32, tMax: 4, sessions: 1, idleMs: 0 }));
        const walk = async (past, ids, extra = {}) => {
            const T = ids.length;
            let pos = 0, hidden = null, side = null, out = null;
            while (pos < DS_N) {
                const idx = chain.findIndex((x) => x.holds(pos));
                const x = chain[idx];
                const eng = [x.holds(2) ? dsEngFor(T)[0] : null, x.holds(4) ? dsEngFor(T)[1] : null];
                out = await x.run({ k: 'job', s: 'cv', pos, past, n: T, ids, opts: { temperature: 0 },
                    ...extra, ...(side && { side: side.meta }) }, hidden, cuts[idx + 1], eng, side?.bytes ?? null);
                side = out.side ?? null;
                hidden = out.hidden ? fromF16(out.hidden) : null;
                pos = out.at;
            }
            return out;
        };
        await walk(0, [1, 2, 3]);
        const v = await walk(3, [5, 0, 9, 9], { drafts: [0, 9, 9] });
        eq('d.ds a chain verify returns the head\'s tokens', v.tokens, [0, 0]);
        const logLen = () => chain[0].logs.get('cv').get(3).len;
        eq('d.ds the first peer\'s boundary log holds the verify\'s 4 rows', logLen(), 7);
        const seeks = () => chain.map((x) => x.counts.seeks ?? 0);
        const before = seeks();
        const n = await walk(5, [0]);
        ok('d.ds the job at past + kept crosses the chain', Number.isInteger(n.token));
        eq('d.ds every peer rewound once on past alone', seeks().map((k, i) => k - before[i]), [1, 1, 1]);
        eq('d.ds the boundary log now ends at the kept rows plus the new one', logLen(), 6);
        eq('d.ds its side log was cut there too (L1\'s rows to 6)',
            chain[0].logs.get('cv').get(3).sliceSide(0, 6).meta.owners, [{ o: 1, j0: 0, n: 6 }]);
        for (const x of chain) x.destroy();
    }
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
