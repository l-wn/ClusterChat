// DeepSeek V4.1's forward pass (model/dsv41.js) against the oracle of
// tools/dump_tiny_dsv41_oracle.py: every block's 4-stream output and its pre
// mixes, the final norm and the logits of a one-pass prefill; the same
// prefill cut into chunks (the ratio-2 compressor's carried row, the window
// ring across passes); and 20 steps of incremental greedy decode against the
// oracle's walk.
//
// Opened by web/dev/dsv41.html (tools/verify.gpu.mjs target tiny-dsv41):
//   ?weights=<converted dir>&hf=<release-format dir>&oracle=<oracle dir>
// The Engram rows are read by HTTP range from the release-format shards, as
// a peer would, with the token map built from its tokenizer.json.

import { F32, readF32, withPass, makeStorage, uploadF32 } from '../model/kernels.js';
import { setWgslLanguageFeatures, dsCaps } from '../model/kernels-dsv41.js';
import { loadManifest, dimsFromManifest, checkManifest, loadClient, loadBlock, loadDspark } from '../model/loader.js';
import { makeDsCache, makeDsScratch, dsEmbed, dsLayer, dsHead, makeDsDrafter, makeDsDraftCache, dsAttachMainHidden,
         dsDraftAdvance, dsDraft, dsDraftRead } from '../model/dsv41.js';
import { makeGpuProf } from '../model/gpuprof.js';
import { Runner } from '../model/stage.js';
import { tokenMap, EngramHasher, EngramRows, engramInputs } from '../engram.js';
import { loadNpy, loadJson } from './npy.js';

const q = new URLSearchParams(location.search);
const WEIGHTS = q.get('weights'), HF = q.get('hf'), ORACLE = q.get('oracle');
// The per-block and logits tolerance: exact-ish for the f32 conversion;
// a q8 conversion (requantized dense weights) passes ?tol=.
const TOL = Number(q.get('tol') ?? 1e-4);
const out = document.getElementById('log');
const log = (s) => { console.log(s); if (out) out.textContent += `${s}\n`; };

function relErr(got, want) {
    let worst = 0, scale = 0;
    for (let i = 0; i < want.length; i++) {
        worst = Math.max(worst, Math.abs(got[i] - want[i]));
        scale = Math.max(scale, Math.abs(want[i]));
    }
    return worst / (scale || 1);
}
const argmax = (a, off, n) => { let b = 0; for (let i = 1; i < n; i++) if (a[off + i] > a[off + b]) b = i; return b; };

async function main() {
    const gpu = navigator.gpu;
    setWgslLanguageFeatures(gpu.wgslLanguageFeatures);
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    const want = 4 * 2 ** 30;
    const device = await adapter.requestDevice({
        requiredFeatures: ['shader-f16', 'subgroups', 'timestamp-query'].filter((f) => adapter.features.has(f)),
        requiredLimits: {
            maxBufferSize: Math.min(want, adapter.limits.maxBufferSize),
            maxStorageBufferBindingSize: Math.min(want, adapter.limits.maxStorageBufferBindingSize),
            maxStorageBuffersPerShaderStage: Math.min(16, adapter.limits.maxStorageBuffersPerShaderStage),
            maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
        },
    });
    device.addEventListener('uncapturederror', (e) => log(`ERROR GPU: ${e.error.message}`));
    log(`caps ${JSON.stringify(dsCaps(device))}`);

    const manifest = await loadManifest(WEIGHTS);
    const d = dimsFromManifest(manifest);
    const problems = checkManifest(manifest, d);
    if (problems.length) { log(`FAIL manifest: ${problems.join('; ')}`); return; }
    const w = await loadClient(device, { baseUrl: WEIGHTS, manifest, d });
    w.layers = [];
    for (let L = 0; L < d.n_layer; L++) w.layers.push(await loadBlock(device, { baseUrl: WEIGHTS, manifest, d, index: L }));
    log(`loaded ${manifest.model} (${manifest.dtype}), ${d.n_layer} layers`);

    // Engram: the token map from the tokenizer, rows from the shards by range.
    const tok = await (await fetch(`${HF}/tokenizer.json`)).json();
    const { map, classes } = tokenMap(tok);
    const rows = [];
    const reader = { async read(path, from, to) {
        const r = await fetch(`${HF}/${path}`, { headers: { Range: `bytes=${from}-${to - 1}` } });
        return new Uint8Array(await r.arrayBuffer());
    } };
    const hasher = new EngramHasher(manifest.engram, map);
    const tables = manifest.engram.tables.map((t) => new EngramRows(t, reader));
    let pass_ = 0, fail = 0;
    const row = (ok, name, detail) => { ok ? pass_++ : fail++; log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(48)} ${detail}`); };
    row(classes === manifest.engram.compressed_vocab, 'engram token map classes', `${classes}`);

    const tokens = await loadJson(`${ORACLE}/tokens.json`);
    const ids = tokens.input_ids, T = ids.length;
    const greedy = await loadJson(`${ORACLE}/decode_greedy.json`);
    const N_max = T + greedy.generated_ids.length + 8, T_max = T;
    const s = makeDsScratch(device, d, T_max, N_max);
    const D = d.hidden;

    // One pass of `chunk` ids at T_past over cache c; the logits of its rows.
    async function run(c, chunk, T_past, history) {
        const n = chunk.length;
        device.queue.writeBuffer(s.ids, 0, new Float32Array(chunk));   // ids are f32 (gather_embed)
        const eng = await engramInputs(hasher, tables, chunk, history);
        eng.forEach((a, li) => device.queue.writeBuffer(s.engRows[li], 0, a));
        const enc = device.createCommandEncoder();
        withPass(enc, (pass) => {
            dsEmbed(device, pass, d, w, s, n);
            let prev = s.mixInit;
            for (let L = 0; L < d.n_layer; L++) prev = dsLayer(device, pass, d, w.layers[L], L, c, s, n, T_past, prev);
            dsHead(device, pass, d, w, s, n, prev);
        });
        device.queue.submit([enc.finish()]);
        return readF32(device, s.logits, n * d.vocab * F32);
    }

    // ?bisect=<q8 dir>: layer 0 with each tensor swapped for the q8 build's,
    // one at a time, to find a q8 path that is wrong rather than noisy.
    if (q.get('bisect')) {
        const m8 = await loadManifest(q.get('bisect'));
        const w8 = await loadBlock(device, { baseUrl: q.get('bisect'), manifest: m8, d, index: 0 });
        const c8 = await loadClient(device, { baseUrl: q.get('bisect'), manifest: m8, d });
        const wx = (await loadNpy(`${ORACLE}/block_00_out.npy`)).data;
        device.queue.writeBuffer(s.ids, 0, new Float32Array(ids));
        const eng = await engramInputs(hasher, tables, ids, []);
        eng.forEach((a, li) => device.queue.writeBuffer(s.engRows[li], 0, a));
        for (const name of ['(none)', 'wte', ...Object.keys(w8).filter((k) => k !== 'experts' && k !== 'kind')]) {
            const c = makeDsCache(device, d, N_max, T_max, { f32: true });
            const lw = { ...w.layers[0] };
            const cw = { ...w };
            if (name === 'wte') cw.wte = c8.wte; else if (name !== '(none)') lw[name] = w8[name];
            const enc = device.createCommandEncoder();
            withPass(enc, (pass) => { dsEmbed(device, pass, d, cw, s, T); dsLayer(device, pass, d, lw, 0, c, s, T, 0, s.mixInit); });
            device.queue.submit([enc.finish()]);
            log(`bisect ${name.padEnd(14)} ${relErr(await readF32(device, s.x, T * 4 * D * F32), wx).toExponential(2)}`);
        }
        return;
    }

    // 1. Prefill in one pass, layer by layer: each layer is run in its own
    // pass so its output can be read before the next overwrites s.x.
    {
        const c = makeDsCache(device, d, N_max, T_max, { f32: true });
        device.queue.writeBuffer(s.ids, 0, new Float32Array(ids));
        const eng = await engramInputs(hasher, tables, ids, []);
        eng.forEach((a, li) => device.queue.writeBuffer(s.engRows[li], 0, a));
        const emb = await loadNpy(`${ORACLE}/embeddings.npy`);
        let enc = device.createCommandEncoder();
        withPass(enc, (pass) => dsEmbed(device, pass, d, w, s, T));
        device.queue.submit([enc.finish()]);
        const ee = relErr(await readF32(device, s.emb, T * D * F32), emb.data);
        row(ee < 1e-6, 'embeddings', ee.toExponential(2));
        let prev = s.mixInit;
        let worst = 0;
        for (let L = 0; L < d.n_layer; L++) {
            enc = device.createCommandEncoder();
            const p0 = prev;
            withPass(enc, (pass) => { prev = dsLayer(device, pass, d, w.layers[L], L, c, s, T, 0, p0); });
            device.queue.submit([enc.finish()]);
            const x = await readF32(device, s.x, T * 4 * D * F32);
            const mix = await readF32(device, prev, T * 24 * F32);
            const pre = Float32Array.from({ length: T * 4 }, (_, i) => mix[Math.floor(i / 4) * 24 + (i % 4)]);
            const L2 = String(L).padStart(2, '0');
            const wx = (await loadNpy(`${ORACLE}/block_${L2}_out.npy`)).data;
            const wp = (await loadNpy(`${ORACLE}/block_${L2}_pre.npy`)).data;
            const ex = relErr(x, wx), ep = relErr(pre, wp);
            worst = Math.max(worst, ex);
            row(ex < TOL && ep < TOL, `block ${L2} (out, pre)`, `${ex.toExponential(2)} ${ep.toExponential(2)}`);
        }
        enc = device.createCommandEncoder();
        withPass(enc, (pass) => dsHead(device, pass, d, w, s, T, prev));
        device.queue.submit([enc.finish()]);
        const fn = await readF32(device, s.h, T * D * F32);
        row(relErr(fn, (await loadNpy(`${ORACLE}/final_norm.npy`)).data) < TOL, 'final norm', '');
        const lg = await readF32(device, s.logits, T * d.vocab * F32);
        const wl = (await loadNpy(`${ORACLE}/logits.npy`)).data;
        row(relErr(lg, wl) < TOL, 'logits, every row', relErr(lg, wl).toExponential(2));
        const next = await loadJson(`${ORACLE}/next_token.json`);
        const am = argmax(lg, (T - 1) * d.vocab, d.vocab);
        row(am === next.next_id, "next token", `${am} (oracle ${next.next_id})`);
        s.prefillLogits = lg;
    }

    // 2. The same prompt in chunks of 7, 6, 11 (odd: the compressor carries a
    // row; the window ring spans passes): the last row's logits match.
    {
        const c = makeDsCache(device, d, N_max, T_max, { f32: true });
        let at = 0, lg = null;
        for (const n of [7, 6, 11]) {
            lg = await run(c, ids.slice(at, at + n), at, ids.slice(0, at));
            at += n;
        }
        const last = lg.subarray(10 * d.vocab, 11 * d.vocab);
        const want = s.prefillLogits.subarray((T - 1) * d.vocab, T * d.vocab);
        row(relErr(last, want) < 1e-5, 'chunked prefill (7, 6, 11) = one pass', relErr(last, want).toExponential(2));
    }

    // 3. Incremental greedy decode from the prefill.
    {
        const c = makeDsCache(device, d, N_max, T_max, { f32: true });
        let lg = await run(c, ids, 0, []);
        const hist = [...ids];
        const got = [];
        let tok_ = argmax(lg, (T - 1) * d.vocab, d.vocab);
        for (let i = 0; i < greedy.generated_ids.length; i++) {
            got.push(tok_);
            if (i === greedy.generated_ids.length - 1) break;
            lg = await run(c, [tok_], hist.length, hist);
            hist.push(tok_);
            tok_ = argmax(lg, 0, d.vocab);
        }
        const agree = got.filter((t, i) => t === greedy.generated_ids[i]).length;
        row(agree === got.length, `greedy decode ${got.length} steps`, `${agree}/${got.length} [${got.join(',')}]`);
    }

    // 4. The DSpark drafter (dsv41.js dsDraft*) against dspark.json /
    // dspark_*.npy: main_hidden from the backbone's pass, the 20 drafts with
    // the rings fed the oracle's main_hidden, the same walk with the rings
    // advanced one committed row at a time from the GPU's own decode, a
    // runtime block of 8 (dspark_b8.*), and the draft's GPU time.
    if (d.mtp?.dspark) {
        const p = d.mtp.dspark, V = d.vocab, NT = p.targets.length, BMAX = 8;
        const oj = await loadJson(`${ORACLE}/dspark.json`);
        const oLg = (await loadNpy(`${ORACLE}/dspark_logits.npy`)).data;
        const oCf = (await loadNpy(`${ORACLE}/dspark_confidence.npy`)).data;
        const oMH = (await loadNpy(`${ORACLE}/dspark_main_hidden.npy`)).data;
        const full = oj.full_ids, B = p.blockSize;
        const m = await loadDspark(device, { baseUrl: WEIGHTS, manifest, d });
        const dr = makeDsDrafter(device, d, m, { wte: w.wte, head: w.lm_head ?? w.wte, blockMax: BMAX, tMax: T_max });
        dsAttachMainHidden(device, d, s);
        log(`drafter: ${p.stages} stages, block ${B} (max ${BMAX}), ${(m.bytes / 1024).toFixed(0)} KiB weights, `
            + `${(dr.bytes / 1024).toFixed(0)} KiB scratch`);
        const staging = makeStorage(device, T_max * NT * D * F32);
        // Rows [from, to) of the oracle's main_hidden into the rings, in
        // passes of at most tMax rows.
        const feed = async (dc, from, to) => {
            for (let a = from; a < to; a += dr.tMax) {
                const n = Math.min(dr.tMax, to - a);
                device.queue.writeBuffer(staging, 0, oMH.subarray(a * NT * D, (a + n) * NT * D));
                const enc = device.createCommandEncoder();
                withPass(enc, (pass) => dsDraftAdvance(device, pass, dr, dc, staging, n, a));
                device.queue.submit([enc.finish()]);
            }
        };
        // The block's first token as a number, or (gpuTok) read from an f32
        // id already on the GPU, as a head's argmax would be.
        const fullBuf = uploadF32(device, Float32Array.from(full));
        const draftAt = async (dc, P, bs = B, gpuTok = false) => {
            const enc = device.createCommandEncoder();
            const token = gpuTok ? { buf: fullBuf, off: P } : full[P];
            withPass(enc, (pass) => dsDraft(device, pass, dr, dc, token, P, { blockSize: bs }));
            device.queue.submit([enc.finish()]);
            const out = await dsDraftRead(device, dr, bs);
            out.logits = await readF32(device, dr.s.logits, bs * V * F32);
            return out;
        };
        // Steps against the oracle: ids agreeing, worst logits and confidence errors.
        const score = (got, want, k) => {
            const wl = oLg.subarray(k * B * V, (k + 1) * B * V), wc = oCf.subarray(k * B, (k + 1) * B);
            return { ok: got.ids.every((t, i) => t === want.draft_ids[i]),
                     el: relErr(got.logits, wl), ec: relErr(Float32Array.from(got.confidence), wc) };
        };
        const summary = (rs) => {
            const agree = rs.filter((r) => r.ok).length;
            const el = Math.max(...rs.map((r) => r.el)), ec = Math.max(...rs.map((r) => r.ec));
            const mid = rs.map((r) => r.el).sort((x, y) => x - y)[rs.length >> 1];
            return { agree, el, ec, ok: agree === rs.length && el < TOL && ec < TOL,
                     text: `${agree}/${rs.length} ids; logits ${el.toExponential(2)} (median ${mid.toExponential(2)}), `
                         + `confidence ${ec.toExponential(2)}` };
        };

        // 4a. The prefill pass's main_hidden (targets' inputs, stream means).
        {
            const c = makeDsCache(device, d, N_max, T_max, { f32: true });
            await run(c, ids, 0, []);
            const mh = await readF32(device, s.mainHidden, T * NT * D * F32);
            const e = relErr(mh, oMH.subarray(0, T * NT * D));
            row(e < TOL, `dspark main_hidden (prefill, layers ${p.targets})`, e.toExponential(2));
        }

        // 4b. Every step from rings rebuilt from the oracle's rows (one cache,
        // rewound to 0 each step: an advance may restart below `fed`).
        {
            const dc = makeDsDraftCache(device, dr, { f32: true });
            const rs = [];
            for (let k = 0; k < oj.steps.length; k++) {
                const st = oj.steps[k];
                dc.fed = 0;
                await feed(dc, 0, st.pos);
                rs.push(score(await draftAt(dc, st.pos, B, true), st, k));
            }
            const r = summary(rs);
            row(r.ok, `dspark drafts, rings from oracle rows (${oj.steps.length})`, r.text);
            // The serving layout: f16 rings where the device has shader-f16.
            const d16 = makeDsDraftCache(device, dr);
            if (d16.f16) {
                const r16 = [];
                for (let k = 0; k < oj.steps.length; k++) {
                    d16.fed = 0;
                    await feed(d16, 0, oj.steps[k].pos);
                    r16.push(score(await draftAt(d16, oj.steps[k].pos), oj.steps[k], k));
                }
                const t = summary(r16);
                row(t.agree === r16.length, 'dspark drafts, f16 rings (ids)', t.text);
            }
        }

        // 4c. The walk: prefill, then one committed row per step from the
        // GPU's own decode (s.mainHidden), drafting lazily before each.
        {
            const c = makeDsCache(device, d, N_max, T_max, { f32: true });
            const dc = makeDsDraftCache(device, dr, { f32: true });
            const advance = () => {
                const enc = device.createCommandEncoder();
                const n = dc.n;
                withPass(enc, (pass) => dsDraftAdvance(device, pass, dr, dc, s.mainHidden, n, dc.fed));
                device.queue.submit([enc.finish()]);
            };
            await run(c, ids, 0, []);
            dc.n = T;
            advance();
            const rs = [];
            for (let k = 0; k < oj.steps.length; k++) {
                const P = oj.steps[k].pos;
                if (k) {
                    await run(c, [full[P - 1]], P - 1, full.slice(0, P - 1));
                    dc.n = 1;
                    advance();
                }
                rs.push(score(await draftAt(dc, P), oj.steps[k], k));
            }
            const r = summary(rs);
            row(r.ok, `dspark walk, one committed row per step (${rs.length})`, r.text);
        }

        // 4d. A runtime block of 8 (the trained size is 3; extra slots noise).
        try {
            const ob = await loadJson(`${ORACLE}/dspark_b8.json`);
            const obl = (await loadNpy(`${ORACLE}/dspark_b8_logits.npy`)).data;
            const dc = makeDsDraftCache(device, dr, { f32: true });
            let agree = 0, el = 0, ec = 0;
            for (let k = 0; k < ob.steps.length; k++) {
                const st = ob.steps[k];
                dc.fed = 0;
                await feed(dc, 0, st.pos);
                const got = await draftAt(dc, st.pos, ob.block_size);
                if (got.ids.every((t, i) => t === st.draft_ids[i])) agree++;
                el = Math.max(el, relErr(got.logits, obl.subarray(k * ob.block_size * V, (k + 1) * ob.block_size * V)));
                ec = Math.max(ec, relErr(Float32Array.from(got.confidence), st.confidence));
            }
            row(agree === ob.steps.length && el < TOL && ec < TOL, `dspark block ${ob.block_size} (runtime override)`,
                `${agree}/${ob.steps.length} ids; logits ${el.toExponential(2)}, confidence ${ec.toExponential(2)}`);
        } catch (e) {
            log(`(no dspark_b8 oracle: ${e.message})`);
        }

        // 4e. Draft cost: the GPU time of one draft's pass (timestamp
        // queries), median of 20, at the trained block and at 8.
        if (device.features.has('timestamp-query')) {
            const dc = makeDsDraftCache(device, dr);
            await feed(dc, 0, T);
            for (const bs of [B, BMAX]) {
                const gpu = [], wall = [];
                for (let i = 0; i < 25; i++) {
                    const prof = makeGpuProf(device, 1);
                    const t0 = performance.now();
                    const enc = device.createCommandEncoder();
                    withPass(enc, (pass) => dsDraft(device, pass, dr, dc, full[T], T, { blockSize: bs }), 'draft', prof);
                    prof.finish(enc);
                    device.queue.submit([enc.finish()]);
                    await dsDraftRead(device, dr, bs);
                    await prof.map();
                    wall.push(performance.now() - t0);
                    if (i >= 5) gpu.push(prof.collect().gpuMs); else prof.collect();
                }
                const med = (a) => a.sort((x, y) => x - y)[a.length >> 1];
                log(`draft cost, block ${bs}: GPU ${med(gpu).toFixed(3)} ms (median of ${gpu.length}), `
                    + `submit to ids ${med(wall).toFixed(2)} ms`);
            }
        }
    }
    // 5. Speculation on the Runner (stage.js #ds*, S3), held to the Runner's
    // own one-row greedy decode, bit for bit:
    //   5a  W-deep rollback: one-row frames streamed past the committed path
    //       (wrong tokens after a kept prefix), then the next frame's start
    //       rewinds up to W = 16 rows, across ratio-2 and ratio-1 boundaries,
    //       onto group starts and onto the positions that complete a group,
    //       deeper than the window (8). Every frame on the committed path
    //       must give the sequential decode's logits. Then with NaN poured
    //       into every slot the rejected frames wrote (they must never be
    //       read), and the mutations: each restored region left unrestored
    //       (kv carry, gate carry, carry count) and a window ring without its
    //       rollback slack must each break it.
    //   5b  a T-row verify's rows equal the one-row decode's logits, T = 2..8,
    //       at index top-k 4 (the model's), 16 and 32 (the selection
    //       discriminates once a store holds more rows than k).
    //   5c  greedy with speculation == plain greedy, token for token: drafts
    //       from the DSpark drafter (dsDraft, advanced over the kept rows),
    //       forced wrong drafts (zero accept) and the plain run's own tokens
    //       (full accept).
    //   5d  costs: the checkpoint write per pass, a 16-deep seek, verify vs T.
    {
        const N = d.n_layer + 2, V = d.vocab, TM = 8, G = 60, NM = T + G + 8, W = 16;
        const mk = (dv = d, o = {}) => new Runner(device, dv, w,
            { lo: 0, hi: N, nMax: NM, tMax: TM, sessions: 1, f32Cache: true, idleMs: 0, specDepth: W, ...o });
        const u32 = (a) => new Uint32Array(a.buffer, a.byteOffset, a.length);
        const sameBits = (a, b) => {
            const x = u32(a), y = u32(b);
            if (x.length !== y.length) return false;
            for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false;
            return true;
        };
        // One job of `ids` at `past` (history `hist` before it); the logits
        // of the rows it sampled (all of a verify's, else the last).
        async function job(r, past, ids, hist, extra = {}) {
            const eng = await engramInputs(hasher, tables, ids, hist);
            const out = await r.run({ k: 'job', s: 'x', pos: 0, past, n: ids.length, ids,
                                      opts: { temperature: 0 }, ...extra }, null, N, eng);
            if (extra.fill) return { out };
            const rows = extra.drafts ? ids.length : 1;
            return { out, lg: await readF32(device, r.scratch.logits, rows * V * F32) };
        }
        async function prefill(r, after = null) {
            let res;
            for (let a = 0; a < T; a += TM) {
                const n = Math.min(TM, T - a), last = a + n >= T;
                res = await job(r, a, ids.slice(a, a + n), ids.slice(0, a), last ? {} : { fill: true });
                await after?.(a, n);
            }
            return res;
        }
        // The reference: the Runner's one-row greedy decode, the logits at
        // every position from the prompt's last, and the token sequence.
        async function reference(dv = d, steps = G) {
            const r = mk(dv);
            const refL = new Map();
            let { out, lg } = await prefill(r);
            const seq = [...ids];
            refL.set(T - 1, lg);
            for (let i = 0; i < steps; i++) {
                const p = seq.length;
                seq.push(out.token);
                if (p + 1 >= NM - 1) break;
                ({ out, lg } = await job(r, p, [seq[p]], seq.slice(0, p)));
                refL.set(p, lg);
            }
            seq.push(out.token);
            return { refL, seq };
        }
        const ref = await reference();
        row(ref.seq.slice(T, T + greedy.generated_ids.length).every((t, i) => t === greedy.generated_ids[i]),
            `Runner reference greedy (${ref.seq.length - T} steps)`, 'oracle\'s 20 agree');

        // 5a. Schedule [k frames, m + 1 of them on the path]: the rewind
        // start c + m + 1, depth k - m - 1.
        const SCHED = [[17, 0], [10, 3], [16, 0], [5, 4], [9, 1], [3, 0], [17, 0], [12, 5], [16, 1], [2, 0]];
        async function rollback(o = {}, stopEarly = false) {
            const r = mk(d, o);
            const { lg: l0 } = await prefill(r);
            const res = { frames: 0, bad: [], depths: [], starts: [], err: null };
            if (!sameBits(l0, ref.refL.get(T - 1))) res.bad.push(T - 1);
            let c = T;
            try {
                for (const [k, m] of SCHED) {
                    const path = ref.seq.slice(0, c);
                    for (let q = c; q < c + k; q++) {
                        const tok = q <= c + m ? ref.seq[q] : (ref.seq[q] + 1 + q) % V;
                        const { lg } = await job(r, q, [tok], path);
                        path.push(tok);
                        res.frames++;
                        if (q <= c + m && !sameBits(lg, ref.refL.get(q))) {
                            res.bad.push(q);
                            if (stopEarly) return res;
                        }
                    }
                    const start = c + m + 1;
                    if (start < c + k) { res.depths.push(c + k - start); res.starts.push(start); }
                    c = start;
                }
                // A plain tail after the last rewind.
                for (let q = c; q < c + 4; q++) {
                    const { lg } = await job(r, q, [ref.seq[q]], ref.seq.slice(0, q));
                    res.frames++;
                    if (!sameBits(lg, ref.refL.get(q))) res.bad.push(q);
                }
                c += 4;
                // One past W: refused, loudly.
                for (let q = c; q < c + W + 1; q++) await job(r, q, [7], ref.seq.slice(0, c));
                res.refused = await job(r, c, [ref.seq[c]], ref.seq.slice(0, c)).then(() => null, (e) => e);
            } catch (e) { res.err = e; }
            return res;
        }
        {
            const a = await rollback();
            const odd = a.starts.filter((x) => x % 2).length;
            row(!a.err && a.bad.length === 0 && Math.max(...a.depths) === W,
                `rollback: ${a.frames} one-row frames, ${a.depths.length} rewinds`,
                `depths [${a.depths}] starts [${a.starts}] (${odd} complete a ratio-2 group), `
                + `bit-exact misses ${a.bad.length ? `at [${a.bad}]` : 0}${a.err ? ` ERROR ${a.err.message}` : ''}`);
            row(a.refused?.deep === true, `rollback: a rewind of W + 1 = ${W + 1} is refused`, a.refused?.message ?? 'not refused');
            const p = await rollback({ dsDebug: { poison: true } });
            row(!p.err && p.bad.length === 0, 'rollback: rejected frames\' slots NaN-poisoned, still bit-exact',
                `misses ${p.bad.length}${p.err ? ` ERROR ${p.err.message}` : ''}`);
            for (const [name, o] of [['kv carry', { dsDebug: { skip: new Set(['kv']) } }],
                                     ['gate carry', { dsDebug: { skip: new Set(['g']) } }],
                                     ['carry count', { dsDebug: { skip: new Set(['pendN']) } }],
                                     ['window slack', { dsDebug: { ringSlack: TM } }]]) {
                const mu = await rollback(o, true);
                row(mu.err || mu.bad.length > 0, `rollback mutation: ${name} not restored breaks it`,
                    mu.err ? `error: ${mu.err.message.slice(0, 80)}` : mu.bad.length ? `first miss at ${mu.bad[0]}` : 'NOT DETECTED');
            }
            // The serving layout (f16 stores): the same walk against its own reference.
            if (dsCaps(device).f16) {
                const r16 = mk(d, { f32Cache: false });
                let { out } = await prefill(r16);
                const s16 = [...ids];
                for (let i = 0; i < 30; i++) { s16.push(out.token); ({ out } = await job(r16, s16.length - 1, [s16.at(-1)], s16.slice(0, -1))); }
                row(s16.slice(T).every((t, i) => t === ref.seq[T + i]), 'f16 stores: greedy matches the f32 reference', `${s16.length - T} tokens`);
            }
        }

        // 5b. Multi-row verify vs one-row decode, bit for bit.
        for (const topk of [d.ds.index.topk, 16, 32]) {
            const dv = topk === d.ds.index.topk ? d : { ...d, ds: { ...d.ds, index: { ...d.ds.index, topk } } };
            const rf = topk === d.ds.index.topk ? ref : await reference(dv);
            const r = mk(dv);
            await prefill(r);
            let P = T, rows = 0, bad = [];
            for (let i = 0; P + 2 <= rf.seq.length - 1; i++) {
                const Tv = Math.min(2 + (i % 7), rf.seq.length - 1 - P);
                const vids = rf.seq.slice(P, P + Tv);
                const { out, lg } = await job(r, P, vids, rf.seq.slice(0, P), { drafts: vids.slice(1) });
                for (let t = 0; t < Tv; t++) {
                    rows++;
                    if (!sameBits(lg.subarray(t * V, (t + 1) * V), rf.refL.get(P + t))) bad.push(`${P + t}/T${Tv}`);
                }
                if (out.tokens.length !== Tv) bad.push(`accept@${P}`);
                P += out.tokens.length;
            }
            row(bad.length === 0, `verify rows == one-row decode, index top-k ${topk}`,
                `${rows} rows, T = 2..8${bad.length ? `; misses [${bad.slice(0, 8)}]` : ', bit-exact'}`);
        }

        // 5c. Greedy with speculation == plain greedy.
        if (d.mtp?.dspark) {
            const m = await loadDspark(device, { baseUrl: WEIGHTS, manifest, d });
            const manual = [];                       // 5c's drafts at the trained block, per step
            for (const [mode, B] of [['dspark', d.mtp.dspark.blockSize], ['dspark', 7], ['wrong', 3], ['oracle', 7]]) {
                const r = mk();
                if (mode === 'dspark') r.attachDspark(m, { blockMax: 8 });
                const dr = r.dspark, dc = dr ? makeDsDraftCache(device, dr, { f32: true }) : null;
                const advance = (n, P0) => {
                    const enc = device.createCommandEncoder();
                    withPass(enc, (pass) => dsDraftAdvance(device, pass, dr, dc, r.scratch.mainHidden, n, P0));
                    device.queue.submit([enc.finish()]);
                };
                let { out } = await prefill(r, dr ? async (a, n) => advance(n, a) : null);
                const seq = [...ids];
                let tok_ = out.token, passes = 0, acc = 0;
                while (seq.length < ref.seq.length - 1) {
                    const P = seq.length;
                    let drafts;
                    if (mode === 'dspark') {
                        const enc = device.createCommandEncoder();
                        withPass(enc, (pass) => dsDraft(device, pass, dr, dc, tok_, P, { blockSize: B }));
                        device.queue.submit([enc.finish()]);
                        drafts = (await dsDraftRead(device, dr, B)).ids;
                        if (B === d.mtp.dspark.blockSize) manual.push({ P, drafts: [...drafts] });
                    } else if (mode === 'wrong') {
                        drafts = ref.seq.slice(P + 1, P + 1 + B).map((t) => (t + 1) % V);
                    } else {
                        drafts = ref.seq.slice(P + 1, P + 1 + B);
                    }
                    drafts = drafts.slice(0, Math.max(0, Math.min(drafts.length, NM - 1 - P - 1, TM - 1)));
                    const vids = [tok_, ...drafts];
                    const res = await job(r, P, vids, seq, drafts.length ? { drafts } : {});
                    const toks = res.out.tokens ?? [res.out.token];
                    if (dr) advance(toks.length, P);
                    seq.push(...vids.slice(0, toks.length));
                    tok_ = toks.at(-1);
                    passes++;
                    acc += toks.length - 1;
                }
                seq.push(tok_);
                const n = Math.min(seq.length, ref.seq.length);
                const agree = seq.slice(T, n).filter((t, i) => t === ref.seq[T + i]).length;
                row(agree === n - T, `spec greedy (${mode}, block ${B}) == plain greedy`,
                    `${agree}/${n - T} tokens in ${passes} passes, ${(acc / passes).toFixed(2)} drafts accepted per pass`);
            }

            // 5e. The Runner drafts itself (S4): attachDspark, prefill chunks
            // advancing the rings in their own passes, and every head job of
            // a loop with `spec` returning `mtp` (+ `mtpConf`) after sampling;
            // a verify advances over its kept rows. The drafts must be 5c's
            // manual ones step for step, and the walk plain greedy's.
            {
                const B = d.mtp.dspark.blockSize;
                const r = mk();
                r.attachDspark(m);
                const loop = { spec: true };
                let res;
                for (let a = 0; a < T; a += TM) {
                    const n = Math.min(TM, T - a), last = a + n >= T;
                    res = await job(r, a, ids.slice(a, a + n), ids.slice(0, a), last ? { loop } : { fill: true });
                }
                let out = res.out;
                const seq = [...ids];
                let passes = 0, acc = 0, same = 0, cmp = 0, confOk = true;
                while (seq.length < ref.seq.length - 1) {
                    const P = seq.length, tok_ = out.token;
                    const want = manual.find((x) => x.P === P);
                    if (want) { cmp++; if (JSON.stringify(want.drafts) === JSON.stringify(out.mtp)) same++; }
                    if (!(Array.isArray(out.mtpConf) && out.mtpConf.length === out.mtp?.length)) confOk = false;
                    let drafts = (out.mtp ?? []).slice(0, Math.max(0, Math.min(B, NM - 1 - P - 1, TM - 1)));
                    const vids = [tok_, ...drafts];
                    out = (await job(r, P, vids, seq, { loop, ...(drafts.length && { drafts }) })).out;
                    const toks = out.tokens ?? [out.token];
                    seq.push(...vids.slice(0, toks.length));
                    passes++;
                    acc += toks.length - 1;
                }
                seq.push(out.token);
                const n = Math.min(seq.length, ref.seq.length);
                const agree = seq.slice(T, n).filter((t, i) => t === ref.seq[T + i]).length;
                row(agree === n - T && cmp > 0 && same === cmp && confOk,
                    `Runner-drafted spec greedy (attachDspark, block ${B}) == plain greedy, drafts == 5c's`,
                    `${agree}/${n - T} tokens in ${passes} passes, ${(acc / passes).toFixed(2)} drafts accepted per pass; `
                    + `drafts equal at ${same}/${cmp} shared steps${confOk ? '' : '; confidence missing'}`);
            }
        }

        // 5d. Costs (GPU timestamps, kernel level): the checkpoint rows each
        // pass writes, a 16-deep seek's restore, and a verify against T.
        if (device.features.has('timestamp-query')) {
            const r = mk();
            await prefill(r);
            const med = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];
            const kern = (g, pre) => Object.entries(g?.kernels ?? {}).filter(([k]) => k.includes(pre))
                .reduce((s, [, v]) => s + (v.gpuMs ?? 0), 0);
            const ck = [], one = [];
            let P = T;
            for (let i = 0; i < 12; i++, P++) {
                const { out } = await job(r, P, [ref.seq[P]], ref.seq.slice(0, P), { prof: 2 });
                ck.push(kern(out.gpu, 'ckpt_rows'));
                const { out: o1 } = await job(r, P, [ref.seq[P]], ref.seq.slice(0, P), { prof: 1 });
                one.push(o1.gpu?.gpuMs ?? 0);
            }
            const sk = [];
            for (let i = 0; i < 6; i++) {
                for (let q = P; q < P + W; q++) await job(r, q, [5], ref.seq.slice(0, P));
                const { out } = await job(r, P + 1 - (P % 2), [ref.seq[P + 1 - (P % 2)]],
                    ref.seq.slice(0, P + 1 - (P % 2)), { prof: 2 });
                sk.push(kern(out.gpu, 'seek/'));
            }
            const vt = [];
            for (let Tv = 1; Tv <= TM; Tv++) {
                const g = [];
                for (let i = 0; i < 7; i++) {
                    const vids = ref.seq.slice(P, P + Tv);
                    const { out } = await job(r, P, vids, ref.seq.slice(0, P), { prof: 1, ...(Tv > 1 && { drafts: vids.slice(1) }) });
                    g.push(out.gpu?.gpuMs ?? 0);
                }
                vt.push(`T${Tv} ${med(g).toFixed(3)}`);
            }
            // Kernel-level timing runs each dispatch as its own timed pass,
            // so a tiny dispatch reads as its launch latency.
            log(`rollback cost: checkpoint rows ${(med(ck) * 1000).toFixed(1)} us/pass (kv + gate of `
                + `${d.ds.owners.filter((o) => d.ds.ratios[o] > 1).length} ratio>1 owner, 2 dispatches), `
                + `one-row pass ${med(one).toFixed(3)} ms; a 16-deep seek's restore ${(med(sk) * 1000).toFixed(1)} us`);
            log(`verify pass GPU ms by T: ${vt.join(', ')}`);
        }
    }

    // 6. Isolated stage.js Runner (#ds* path; last, as its destroy() frees the
    // shared weights): warmup, chunked prefill (7, 6, 11)
    // with fill chunks + single-row head collapse, and 20-step greedy decode.
    {
        const N = d.n_layer + 2;
        const runner = new Runner(device, d, w, {
            lo: 0, hi: N, nMax: N_max, tMax: T_max, sessions: 1, f32Cache: true,
        });
        await runner.warmup();
        row(runner.lastJobAt === 0, 'Runner warmup (d.ds)', `vram ${(runner.vramBytes / (1 << 20)).toFixed(1)} MiB`);

        let at = 0, out = null;
        const chunks = [7, 6, 11];
        for (let ci = 0; ci < chunks.length; ci++) {
            const n = chunks[ci];
            const chunk = ids.slice(at, at + n);
            const eng = await engramInputs(hasher, tables, chunk, ids.slice(0, at));
            const last = ci === chunks.length - 1;
            out = await runner.run(
                { k: 'job', s: 'oracle', pos: 0, past: at, n, ids: chunk,
                  opts: last ? { temperature: 0 } : { fill: true } },
                null, N, eng);
            at += n;
        }
        row(out.token === greedy.generated_ids[0], 'Runner chunked prefill (7, 6, 11) token',
            `${out.token} (oracle ${greedy.generated_ids[0]})`);

        const hist = [...ids];
        const got = [];
        let tok_ = out.token;
        for (let i = 0; i < greedy.generated_ids.length; i++) {
            got.push(tok_);
            if (i === greedy.generated_ids.length - 1) break;
            const eng = await engramInputs(hasher, tables, [tok_], hist);
            const step = await runner.run(
                { k: 'job', s: 'oracle', pos: 0, past: hist.length, n: 1, ids: [tok_],
                  opts: { temperature: 0 } },
                null, N, eng);
            hist.push(tok_);
            tok_ = step.token;
        }
        const agree = got.filter((t, i) => t === greedy.generated_ids[i]).length;
        row(agree === got.length, `Runner greedy decode ${got.length} steps`,
            `${agree}/${got.length} [${got.join(',')}]`);
        runner.destroy();
    }

    log(fail ? `\n${fail} FAILURES above` : `\nall green (${pass_} checks)`);
}

main().catch((e) => log(`ERROR ${e.stack ?? e}`));
