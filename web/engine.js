// The engine: joins the mesh, optionally serves and grows a claim, and runs
// generation. It sits between a caller's prompt and the wire protocol
// (net.js/route.js). It has no DOM access and does not know the chat template:
// the caller wraps its own turns and detects its own stop sequences. The
// engine deals in tokens, blocks and positions.
//
// Background events (growth, a repair, a lost GPU device) are reported through
// one `onEvent(type, detail)` callback.
//
// One Engine is one mesh identity and one active generation at a time.

import { adapterLabel, gpuFingerprint, safeCeilingBytes, trimRangeToCeiling, CEILING_HEADROOM } from './gpu-ceiling.js';
import { checkDims, scratchBytes } from './model/model.js';
import { claimCost, claimPositions, EXPERT_VRAM } from './model/budget.js';
import { autoMode } from './moe-settings.js';
import { loadManifest, loadBlock, loadEmbed, loadHead, loadMtp, loadDspark, dimsFromManifest,
         expertsDesc, loadFileInto, activeWeights, destroyTensors } from './model/loader.js';
import { makePle, httpPleReader } from './ple.js';
import { tokenMap, EngramHasher, EngramRows, httpEngramReader } from './engram.js';
import { makeExpertStore, expertHostPlan, defaultExpertRam, UPLOAD_COST } from './model/experts.js';
import { ingestExperts, OpfsExpertReader, persistStorage, expertFileName,
         expertKey, EXPERT_DISK_DIR } from './model/expert-disk.js';
import { Runner, KEEP_WARM_MS, COALESCE_WINDOW } from './model/stage.js';
import { encode, createStreamDecoder, source as tokenizerSource, loadTokenizerJson } from './model/tokenizer.js';
import { isSource, openSource } from './model/sources.js';
import { runAllTests } from './dev/kernels.test.js';
import { setWgslLanguageFeatures } from './model/kernels-dsv41.js';
import { smokeForward } from './dev/smoke.js';
import { ContextFullError } from './errors.js';
import { Mesh } from './net.js';
import { makeRouter, makeConversation, T_MAX } from './route.js';
import { blockBytes, expertCacheBytes, expertFileBytes, endBytes, mtpBytes, floorBlocks, positions, blockRange,
         describeRange, DEFAULT_CTX, SLOTS, OFFLOAD_DEFAULT_BYTES,
         SESSIONS, SNAP_SLOTS, runnerSessions, runnerSnaps, runnerCtx, dsparkSpan } from './split.js';

// How long a Runner must be idle before #growClaim() takes another step, so
// downloads and warm-ups do not compete with live chats.
const GROWTH_QUIET_MS = 2000;

// How often a growth download reports progress. Background growth is the only
// download running once serve() has resolved, so without this the page has
// nothing to show while 30-odd positions come down one at a time.
const GROW_PROGRESS_MS = 250;

// A growth step whose download fails is retried after this long, doubling up
// to the second value, while the tab keeps serving what it has. Only a GPU out
// of memory or a permanent failure (a 4xx) ends growth.
const GROW_RETRY_MS = [15_000, 300_000];

// Total GPU losses allowed before stopping lending (1 recovery reload on loss
// #1; stop on loss #2) so repeated driver resets do not trigger Chrome's
// WebGPU origin blocklist.
const MAX_LOSSES = 2;

// Error messages on a WebGPU device loss that point to memory exhaustion even
// outside an active #check() pass (as opposed to sleep/resume or driver resets).
const OOM_LOSS_RE = /out of memory|OUT_OF_DEVICE_MEMORY|OutOfMemory|MakeResident|memory|alloc/i;

// A pass on a lost device can fail before or after `device.lost` resolves.
// Wait a moment for it, so #onLost() handles a failure that a loss caused.
const lossSettled = (device) => device?.lost
    ? Promise.race([device.lost, new Promise((resolve) => setTimeout(resolve, 1000))])
    : null;

// Bytes formatted as the VRAM pill shows them (web/peer.js's refresh), so a
// status note and the pill print the same number the same way.
const gib = (b) => `${(b / 2 ** 30).toFixed(2)} GiB`;

// Destroy newly uploaded weight buffers from `weights` that are not still
// referenced on `keep` (e.g., tied wte/lm_head or reused final norm).
function destroyUnsharedWeights(weights, keep) {
    if (!weights) return;
    const kept = new Set();
    if (keep) {
        for (const k of ['wte', 'lm_head', 'norm', 'mixer_norm', 'mixer_down', 'mixer_up']) {
            if (keep[k]) kept.add(keep[k]);
        }
    }
    const drop = (obj) => {
        if (!obj || typeof obj !== 'object') return;
        for (const v of Object.values(obj)) {
            if (v && !kept.has(v)) destroyTensors(v);
        }
    };
    drop(weights);
    if (weights.experts) drop(weights.experts);
}

// A prefill chunk's answer, as a profile sample (web/profile.js).
const keepChunk = (samples, a) => samples.push({ kind: 'prefill', n: a.n, rt: a.rt,
    ...(a.link && { link: a.link }), trace: a.trace ?? [] });

// Defined in web/errors.js and re-exported here, so the page can test
// `instanceof` without importing this module and the whole model layer with
// it. Every existing `import { ContextFullError } from './engine.js'` still
// resolves. Imported as well as re-exported, because a bare `export … from`
// binds nothing locally and #prepare() constructs one.
// serve()'s `experts` option, normalized: null (resident — the default, and
// the only choice on a dense model), or the offload mode with its two budgets
// in bytes. `ramBytes` is a pledge of REAL system RAM, every host-visible
// buffer charged at experts.js UPLOAD_COST: mode 'ram' refuses to park past
// it, and mode 'disk' spends it on a staging ring and capped reads in flight
// (expertHostPlan) — plus a T1 cache only when the page set it explicitly
// (?expertRam=). Unset, it is a small share of the machine
// (defaultExpertRam): the experts live in OPFS and the OS file cache holds
// the hot ones, giving memory back under pressure, which no page can watch.
//
// Mode 'auto' (what a MoE cluster's invite links ask for, web/room.js) is
// resolved per claim in #fill: 'ram' when the claimed layers' expert files,
// at UPLOAD_COST, fit the RAM pledge, else 'disk'. A null `vramBytes` means "size it to the
// claim": at least EXPERT_VRAM, and never under the store's floor for the
// layers held (split.js expertCacheBytes), which a fixed default can miss —
// Flash-Next's floor is ~2.5 GiB. EXPERT_VRAM is budget.js's.

function offloadOpts(experts) {
    if (!experts || !experts.mode || experts.mode === 'resident') return null;
    if (!['ram', 'disk', 'auto'].includes(experts.mode)) {
        throw new Error(`experts mode '${experts.mode}': resident, ram, disk or auto`);
    }
    return { mode: experts.mode, want: experts.mode,
             ramBytes: experts.ramBytes ?? defaultExpertRam(globalThis.navigator?.deviceMemory),
             ramExplicit: experts.ramBytes != null,
             vramBytes: experts.vramBytes ?? null,
             readers: experts.readers };
}

export { ContextFullError };

export class Engine {
    #net = null;
    #router = null;
    #runner = null;
    #manifest = null;
    // qwen4's PLE: { cfg, reader } once the manifest names a table
    // (web/ple.js), read by the router's injection fetches. #pleReader is an
    // optional factory (cfg, baseUrl) => reader, so a local deployment can
    // read ple.bin from disk (cli/ple.js) instead of HTTP ranges.
    #ple = null;
    #pleReader = null;
    // DeepSeek-V4.1's Engram: { cfg, hasher, tables, reader }. #engramReader
    // is an optional factory (cfg, baseUrl, manifest) => reader (cli/engram.js).
    #engram = null;
    #engramReader = null;
    // The context window serve() sized this tab's Runner for. Null for a tab
    // that only chats; ctxMax then reads the mesh's.
    #ctx = null;
    #baseUrl = null;
    #dims = null;
    #role = 'joining';       // 'joining' -> 'worker' | 'spectator'
    #canPrompt = null;
    #stopRequested = false;
    #generating = false;     // a generate() is running; chats cannot be switched
    #vramLimit = Infinity;
    #growWake = null;        // resolve() of the promise a paused #growClaim() awaits
    #growPausedUnder = null; // the limit the pause note was emitted for; null while growing
    #growPausedReason = null;// 'limit' | 'covered' | null
    #targetDepth = 1;        // minimum mesh coverage depth growth aims for before parking
    #mtpTried = null;        // the runner the MTP head was last tried on
    #mtpWanted = false;      // load the MTP head at the head (constructor option)
    #dsparkWanted = false;   // load DeepSeek V4.1's DSpark drafter at the head (constructor option)
    #dsparkBlock = null;     // its runtime block size (null: the trained size)
    #dsDebug = null;         // test-only Runner knobs (constructor option)
    #netDebug = null;        // test-only Mesh knobs: { highWater, pace } (constructor option)
    #dsparkTried = null;     // `${lo}-${hi}` of the runner it was last tried on
    #keepWarm = true;        // run the keep-warm kernel while serving (constructor option)
    #batch = true;           // run queued chats' jobs in one pass (constructor option)
    #sp = 0;                 // blocks/sec measured by warmup() in #fill()
    #lastStopReason = null;  // 'length' | 'context' | 'eos' | 'stopped', set by generate()
    #lastPromptTokens = 0;
    #lastFed = 0;            // generated tokens the last generate() left in the context
    #stream = null;          // the reply being streamed, if any
    #lastProfile = null;     // { level, samples }: one sample per job of the last generate()
    #gpuLabel = null;        // this tab's adapter name, reported on a profiled hop
    #webglRenderer = null;   // main-thread WebGL renderer string, to sync #gpuKey with UI
    #gpuKey = null;          // normalized fingerprint for persisting learned VRAM ceilings
    #onEvent;
    #growRetryMs = GROW_RETRY_MS;
    #loadOverride = null;    // test-only replacement for #load
    #openOverride = null;    // test-only replacement for opening a new device in #reload
    #offload = null;         // normalized expert-offload opts (serve's `experts`), null when resident
    #reader = null;          // the expert disk reader (offload mode 'disk')
    #expertDisk = null;      // optional non-OPFS disk backend ({ ingestStore, openReader }, cli/expert-disk.js)
    #device = null;          // the device the runner lives on. A loss of any other is ignored
    #serveArgs = null;       // how serve() sized the runner, for a reload after a loss
    #good = null;            // [lo, hi): the holding the last whole pass ran on
    #goodBytes = 0;          // Runner.vramBytes when #good passed
    #ceiling = Infinity;     // the most positions this GPU ran in one pass before a loss
    #ceilingBytes = Infinity;// learned safe byte cap (persisted across reloads)
    #ceilingHeadroom = CEILING_HEADROOM;
    #losses = 0;             // GPU losses so far
    #share = true;           // content-address pages (see the constructor)
    #gpu = null;             // navigator.gpu, or the platform's (connect's `platform.gpu`)

    // `mtp`: a runner holding the head also loads the MTP draft head, when
    // the checkpoint has one (on unless the page has ?mtp=0).
    // `batch`: the runner batches jobs (stage.js #batchWith; off with ?batch=0).
    // `share`: the runner content-addresses the pages a prompt fills, so a
    // later chat with the same prefix can be handed them (stage.js
    // #indexPages; off with ?share=0).
    // `dspark`: on a DeepSeek V4.1 checkpoint with a DSpark drafter, the peer
    // holding the head and the target layers loads it (default: as `mtp`).
    // `dsparkBlock`: its draft block size (default: the trained size).
    // `dsDebug`: test-only Runner knobs (stage.js; e.g. `{ noFence: true }`,
    // tools/mesh.gpu.test.mjs's --no-fence mutation check).
    constructor({ onEvent = () => {}, mtp = false, dspark = mtp, dsparkBlock = null, warm = true, batch = true,
                  share = true, pleReader = null, engramReader = null, expertDisk = null,
                  targetDepth = 1, ceilingHeadroom = CEILING_HEADROOM, dsDebug = null, netDebug = null } = {}) {
        this.#onEvent = onEvent;
        this.#dsDebug = dsDebug;
        this.#netDebug = netDebug;
        this.#mtpWanted = mtp;
        this.#dsparkWanted = !!dspark;
        this.#dsparkBlock = dsparkBlock;
        this.#keepWarm = warm;
        this.#batch = batch;
        this.#share = share;
        this.#pleReader = pleReader;
        this.#engramReader = engramReader;
        this.#expertDisk = expertDisk;
        this.#targetDepth = Math.max(1, targetDepth);
        this.#ceilingHeadroom = ceilingHeadroom;
    }

    // Test-only: build an Engine around an existing net/router/runner,
    // skipping connect()/serve(). Used by tools/engine.test.mjs and
    // tools/grow.test.mjs.
    //
    // `grow` starts the background growth loop that serve() starts once a
    // claim is downloaded, on `device`/`dims`. `vramLimit` is applied first, so
    // the limit decides the first step. `load` replaces the download of one
    // position and `growRetryMs` the retry delays, so a test can make a
    // growth download fail and then succeed. `openDevice` returns the device
    // a reload after a GPU loss uses, and `serveArgs` stands in for what
    // serve() would have recorded (see #reload).
    static forTest({ net, router, runner = null, dims = null, device = null,
                     vramLimit = Infinity, grow = false, onEvent = () => {},
                     load = null, growRetryMs = GROW_RETRY_MS,
                     openDevice = null, serveArgs = null,
                     manifest = null, offload = null, reader = null, ple = null, engram = null,
                     targetDepth = 1, ceilingBytes = Infinity,
                     ceilingHeadroom = CEILING_HEADROOM, gpuLabel = null,
                     webglRenderer = null } = {}) {
        const engine = new Engine({ onEvent, targetDepth, ceilingHeadroom });
        engine.#loadOverride = load;
        engine.#openOverride = openDevice;
        engine.#serveArgs = serveArgs;
        engine.#growRetryMs = growRetryMs;
        engine.#net = net;
        if (net && 'onRelease' in net) net.onRelease = (want, got) => engine.#onReclaimLost(want, got);
        if (net && typeof net === 'object') {
            const prevChange = net.onChange;
            net.onChange = () => { engine.#wakeGrowth(); prevChange?.(); };
        }
        engine.#router = router;
        engine.#runner = runner;
        engine.#manifest = manifest;
        engine.#dims = dims;
        engine.#offload = offload ? offloadOpts(offload) : null;
        engine.#reader = reader;
        engine.#ple = ple;
        engine.#engram = engram;
        engine.#canPrompt = true;
        engine.#role = runner ? 'worker' : 'spectator';
        engine.#vramLimit = vramLimit;
        engine.#ceilingBytes = ceilingBytes;
        engine.#gpuLabel = gpuLabel;
        engine.#webglRenderer = webglRenderer;
        engine.#gpuKey = gpuFingerprint(gpuLabel, webglRenderer);
        if (device) engine.#adopt(device);
        if (runner) {
            engine.#good = [runner.lo, runner.have];
            engine.#goodBytes = runner.vramBytes;
        }
        if (grow) engine.#growClaim(device, dims).catch((err) => console.error('growClaim:', err));
        return engine;
    }

    // A listener is the page's, and a throw in one must not reach the caller:
    // #fill() emits progress between positions, so a page that threw while
    // rendering would abort the download of a claim it had already been given
    // and leave the mesh a hole. The failure is logged and the engine carries
    // on.
    #emit(type, detail = {}) {
        try {
            this.#onEvent(type, detail);
        } catch (err) {
            console.error(`onEvent(${type}) threw; the engine carried on:`, err);
        }
    }

    // --- Joining ---

    // Join the mesh and load what every role needs. Resolves once a prompt
    // could be sent. Rejects if the server refuses this tab or the checkpoint
    // manifest cannot be read. A tokenizer failure does not reject, since
    // this tab can still serve blocks; check `canPrompt` on the resolved
    // value.
    //
    // `room` is the mesh to join (web/room.js's openRoom), the global one by
    // default.
    //
    // `relayOnly` (default true) sends every link through a TURN relay, so no
    // peer sees this tab's address (see web/net.js). `chats` is the limit on
    // replies at once, `sessions` the chats each peer keeps in memory,
    // `snaps` the shared prefix slots it keeps, and
    // `ctx` the context window, to ask for if this join creates a private mesh.
    //
    // `platform` is `{ server, WebSocket, RTCPeerConnection, client, gpu }`,
    // for running outside a page (see net.js). `gpu` stands in for
    // navigator.gpu, for serving from Node (cli/gpu.js). A page leaves it out.
    async connect({ room, relayOnly = true, chats = null, sessions = null, snaps = null, ctx = null,
                    platform = {} } = {}) {
        const { gpu = null, ...meshPlatform } = platform;
        this.#gpu = gpu;
        const net = new Mesh({
            ...meshPlatform,
            // Test-only: `{ highWater, pace }` (net.js; tools/mesh.gpu.test.mjs).
            ...(Number.isFinite(this.#netDebug?.highWater) && { highWater: this.#netDebug.highWater }),
            ...(this.#netDebug?.pace === false && { pace: false }),
            room,
            chats,
            sessions,
            snaps,
            ctx,
            relayOnly,
            ran: () => this.#router?.ran ?? 0,
            onMessage: (h, payload, raw, from, side) => this.#router.route(h, payload, raw, from, side),
            onChange: () => { this.#wakeGrowth(); this.#emit('change'); },
            onRelease: (want, got) => this.#onReclaimLost(want, got),
        });
        this.#net = net;
        this.#router = makeRouter({
            net,
            ple: () => this.#ple,
            engram: () => this.#engram,
            // The scope chats are stored and checked under. Not the invite.
            mesh: room?.historyTag ?? 'global',
            runner: () => this.#runner,
            // ?share=0: this tab neither keys pages nor asks for a prefix.
            share: this.#share,
            onChange: () => this.#emit('change'),
            // `reason`: 'repair' (a peer left), 'resume' (a parked or stored
            // chat), 'rewind' (see rewind()). Only a repair has an error.
            onRepair: (err, tokens, reason) => {
                this.#emit('repair', { message: err?.message ?? null, tokens, reason });
                return () => this.#emit('repaired', { reason });
            },
            onFix: (h) => this.#emit('fix', { from: h.from, rows: h.rows }),
            onProgress: (sent, total) => this.#emit('rebuild-progress', { sent, total }),
            isCancelled: () => this.#stopRequested,
            gpu: () => this.#gpuLabel,
            ctxMax: () => this.ctxMax,
        });
        await net.ready;

        this.#baseUrl = net.weightsUrl ?? undefined;
        if (this.#baseUrl) tokenizerSource(this.#baseUrl);

        let manifest;
        try {
            manifest = await loadManifest(this.#baseUrl);
        } catch (err) {
            this.#role = 'spectator';
            this.#canPrompt = false;
            throw err;
        }
        this.#manifest = manifest;
        if (manifest.ple) {
            const cfg = makePle(manifest.ple);
            const base = this.#baseUrl ?? await activeWeights();
            this.#ple = { cfg, reader: this.#pleReader?.(cfg, base) ?? httpPleReader(base, cfg) };
        }
        if (manifest.engram) {
            const base = this.#baseUrl ?? await activeWeights();
            const tk = await loadTokenizerJson(base);
            const { map, classes } = tokenMap(tk);
            if (classes !== manifest.engram.compressed_vocab) {
                throw new Error(`engram compressed_vocab mismatch: tokenizer produced ${classes} classes, `
                    + `manifest expects ${manifest.engram.compressed_vocab}`);
            }
            const hasher = new EngramHasher(manifest.engram, map);
            const reader = this.#engramReader?.(manifest.engram, base, manifest) ?? httpEngramReader(base);
            const tables = manifest.engram.tables.map((t) => new EngramRows(t, reader));
            this.#engram = { cfg: manifest.engram, hasher, tables, reader };
        }
        this.#router.eos = manifest.eos_token_id ?? 0;
        const d0 = dimsFromManifest(manifest);
        this.#router.hybrid = !!(d0.hybrid || d0.ds);
        this.#router.ds = d0;

        this.#canPrompt = await encode('warm').then(() => true, (err) => {
            console.warn('no tokenizer:', err);
            return false;
        });

        let notice = null, warnings = [], chatTemplate = null;
        if (isSource(this.#baseUrl)) {
            try {
                const src = await openSource(this.#baseUrl);
                notice = src.notice ?? null;
                warnings = Array.isArray(src.warnings) ? [...src.warnings] : [];
                chatTemplate = await src.chat().catch((err) => {
                    console.warn('could not read source chat template:', err);
                    return null;
                });
            } catch (err) {
                console.warn('could not read source metadata:', err);
            }
        }

        return { manifest, canPrompt: this.#canPrompt, notice, warnings, chatTemplate };
    }

    // --- Serving ---

    // Try to hold a range of the model. Unless the caller fixed a size or
    // placement, keep growing it in the background. Never rejects: on failure
    // this tab is a spectator or a partial worker, and the resolved value says
    // which.
    //
    // `blocks`/`vram`/`at` are plain values. The caller reads them from a form
    // field or URL parameter.
    async serve({ blocks = null, vram = null, at = null, slowMs = 0, floor = null,
                  sessions = undefined, ctx = undefined, pageTokens = undefined,
                  snapEvery = undefined, snapSlots = undefined,
                  waitMs = undefined, experts = undefined,
                  ceilings = null, ceilingBytes = null, webglRenderer = null } = {}) {
        const { net, manifest, baseUrl } = this;
        // Chats kept in memory and the context window: the caller's numbers
        // (the dev harness), else the mesh's from the welcome. Read once: a
        // later welcome cannot resize a Runner that is already allocated.
        let slots;
        ({ sessions, slots } = runnerSessions(sessions, net?.sessions));
        // Shared prefix slots, resolved once like `sessions`: the caller's
        // number, else the mesh's from the welcome, else the default.
        snapSlots = runnerSnaps(snapSlots, net?.snaps);
        this.#ctx = runnerCtx(ctx, net?.ctx, manifest?.n_pos);
        try {
            const d = dimsFromManifest(manifest);
            const problems = checkDims(d);
            if (problems.length) throw new Error(`${manifest.model}: ${problems.join('; ')}`);
            this.#dims = d;
            // Expert offload is a per-peer resource knob (?experts=ram|disk,
            // ?expertRam=, ?expertVram= — read by the page like ?gb=), never a
            // mesh-creation variable. Meaningless on a dense model.
            this.#offload = d.moe ? offloadOpts(experts) : null;

            if (!net.blocks || !net.positions) {
                throw new Error('the signaling server did not say how the model is split. ' +
                    'Restart it (./start.sh restart).');
            }
            if (d.n_layer !== net.blocks) {
                throw new Error(`the signaling server is splitting a ${net.blocks}-block model but ` +
                    `${manifest.model} has ${d.n_layer}. Set N_LAYER=${d.n_layer} on the server.`);
            }

            this.#webglRenderer = webglRenderer ?? null;
            this.#emit('progress', { text: 'checking this GPU…' });
            const device = await this.#openDevice();
            const legacyKey = this.#webglRenderer ? gpuFingerprint(this.#gpuLabel) : null;
            const persisted = ceilingBytes
                ?? (this.#gpuKey ? ceilings?.[this.#gpuKey]?.safeBytes : null)
                ?? (legacyKey ? ceilings?.[legacyKey]?.safeBytes : null)
                ?? Infinity;
            if (Number.isFinite(persisted) && persisted > 0) {
                this.#ceilingBytes = Math.min(this.#ceilingBytes, persisted);
            }
            await this.#selfCheck(device);

            this.#emit('progress', { text: 'asking for a range of blocks…' });
            // An offloading tab never grows (#growClaim), so without ?gb= or
            // ?blocks= its first claim must already be its whole budget: the
            // page's VRAM limit, else OFFLOAD_DEFAULT_BYTES. Without this it
            // claimed the minimum, one block, and stayed there.
            const effectiveMax = Math.min(this.#vramLimit, this.#ceilingBytes);
            let budget = vram ?? (this.#offload && blocks == null
                ? (Number.isFinite(this.#vramLimit) ? this.#vramLimit : OFFLOAD_DEFAULT_BYTES) : undefined);
            if (budget != null && Number.isFinite(this.#ceilingBytes)) {
                budget = Math.min(budget, this.#ceilingBytes);
            }
            let cap = at ? at[1] - at[0]
                : this.#capacity(d, net, { blocks, vram: budget, floor, sessions, slots,
                                           snaps: snapSlots, ctx: this.ctxMax });
            // Clamp normal auto-growing floor claims by both the user's VRAM
            // limit and any persisted GPU ceiling so a cap below the network
            // floor refuses cleanly instead of claiming the floor and crashing.
            if (!at && blocks == null && vram == null && Number.isFinite(effectiveMax)) {
                const maxCap = this.#capacity(d, net, { vram: effectiveMax, sessions, slots,
                                                        snaps: snapSlots, ctx: this.ctxMax });
                cap = Math.min(cap, maxCap);
                if (cap < Math.max(1, net.minBlocks || 1)) {
                    const why = this.#ceilingBytes <= this.#vramLimit
                        ? `this GPU's learned ${gib(this.#ceilingBytes)} ceiling`
                        : `the ${gib(this.#vramLimit)} VRAM limit`;
                    throw new Error(`${why} is below the cluster's ${net.minBlocks}-position minimum`);
                }
            }
            // A claim that will grow is placed apart from other growers (the
            // left end, the right end, then the middle of the widest gap).
            // An offloading tab never grows, so it is placed as fixed-size.
            const range = await net.claim(cap, at, {
                grows: !at && blocks == null && vram == null && !this.#offload });
            if (!range) {
                throw new Error(`this tab offered ${cap} blocks and the network's minimum is ` +
                    `${net.minBlocks}`);
            }
            const [lo, hi] = range;
            if (at && (lo !== at[0] || hi !== at[1])) {
                throw new Error(`asked for positions ${at[0]}–${at[1] - 1} but the server placed ` +
                    `this tab at ${lo}–${hi - 1}. The requested range does not fit this model.`);
            }
            const held = describeRange(lo, hi, d.n_layer);
            this.#emit('progress', { text: `downloading ${held} (you can chat meanwhile)` });

            // `blocks`/`vram`/`at` fix the holding, so they turn growth off.
            // `floor` only sets the starting size, so growth stays on.
            const autoGrow = !at && blocks == null && vram == null;
            this.#serveArgs = { sessions, slots, ctx: this.ctxMax, pageTokens, snapEvery, snapSlots,
                                waitMs, autoGrow };

            await this.#fill(device, d, lo, hi, slowMs, sessions, slots, this.ctxMax, pageTokens,
                             snapEvery, snapSlots, waitMs);
            await this.#maybeDspark(device, d, this.#runner);

            const note = `Holding ${held} of ${manifest.model}: ${hi - lo} of ` +
                `${positions(d.n_layer)} positions. This tab runs that stretch of every job ` +
                `routed to it, and can send prompts of its own.`
                + (at ? ' Placed by hand (?at=), not by the server. A cluster that looks '
                      + 'broken may have a hole nobody was asked to fill.' : '');

            if (autoGrow) {
                this.#growClaim(device, d).catch((err) => console.error('growClaim:', err));
            }
            return { role: 'worker', held: [lo, hi], note, error: false, code: 'lending',
                     grows: autoGrow };
        } catch (err) {
            // The GPU was lost while filling the claim. #onLost() has given
            // the claim back and is reloading or has given up.
            await lossSettled(this.#device);
            if (this.#losses > 0) {
                return { role: this.#role, held: null, error: false, code: 'gpu-lost', cause: err,
                         note: `Stopped filling the claim: the GPU was lost (${err.message}).` };
            }
            console.warn('serve stopped:', err);
            const r = this.#runner;

            // A failure part way through leaves a working peer: everything
            // below `have` is downloaded, warmed up, announced and routable.
            if (r && r.have > r.lo) {
                this.#role = 'worker';
                const now = describeRange(r.lo, r.have, r.d.n_layer);
                net.releaseTail(r.have);
                return {
                    role: 'worker', held: [r.lo, r.have], error: false, code: 'grow-stopped', cause: err,
                    note: `Stopped growing at ${now} (${err.message}). This tab keeps serving ` +
                        `what it has; the rest of its claim has been given back to the network.`,
                };
            }
            this.#role = 'spectator';
            this.#runner = null;
            this.#closeReader();
            net.claim(0).catch(() => {});
            return {
                role: 'spectator', held: null, error: true, code: 'lend-failed', cause: err,
                note: `Spectator: this tab holds no blocks and will never be routed a job ` +
                    `(${err.message}). It can still prompt the cluster like any other tab.`,
            };
        } finally {
            this.#emit('change');
        }
    }

    #wakeGrowth() {
        const wake = this.#growWake;
        this.#growWake = null;
        wake?.();
    }

    // The limit background growth pauses under. #growClaim() re-reads it on
    // every step, so a lower limit takes effect at the next one; a higher one
    // also wakes a loop parked at the limit, which grows on from the holding
    // already in VRAM. A tab pinned with ?at=/?blocks=/?gb= has no loop to
    // wake, so its holding stays fixed.
    setVramLimit(bytes) {
        this.#vramLimit = bytes;
        this.#wakeGrowth();
    }

    // Clear a learned crash ceiling live (e.g. after the user clicks Reset in
    // the Your GPU drawer) so growth can resume without reloading the tab.
    clearCeiling() {
        this.#ceilingBytes = Infinity;
        this.#ceiling = Infinity;
        this.#wakeGrowth();
    }

    get manifest() { return this.#manifest; }
    get baseUrl() { return this.#baseUrl; }

    // How many positions this tab would end up holding with a limit of
    // `bytes`: the claim serve() would make for that budget, after the
    // server's minimum. 0 before connect() or below the minimum. The setup
    // screen uses it to preview where a new tab would be placed. `experts`
    // is what serve() will be given (the link's &experts=): before serve()
    // the engine does not know the tab will offload, and pricing a MoE model
    // resident previews a fraction of what the tab then claims.
    capacityFor(bytes, experts = undefined) {
        const net = this.net;
        if (!this.#manifest || !net?.positions || !(bytes > 0)) return 0;
        const d = dimsFromManifest(this.#manifest);
        const { sessions, slots } = runnerSessions(null, net.sessions);
        const n = this.#capacity(d, net, { vram: bytes, sessions, slots,
                                           snaps: runnerSnaps(null, net.snaps), ctx: this.ctxMax,
                                           off: this.#offloadFor(d, experts) });
        return n >= Math.max(1, net.minBlocks || 1) ? n : 0;
    }

    // The other way round: what a claim costs this tab, as `fixed` bytes it
    // pays whatever it holds plus `per` bytes a position, so the least limit
    // that holds n positions is fixed + n * per. Null before connect(). The
    // pages quote the whole model's price from it, so the figure they show
    // is one that claims the whole model.
    claimCostFor(experts = undefined) {
        const net = this.net;
        if (!this.#manifest || !net?.positions) return null;
        const d = dimsFromManifest(this.#manifest);
        const { sessions, slots } = runnerSessions(null, net.sessions);
        const off = this.#offloadFor(d, experts);
        return claimCost(d, { ctx: this.ctxMax, sessions, slots, snaps: runnerSnaps(null, net.snaps),
                              offload: !!off, expertVram: off?.vramBytes ?? null, batch: this.#batch });
    }

    // The two sums an offloading tab's claim is priced by, for a page that
    // cannot call in and ask (serve-host.js sends them with each snapshot,
    // and serve-client.js answers capacityFor()/claimCostFor() from them):
    // `auto`, a cache sized to the claim, and `set`, a cache of a stated
    // size, whose `fixed` leaves the cache itself out. Null on a dense model
    // and before connect().
    offloadCosts() {
        const net = this.net;
        if (!this.#manifest || !net?.positions) return null;
        const d = dimsFromManifest(this.#manifest);
        if (!d.moe) return null;
        const { sessions, slots } = runnerSessions(null, net.sessions);
        const o = { ctx: this.ctxMax, sessions, slots, snaps: runnerSnaps(null, net.snaps),
                    offload: true, batch: this.#batch };
        return { auto: claimCost(d, o), set: claimCost(d, { ...o, expertVram: 0 }) };
    }

    // The offload a tab given `experts` would run with: serve()'s own once it
    // has been called, else what that option would normalize to.
    #offloadFor(d, experts) {
        if (this.#offload || experts === undefined || !d.moe) return this.#offload;
        try { return offloadOpts(experts); } catch { return null; }
    }

    // How many positions to claim: an explicit block count, a VRAM budget in
    // bytes, or by default the network's minimum, which background growth then
    // extends. The budget's sum is budget.js's claimCost().
    #capacity(d, net, { blocks, vram, floor = null, sessions = SESSIONS, slots = SLOTS,
                        snaps = SNAP_SLOTS,
                        ctx = DEFAULT_CTX, off = this.#offload }) {
        const N = net.positions || positions(d.n_layer);
        const clamp = (n) => Math.max(0, Math.min(Math.floor(n) || 0, N));
        if (blocks != null) return clamp(blocks);
        if (vram != null) {
            const cost = claimCost(d, { ctx, sessions, slots, snaps, offload: !!off,
                                        expertVram: off?.vramBytes ?? null, batch: this.#batch });
            return claimPositions(cost, vram, N);
        }
        return clamp(floor ?? floorBlocks(d, N));
    }

    // Download a claim one position at a time, serving each as soon as it is
    // loaded. Ascending from `lo`, because a holding is the contiguous prefix
    // `[lo, have)`.
    async #fill(device, d, lo, hi, slowMs, sessions = SESSIONS, slots = SLOTS, ctx = DEFAULT_CTX,
                pageTokens = undefined, snapEvery = undefined, snapSlots = undefined,
                waitMs = undefined) {
        const { net } = this;
        const L = d.n_layer, N = positions(L);

        // Under expert offload the scratch holds a coalescing window of
        // prefill chunks (stage.js #coalesce), except on d.ds where M4 runs
        // uncoalesced single-session passes.
        const tMax = this.#offload && !d.ds ? COALESCE_WINDOW * T_MAX : T_MAX;
        device.pushErrorScope('out-of-memory');
        device.pushErrorScope('validation');
        const runner = new Runner(device, d, { layers: [] },
            { lo, hi, have: lo, nMax: ctx, tMax, chunkTokens: T_MAX, slots, sessions,
              keepWarmMs: this.#keepWarm ? KEEP_WARM_MS : 0,
              share: this.#share, peerId: net.id,
              ...(this.#batch ? {} : { batchRows: 1 }),
              ...(pageTokens ? { pageTokens } : {}),
              ...(snapEvery ? { snapEvery } : {}),
              ...(snapSlots ? { snapSlots } : {}),
              ...(this.#dsDebug ? { dsDebug: this.#dsDebug } : {}),
              ...(waitMs !== undefined ? { waitMs } : {}) });
        const validation = await device.popErrorScope();
        const oom = await device.popErrorScope();
        if (oom || validation) {
            throw new Error(`GPU ran out of memory reserving the KV cache for positions `
                + `${lo}-${hi - 1} (${(oom ?? validation).message || 'out of memory'}). This `
                + `GPU cannot hold as many blocks as were claimed for it.`);
        }
        this.#runner = runner;

        // The expert store: pools and region allocated up front (P is split
        // over the claim's offloaded layers, so the set must be known), the
        // experts themselves parked or ingested per layer in the loop below —
        // a position is announced only once its experts are servable. Store
        // layers are keyed as the Runner keys them (block index - blockLo).
        const blockLo = blockRange(lo, hi, L)[0];
        let store = null;
        if (this.#offload) {
            const layers = [], descs = new Map();
            for (const b of d.moe.layers) {
                if (b < blockLo || b >= blockRange(lo, hi, L)[1]) continue;
                layers.push(b - blockLo);
                descs.set(b - blockLo, expertsDesc(this.manifest, b));
            }
            if (layers.length) {
                const o = this.#offload;
                const parked = layers.reduce((n, l) => n + expertFileBytes(d, l + blockLo), 0);
                if (o.want === 'auto') o.mode = autoMode(parked, o.ramBytes, UPLOAD_COST);
                // Where the experts went and why, for a log line (the CLI
                // prints it: `--ram` and `--experts` are its knobs).
                {
                    const g = (b) => b >= 2 ** 30 ? `${(b / 2 ** 30).toFixed(1)} GiB`
                        : `${Math.ceil(b / 2 ** 20)} MiB`;
                    const need = parked * UPLOAD_COST;
                    const why = o.mode === 'ram'
                        ? `${g(parked)} of experts parked in RAM, ~${g(need)} real at ${UPLOAD_COST}x`
                            + `, of ${g(o.ramBytes)} lent`
                        : o.want === 'auto'
                            ? `the slice's ${g(parked)} of experts need ~${g(need)} of RAM at `
                                + `${UPLOAD_COST}x, ${g(o.ramBytes)} is lent`
                            : `${g(parked)} of experts read from disk on a miss`;
                    this.#emit('status', { code: 'experts', mode: o.mode, want: o.want,
                        expertBytes: parked, ramBytes: o.ramBytes, uploadCost: UPLOAD_COST,
                        text: `experts: ${o.mode}${o.want === 'auto' ? ' (auto)' : ''}: ${why}` });
                }
                // Sized to the claim unless the URL set it; the selection
                // buffer (rows × K ids) comes out of the same budget.
                const vramBytes = o.vramBytes ?? Math.max(EXPERT_VRAM,
                    expertCacheBytes(d, layers.length)) + tMax * d.moe.K * 4;
                // In disk mode the RAM pledge buys the ring, the reads in
                // flight and (asked for explicitly) a T1 cache; the reader
                // arrives after the first layer's ingest.
                let disk = null;
                if (o.mode === 'disk') {
                    const recBytes = descs.values().next().value.record_bytes;
                    const plan = expertHostPlan({ recBytes, K: d.moe.K,
                        ramBytes: o.ramBytes, explicit: o.ramExplicit });
                    if (plan.short) this.#emit('progress', { text: `experts: the `
                        + `${(o.ramBytes / 2 ** 20).toFixed(0)} MiB of RAM lent to them is under `
                        + `the ~${(plan.hostBytes / 2 ** 20).toFixed(0)} MiB minimum; using the minimum` });
                    disk = { t1Bytes: plan.t1Bytes, ringSlots: plan.ringSlots,
                             inflightBytes: plan.inflightBytes };
                }
                store = makeExpertStore(device, d, {
                    layers, descs, mode: o.mode, vramBytes,
                    ramBytes: o.ramBytes, rows: tMax, disk,
                }).build({ K: d.moe.K });
                await store.checkAlloc();
                runner.attachExperts(store);
            }
        }

        for (let p = lo; p < hi; p++) {
            if (this.#runner !== runner) throw new Error('the GPU was lost while downloading');
            if (slowMs && p > lo) {
                this.#emit('progress', { text: `?slow=${slowMs}: holding at ` +
                    `${describeRange(lo, p, L)} before fetching the next position…` });
                await new Promise((r) => setTimeout(r, slowMs));
            }
            const what = describeRange(p, p + 1, L);
            // This piece's own share, like a growth step's (#loadForGrowth),
            // so the percentage and the MiB beside it describe the same file.
            // A MoE block under offload is two files: the block's own
            // (attention, router, shared parts), then its routed experts
            // into the store, labelled apart so it does not read as the
            // same block downloading twice.
            const progress = (label) => (b, t) => {
                this.#emit('progress', {
                    text: t ? `${label}: ${(b / 2 ** 20).toFixed(0)}/${(t / 2 ** 20).toFixed(0)} MiB`
                            : `fetching ${label}…`,
                    fraction: t ? b / t : 0,
                });
            };
            const step = progress(what);
            step(0, 0);

            const weights = await this.#load(device, d, p, step);

            if (this.#runner !== runner) throw new Error('the GPU was lost while downloading');
            // An offloaded block's expert records go to the store, not the
            // GPU (#load fetched the block with `experts: false`).
            if (store?.held(p - 1 - blockLo)) {
                await this.#takeExperts(store, p - 1, p - 1 - blockLo, progress(`${what} · experts`));
                if (this.#runner !== runner) throw new Error('the GPU was lost while downloading');
            }
            if (p >= 1 && p <= L && d.ds?.engram?.layers.includes(p - 1)) {
                await this.#engram?.reader?.prepareLayer?.(p - 1, progress(`${what} · engram`));
                if (this.#runner !== runner) throw new Error('the GPU was lost while downloading');
            }
            runner.append(weights);
            const warm = await this.#check(runner);
            if (this.#runner !== runner) throw new Error('the GPU was lost during a warm-up pass');
            if (warm) this.#sp = Math.max(this.#sp, warm.blocksPerSec);

            net.announceHave(p + 1);
            if (p === lo) {
                this.#role = 'worker';
                net.announceReady();
            }
            this.#emit('progress', {
                text: p + 1 < hi ? `serving ${describeRange(lo, p + 1, L)}, still downloading the rest`
                                  : 'done',
            });
            this.#emit('change');
        }
    }

    // Run one pass through the whole holding, the same single submit a real
    // job makes, and record the holding as good. Some GPUs (D3D12 on shared
    // memory) accept allocations past what they can make resident and only
    // fail when one pass needs everything at once, which loses the device.
    // Checking each new position this way makes that happen before it is
    // announced, and tells #onLost() which step to undo.
    async #check(r) {
        const warm = await r.warmup(r.lo, r.have);
        if (this.#runner === r) {
            this.#good = [r.lo, r.have];
            this.#goodBytes = r.vramBytes;
        }
        return warm;
    }

    // After the initial claim is downloaded, add one position at a time toward
    // the less-covered neighbour (alternating on a tie) whenever the runner
    // has been idle. Stops when an allocation fails, a download fails for good
    // (a 4xx), or the whole model is held. A download that fails for any
    // other reason is retried (#loadForGrowth).
    // At the VRAM limit it pauses instead, and setVramLimit() wakes it, so a
    // raised limit resumes growth from the holding already in VRAM.
    async #growClaim(device, d) {
        const { manifest, net } = this;
        const L = d.n_layer, N = positions(L);
        let side = 'left';
        for (;;) {
            const r = this.#runner;
            if (!r || this.#device !== device) return;
            // DeepSeek V4.1: a head holder that has grown over the DSpark
            // drafter's target layers takes the drafter.
            if (this.#dsparkWanted && d.ds && d.mtp?.dspark && r.head && r.have === r.hi && !r.dspark
                && this.#dsparkTried !== `${r.lo}-${r.hi}` && r.dsparkHolds()) {
                await this.#maybeDspark(device, d, r);
                continue;
            }
            // An offloading runner does not grow: the store's slot pools were
            // split over the claim's offloaded layers once (experts.js
            // build()), and re-splitting them under live traffic is not worth
            // the machinery. Fix the holding with ?blocks=/?gb=/?at= instead.
            if (r.experts) {
                this.#emit('status', { code: 'offload',
                    text: `Holding ${describeRange(r.lo, r.have, L)} with offloaded experts; ` +
                          'growth is off while experts are offloaded.' });
                return;
            }
            // A head holder takes the MTP draft head before widening.
            // No MTP under hyper-connections: the draft head predates the
            // stream format (its chain runs single-stream, and a qwen4 draft
            // chain could not get PLE rows either) — converted but not loaded.
            // DeepSeek V4.1's DSpark drafter is not an MTP head: dsv41.js loads it.
            if (this.#mtpWanted && r.head && r.have === r.hi && d.mtp && !d.hc && !d.mtp.dspark
                && !r.mtp && this.#mtpTried !== r) {
                this.#mtpTried = r;
                await this.#loadMtp(device, d, r);
                continue;
            }
            if (r.lo === 0 && r.hi === N) {
                this.#emit('status', {
                    code: 'whole',
                    text: `Holding the whole of ${manifest?.model ?? 'the model'}. Nothing left to grow into.`,
                });
                return;
            }

            if (r.hi - r.lo >= this.#ceiling) {
                if (this.#growPausedReason !== 'ceiling') {
                    this.#growPausedReason = 'ceiling';
                    this.#emit('status', {
                        code: 'ceiling',
                        ceilingBytes: this.#ceilingBytes,
                        text: `Paused growing at ${describeRange(r.lo, r.have, L)}: this GPU lost ` +
                            `its device running more than ${this.#ceiling} positions at once.`,
                    });
                }
                await new Promise((resolve) => { this.#growWake = resolve; });
                continue;
            }

            // Stop growing once the mesh already covers every position to the
            // target redundancy depth (default 1), and park so a departing peer
            // wakes the loop to fill the gap.
            const cov = net.coverage;
            const minD = cov?.r ?? (cov?.depths?.length ? Math.min(...cov.depths) : 0);
            if (minD >= this.#targetDepth && !this.#dsparkLeft(d, r)) {
                if (this.#growPausedReason !== 'covered') {
                    this.#growPausedReason = 'covered';
                    this.#emit('status', {
                        code: 'covered',
                        text: `Paused growing at ${describeRange(r.lo, r.have, L)}: ` +
                            `the cluster already covers the whole model.`,
                    });
                }
                await new Promise((resolve) => { this.#growWake = resolve; });
                continue;
            }
            const wokeFromCovered = this.#growPausedReason === 'covered';

            const idle = performance.now() - r.lastJobAt;
            if (idle < GROWTH_QUIET_MS) {
                await new Promise((resolve) => setTimeout(resolve, GROWTH_QUIET_MS - idle));
                continue;
            }

            const canLeft = r.lo > 0, canRight = r.hi < N;
            const depths = net.coverage.depths;
            const leftDepth = canLeft ? depths[r.lo - 1] : Infinity;
            const rightDepth = canRight ? depths[r.hi] : Infinity;
            const dir = !canLeft ? 'right'
                : !canRight ? 'left'
                : this.#dsparkLeft(d, r) ? 'left'
                : leftDepth < rightDepth ? 'left'
                : rightDepth < leftDepth ? 'right'
                : side;

            let reserved = null;
            let rightGrown = false;
            let committed = false;
            let weights = null;
            let prevEnd = null;
            const rollback = async () => {
                if (committed) {
                    const undo = () => {
                        if (dir === 'left') r.undoPrepend(weights, prevEnd);
                        else r.undoAppend(weights, prevEnd);
                    };
                    if (this.#runner === r) await r.schedule(undo);
                    else undo();
                    committed = false;
                    rightGrown = false;
                    reserved = null;
                    destroyUnsharedWeights(weights, r.w);
                    weights = null;
                    return;
                }
                if (weights) {
                    destroyUnsharedWeights(weights, r.w);
                    weights = null;
                }
                if (reserved) {
                    const res = reserved;
                    reserved = null;
                    if (this.#runner === r) await r.schedule(() => r.cancelGrowLeft(res));
                    else r.cancelGrowLeft(res);
                }
                if (rightGrown) {
                    rightGrown = false;
                    if (this.#runner === r) await r.schedule(() => r.cancelGrowRight());
                    else r.cancelGrowRight();
                }
            };

            try {
                // The cost of the position being added: that block's weights
                // and its KV or recurrent state, or an end's table.
                const next = dir === 'left' ? r.lo - 1 : r.hi;
                const needed = r.vramBytes + this.#cost(d, r, next);
                if (needed > this.#ceilingBytes) {
                    if (this.#growPausedReason !== 'ceiling') {
                        this.#growPausedReason = 'ceiling';
                        this.#emit('status', {
                            code: 'ceiling',
                            ceilingBytes: this.#ceilingBytes,
                            text: `Paused growing at ${describeRange(r.lo, r.have, L)}: the next ` +
                                `position would take this tab to ${gib(needed)}, past this GPU's ` +
                                `learned ${gib(this.#ceilingBytes)} ceiling.`,
                        });
                    }
                    await new Promise((resolve) => { this.#growWake = resolve; });
                    continue;
                }
                if (needed > this.#vramLimit) {
                    // The loop parks until setVramLimit() wakes it, so a
                    // raised limit grows on from what is already in VRAM. One
                    // note per limit value, so a visitor trying several values
                    // gets one note each rather than one per step.
                    this.#growPausedReason = 'limit';
                    if (this.#growPausedUnder !== this.#vramLimit) {
                        this.#growPausedUnder = this.#vramLimit;
                        this.#emit('status', {
                            code: 'limit', limit: this.#vramLimit,
                            text: `Paused growing at ${describeRange(r.lo, r.have, L)}: the next ` +
                                `position would take this tab to ${gib(needed)}, past its ` +
                                `${gib(this.#vramLimit)} VRAM limit. Raise the limit, or clear it, ` +
                                `and growth carries on from here — nothing already held is ` +
                                `dropped or downloaded again.`,
                        });
                    }
                    await new Promise((resolve) => { this.#growWake = resolve; });
                    continue;
                }
                if (this.#growPausedReason === 'ceiling') {
                    this.#growPausedReason = null;
                    this.#emit('status', {
                        code: 'ceiling-cleared',
                        text: `The learned GPU ceiling was reset: growing on from ` +
                            `${describeRange(r.lo, r.have, L)}.`,
                    });
                }
                if (this.#growPausedUnder !== null) {
                    this.#growPausedUnder = null;
                    if (this.#growPausedReason === 'limit') this.#growPausedReason = null;
                    this.#emit('status', {
                        code: 'limit-room',
                        text: `The VRAM limit has room again: growing on from ` +
                            `${describeRange(r.lo, r.have, L)}.`,
                    });
                }
                // Emit covered-open only once we know the next step also fits
                // under #ceilingBytes and #vramLimit, so the download bar never
                // gets stuck open on a peer already parked at its VRAM limit.
                if (wokeFromCovered) {
                    this.#growPausedReason = null;
                    this.#emit('status', {
                        code: 'covered-open',
                        text: `The cluster needs more coverage: resuming growth from ` +
                            `${describeRange(r.lo, r.have, L)}.`,
                    });
                }

                const p = dir === 'left' ? r.lo - 1 : r.hi;
                // Serialize buffer reservation and layout mutation through the
                // runner's queue so error scopes and block indices cannot race
                // with in-flight passes or async slot allocations.
                const alloc = await r.schedule(async () => {
                    if (this.#runner !== r) return { stale: true };
                    device.pushErrorScope('out-of-memory');
                    device.pushErrorScope('validation');
                    let res = null, validation = null, oom = null;
                    try {
                        res = dir === 'left' ? r.growLeft() : (r.growRight(), null);
                    } finally {
                        validation = await device.popErrorScope();
                        oom = await device.popErrorScope();
                    }
                    if (oom || validation) {
                        if (dir === 'left') r.cancelGrowLeft(res);
                        else r.cancelGrowRight();
                        return { error: oom ?? validation };
                    }
                    return { reserved: res };
                });
                if (alloc.stale) return;
                if (alloc.error) {
                    throw new Error(`GPU ran out of memory extending the KV cache for position ` +
                        `${p} (${alloc.error.message || 'out of memory'})`);
                }
                reserved = alloc.reserved;
                rightGrown = dir === 'right';
                if (this.#runner !== r) {
                    await rollback();
                    return;
                }

                weights = await this.#loadForGrowth(device, d, p, r);
                if (p >= 1 && p <= L && d.ds?.engram?.layers.includes(p - 1)) {
                    await this.#engram?.reader?.prepareLayer?.(p - 1);
                }

                if (this.#runner !== r) {
                    await rollback();
                    return;
                }
                const endNames = d.hc ? ['mixer_norm', 'mixer_down', 'mixer_up'] : ['norm'];
                const didCommit = await r.schedule(() => {
                    if (this.#runner !== r) return false;
                    prevEnd = { wte: r.w.wte, lm_head: r.w.lm_head };
                    for (const n of endNames) prevEnd[n] = r.w[n];
                    if (dir === 'left') r.prepend(weights, reserved);
                    else r.append(weights);
                    reserved = null;
                    rightGrown = false;
                    committed = true;
                    return true;
                });
                if (!didCommit) {
                    await rollback();
                    return;
                }
                await this.#check(r);
                if (this.#runner !== r) return;
                committed = false;

                // Announced only once the position is downloaded and warmed up.
                net.grow(r.lo, r.hi);
                this.#emit('grow', { lo: r.lo, hi: r.hi });
                // Flipped only by a step that happened, so the tie-break
                // alternates between growth steps. A paused iteration must not
                // consume it, or the direction after a resume would not follow
                // the last step taken.
                side = dir === 'left' ? 'right' : 'left';
            } catch (err) {
                // A lost GPU: #onLost() reloads and starts a new loop.
                await lossSettled(device);
                if (this.#runner !== r) {
                    if (reserved) { r.cancelGrowLeft(reserved); reserved = null; }
                    if (rightGrown) { r.cancelGrowRight(); rightGrown = false; }
                    if (weights && !committed) { destroyUnsharedWeights(weights, r.w); weights = null; }
                    return;
                }
                await rollback();
                const r2 = this.#runner;
                if (/ran out of memory/i.test(err?.message ?? '') && this.#losses === 0 && this.#goodBytes > 0) {
                    const safeBytes = safeCeilingBytes(this.#goodBytes, this.#ceilingHeadroom);
                    this.#ceilingBytes = Math.min(this.#ceilingBytes, safeBytes);
                    this.#emit('ceiling-learned', {
                        gpuKey: this.#gpuKey,
                        gpuLabel: this.#gpuLabel,
                        lastGoodBytes: this.#goodBytes,
                        failedBytes: r2 ? r2.vramBytes + this.#cost(d, r2, dir === 'left' ? r2.lo - 1 : r2.hi) : 0,
                        safeBytes,
                        reason: 'oom',
                    });
                }
                this.#emit('status', {
                    code: 'grow-stopped', cause: err,
                    text: `Stopped growing at ${describeRange(r2.lo, r2.have, L)} (${err.message}). ` +
                        `This tab keeps serving what it has.`,
                });
                return;
            }
        }
    }

    // DeepSeek V4.1's DSpark placement rule: the drafter lives on the peer
    // holding the head and every target layer (split.js dsparkSpan). A
    // growing head holder short of them grows left toward them first.
    #dsparkLeft(d, r) {
        if (!this.#dsparkWanted || !d.ds || !d.mtp?.dspark || !r?.head) return false;
        return r.lo > dsparkSpan(d)[0];
    }

    // Load the drafter onto `r` if it holds the head and the target layers
    // and it fits under the VRAM limit. Otherwise say why: speculation then
    // drafts from the chat only (route.js feed()'s n-gram lookup).
    async #maybeDspark(device, d, r) {
        if (!this.#dsparkWanted || !r || !d.ds || !d.mtp?.dspark || !r.head || r.dspark) return;
        const key = `${r.lo}-${r.hi}`;
        if (this.#dsparkTried === key) return;
        this.#dsparkTried = key;
        const p = d.mtp.dspark, [lo] = dsparkSpan(d);
        const fallback = 'Speculative decoding drafts from the chat only.';
        if (!r.dsparkHolds()) {
            this.#emit('status', { code: 'mtp', text: `Not loading the DSpark drafter: it needs blocks `
                + `${p.targets.join(', ')} and the head on one peer (positions ${lo}–${positions(d.n_layer) - 1}), `
                + `and this tab holds ${describeRange(r.lo, r.hi, d.n_layer)}. ${fallback}` });
            return;
        }
        const wteBytes = r.embed ? 0 : endBytes(d, 'embed');
        const needed = r.vramBytes + mtpBytes(d, { nMax: r.nMax, sessions: r.sessions, offload: !!r.experts })
            + wteBytes;
        const cap = Math.min(this.#vramLimit, this.#ceilingBytes);
        if (needed > cap) {
            this.#emit('status', { code: 'mtp', text: `Not loading the DSpark drafter: it would take this tab to `
                + `${gib(needed)}, past its ${gib(cap)} VRAM limit. ${fallback}` });
            return;
        }
        let wte = null;
        try {
            this.#emit('status', { code: 'mtp', text: 'Loading the DSpark drafter…' });
            const { manifest, baseUrl } = this;
            const m = await loadDspark(device, { baseUrl, manifest, d });
            if (!r.embed) wte = await loadEmbed(device, { baseUrl, manifest, d, have: r.w });
            device.pushErrorScope('out-of-memory');
            await r.schedule(() => r.attachDspark(m, { wte: wte?.wte ?? null, wteBytes: wte?.bytes ?? 0,
                                                     ...(this.#dsparkBlock && { blockSize: this.#dsparkBlock }) }));
            const oom = await device.popErrorScope();
            if (oom) throw new Error(`GPU ran out of memory (${oom.message || 'out of memory'})`);
            this.#emit('status', { code: 'mtp', text: `Holding the DSpark drafter (${gib((m.bytes ?? 0) + (wte?.bytes ?? 0))}, `
                + `block ${r.dsparkBlock}): speculative decoding drafts with it here.` });
        } catch (err) {
            this.#emit('status', { code: 'mtp', cause: err, text: `Could not load the DSpark drafter (${err.message}). ${fallback}` });
        }
    }

    // Load the MTP draft head onto a runner holding the head, if it fits
    // under the VRAM limit. A failure leaves speculation drafting from the
    // chat's own text only.
    async #loadMtp(device, d, r) {
        const draft = { ...d, linear: undefined, vocab: d.mtp.draftVocab };
        const needed = r.vramBytes + mtpBytes(d, { nMax: r.nMax, slots: r.slots })
            + scratchBytes(draft, r.tMax, r.nMax);
        const cap = Math.min(this.#vramLimit, this.#ceilingBytes);
        if (needed > cap) {
            this.#emit('status', { code: 'mtp', text: `Not loading the MTP draft head: it would take this tab to ` +
                `${gib(needed)}, past its ${gib(cap)} VRAM limit.` });
            return;
        }
        try {
            this.#emit('status', { code: 'mtp', text: 'Loading the MTP draft head…' });
            const { manifest, baseUrl } = this;
            const m = await loadMtp(device, { baseUrl, manifest, d });
            device.pushErrorScope('out-of-memory');
            r.attachMtp(m);
            const oom = await device.popErrorScope();
            if (oom) throw new Error(`GPU ran out of memory (${oom.message || 'out of memory'})`);
            this.#emit('status', { code: 'mtp', text: `Holding the MTP draft head (${gib(m.bytes ?? 0)}): ` +
                'speculative decoding drafts with it here.' });
        } catch (err) {
            this.#emit('status', { code: 'mtp', cause: err, text: `Could not load the MTP draft head (${err.message}). ` +
                'Speculative decoding drafts from the chat only.' });
        }
    }

    // Download one position for a growth step. A failed download (a stall, a
    // dropped connection, a 5xx) is retried with backoff, keeping the KV
    // already reserved for it, while the tab serves what it has. A GPU out of
    // memory, a permanent failure, or a replaced runner ends the step.
    async #loadForGrowth(device, d, p, r) {
        const L = d.n_layer;
        let wait = this.#growRetryMs[0];
        // Throttled: onBytes fires per stream chunk, and every event redraws
        // the page. The first and last bytes of a file always report, so a
        // download is visible the moment it starts and reads 100% when it ends.
        let last = 0;
        const step = (b, t) => {
            const now = performance.now();
            if (b > 0 && b < t && now - last < GROW_PROGRESS_MS) return;
            last = now;
            // One piece at a time, so the bar is this piece's own download
            // rather than a share of the model: it fills, the piece lands, and
            // the next piece starts it again.
            this.#emit('progress', {
                fraction: t ? b / t : 0,
                text: t ? `${describeRange(p, p + 1, L)}: ${(b / 2 ** 20).toFixed(0)}/` +
                          `${(t / 2 ** 20).toFixed(0)} MiB`
                        : `fetching ${describeRange(p, p + 1, L)}…`,
            });
        };
        for (;;) {
            try {
                return await this.#load(device, d, p, step);
            } catch (err) {
                if (err.permanent || /ran out of memory/.test(err.message) || this.#runner !== r) throw err;
                this.#emit('status', {
                    code: 'retry', cause: err,
                    text: `Downloading ${describeRange(p, p + 1, L)} failed (${err.message}). ` +
                        `Trying again in ${Math.round(wait / 1000)}s; this tab keeps serving ` +
                        `${describeRange(r.lo, r.have, L)}.`,
                });
                await new Promise((resolve) => setTimeout(resolve, wait));
                if (this.#runner !== r) throw err;
                wait = Math.min(wait * 2, this.#growRetryMs[1]);
            }
        }
    }

    // Upload one position's weights. An end loads only what it needs: `wte`
    // for the embedding, the final norm and LM head for the head. It reuses
    // tensors the runner already holds, so a peer holding both ends stores a
    // tied table once.
    #load(device, d, p, onBytes) {
        if (this.#loadOverride) return this.#loadOverride(p);
        const { manifest, baseUrl } = this;
        const have = this.#runner?.w;
        if (p === 0) return loadEmbed(device, { baseUrl, manifest, d, onBytes, have });
        if (p === positions(d.n_layer) - 1) return loadHead(device, { baseUrl, manifest, d, onBytes, have });
        // An offloading peer skips the resident expert upload; #fill routes
        // the records to the store instead (#takeExperts).
        const offloaded = this.#offload && d.moe?.layers.has(p - 1);
        return loadBlock(device, { baseUrl, manifest, d, index: p - 1, onBytes,
                                   ...(offloaded && { experts: false }) });
    }

    // One offloaded block's expert records, into the store: streamed straight
    // into the mapped park buffers (mode 'ram'), or copied into OPFS once and
    // read on demand from there (mode 'disk'; resumable, content-keyed —
    // expert-disk.js). Layer files are named by the block's global index, so
    // a peer serving a different range later still finds its copy.
    async #takeExperts(store, b, layer, step) {
        const { manifest, baseUrl } = this;
        const desc = expertsDesc(manifest, b);
        if (this.#offload.mode === 'ram') {
            const w = store.parkWriter(layer);
            try {
                await loadFileInto(baseUrl, desc.file, (at, bytes) => w.write(at, bytes),
                                   { bytes: desc.size, onBytes: step });
                w.finish();
            } catch (err) {
                w.abort();
                throw err;
            }
            return;
        }
        let key;
        if (this.#expertDisk) {
            key = expertKey(manifest, baseUrl);
            const diskStore = this.#expertDisk.ingestStore(key);
            try {
                ({ key } = await ingestExperts({ baseUrl, manifest,
                    layers: new Map([[b, desc]]), store: diskStore,
                    onProgress: ({ done, total }) => step(done, total) }));
            } finally {
                await diskStore.done?.();
            }
        } else {
            if (typeof globalThis.navigator?.storage?.getDirectory !== 'function') {
                throw new Error('disk expert offload requires browser OPFS or a configured expertDisk backend');
            }
            await persistStorage();
            // A private window keeps site storage in memory and caps it (Chrome:
            // ~1 GB, measured 2026-11, while estimate() still reports 10 GiB — so
            // no precheck can tell); a full disk refuses the same way. Either
            // ends the ingest with QuotaExceededError, early and cheaply: say
            // which two things it can be.
            try {
                ({ key } = await ingestExperts({ baseUrl, manifest,
                    layers: new Map([[b, desc]]),
                    onProgress: ({ done, total }) => step(done, total) }));
            } catch (err) {
                if (err?.name !== 'QuotaExceededError' && !/quota/i.test(err?.message ?? '')) throw err;
                throw Object.assign(new Error(`the browser would not store this model's experts on disk `
                    + `(${(desc.size / 2 ** 30).toFixed(2)} GiB for this block alone). Either the disk is `
                    + `full, or this is a private window, which keeps site storage in memory and caps `
                    + `it near 1 GB. Free some disk space, or open the link in a normal window.`),
                    { cause: err, name: 'QuotaExceededError' });
            }
        }
        if (this.#runner?.experts !== store) return;
        if (!this.#reader) {
            // `?expertReaders=` tunes the OPFS read width. Measured neutral on
            // the 30B (the disk tier is not read-parallelism bound: per token
            // the 48 cut round-trips dominate, disk wait is ~40% of them), so
            // the default stays 4; the knob is kept for faster storage.
            const reader = this.#expertDisk
                ? await this.#expertDisk.openReader(key, { workers: this.#offload.readers ?? 4 })
                : await OpfsExpertReader.open([], {
                    dir: [EXPERT_DISK_DIR, key], workers: this.#offload.readers ?? 4 });
            if (this.#runner?.experts !== store) {
                reader.close();
                return;
            }
            this.#reader = reader;
        }
        store.setDisk({ reader: this.#reader });
        await this.#reader.openLayer(layer, desc, expertFileName(b));
        store.attach(layer);
    }

    // The signaling server refused our reclaim on reconnect (granted another
    // range or none), so Mesh released the claim. Drop the local runner and
    // GPU device so this tab cleanly becomes a spectator instead of holding
    // VRAM it is no longer serving.
    #onReclaimLost(want, got) {
        if (!this.#runner && this.#role === 'spectator') return;
        const dev = this.#device;
        const runner = this.#runner;
        this.#device = null;
        this.#runner = null;
        this.#closeReader();
        this.#good = null;
        this.#goodBytes = 0;
        this.#role = 'spectator';
        this.#wakeGrowth();
        try { runner?.destroy?.(); } catch { /* already gone */ }
        try { dev?.destroy?.(); } catch { /* already gone */ }
        const L = this.#dims?.n_layer;
        const was = want && L != null ? describeRange(want[0], want[1], L)
            : want ? `${want[0]}–${want[1] - 1}` : 'its range';
        const instead = got && L != null ? describeRange(got[0], got[1], L)
            : got ? `${got[0]}–${got[1] - 1}` : 'nothing';
        this.#emit('status', {
            code: 'reclaim-lost',
            text: `Stopped lending ${was} after reconnecting (the server offered ${instead}). ` +
                `This tab is now a spectator.`,
            error: true, pill: 'not lending',
        });
        this.#emit('change');
    }

    // Close and release the OPFS expert reader workers, if open.
    #closeReader() {
        const reader = this.#reader;
        this.#reader = null;
        reader?.close();
    }

    // Cost of one position `p` within a range starting at `lo` (counting a tied
    // embedding/head table only once).
    #posCost(d, r, p, lo) {
        const tied = d.tied_lm_head !== false;
        if (p === 0) return endBytes(d, 'embed');
        if (p === positions(d.n_layer) - 1) return tied && lo === 0 ? 0 : endBytes(d, 'head');
        return blockBytes(d, { nMax: r.nMax, slots: r.slots, sessions: r.sessions,
                               snaps: r.snapSlots, index: p - 1 });
    }

    // What position `p` will add to `r.vramBytes`, from the manifest's file
    // sizes (split.js). #growClaim() checks it against the VRAM limit before
    // fetching.
    #cost(d, r, p) {
        const tied = d.tied_lm_head !== false;
        if (p === 0) return tied && r.w.lm_head ? 0 : endBytes(d, 'embed');
        if (p === positions(d.n_layer) - 1) return tied && r.w.wte ? 0 : endBytes(d, 'head');
        return blockBytes(d, { nMax: r.nMax, slots: r.slots, sessions: r.sessions,
                               snaps: r.snapSlots, index: p - 1 });
    }

    async #openDevice() {
        const webgpu = this.#gpu ?? globalThis.navigator?.gpu;
        if (!webgpu) throw new Error('This browser has no WebGPU, so this tab can chat but '
            + 'cannot hold any of the model. WebGPU needs a recent desktop Chrome or Edge, '
            + 'Safari 26 or later, or Firefox 141 or later on Windows.');
        const adapter = await webgpu.requestAdapter({ powerPreference: 'high-performance' });
        if (!adapter) throw new Error('WebGPU is present but no adapter was returned.');

        const gpu = await adapterLabel(adapter);
        this.#gpuLabel = gpu;
        this.#gpuKey = gpuFingerprint(gpu, this.#webglRenderer);
        console.log(`WebGPU adapter: ${gpu}  (maxBufferSize `
            + `${(adapter.limits.maxBufferSize / 2 ** 20).toFixed(0)} MiB)`);
        this.#emit('progress', { text: `GPU: ${gpu}` });

        // 4 GiB fits Qwen3.8-27B's ~1.27 GiB q8 wte/lm_head and DeepSeek-V4.1's
        // ~2.11 GiB 384-expert MXFP4 slice tables. Clamped to adapter limits.
        const want = 4 * 2 ** 30;
        // `timestamp-query` is used only by profiled jobs (model/gpuprof.js).
        // Without it a profile has only CPU phases. `subgroups` and the
        // adapter's full workgroup memory select the faster builds of the
        // DeepSeek V4.1 kernels (model/kernels-dsv41.js); every kernel also
        // runs without them.
        const features = ['shader-f16', 'timestamp-query', 'subgroups'].filter((f) => adapter.features.has(f));
        setWgslLanguageFeatures(webgpu.wgslLanguageFeatures);
        const device = await adapter.requestDevice({
            requiredFeatures: features,
            requiredLimits: {
                maxBufferSize: Math.min(want, adapter.limits.maxBufferSize),
                maxStorageBufferBindingSize: Math.min(want, adapter.limits.maxStorageBufferBindingSize),
                maxStorageBuffersPerShaderStage: Math.min(16, adapter.limits.maxStorageBuffersPerShaderStage),
                maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
            },
        });
        this.#adopt(device);
        let gpuErrorNoted = false;
        device.addEventListener('uncapturederror', (ev) => {
            console.error('WebGPU error:', ev.error.message);
            if (gpuErrorNoted) return;
            gpuErrorNoted = true;
            this.#emit('status', {
                code: 'gpu-error', cause: ev.error,
                text: `WebGPU reported an error this tab wasn't watching for `
                    + `(${ev.error.message}). Replies from here on may be corrupted. Reload `
                    + `the page if they start looking wrong.`,
                error: true, pill: 'GPU error',
            });
        });
        return device;
    }

    // Make `device` the one the runner lives on, and watch for its loss.
    #adopt(device) {
        this.#device = device;
        device.lost?.then((info) => this.#onLost(device, info));
        return device;
    }

    // The GPU device was lost, which frees every buffer on it. Give the
    // holding back at once so other peers stop routing here, then reload a
    // smaller one on a new device: the last holding a whole pass ran on if
    // a newer position had not passed yet (that step failed), else one
    // position fewer than held (a real job failed).
    // Growth stops below the size that failed. After MAX_LOSSES, or with
    // nothing left to hold, the tab stops lending.
    #onLost(device, info) {
        if (info.reason === 'destroyed' || device !== this.#device) return;
        const r = this.#runner;
        const d = this.#dims;
        const held = r && r.have > r.lo ? [r.lo, r.have] : null;
        const size = (x) => (x ? x[1] - x[0] : 0);
        const good = this.#good;
        const lastGoodBytes = this.#goodBytes;
        const failedBytes = r?.vramBytes ?? 0;
        let fixedBytes = 0;
        if (r && d && held) {
            let heldPosBytes = 0;
            for (let p = held[0]; p < held[1]; p++) heldPosBytes += this.#posCost(d, r, p, held[0]);
            fixedBytes = Math.max(0, failedBytes - heldPosBytes);
        }

        let target = !held ? null
            : size(good) < size(held) ? good
            : size(held) > 1 ? [held[0], held[1] - 1] : null;
        this.#device = null;
        this.#runner = null;
        this.#closeReader();
        this.#good = null;
        this.#goodBytes = 0;
        this.#role = 'spectator';
        this.#wakeGrowth();
        try { r?.destroy?.(); } catch { /* already gone */ }
        try { device?.destroy?.(); } catch { /* already gone */ }
        this.#net?.release();
        this.#losses++;

        // Only teach a persisted ceiling when the loss actually looks like
        // memory exhaustion: either it happened while checking a newly added
        // position (`size(good) < size(held)`) or the driver message names a
        // memory/residency failure. Stray sleep/resume or driver resets on a
        // steady-state holding recover without permanently capping the GPU.
        // Also only record on the first clean-device loss in this session so
        // degraded retries cannot poison the cap.
        const minBlocks = Math.max(1, this.#net?.minBlocks || 1);
        const diedDuringCheck = held != null && size(good) < size(held);
        const oomLikeLoss = diedDuringCheck || OOM_LOSS_RE.test(String(info?.message ?? ''));
        if (this.#losses === 1 && oomLikeLoss && lastGoodBytes > 0) {
            const safeBytes = safeCeilingBytes(lastGoodBytes, this.#ceilingHeadroom);
            this.#ceilingBytes = Math.min(this.#ceilingBytes, safeBytes);
            this.#emit('ceiling-learned', {
                gpuKey: this.#gpuKey,
                gpuLabel: this.#gpuLabel,
                lastGoodBytes,
                failedBytes,
                safeBytes,
                reason: 'device-lost',
            });
        }
        if (target && Number.isFinite(this.#ceilingBytes) && d && r) {
            target = trimRangeToCeiling(target, this.#ceilingBytes, {
                minBlocks,
                fixedBytes,
                costOf: (p, lo) => this.#posCost(d, r, p, lo),
            });
        }
        this.#emit('change');

        const L = d?.n_layer;
        const was = held ? describeRange(held[0], held[1], L) : 'nothing yet';
        const n = target ? target[1] - target[0] : 0;
        if (!target || n < minBlocks || this.#losses >= MAX_LOSSES
            || !this.#serveArgs) {
            this.#emit('status', {
                code: 'gpu-lost', cause: info,
                text: `WebGPU device lost while holding ${was}: ${info.message}. ` +
                    `This tab has stopped lending. Reload the page.`,
                error: true, pill: 'device lost',
            });
            return;
        }
        this.#ceiling = Math.min(this.#ceiling, n);
        this.#emit('status', {
            code: 'gpu-recovering', cause: info,
            text: `WebGPU device lost while holding ${was}: ${info.message}. ` +
                `Reloading ${describeRange(target[0], target[1], L)} on a new device, ` +
                `and growing no further than ${n} positions.`,
        });
        this.#reload(target).catch((err) => console.error('reload:', err));
    }

    // Claim `[lo, hi)` again on a new device and fill it, then grow up to the
    // ceiling if serve() was growing.
    async #reload([lo, hi]) {
        const { net } = this;
        const d = this.#dims;
        const a = this.#serveArgs;
        let device = null;
        try {
            device = this.#openOverride ? this.#adopt(await this.#openOverride())
                : await this.#openDevice();
            const range = await net.claim(hi - lo, [lo, hi]);
            if (!range || range[0] !== lo || range[1] !== hi) {
                throw new Error(`the server did not give back positions ${lo}-${hi - 1}`);
            }
            await this.#fill(device, d, lo, hi, 0, a.sessions, a.slots, a.ctx, a.pageTokens,
                             a.snapEvery, a.snapSlots, a.waitMs);
            await this.#maybeDspark(device, d, this.#runner);
            this.#emit('status', {
                code: 'gpu-recovered',
                text: `Lending again, holding ${describeRange(lo, hi, d.n_layer)}.`,
            });
            if (a.autoGrow) this.#growClaim(device, d).catch((err) => console.error('growClaim:', err));
        } catch (err) {
            // Lost again: that loss's #onLost() has taken over.
            await lossSettled(device);
            if (device && this.#device !== device) return;
            this.#device = null;
            device?.destroy();
            this.#runner = null;
            this.#closeReader();
            this.#role = 'spectator';
            net.release();
            this.#emit('status', {
                code: 'gpu-lost', cause: err,
                text: `Could not reload after losing the GPU (${err.message}). ` +
                    `This tab has stopped lending. Reload the page.`,
                error: true, pill: 'device lost',
            });
        } finally {
            this.#emit('change');
        }
    }

    async #selfCheck(device) {
        const checks = [
            { label: 'kernels', run: () => runAllTests(device) },
            { label: 'the architecture', run: () => smokeForward(device) },
        ];
        for (const [i, { label, run }] of checks.entries()) {
            this.#emit('progress', { text: `checking ${label}…`, fraction: i / checks.length });
            const { ok, rows } = await run();
            if (ok) continue;
            const bad = rows.filter((r) => !r.ok);
            throw new Error(
                `${bad.length} of ${rows.length} checks on ${label} failed on this GPU, so this ` +
                `tab will not join the cluster:\n  ` +
                bad.map((r) => `${r.name}: ${r.detail ?? ''}`).join('\n  '));
        }
    }

    // --- Generation ---

    // Stream a reply to `text`, which the caller has already wrapped in its
    // chat template. Yields one `{ text, tokenId, trace }` per generated
    // token, where `text` is the whole reply decoded so far. Ends on EOS, on
    // `maxTokens` ('length', default Infinity), when the context is full
    // ('context'), or on stop() ('stopped'). `lastStopReason` says which. To
    // end earlier (a stop-sequence match), stop pulling: breaking a
    // `for await` loop finalizes the generator.
    //
    // Every job's timing is kept in `lastProfile` for web/profile.js: `rt` and
    // `trace` from the router, plus `overhead`, the time this tab spent
    // between an answer and sending the next job. `prof` (0/1/2) also asks the
    // peers for GPU timings (see model/gpuprof.js).
    //
    // `loop` (default on) decodes with the closed loop (route.js's decode()):
    // the head feeds each token back in and this tab only receives, so there
    // is no round trip from this tab per token. stop() halts the loop. Tokens
    // already fed (usually one or two) still arrive and are part of the reply.
    // With `loop` off, this tab sends every token back itself.
    //
    // `lastFed` is how many generated tokens the context gained. A caller that
    // cuts the reply short rewinds from it. With the loop it can be more than
    // were yielded.
    async *generate(text, opts = {}) {
        this.#idle('starting another reply');
        this.#generating = true;
        const start = this.#router.ctxLen;
        this.#lastFed = 0;
        try {
            yield* (opts.loop === false ? this.#roundTrip(text, opts) : this.#closedLoop(text, opts));
        } finally {
            this.#stream = null;
            this.#generating = false;
            // A turn refused for a full context fed nothing, not even its
            // prompt.
            const fedPrompt = this.#router.ctxLen > start ? this.#lastPromptTokens : 0;
            this.#lastFed = Math.max(0, this.#router.ctxLen - start - fedPrompt);
        }
    }

    // Shared setup: the prompt's ids, the budget, and which limit applies.
    async #prepare(text, { temp, topK, topP, rep, freq, pres, ngram, maxTokens = Infinity, prof = 0,
                           spec = false, specConf = null, specBlock = null, pipelined = false,
                           pipeFloor = null, pipeDepth = null, pipeLazy = null, pipeTest = null,
                           wire = null, allowSpecial = false, parts = null }) {
        this.#stopRequested = false;
        this.#router.resetRepairs();
        // `rep`/`freq`/`pres`/`ngram` are passed through. The router turns
        // them into the summary the head samples with, since the router has
        // the token ids and the head has the logits row.
        // `spec`: the head drafts and verifies (closed loop only; see
        // route.js feed()).
        // DeepSeek V4.1 verifies on its own path (stage.js #ds*; S3) and drafts
        // with DSpark where the head holder loaded it, else from the chat.
        // `specConf` / `specBlock`: the DSpark knobs (route.js specKnobs).
        // `pipelined` (with `spec`; DeepSeek V4.1 with the DSpark drafter):
        // the head streams each block as one-row frames, several in flight
        // (route.js pipeStep(), S4b); `pipeFloor` / `pipeDepth` / `pipeLazy`
        // its knobs (route.js pipeKnobs) and `pipeTest` a test hook.
        // `wire: 'q8'` (DeepSeek V4.1; ignored elsewhere): the rows between
        // peers go as q8 instead of f16 (net.js quantQ8), about half the
        // bytes, not bit-exact. A one-peer path sends no rows either way.
        const useSpec = !!spec;
        const opts = { temp, topK, ...(topP != null && { topP }), rep, freq, pres, ngram, prof, spec: useSpec,
                       ...(wire === 'q8' && { wire }),
                       ...(useSpec && Number.isFinite(specConf) && { specConf }),
                       ...(useSpec && Number.isInteger(specBlock) && { specBlock }),
                       ...(useSpec && pipelined && { pipelined: true,
                           ...(Number.isInteger(pipeFloor) && { pipeFloor }),
                           ...(Number.isInteger(pipeDepth) && { pipeDepth }),
                           ...(pipeLazy === false && { pipeLazy }),
                           ...(pipeTest && { pipeTest }) }) };
        const samples = [];
        this.#lastProfile = { level: prof, samples };
        const promptIds = parts ? await encode(parts) : await encode(text, { allowSpecial });
        this.#lastPromptTokens = promptIds.length;
        const ctx = this.ctxMax;
        const room = ctx - this.#router.ctxLen - promptIds.length;
        if (room <= 0) throw new ContextFullError(promptIds.length, ctx - this.#router.ctxLen, ctx);
        const budget = Math.min(maxTokens, room);
        // Which limit the budget comes from. They need different fixes from
        // the user: a higher cap, or a new chat.
        const ceiling = budget < maxTokens ? 'context' : 'length';
        return { opts, samples, promptIds, budget, ceiling };
    }

    async *#closedLoop(text, options) {
        const { opts, samples, promptIds, budget, ceiling } = await this.#prepare(text, options);
        const keep = (kind, n, a) => samples.push({ kind, n, rt: a.rt, loop: true, closed: a.closed,
            ...(a.draft && { draft: true }), ...(a.spec && { spec: a.spec }), ...(a.pipe && { pipe: a.pipe }),
            ...(a.link && { link: a.link }), trace: a.trace ?? [] });

        // The router sends every chunk but the last as prefill, several in
        // flight. The last opens the loop.
        const last = Math.floor((promptIds.length - 1) / T_MAX) * T_MAX;
        const onChunk = (a) => { keepChunk(samples, a); this.#emit('change'); };
        const stream = this.#router.decode(promptIds, opts, { budget, onChunk });
        this.#stream = stream;
        if (this.#stopRequested) stream.halt();
        const decoder = await createStreamDecoder();
        try {
            let first = true;
            for await (const a of stream) {
                keep(first ? 'prefill' : 'decode', first ? promptIds.length - last : 1, a);
                first = false;
                this.#emit('change');
                if (!a.fed) continue;          // the answer that ended the stream; not in the reply
                const delta = decoder.push(a.token);
                yield { text: decoder.text, delta, tokenId: a.token, trace: a.trace };
            }
            this.#lastStopReason = stream.reason === 'eos' ? 'eos'
                : stream.reason === 'stopped' ? 'stopped' : ceiling;
        } finally {
            // On a consumer that stopped pulling (a stop sequence) or an
            // error: halt the loop and wait for the history to settle before
            // anyone rewinds it. An error during the drain is thrown, since
            // the context may not hold everything that was shown.
            stream.halt();
            await stream.drain();
            if (stream.error) throw stream.error;
        }
    }

    async *#roundTrip(text, options) {
        const { opts, samples, promptIds, budget, ceiling } = await this.#prepare(text, options);
        const keep = (kind, n, r) => {
            samples.push({ kind, n, rt: r.rt, ...(r.link && { link: r.link }), trace: r.trace ?? [] });
            return r;
        };
        // Prefill: the router sends every chunk but the last as prefill,
        // several in flight. The last chunk's token is the first of the reply.
        let tok = null, eos = false, trace = null;
        const last = Math.floor((promptIds.length - 1) / T_MAX) * T_MAX;
        const onChunk = (a) => { keepChunk(samples, a); this.#emit('change'); };
        ({ token: tok, eos, trace } = keep('prefill', promptIds.length - last,
                                           await this.#router.submit(promptIds, opts, { onChunk })));
        this.#emit('change');
        let answered = performance.now();

        const decoder = await createStreamDecoder();
        this.#lastStopReason = ceiling;
        for (let n = 0; n < budget; n++) {
            if (this.#stopRequested) { this.#lastStopReason = 'stopped'; return; }
            // The head marks an end-of-text token. The budget is checked here.
            if (eos) { this.#lastStopReason = 'eos'; return; }

            const delta = decoder.push(tok);
            yield { text: decoder.text, delta, tokenId: tok, trace };

            const prev = samples.at(-1);
            if (prev) prev.overhead = Math.round((performance.now() - answered) * 100) / 100;
            ({ token: tok, eos, trace } = keep('decode', 1, await this.#router.submit([tok], opts)));
            answered = performance.now();
            this.#emit('change');
        }
    }

    // End the current generate(): after the in-flight token, or with the
    // closed loop, once the tokens already fed have arrived.
    stop() {
        this.#stopRequested = true;
        this.#stream?.halt();
    }

    // Drop the last `n` tokens from the context, for a caller whose template
    // logic decides some generated tokens should not be kept. Later jobs
    // overwrite the KV rows past the new end. On a hybrid checkpoint the
    // recurrent state cannot be trimmed, so the next turn rebuilds the context
    // (route.js's rewind()).
    rewind(n) { this.#router.rewind(n); }

    // --- Chats ---
    //
    // A conversation (route.js's makeConversation) is one chat's token history
    // and the session the peers hold it under. One is active. The others are
    // parked, and their caches stay on the peers until idle eviction. None of
    // these methods may be called during a generate().

    #idle(what) {
        if (this.#generating) throw new Error(`a reply is still being generated. Stop it before ${what}.`);
    }

    // Make a conversation in this tab's mesh without activating it. It is
    // empty, or holds the token ids of a stored chat, which its first turn
    // rebuilds from.
    newConversation(history = []) {
        return makeConversation({ mesh: this.meshTag, history });
    }

    // Make `conv` the active chat. Throws for a chat of another mesh.
    switchTo(conv) { this.#idle('switching chats'); this.#router.switchTo(conv); }

    // Start a new chat and activate it. The previous one is parked.
    newChat() { this.#idle('starting a new chat'); return this.#router.newChat(); }

    // End a chat and free its caches on the peers immediately. If it was the
    // active chat, a new one replaces it.
    discard(conv = this.conversation) { this.#idle('deleting a chat'); this.#router.discard(conv); }

    // End the active chat and start a new one.
    reset() { this.discard(); }

    drop() {
        const dev = this.#device;
        const runner = this.#runner;
        this.#device = null;
        this.#runner = null;
        this.#role = 'spectator';
        this.#wakeGrowth();
        this.#closeReader();
        const ple = this.#ple;
        this.#ple = null;
        Promise.resolve(ple?.reader?.close?.()).catch((err) => console.warn('ple reader close:', err));
        const engram = this.#engram;
        this.#engram = null;
        Promise.resolve(engram?.reader?.close?.()).catch((err) => console.warn('engram reader close:', err));
        this.#net?.stop();
        try { runner?.destroy?.(); } catch { /* already gone */ }
        dev?.destroy?.();
    }

    // --- Read-only state, for the caller's rendering ---

    get net() { return this.#net; }
    get runner() { return this.#runner; }
    get role() { return this.#role; }
    get canPrompt() { return this.#canPrompt; }
    get dims() { return this.#dims; }
    get ctxLen() { return this.#router?.ctxLen ?? 0; }
    // The context window of this mesh's chats, in tokens.
    get ctxMax() { return this.#ctx ?? this.#runner?.nMax ?? runnerCtx(null, this.#net?.ctx, this.#manifest?.n_pos); }
    // The checkpoint has linear_attention blocks, whose recurrent state a
    // rewind cannot trim (route.js's rewind(), which marks the chat stale
    // instead). A caller that would rewind to reuse a context must check this
    // first: on a hybrid checkpoint the next turn rebuilds the whole chat, so
    // a rewind costs more than the miss it avoids.
    get hybrid() { return !!this.#router?.hybrid; }
    get conversation() { return this.#router?.conversation ?? null; }
    get meshTag() { return this.#router?.mesh ?? null; }
    // A copy of the active chat's token ids: what the peers were fed, and what
    // a stored chat is rebuilt from.
    get history() { return Uint32Array.from(this.#router?.history ?? []); }
    get ran() { return this.#router?.ran ?? 0; }
    // What the router's ack waits have had to absorb (route.js's congestion).
    get congestion() { return this.#router?.congestion ?? null; }
    // What the prefix probes have found (route.js's shared).
    get share() { return this.#router?.shared ?? null; }
    // Tokens of the last prompt the peers already held, so this tab never sent
    // them. Reported next to `lastPromptTokens`, which counts the whole prompt.
    get lastShared() { return this.#router?.lastShared ?? 0; }
    get blocksPerSec() { return this.#sp; }
    get vramLimit() { return this.#vramLimit; }
    get ceilingBytes() { return this.#ceilingBytes; }
    get gpuKey() { return this.#gpuKey; }
    get lastStopReason() { return this.#lastStopReason; }
    get lastPromptTokens() { return this.#lastPromptTokens; }
    get lastFed() { return this.#lastFed; }
    get lastProfile() { return this.#lastProfile; }
    get vramBytes() { return this.#runner?.vramBytes ?? 0; }
    // The expert store's own system RAM (real bytes, experts.js hostBytes):
    // 0 when nothing is offloaded. The OS file cache is not in it.
    get expertHostBytes() { return this.#runner?.experts?.hostBytes?.() ?? 0; }
}
