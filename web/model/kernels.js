// Every WGSL kernel and its JS wrapper.
//
// Layout of this file:
//   1. config       default model dims
//   2. gpu helpers  pipeline cache, bind groups, dispatch, buffer upload/read
//   3. KERNEL       every WGSL shader, keyed by name
//   4. ops          one JS wrapper per kernel (uniform + bind + dispatch)
//
// The forward pass is in model.js, the tests in web/dev/kernels.test.js, and
// the math each kernel implements in docs/model.md.
//
// Three caches, all keyed on content: pipelines by WGSL source, uniform buffers
// by byte payload, and bind groups by (pipeline, buffers). A pass reuses the
// objects that are the same in every layer.

// --- 1. Config ---

export const F32 = 4;

// SmolLM2-135M: the defaults for tests and the smoke check. Real checkpoints
// take their dims from the manifest (loader.js's dimsFromManifest). `group` =
// n_heads / n_kv_heads is the GQA sharing factor.
export const DIMS = {
    hidden:     576,
    n_layer:     30,
    n_heads:      9,
    n_kv_heads:   3,
    head_dim:    64,
    ffn:       1536,
    vocab:    49152,
    n_pos:     8192,
    group:        3,
    rms_eps:   1e-5,
    // SmolLM2's config.json sets rope_theta = 100000, not the Llama default of
    // 10000. A wrong base gives wrong but fluent text.
    rope_theta: 100000.0,
};

// --- 2. GPU helpers ---

// GPUBufferUsage bits as literals, so this module loads on insecure origins,
// where the `GPUBufferUsage` global is undefined.
const STORAGE   = 0x80;
const COPY_DST  = 0x08;
const COPY_SRC  = 0x04;
const UNIFORM   = 0x40;
const MAP_READ  = 0x01;
const MAP_WRITE = 0x02;
const COMPUTE_STAGE = 0x4;

// Uniform payloads. WGSL rounds uniform struct sizes up to a multiple of 16
// bytes, so uniforms are built as 4 or 8 u32 slots, unused slots zero.
export const u4 = (a = 0, b = 0, c = 0, d = 0) => new Uint32Array([a, b, c, d]);
export const u8 = (a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, g = 0, h = 0) =>
    new Uint32Array([a, b, c, d, e, f, g, h]);

// Re-exported from gpu-ceiling.js so lightweight pages (create.html) can share
// the exact same adapter label without pulling in the WGSL shaders below.
export { adapterLabel } from '../gpu-ceiling.js';

export function uploadF32(device, data, extraUsage = 0) {
    const buf = device.createBuffer({
        size: Math.max(data.byteLength, 16),
        usage: STORAGE | COPY_DST | COPY_SRC | extraUsage,
    });
    device.queue.writeBuffer(buf, 0, data);
    return buf;
}

// f16 weights. The bytes are uploaded as-is (WebGPU buffers are untyped). A
// WeakSet records which buffers are f16, because the shader source depends on
// it and a GPUBuffer has no type.
//
// Only weights are f16. Activations, the KV cache and every accumulator are
// f32.
const f16Buffers = new WeakSet();

export const isF16 = (buf) => f16Buffers.has(buf);

export function uploadF16(device, data, extraUsage = 0) {
    // writeBuffer needs a multiple of 4 bytes, so an odd-length f16 tensor is
    // padded by one element. The pad is never read: every shader bounds its
    // indexing by the uniform dims.
    const padded = data.byteLength % 4 === 0 ? data : (() => {
        const out = new Uint16Array(data.length + 1);
        out.set(data);
        return out;
    })();
    const buf = uploadF32(device, padded, extraUsage);   // uploads raw bytes
    f16Buffers.add(buf);
    return buf;
}

// A zero-filled f16 weight buffer of `n` elements, registered for isF16().
// For the bench harness.
export function makeStorageF16(device, n, extraUsage = 0) {
    const buf = makeStorage(device, n * 2, extraUsage);
    f16Buffers.add(buf);
    return buf;
}

// q8 weights: int8 values packed four to a u32, plus one f32 scale per group
// of `group` values along K. A WeakMap records which buffers are quantized and
// where their scales are.
//
// q8 needs no optional device feature (f16 needs `shader-f16`, which some GPUs
// lack), so it runs anywhere, at a quarter of f32's size.
const q8Meta = new WeakMap();

export const isQ8 = (buf) => q8Meta.has(buf);
export const q8Of = (buf) => q8Meta.get(buf);

// `data` is the raw int8 block as bytes. `scales` is [N, ceil(K/group)] f32.
export function uploadQ8(device, data, scales, group) {
    // writeBuffer requires a multiple of 4 bytes; zero-pad any unaligned tail.
    const padded = data.byteLength % 4 === 0 ? data : (() => {
        const src = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        const out = new Uint8Array(Math.ceil(src.byteLength / 4) * 4);
        out.set(src);
        return out;
    })();
    const buf = uploadF32(device, padded);        // uploads raw bytes
    q8Meta.set(buf, { scales: uploadF32(device, scales), group });
    return buf;
}

// An empty q8-shaped buffer pair, for the expert store's VRAM pools: slots
// are filled by copyBufferToBuffer from parked or disk-read records, and the
// kernels read it like any uploadQ8 result.
export function makeQ8Storage(device, byteLength, scalesByteLength, group) {
    const buf = makeStorage(device, byteLength);
    q8Meta.set(buf, { scales: makeStorage(device, scalesByteLength), group });
    return buf;
}

export function uploadU32(device, data) {
    const buf = device.createBuffer({
        size: Math.max(data.byteLength, 16),
        usage: STORAGE | COPY_DST | COPY_SRC,
    });
    device.queue.writeBuffer(buf, 0, data);
    return buf;
}

export function makeStorage(device, byteLength, extraUsage = 0) {
    return device.createBuffer({
        size: Math.max(byteLength, 16),
        usage: STORAGE | COPY_DST | COPY_SRC | extraUsage,
    });
}

// A host-visible upload buffer, mapped at creation: the CPU writes into its
// mapped range, unmaps it, and the GPU's copy engine reads it as a copy
// source. On a discrete GPU Dawn places MAP_WRITE memory in the upload heap —
// system RAM — so the bytes never cost VRAM; the expert store parks offloaded
// layers' experts in these (experts.js). A mapped buffer may not be referenced
// by submitted commands, so the writer unmaps before the first copy.
export function makeUpload(device, byteLength) {
    return device.createBuffer({
        size: Math.max(byteLength, 16),
        usage: MAP_WRITE | COPY_SRC,
        mappedAtCreation: true,
    });
}

// --- Uniform / bind group caches ---
//
// Uniforms and bind groups depend only on their inputs, and every layer
// dispatches with the same dims, so a pass reuses a small set of objects.
// Uniforms are keyed on their byte payload.
//
// One uniform buffer per kernel, rewritten before each dispatch, would not
// work: queue.writeBuffer is applied before the command buffer executes, so
// every layer would see the last write. Each payload needs its own buffer.
//
// Entries that include T_past go stale every decode step, so both caches are
// bounded LRUs. Evicted entries are dropped, not destroyed, because a cached
// bind group may still reference an evicted buffer. For the same reason, do
// not destroy() a buffer that has been passed to an op while the device is
// still in use.
//
// Uniform payloads are shared across layers, so few are live at once. Bind
// groups reference each layer's own weight and KV buffers, so there are about
// n_layer × 14 stable ones. The limit is above that.
// Static uniform/bind-group cache limits. Dynamic uniforms keep per-step
// T_past/T_act bind groups static across decode steps; these limits also give
// headroom for multi-session MoE+HC models with many distinct per-session
// buffer bindings.
const UNIFORM_CACHE_LIMIT    = 1024;
const BINDGROUP_CACHE_LIMIT  = 16384;
const DYN_UNIFORM_SLOTS      = 2048;

const uniformCache    = new WeakMap();   // device → Map<payload, GPUBuffer>
const bindGroupCache  = new WeakMap();   // device → Map<ids, GPUBindGroup>
const bgBufsByKey     = new WeakMap();   // device → Map<ids, GPUBuffer[]>
const bgKeysByBuf     = new WeakMap();   // device → WeakMap<GPUBuffer, Set<string>>
const dynUniformCache = new WeakMap();   // device → { buf, align, slots, cursor, turnUsed, turnScheduled, passState }
const dynLayoutCache  = new WeakMap();   // device → Map<specKey, { bgl, pl }>

function perDevice(cache, device) {
    let m = cache.get(device);
    if (!m) { m = new Map(); cache.set(device, m); }
    return m;
}

function perDeviceWeak(cache, device) {
    let m = cache.get(device);
    if (!m) { m = new WeakMap(); cache.set(device, m); }
    return m;
}

function lruGet(map, key) {
    if (!map.has(key)) return undefined;
    const v = map.get(key);
    map.delete(key);            // reinsert as the most recent entry
    map.set(key, v);
    return v;
}

function lruSet(map, key, value, limit, onEvict = null) {
    map.set(key, value);
    while (map.size > limit) {
        const oldKey = map.keys().next().value;
        const oldVal = map.get(oldKey);
        map.delete(oldKey);
        onEvict?.(oldKey, oldVal);
    }
    return value;
}

function unlinkBindGroupKey(device, key) {
    const bufsMap = perDevice(bgBufsByKey, device);
    const bufs = bufsMap.get(key);
    if (!bufs) return;
    bufsMap.delete(key);
    const rev = perDeviceWeak(bgKeysByBuf, device);
    for (const b of bufs) {
        const set = rev.get(b);
        if (set) {
            set.delete(key);
            if (set.size === 0) rev.delete(b);
        }
    }
}

function recordBindGroupKey(device, key, buffers) {
    perDevice(bgBufsByKey, device).set(key, buffers);
    const rev = perDeviceWeak(bgKeysByBuf, device);
    for (const b of buffers) {
        let set = rev.get(b);
        if (!set) { set = new Set(); rev.set(b, set); }
        set.add(key);
    }
}

// Purge any cached bind groups referencing `buf`, then destroy `buf` once the
// current synchronous encode/submit turn and in-flight GPU work have finished.
//
// INVARIANT: Every encode-to-submit path in this codebase (Runner.#pass,
// Runner.#cut, forwardIds, mtpChain) is synchronous — there is never an `await`
// between recording dispatches on a command encoder and calling
// `device.queue.submit()`. Because of that, queuing a microtask defers the
// `onSubmittedWorkDone()` registration until *after* the current encoder has
// been submitted, ensuring `buf` stays alive for any dispatch already recorded
// on that encoder. If a future caller introduces an `await` between recording
// and `submit()`, retirement must instead be deferred until after that submit.
function retireBuffer(device, buf) {
    if (!buf || typeof buf.destroy !== 'function') return;
    const rev = perDeviceWeak(bgKeysByBuf, device);
    const keys = rev.get(buf);
    if (keys) {
        const bgCache = perDevice(bindGroupCache, device);
        for (const key of [...keys]) {
            bgCache.delete(key);
            unlinkBindGroupKey(device, key);
        }
    }
    const finish = () => {
        const done = device.queue?.onSubmittedWorkDone?.();
        if (done && typeof done.then === 'function') done.then(() => buf.destroy(), () => buf.destroy());
        else buf.destroy();
    };
    if (typeof queueMicrotask === 'function') queueMicrotask(finish);
    else finish();
}

// Counters, for the bench harness. `bindGroupsBuilt` counts cache misses: with
// all-static uniforms it stops rising after the first token. `dispatches`
// counts recorded dispatches, a measure of launch overhead.
let bindGroupsBuilt = 0;
let dispatches = 0;
export const counters = () => ({ bindGroupsBuilt, dispatches });
export const resetCounters = () => { bindGroupsBuilt = 0; dispatches = 0; };

// Stable ids for GPU objects, so a bind group can be keyed by identity.
let nextObjId = 1;
const objIds = new WeakMap();
function idOf(o) {
    let i = objIds.get(o);
    if (i === undefined) { i = nextObjId++; objIds.set(o, i); }
    return i;
}

export function uniform(device, data) {
    const cache = perDevice(uniformCache, device);
    const key = data.join(',');
    const hit = lruGet(cache, key);
    if (hit) return hit;

    const view = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    const size = Math.max(16, Math.ceil(view.byteLength / 16) * 16);
    const buf = device.createBuffer({ size, usage: UNIFORM | COPY_DST });
    device.queue.writeBuffer(buf, 0, view);
    return lruSet(cache, key, buf, UNIFORM_CACHE_LIMIT, (_, oldBuf) => retireBuffer(device, oldBuf));
}

// Per-device ring of 256-byte-aligned uniform slots for step-varying ops
// (T_past, T_act, b0). Bind groups bind this single ring buffer with a dynamic
// offset so bind-group identities remain static across decode steps.
//
// `turnUsed` counts unique slots allocated within the current synchronous
// encode-to-submit turn (reset via microtask after submit). If a large prefill
// needs more unique dynamic payloads in one turn than `ring.slots`, the ring
// doubles into a fresh buffer and retires the old one safely so earlier
// dispatches in the same unsubmitted encoder are never overwritten.
export function dynUniform(device, pass, data) {
    let ring = dynUniformCache.get(device);
    if (!ring) {
        const align = Math.max(256, device.limits?.minUniformBufferOffsetAlignment ?? 256);
        ring = {
            buf: device.createBuffer({ size: DYN_UNIFORM_SLOTS * align, usage: UNIFORM | COPY_DST }),
            align,
            slots: DYN_UNIFORM_SLOTS,
            cursor: 0,
            turnUsed: 0,
            turnScheduled: false,
            passState: new WeakMap(),
        };
        dynUniformCache.set(device, ring);
    }
    const view = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    const size = Math.max(16, Math.ceil(view.byteLength / 16) * 16);
    const key = data.join(',');

    let state = pass && typeof pass === 'object' ? ring.passState.get(pass) : null;
    if (state && state.buf !== ring.buf) state = null;
    if (pass && typeof pass === 'object' && !state) {
        state = { buf: ring.buf, slots: new Map() };
        ring.passState.set(pass, state);
    }

    let offset = state?.slots.get(key);
    if (offset === undefined) {
        if (ring.turnUsed >= ring.slots) {
            const nextSlots = ring.slots * 2;
            const nextBytes = nextSlots * ring.align;
            const maxBuf = device.limits?.maxBufferSize ?? (256 * 1024 * 1024);
            if (nextBytes > maxBuf) {
                throw new RangeError(
                    `dynUniform: ${ring.turnUsed + 1} dynamic uniform slots in one submit exceeds `
                    + `maxBufferSize (${maxBuf} bytes)`);
            }
            const oldBuf = ring.buf;
            ring.buf = device.createBuffer({ size: nextBytes, usage: UNIFORM | COPY_DST });
            ring.slots = nextSlots;
            ring.cursor = 0;
            ring.turnUsed = 0;
            if (pass && typeof pass === 'object') {
                state = { buf: ring.buf, slots: new Map() };
                ring.passState.set(pass, state);
            }
            retireBuffer(device, oldBuf);
        }
        if (!ring.turnScheduled) {
            ring.turnScheduled = true;
            const resetTurn = () => { ring.turnUsed = 0; ring.turnScheduled = false; };
            if (typeof queueMicrotask === 'function') queueMicrotask(resetTurn);
            else resetTurn();
        }
        offset = ring.cursor * ring.align;
        ring.cursor = (ring.cursor + 1) % ring.slots;
        ring.turnUsed++;
        device.queue.writeBuffer(ring.buf, offset, view);
        state?.slots.set(key, offset);
    }
    return { buf: ring.buf, offset, size };
}

// Cache occupancy, for checking the hit rate.
export function cacheStats(device) {
    return {
        uniforms:        perDevice(uniformCache, device).size,
        bindGroups:      perDevice(bindGroupCache, device).size,
        uniformLimit:    UNIFORM_CACHE_LIMIT,
        bindGroupLimit:  BINDGROUP_CACHE_LIMIT,
    };
}

// A mappable destination for readbacks, allocated once and reused. A per-token
// caller records the copy on its own encoder and maps this after its one
// submit, which avoids readF32()'s extra command buffer.
export function makeReadback(device, byteLength) {
    return device.createBuffer({
        size: Math.max(byteLength, 16),
        usage: COPY_DST | MAP_READ,
    });
}

// Submits its own encoder. For one-off reads, not inside a forward pass.
export async function readF32(device, src, byteLength) {
    if (byteLength === 0) return new Float32Array(0);
    const dst = device.createBuffer({ size: byteLength, usage: COPY_DST | MAP_READ });
    try {
        const enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(src, 0, dst, 0, byteLength);
        device.queue.submit([enc.finish()]);
        await dst.mapAsync(GPUMapMode.READ, 0, byteLength);
        try {
            return new Float32Array(dst.getMappedRange(0, byteLength).slice(0));
        } finally {
            dst.unmap();
        }
    } finally {
        dst.destroy();
    }
}

// device → Map<wgsl source, pipeline>. Keyed by source, so kernels with
// identical code share a pipeline and each source compiles once.
const pipelineCache = new WeakMap();

export function getPipeline(device, code, entry = 'main') {
    let perDevice = pipelineCache.get(device);
    if (!perDevice) { perDevice = new Map(); pipelineCache.set(device, perDevice); }

    const key = `${entry}\0${code}`;
    let pipe = perDevice.get(key);
    if (pipe) return pipe;

    const module = device.createShaderModule({ code });
    pipe = device.createComputePipeline({
        layout: 'auto',
        compute: { module, entryPoint: entry },
    });
    perDevice.set(key, pipe);
    return pipe;
}

// Pipeline with an explicit bind-group layout where `u*` has
// `hasDynamicOffset: true`.
function getPipelineDyn(device, code, layoutSpec, entry = 'main') {
    const specKey = layoutSpec.join(',');
    const pipeKey = `${entry}\0${code}\0dyn:${specKey}`;
    const pCache = perDevice(pipelineCache, device);
    let pipe = pCache.get(pipeKey);
    if (pipe) return pipe;

    const lCache = perDevice(dynLayoutCache, device);
    let lay = lCache.get(specKey);
    if (!lay) {
        const bgl = device.createBindGroupLayout({
            entries: layoutSpec.map((kind, binding) => ({
                binding,
                visibility: COMPUTE_STAGE,
                buffer: kind === 'u*'
                    ? { type: 'uniform', hasDynamicOffset: true }
                    : { type: kind === 'rw' ? 'storage' : 'read-only-storage' },
            })),
        });
        const pl = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
        lay = { bgl, pl };
        lCache.set(specKey, lay);
    }

    const module = device.createShaderModule({ code });
    pipe = device.createComputePipeline({
        layout: lay.pl,
        compute: { module, entryPoint: entry },
    });
    pCache.set(pipeKey, pipe);
    return pipe;
}

// Buffers are bound at @binding(0), @binding(1), ... in array order. Cached
// on (pipeline, buffer identities) in the bind group LRU.
export function bind(device, pipeline, buffers) {
    const cache = perDevice(bindGroupCache, device);
    const key = `${idOf(pipeline)}:${buffers.map(idOf).join(',')}`;
    const hit = lruGet(cache, key);
    if (hit) return hit;

    bindGroupsBuilt++;
    const bg = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: buffers.map((b, i) => ({ binding: i, resource: { buffer: b } })),
    });
    recordBindGroupKey(device, key, buffers);
    return lruSet(cache, key, bg, BINDGROUP_CACHE_LIMIT, (oldKey) => unlinkBindGroupKey(device, oldKey));
}

function bindDyn(device, pipeline, buffers, dynIdx, dynSize) {
    const cache = perDevice(bindGroupCache, device);
    const key = `${idOf(pipeline)}:${buffers.map(idOf).join(',')}:d${dynIdx}:${dynSize}`;
    const hit = lruGet(cache, key);
    if (hit) return hit;

    bindGroupsBuilt++;
    const bg = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: buffers.map((b, i) => ({
            binding: i,
            resource: i === dynIdx ? { buffer: b, offset: 0, size: dynSize } : { buffer: b },
        })),
    });
    recordBindGroupKey(device, key, buffers);
    return lruSet(cache, key, bg, BINDGROUP_CACHE_LIMIT, (oldKey) => unlinkBindGroupKey(device, oldKey));
}

function dispatchDyn(device, pass, pipeline, buffers, dynIdx, u, x, y, z, name) {
    const bg = bindDyn(device, pipeline, buffers, dynIdx, u.size);
    dispatch(pass, pipeline, bg, x, y, z, name, [u.offset]);
}

// Record one dispatch on a pass the caller owns and keeps open. Beginning a
// pass has a cost, so a whole forward pass shares one.
//
// The spec guarantees that dispatches in one compute pass execute in order and
// that each sees the writes of the one before.
//
// `name` labels this dispatch in a profile (model/gpuprof.js). It is used only
// when `pass.prof` is set.
export function dispatch(pass, pipeline, bindings, x, y = 1, z = 1, name, dynOffsets = null) {
    dispatches++;
    pass.prof?.mark(name);
    pass.setPipeline(pipeline);
    if (dynOffsets) pass.setBindGroup(0, bindings, dynOffsets);
    else pass.setBindGroup(0, bindings);
    pass.dispatchWorkgroups(x, y, z);
}

// Open one compute pass, pass it to `record`, and always end it.
//
// `prof`, from model/gpuprof.js, substitutes a pass with timestamp writes, or
// at kernel level an object that opens one timed pass per dispatch.
export function withPass(encoder, record, label, prof = null) {
    const pass = prof ? prof.pass(encoder, label)
        : encoder.beginComputePass(label ? { label } : undefined);
    try {
        return record(pass);
    } finally {
        pass.end();
    }
}

// --- 3. Kernels ---
//
// Each entry documents its binding order and dispatch shape. The wrapper in
// section 4 must match both.

export const KERNEL = {};

// RMSNorm's eps is a `const` in the WGSL source, not a uniform, so the
// compiler can fold it. Each distinct value compiles one variant, cached by
// source in getPipeline().
//
// Source strings are memoized by key, since wrappers request them on every
// dispatch.
const srcMemo = new Map();
const memoSrc = (key, build) => {
    let src = srcMemo.get(key);
    if (src === undefined) { src = build(); srcMemo.set(key, src); }
    return src;
};

// An integral Number prints as `100000`, which WGSL reads as an abstract-int
// literal. It would convert to f32, but `100000.0` is written to make the type
// explicit.
const f32lit = (v) => (Number.isInteger(v) ? v.toFixed(1) : String(v));

// Weight storage is f16, q8 or f32. Everything else, including every
// accumulator, is f32. Each kernel that reads f16 or f32 weights is one source
// template with the binding's element type substituted. `enable f16` must come
// before every declaration, so it starts the template. Reads are always
// wrapped in `f32(...)`, which is a no-op in the f32 build.
const wEnable = (f16) => (f16 ? 'enable f16;\n' : '');
const wType   = (f16) => (f16 ? 'f16' : 'f32');

// --- matmul ---
// Y[M,N] = X[M,K] @ W[N,K]^T. Weights are stored [out, in] = [N, K], so row
// `col` of W holds every weight for output neuron `col`.
//
// Two builds for two shapes:
//
//   decode   M = 1      a matrix-vector product. Reading W dominates.
//   prefill  M = T_MAX  a full GEMM. Every row uses the same W, so W is
//                       staged once per tile and reused.

// --- decode (GEMV) ---
//
// LANES threads cooperate on one output column, and COLS columns share a
// workgroup. Each lane loads a vec4 at a time, so adjacent lanes read adjacent
// addresses of W. LANES = 32 matches the subgroup width on most hardware,
// which keeps the workgroup-memory reduction cheap.
//
// Every thread reaches every barrier. Threads outside the matrix contribute 0
// and do not return early, because a barrier that only some invocations reach
// is undefined behaviour.
//
// Accumulation is f32 even with f16 weights: `vec4<f32>(w)` widens before the
// dot product. kernels.test.js holds the f16 build to the f32 tolerance, which
// catches an f16 accumulator.
const GEMV_LANES = 32;
const GEMV_COLS  = 8;
const GEMV_WG    = GEMV_LANES * GEMV_COLS;

// vec4 needs K % 4 == 0. The scalar build handles any other K (the unit tests
// use K = 7 and K = 2053).
export const matmulGemvSrc = (f16 = false, vec4 = false) =>
    memoSrc(`matmul_gemv:${f16}:${vec4}`, () => /* wgsl */ `${wEnable(f16)}
struct U { M: u32, K: u32, N: u32, _p: u32 }
${vec4 ? `
@group(0) @binding(0) var<storage, read>       X: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       W: array<vec4<${wType(f16)}>>;
` : `
@group(0) @binding(0) var<storage, read>       X: array<f32>;
@group(0) @binding(1) var<storage, read>       W: array<${wType(f16)}>;
`}
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform>             u: U;

var<workgroup> red: array<f32, ${GEMV_WG}u>;

@compute @workgroup_size(${GEMV_WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid  = lid.x;
    let lane = tid % ${GEMV_LANES}u;          // lane within this column
    let col  = wg.x * ${GEMV_COLS}u + tid / ${GEMV_LANES}u;
    let row  = wg.y;
    let live = col < u.N && row < u.M;

    // Out-of-range threads run the reduction and reach every barrier. They
    // contribute 0 and do not store. A barrier that only some invocations in a
    // workgroup reach is undefined behaviour.
    var acc = 0.0;
    if (live) {
${vec4 ? `
        let K4 = u.K / 4u;
        let xBase = row * K4;
        let wBase = col * K4;
        for (var i = lane; i < K4; i += ${GEMV_LANES}u) {
            acc += dot(X[xBase + i], vec4<f32>(W[wBase + i]));
        }
` : `
        let xBase = row * u.K;
        let wBase = col * u.K;
        for (var i = lane; i < u.K; i += ${GEMV_LANES}u) {
            acc += X[xBase + i] * f32(W[wBase + i]);
        }
`}
    }

    // Reduce within each column's own LANES-wide segment. s < LANES and the
    // segment is LANES-aligned, so tid + s stays inside the column and the
    // columns in this workgroup reduce independently.
    red[tid] = acc;
    workgroupBarrier();
    for (var s = ${GEMV_LANES}u / 2u; s > 0u; s >>= 1u) {
        if (lane < s) { red[tid] += red[tid + s]; }
        workgroupBarrier();
    }

    if (lane == 0u && live) { Y[row * u.N + col] = red[tid]; }
}
`);

// --- decode, q8 ---
//
// The lane layout follows the quantization group: `group` weights are
// `group/4` u32 words, so that many lanes cover one group and all read the
// same scale. The words the lanes read are consecutive, so the weight load is
// coalesced.
//
// Accumulation is f32. The scale multiplies each group's dot product, not
// each weight.
export const matmulGemvQ8Src = (group) =>
    memoSrc(`matmul_gemv_q8:${group}`, () => {
        const LANES = group / 4;                       // u32 words in one group
        const COLS  = Math.max(1, Math.floor(256 / LANES));
        const WG    = LANES * COLS;
        return /* wgsl */ `
struct U { M: u32, K: u32, N: u32, _p: u32 }
@group(0) @binding(0) var<storage, read>       X: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       W: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform>             u: U;
@group(0) @binding(4) var<storage, read>       S: array<f32>;

var<workgroup> red: array<f32, ${WG}u>;

@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid  = lid.x;
    let lane = tid % ${LANES}u;
    let col  = wg.x * ${COLS}u + tid / ${LANES}u;
    let row  = wg.y;
    let live = col < u.N && row < u.M;

    let K4     = u.K / 4u;                             // u32 words per row
    let nGroup = (u.K + ${group}u - 1u) / ${group}u;   // scales per row

    var acc = 0.0;
    if (live) {
        let xBase = row * K4;
        let wBase = col * K4;
        let sBase = col * nGroup;
        for (var g = 0u; g < nGroup; g++) {
            let idx = g * ${LANES}u + lane;
            // The last group is partial when K is not a multiple of the group.
            if (idx < K4) {
                let q = vec4<f32>(unpack4xI8(W[wBase + idx]));
                acc += S[sBase + g] * dot(X[xBase + idx], q);
            }
        }
    }

    red[tid] = acc;
    workgroupBarrier();
    for (var s = ${LANES}u / 2u; s > 0u; s >>= 1u) {
        if (lane < s) { red[tid] += red[tid + s]; }
        workgroupBarrier();
    }

    if (lane == 0u && live) { Y[row * u.N + col] = red[tid]; }
}
`;
    });

// --- a few rows (batched GEMV) ---
//
// For 2 <= M <= GEMV_ROWS_MAX: a speculative verify job, a batch of several
// chats' jobs, or a short prefill tail. The GEMV above with R rows per
// workgroup: each weight is read once and used for every row. Each row's
// arithmetic is the GEMV's (the same lane split, the same accumulation
// expression, the same reduction tree), so every row is bit-identical to a
// one-row call. That is what makes a verified token the token plain decoding
// would have produced, and a batched chat's token the one it gets alone.
//
// The reduction runs RED_ROWS rows at a time through one shared buffer, so
// the workgroup memory stays within WebGPU's default 16 KiB at any R. Up to
// RED_ROWS rows R is M. Past it R is M rounded up to a multiple of RED_ROWS,
// so few variants are compiled, and rows from M on are not stored. Past
// RED_ROWS q8 weights use matmulRowsQ8Src below, which is faster there.
export const GEMV_ROWS_MAX = 32;
const RED_ROWS = 8;
export const gemvRows = (M) => (M <= RED_ROWS ? M : Math.ceil(M / RED_ROWS) * RED_ROWS);

export const matmulGemvRowsSrc = (f16, vec4, R) =>
    memoSrc(`matmul_gemv_rows:${f16}:${vec4}:${R}`, () => /* wgsl */ `${wEnable(f16)}
struct U { M: u32, K: u32, N: u32, _p: u32 }
${vec4 ? `
@group(0) @binding(0) var<storage, read>       X: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       W: array<vec4<${wType(f16)}>>;
` : `
@group(0) @binding(0) var<storage, read>       X: array<f32>;
@group(0) @binding(1) var<storage, read>       W: array<${wType(f16)}>;
`}
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform>             u: U;

const R = ${R}u;
const RED = ${Math.min(R, 8)}u;
var<workgroup> red: array<f32, ${GEMV_WG * Math.min(R, 8)}u>;

@compute @workgroup_size(${GEMV_WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid  = lid.x;
    let lane = tid % ${GEMV_LANES}u;
    let col  = wg.x * ${GEMV_COLS}u + tid / ${GEMV_LANES}u;
    let liveCol = col < u.N;

    var acc: array<f32, ${R}>;
    for (var r = 0u; r < R; r++) { acc[r] = 0.0; }
    if (liveCol) {
${vec4 ? `
        let K4 = u.K / 4u;
        let wBase = col * K4;
        for (var i = lane; i < K4; i += ${GEMV_LANES}u) {
            let w = vec4<f32>(W[wBase + i]);
            for (var r = 0u; r < R; r++) {
                if (r < u.M) { acc[r] += dot(X[r * K4 + i], w); }
            }
        }
` : `
        let wBase = col * u.K;
        for (var i = lane; i < u.K; i += ${GEMV_LANES}u) {
            let w = f32(W[wBase + i]);
            for (var r = 0u; r < R; r++) {
                if (r < u.M) { acc[r] += X[r * u.K + i] * w; }
            }
        }
`}
    }

    for (var r0 = 0u; r0 < R; r0 += RED) {
        for (var r = 0u; r < RED; r++) { red[r * ${GEMV_WG}u + tid] = acc[r0 + r]; }
        workgroupBarrier();
        for (var s = ${GEMV_LANES}u / 2u; s > 0u; s >>= 1u) {
            if (lane < s) {
                for (var r = 0u; r < RED; r++) {
                    red[r * ${GEMV_WG}u + tid] += red[r * ${GEMV_WG}u + tid + s];
                }
            }
            workgroupBarrier();
        }
        if (lane == 0u && liveCol) {
            for (var r = 0u; r < RED; r++) {
                if (r0 + r < u.M) { Y[(r0 + r) * u.N + col] = red[r * ${GEMV_WG}u + tid]; }
            }
        }
        workgroupBarrier();
    }
}
`);

// The q8 GEMV with R rows per workgroup, on the same terms as above. The
// rows' accumulators are named values, unrolled at build time: a private
// array indexed by a loop counter lives in local memory on NVIDIA (Dawn/
// Vulkan), which made 5 to 8 rows cost twice what 1 to 3 do on the LM head.
// Each row's expression and the reduction order are unchanged.
export const gemvRowsQ8Cols = (R) => (R >= 4 ? 2 : 1);
export const matmulGemvRowsQ8Src = (group, R) =>
    memoSrc(`matmul_gemv_rows_q8:${group}:${R}`, () => {
        const LANES = group / 4;
        const COLS  = Math.max(1, Math.floor(256 / LANES));
        const WG    = LANES * COLS;
        const RED   = Math.min(R, 8);
        // C output columns per thread share each load of X (5+ rows were
        // bound by those loads, not by the weights).
        const C = gemvRowsQ8Cols(R);
        const rs = [...Array(R).keys()], cs = [...Array(C).keys()];
        const each = (xs, f) => xs.map(f).join('\n');
        return /* wgsl */ `
struct U { M: u32, K: u32, N: u32, _p: u32 }
@group(0) @binding(0) var<storage, read>       X: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       W: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform>             u: U;
@group(0) @binding(4) var<storage, read>       S: array<f32>;

var<workgroup> red: array<f32, ${WG * RED}u>;

@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid  = lid.x;
    let lane = tid % ${LANES}u;
    let colB = (wg.x * ${COLS}u + tid / ${LANES}u) * ${C}u;

    let K4     = u.K / 4u;
    let nGroup = (u.K + ${group}u - 1u) / ${group}u;

${each(cs, (c) => `    let col${c} = colB + ${c}u;
    let live${c} = col${c} < u.N;
    let wBase${c} = min(col${c}, u.N - 1u) * K4;
    let sBase${c} = min(col${c}, u.N - 1u) * nGroup;
${each(rs, (r) => `    var acc${c}_${r} = 0.0;`)}`)}
    if (live0) {
        for (var g = 0u; g < nGroup; g++) {
            let idx = g * ${LANES}u + lane;
            if (idx < K4) {
${each(cs, (c) => `                let q${c}  = vec4<f32>(unpack4xI8(W[wBase${c} + idx]));
                let sc${c} = S[sBase${c} + g];`)}
${each(rs, (r) => `                if (${r}u < u.M) {
                    let x = X[${r}u * K4 + idx];
${each(cs, (c) => `                    acc${c}_${r} += sc${c} * dot(x, q${c});`)}
                }`)}
            }
        }
    }
${each(cs, (c) => each([...Array(R / RED).keys()], (b) => `
${each([...Array(RED).keys()], (r) => `    red[${r * WG}u + tid] = acc${c}_${b * RED + r};`)}
    workgroupBarrier();
    for (var s = ${LANES}u / 2u; s > 0u; s >>= 1u) {
        if (lane < s) {
${each([...Array(RED).keys()], (r) => `            red[${r * WG}u + tid] += red[${r * WG}u + tid + s];`)}
        }
        workgroupBarrier();
    }
    if (lane == 0u && live${c}) {
${each([...Array(RED).keys()], (r) => `        if (${b * RED + r}u < u.M) { Y[${b * RED + r}u * u.N + col${c}] = red[${r * WG}u + tid]; }`)}
    }
    workgroupBarrier();`))}
}
`;
    });

// --- many rows, q8 (batched decode) ---
//
// The q8 GEMV for 9 to GEMV_ROWS_MAX rows, each row bit-identical to a
// one-row call. matmulGemvRowsQ8Src has every thread read its rows of X from
// memory for every weight word, which past ~8 rows costs more than reading
// the weights. Here the workgroup stages ROWS_KCW words of every row of X in
// workgroup memory at a time, and threads read them from there. On a 1070 Ti
// at Qwen3.8-27B's gate shape, 16 rows then take what 8 do and 32 rows twice
// that, against 5x for the plain rows kernel.
//
// Per (row, column) the arithmetic is the GEMV's: lane `l` of LANES takes
// words g * LANES + l for g in increasing order, accumulates
// `acc += scale * dot(x, q)`, and the lanes are summed by the same tree, 8
// rows at a time. Only where X is read from changes.
//
// R is a multiple of 8 (gemvRows). Rows from M on are computed on whatever X
// holds there and not stored.
const ROWS_WORDS = 16;                       // words of X staged per row
const rowsKcw = (group) => Math.max(group / 4, ROWS_WORDS);
// Whether the staged X and the reduction fit WebGPU's default 16 KiB of
// workgroup memory. If not, matmulNobias uses matmulGemvRowsQ8Src.
export const rowsQ8Fits = (group, R) => R * rowsKcw(group) * 16 + 256 * 8 * 4 <= 16384;

export const matmulRowsQ8Src = (group, R) =>
    memoSrc(`matmul_rows_q8:${group}:${R}`, () => {
        const LANES = group / 4;
        const COLS  = Math.floor(256 / LANES);
        const WG    = LANES * COLS;
        const KCW   = rowsKcw(group);
        // Named accumulators, as matmulGemvRowsQ8Src (a run-time indexed
        // private array cost 5x here on NVIDIA).
        const rs = [...Array(R).keys()];
        const each = (xs, f) => xs.map(f).join('\n');
        return /* wgsl */ `
struct U { M: u32, K: u32, N: u32, _p: u32 }
@group(0) @binding(0) var<storage, read>       X: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       W: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform>             u: U;
@group(0) @binding(4) var<storage, read>       S: array<f32>;

const R = ${R}u;
var<workgroup> red: array<f32, ${WG * 8}u>;
var<workgroup> xs: array<vec4<f32>, ${R * KCW}u>;

@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid  = lid.x;
    let lane = tid % ${LANES}u;
    let col  = wg.x * ${COLS}u + tid / ${LANES}u;
    let liveCol = col < u.N;

    let K4     = u.K / 4u;
    let nGroup = (u.K + ${group}u - 1u) / ${group}u;
    let wBase  = col * K4;
    let sBase  = col * nGroup;

${each(rs, (r) => `    var acc${r} = 0.0;`)}

    for (var k0 = 0u; k0 < K4; k0 += ${KCW}u) {
        for (var i = tid; i < ${R * KCW}u; i += ${WG}u) {
            let r = i / ${KCW}u;
            let w = k0 + i % ${KCW}u;
            var xv = vec4<f32>(0.0);
            if (r < u.M && w < K4) { xv = X[r * K4 + w]; }
            xs[i] = xv;
        }
        workgroupBarrier();
        if (liveCol) {
            for (var j = 0u; j < ${KCW / LANES}u; j++) {
                let idx = k0 + j * ${LANES}u + lane;
                if (idx < K4) {
                    let q  = vec4<f32>(unpack4xI8(W[wBase + idx]));
                    let sc = S[sBase + idx / ${LANES}u];
${each(rs, (r) => `                    acc${r} += sc * dot(xs[${r * KCW}u + j * ${LANES}u + lane], q);`)}
                }
            }
        }
        workgroupBarrier();
    }

${each([...Array(R / 8).keys()], (c) => `
${each([...Array(8).keys()], (r) => `    red[${r * WG}u + tid] = acc${c * 8 + r};`)}
    workgroupBarrier();
    for (var s = ${LANES}u / 2u; s > 0u; s >>= 1u) {
        if (lane < s) {
${each([...Array(8).keys()], (r) => `            red[${r * WG}u + tid] += red[${r * WG}u + tid + s];`)}
        }
        workgroupBarrier();
    }
    if (lane == 0u && liveCol) {
${each([...Array(8).keys()], (r) => `        if (${c * 8 + r}u < u.M) { Y[${c * 8 + r}u * u.N + col] = red[${r * WG}u + tid]; }`)}
    }
    workgroupBarrier();`)}
}
`;
    });

// --- prefill, q8 ---
// 64x64 output tile per 16x16 workgroup (4x4 register blocking per thread),
// BK = 16. Each of the 256 threads loads and unpacks one u32 word (4 int8
// weights) per K-tile via unpack4xI8 and writes all 4 dequantized floats into
// padded Ws (stride 66 -> 0 bank conflicts on both write and inner-loop read).
// bindings: X, W, Y, u{M,K,N}, S   dispatch: ceil(N/64), ceil(M/64)
const TILE_M = 64;
const TILE_N = 64;
const TILE_K = 16;

export const matmulTiledQ8Src = (group) =>
    memoSrc(`matmul_tiled_q8:${group}`, () => /* wgsl */ `
struct U { M: u32, K: u32, N: u32, _p: u32 }
@group(0) @binding(0) var<storage, read>       X: array<f32>;
@group(0) @binding(1) var<storage, read>       W: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform>             u: U;
@group(0) @binding(4) var<storage, read>       S: array<f32>;

var<workgroup> Xs: array<f32, ${TILE_M * (TILE_K + 1)}u>;
var<workgroup> Ws: array<f32, ${TILE_K * (TILE_N + 2)}u>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let lx = lid.x;
    let ly = lid.y;
    let rowBase = wg.y * ${TILE_M}u;
    let colBase = wg.x * ${TILE_N}u;
    let K4 = u.K / 4u;
    let nGroup = (u.K + ${group}u - 1u) / ${group}u;

    let tid = ly * 16u + lx;
    let wnLocal = tid / 4u;
    let kw = tid % 4u;
    let gn = colBase + wnLocal;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    let tiles = (u.K + ${TILE_K - 1}u) / ${TILE_K}u;

    for (var t = 0u; t < tiles; t++) {
        let k = t * ${TILE_K}u + lx;
        for (var r = 0u; r < 4u; r++) {
            let mr = ly * 4u + r;
            let gm = rowBase + mr;
            var xv = 0.0;
            if (gm < u.M && k < u.K) { xv = X[gm * u.K + k]; }
            Xs[mr * ${TILE_K + 1}u + lx] = xv;
        }

        let k4 = t * 4u + kw;
        var qv = vec4<f32>(0.0);
        if (gn < u.N && k4 < K4) {
            let q4 = unpack4xI8(W[gn * K4 + k4]);
            let sc = S[gn * nGroup + (k4 * 4u) / ${group}u];
            qv = vec4<f32>(q4) * sc;
        }
        let kb = kw * 4u;
        Ws[(kb + 0u) * ${TILE_N + 2}u + wnLocal] = qv.x;
        Ws[(kb + 1u) * ${TILE_N + 2}u + wnLocal] = qv.y;
        Ws[(kb + 2u) * ${TILE_N + 2}u + wnLocal] = qv.z;
        Ws[(kb + 3u) * ${TILE_N + 2}u + wnLocal] = qv.w;

        workgroupBarrier();
        for (var j = 0u; j < ${TILE_K}u; j++) {
            let wRow = j * ${TILE_N + 2}u + lx;
            let bv = vec4<f32>(Ws[wRow], Ws[wRow + 16u], Ws[wRow + 32u], Ws[wRow + 48u]);
            acc0 += Xs[(ly * 4u + 0u) * ${TILE_K + 1}u + j] * bv;
            acc1 += Xs[(ly * 4u + 1u) * ${TILE_K + 1}u + j] * bv;
            acc2 += Xs[(ly * 4u + 2u) * ${TILE_K + 1}u + j] * bv;
            acc3 += Xs[(ly * 4u + 3u) * ${TILE_K + 1}u + j] * bv;
        }
        workgroupBarrier();
    }

    let c0 = colBase + lx;
    let c1 = c0 + 16u;
    let c2 = c0 + 32u;
    let c3 = c0 + 48u;
    let gm0 = rowBase + ly * 4u;
    if (gm0 < u.M) {
        if (c0 < u.N) { Y[gm0 * u.N + c0] = acc0.x; }
        if (c1 < u.N) { Y[gm0 * u.N + c1] = acc0.y; }
        if (c2 < u.N) { Y[gm0 * u.N + c2] = acc0.z; }
        if (c3 < u.N) { Y[gm0 * u.N + c3] = acc0.w; }
    }
    let gm1 = gm0 + 1u;
    if (gm1 < u.M) {
        if (c0 < u.N) { Y[gm1 * u.N + c0] = acc1.x; }
        if (c1 < u.N) { Y[gm1 * u.N + c1] = acc1.y; }
        if (c2 < u.N) { Y[gm1 * u.N + c2] = acc1.z; }
        if (c3 < u.N) { Y[gm1 * u.N + c3] = acc1.w; }
    }
    let gm2 = gm0 + 2u;
    if (gm2 < u.M) {
        if (c0 < u.N) { Y[gm2 * u.N + c0] = acc2.x; }
        if (c1 < u.N) { Y[gm2 * u.N + c1] = acc2.y; }
        if (c2 < u.N) { Y[gm2 * u.N + c2] = acc2.z; }
        if (c3 < u.N) { Y[gm2 * u.N + c3] = acc2.w; }
    }
    let gm3 = gm0 + 3u;
    if (gm3 < u.M) {
        if (c0 < u.N) { Y[gm3 * u.N + c0] = acc3.x; }
        if (c1 < u.N) { Y[gm3 * u.N + c1] = acc3.y; }
        if (c2 < u.N) { Y[gm3 * u.N + c2] = acc3.z; }
        if (c3 < u.N) { Y[gm3 * u.N + c3] = acc3.w; }
    }
}
`);

// --- prefill: register-blocked 64x64 tiles staged through workgroup memory ---
//
// A 64x64 tile of Y per 16x16 workgroup (4x4 register blocking per thread),
// BK = 16. Xs[64][17] and Ws[16][65] are padded to avoid shared-memory bank
// conflicts on both staging writes and inner-loop reads.
// bindings: X, W, Y, u{M,K,N}   dispatch: ceil(N/64), ceil(M/64)
export const matmulTiledSrc = (f16 = false) =>
    memoSrc(`matmul_tiled:${f16}`, () => /* wgsl */ `${wEnable(f16)}
struct U { M: u32, K: u32, N: u32, _p: u32 }
@group(0) @binding(0) var<storage, read>       X: array<f32>;
@group(0) @binding(1) var<storage, read>       W: array<${wType(f16)}>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform>             u: U;

var<workgroup> Xs: array<f32, ${TILE_M * (TILE_K + 1)}u>;
var<workgroup> Ws: array<f32, ${TILE_K * (TILE_N + 1)}u>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let lx = lid.x;
    let ly = lid.y;
    let rowBase = wg.y * ${TILE_M}u;
    let colBase = wg.x * ${TILE_N}u;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    let tiles = (u.K + ${TILE_K - 1}u) / ${TILE_K}u;

    for (var t = 0u; t < tiles; t++) {
        let k = t * ${TILE_K}u + lx;

        for (var r = 0u; r < 4u; r++) {
            let mr = ly * 4u + r;
            let gm = rowBase + mr;
            var xv = 0.0;
            if (gm < u.M && k < u.K) { xv = X[gm * u.K + k]; }
            Xs[mr * ${TILE_K + 1}u + lx] = xv;
        }

        for (var r = 0u; r < 4u; r++) {
            let nr = ly * 4u + r;
            let gn = colBase + nr;
            var wv = 0.0;
            if (gn < u.N && k < u.K) { wv = f32(W[gn * u.K + k]); }
            Ws[lx * ${TILE_N + 1}u + nr] = wv;
        }

        workgroupBarrier();

        for (var j = 0u; j < ${TILE_K}u; j++) {
            let wRow = j * ${TILE_N + 1}u + lx;
            let bv = vec4<f32>(Ws[wRow], Ws[wRow + 16u], Ws[wRow + 32u], Ws[wRow + 48u]);
            acc0 += Xs[(ly * 4u + 0u) * ${TILE_K + 1}u + j] * bv;
            acc1 += Xs[(ly * 4u + 1u) * ${TILE_K + 1}u + j] * bv;
            acc2 += Xs[(ly * 4u + 2u) * ${TILE_K + 1}u + j] * bv;
            acc3 += Xs[(ly * 4u + 3u) * ${TILE_K + 1}u + j] * bv;
        }
        workgroupBarrier();
    }

    let c0 = colBase + lx;
    let c1 = c0 + 16u;
    let c2 = c0 + 32u;
    let c3 = c0 + 48u;
    let gm0 = rowBase + ly * 4u;
    if (gm0 < u.M) {
        if (c0 < u.N) { Y[gm0 * u.N + c0] = acc0.x; }
        if (c1 < u.N) { Y[gm0 * u.N + c1] = acc0.y; }
        if (c2 < u.N) { Y[gm0 * u.N + c2] = acc0.z; }
        if (c3 < u.N) { Y[gm0 * u.N + c3] = acc0.w; }
    }
    let gm1 = gm0 + 1u;
    if (gm1 < u.M) {
        if (c0 < u.N) { Y[gm1 * u.N + c0] = acc1.x; }
        if (c1 < u.N) { Y[gm1 * u.N + c1] = acc1.y; }
        if (c2 < u.N) { Y[gm1 * u.N + c2] = acc1.z; }
        if (c3 < u.N) { Y[gm1 * u.N + c3] = acc1.w; }
    }
    let gm2 = gm0 + 2u;
    if (gm2 < u.M) {
        if (c0 < u.N) { Y[gm2 * u.N + c0] = acc2.x; }
        if (c1 < u.N) { Y[gm2 * u.N + c1] = acc2.y; }
        if (c2 < u.N) { Y[gm2 * u.N + c2] = acc2.z; }
        if (c3 < u.N) { Y[gm2 * u.N + c3] = acc2.w; }
    }
    let gm3 = gm0 + 3u;
    if (gm3 < u.M) {
        if (c0 < u.N) { Y[gm3 * u.N + c0] = acc3.x; }
        if (c1 < u.N) { Y[gm3 * u.N + c1] = acc3.y; }
        if (c2 < u.N) { Y[gm3 * u.N + c2] = acc3.z; }
        if (c3 < u.N) { Y[gm3 * u.N + c3] = acc3.w; }
    }
}
`);

// --- gather_embed_nopos ---
// out[T,H] = wte[ids[t]]. No wpe: RoPE carries position.
// `ids` is an f32 buffer holding integral values (uploaded with uploadF32),
// and the kernel casts them to u32.
// bindings: ids, wte, out, u{T,H}   dispatch: ceil(H/64), T
export const gatherEmbedNoPosSrc = (f16 = false) =>
    memoSrc(`gather_embed_nopos:${f16}`, () => /* wgsl */ `${wEnable(f16)}
struct U { T: u32, H: u32, _p: u32}
@group(0) @binding(0) var<storage, read>       ids : array<f32>;
@group(0) @binding(1) var<storage, read>       wte : array<${wType(f16)}>;
@group(0) @binding(2) var<storage, read_write> out : array<f32>;
@group(0) @binding(3) var<uniform>             u   : U;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let h = gid.x;
    if (t >= u.T || h >= u.H) { return; }

   let v = u32(ids[t]);
   out[t * u.H + h] = f32(wte[v * u.H + h]);
}
`);
KERNEL.gather_embed_nopos = gatherEmbedNoPosSrc(false);

// The q8 build. wte is the largest single tensor, so it is quantized too.
//
// Unlike the matmuls, this has no alignment constraint: `flat` is the element
// index into the whole [vocab*H] int8 block, and the word and byte are derived
// from it for any H.
export const gatherEmbedNoPosQ8Src = (group) =>
    memoSrc(`gather_embed_nopos_q8:${group}`, () => /* wgsl */ `
struct U { T: u32, H: u32, _p: u32}
@group(0) @binding(0) var<storage, read>       ids : array<f32>;
@group(0) @binding(1) var<storage, read>       wte : array<u32>;
@group(0) @binding(2) var<storage, read_write> out : array<f32>;
@group(0) @binding(3) var<uniform>             u   : U;
@group(0) @binding(4) var<storage, read>       S   : array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let h = gid.x;
    if (t >= u.T || h >= u.H) { return; }

    let v      = u32(ids[t]);
    let nGroup = (u.H + ${group}u - 1u) / ${group}u;
    let flat   = v * u.H + h;

    var q4 = unpack4xI8(wte[flat / 4u]);
    out[t * u.H + h] = f32(q4[flat % 4u]) * S[v * nGroup + h / ${group}u];
}
`);


// --- rmsnorm ---
// y[t,h] = x[t,h] / sqrt(mean_h(x^2) + eps) * weight[h]. No mean subtraction,
// no bias. One workgroup per row, one cooperative reduction over Σx².
// bindings: x, weight, y, u{T,H}    dispatch: T
// eps varies by checkpoint (config.json rms_norm_eps), so the source is a
// function of it. KERNEL.rmsnorm is the build for DIMS.
//
// Structured like the GEMV: threads stride across H, partials reduce in
// workgroup memory, and every thread reaches every barrier. A row past T runs
// the reduction and does not store.
const RMS_WG = 256;

export const rmsnormSrc = (eps, f16 = false) =>
    memoSrc(`rmsnorm:${eps}:${f16}`, () => /* wgsl */ `${wEnable(f16)}
struct U { T: u32, H: u32, wgX: u32, _p: u32 }
@group(0) @binding(0) var<storage, read>       x      : array<f32>;
@group(0) @binding(1) var<storage, read>       weight : array<${wType(f16)}>;
@group(0) @binding(2) var<storage, read_write> y      : array<f32>;
@group(0) @binding(3) var<uniform>             u      : U;

var<workgroup> partial: array<f32, ${RMS_WG}u>;

@compute @workgroup_size(${RMS_WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let t    = wg.y * u.wgX + wg.x;
    let live = t < u.T;
    let row  = t * u.H;

    var ss = 0.0;
    if (live) {
        for (var h = lid.x; h < u.H; h += ${RMS_WG}u) {
            let v = x[row + h];
            ss += v*v;
        }
    }
    partial[lid.x] = ss;
    workgroupBarrier();

    for (var s = ${RMS_WG}u / 2u; s > 0u; s >>= 1u) {
        if (lid.x < s) { partial[lid.x] += partial[lid.x + s]; }
        workgroupBarrier();
    }

    // No further barrier is needed: the loop's last iteration ends in one, so
    // partial[0] is final and visible to every thread, and nothing below
    // writes to partial.
    let scale = 1.0 / sqrt(partial[0] / f32(u.H) + ${f32lit(eps)});

    if (live) {
        for (var h = lid.x; h < u.H; h += ${RMS_WG}u) {
            y[row + h] = x[row + h] * scale * f32(weight[h]);
        }
    }
}
`);
KERNEL.rmsnorm = rmsnormSrc(DIMS.rms_eps);

// --- reshape_heads ---
// q[t, h*D+d] → Qh[h, t, d]. Row-major to head-major, Q only.
// bindings: src, dst, u{T,n_heads,D}          dispatch: ceil(D/64), T, n_heads
KERNEL.reshape_heads = /* wgsl */ `
struct U { T: u32, n_heads: u32, D: u32 }
@group(0) @binding(0) var<storage, read>       src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<uniform>             u   : U;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.y;
    let h = gid.z;
    let d = gid.x;

    if (t >= u.T || h >= u.n_heads || d >= u.D ) { return; }

    dst[h*u.T*u.D + t*u.D + d] = src[t*(u.n_heads*u.D) + h*u.D +d];
}
`;

// --- store_kv ---
// [T_new, n_kv*D] projection → the int8 KV cache at time offset T_past.
// Called once for K (with RoPE) and once for V (rot = 0).
//
// Format: the cache is u32 words in rows of one (page, kv head, slot). A row
// is D/4 words of packed int8 (four values per word, low byte first), then
// D/QB f32 scales, one per QB values: x ≈ q * scale, with scale = max|x|/127
// over the block. QB = min(32, D), split.js's kvQB(). Row stride
// RW = D/4 + D/QB words.
//
// Paging: a session's KV is a list of fixed-size pages from a pool shared by
// the whole peer. `pages` maps a logical token position to its physical page,
// so memory follows the tokens in use (see model.js's makePagePool()). Every
// kernel that touches the cache reads that table. Row r of page p, head n is
// at ((p*n_kv + n)*page + r) * RW.
//
// A contiguous cache is the one-page case: with `page` = N_max and
// `pages = [0]`, the row reduces to n*N_max + t.
//
// RoPE is applied here, before quantizing, with the rope kernel's arithmetic
// and table (split-half pairing; channels [rot, D) pass through). A row's
// bytes depend only on that row's input, so a rewind, a speculative overwrite
// or a chunked prefill writes the same bits as one job would.
// bindings: src, cache, u{T_new,T_past,page,n_kv,D,rot}, pages, tbl
// dispatch: ceil(T_new*n_kv*(D/QB) / 64)
KERNEL.store_kv = /* wgsl */ `
struct U { T_new: u32, T_past: u32, page: u32, n_kv: u32, D: u32, rot: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<storage, read>       src   : array<f32>;
@group(0) @binding(1) var<storage, read_write> cache : array<u32>;
@group(0) @binding(2) var<uniform>             u     : U;
@group(0) @binding(3) var<storage, read>       pages : array<u32>;
@group(0) @binding(4) var<storage, read>       tbl   : array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let QB = min(32u, u.D);
    let nb = u.D / QB;
    let id = gid.x;
    if (id >= u.T_new * u.n_kv * nb) { return; }
    let b   = id % nb;
    let n   = (id / nb) % u.n_kv;
    let t_n = id / (nb * u.n_kv);
    let t   = u.T_past + t_n;
    let base = t_n * u.n_kv * u.D + n * u.D;
    let half = u.rot / 2u;

    var x: array<f32, 32>;
    var amax = 0.0;
    for (var j = 0u; j < QB; j++) {
        let c = b * QB + j;
        var v = src[base + c];
        if (c < u.rot) {
            let i = c % half;
            let k = (t * half + i) * 2u;
            let cs = tbl[k];
            let sn = tbl[k + 1u];
            let a = src[base + i];
            let o = src[base + i + half];
            if (c < half) { v = a*cs - o*sn; } else { v = o*cs + a*sn; }
        }
        x[j] = v;
        amax = max(amax, abs(v));
    }
    var scale = 0.0;
    var inv = 0.0;
    if (amax > 1e-34) {
        scale = amax / 127.0;
        inv = 1.0 / scale;
    }

    let RW = u.D / 4u + nb;
    let at = ((pages[t / u.page] * u.n_kv + n) * u.page + t % u.page) * RW;
    for (var w = 0u; w < QB / 4u; w++) {
        let q = round(vec4<f32>(x[4u*w], x[4u*w + 1u], x[4u*w + 2u], x[4u*w + 3u]) * inv);
        cache[at + b * (QB / 4u) + w] = pack4xI8(vec4<i32>(clamp(q, vec4<f32>(-127.0), vec4<f32>(127.0))));
    }
    cache[at + u.D / 4u + b] = bitcast<u32>(scale);
}
`;

// --- rope ---
// In-place rotation of an f32 [heads, rows, D] buffer: Q in the forward pass.
// K is rotated by store_kv as it is quantized, with the same arithmetic and
// table. Llama split-half pairing: channel i pairs with i+rot_dim/2, not
// (2i, 2i+1).
//
// rot_dim (rotation width) and head_dim (per-head storage stride) are separate
// so a partial-rotary checkpoint (Qwen3.8-27B: rot_dim = head_dim/4) leaves
// channels [rot_dim, head_dim) unchanged, matching HF's apply_rotary_pos_emb.
// `page` is the buffer's rows per head and row0 the first row to rotate. A
// paged buffer passes its page table; a dense one is the one-page case with
// `page` = T and `pages = [0]`, the wrapper's default.
//
// The angles come from a table built on the CPU in f64, not from sin/cos in
// the shader. GPU trig accuracy varies by vendor by more than rope's
// tolerance, and peers splitting a model must compute identical values.
// bindings: buf, u{n_heads,T,rot_dim,head_dim,T_past,page,row0}, tbl, pages
// dispatch: ceil((rot_dim/2)/64), T, n_heads
KERNEL.rope = /* wgsl */ `
struct U { n_heads: u32, T: u32, rot_dim: u32, head_dim: u32, T_past: u32, page: u32, row0: u32, _p: u32 }
@group(0) @binding(0) var<storage, read_write> buf   : array<f32>;
@group(0) @binding(1) var<uniform>             u     : U;
@group(0) @binding(2) var<storage, read>       tbl   : array<f32>;
@group(0) @binding(3) var<storage, read>       pages : array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;   // pair index, 0..rot_dim/2. This thread owns channels i and i+half.
    let t = gid.y;
    let h = gid.z;

    let half = u.rot_dim / 2u;
    if (i >= half || t >= u.T || h >= u.n_heads) { return; }

    // The angle depends on absolute position, so it is the same for Q and for
    // the cache. Only the row holding the data differs. tbl is [pos][pair]
    // with cos and sin interleaved.
    let k = ((u.T_past + t) * half + i) * 2u;
    let c = tbl[k];
    let s = tbl[k + 1u];

    // The stride is head_dim, not rot_dim: channels [rot_dim, head_dim) are
    // not rotated but are stored in the row.
    let row = u.row0 + t;
    let phys = pages[row / u.page];
    let base = (phys*u.n_heads + h)*u.page*u.head_dim + (row % u.page)*u.head_dim;

    // Llama split-half: i pairs with i+half. Both reads come before either
    // write, because the second output needs the first input's old value.
    let a = buf[base + i];
    let b = buf[base + i + half];
    buf[base + i]        = a*c - b*s;
    buf[base + i + half] = b*c + a*s;
}
`;

// --- qk_scores_gqa ---
// scores[n_heads, T_new, T_act] = Q @ K_cache^T * (1/sqrt(D)), for the T_new
// query rows starting at r0 of Q's T_q. GQA: query head h reads KV head
// h / group. K is the int8 cache (see store_kv): each block's int8 dot
// product is scaled once.
//
// One `pages` lookup per thread, since each thread has one `t_a`.
//
// The `sel` template variant (QSA): `t_a` becomes a slot of the per-row
// selection list written by qsa_select (stride `sel` u32 per row: count, then
// ids ascending), the row indexed by r0 + t_n, and T_act is the list capacity
// (sel - 1). Over a full list it reproduces the dense kernel's bits: the
// addressed rows and the summation order are identical.
// bindings: Q, K_cache, scores, u{T_new,T_act,page,D,n_heads,group,r0,T_q}, pages[, sel]
// dispatch: decode (T_new==1): ceil(T_act/64), 1, n_heads
//           prefill:           ceil(T_act/8), ceil(T_new/8), n_heads
export const qkScoresSrc = (sel = 0, decode = false) => memoSrc(`qk_scores_gqa:${sel}:${decode}`, () => /* wgsl */ `
struct U { T_new: u32, T_act: u32, page: u32, D: u32, n_heads: u32, group: u32, r0: u32, T_q: u32 }
@group(0) @binding(0) var<storage, read>       Q       : array<f32>;
@group(0) @binding(1) var<storage, read>       K_cache : array<u32>;
@group(0) @binding(2) var<storage, read_write> scores  : array<f32>;
@group(0) @binding(3) var<uniform>             u       : U;
@group(0) @binding(4) var<storage, read>       pages   : array<u32>;
${sel ? `@group(0) @binding(5) var<storage, read> sel : array<u32>;` : ''}

@compute @workgroup_size(${decode ? '64, 1' : '8, 8'})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t_a  = gid.x;
    let t_n  = ${decode ? '0u' : 'gid.y'};
    let h    = gid.z;

    if (t_n >= u.T_new || t_a >= u.T_act || h >= u.n_heads) { return; }
${sel ? `
    let row = (u.r0 + t_n) * ${sel}u;
    if (t_a >= sel[row]) { return; }
    let t = sel[row + 1u + t_a];` : `
    let t = t_a;`}

    let QB = min(32u, u.D);
    let nb = u.D / QB;
    let RW = u.D / 4u + nb;
    let kv_h = h / u.group;
    let n_kv = u.n_heads / u.group;
    let Q_base = h*u.T_q*u.D + (u.r0 + t_n)*u.D;
    let at = ((pages[t / u.page]*n_kv + kv_h)*u.page + t % u.page) * RW;

    var sum = 0.0;
    for (var b = 0u; b < nb; b++) {
        var s = 0.0;
        for (var w = 0u; w < QB / 4u; w++) {
            let k4 = vec4<f32>(unpack4xI8(K_cache[at + b*(QB/4u) + w]));
            let i  = Q_base + b*QB + 4u*w;
            s += dot(vec4<f32>(Q[i], Q[i + 1u], Q[i + 2u], Q[i + 3u]), k4);
        }
        sum += s * bitcast<f32>(K_cache[at + u.D/4u + b]);
    }

    let scale = 1.0 / sqrt(f32(u.D));
    scores[h*u.T_new*u.T_act + t_n*u.T_act + t_a] = sum * scale;
}
`);
KERNEL.qk_scores_gqa = qkScoresSrc(0, false);

// --- k_bias_scores ---
// scores[h, t_n, t] += Q[h, t_n] . rope_t(b[kv head]) * (1/sqrt(D)): what a
// bias on k_proj contributes to the attention scores (Qwen2).
//
// The bias is kept out of the int8 cache on purpose. Qwen2's key bias reaches
// about 130 where the projected content is about 5, and one scale per block
// of the two added together would leave the content a few levels. So store_kv
// quantizes the content alone, and this kernel adds the bias's part exactly:
// q . rope_t(k + b) = q . rope_t(k) + q . rope_t(b), the rotation being
// linear. Same table and pairing as rope and store_kv; channels [rot, D) are
// not rotated. Runs after qk_scores_gqa, before the softmax.
// bindings: Q, bias, scores, u{T_new,T_act,D,n_heads,group,r0,T_q,rot}, tbl
// dispatch: decode (T_new==1): ceil(T_act/64), 1, n_heads
//           prefill:           ceil(T_act/8), ceil(T_new/8), n_heads
export const kBiasScoresSrc = (decode = false) => memoSrc(`k_bias_scores:${decode}`, () => /* wgsl */ `
struct U { T_new: u32, T_act: u32, D: u32, n_heads: u32, group: u32, r0: u32, T_q: u32, rot: u32 }
@group(0) @binding(0) var<storage, read>       Q      : array<f32>;
@group(0) @binding(1) var<storage, read>       bias   : array<f32>;
@group(0) @binding(2) var<storage, read_write> scores : array<f32>;
@group(0) @binding(3) var<uniform>             u      : U;
@group(0) @binding(4) var<storage, read>       tbl    : array<f32>;

@compute @workgroup_size(${decode ? '64, 1' : '8, 8'})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t   = gid.x;
    let t_n = ${decode ? '0u' : 'gid.y'};
    let h   = gid.z;
    if (t_n >= u.T_new || t >= u.T_act || h >= u.n_heads) { return; }

    let qb = h*u.T_q*u.D + (u.r0 + t_n)*u.D;
    let bb = (h / u.group) * u.D;
    let half = u.rot / 2u;

    var sum = 0.0;
    for (var i = 0u; i < half; i++) {
        let k  = (t * half + i) * 2u;
        let cs = tbl[k];
        let sn = tbl[k + 1u];
        let a  = bias[bb + i];
        let o  = bias[bb + i + half];
        sum += Q[qb + i] * (a*cs - o*sn) + Q[qb + i + half] * (o*cs + a*sn);
    }
    for (var c = u.rot; c < u.D; c++) { sum += Q[qb + c] * bias[bb + c]; }

    let at = h*u.T_new*u.T_act + t_n*u.T_act + t;
    scores[at] = scores[at] + sum * (1.0 / sqrt(f32(u.D)));
}
`);
KERNEL.k_bias_scores = kBiasScoresSrc(false);

// --- causal_softmax ---
// Row-wise softmax over scores[n_heads, T_new, T_act], masking j > T_past + i.
// One workgroup per (row, head), three cooperative passes: max, exp+sum, scale.
//
// The `sel` template variant (QSA): columns are slots of the per-row selection
// list, all visible by construction (qsa_select emits only positions the row
// may attend to, its own included), so the mask becomes slot < count and
// `T_past` carries r0, the first row's index into the list buffer. A count is
// never 0: a row always selects at least its own position.
// bindings: scores, u{T_new,T_act,T_past,n_heads}[, sel]   dispatch: T_new, n_heads
//
// Structured like rmsnorm. `red` is used for both reductions, so there is a
// barrier after reading row_max and before the sum overwrites it. Without it
// one thread could overwrite red[0] while another is still reading the max.
const SOFTMAX_WG = 256;

export const causalSoftmaxSrc = (sel = 0) => memoSrc(`causal_softmax:${sel}`, () => /* wgsl */ `
struct U { T_new: u32, T_act: u32, T_past: u32, n_heads: u32 }
@group(0) @binding(0) var<storage, read_write> scores : array<f32>;
@group(0) @binding(1) var<uniform>             u     : U;
${sel ? `@group(0) @binding(2) var<storage, read> sel : array<u32>;` : ''}

var<workgroup> red: array<f32, ${SOFTMAX_WG}u>;

@compute @workgroup_size(${SOFTMAX_WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let i    = wg.x;   // row within T_new
    let j    = wg.y;   // head
    let live = i < u.T_new && j < u.n_heads;
    let base = j*u.T_new*u.T_act + i*u.T_act;

    // Inclusive: column k is visible to row i iff k <= T_past + i. k = 0
    // always qualifies, so a live row has at least one term and the sum below
    // is never zero.
${sel ? `    let limit = sel[(u.T_past + i) * ${sel}u] - 1u;`
      : `    let limit = u.T_past + i;`}

    // --- pass 1: row max ---
    var m = bitcast<f32>(0xff800000u | (u.T_act & 0u));
    if (live) {
        for (var k = lid.x; k < u.T_act; k += ${SOFTMAX_WG}u) {
            if (k <= limit) { m = max(m, scores[base + k]); }
        }
    }
    red[lid.x] = m;
    workgroupBarrier();
    for (var s = ${SOFTMAX_WG}u / 2u; s > 0u; s >>= 1u) {
        if (lid.x < s) { red[lid.x] = max(red[lid.x], red[lid.x + s]); }
        workgroupBarrier();
    }
    let row_max = red[0];
    workgroupBarrier();          // every thread has read red[0], so it can be reused

    // --- pass 2: exp in place, and its sum ---
    var acc = 0.0;
    if (live) {
        for (var k = lid.x; k < u.T_act; k += ${SOFTMAX_WG}u) {
            if (k <= limit) {
                let e = exp(scores[base + k] - row_max);
                scores[base + k] = e;
                acc += e;
            }
        }
    }
    red[lid.x] = acc;
    workgroupBarrier();
    for (var s = ${SOFTMAX_WG}u / 2u; s > 0u; s >>= 1u) {
        if (lid.x < s) { red[lid.x] += red[lid.x + s]; }
        workgroupBarrier();
    }
    let total = red[0];

    // --- pass 3: normalize, and zero the masked columns ---
    if (live) {
        for (var k = lid.x; k < u.T_act; k += ${SOFTMAX_WG}u) {
            if (k > limit || !(total > 0.0)) { scores[base + k] = 0.0; }
            else                             { scores[base + k] = scores[base + k] / total; }
        }
    }
}
`);
KERNEL.causal_softmax = causalSoftmaxSrc(0);

// --- attn_av_gqa ---
// out[n_heads, T_q, D] rows r0 .. r0+T_new-1 = scores @ V_cache. Same GQA
// mapping as qk_scores. V is the int8 cache (see store_kv).
//
// Two variants chosen by T_q (matching matmulNobias's GEMV_ROWS_MAX boundary):
//   - decode / verify / batched decode (T_q <= GEMV_ROWS_MAX, prefill = false):
//     16 channels along lid.x (coalesced V reads and out writes) x 16 strided
//     time lanes along lid.y (j = tk, tk+16, ...) tree-reduced in workgroup
//     memory, with per-page base hoisting in the dense path. T_new == 1,
//     verify T_new <= 8, batched decode <= 32, row chunking, and QSA gather
//     over a full list all produce bit-identical results.
//   - large prefill (T_q > GEMV_ROWS_MAX, prefill = true):
//     32 channels along lid.x (one full QB=32 scale block per warp, coalesced
//     V reads, broadcast scores/scales, coalesced out writes) x 4 query rows
//     along lid.y, walking pages with one pages lookup per page and no barrier
//     overhead. Row chunking and QSA gather over a full list stay bit-identical
//     within prefill. (PROTOCOL = 5 in split.js prevents mixing older builds.)
// bindings: scores, V_cache, out, u{T_new,T_act,page,D,n_heads,group,r0,T_q}, pages[, sel]
// dispatch: decode/verify: ceil(D/16), T_new, n_heads
//           prefill:       ceil(D/32), ceil(T_new/4), n_heads
export const attnAVSrc = (sel = 0, prefill = false) => memoSrc(`attn_av_gqa:${sel}:${prefill}`, () => prefill ? /* wgsl */ `
struct U { T_new: u32, T_act: u32, page: u32, D: u32, n_heads: u32, group: u32, r0: u32, T_q: u32 }
@group(0) @binding(0) var<storage, read>       scores  : array<f32>;
@group(0) @binding(1) var<storage, read>       V_cache : array<u32>;
@group(0) @binding(2) var<storage, read_write> out     : array<f32>;
@group(0) @binding(3) var<uniform>             u       : U;
@group(0) @binding(4) var<storage, read>       pages   : array<u32>;
${sel ? `@group(0) @binding(5) var<storage, read> sel : array<u32>;` : ''}

@compute @workgroup_size(32, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d   = gid.x;
    let t_n = gid.y;
    let h   = gid.z;

    if (d >= u.D || t_n >= u.T_new || h >= u.n_heads) { return; }

    let QB = min(32u, u.D);
    let RW = u.D / 4u + u.D / QB;
    let h_kv = h / u.group;
    let n_kv = u.n_heads / u.group;
    let scores_base = h * u.T_new * u.T_act + t_n * u.T_act;
    let word  = d / 4u;
    let shift = (d % 4u) * 8u;
    let sc    = u.D / 4u + d / QB;

    var sum = 0.0;
${sel ? `    let rowb = (u.r0 + t_n) * ${sel}u;
    let n_sel = sel[rowb];
    for (var j = 0u; j < n_sel; j++) {
        let t = sel[rowb + 1u + j];
        let r = ((pages[t / u.page] * n_kv + h_kv) * u.page + t % u.page) * RW;
        let q = f32(extractBits(bitcast<i32>(V_cache[r + word]), shift, 8u));
        sum += scores[scores_base + j] * (q * bitcast<f32>(V_cache[r + sc]));
    }` : `    var p = 0u;
    var i = 0u;
    loop {
        if (i >= u.T_act) { break; }
        let phys = pages[p];
        let n = min(u.page, u.T_act - i);
        let row = (phys * n_kv + h_kv) * u.page * RW;
        for (var j = 0u; j < n; j++) {
            let r = row + j * RW;
            let q = f32(extractBits(bitcast<i32>(V_cache[r + word]), shift, 8u));
            sum += scores[scores_base + i + j] * (q * bitcast<f32>(V_cache[r + sc]));
        }
        i += n;
        p += 1u;
    }`}

    out[h * u.T_q * u.D + (u.r0 + t_n) * u.D + d] = sum;
}
` : /* wgsl */ `
struct U { T_new: u32, T_act: u32, page: u32, D: u32, n_heads: u32, group: u32, r0: u32, T_q: u32 }
@group(0) @binding(0) var<storage, read>       scores  : array<f32>;
@group(0) @binding(1) var<storage, read>       V_cache : array<u32>;
@group(0) @binding(2) var<storage, read_write> out     : array<f32>;
@group(0) @binding(3) var<uniform>             u       : U;
@group(0) @binding(4) var<storage, read>       pages   : array<u32>;
${sel ? `@group(0) @binding(5) var<storage, read> sel : array<u32>;` : ''}

var<workgroup> red: array<f32, 256u>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let d   = wg.x * 16u + lid.x;
    let tk  = lid.y;
    let t_n = wg.y;
    let h   = wg.z;
    let live = d < u.D && t_n < u.T_new && h < u.n_heads;

    var sum = 0.0;
    if (live) {
        let QB = min(32u, u.D);
        let RW = u.D / 4u + u.D / QB;
        let h_kv = h / u.group;
        let n_kv = u.n_heads / u.group;
        let scores_base = h * u.T_new * u.T_act + t_n * u.T_act;
        let word  = d / 4u;
        let shift = (d % 4u) * 8u;
        let sc    = u.D / 4u + d / QB;
${sel ? `
        let rowb = (u.r0 + t_n) * ${sel}u;
        let n_sel = sel[rowb];
        for (var j = tk; j < n_sel; j += 16u) {
            let t = sel[rowb + 1u + j];
            let r = ((pages[t / u.page] * n_kv + h_kv) * u.page + t % u.page) * RW;
            let q = f32(extractBits(bitcast<i32>(V_cache[r + word]), shift, 8u));
            sum += scores[scores_base + j] * (q * bitcast<f32>(V_cache[r + sc]));
        }` : `
        var p = 0u;
        var page_start = 0u;
        loop {
            if (page_start >= u.T_act) { break; }
            let page_end = min(page_start + u.page, u.T_act);
            let phys = pages[p];
            let page_base = (phys * n_kv + h_kv) * u.page * RW;
            var j = page_start + ((tk + 16u - (page_start & 15u)) & 15u);
            loop {
                if (j >= page_end) { break; }
                let r = page_base + (j - page_start) * RW;
                let q = f32(extractBits(bitcast<i32>(V_cache[r + word]), shift, 8u));
                sum += scores[scores_base + j] * (q * bitcast<f32>(V_cache[r + sc]));
                j += 16u;
            }
            page_start = page_end;
            p += 1u;
        }`}
    }

    red[tk * 16u + lid.x] = sum;
    workgroupBarrier();
    for (var s = 8u; s > 0u; s >>= 1u) {
        if (tk < s) { red[tk * 16u + lid.x] += red[(tk + s) * 16u + lid.x]; }
        workgroupBarrier();
    }
    if (tk == 0u && live) {
        out[h * u.T_q * u.D + (u.r0 + t_n) * u.D + d] = red[lid.x];
    }
}
`);
KERNEL.attn_av_gqa = attnAVSrc(0, false);

// --- QSA (Qwen Sparse Attention) indexer ---
// A tiny MQA scorer deciding which KV rows an indexed_attention layer reads
// (docs/model.md). Per token, one fused projection (matmul_nobias on
// indexer_qk_proj) yields nh query heads and one raw key. qsa_prep norms and
// ropes the queries and stores the raw key — unrotated, unnormed — in the
// session's rawK at its absolute position. qsa_pool averages each complete
// block of `ratio` raw keys, norms and ropes the mean at the block's first
// position. qsa_score sums relu'd head dots per (row, visible block), and
// qsa_select keeps the top blockTopk blocks per row under the order-total
// rule (scores are >= 0, so the sort key is the f32 bits with -0 and NaN
// flushed to 0; ties go to the lower block id), emitting the members
// ascending plus the incomplete tail. Attention then runs the `sel` template
// variants of qk_scores_gqa / causal_softmax / attn_av_gqa over the list.
//
// rawK and pooled are f16 pairs in u32 words. The rounding is rne16() —
// round_f16's integer arithmetic as a function — then pack2x16float, which is
// exact on an already-representable value. pack2x16float's own rounding is
// implementation-defined and must never see an unrounded f32: a one-bit
// difference here flips a near-tie selection, which is a different attention
// pattern, not a tolerance.
//
// Selection must be an order-total pure per-row function: the same row
// selects the same blocks whatever the batch around it, which the bitwise
// 1-row-vs-batch test in kernels.test.js pins.

// Maximum blocks qsa_select ranks per row. Streaming bitonic top-K handles any
// count in chunks of 512 inside 8 KiB of workgroup storage, so 8192 covers a
// full 32,768-token context at indexer_compress_ratio = 4.
export const QSA_BLOCKS_MAX = 8192;

// A shader fragment, not a whole kernel — deliberately without the wgsl
// marker comment, which tools/parse.test.mjs reserves for templates with
// their own fn main.
const RNE16_WGSL = `
// round_f16's arithmetic as a function: f32 -> nearest f16 value (ties to
// even) kept as f32, so pack2x16float converts it exactly.
fn rne16(v: f32) -> f32 {
    let b = bitcast<u32>(v);
    let sign = b & 0x80000000u;
    let m = b & 0x7fffffffu;
    if (m > 0x7f800000u) { return v; }                               // NaN
    if (m > 0x477fe000u) { return bitcast<f32>(sign | 0x477fe000u); }  // past 65504
    if (m < 0x38800000u) {
        let q = round(bitcast<f32>(m) * 16777216.0) / 16777216.0;
        return bitcast<f32>(sign | bitcast<u32>(q));
    }
    let rest = m & 0x1fffu;
    var r = m & ~0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (r & 0x2000u) != 0u)) { r += 0x2000u; }
    return bitcast<f32>(sign | r);
}
`;

// --- qsa_prep ---
// proj[T, (NH+1)*IXD] (the fused indexer projection's output) → the roped
// query heads qQ[T, NH*IXD] and the session's raw keys rawK[pos][IXD/2] (f16
// pairs). Queries: RMSNorm over IXD × qnorm (the (1+w) fold is in the
// weight), then rope on the first ROT dims at the row's absolute position,
// with the same split-half pairing and table as the attention rope. The raw
// key head is stored untouched but for the f16 rounding.
// `off` offsets the proj/qQ rows: a batched pass computes the projection for
// every segment's rows at once, then preps each segment at its own offset.
// bindings: proj, qnorm, qQ, rawK, u{T,T_past,off}, tbl
// dispatch: NH+1, T  (one workgroup per head per token)
export const qsaPrepSrc = (IXD, NH, ROT, eps) => {
    if (!Number.isInteger(ROT) || ROT <= 0 || ROT % 2 !== 0 || ROT > IXD) {
        throw new RangeError(`qsaPrepSrc: ROT (${ROT}) must be a positive even integer <= IXD (${IXD})`);
    }
    return memoSrc(`qsa_prep:${IXD}:${NH}:${ROT}:${eps}`, () => /* wgsl */ `
struct U { T: u32, T_past: u32, off: u32, _b: u32 }
@group(0) @binding(0) var<storage, read>       proj : array<f32>;
@group(0) @binding(1) var<storage, read>       qnorm: array<f32>;
@group(0) @binding(2) var<storage, read_write> qQ   : array<f32>;
@group(0) @binding(3) var<storage, read_write> rawK : array<u32>;
@group(0) @binding(4) var<uniform>             u    : U;
@group(0) @binding(5) var<storage, read>       tbl  : array<f32>;
${RNE16_WGSL}
var<workgroup> red: array<f32, 64u>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg.x;
    let t = wg.y;
    let base = (u.off + t) * ${(NH + 1) * IXD}u + h * ${IXD}u;

    if (h == ${NH}u) {
        // The raw key head: no norm, no rope, f16-rounded pairs.
        for (var c = lid.x; c < ${IXD / 2}u; c += 64u) {
            let a = rne16(proj[base + 2u*c]);
            let b = rne16(proj[base + 2u*c + 1u]);
            rawK[(u.T_past + t) * ${IXD / 2}u + c] = pack2x16float(vec2<f32>(a, b));
        }
        return;
    }

    var acc = 0.0;
    for (var c = lid.x; c < ${IXD}u; c += 64u) {
        let v = proj[base + c];
        acc += v * v;
    }
    red[lid.x] = acc;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (lid.x < s) { red[lid.x] += red[lid.x + s]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(red[0] / ${f32lit(IXD)} + ${f32lit(eps)});

    let half = ${ROT / 2}u;
    for (var c = lid.x; c < ${IXD}u; c += 64u) {
        var v = proj[base + c] * inv * qnorm[c];
        if (c < ${ROT}u) {
            // Both pair members recomputed, as store_kv does, so no thread
            // depends on another's write.
            let i = c % half;
            let k = ((u.T_past + t) * half + i) * 2u;
            let cs = tbl[k];
            let sn = tbl[k + 1u];
            let a = proj[base + i] * inv * qnorm[i];
            let o = proj[base + i + half] * inv * qnorm[i + half];
            if (c < half) { v = a*cs - o*sn; } else { v = o*cs + a*sn; }
        }
        qQ[(u.off + t) * ${NH * IXD}u + h * ${IXD}u + c] = v;
    }
}
`);
};

// --- qsa_pool ---
// pooled[b] for the blocks completed by this pass: the f32 mean of the
// block's RATIO raw keys, RMSNorm × knorm, roped at the block's first
// position (b*RATIO), f16-rounded. A block is (re)pooled whenever its last
// member falls in the pass, so a chunk ending mid-block leaves it unpooled
// and the next pass re-pools it from rawK — rawK is full-length, not a ring.
// bindings: rawK, knorm, pooled, u{b0,nB}, tbl
// dispatch: nB  (one workgroup per block)
export const qsaPoolSrc = (IXD, RATIO, ROT, eps) => {
    if (!Number.isInteger(ROT) || ROT <= 0 || ROT % 2 !== 0 || ROT > IXD) {
        throw new RangeError(`qsaPoolSrc: ROT (${ROT}) must be a positive even integer <= IXD (${IXD})`);
    }
    return memoSrc(`qsa_pool:${IXD}:${RATIO}:${ROT}:${eps}`, () => /* wgsl */ `
struct U { b0: u32, nB: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<storage, read>       rawK  : array<u32>;
@group(0) @binding(1) var<storage, read>       knorm : array<f32>;
@group(0) @binding(2) var<storage, read_write> pooled: array<u32>;
@group(0) @binding(3) var<uniform>             u     : U;
@group(0) @binding(4) var<storage, read>       tbl   : array<f32>;
${RNE16_WGSL}
var<workgroup> red : array<f32, 64u>;
var<workgroup> mean: array<f32, ${IXD}u>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let b = u.b0 + wg.x;

    var acc = 0.0;
    for (var c = lid.x; c < ${IXD}u; c += 64u) {
        var m = 0.0;
        for (var r = 0u; r < ${RATIO}u; r++) {
            let w = rawK[(b * ${RATIO}u + r) * ${IXD / 2}u + c / 2u];
            let p = unpack2x16float(w);
            m += select(p.x, p.y, (c & 1u) == 1u);
        }
        m = m / ${f32lit(RATIO)};
        mean[c] = m;
        acc += m * m;
    }
    red[lid.x] = acc;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (lid.x < s) { red[lid.x] += red[lid.x + s]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(red[0] / ${f32lit(IXD)} + ${f32lit(eps)});

    let half = ${ROT / 2}u;
    let pos = b * ${RATIO}u;
    for (var c2 = lid.x; c2 < ${IXD / 2}u; c2 += 64u) {
        var o = vec2<f32>(0.0);
        for (var j = 0u; j < 2u; j++) {
            let c = 2u*c2 + j;
            var v = mean[c] * inv * knorm[c];
            if (c < ${ROT}u) {
                let i = c % half;
                let k = (pos * half + i) * 2u;
                let cs = tbl[k];
                let sn = tbl[k + 1u];
                let a = mean[i] * inv * knorm[i];
                let oo = mean[i + half] * inv * knorm[i + half];
                if (c < half) { v = a*cs - oo*sn; } else { v = oo*cs + a*sn; }
            }
            if (j == 0u) { o.x = rne16(v); } else { o.y = rne16(v); }
        }
        pooled[b * ${IXD / 2}u + c2] = pack2x16float(o);
    }
}
`);
};

// --- qsa_score ---
// scores[t, b] = sum over heads of relu(qQ[t,h] . pooled[b]) / sqrt(IXD),
// for every complete block visible to row t (b < (T_past + t + 1) / RATIO).
// The dot runs in fixed order — pairs ascending, heads ascending — so a
// row's scores are identical for any batch shape around it.
// `off` offsets the qQ rows like qsa_prep's; the scores rows stay
// segment-local, as qsa_select and the gather kernels read them.
// bindings: qQ, pooled, scores, u{T,T_past,Bcap,off}
// dispatch: decode (T==1): ceil(nB/64), 1
//           prefill:       ceil(nB/8), ceil(T/8)
export const qsaScoreSrc = (IXD, NH, RATIO, decode = false) => memoSrc(
    `qsa_score:${IXD}:${NH}:${RATIO}:${decode}`, () => /* wgsl */ `
struct U { T: u32, T_past: u32, Bcap: u32, off: u32 }
@group(0) @binding(0) var<storage, read>       qQ    : array<f32>;
@group(0) @binding(1) var<storage, read>       pooled: array<u32>;
@group(0) @binding(2) var<storage, read_write> scores: array<f32>;
@group(0) @binding(3) var<uniform>             u     : U;

@compute @workgroup_size(${decode ? '64, 1' : '8, 8'})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    let t = ${decode ? '0u' : 'gid.y'};
    if (t >= u.T) { return; }
    let nblk = (u.T_past + t + 1u) / ${RATIO}u;
    if (b >= nblk) { return; }

    var s = 0.0;
    for (var h = 0u; h < ${NH}u; h++) {
        var d = 0.0;
        let qb = (u.off + t) * ${NH * IXD}u + h * ${IXD}u;
        for (var w = 0u; w < ${IXD / 2}u; w++) {
            let p = unpack2x16float(pooled[b * ${IXD / 2}u + w]);
            d = d + qQ[qb + 2u*w] * p.x + qQ[qb + 2u*w + 1u] * p.y;
        }
        s += max(d, 0.0);
    }
    scores[t * u.Bcap + b] = s * ${f32lit(1 / Math.sqrt(IXD))};
}
`);

// --- qsa_select ---
// The per-row selection list the gather attention kernels read:
// sel[t*STRIDE] = count, then the selected positions ascending. A row whose
// visible complete blocks fit the budget selects everything (0 .. pos) — the
// list the dense path equals. Otherwise: the top K blocks by the order-total
// key (f32 score bits, -0/NaN flushed to 0, ties to the lower block id),
// found by streaming bitonic top-K in chunks of HALF (512 when K <= 512,
// 8 KiB workgroup memory) so any nblk up to QSA_BLOCKS_MAX (8192 = 32K
// positions at ratio 4) runs in one pass with no extra GPU buffers. The K
// winning block ids are then bitonic-sorted ascending and expanded to
// positions, followed by the incomplete tail block.
// bindings: scores, sel, u{T,T_past,Bcap}
// dispatch: T  (one workgroup per row)
export const qsaSelectSrc = (RATIO, K, STRIDE) => {
    const HALF = K <= 512 ? 512 : 1024;
    if (K > HALF) throw new Error(`qsa_select: block top-k ${K} exceeds ${HALF}`);
    const SORT_N = HALF * 2;
    const HQ = HALF / 256;
    return memoSrc(
        `qsa_select:${RATIO}:${K}:${STRIDE}:${HALF}`, () => /* wgsl */ `
struct U { T: u32, T_past: u32, Bcap: u32, _a: u32 }
@group(0) @binding(0) var<storage, read>       scores: array<f32>;
@group(0) @binding(1) var<storage, read_write> sel   : array<u32>;
@group(0) @binding(2) var<uniform>             u     : U;

var<workgroup> sk : array<u32, ${SORT_N}u>;
var<workgroup> sid: array<u32, ${SORT_N}u>;

fn better(ak: u32, ai: u32, bk: u32, bi: u32) -> bool {
    return ak > bk || (ak == bk && ai < bi);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
    let pos = u.T_past + row;
    let nblk = (pos + 1u) / ${RATIO}u;
    let out = row * ${STRIDE}u;

    if (nblk <= ${K}u) {
        // Everything visible fits the budget: the full ascending list, which
        // the dense kernels' pattern equals.
        for (var j = lid.x; j <= pos; j += 256u) { sel[out + 1u + j] = j; }
        if (lid.x == 0u) { sel[out] = pos + 1u; }
        return;
    }

    // 1. Load the first HALF blocks into [0, HALF) and bitonic-sort descending
    //    under better() so [0, HALF) holds the running top-HALF best-first.
    for (var q = 0u; q < ${HQ}u; q++) {
        let i = lid.x + q * 256u;
        if (i < nblk) {
            let s = scores[row * u.Bcap + i];
            sk[i]  = select(0u, bitcast<u32>(s), s > 0.0);
            sid[i] = i;
        } else {
            sk[i]  = 0u;
            sid[i] = 0xffffffffu;
        }
    }
    workgroupBarrier();
    for (var size = 2u; size <= ${HALF}u; size <<= 1u) {
        for (var stride = size >> 1u; stride > 0u; stride >>= 1u) {
            for (var q = 0u; q < ${HQ}u; q++) {
                let i = lid.x + q * 256u;
                let l = i ^ stride;
                if (l > i) {
                    let up = (i & size) == 0u;
                    if (up == better(sk[l], sid[l], sk[i], sid[i])) {
                        let tk = sk[i]; sk[i] = sk[l]; sk[l] = tk;
                        let ti = sid[i]; sid[i] = sid[l]; sid[l] = ti;
                    }
                }
            }
            workgroupBarrier();
        }
    }

    // 2. Stream remaining blocks in chunks of HALF: sort each chunk ascending
    //    in [HALF, SORT_N) so [0, SORT_N) is bitonic, then run one descending
    //    merge pass keeping the global top-HALF sorted best-first in [0, HALF).
    for (var base = ${HALF}u; base < nblk; base += ${HALF}u) {
        for (var q = 0u; q < ${HQ}u; q++) {
            let j = lid.x + q * 256u;
            let b = base + j;
            if (b < nblk) {
                let s = scores[row * u.Bcap + b];
                sk[${HALF}u + j]  = select(0u, bitcast<u32>(s), s > 0.0);
                sid[${HALF}u + j] = b;
            } else {
                sk[${HALF}u + j]  = 0u;
                sid[${HALF}u + j] = 0xffffffffu;
            }
        }
        workgroupBarrier();
        // Sort [HALF, SORT_N) ascending (worst at HALF, best at SORT_N - 1).
        for (var size = 2u; size <= ${HALF}u; size <<= 1u) {
            for (var stride = size >> 1u; stride > 0u; stride >>= 1u) {
                for (var q = 0u; q < ${HQ}u; q++) {
                    let j = lid.x + q * 256u;
                    let lj = j ^ stride;
                    if (lj > j) {
                        let i = ${HALF}u + j;
                        let l = ${HALF}u + lj;
                        let desc = (j & size) != 0u;
                        if (desc == better(sk[l], sid[l], sk[i], sid[i])) {
                            let tk = sk[i]; sk[i] = sk[l]; sk[l] = tk;
                            let ti = sid[i]; sid[i] = sid[l]; sid[l] = ti;
                        }
                    }
                }
                workgroupBarrier();
            }
        }
        // First compare-exchange of the SORT_N descending bitonic merge puts
        // all HALF winners into [0, HALF) as a bitonic sequence.
        for (var q = 0u; q < ${HQ}u; q++) {
            let i = lid.x + q * 256u;
            let l = i + ${HALF}u;
            if (better(sk[l], sid[l], sk[i], sid[i])) {
                let tk = sk[i]; sk[i] = sk[l]; sk[l] = tk;
                let ti = sid[i]; sid[i] = sid[l]; sid[l] = ti;
            }
        }
        workgroupBarrier();
        // Finish sorting [0, HALF) descending.
        for (var stride = ${HALF >> 1}u; stride > 0u; stride >>= 1u) {
            for (var q = 0u; q < ${HQ}u; q++) {
                let i = lid.x + q * 256u;
                let l = i ^ stride;
                if (l > i && better(sk[l], sid[l], sk[i], sid[i])) {
                    let tk = sk[i]; sk[i] = sk[l]; sk[l] = tk;
                    let ti = sid[i]; sid[i] = sid[l]; sid[l] = ti;
                }
            }
            workgroupBarrier();
        }
    }

    // 3. Sort the K chosen block ids in sid[0..K) ascending so positions are
    //    emitted in strictly increasing order without an nblk-sized flag array.
    for (var q = 0u; q < ${HQ}u; q++) {
        let i = lid.x + q * 256u;
        if (i >= ${K}u) { sid[i] = 0xffffffffu; }
    }
    workgroupBarrier();
    for (var size = 2u; size <= ${HALF}u; size <<= 1u) {
        for (var stride = size >> 1u; stride > 0u; stride >>= 1u) {
            for (var q = 0u; q < ${HQ}u; q++) {
                let i = lid.x + q * 256u;
                let l = i ^ stride;
                if (l > i) {
                    let up = (i & size) == 0u;
                    if (up == (sid[l] < sid[i])) {
                        let ti = sid[i]; sid[i] = sid[l]; sid[l] = ti;
                    }
                }
            }
            workgroupBarrier();
        }
    }

    for (var m = lid.x; m < ${K}u; m += 256u) {
        let b = sid[m];
        let at = out + 1u + m * ${RATIO}u;
        for (var j = 0u; j < ${RATIO}u; j++) { sel[at + j] = b * ${RATIO}u + j; }
    }
    let nTail = pos + 1u - nblk * ${RATIO}u;
    for (var j = lid.x; j < nTail; j += 256u) {
        sel[out + 1u + ${K * RATIO}u + j] = nblk * ${RATIO}u + j;
    }
    if (lid.x == 0u) { sel[out] = ${K * RATIO}u + nTail; }
}
`);
};

// --- Hyper-connections (qwen4's 4-stream gated residual) ---
// The residual stream is hc_count parallel streams of hidden laid end to end
// in one row (split.js rowWidth). Each block site runs: hc_norm (a grouped
// RMSNorm, one group per stream, (1+w) weights), a lowrank gate sandwich
// (matmul_nobias down → silu_scale → matmul_nobias up), hc_mix (the
// sigmoid-gated mean over streams — the block's single-stream input), an
// inject-row matmul, and after the block hc_write: the block's output added
// into every stream under its 2·sigmoid inject gate. The streams are
// expanded from the embedding by hc_expand and collapsed before the head by
// the same site shape without inject (model.js endNorm).

// --- hc_norm ---
// y[t, c*H + i] = x[t, c*H + i] * invrms(stream c of row t) * weight[c*H+i]:
// rmsnorm over each stream of each row, with a full-width weight. One
// workgroup per (row, stream), reduction as rmsnorm's.
// bindings: x, weight, y, u{T,H,C}   dispatch: T*C
export const hcNormSrc = (eps) => memoSrc(`hc_norm:${eps}`, () => /* wgsl */ `
struct U { T: u32, H: u32, C: u32, _p: u32 }
@group(0) @binding(0) var<storage, read>       x      : array<f32>;
@group(0) @binding(1) var<storage, read>       weight : array<f32>;
@group(0) @binding(2) var<storage, read_write> y      : array<f32>;
@group(0) @binding(3) var<uniform>             u      : U;

var<workgroup> partial: array<f32, 256u>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let c   = wg.x % u.C;
    let t   = wg.x / u.C;
    let row = t * u.H * u.C + c * u.H;

    var ss = 0.0;
    for (var h = lid.x; h < u.H; h += 256u) {
        let v = x[row + h];
        ss += v*v;
    }
    partial[lid.x] = ss;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lid.x < s) { partial[lid.x] += partial[lid.x + s]; }
        workgroupBarrier();
    }
    let scale = 1.0 / sqrt(partial[0] / f32(u.H) + ${f32lit(eps)});
    for (var h = lid.x; h < u.H; h += 256u) {
        y[row + h] = x[row + h] * scale * weight[c * u.H + h];
    }
}
`);

// --- silu_scale ---
// a[i] = silu(a[i] * scale), in place: the lowrank gate's silu(down(x)/C).
// bindings: a, u{N, rowLen}   dispatch: min(ceil(N/256), 4096), rows
export const siluScaleSrc = (scale) => memoSrc(`silu_scale:${scale}`, () => /* wgsl */ `
struct U { N: u32, rowLen: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<storage, read_write> a: array<f32>;
@group(0) @binding(1) var<uniform>             u: U;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.y * u.rowLen + gid.x;
  if (gid.x >= u.rowLen || i >= u.N) { return; }
  let v = a[i] * ${f32lit(scale)};
  a[i] = v / (1.0 + exp(-v));
}
`);

// --- hc_mix ---
// out[t, i] = (1/C) * sum over streams c of sigmoid(gate[t, c*H+i]) *
// xn[t, c*H+i] — the block's single-stream input. Streams summed in
// ascending order, so a row's bits are batch-independent.
// bindings: gate, xn, out, u{T,H,C,rowLen}   dispatch: min(ceil(T*H/256), 4096), rows
KERNEL.hc_mix = /* wgsl */ `
struct U { T: u32, H: u32, C: u32, rowLen: u32 }
@group(0) @binding(0) var<storage, read>       gate: array<f32>;
@group(0) @binding(1) var<storage, read>       xn  : array<f32>;
@group(0) @binding(2) var<storage, read_write> out : array<f32>;
@group(0) @binding(3) var<uniform>             u   : U;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.y * u.rowLen + gid.x;
  if (gid.x >= u.rowLen) { return; }
  let i = idx % u.H;
  let t = idx / u.H;
  if (t >= u.T) { return; }
  let base = t * u.H * u.C + i;
  var acc = 0.0;
  for (var c = 0u; c < u.C; c++) {
    let g = gate[base + c * u.H];
    acc += (1.0 / (1.0 + exp(-g))) * xn[base + c * u.H];
  }
  out[t * u.H + i] = acc / f32(u.C);
}
`;

// --- hc_write ---
// x[t, c*H + i] += out[t, i] * 2*sigmoid(inj[t, c] / C): the block's output
// written into every stream under its inject gate. The hyper-connection
// replacement for add_inplace.
// bindings: x, out, inj, u{T,H,C,rowLen}   dispatch: min(ceil(T*H*C/256), 4096), rows
KERNEL.hc_write = /* wgsl */ `
struct U { T: u32, H: u32, C: u32, rowLen: u32 }
@group(0) @binding(0) var<storage, read_write> x  : array<f32>;
@group(0) @binding(1) var<storage, read>       out: array<f32>;
@group(0) @binding(2) var<storage, read>       inj: array<f32>;
@group(0) @binding(3) var<uniform>             u  : U;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.y * u.rowLen + gid.x;
  if (gid.x >= u.rowLen) { return; }
  let W = u.H * u.C;
  let i = idx % W;
  let t = idx / W;
  if (t >= u.T) { return; }
  let c = i / u.H;
  let g = 2.0 / (1.0 + exp(-inj[t * u.C + c] / f32(u.C)));
  x[t * W + i] = x[t * W + i] + out[t * u.H + i % u.H] * g;
}
`;

// --- hc_expand ---
// x[t, c*H + i] = src[t, i] for every stream c: the embedding replicated
// into the streams (HF's repeat(1, 1, hc_count)).
// bindings: src, x, u{T,H,C,rowLen}   dispatch: min(ceil(T*H*C/256), 4096), rows
KERNEL.hc_expand = /* wgsl */ `
struct U { T: u32, H: u32, C: u32, rowLen: u32 }
@group(0) @binding(0) var<storage, read>       src: array<f32>;
@group(0) @binding(1) var<storage, read_write> x  : array<f32>;
@group(0) @binding(2) var<uniform>             u  : U;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.y * u.rowLen + gid.x;
  if (gid.x >= u.rowLen) { return; }
  let W = u.H * u.C;
  let i = idx % W;
  let t = idx / W;
  if (t >= u.T) { return; }
  x[t * W + i] = src[t * u.H + i % u.H];
}
`;

// --- ple_gate ---
// The PLE layer's per-stream gate (docs/model.md): for each (row, stream),
// the dot of the normed key stream with the normed residual stream over H,
// scaled by 1/sqrt(H), signed-square-rooted (abs clamped at 1e-6, the HF
// modeling's clamp), through a sigmoid, and multiplied into the shared value
// row:
//
//   out[t, c*H + i] = sigmoid(signsqrt(kn[t,c*H..] . qn[t,c*H..] / sqrt(H)))
//                     * value[t, i]
//
// One workgroup per (row, stream), reduction as hc_norm's.
// bindings: kn, qn, value, out, u{T,H,C}   dispatch: T*C
KERNEL.ple_gate = /* wgsl */ `
struct U { T: u32, H: u32, C: u32, _p: u32 }
@group(0) @binding(0) var<storage, read>       kn   : array<f32>;
@group(0) @binding(1) var<storage, read>       qn   : array<f32>;
@group(0) @binding(2) var<storage, read>       value: array<f32>;
@group(0) @binding(3) var<storage, read_write> out  : array<f32>;
@group(0) @binding(4) var<uniform>             u    : U;

var<workgroup> partial: array<f32, 256u>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let c   = wg.x % u.C;
    let t   = wg.x / u.C;
    let row = t * u.H * u.C + c * u.H;

    var dot = 0.0;
    for (var h = lid.x; h < u.H; h += 256u) {
        dot += kn[row + h] * qn[row + h];
    }
    partial[lid.x] = dot;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lid.x < s) { partial[lid.x] += partial[lid.x + s]; }
        workgroupBarrier();
    }
    let sv = partial[0] / sqrt(f32(u.H));
    let g  = sqrt(max(abs(sv), 1e-6)) * sign(sv);
    let gate = 1.0 / (1.0 + exp(-g));
    for (var h = lid.x; h < u.H; h += 256u) {
        out[row + h] = gate * value[t * u.H + h];
    }
}
`;

// --- zero_f32 ---
// a[i] = 0 for i < N: an accumulator cleared inside an open pass, where
// clearBuffer is not allowed (the MoE combine under hyper-connections).
// bindings: a, u{N, rowLen}   dispatch: min(ceil(N/256), 4096), rows
KERNEL.zero_f32 = /* wgsl */ `
struct U { N: u32, rowLen: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<storage, read_write> a: array<f32>;
@group(0) @binding(1) var<uniform>             u: U;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.y * u.rowLen + gid.x;
  if (gid.x < u.rowLen && i < u.N) { a[i] = 0.0; }
}
`;

// --- merge_heads ---
// [n_heads, T, D] → [T, n_heads*D]. Inverse of reshape_heads.
// bindings: heads, out, u{T,n_heads,D}         dispatch: ceil(D/64), T, n_heads
KERNEL.merge_heads = /* wgsl */ `
struct U { T: u32, n_heads: u32, D: u32, _p: u32 }
@group(0) @binding(0) var<storage, read>       heads: array<f32>;
@group(0) @binding(1) var<storage, read_write> out  : array<f32>;
@group(0) @binding(2) var<uniform>             u    : U;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let d = gid.x;
  let t = gid.y;
  let h = gid.z;
  if (d >= u.D) { return; }
  out[t * u.n_heads * u.D + h * u.D + d] = heads[h * u.T * u.D + t * u.D + d];
}
`;

// --- add_inplace ---
// a[i] += b[i]. Residual connections.
// bindings: a, b, u{N, rowLen}                 dispatch: min(ceil(N/256), 4096), rows
KERNEL.add_inplace = /* wgsl */ `
struct U { N: u32, rowLen: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<storage, read_write> a: array<f32>;
@group(0) @binding(1) var<storage, read>       b: array<f32>;
@group(0) @binding(2) var<uniform>             u: U;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.y * u.rowLen + gid.x;
  if (gid.x >= u.rowLen || i >= u.N) { return; }
  a[i] = a[i] + b[i];
}
`;

// --- add_bias ---
// y[t, j] += b[j] over y[T, N]: a Linear's bias, added after its matmul.
// Qwen2's q, k and v projections have one; nothing else the kernels run does.
// `b` is f32 in every build (the converters never quantize or halve it).
// bindings: y, b, u{total = T*N, N, rowLen}    dispatch: min(ceil(total/256), 4096), rows
KERNEL.add_bias = /* wgsl */ `
struct U { total: u32, N: u32, rowLen: u32, _p: u32 }
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read>       b: array<f32>;
@group(0) @binding(2) var<uniform>             u: U;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.y * u.rowLen + gid.x;
  if (gid.x >= u.rowLen || i >= u.total) { return; }
  y[i] = y[i] + b[i % u.N];
}
`;

// --- round_f16 ---
// a[i] = a[i] rounded to the nearest f16 value, ties to even, kept as f32.
// Values past ±65504 clamp to it; NaN stays NaN. The same rounding as
// web/f16.js, bit for bit: it is run on the residual stream after every block
// (model.js block()), so rows handed to another peer are already halves and
// a reply is the same however the model is split. Integer ops only, so every
// GPU rounds alike.
// bindings: a, u{N, rowLen}   dispatch: min(ceil(N/256), 4096), rows
KERNEL.round_f16 = /* wgsl */ `
struct U { N: u32, rowLen: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<storage, read_write> a: array<f32>;
@group(0) @binding(1) var<uniform>             u: U;
${RNE16_WGSL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.y * u.rowLen + gid.x;
  if (gid.x >= u.rowLen || i >= u.N) { return; }
  a[i] = rne16(a[i]);
}
`;

// --- copy_f32 ---
// dst[dstOff + i] = src[srcOff + i] for i < N. A copy recorded inside an open
// compute pass, where copyBufferToBuffer is not allowed (speculative-decoding
// snapshots, the MTP head's inputs). Two-dimensional, so N may exceed 65535
// workgroups' worth of 256.
// bindings: src, dst, u{N, rowLen, srcOff, dstOff}   dispatch: min(ceil(N/256), 4096), rows
KERNEL.copy_f32 = /* wgsl */ `
struct U { N: u32, rowLen: u32, srcOff: u32, dstOff: u32 }
@group(0) @binding(0) var<storage, read>       src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform>             u: U;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.y * u.rowLen + gid.x;
  if (gid.x >= u.rowLen || i >= u.N) { return; }
  dst[u.dstOff + i] = src[u.srcOff + i];
}
`;

// --- argmax_rows ---
// ids[idOff + r] = f32(argmax of row r of x[T, N]), the lowest index on a tie
// (as sampling.js's greedy pick). One workgroup per row. Written as f32 so
// gather_embed_nopos can read it as the next step's token: the MTP draft chain
// runs on the GPU without a readback between steps.
// bindings: x, ids, u{N, idOff}                 dispatch: T
const ARGMAX_WG = 256;
KERNEL.argmax_rows = /* wgsl */ `
struct U { N: u32, idOff: u32 }
@group(0) @binding(0) var<storage, read>       x: array<f32>;
@group(0) @binding(1) var<storage, read_write> ids: array<f32>;
@group(0) @binding(2) var<uniform>             u: U;

var<workgroup> bk: array<u32, ${ARGMAX_WG}u>;
var<workgroup> bi: array<u32, ${ARGMAX_WG}u>;

// Monotone f32 -> u32 order key: NaN maps to 0u, below -inf (0x007fffffu),
// and -0.0 shares +0.0's key so ties resolve to the lower index.
fn keyOf(v: f32) -> u32 {
  let b = bitcast<u32>(select(v, 0.0, v == 0.0));
  if ((b & 0x7f800000u) == 0x7f800000u && (b & 0x007fffffu) != 0u) { return 0u; }
  return select(~b, b | 0x80000000u, (b & 0x80000000u) == 0u);
}

@compute @workgroup_size(${ARGMAX_WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let base = wg.x * u.N;
  var bestK = 0u;
  var at = 0xffffffffu;
  for (var i = lid.x; i < u.N; i += ${ARGMAX_WG}u) {
    let k = keyOf(x[base + i]);
    if (k > bestK || (k == bestK && i < at)) { bestK = k; at = i; }
  }
  bk[lid.x] = bestK;
  bi[lid.x] = at;
  workgroupBarrier();
  for (var s = ${ARGMAX_WG}u / 2u; s > 0u; s >>= 1u) {
    if (lid.x < s) {
      let k = bk[lid.x + s];
      let j = bi[lid.x + s];
      if (k > bk[lid.x] || (k == bk[lid.x] && j < bi[lid.x])) { bk[lid.x] = k; bi[lid.x] = j; }
    }
    workgroupBarrier();
  }
  if (lid.x == 0u) { ids[u.idOff + wg.x] = f32(select(bi[0], 0u, bi[0] == 0xffffffffu)); }
}
`;

// --- topk_stage ---
// One stage of the per-row top-M selection (topkRows). Each workgroup loads
// 1024 (value, index) pairs of one row, bitonic-sorts them best first (larger
// value, then lower index) and writes its top M. The first stage reads a
// logits row (index = position); later stages read the pairs the stage before
// wrote. Pairs are vec2<f32> with the index bitcast. Rows are on dispatch y,
// from source row `row0`.
// bindings: src, dst, u{n, M, srcStride, dstStride, row0}   dispatch: ceil(n/1024), rows
export const TOPK_CHUNK = 1024;
export const topkStageSrc = (first) => memoSrc(`topk_stage:${first}`, () => /* wgsl */ `
struct U { n: u32, M: u32, srcStride: u32, dstStride: u32, row0: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read>       src: array<${first ? 'f32' : 'vec2<f32>'}>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec2<f32>>;
@group(0) @binding(2) var<uniform>             u: U;

var<workgroup> sv: array<f32, 1024>;
var<workgroup> sk: array<u32, 1024>;
var<workgroup> si: array<u32, 1024>;

// Monotone f32 -> u32 order key: NaN maps to 1u (below -inf = 0x007fffffu),
// keeping 0u strictly reserved for out-of-range padding (id == 0xffffffffu)
// across all stages. -0.0 shares +0.0's key so ties resolve to the lower index.
fn keyOf(v: f32) -> u32 {
  let b = bitcast<u32>(select(v, 0.0, v == 0.0));
  if ((b & 0x7f800000u) == 0x7f800000u && (b & 0x007fffffu) != 0u) { return 1u; }
  return select(~b, b | 0x80000000u, (b & 0x80000000u) == 0u);
}

fn better(ak: u32, ai: u32, bk: u32, bi: u32) -> bool {
  return ak > bk || (ak == bk && ai < bi);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wg.y;
  let base = wg.x * 1024u;
  for (var t = 0u; t < 4u; t++) {
    let k = lid.x + t * 256u;
    let i = base + k;
    if (i < u.n) {
${first ? `      let v = src[(u.row0 + row) * u.srcStride + i];
      sv[k] = v;
      sk[k] = keyOf(v);
      si[k] = i;` : `      let p = src[row * u.srcStride + i];
      let idx = bitcast<u32>(p.y);
      sv[k] = p.x;
      sk[k] = select(keyOf(p.x), 0u, idx == 0xffffffffu);
      si[k] = idx;`}
    } else {
      // Padding uses key 0u and sentinel id 0xffffffffu so it sorts strictly
      // after every real logit (including NaN at key 1u) in every stage.
      sv[k] = bitcast<f32>(0xff800000u | (u.n & 0u));
      sk[k] = 0u;
      si[k] = 0xffffffffu;
    }
  }
  workgroupBarrier();
  for (var size = 2u; size <= 1024u; size <<= 1u) {
    for (var stride = size >> 1u; stride > 0u; stride >>= 1u) {
      for (var t = 0u; t < 4u; t++) {
        let i = lid.x + t * 256u;
        let l = i ^ stride;
        if (l > i) {
          let up = (i & size) == 0u;
          if (up == better(sk[l], si[l], sk[i], si[i])) {
            let tv = sv[i]; sv[i] = sv[l]; sv[l] = tv;
            let tk = sk[i]; sk[i] = sk[l]; sk[l] = tk;
            let ti = si[i]; si[i] = si[l]; si[l] = ti;
          }
        }
      }
      workgroupBarrier();
    }
  }
  for (var m = lid.x; m < u.M; m += 256u) {
    dst[row * u.dstStride + wg.x * u.M + m] = vec2<f32>(sv[m], bitcast<f32>(si[m]));
  }
}
`);

// --- silu_mul ---
// out[i] = silu(gate[i]) * up[i], silu(z) = z / (1 + exp(-z)).
// Two input buffers and a separate output.
// bindings: gate, up, out, u{N, rowLen}        dispatch: min(ceil(N/256), 4096), rows
KERNEL.silu_mul = /* wgsl */ `
struct U { N: u32, rowLen: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<storage, read>       gate: array<f32>;
@group(0) @binding(1) var<storage, read>       up  : array<f32>;
@group(0) @binding(2) var<storage, read_write> out : array<f32>;
@group(0) @binding(3) var<uniform>             u   : U;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = gid.y * u.rowLen + gid.x;
    if (gid.x >= u.rowLen || n >= u.N) { return; }

    let scale = 1.0 / (1.0 + exp(-gate[n]));
    out[n] = gate[n] * scale * up[n];
}
`;

// --- Gated DeltaNet (Qwen3.8-27B's linear_attention layers) ---
//
// All f32: none of these kernels reads a quantized weight. The matmul-shaped
// tensors (in_proj_*, out_proj) go through matmulNobias. The converter keeps
// the conv1d weight, gate_params (packed A_log/dt_bias) and gated_norm as f32.
// RMSNormGated is rmsnorm followed by silu_mul.

// --- causal_conv1d ---
// out[t,c] = silu(sum_{k=0}^{K-1} weight[c,k] * x[T_past+t-(K-1)+k, c]).
// Out-of-range reads (possible only near absolute position 0) count as 0.
// Depthwise (one filter per channel), with SiLU fused. `x` holds this job's
// rows, indexed from T_past.
//
// The `hist` build also reads a [K-1,C] ring of the rows just before `x`'s
// row 0 (see update_conv_history). A window reaching before this job reads
// `hist[tt - T_past + (K-1)]`. Without `hist`, T_past = 0 and the whole
// sequence is in `x`.
// bindings: x, weight, y, u{T,C,K,T_past}[, hist]   dispatch: ceil(C/64), T, 1
export const causalConv1dSrc = (hasHist = false, dil = 1) =>
    memoSrc(`causal_conv1d:${hasHist}:${dil}`, () => /* wgsl */ `
struct U { T: u32, C: u32, K: u32, T_past: u32 }
@group(0) @binding(0) var<storage, read>       x      : array<f32>;
@group(0) @binding(1) var<storage, read>       weight : array<f32>;
@group(0) @binding(2) var<storage, read_write> y      : array<f32>;
@group(0) @binding(3) var<uniform>             u      : U;
${hasHist ? '@group(0) @binding(4) var<storage, read> hist : array<f32>;' : ''}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let t = gid.y;
    if (c >= u.C || t >= u.T) { return; }

    var acc = 0.0;
    for (var k = 0u; k < u.K; k = k + 1u) {
        // Tap k reads ${dil === 1 ? 'the row (K-1-k) back' : `${dil} rows apart (the PLE conv's dilation)`}.
${hasHist ? `        // With hist, x holds this job's [T, C] rows starting at row 0 and hist
        // holds the (K-1)*dil rows immediately preceding x[0].
        let rel = i32(t) - i32((u.K - 1u - k) * ${dil}u);
        if (rel >= 0) {
            acc = acc + weight[c * u.K + k] * x[u32(rel) * u.C + c];
        } else {
            let hi = rel + i32((u.K - 1u) * ${dil}u);
            acc = acc + weight[c * u.K + k] * hist[u32(hi) * u.C + c];
        }` : `        let tt = i32(u.T_past + t) - i32((u.K - 1u - k) * ${dil}u);
        if (tt >= 0) {
            acc = acc + weight[c * u.K + k] * x[u32(tt) * u.C + c];
        }`}
    }
    let s = 1.0 / (1.0 + exp(-acc));
    y[t * u.C + c] = acc * s;
}
`);
KERNEL.causal_conv1d = causalConv1dSrc(false);

// --- update_conv_history ---
// Advances causal_conv1d's [K-1,C] history ring in place past a chunk of
// `T_new` rows (the buffer causal_conv1d just read as `x`), so the next call's
// window includes this chunk's tail. One invocation per channel, writing only
// its own column, so no barrier is needed.
//
// new_hist[r] (r in [0,K-2]) is row (T_new-(K-1)+r) of [old_hist ++ newRows].
// Negative rows come from the old ring, the rest from this chunk. The rows are
// staged in a private array because the ring's read and write ranges overlap.
//
// The array length must be a compile-time constant. CONV_HIST_MAX bounds K-1
// (Qwen3.8-27B's K is 4).
// bindings: hist[(K-1)*C], newRows[T_new*C], u{T_new,C,Kh}
// dispatch: ceil(C/64), 1, 1
const CONV_HIST_MAX = 63;

KERNEL.update_conv_history = /* wgsl */ `
struct U { T_new: u32, C: u32, Kh: u32 }
@group(0) @binding(0) var<storage, read_write> hist    : array<f32>;
@group(0) @binding(1) var<storage, read>       newRows : array<f32>;
@group(0) @binding(2) var<uniform>             u       : U;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= u.C) { return; }

    var tmp: array<f32, ${CONV_HIST_MAX}u>;
    for (var r = 0u; r < u.Kh; r = r + 1u) {
        let logical = i32(u.T_new) - i32(u.Kh) + i32(r);
        if (logical < 0) {
            // In the old ring at row i = T_new + r, from solving
            // i - Kh = logical.
            tmp[r] = hist[u32(i32(u.T_new) + i32(r)) * u.C + c];
        } else {
            tmp[r] = newRows[u32(logical) * u.C + c];
        }
    }
    for (var r = 0u; r < u.Kh; r = r + 1u) {
        hist[r * u.C + c] = tmp[r];
    }
}
`;

// --- l2norm_heads ---
// y[t, srcHead*group+g, :] = x[t,srcHead,:] * rsqrt(sum(x^2) + 1e-6), for g in
// 0..group. This is a sum, not a mean, so it differs from rmsnorm. `group`
// applies Gated DeltaNet's repeat_interleave (query/key have fewer heads than
// value) in the same pass. group=1 is a plain per-head L2 norm.
// bindings: x, y, u{T,srcHeads,D,group}        dispatch: T*srcHeads, 1, 1
const L2_WG = 256;

KERNEL.l2norm_heads = /* wgsl */ `
struct U { T: u32, srcHeads: u32, D: u32, group: u32 }
@group(0) @binding(0) var<storage, read>       x : array<f32>;
@group(0) @binding(1) var<storage, read_write> y : array<f32>;
@group(0) @binding(2) var<uniform>             u : U;

var<workgroup> partial: array<f32, ${L2_WG}u>;

@compute @workgroup_size(${L2_WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let row  = wg.x;
    let rows = u.T * u.srcHeads;
    let live = row < rows;
    let t    = row / u.srcHeads;
    let sh   = row % u.srcHeads;
    let base = row * u.D;

    var ss = 0.0;
    if (live) {
        for (var d = lid.x; d < u.D; d += ${L2_WG}u) {
            let v = x[base + d];
            ss += v * v;
        }
    }
    partial[lid.x] = ss;
    workgroupBarrier();

    for (var s = ${L2_WG}u / 2u; s > 0u; s >>= 1u) {
        if (lid.x < s) { partial[lid.x] += partial[lid.x + s]; }
        workgroupBarrier();
    }

    let scale = 1.0 / sqrt(partial[0] + 1e-6);
    if (live) {
        let dstHeads = u.srcHeads * u.group;
        for (var g = 0u; g < u.group; g = g + 1u) {
            let dstBase = (t * dstHeads + sh * u.group + g) * u.D;
            for (var d = lid.x; d < u.D; d += ${L2_WG}u) {
                y[dstBase + d] = x[base + d] * scale;
            }
        }
    }
}
`;

// --- gated_delta_net_step ---
// Gated DeltaNet's recurrence, on a persistent state buffer S[heads,Dk,Dv]
// (zero for a new session). One dispatch advances the state through nT
// consecutive tokens [t0, t0+nT): decode passes nT=1, prefill the whole chunk.
//
// Per head and token the reference (torch_recurrent_gated_delta_rule) is
//     S      = g·S
//     kv[v]  = Σ_k S[k][v]·k[k]
//     delta  = (v_in[v] − kv[v])·beta
//     S[k][v] += k[k]·delta[v]
//     out[v] = qScale·Σ_k S_new[k][v]·q[k]
// Since S_new = g·S + k⊗delta, the readout is
//     out[v] = qScale·( Σ_k (g·S)[k][v]·q[k] + delta[v]·(k·q) ),
// so one pass over the old state per token gives everything: per column, two
// dot products over k (kv, qo), plus the per-head scalar k·q. The update is
// then written from values already in registers.
//
// Work split: one workgroup per (head, tile of TV value-columns), with KS
// k-groups × TV columns = 256 threads. Each thread owns one column and ROWS =
// ceil(Dk/KS) rows of it, held in a private array for the whole dispatch, so
// the state is read from VRAM once and written once per dispatch. Loads are
// coalesced: a k-group's TV threads read TV consecutive vv for the same kk.
// The per-column dot products are reduced across the KS k-groups through
// workgroup memory. That memory is double-buffered on token parity, so one
// barrier per token is enough: a writer of buffer b at token t+2 has passed
// the t+1 barrier, which no reader of buffer b from token t reaches before
// finishing its reads. Each workgroup owns a disjoint slice of S.
//
// Every thread reaches every barrier. Out-of-range lanes (vv ≥ Dv, kk ≥ Dk,
// which occur only when Dk/Dv are not multiples of the tile, e.g. the unit
// test's 5×7) compute on zeros and skip their writes.
//
// The gates (g, beta) are computed inline on every call from the raw
// projections and per-head params, as in the reference forward. A_log and
// dt_bias are packed into one params[2*heads] buffer (A_log at [0,heads),
// dt_bias at [heads,2*heads)), so the kernel needs 8 storage bindings, the
// per-stage minimum WebGPU guarantees. An adapter limited to 8 fails a
// pipeline with 9 without an error and corrupts the submission.
//
// Dk/Dv are constants in the source (they are fixed per checkpoint), so ROWS
// is a compile-time bound and the row array stays in registers. The tile
// shape is tunable: {kSplit 8, tileV 32} gives 192 workgroups × 16 registers
// at 48×128×128; {4, 64} would give 96 × 32.
// bindings: q,k[T*heads*Dk], v[T*heads*Dv], a_raw,b_raw[T*heads],
// params[2*heads] (A_log then dt_bias), S[heads*Dk*Dv] (persistent,
// read_write), out[T*heads*Dv], u{t0,nT,heads,_}
// dispatch: ceil(Dv/tileV), heads, 1
export const GDN_TILE = { kSplit: 8, tileV: 32 };

export const gdnStepSrc = (Dk, Dv, { kSplit = GDN_TILE.kSplit, tileV = GDN_TILE.tileV } = {}) =>
    memoSrc(`gdn_step:${Dk}:${Dv}:${kSplit}:${tileV}`, () => {
        const ROWS = Math.ceil(Dk / kSplit);
        const WG   = kSplit * tileV;
        return /* wgsl */ `
struct U { t0: u32, nT: u32, heads: u32, _pad: u32 }
@group(0) @binding(0)  var<storage, read>       q      : array<f32>;
@group(0) @binding(1)  var<storage, read>       k      : array<f32>;
@group(0) @binding(2)  var<storage, read>       v      : array<f32>;
@group(0) @binding(3)  var<storage, read>       a_raw  : array<f32>;
@group(0) @binding(4)  var<storage, read>       b_raw  : array<f32>;
@group(0) @binding(5)  var<storage, read>       params : array<f32>;
@group(0) @binding(6)  var<storage, read_write> S      : array<f32>;
@group(0) @binding(7)  var<storage, read_write> out    : array<f32>;
@group(0) @binding(8)  var<uniform>             u      : U;

const DK   = ${Dk}u;
const DV   = ${Dv}u;
const KS   = ${kSplit}u;
const TV   = ${tileV}u;
const ROWS = ${ROWS}u;

// Partial dot products per (k-group, column), in two copies indexed by token
// parity. pkq is per k-group only, since k·q is the same for every column.
var<workgroup> pkv: array<f32, ${2 * kSplit * tileV}u>;
var<workgroup> pqo: array<f32, ${2 * kSplit * tileV}u>;
var<workgroup> pkq: array<f32, ${2 * kSplit}u>;

@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let h    = wg.y;
    let col  = lid.x % TV;
    let kg   = lid.x / TV;
    let vv   = wg.x * TV + col;
    let live = vv < DV;
    let vvc  = min(vv, DV - 1u);           // clamped index for out-of-range lanes' reads
    let k0   = kg * ROWS;

    // torch_recurrent_gated_delta_rule scales Q by 1/sqrt(Dk) after L2-norm.
    // Q is used only in the readout, so the scale is applied there.
    let qScale = inverseSqrt(f32(DK));
    let sBase  = h * DK * DV;

    var s: array<f32, ROWS>;
    for (var i = 0u; i < ROWS; i = i + 1u) {
        let kk = k0 + i;
        // select() evaluates both arms, so out-of-range lanes read a clamped
        // in-range cell and discard it.
        s[i] = select(0.0, S[sBase + min(kk, DK - 1u) * DV + vvc], live && kk < DK);
    }

    for (var t = u.t0; t < u.t0 + u.nT; t = t + 1u) {
        let a = a_raw[t * u.heads + h] + params[u.heads + h];
        // softplus(a) = log(1+exp(a)). Uniform branch avoids eager evaluation
        // overflow of exp(a) / exp(-a) for |a| > 88.72.
        var sp: f32;
        if (a > 20.0) { sp = a + log(1.0 + exp(-a)); }
        else          { sp = log(1.0 + exp(a)); }
        let g    = exp(-exp(params[h]) * sp);
        let beta = 1.0 / (1.0 + exp(-b_raw[t * u.heads + h]));

        let qBase = (t * u.heads + h) * DK;
        let vBase = (t * u.heads + h) * DV;
        let buf   = ((t - u.t0) & 1u) * KS;

        // Decay this thread's rows, then add its share of the three dot products.
        var kv = 0.0;
        var qo = 0.0;
        var kq = 0.0;
        for (var i = 0u; i < ROWS; i = i + 1u) {
            let kk = k0 + i;
            if (kk < DK) {
                let ki = k[qBase + kk];
                let qi = q[qBase + kk];
                s[i] = s[i] * g;
                kv = kv + s[i] * ki;
                qo = qo + s[i] * qi;
                kq = kq + ki * qi;
            }
        }
        pkv[(buf + kg) * TV + col] = kv;
        pqo[(buf + kg) * TV + col] = qo;
        if (col == 0u) { pkq[buf + kg] = kq; }
        workgroupBarrier();

        var kvT = 0.0;
        var qoT = 0.0;
        var kqT = 0.0;
        for (var j = 0u; j < KS; j = j + 1u) {
            kvT = kvT + pkv[(buf + j) * TV + col];
            qoT = qoT + pqo[(buf + j) * TV + col];
            kqT = kqT + pkq[buf + j];
        }
        let delta = (v[vBase + vvc] - kvT) * beta;

        for (var i = 0u; i < ROWS; i = i + 1u) {
            let kk = k0 + i;
            if (kk < DK) { s[i] = s[i] + k[qBase + kk] * delta; }
        }
        if (kg == 0u && live) {
            out[vBase + vv] = (qoT + delta * kqT) * qScale;
        }
    }

    for (var i = 0u; i < ROWS; i = i + 1u) {
        let kk = k0 + i;
        if (live && kk < DK) { S[sBase + kk * DV + vv] = s[i]; }
    }
}
`;
    });
KERNEL.gated_delta_net_step = gdnStepSrc(128, 128);

// --- sigmoid_mul ---
// out[i] = sigmoid(gate[i]) * a[i]: Qwen's attention output gate
// (`attn_output * torch.sigmoid(gate)`, before o_proj). The buffers are
// flattened.
// bindings: gate, a, out, u{N, rowLen}         dispatch: min(ceil(N/256), 4096), rows
KERNEL.sigmoid_mul = /* wgsl */ `
struct U { N: u32, rowLen: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<storage, read>       gate: array<f32>;
@group(0) @binding(1) var<storage, read>       a   : array<f32>;
@group(0) @binding(2) var<storage, read_write> out : array<f32>;
@group(0) @binding(3) var<uniform>             u   : U;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = gid.y * u.rowLen + gid.x;
    if (gid.x >= u.rowLen || n >= u.N) { return; }
    let s = 1.0 / (1.0 + exp(-gate[n]));
    out[n] = s * a[n];
}
`;

// --- MoE FFN (Qwen3-MoE / Qwen3-Next / Qwen4 mixture-of-experts layers) ---
//
// The routed MLP replaces the dense SwiGLU on a MoE layer: a router scores
// `nExp` experts per row, the top K run, and their outputs are combined with
// the router's weights (docs/model.md, MoE FFN). The shared expert, when the
// checkpoint has one, is a dense SwiGLU over the same input and goes through
// matmulNobias like any other projection; only the routed experts need
// kernels of their own, because which rows of the expert tables a row reads
// depends on that row's routing.
//
// Expert weights are stacked: gate/up are [nExp*inter, H] and down is
// [nExp*H, inter], expert `e` owning rows [e*inter, (e+1)*inter) (or [e*H,
// (e+1)*H)). The kernels index them through `sel`, so the same compiled
// source serves a resident model (sel holds expert ids, the buffers hold all
// nExp experts) and an offloaded one (sel holds pool slot ids, the buffers
// hold P slots). Only the base address a copy wrote changes, never the
// arithmetic — which is what keeps an offloaded peer's bits the resident
// peer's.
//
// Every kernel is per-row work: a (row, slot, column) output has the same
// lane split, accumulation expression and reduction tree at any batch width,
// so a batched row gets the bits a one-row call gives, as the matmul GEMVs
// guarantee (docs/model.md, Matching plain decoding row by row).

// --- moe_route ---
// Per row of logits: pick the top K experts and their combine weights.
//
//   sel[row*K + k]   the k-th expert, by (logit desc, index asc)
//   selw[row*K + k]  norm = 1: exp(l_k - l_0) / sum over the K picked
//                    norm = 0: exp(l_k - max) / sum over all nExp (softmax)
//
// Ranking is order-total via a u32 sort key (sign-flipped IEEE bits), so a
// tie between equal logits — including +0/-0, which share a key — always
// resolves to the lower expert id, on every GPU, at any batch width. A NaN
// logit keys to 0, below every real value. The two weight modes are HF's
// norm_topk_prob: softmax-then-renormalise-over-the-picked is computed as
// exp(l_k - l_0) over the picked sum, which is the same value with the
// numerics fixed to the row's own K logits.
//
// `stride` is the logits row stride: nExp, plus trailing columns the router
// matmul also produced that routing must ignore (a shared-expert gate row).
// bindings: logits, sel, selw, u{T, nExp, K, stride, norm}    dispatch: T
const ROUTE_WG = 256;
export const MOE_EXPERTS_MAX = 1024;
export const moeRouteSrc = (norm) => memoSrc(`moe_route:${norm}`, () => /* wgsl */ `
struct U { T: u32, nExp: u32, K: u32, stride: u32, norm: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read>       logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> sel:    array<u32>;
@group(0) @binding(2) var<storage, read_write> selw:   array<f32>;
@group(0) @binding(3) var<uniform>             u:      U;

// Keys of every expert's logit; a picked expert's key is zeroed so the next
// round skips it. 0 is below every real logit's key (even -inf's), so a
// zeroed entry can never win a later round.
var<workgroup> keys: array<u32, ${MOE_EXPERTS_MAX}u>;
var<workgroup> rv: array<u32, ${ROUTE_WG}u>;
var<workgroup> ri: array<u32, ${ROUTE_WG}u>;
var<workgroup> red: array<f32, ${ROUTE_WG}u>;

// Monotone f32 -> u32: compare(key(a), key(b)) == compare(a, b) for every
// non-NaN pair. -0 maps to +0's key first, so the two tie (and the index
// decides), as a CPU float compare would. NaN maps to 1u (below -inf =
// 0x007fffffu), keeping 0u strictly reserved as the already-picked tombstone.
fn keyOf(v: f32) -> u32 {
    var b = bitcast<u32>(select(v, 0.0, v == 0.0));
    if ((b & 0x7f800000u) == 0x7f800000u && (b & 0x007fffffu) != 0u) { return 1u; }
    return select(~b, b | 0x80000000u, (b & 0x80000000u) == 0u);
}

@compute @workgroup_size(${ROUTE_WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
    let base = row * u.stride;
    let t = lid.x;

    for (var i = t; i < u.nExp; i += ${ROUTE_WG}u) {
        keys[i] = keyOf(logits[base + i]);
    }
    workgroupBarrier();

    // K rounds of argmax over the keys. Each thread scans its strided slice
    // (higher key wins, lower index breaks ties), then a fixed tree reduces
    // the ${ROUTE_WG} candidates. The shapes depend only on nExp, so a row's
    // selection is the same in any batch.
    for (var k = 0u; k < u.K; k++) {
        var bestK = 0u;
        var bestI = 0xffffffffu;
        for (var i = t; i < u.nExp; i += ${ROUTE_WG}u) {
            let kk = keys[i];
            if (kk > 0u && (kk > bestK || (kk == bestK && i < bestI))) { bestK = kk; bestI = i; }
        }
        rv[t] = bestK;
        ri[t] = bestI;
        workgroupBarrier();
        for (var s = ${ROUTE_WG}u / 2u; s > 0u; s >>= 1u) {
            if (t < s) {
                let ov = rv[t + s];
                let oi = ri[t + s];
                if (ov > rv[t] || (ov == rv[t] && oi < ri[t])) { rv[t] = ov; ri[t] = oi; }
            }
            workgroupBarrier();
        }
        if (t == 0u) {
            sel[row * u.K + k] = ri[0];
            keys[ri[0]] = 0u;
        }
        workgroupBarrier();
    }

    // Weights. The picked sum runs in slot order on one thread (K is small),
    // so the bits do not depend on the workgroup size.
    let top = logits[base + sel[row * u.K]];
${norm ? `
    if (t == 0u) {
        var sum = 0.0;
        for (var k = 0u; k < u.K; k++) {
            sum += exp(logits[base + sel[row * u.K + k]] - top);
        }
        for (var k = 0u; k < u.K; k++) {
            selw[row * u.K + k] = exp(logits[base + sel[row * u.K + k]] - top) / sum;
        }
    }
` : `
    // Full softmax over all nExp: strided per-thread partials, then the same
    // fixed tree as the argmax. The top expert's logit is the true max.
    var part = 0.0;
    for (var i = t; i < u.nExp; i += ${ROUTE_WG}u) {
        part += exp(logits[base + i] - top);
    }
    red[t] = part;
    workgroupBarrier();
    for (var s = ${ROUTE_WG}u / 2u; s > 0u; s >>= 1u) {
        if (t < s) { red[t] += red[t + s]; }
        workgroupBarrier();
    }
    if (t == 0u) {
        for (var k = 0u; k < u.K; k++) {
            selw[row * u.K + k] = exp(logits[base + sel[row * u.K + k]] - top) / red[0];
        }
    }
`}
}
`);

// --- moe_gus ---
// The gate/up half of each routed expert, SiLU fused:
//
//   h[(row*K + slot) * inter + col] = silu(x[row] . gate_e[col]) * (x[row] . up_e[col])
//   with e = sel[row*K + slot]
//
// One workgroup per (pair of row and slot, group of columns), with the
// GEMV's lane split: LANES threads share a column, adjacent lanes read
// adjacent addresses of the expert's row. Both dot products accumulate in the
// loop, so each weight row is read once.
// bindings: x, gate, up, sel, h, u{T, H, K, inter}
// dispatch: ceil(inter/COLS), T*K
const MOE_LANES = 32, MOE_COLS = 8;
export const moeGusSrc = () => memoSrc('moe_gus', () => /* wgsl */ `
struct U { T: u32, H: u32, K: u32, inter: u32 }
@group(0) @binding(0) var<storage, read>       X:    array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       G:    array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       P:    array<vec4<f32>>;
@group(0) @binding(3) var<storage, read>       sel:  array<u32>;
@group(0) @binding(4) var<storage, read_write> h:    array<f32>;
@group(0) @binding(5) var<uniform>             u:    U;

var<workgroup> redG: array<f32, ${MOE_LANES * MOE_COLS}u>;
var<workgroup> redU: array<f32, ${MOE_LANES * MOE_COLS}u>;

@compute @workgroup_size(${MOE_LANES * MOE_COLS})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let lane = tid % ${MOE_LANES}u;
    let col = wg.x * ${MOE_COLS}u + tid / ${MOE_LANES}u;
    let pair = wg.y;
    let row = pair / u.K;
    let e = sel[pair];
    let live = col < u.inter;

    var accG = 0.0;
    var accU = 0.0;
    if (live) {
        let K4 = u.H / 4u;
        let xBase = row * K4;
        let wBase = (e * u.inter + col) * K4;
        for (var i = lane; i < K4; i += ${MOE_LANES}u) {
            let xv = X[xBase + i];
            accG += dot(xv, G[wBase + i]);
            accU += dot(xv, P[wBase + i]);
        }
    }

    redG[tid] = accG;
    redU[tid] = accU;
    workgroupBarrier();
    for (var s = ${MOE_LANES}u / 2u; s > 0u; s >>= 1u) {
        if (lane < s) { redG[tid] += redG[tid + s]; redU[tid] += redU[tid + s]; }
        workgroupBarrier();
    }

    if (lane == 0u && live) {
        let g = redG[tid];
        h[pair * u.inter + col] = g / (1.0 + exp(-g)) * redU[tid];
    }
}
`);

// moe_gus over q8 expert weights: the GEMV's quantization-group lane layout
// (matmulGemvQ8Src), one group's words per lane set, the scale applied to
// each group's dot product. Scales are stacked like the weights: expert e's
// row r uses GS/PS[(e*inter + r) * nGroup + g].
// bindings: x, gate, gateScales, up, upScales, sel, h, u{T, H, K, inter}
// dispatch: ceil(inter/COLS), T*K
export const moeGusQ8Src = (group) => memoSrc(`moe_gus_q8:${group}`, () => {
    const LANES = group / 4;
    const COLS = Math.max(1, Math.floor(256 / LANES));
    const WG = LANES * COLS;
    return /* wgsl */ `
struct U { T: u32, H: u32, K: u32, inter: u32 }
@group(0) @binding(0) var<storage, read>       X:   array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       G:   array<u32>;
@group(0) @binding(2) var<storage, read>       GS:  array<f32>;
@group(0) @binding(3) var<storage, read>       P:   array<u32>;
@group(0) @binding(4) var<storage, read>       PS:  array<f32>;
@group(0) @binding(5) var<storage, read>       sel: array<u32>;
@group(0) @binding(6) var<storage, read_write> h:   array<f32>;
@group(0) @binding(7) var<uniform>             u:   U;

var<workgroup> redG: array<f32, ${WG}u>;
var<workgroup> redU: array<f32, ${WG}u>;

@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let lane = tid % ${LANES}u;
    let col = wg.x * ${COLS}u + tid / ${LANES}u;
    let pair = wg.y;
    let row = pair / u.K;
    let e = sel[pair];
    let live = col < u.inter;

    let K4 = u.H / 4u;
    let nGroup = (u.H + ${group}u - 1u) / ${group}u;

    var accG = 0.0;
    var accU = 0.0;
    if (live) {
        let xBase = row * K4;
        let wBase = (e * u.inter + col) * K4;
        let sBase = (e * u.inter + col) * nGroup;
        for (var g = 0u; g < nGroup; g++) {
            let idx = g * ${LANES}u + lane;
            if (idx < K4) {
                let xv = X[xBase + idx];
                accG += GS[sBase + g] * dot(xv, vec4<f32>(unpack4xI8(G[wBase + idx])));
                accU += PS[sBase + g] * dot(xv, vec4<f32>(unpack4xI8(P[wBase + idx])));
            }
        }
    }

    redG[tid] = accG;
    redU[tid] = accU;
    workgroupBarrier();
    for (var s = ${LANES}u / 2u; s > 0u; s >>= 1u) {
        if (lane < s) { redG[tid] += redG[tid + s]; redU[tid] += redU[tid + s]; }
        workgroupBarrier();
    }

    if (lane == 0u && live) {
        let g = redG[tid];
        h[pair * u.inter + col] = g / (1.0 + exp(-g)) * redU[tid];
    }
}
`;
});

// --- moe_dnc ---
// The down projection of every routed expert, the weighted combine, and the
// residual add, in one dispatch:
//
//   x[row*H + col] += sum over slots k (in slot order) of
//                     selw[row*K + k] * (h[row*K + k] . down_e[col])
//
// Slots run in a uniform sequential loop, each dot with the GEMV lane split
// and a fixed tree, and one f32 accumulator per (row, col) — the combine
// order is the selection order, always, so the bits never depend on batch
// width or on where the expert weights live.
// bindings: h, down, sel, selw, x, u{T, H, K, inter}
// dispatch: ceil(H/COLS), T
export const moeDncSrc = () => memoSrc('moe_dnc', () => /* wgsl */ `
struct U { T: u32, H: u32, K: u32, inter: u32 }
@group(0) @binding(0) var<storage, read>       h:    array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       D:    array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       sel:  array<u32>;
@group(0) @binding(3) var<storage, read>       selw: array<f32>;
@group(0) @binding(4) var<storage, read_write> x:    array<f32>;
@group(0) @binding(5) var<uniform>             u:    U;

var<workgroup> red: array<f32, ${MOE_LANES * MOE_COLS}u>;

@compute @workgroup_size(${MOE_LANES * MOE_COLS})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let lane = tid % ${MOE_LANES}u;
    let col = wg.x * ${MOE_COLS}u + tid / ${MOE_LANES}u;
    let row = wg.y;
    let live = col < u.H;
    let colBase = tid - lane;

    var acc = 0.0;
    for (var k = 0u; k < u.K; k++) {
        let e = sel[row * u.K + k];
        var dotv = 0.0;
        if (live) {
            let K4 = u.inter / 4u;
            let hBase = (row * u.K + k) * K4;
            let wBase = (e * u.H + col) * K4;
            for (var i = lane; i < K4; i += ${MOE_LANES}u) {
                dotv += dot(h[hBase + i], D[wBase + i]);
            }
        }
        red[tid] = dotv;
        workgroupBarrier();
        for (var s = ${MOE_LANES}u / 2u; s > 0u; s >>= 1u) {
            if (lane < s) { red[tid] += red[tid + s]; }
            workgroupBarrier();
        }
        acc += selw[row * u.K + k] * red[colBase];
        workgroupBarrier();
    }

    if (lane == 0u && live) { x[row * u.H + col] += acc; }
}
`);

// moe_dnc over q8 expert weights. Group scales apply per group's dot product,
// inside each slot's reduction.
// bindings: h, down, downScales, sel, selw, x, u{T, H, K, inter}
// dispatch: ceil(H/COLS), T
export const moeDncQ8Src = (group) => memoSrc(`moe_dnc_q8:${group}`, () => {
    const LANES = group / 4;
    const COLS = Math.max(1, Math.floor(256 / LANES));
    const WG = LANES * COLS;
    return /* wgsl */ `
struct U { T: u32, H: u32, K: u32, inter: u32 }
@group(0) @binding(0) var<storage, read>       h:    array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       D:    array<u32>;
@group(0) @binding(2) var<storage, read>       DS:   array<f32>;
@group(0) @binding(3) var<storage, read>       sel:  array<u32>;
@group(0) @binding(4) var<storage, read>       selw: array<f32>;
@group(0) @binding(5) var<storage, read_write> x:    array<f32>;
@group(0) @binding(6) var<uniform>             u:    U;

var<workgroup> red: array<f32, ${WG}u>;

@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let lane = tid % ${LANES}u;
    let col = wg.x * ${COLS}u + tid / ${LANES}u;
    let row = wg.y;
    let live = col < u.H;
    let colBase = tid - lane;

    let K4 = u.inter / 4u;
    let nGroup = (u.inter + ${group}u - 1u) / ${group}u;

    var acc = 0.0;
    for (var k = 0u; k < u.K; k++) {
        let e = sel[row * u.K + k];
        var dotv = 0.0;
        if (live) {
            let hBase = (row * u.K + k) * K4;
            let wBase = (e * u.H + col) * K4;
            let sBase = (e * u.H + col) * nGroup;
            for (var g = 0u; g < nGroup; g++) {
                let idx = g * ${LANES}u + lane;
                if (idx < K4) {
                    dotv += DS[sBase + g] * dot(h[hBase + idx], vec4<f32>(unpack4xI8(D[wBase + idx])));
                }
            }
        }
        red[tid] = dotv;
        workgroupBarrier();
        for (var s = ${LANES}u / 2u; s > 0u; s >>= 1u) {
            if (lane < s) { red[tid] += red[tid + s]; }
            workgroupBarrier();
        }
        acc += selw[row * u.K + k] * red[colBase];
        workgroupBarrier();
    }

    if (lane == 0u && live) { x[row * u.H + col] += acc; }
}
`;
});

// --- sigmoid_scale_add ---
// out[t*H + i] += sigmoid(g[t*stride + off]) * y[t*H + i]: the shared
// expert's per-row gate (Qwen3-Next's sigmoid(shared_expert_gate . h)). The
// gate logit is a column of the router's output, so `stride`/`off` address it
// there and no separate matmul runs.
// bindings: g, y, out, u{T, H, stride, off, rowLen}   dispatch: min(ceil(T*H/256), 4096), rows
KERNEL.sigmoid_scale_add = /* wgsl */ `
struct U { T: u32, H: u32, stride: u32, off: u32, rowLen: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read>       g:   array<f32>;
@group(0) @binding(1) var<storage, read>       y:   array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform>             u:   U;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = gid.y * u.rowLen + gid.x;
    if (gid.x >= u.rowLen || n >= u.T * u.H) { return; }
    let t = n / u.H;
    let s = 1.0 / (1.0 + exp(-g[t * u.stride + u.off]));
    out[n] += s * y[n];
}
`;

// --- 4. Ops: one wrapper per kernel ---
//
// Every wrapper takes (device, pass, ...buffers, ...dims), records a dispatch
// on `pass`, and returns nothing. The caller allocates outputs with
// makeStorage().

// Y[M,N] = X[M,K] @ W[N,K]^T
//
// Picks the build from M: GEMV for one row, the batched GEMV for up to
// GEMV_ROWS_MAX rows, tiled otherwise. The GEMV builds give each row the same
// bits; the tiled build agrees with them to f32 rounding. kernels.test.js
// checks all three against the same CPU reference.
export function matmulNobias(device, pass, X, W, Y, M, K, N) {
    const gemv = M === 1;
    const rows = M > 1 && M <= GEMV_ROWS_MAX;
    const q8 = q8Of(W);
    // The profile name uses K→N, since the kernel does not know which
    // projection it is. The shape distinguishes gate/up, down, the attention
    // projections and the LM head.
    const name = pass.prof && `matmul ${q8 ? 'q8' : isF16(W) ? 'f16' : 'f32'}`
        + `${gemv ? '' : rows ? ` rows${M}` : ' tiled'} ${K}→${N}`;

    // Three weight formats and three shapes. Each combination is a separate
    // compiled source, not a branch in the shader.
    if (q8) {
        if (K % 4 !== 0) {
            throw new RangeError(`matmulNobias q8: K (${K}) must be a multiple of 4`);
        }
        // Past 8 rows, the kernel that stages X in workgroup memory.
        const R = gemvRows(M);
        const many = rows && M > 8 && rowsQ8Fits(q8.group, R);
        const p  = getPipeline(device, gemv ? matmulGemvQ8Src(q8.group)
                                     : many ? matmulRowsQ8Src(q8.group, R)
                                     : rows ? matmulGemvRowsQ8Src(q8.group, R)
                                            : matmulTiledQ8Src(q8.group));
        const u  = uniform(device, u4(M, K, N));
        const bg = bind(device, p, [X, W, Y, u, q8.scales]);
        // The q8 GEMV covers one quantization group with one lane-group, so
        // its columns per workgroup depend on the group size.
        const cols = Math.max(1, Math.floor(256 / (q8.group / 4)));
        if (gemv) dispatch(pass, p, bg, Math.ceil(N / cols), M, 1, name);
        else if (rows) dispatch(pass, p, bg, Math.ceil(N / (many ? cols : cols * gemvRowsQ8Cols(R))), 1, 1, name);
        else dispatch(pass, p, bg, Math.ceil(N / TILE_N), Math.ceil(M / TILE_M), 1, name);
        return;
    }

    // vec4 whenever K is a multiple of 4, which holds for every real checkpoint.
    const p  = getPipeline(device, gemv ? matmulGemvSrc(isF16(W), K % 4 === 0)
                                 : rows ? matmulGemvRowsSrc(isF16(W), K % 4 === 0, gemvRows(M))
                                        : matmulTiledSrc(isF16(W)));
    const u  = uniform(device, u4(M, K, N));
    const bg = bind(device, p, [X, W, Y, u]);
    if (gemv) dispatch(pass, p, bg, Math.ceil(N / GEMV_COLS), M, 1, name);
    else if (rows) dispatch(pass, p, bg, Math.ceil(N / GEMV_COLS), 1, 1, name);
    else dispatch(pass, p, bg, Math.ceil(N / TILE_N), Math.ceil(M / TILE_M), 1, name);
}

// out[T,H] = wte[ids[t]]
export function gatherEmbedNoPos(device, pass, ids, wte, out, T, H) {
    const q8 = q8Of(wte);
    const p  = getPipeline(device, q8 ? gatherEmbedNoPosQ8Src(q8.group)
                                      : gatherEmbedNoPosSrc(isF16(wte)));
    const u  = uniform(device, u4(T, H));
    const bg = bind(device, p, q8 ? [ids, wte, out, u, q8.scales] : [ids, wte, out, u]);
    dispatch(pass, p, bg, Math.ceil(H / 64), T, 1, 'gather_embed');
}

// Compute a 2D workgroup grid covering `N` items (wgSize threads per workgroup)
// without exceeding WebGPU's 65,535 maxComputeWorkgroupsPerDimension limit.
const WG_X_MAX = 4096;
function dispatch2D(N, wgSize = 256) {
    const totalWg = Math.ceil(N / wgSize);
    const wgX = Math.min(totalWg, WG_X_MAX);
    const wgY = Math.ceil(totalWg / wgX);
    return { wgX, wgY, rowLen: wgX * wgSize };
}

// y[T,H] = rmsnorm(x[T,H]) * weight[H]
export function rmsnorm(device, pass, x, weight, y, T, H, eps = DIMS.rms_eps) {
    if (T === 0) return;
    const wgX = Math.min(T, WG_X_MAX);
    const wgY = Math.ceil(T / wgX);
    const p  = getPipeline(device, rmsnormSrc(eps, isF16(weight)));
    const u  = uniform(device, u4(T, H, wgX));
    const bg = bind(device, p, [x, weight, y, u]);
    dispatch(pass, p, bg, wgX, wgY, 1, pass.prof && `rmsnorm ${H}`);
}

// src[T, nHeads*D] → dst[nHeads, T, D]
export function reshapeHeads(device, pass, src, dst, T, nHeads, D) {
    const p  = getPipeline(device, KERNEL.reshape_heads);
    const u  = uniform(device, u4(T, nHeads, D));
    const bg = bind(device, p, [src, dst, u]);
    dispatch(pass, p, bg, Math.ceil(D / 64), T, nHeads, 'reshape_heads');
}

// The page table for a non-paged buffer: one page, physical page 0, so every
// address in the cache kernels reduces to the contiguous one. One shared
// buffer per device, so bind groups stay cacheable.
//
// `pages = null` means the buffer is one dense run of rows: Q, and every cache
// from makeCache().
const onePageCache = new WeakMap();
export function onePage(device) {
    let buf = onePageCache.get(device);
    if (!buf) onePageCache.set(device, buf = uploadU32(device, new Uint32Array([0])));
    return buf;
}

// u32 words in one KV row (one token, one KV head): D/4 of int8, then one
// f32 scale per min(32, D) values. See store_kv; split.js's kvRowBytes() is
// n_kv rows of this, in bytes.
export const kvRowWords = (D) => D / 4 + D / Math.min(32, D);

// src[T_new, nKV*D] → the int8 cache at time offset T_past. `rope` is
// { theta, scaling, rotDim } for K and null for V.
export function storeKV(device, pass, src, cache, T_new, T_past, pageTokens, nKV, D,
                        rope = null, pages = null) {
    const n   = T_new * nKV * (D / Math.min(32, D));
    if (n === 0) return;
    const p   = getPipelineDyn(device, KERNEL.store_kv, ['r', 'rw', 'u*', 'r', 'r']);
    const rot = rope ? (rope.rotDim ?? D) : 0;
    const u   = dynUniform(device, pass, u8(T_new, T_past, pageTokens, nKV, D, rot));
    // V binds the (smallest) table too, so the layout is one bind group shape.
    const tbl = ropeTable(device, rope ? rot : 2, rope?.theta ?? DIMS.rope_theta,
                          rope ? T_past + T_new : 1, rope?.scaling);
    dispatchDyn(device, pass, p, [src, cache, u.buf, pages ?? onePage(device), tbl], 2, u,
                Math.ceil(n / 64), 1, 1, 'store_kv');
}

// Rows of an int8 cache read back as f32 [rows, D], for checks. `words` is
// the buffer's contents as a Uint32Array, `row0` the first row.
export function dequantKV(words, D, rows, row0 = 0) {
    const RW = kvRowWords(D), QB = Math.min(32, D);
    const f = new Float32Array(words.buffer, words.byteOffset, words.length);
    const b = new Int8Array(words.buffer, words.byteOffset, words.byteLength);
    const out = new Float32Array(rows * D);
    for (let r = 0; r < rows; r++) {
        const at = (row0 + r) * RW;
        for (let d = 0; d < D; d++) {
            out[r * D + d] = b[at * 4 + d] * f[at + D / 4 + Math.floor(d / QB)];
        }
    }
    return out;
}

// device → Map<"D:theta[:scaling]", { cap, buf }>. cos/sin for absolute
// positions 0..cap-1, laid out [pos][pair] with the two interleaved.
//
// Grown by doubling on demand, never shrunk. A replaced buffer is dropped, not
// destroy()ed, because a cached bind group may still reference it.
const ropeTableCache = new WeakMap();

// Llama 3.1's NTK-aware rescale of the plain frequency `f0 = θ^(-2i/D)`:
// unchanged at short wavelengths, divided by `factor` at long ones, and
// linearly blended in between. `scaling` is the manifest's `rope_scaling`
// entry, which has the same four fields as HF config.json's `rope_scaling`
// block. Reference: transformers'
// `modeling_rope_utils.py::_compute_llama3_parameters`.
function llama3Scale(f0, scaling) {
    const { factor, low_freq_factor, high_freq_factor,
            original_max_position_embeddings: oldLen } = scaling;
    const wavelen     = (2 * Math.PI) / f0;
    const lowWavelen  = oldLen / low_freq_factor;
    const highWavelen = oldLen / high_freq_factor;
    if (wavelen < highWavelen) return f0;
    if (wavelen > lowWavelen) return f0 / factor;
    const smooth = (oldLen / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
    return smooth * f0 + (1 - smooth) * (f0 / factor);
}

export function ropeTable(device, D, theta, needPos, scaling) {
    const cache = perDevice(ropeTableCache, device);
    const key   = scaling
        ? `${D}:${theta}:${scaling.factor}:${scaling.low_freq_factor}:` +
          `${scaling.high_freq_factor}:${scaling.original_max_position_embeddings}`
        : `${D}:${theta}`;
    const hit   = cache.get(key);
    if (hit && hit.cap >= needPos) return hit.buf;

    const cap  = Math.max(needPos, hit ? hit.cap * 2 : 256);
    const half = D / 2;
    const data = new Float32Array(cap * half * 2);

    // Computed in f64 and rounded to f32 once on store, like the CPU reference
    // in kernels.test.js.
    for (let i = 0; i < half; i++) {
        let invFreq = Math.pow(theta, -(2 * i) / D);
        if (scaling) invFreq = llama3Scale(invFreq, scaling);
        for (let pos = 0; pos < cap; pos++) {
            const ang = pos * invFreq;
            const at  = (pos * half + i) * 2;
            data[at]     = Math.cos(ang);
            data[at + 1] = Math.sin(ang);
        }
    }

    const buf = uploadF32(device, data);
    cache.set(key, { cap, buf });
    if (hit) retireBuffer(device, hit.buf);
    return buf;
}

// In-place RoPE on a dense f32 buffer: rope(dev, pass, Qh, nHeads, T, D, T_past, T, 0).
// rotDim < D is a partial-rotary checkpoint (Qwen3.8-27B: rotDim = D/4).
// Channels [rotDim, D) are left unchanged.
export function rope(device, pass, buf, nHeads, T, D, T_past, timeStride, row0 = 0,
                     theta = DIMS.rope_theta, scaling = DIMS.rope_scaling, rotDim = D,
                     pages = null) {
    if (T === 0 || nHeads === 0 || rotDim === 0) return;
    const p   = getPipelineDyn(device, KERNEL.rope, ['rw', 'u*', 'r', 'r']);
    const u   = dynUniform(device, pass, u8(nHeads, T, rotDim, D, T_past, timeStride, row0));
    const tbl = ropeTable(device, rotDim, theta, T_past + T, scaling);
    dispatchDyn(device, pass, p, [buf, u.buf, tbl, pages ?? onePage(device)], 1, u,
                Math.ceil((rotDim / 2) / 64), T, nHeads, 'rope');
}

// scores[nHeads, T_new, T_act] = Q @ K_cache^T / sqrt(D), for Q's rows
// r0 .. r0+T_new-1 of T_q (T_q = T_new, r0 = 0: every row). `sel` is QSA's
// per-row selection list (stride u32 per row); with it, T_act is the list
// capacity and columns are list slots.
export function qkScoresGQA(device, pass, Q, Kcache, scores,
                            T_new, T_act, pageTokens, D, nHeads, group, pages = null,
                            r0 = 0, T_q = T_new, sel = null, selStride = 0) {
    if (T_new === 0 || T_act === 0 || nHeads === 0) return;
    const decode = T_new === 1;
    const spec = sel ? ['r', 'r', 'rw', 'u*', 'r', 'r'] : ['r', 'r', 'rw', 'u*', 'r'];
    const p  = getPipelineDyn(device, qkScoresSrc(sel ? selStride : 0, decode), spec);
    const u  = dynUniform(device, pass, u8(T_new, T_act, pageTokens, D, nHeads, group, r0, T_q));
    const bufs = [Q, Kcache, scores, u.buf, pages ?? onePage(device)];
    if (sel) bufs.push(sel);
    dispatchDyn(device, pass, p, bufs, 3, u,
                decode ? Math.ceil(T_act / 64) : Math.ceil(T_act / 8),
                decode ? 1 : Math.ceil(T_new / 8),
                nHeads, 'qk_scores');
}

// scores += what a k_proj bias contributes (see k_bias_scores). `rope` is
// what storeKV takes: { theta, scaling, rotDim }.
export function kBiasScores(device, pass, Q, bias, scores, T_new, T_act, D, nHeads, group,
                            rope, r0 = 0, T_q = T_new) {
    if (T_new === 0 || T_act === 0 || nHeads === 0) return;
    const decode = T_new === 1;
    const p   = getPipelineDyn(device, kBiasScoresSrc(decode), ['r', 'r', 'rw', 'u*', 'r']);
    const rot = rope.rotDim ?? D;
    const u   = dynUniform(device, pass, u8(T_new, T_act, D, nHeads, group, r0, T_q, rot));
    const tbl = ropeTable(device, rot, rope.theta ?? DIMS.rope_theta, T_act, rope.scaling);
    dispatchDyn(device, pass, p, [Q, bias, scores, u.buf, tbl], 3, u,
                decode ? Math.ceil(T_act / 64) : Math.ceil(T_act / 8),
                decode ? 1 : Math.ceil(T_new / 8),
                nHeads, 'k_bias_scores');
}

// In-place causal softmax over scores[nHeads, T_new, T_act]. With `sel`, the
// mask is each row's selection count and `T_past` carries r0 (the first
// row's index into the list buffer) instead.
export function causalSoftmax(device, pass, scores, T_new, T_act, T_past, nHeads,
                              sel = null, selStride = 0) {
    if (T_new === 0 || nHeads === 0) return;
    const spec = sel ? ['rw', 'u*', 'r'] : ['rw', 'u*'];
    const p  = getPipelineDyn(device, causalSoftmaxSrc(sel ? selStride : 0), spec);
    const u  = dynUniform(device, pass, u4(T_new, T_act, T_past, nHeads));
    dispatchDyn(device, pass, p, sel ? [scores, u.buf, sel] : [scores, u.buf], 1, u,
                T_new, nHeads, 1, 'causal_softmax');
}

// out[nHeads, T_q, D] rows r0 .. r0+T_new-1 = scores @ V_cache
export function attnAVGQA(device, pass, scores, Vcache, out,
                          T_new, T_act, pageTokens, D, nHeads, group, pages = null,
                          r0 = 0, T_q = T_new, sel = null, selStride = 0) {
    if (T_new === 0 || D === 0 || nHeads === 0) return;
    const prefill = T_q > GEMV_ROWS_MAX;
    const spec = sel ? ['r', 'r', 'rw', 'u*', 'r', 'r'] : ['r', 'r', 'rw', 'u*', 'r'];
    const p  = getPipelineDyn(device, attnAVSrc(sel ? selStride : 0, prefill), spec);
    const u  = dynUniform(device, pass, u8(T_new, T_act, pageTokens, D, nHeads, group, r0, T_q));
    const bufs = [scores, Vcache, out, u.buf, pages ?? onePage(device)];
    if (sel) bufs.push(sel);
    dispatchDyn(device, pass, p, bufs, 3, u,
                prefill ? Math.ceil(D / 32) : Math.ceil(D / 16),
                prefill ? Math.ceil(T_new / 4) : T_new,
                nHeads, 'attn_av');
}

// --- QSA indexer wrappers (see the kernel section's overview) ---

// proj[T, (nh+1)*ixD] → roped queries qQ[T, nh*ixD] + raw keys into the
// session's rawK at absolute positions T_past ..
export function qsaPrep(device, pass, proj, qnorm, qQ, rawK, T, T_past, nh, ixD,
                        rot, eps, theta, scaling = undefined, rowOff = 0) {
    if (T === 0) return;
    const p   = getPipelineDyn(device, qsaPrepSrc(ixD, nh, rot, eps),
                               ['r', 'r', 'rw', 'rw', 'u*', 'r']);
    const u   = dynUniform(device, pass, u4(T, T_past, rowOff));
    const tbl = ropeTable(device, rot, theta, T_past + T, scaling);
    dispatchDyn(device, pass, p, [proj, qnorm, qQ, rawK, u.buf, tbl], 4, u, nh + 1, T, 1, 'qsa_prep');
}

// Pool blocks [b0, b0+nB) of the session's rawK into pooled keys.
export function qsaPool(device, pass, rawK, knorm, pooled, b0, nB, ixD, ratio,
                        rot, eps, theta, scaling = undefined) {
    if (nB <= 0) return;
    const p   = getPipelineDyn(device, qsaPoolSrc(ixD, ratio, rot, eps),
                               ['r', 'r', 'rw', 'u*', 'r']);
    const u   = dynUniform(device, pass, u4(b0, nB));
    const tbl = ropeTable(device, rot, theta, (b0 + nB) * ratio, scaling);
    dispatchDyn(device, pass, p, [rawK, knorm, pooled, u.buf, tbl], 3, u, nB, 1, 1, 'qsa_pool');
}

// scores[t, b] over visible complete blocks; `bMax` bounds the dispatch
// (blocks visible to the last row), `bCap` is the buffer's row stride.
export function qsaScore(device, pass, qQ, pooled, scores, T, T_past, nh, ixD,
                         ratio, bMax, bCap, rowOff = 0) {
    if (T === 0) return;
    const decode = T === 1;
    const p  = getPipelineDyn(device, qsaScoreSrc(ixD, nh, ratio, decode),
                              ['r', 'r', 'rw', 'u*']);
    const u  = dynUniform(device, pass, u4(T, T_past, bCap, rowOff));
    const nb = Math.max(bMax, 1);
    dispatchDyn(device, pass, p, [qQ, pooled, scores, u.buf], 3, u,
                decode ? Math.ceil(nb / 64) : Math.ceil(nb / 8),
                decode ? 1 : Math.ceil(T / 8),
                1, 'qsa_score');
}

// The per-row selection lists for T rows at T_past. `k` is blockTopk and
// `stride` the list stride (budget + ratio u32 per row).
export function qsaSelect(device, pass, scores, sel, T, T_past, ratio, k, bCap, stride) {
    if (T === 0) return;
    const p  = getPipelineDyn(device, qsaSelectSrc(ratio, k, stride), ['r', 'rw', 'u*']);
    const u  = dynUniform(device, pass, u4(T, T_past, bCap));
    dispatchDyn(device, pass, p, [scores, sel, u.buf], 2, u, T, 1, 1, 'qsa_select');
}

// --- hyper-connection wrappers (see the kernel section's overview) ---

// y[t, c*H+i]: per-stream RMSNorm of x [T, C*H] with a full-width weight.
export function hcNorm(device, pass, x, weight, y, T, H, C, eps) {
    const p  = getPipeline(device, hcNormSrc(eps));
    const u  = uniform(device, u4(T, H, C));
    const bg = bind(device, p, [x, weight, y, u]);
    dispatch(pass, p, bg, T * C, 1, 1, 'hc_norm');
}

// a[i] = silu(a[i] * scale), in place.
export function siluScale(device, pass, a, N, scale) {
    if (N === 0) return;
    const { wgX, wgY, rowLen } = dispatch2D(N);
    const p  = getPipeline(device, siluScaleSrc(scale));
    const u  = uniform(device, u4(N, rowLen));
    const bg = bind(device, p, [a, u]);
    dispatch(pass, p, bg, wgX, wgY, 1, 'silu_scale');
}

// out[T, H] = the sigmoid-gated mean of xn's streams.
export function hcMix(device, pass, gate, xn, out, T, H, C) {
    const total = T * H;
    if (total === 0) return;
    const { wgX, wgY, rowLen } = dispatch2D(total);
    const p  = getPipeline(device, KERNEL.hc_mix);
    const u  = uniform(device, u4(T, H, C, rowLen));
    const bg = bind(device, p, [gate, xn, out, u]);
    dispatch(pass, p, bg, wgX, wgY, 1, 'hc_mix');
}

// x[t, c*H+i] += out[t, i] * 2*sigmoid(inj[t, c]/C).
export function hcWrite(device, pass, x, out, inj, T, H, C) {
    const total = T * H * C;
    if (total === 0) return;
    const { wgX, wgY, rowLen } = dispatch2D(total);
    const p  = getPipeline(device, KERNEL.hc_write);
    const u  = uniform(device, u4(T, H, C, rowLen));
    const bg = bind(device, p, [x, out, inj, u]);
    dispatch(pass, p, bg, wgX, wgY, 1, 'hc_write');
}

// x[t, c*H+i] = src[t, i] for every stream.
export function hcExpand(device, pass, src, x, T, H, C) {
    const total = T * H * C;
    if (total === 0) return;
    const { wgX, wgY, rowLen } = dispatch2D(total);
    const p  = getPipeline(device, KERNEL.hc_expand);
    const u  = uniform(device, u4(T, H, C, rowLen));
    const bg = bind(device, p, [src, x, u]);
    dispatch(pass, p, bg, wgX, wgY, 1, 'hc_expand');
}

// out[t, c*H+i] = the PLE gate of (row t, stream c) times value[t, i].
export function pleGate(device, pass, kn, qn, value, out, T, H, C) {
    const p  = getPipeline(device, KERNEL.ple_gate);
    const u  = uniform(device, u4(T, H, C));
    const bg = bind(device, p, [kn, qn, value, out, u]);
    dispatch(pass, p, bg, T * C, 1, 1, 'ple_gate');
}

// a[0, N) = 0, inside a pass.
export function zeroF32(device, pass, a, N) {
    if (N === 0) return;
    const { wgX, wgY, rowLen } = dispatch2D(N);
    const p  = getPipeline(device, KERNEL.zero_f32);
    const u  = uniform(device, u4(N, rowLen));
    const bg = bind(device, p, [a, u]);
    dispatch(pass, p, bg, wgX, wgY, 1, 'zero_f32');
}

// heads[nHeads, T, D] → out[T, nHeads*D]
export function mergeHeads(device, pass, heads, out, T, nHeads, D) {
    const p  = getPipeline(device, KERNEL.merge_heads);
    const u  = uniform(device, u4(T, nHeads, D));
    const bg = bind(device, p, [heads, out, u]);
    dispatch(pass, p, bg, Math.ceil(D / 64), T, nHeads, 'merge_heads');
}

// a[i] += b[i]
export function addInplace(device, pass, a, b, N) {
    if (N === 0) return;
    const { wgX, wgY, rowLen } = dispatch2D(N);
    const p  = getPipeline(device, KERNEL.add_inplace);
    const u  = uniform(device, u4(N, rowLen));
    const bg = bind(device, p, [a, b, u]);
    dispatch(pass, p, bg, wgX, wgY, 1, 'add_inplace');
}

// y[T, N] += b[N], row by row (see add_bias).
export function addBias(device, pass, y, b, T, N) {
    const total = T * N;
    if (total === 0) return;
    const { wgX, wgY, rowLen } = dispatch2D(total);
    const p  = getPipeline(device, KERNEL.add_bias);
    const u  = uniform(device, u4(total, N, rowLen));
    const bg = bind(device, p, [y, b, u]);
    dispatch(pass, p, bg, wgX, wgY, 1, 'add_bias');
}

// a[0, N) rounded in place to f16 values (see round_f16).
export function roundF16(device, pass, a, N) {
    if (N === 0) return;
    const { wgX, wgY, rowLen } = dispatch2D(N);
    const p  = getPipeline(device, KERNEL.round_f16);
    const u  = uniform(device, u4(N, rowLen));
    const bg = bind(device, p, [a, u]);
    dispatch(pass, p, bg, wgX, wgY, 1, 'round_f16');
}

// dst[dstOff, dstOff + N) = src[srcOff, srcOff + N), inside a compute pass.
// Offsets and N are in floats.
export function copyF32(device, pass, src, dst, N, srcOff = 0, dstOff = 0) {
    if (N === 0) return;
    const { wgX, wgY, rowLen } = dispatch2D(N);
    const p  = getPipeline(device, KERNEL.copy_f32);
    const u  = uniform(device, u4(N, rowLen, srcOff, dstOff));
    const bg = bind(device, p, [src, dst, u]);
    dispatch(pass, p, bg, wgX, wgY, 1, 'copy_f32');
}

// The top M (value, index) pairs of each of T rows of `logits` [., V] from row
// `row0`, best first, ties to the lower index. Runs topk_stage until one workgroup's
// output is left, ping-ponging between `a` and `b`, each at least
// T * ceil(V / 1024) * M pairs. Returns the buffer holding the result, M
// pairs per row.
export function topkRows(device, pass, logits, T, V, M, a, b, row0 = 0) {
    // Each stage keeps M of every 1024, so M must be well below 1024 for the
    // stages to converge.
    if (!(M >= 1 && M <= TOPK_CHUNK / 4)) throw new Error(`topkRows: M ${M} is outside 1–${TOPK_CHUNK / 4}`);
    let src = logits, n = V, first = true, out = a, other = b;
    for (;;) {
        const groups = Math.ceil(n / TOPK_CHUNK);
        const p  = getPipeline(device, topkStageSrc(first));
        const u  = uniform(device, new Uint32Array([n, M, first ? V : n, groups * M, first ? row0 : 0, 0, 0, 0]));
        const bg = bind(device, p, [src, out, u]);
        dispatch(pass, p, bg, groups, T, 1, 'topk_stage');
        if (groups === 1) return out;
        src = out; n = groups * M; first = false;
        [out, other] = [other, out];
    }
}

// Pairs topkRows() needs in each of its two buffers.
export const topkPairs = (T, V, M) => T * Math.ceil(V / TOPK_CHUNK) * M;

// ids[idOff + r] = argmax of row r of x[T, N], as an f32 token id.
export function argmaxRows(device, pass, x, ids, T, N, idOff = 0) {
    const p  = getPipeline(device, KERNEL.argmax_rows);
    const u  = uniform(device, u4(N, idOff));
    const bg = bind(device, p, [x, ids, u]);
    dispatch(pass, p, bg, T, 1, 1, 'argmax_rows');
}

// out[i] = silu(gate[i]) * up[i]
export function siluMul(device, pass, gate, up, out, N) {
    if (N === 0) return;
    const { wgX, wgY, rowLen } = dispatch2D(N);
    const p  = getPipeline(device, KERNEL.silu_mul);
    const u  = uniform(device, u4(N, rowLen));
    const bg = bind(device, p, [gate, up, out, u]);
    dispatch(pass, p, bg, wgX, wgY, 1, 'silu_mul');
}

// out[t,c] = silu of a depthwise causal conv of x over the last K positions,
// ending at absolute position T_past+t. `hist`, when given, is a [K-1,C] ring
// holding the K-1 rows just before x's row 0.
export function causalConv1d(device, pass, x, weight, y, T, C, K, T_past = 0, hist = null,
                             dil = 1) {
    const p  = getPipeline(device, causalConv1dSrc(!!hist, dil));
    const u  = uniform(device, u4(T, C, K, T_past));
    const bg = bind(device, p, hist ? [x, weight, y, u, hist] : [x, weight, y, u]);
    dispatch(pass, p, bg, Math.ceil(C / 64), T, 1, 'causal_conv1d');
}

// Advance causal_conv1d's [K-1,C] history ring in place past `newRows` (the
// buffer just passed to causalConv1d as `x`).
export function updateConvHistory(device, pass, hist, newRows, T_new, C, K, dil = 1) {
    const p  = getPipeline(device, KERNEL.update_conv_history);
    const u  = uniform(device, u4(T_new, C, (K - 1) * dil));
    const bg = bind(device, p, [hist, newRows, u]);
    dispatch(pass, p, bg, Math.ceil(C / 64), 1, 1, 'update_conv_history');
}

// y[t, srcHead*group+g, :] = L2-normalize(x[t,srcHead,:]), duplicated `group` times
export function l2NormalizeHeads(device, pass, x, y, T, srcHeads, D, group = 1) {
    const p  = getPipeline(device, KERNEL.l2norm_heads);
    const u  = uniform(device, u4(T, srcHeads, D, group));
    const bg = bind(device, p, [x, y, u]);
    dispatch(pass, p, bg, T * srcHeads, 1, 1, 'l2norm_heads');
}

// Advance the Gated DeltaNet recurrence through tokens [t0, t0+nT) on
// persistent state S, writing out[t] for each. Decode calls this with nT=1.
// Prefill passes its whole chunk, so the state stays in registers throughout.
// `params` is A_log and dt_bias concatenated ([A_log(heads), dt_bias(heads)]).
export function gatedDeltaNetStep(device, pass, q, k, v, aRaw, bRaw, params,
                                   S, out, t0, heads, Dk, Dv, nT = 1) {
    const p  = getPipeline(device, gdnStepSrc(Dk, Dv));
    const u  = uniform(device, u4(t0, nT, heads, 0));
    const bg = bind(device, p, [q, k, v, aRaw, bRaw, params, S, out, u]);
    dispatch(pass, p, bg, Math.ceil(Dv / GDN_TILE.tileV), heads, 1, 'gdn_step');
}

// out[i] = sigmoid(gate[i]) * a[i]
export function sigmoidMul(device, pass, gate, a, out, N) {
    if (N === 0) return;
    const { wgX, wgY, rowLen } = dispatch2D(N);
    const p  = getPipeline(device, KERNEL.sigmoid_mul);
    const u  = uniform(device, u4(N, rowLen));
    const bg = bind(device, p, [gate, a, out, u]);
    dispatch(pass, p, bg, wgX, wgY, 1, 'sigmoid_mul');
}

// Top-K expert routing for T rows of router logits (see moe_route). `stride`
// is the logits row width (nExp plus any trailing shared-gate column), `norm`
// HF's norm_topk_prob.
export function moeRoute(device, pass, logits, sel, selw, T, nExp, K, stride, norm) {
    const p  = getPipeline(device, moeRouteSrc(!!norm));
    const u  = uniform(device, u8(T, nExp, K, stride, norm ? 1 : 0));
    const bg = bind(device, p, [logits, sel, selw, u]);
    dispatch(pass, p, bg, T, 1, 1, pass.prof && `moe_route ${nExp}→${K}`);
}

// h[(t*K+k)*inter + c] = silu(x[t] . gate_e[c]) * (x[t] . up_e[c]), with
// e = sel[t*K+k]. `gate`/`up` are the stacked expert tables ([nExp*inter, H],
// or a pool's P slots); both must share one storage dtype.
export function moeGus(device, pass, x, gate, up, sel, h, T, K, H, inter) {
    const q8 = q8Of(gate);
    const name = pass.prof && `moe_gus ${q8 ? 'q8' : 'f32'} ${H}→${inter}×${K}`;
    if (q8) {
        const p    = getPipeline(device, moeGusQ8Src(q8.group));
        const cols = Math.max(1, Math.floor(256 / (q8.group / 4)));
        const u    = uniform(device, u4(T, H, K, inter));
        const bg   = bind(device, p, [x, gate, q8.scales, up, q8Of(up).scales, sel, h, u]);
        dispatch(pass, p, bg, Math.ceil(inter / cols), T * K, 1, name);
        return;
    }
    const p  = getPipeline(device, moeGusSrc());
    const u  = uniform(device, u4(T, H, K, inter));
    const bg = bind(device, p, [x, gate, up, sel, h, u]);
    dispatch(pass, p, bg, Math.ceil(inter / 8), T * K, 1, name);
}

// x[t] += sum over slots of selw[t*K+k] * (h[t*K+k] . down_e), the routed
// experts' down projection, combine and residual add (see moe_dnc).
export function moeDnc(device, pass, h, down, sel, selw, x, T, K, inter, H) {
    const q8 = q8Of(down);
    const name = pass.prof && `moe_dnc ${q8 ? 'q8' : 'f32'} ${inter}→${H}×${K}`;
    if (q8) {
        const p    = getPipeline(device, moeDncQ8Src(q8.group));
        const cols = Math.max(1, Math.floor(256 / (q8.group / 4)));
        const u    = uniform(device, u4(T, H, K, inter));
        const bg   = bind(device, p, [h, down, q8.scales, sel, selw, x, u]);
        dispatch(pass, p, bg, Math.ceil(H / cols), T, 1, name);
        return;
    }
    const p  = getPipeline(device, moeDncSrc());
    const u  = uniform(device, u4(T, H, K, inter));
    const bg = bind(device, p, [h, down, sel, selw, x, u]);
    dispatch(pass, p, bg, Math.ceil(H / 8), T, 1, name);
}

// out[t] += sigmoid(g[t*stride + off]) * y[t]: the shared expert's gate,
// read straight out of the router's logits.
export function sigmoidScaleAdd(device, pass, g, y, out, T, H, stride, off) {
    const total = T * H;
    if (total === 0) return;
    const { wgX, wgY, rowLen } = dispatch2D(total);
    const p  = getPipeline(device, KERNEL.sigmoid_scale_add);
    const u  = uniform(device, u8(T, H, stride, off, rowLen));
    const bg = bind(device, p, [g, y, out, u]);
    dispatch(pass, p, bg, wgX, wgY, 1, 'sigmoid_scale_add');
}
