// WebGPU for Node: Dawn's bindings (the `webgpu` package, the same Dawn that
// is in Chrome), loaded only when this machine lends its GPU, so a chat-only
// start does not pay for it. `openGpu()` returns the stand-in for
// navigator.gpu that Engine.connect() takes as `platform.gpu`.

import { adapterLabel } from '../web/model/kernels.js';

let loaded = null;

// What one byte of a host-visible upload buffer (MAP_WRITE|COPY_SRC: parked
// experts, the staging ring) costs in system RAM here, in place of the
// browser's 2.5 (web/model/experts.js UPLOAD_COST, which join.js sets to
// this). Dawn runs in this process: no renderer's shared memory, no GPU
// process holding a second copy, only the driver's own allocation. Measured
// 2026-12-17 with tools/dawn-ram-cost.mjs (1 and 2 GiB written, unmapped, used
// as copy sources; cgroup memory.current delta): 1.01-1.11x on Mesa (Intel
// Xe), Dawn's own RSS +2-4%. NVIDIA (RTX 3060, driver 620.85, same tool,
// 1-4 GiB): 1.01-1.08x of MemAvailable, shown as meminfo Mapped; RSS reads
// 2x (RssFile + RssShmem map the same pages) and the cgroup is NOT charged
// for them (memory.current +0.2% with 1 GiB buffers), so a container's
// memory.max does not bound parked experts: only the host's RAM does. 1.1
// covers both drivers with a little margin (was 1.25 until 2026-12-17).
export const DAWN_UPLOAD_COST = 1.1;

export function openGpu() {
    loaded ??= (async () => {
        let mod;
        try {
            mod = await import('webgpu');
        } catch (err) {
            throw new Error(`no GPU runtime for this platform (${err.message.split('\n')[0]}). `
                + 'Reinstall clusterchat, or lend from the cluster page in Chrome.');
        }
        // GPUBufferUsage, GPUMapMode and the rest, which the kernels use as globals.
        for (const [k, v] of Object.entries(mod.globals)) globalThis[k] ??= v;
        return mod.create([]);
    })();
    return loaded;
}

// The adapter the engine would use, for `clusterchat gpu` and the question
// before lending: { gpu, label, f16 }, or null with no usable GPU.
export async function probeGpu() {
    const gpu = await openGpu();
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return null;
    return { gpu, label: await adapterLabel(adapter), f16: adapter.features.has('shader-f16'),
             maxBuffer: adapter.limits.maxBufferSize };
}
