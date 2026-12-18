// The real RAM cost of host-visible upload buffers (MAP_WRITE|COPY_SRC, what
// parked experts and the staging ring are) under Dawn in Node, the CLI's
// cli/gpu.js DAWN_UPLOAD_COST. Allocates <GiB> of them mapped at creation,
// writes, unmaps, uses each as a copy source, and reports the MemAvailable,
// RSS, Shmem and cgroup memory.current deltas per byte (the cgroup delta is
// the clean one; MemAvailable moves with the rest of the desktop). Also the
// park rate (allocate + write from JS) and the copy rate. Inside a cap:
//
//   systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 \
//       node tools/dawn-ram-cost.mjs 2 [chunkMiB=256]
import { readFileSync } from 'node:fs';
import { openGpu } from '../cli/gpu.js';
import { adapterLabel } from '../web/model/kernels.js';

const GiB = 2 ** 30, MiB = 2 ** 20;
const total = Number(process.argv[2] ?? 1) * GiB;
const chunk = Number(process.argv[3] ?? 256) * MiB;
const mem = () => {
    const t = readFileSync('/proc/meminfo', 'utf8');
    const f = (k) => Number(new RegExp(`^${k}:\\s+(\\d+)`, 'm').exec(t)[1]) * 1024;
    const s = readFileSync('/proc/self/status', 'utf8');
    const rss = Number(/^VmRSS:\s+(\d+)/m.exec(s)[1]) * 1024;
    const cg = '/sys/fs/cgroup' + readFileSync('/proc/self/cgroup', 'utf8').trim().split(':').pop();
    let cur = null; try { cur = Number(readFileSync(`${cg}/memory.current`, 'utf8')); } catch {}
    return { avail: f('MemAvailable'), shmem: f('Shmem'), rss, cg: cur };
};
const gpu = await openGpu();
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
const device = await adapter.requestDevice({ requiredLimits: { maxBufferSize: adapter.limits.maxBufferSize } });
console.log('adapter', await adapterLabel(adapter));
const dst = device.createBuffer({ size: 64 * MiB, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE });
await device.queue.onSubmittedWorkDone();
await new Promise((r) => setTimeout(r, 500));
const m0 = mem();
const bufs = [];
const t0 = performance.now();
const fill = new Uint8Array(16 * MiB);
for (let i = 0; i < fill.length; i++) fill[i] = (i * 2654435761) >>> 24;
for (let done = 0; done < total; done += chunk) {
    const size = Math.min(chunk, total - done);
    const b = device.createBuffer({ size, usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC, mappedAtCreation: true });
    const v = new Uint8Array(b.getMappedRange());
    for (let o = 0; o < size; o += fill.length) v.set(fill.subarray(0, Math.min(fill.length, size - o)), o);
    b.unmap();
    bufs.push(b);
}
const tPark = performance.now() - t0;
const m1 = mem();
// Use them as copy sources.
const t1 = performance.now();
let copied = 0;
for (let r = 0; r < 2; r++) {
    for (const b of bufs) {
        const enc = device.createCommandEncoder();
        for (let o = 0; o + 64 * MiB <= b.size; o += 64 * MiB) { enc.copyBufferToBuffer(b, o, dst, 0, 64 * MiB); copied += 64 * MiB; }
        device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
}
const tCopy = performance.now() - t1;
await new Promise((r) => setTimeout(r, 1000));
const m2 = mem();
const d = (a, b, k) => ((a[k] - b[k]) / total).toFixed(3);
console.log(JSON.stringify({ GiB: total / GiB, chunkMiB: chunk / MiB,
    parkSec: +(tPark / 1000).toFixed(2), parkGBps: +(total / 1e9 / (tPark / 1000)).toFixed(2),
    copyGBps: +(copied / 1e9 / (tCopy / 1000)).toFixed(2),
    afterPark: { availCost: d(m0, m1, 'avail'), rss: d(m1, m0, 'rss'), shmem: d(m1, m0, 'shmem'), cg: m0.cg != null ? d(m1, m0, 'cg') : null },
    afterCopy: { availCost: d(m0, m2, 'avail'), rss: d(m2, m0, 'rss'), shmem: d(m2, m0, 'shmem'), cg: m0.cg != null ? d(m2, m0, 'cg') : null } }));
for (const b of bufs) b.destroy();
await device.queue.onSubmittedWorkDone();
await new Promise((r) => setTimeout(r, 1000));
const m3 = mem();
console.log('after destroy availCost', d(m0, m3, 'avail'));
process.exit(0);
