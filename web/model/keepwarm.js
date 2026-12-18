// Keep-warm: while a GPU is serving, the driver must not drop its clocks
// between tokens. A peer of a pipeline is busy for a few milliseconds per
// token and idle in between, which the driver reads as idle.
//
// Measured on an RTX 3090 under Dawn/Vulkan (the CLI), with a job of five
// DeepSeek-V4.1 blocks' expert work every 80 ms, as on an 8-peer mesh:
//   no keep-warm                     P8 between jobs, a job 38.9 ms
//   3 rounds of 16384 in flight      P3 (memory at half clock), 5.2 ms
//   8 rounds of 8192 in flight       P0, 4.2 ms
// The driver holds P0 only while the queue never runs dry, and Dawn reports
// a round's completion a millisecond or two after it ends, so enough rounds
// must be in flight to cover that (6 of 8192 are not). Each queued round runs
// before the next real job, so the rounds are short: 8 of about 0.25 ms at
// P0 delay a job by at most about 2 ms. Shorter rounds cannot cover the
// completion delay (12 of 4096 stay at P3).

export const WARM_DEPTH = 8;
const WARM_ITERS = 8192;

// One workgroup running a dependent fma chain: the GPU counts as busy while
// it runs, and it uses one SM and no memory bandwidth. b = [x0, a, c, out].
const WARM_WGSL = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> b: array<f32, 4>;
@group(0) @binding(1) var<uniform> n: u32;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) i: u32) {
    var x = b[0] + f32(i);
    let a = b[1];
    let c = b[2];
    for (var k = 0u; k < n; k++) { x = fma(x, a, c); }
    if (i == 0u) { b[3] = x; }
}`;

// The kernel and its buffers: { pipe, bind, buf, iters, bytes, lost }.
export function makeWarmKernel(device) {
    const buf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buf, 0, new Float32Array([0, 0.5, 0.25, 0]));
    const iters = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(iters, 0, new Uint32Array([WARM_ITERS]));
    const pipe = device.createComputePipeline({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: WARM_WGSL }), entryPoint: 'main' },
    });
    const bind = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: buf } },
        { binding: 1, resource: { buffer: iters } },
    ] });
    const k = { pipe, bind, buf, iters, bytes: 32, lost: false };
    // On a lost device a round completes at once, so the lanes stop.
    device.lost?.then(() => { k.lost = true; });
    return k;
}

// Run `depth` lanes of rounds while `active()` holds. Before each round a
// lane awaits `paused()` when it returns a promise (the caller's own work is
// running and needs no help). Resolves when every lane has stopped.
export async function warmLanes(device, k, { active, paused = () => null, depth = WARM_DEPTH }) {
    const lane = async () => {
        while (!k.lost && active()) {
            const wait = paused();
            if (wait) {
                await wait;
                continue;
            }
            const enc = device.createCommandEncoder();
            const pass = enc.beginComputePass();
            pass.setPipeline(k.pipe);
            pass.setBindGroup(0, k.bind);
            pass.dispatchWorkgroups(1);
            pass.end();
            device.queue.submit([enc.finish()]);
            await device.queue.onSubmittedWorkDone();
        }
    };
    await Promise.all(Array.from({ length: depth }, lane));
}
