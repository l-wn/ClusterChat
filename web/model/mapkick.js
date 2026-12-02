// The map kick: a readback's mapAsync, resolved promptly in Chrome.
//
// Chrome's GPU process resolves a pending map when it next checks the device
// for finished work. If the work behind the map was still running when the
// request arrived, that check is a timer about 2 ms away — a cut's selection
// readback behind microseconds of GPU work took ~2.9 ms median. Every request
// the GPU process handles also checks the device, so mapRead keeps one cheap
// request in flight while the real map is pending: a mapAsync of a 16-byte
// buffer that has no GPU work, which completes at once and is reissued. The
// same readback then takes ~0.4 ms.
//
// The kick buffer is never read and holds no data: the mapped bytes, the
// order of GPU work and the results are exactly those of a plain mapAsync.
//
// Gated to Chrome, and callers use it only for offload readbacks: resident
// decode measured slower with the kick (decode-ahead already hides
// the readback there), and Dawn-in-Node resolves maps in ~30 us anyway.

export const KICK_DEFAULT = /Chrome\//.test(globalThis.navigator?.userAgent ?? '');

const MAP_READ = 0x01, COPY_DST = 0x08;

const KICK = new WeakMap();        // device -> { buf, p, dead }

export async function mapRead(device, buf, offset = 0, size = undefined, kick = true) {
    const m = size === undefined ? buf.mapAsync(GPUMapMode.READ, offset)
                                 : buf.mapAsync(GPUMapMode.READ, offset, size);
    if (!kick) return m;
    let done = false;
    m.then(() => { done = true; }, () => { done = true; });
    let k = KICK.get(device);
    if (!k) {
        k = { buf: device.createBuffer({ size: 16, usage: MAP_READ | COPY_DST }), p: null };
        KICK.set(device, k);
    }
    while (!done && !k.dead) {
        // One kick at a time per device: a buffer holds one pending map. If a
        // kick fails (device lost, destroyed buffer), stop kicking for good
        // and just await the real map.
        k.p ||= k.buf.mapAsync(GPUMapMode.READ, 0, 16)
            .then(() => { k.buf.unmap(); k.p = null; })
            .catch(() => { k.p = null; k.dead = true; });
        await Promise.race([m, k.p]);
    }
    return m;
}
