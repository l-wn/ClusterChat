// How much GPU memory this machine has free, and how much to suggest lending.
//
// WebGPU does not report memory, so this asks the driver: nvidia-smi for
// NVIDIA (Linux and Windows), sysfs for AMD on Linux, and the system memory
// for Apple Silicon, where the GPU shares it. Anything else reports nothing,
// and lending then grows until the GPU is full (the engine stops itself).

import { execFile } from 'node:child_process';
import { readdir, readFile } from 'node:fs/promises';
import os from 'node:os';

const GB = 2 ** 30;

// { name, total, used, shared } in bytes, one per GPU found. Never throws.
export async function readGpus() {
    const found = [...await nvidia(), ...await amd()];
    if (!found.length && process.platform === 'darwin' && process.arch === 'arm64') found.push(await apple());
    return found;
}

// `nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits`
// prints one "name, MiB, MiB" line per GPU.
export function parseNvidiaSmi(text) {
    return text.split('\n').map((l) => l.split(',').map((s) => s.trim())).filter((p) => p.length === 3)
        .map(([name, total, used]) => ({ name, total: Number(total) * 2 ** 20, used: Number(used) * 2 ** 20, shared: false }))
        .filter((g) => g.name && g.total > 0 && Number.isFinite(g.used));
}

function nvidia() {
    return new Promise((resolve) => {
        execFile('nvidia-smi', ['--query-gpu=name,memory.total,memory.used', '--format=csv,noheader,nounits'],
            { timeout: 5000 }, (err, stdout) => resolve(err ? [] : parseNvidiaSmi(stdout)));
    });
}

async function amd() {
    if (process.platform !== 'linux') return [];
    const cards = await readdir('/sys/class/drm').catch(() => []);
    const out = [];
    for (const card of cards.filter((c) => /^card\d+$/.test(c))) {
        const dir = `/sys/class/drm/${card}/device`;
        const [total, used] = await Promise.all(['total', 'used'].map((k) =>
            readFile(`${dir}/mem_info_vram_${k}`, 'utf8').then(Number, () => NaN)));
        if (total > 0 && Number.isFinite(used)) out.push({ name: `AMD GPU (${card})`, total, used, shared: false });
    }
    return out;
}

// `vm_stat` prints the page size in its header and one page count per line.
// On macOS, inactive, speculative, and purgeable pages are reclaimable under
// allocation pressure, unlike `os.freemem()` which reports only free pages.
export function parseVmStat(text) {
    const ps = /page size of (\d+) bytes/i.exec(text);
    if (!ps) return null;
    const pageSize = Number(ps[1]);
    if (!(pageSize > 0)) return null;
    const pages = (label) => {
        const m = new RegExp(`^${label}:\\s*(\\d+)\\.?\\s*$`, 'im').exec(text);
        return m ? Number(m[1]) : null;
    };
    const free = pages('Pages free');
    const inactive = pages('Pages inactive');
    if (free === null || inactive === null) return null;
    const speculative = pages('Pages speculative') ?? 0;
    const purgeable = pages('Pages purgeable') ?? 0;
    return (free + inactive + speculative + purgeable) * pageSize;
}

// Metal lets the GPU use about three quarters of system memory by default.
export function appleMemory(totalmem, availBytes) {
    const total = totalmem * 0.75;
    const used = Math.max(0, Math.min(total, totalmem - availBytes));
    return { name: 'Apple GPU', total, used, shared: true };
}

async function apple() {
    const vmAvail = await new Promise((resolve) => {
        execFile('vm_stat', [], { timeout: 5000 },
            (err, stdout) => resolve(err ? null : parseVmStat(stdout)));
    });
    return appleMemory(os.totalmem(), vmAvail ?? os.freemem());
}

// The GPU that matches the WebGPU adapter's label, else the one with the most
// free memory.
export function pickGpu(gpus, label = '') {
    const words = (s) => s.toLowerCase().replace(/nvidia|geforce|amd|radeon|\(.*?\)/g, ' ').split(/\W+/).filter(Boolean);
    const want = new Set(words(label));
    const match = gpus.find((g) => { const w = words(g.name); return w.length && w.every((x) => want.has(x)); });
    return match ?? [...gpus].sort((a, b) => (b.total - b.used) - (a.total - a.used))[0] ?? null;
}

// What to suggest lending: the free memory less headroom for the desktop and
// other programs (2 GB, or a tenth of the card if that is more), in whole GB.
// 0 when there is not enough to be worth it.
export function suggestBytes(gpu) {
    if (!gpu) return null;
    const headroom = Math.max(2 * GB, gpu.total * 0.1);
    return Math.max(0, Math.floor((gpu.total - gpu.used - headroom) / GB)) * GB;
}

export const gb = (bytes) => `${(bytes / GB).toFixed(1)} GB`;
// A held size: in MB below a tenth of a GB, so a small model does not read 0.0 GB.
export const size = (bytes) => bytes >= GB / 10 ? gb(bytes) : `${Math.max(1, Math.round(bytes / 2 ** 20))} MB`;
