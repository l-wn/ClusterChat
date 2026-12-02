// Tests cli/vram.js: reading nvidia-smi's output, picking the GPU that
// matches the WebGPU adapter, and the amount suggested for lending.
//
//   node tools/vram.test.mjs

import { parseNvidiaSmi, parseVmStat, appleMemory, pickGpu, suggestBytes } from '../cli/vram.js';

let pass = 0, fail = 0;
const eq = (name, got, want) => {
    const g = JSON.stringify(got), w = JSON.stringify(want);
    if (g === w) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name}: got ${g}, want ${w}`); }
};
const GB = 2 ** 30, MiB = 2 ** 20;

const two = parseNvidiaSmi('NVIDIA GeForce RTX 4090, 24564, 1900\nNVIDIA GeForce GTX 1070 Ti, 8192, 465\n');
eq('reads every line', two.map((g) => g.name), ['NVIDIA GeForce RTX 4090', 'NVIDIA GeForce GTX 1070 Ti']);
eq('MiB to bytes', [two[0].total, two[0].used], [24564 * MiB, 1900 * MiB]);
eq('skips junk', parseNvidiaSmi('NVIDIA-SMI has failed\n'), []);
eq('[N/A] memory is skipped', parseNvidiaSmi('Some GPU, [N/A], [N/A]'), []);

eq('matches the adapter label', pickGpu(two, 'NVIDIA GeForce GTX 1070 Ti · nvidia · pascal')?.name, 'NVIDIA GeForce GTX 1070 Ti');
eq('else the most free', pickGpu(two, 'something else')?.name, 'NVIDIA GeForce RTX 4090');
eq('no GPUs', pickGpu([], 'x'), null);

eq('24 GB card, 1.9 in use: 19 GB', suggestBytes({ total: 24 * GB, used: 1.9 * GB }) / GB, 19);
eq('8 GB card, 0.5 in use: 5 GB', suggestBytes({ total: 8 * GB, used: 0.5 * GB }) / GB, 5);
eq('80 GB card: a tenth kept back', suggestBytes({ total: 80 * GB, used: 0 }) / GB, 72);
eq('nearly full: 0', suggestBytes({ total: 8 * GB, used: 7 * GB }), 0);
eq('unknown: null', suggestBytes(null), null);

// macOS Apple Silicon vm_stat parsing: free + inactive + speculative + purgeable.
const vmSample = [
    'Mach Virtual Memory Statistics: (page size of 16384 bytes)',
    'Pages free:                                65536.',
    'Pages active:                             524288.',
    'Pages inactive:                           917504.',
    'Pages speculative:                         65536.',
    'Pages throttled:                               0.',
    'Pages wired down:                         262144.',
    'Pages purgeable:                          131072.',
    '"Translation faults":                  123456789.',
].join('\n');
// (65536 + 917504 + 65536 + 131072) * 16384 = 1,179,648 * 16384 = 18 GiB
eq('parseVmStat sums free + inactive + speculative + purgeable', parseVmStat(vmSample), 18 * GB);
eq('parseVmStat handles missing speculative/purgeable',
    parseVmStat('Mach Virtual Memory Statistics: (page size of 4096 bytes)\nPages free: 100.\nPages inactive: 200.\n'),
    300 * 4096);
eq('parseVmStat returns null on junk', parseVmStat('not vm_stat output'), null);

// On a 32 GB Mac with 18 GB reclaimable (only 1 GB free), Metal budget is 24 GB,
// used is 32 - 18 = 14 GB, leaving 10 GB free and 7 GB suggested (not 0!).
const mac = appleMemory(32 * GB, parseVmStat(vmSample));
eq('appleMemory reports 75% total and non-reclaimable used', [mac.total, mac.used, mac.shared], [24 * GB, 14 * GB, true]);
eq('appleMemory enables positive suggestBytes on macOS', suggestBytes(mac) / GB, 7);
eq('appleMemory clamps used to >= 0 if purgeable overlaps', appleMemory(16 * GB, 20 * GB).used, 0);
eq('appleMemory clamps used to <= total under real pressure', appleMemory(16 * GB, 1 * GB).used, 12 * GB);

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
