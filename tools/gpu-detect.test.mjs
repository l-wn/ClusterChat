// Unit tests for web/gpu-table.js and web/gpu-detect.js: renderer cleaning,
// longest-substring & token-boundary GPU matching, multi-SKU ambiguity, Apple
// Silicon unified memory, integrated GPUs, masked/software renderers, budget
// math, learned ceiling integration, and user override persistence.
//
//   node tools/gpu-detect.test.mjs

import {
    cleanRendererName,
    parseExplicitGb,
    isSoftwareRenderer,
    isMaskedRenderer,
    matchGpuString,
} from '../web/gpu-table.js';
import {
    createHardwareStore,
    computeBudget,
    classifyHardware,
    HIGH_VRAM_WARN_GB,
    ABSOLUTE_MAX_GB,
} from '../web/gpu-detect.js';
import { createCeilingStore, gpuFingerprint } from '../web/gpu-ceiling.js';
import { highVramWarning } from '../web/gpu-ui.js';

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};

function memoryStorage() {
    const map = new Map();
    return {
        getItem: (k) => (map.has(k) ? map.get(k) : null),
        setItem: (k, v) => { map.set(k, String(v)); },
        removeItem: (k) => { map.delete(k); },
    };
}

console.log('cleanRendererName & parseExplicitGb');
{
    ok('strips Windows ANGLE D3D11 wrapper',
        cleanRendererName('ANGLE (NVIDIA, NVIDIA GeForce RTX 2060 SUPER Direct3D11 vs_5_0 ps_5_0, D3D11)')
        === 'NVIDIA GeForce RTX 2060 SUPER');
    ok('strips ANGLE Metal wrapper on macOS',
        cleanRendererName('ANGLE (Apple, ANGLE Metal Renderer: Apple M4 Pro, Unspecified Version)')
        === 'Apple M4 Pro');
    ok('strips trademarks and PCI hex IDs',
        cleanRendererName('ANGLE (Intel, Intel(R) UHD Graphics (0x00008A56) Direct3D11 vs_5_0 ps_5_0, D3D11)')
        === 'Intel UHD Graphics');
    ok('preserves renderer name when Mesa parenthetical contains commas inside ANGLE',
        cleanRendererName('ANGLE (AMD, AMD Radeon RX 6700 XT (radeonsi, navi22, LLVM 15.0.7), OpenGL 4.6)')
        === 'AMD Radeon RX 6700 XT');
    ok('strips Linux NVIDIA /PCIe/SSE2 suffix',
        cleanRendererName('NVIDIA GeForce RTX 3070/PCIe/SSE2') === 'NVIDIA GeForce RTX 3070');
    ok('parses explicit GB from driver string',
        parseExplicitGb('NVIDIA GeForce RTX 3060 12GB') === 12
        && parseExplicitGb('AMD Radeon RX 6700 XT 12 GB') === 12
        && parseExplicitGb('NVIDIA GeForce RTX 4060') === null);
}

console.log('\nmatchGpuString: discrete, longest-match, suffixes, and token boundaries');
{
    const m4070tiSuper = matchGpuString('ANGLE (NVIDIA, NVIDIA GeForce RTX 4070 Ti SUPER Direct3D11 vs_5_0 ps_5_0, D3D11)');
    ok('RTX 4070 Ti SUPER matches 16 GB (beats RTX 4070 Ti and RTX 4070)',
        m4070tiSuper.kind === 'discrete' && m4070tiSuper.vramGb === 16 && !m4070tiSuper.variants,
        JSON.stringify(m4070tiSuper));

    const m4090Lap = matchGpuString('ANGLE (NVIDIA, NVIDIA GeForce RTX 4090 Laptop GPU Direct3D11 vs_5_0 ps_5_0, D3D11)');
    ok('RTX 4090 Laptop GPU matches 16 GB (beats desktop 24 GB)',
        m4090Lap.kind === 'discrete' && m4090Lap.vramGb === 16, JSON.stringify(m4090Lap));

    const m5090Lap = matchGpuString('ANGLE (NVIDIA, NVIDIA GeForce RTX 5090 Laptop GPU Direct3D11 vs_5_0 ps_5_0, D3D11)');
    const m5090Desk = matchGpuString('ANGLE (NVIDIA, NVIDIA GeForce RTX 5090 Direct3D11 vs_5_0 ps_5_0, D3D11)');
    ok('RTX 5090 Laptop (24 GB) vs Desktop (32 GB)',
        m5090Lap.vramGb === 24 && m5090Desk.vramGb === 32);

    const m7900xtx = matchGpuString('AMD Radeon RX 7900 XTX (radeonsi, navi31)');
    const m7900xt = matchGpuString('AMD Radeon RX 7900 XT (radeonsi, navi31)');
    ok('RX 7900 XTX (24 GB) beats RX 7900 XT (20 GB)',
        m7900xtx.vramGb === 24 && m7900xt.vramGb === 20);

    // Workstation disambiguation & token boundaries.
    const q4000 = matchGpuString('NVIDIA Quadro RTX 4000');
    const a4000 = matchGpuString('NVIDIA RTX A4000');
    const ada4000 = matchGpuString('NVIDIA RTX 4000 Ada Generation');
    const ada4000Lap = matchGpuString('NVIDIA RTX 4000 Ada Generation Laptop GPU');
    const pro4000 = matchGpuString('NVIDIA RTX PRO 4000 Blackwell');
    ok('workstation 4000 family separates Quadro (8), A4000 (16), Ada (20), Ada Laptop (12), PRO (24)',
        q4000.vramGb === 8 && a4000.vramGb === 16 && ada4000.vramGb === 20
        && ada4000Lap.vramGb === 12 && pro4000.vramGb === 24,
        JSON.stringify([q4000.vramGb, a4000.vramGb, ada4000.vramGb, ada4000Lap.vramGb, pro4000.vramGb]));

    // Intel Arc discrete vs integrated.
    const arc770 = matchGpuString('ANGLE (Intel, Intel(R) Arc(TM) A770 Graphics Direct3D11 vs_5_0 ps_5_0, D3D11)');
    const arcB580 = matchGpuString('ANGLE (Intel, Intel(R) Arc(TM) B580 Graphics Direct3D11 vs_5_0 ps_5_0, D3D11)');
    const arcIgpu = matchGpuString('ANGLE (Intel, Intel(R) Arc(TM) Graphics Direct3D11 vs_5_0 ps_5_0, D3D11)');
    ok('Intel Arc A770 is ambiguous discrete [8, 16], B580 is discrete 12, Arc Graphics is integrated',
        arc770.kind === 'discrete' && arc770.vramGb === 8 && JSON.stringify(arc770.variants) === '[8,16]'
        && arcB580.kind === 'discrete' && arcB580.vramGb === 12
        && arcIgpu.kind === 'integrated',
        JSON.stringify({ arc770, arcB580, arcIgpu }));
}

console.log('\nmatchGpuString: multi-SKU ambiguity, explicit GB, Apple Silicon, integrated, masked, software');
{
    const m3060 = matchGpuString('ANGLE (NVIDIA, NVIDIA GeForce RTX 3060 Direct3D11 vs_5_0 ps_5_0, D3D11)');
    const m3060Explicit = matchGpuString('NVIDIA GeForce RTX 3060 12GB');
    const m4060ti = matchGpuString('NVIDIA GeForce RTX 4060 Ti');
    const m9060xt = matchGpuString('AMD Radeon RX 9060 XT');
    const m1060 = matchGpuString('NVIDIA GeForce GTX 1060');
    ok('multi-VRAM SKUs pick conservative minimum and return variant choices',
        m3060.vramGb === 8 && JSON.stringify(m3060.variants) === '[8,12]'
        && m4060ti.vramGb === 8 && JSON.stringify(m4060ti.variants) === '[8,16]'
        && m9060xt.vramGb === 8 && JSON.stringify(m9060xt.variants) === '[8,16]'
        && m1060.vramGb === 3 && JSON.stringify(m1060.variants) === '[3,6]');
    ok('explicit "12GB" in string resolves multi-SKU ambiguity',
        m3060Explicit.kind === 'discrete' && m3060Explicit.vramGb === 12 && m3060Explicit.variants === null);

    const m4pro = matchGpuString('ANGLE (Apple, ANGLE Metal Renderer: Apple M4 Pro, Unspecified Version)');
    ok('Apple M4 Pro matches apple with minRamGb 24 and options [24, 48, 64]',
        m4pro.kind === 'apple' && m4pro.minRamGb === 24 && JSON.stringify(m4pro.options) === '[24,48,64]');

    const uhd = matchGpuString('ANGLE (Intel, Intel(R) UHD Graphics Direct3D11 vs_5_0 ps_5_0, D3D11)');
    const amdIgpu = matchGpuString('ANGLE (AMD, AMD Radeon(TM) Graphics Direct3D11 vs_5_0 ps_5_0, D3D11)');
    const r780m = matchGpuString('AMD Radeon 780M Graphics');
    ok('integrated Intel/AMD strings classify as integrated',
        uhd.kind === 'integrated' && amdIgpu.kind === 'integrated' && r780m.kind === 'integrated');

    // Masked browsers MUST NOT be scored as GTX 980 or Apple M1.
    const ffNvidia = matchGpuString('ANGLE (NVIDIA, NVIDIA GeForce GTX 980 Direct3D11 vs_5_0 ps_5_0), or similar');
    const ffApple = matchGpuString('Apple M1, or similar');
    const safari = matchGpuString('Apple GPU');
    const ffRfp = matchGpuString('Mozilla');
    const generic = matchGpuString('Generic Renderer');
    ok('Firefox ", or similar", Safari "Apple GPU", RFP "Mozilla", and Generic Renderer are masked',
        ffNvidia.kind === 'masked' && ffNvidia.vendorHint === 'nvidia'
        && ffApple.kind === 'masked' && ffApple.vendorHint === 'apple'
        && safari.kind === 'masked' && safari.vendorHint === 'apple'
        && ffRfp.kind === 'masked'
        && generic.kind === 'masked'
        && isMaskedRenderer(''));

    ok('software renderers are detected',
        isSoftwareRenderer('ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero)), SwiftShader driver)')
        && matchGpuString('llvmpipe (LLVM 15.0.7, 256 bits)').kind === 'software'
        && matchGpuString('Microsoft Basic Render Driver').kind === 'software');
}

console.log('\ncomputeBudget & classifyHardware');
{
    const b8 = computeBudget({ kind: 'discrete', capacityGb: 8 });
    const b12 = computeBudget({ kind: 'discrete', capacityGb: 12 });
    const b24 = computeBudget({ kind: 'discrete', capacityGb: 24 });
    const b48 = computeBudget({ kind: 'discrete', capacityGb: 48 });
    ok('discrete safeMaxGb leaves OS/browser headroom and hardMaxGb is finite',
        b8.safeMaxGb === 6 && b8.hardMaxGb === 8
        && b12.safeMaxGb === 9 && b12.hardMaxGb === 12
        && b24.safeMaxGb === 18 && b24.hardMaxGb === 24
        && b48.safeMaxGb === 36 && b48.hardMaxGb === 48);

    const mac24 = computeBudget({ kind: 'unified', capacityGb: 24 });
    const mac128 = computeBudget({ kind: 'unified', capacityGb: 128 });
    ok('unified memory uses ~50% safe cap and ~75% Metal ceiling capped at ABSOLUTE_MAX_GB',
        mac24.safeMaxGb === 12 && mac24.hardMaxGb === 18
        && mac128.safeMaxGb === 64 && mac128.hardMaxGb === ABSOLUTE_MAX_GB);

    const iUnknown = computeBudget({ kind: 'integrated', deviceMemoryGb: null });
    const i8 = computeBudget({ kind: 'integrated', deviceMemoryGb: 8 });
    const i16 = computeBudget({ kind: 'integrated', deviceMemoryGb: 16 });
    const i32 = computeBudget({ kind: 'integrated', deviceMemoryGb: 32 });
    ok('integrated GPUs use conservative min(4, floor(deviceMemory * 0.25)) or 2 GB when unknown',
        iUnknown.safeMaxGb === 2 && i8.safeMaxGb === 2 && i16.safeMaxGb === 4 && i32.safeMaxGb === 4);

    // Learned crash ceiling tightens BOTH safeMaxGb and hardMaxGb so Danger Zone
    // never offers a limit the engine will ignore.
    const ceilStore = createCeilingStore(memoryStorage());
    const hwStore = createHardwareStore(memoryStorage());
    const renderer = 'ANGLE (NVIDIA, NVIDIA GeForce RTX 4070 Direct3D11 vs_5_0 ps_5_0, D3D11)';
    const key = gpuFingerprint('nvidia · ada', renderer);
    ceilStore.record(key, { lastGoodBytes: 6 * 2 ** 30, reason: 'device-lost' });
    const capped = classifyHardware({
        hasWebGpu: true, hasAdapter: true, isFallbackAdapter: false,
        adapterLabel: 'nvidia · ada', adapterInfo: { vendor: 'nvidia', architecture: 'ada' },
        webglRenderer: renderer,
    }, { ceilingStore: ceilStore, hardwareStore: hwStore });
    ok('learned crash ceiling caps both safeMaxGb and hardMaxGb (no no-op Danger Zone)',
        capped.state === 'matched' && capped.gpuKey === key
        && capped.hardwareSafeGb === 9 && capped.safeMaxGb === 5 && capped.hardMaxGb === 5
        && capped.cappedByCeiling === true && capped.wasMasked === false,
        JSON.stringify({ hw: capped.hardwareSafeGb, safe: capped.safeMaxGb, hard: capped.hardMaxGb, cap: capped.cappedByCeiling }));

    // Ceiling between hardwareSafeGb (12) and rawHardMaxGb (16) caps hardMaxGb at 13.
    const midCeil = computeBudget({ kind: 'discrete', capacityGb: 16, learnedCeilingBytes: 13.5 * 2 ** 30 });
    ok('ceiling above safeMaxGb still bounds hardMaxGb and sets cappedByCeiling',
        midCeil.safeMaxGb === 12 && midCeil.hardMaxGb === 13 && midCeil.cappedByCeiling === true,
        JSON.stringify(midCeil));

    // Software WebGL renderer does NOT block lending when WebGPU adapter is real.
    const swWebglRealGpu = classifyHardware({
        hasWebGpu: true, hasAdapter: true, isFallbackAdapter: false,
        adapterLabel: 'nvidia · ada', adapterInfo: { vendor: 'nvidia', architecture: 'ada' },
        webglRenderer: 'ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero)), SwiftShader driver)',
    }, { hardwareStore: createHardwareStore(memoryStorage()) });
    ok('software WebGL with real WebGPU adapter falls back to masked (canLend=true), not no-gpu',
        swWebglRealGpu.state === 'masked' && swWebglRealGpu.canLend === true
        && swWebglRealGpu.needsHardwarePick === true && swWebglRealGpu.softwareWebgl === true
        && swWebglRealGpu.effectiveWebglRenderer === null,
        JSON.stringify(swWebglRealGpu));

    // Dual-GPU vendor mismatch: WebGPU on Intel, WebGL on NVIDIA -> never applies NVIDIA budget!
    const dualMismatch = classifyHardware({
        hasWebGpu: true, hasAdapter: true, isFallbackAdapter: false,
        adapterLabel: 'intel · gen-12lp', adapterInfo: { vendor: 'intel', architecture: 'gen-12lp' },
        webglRenderer: 'ANGLE (NVIDIA, NVIDIA GeForce RTX 4090 Direct3D11 vs_5_0 ps_5_0, D3D11)',
    }, { hardwareStore: createHardwareStore(memoryStorage()) });
    ok('WebGPU/WebGL vendor mismatch rejects discrete WebGL budget and requires hardware pick',
        dualMismatch.state === 'masked' && dualMismatch.needsHardwarePick === true
        && dualMismatch.vendorMismatch?.webgpuVendor === 'intel'
        && dualMismatch.vendorMismatch?.webglVendor === 'nvidia'
        && dualMismatch.effectiveWebglRenderer === null
        && dualMismatch.gpuKey === 'intel · gen-12lp',
        JSON.stringify(dualMismatch));

    // Anti-bypass: positively identified integrated & single-SKU discrete cards ignore
    // hardwareStore overrides; multi-SKU cards reject out-of-spec overrides.
    const tamperStore = createHardwareStore(memoryStorage());
    const uhdRenderer = 'ANGLE (Intel, Intel(R) UHD Graphics Direct3D11 vs_5_0 ps_5_0, D3D11)';
    tamperStore.set(gpuFingerprint('intel · gen-12lp', uhdRenderer), { capacityGb: 32, kind: 'discrete' });
    const uhdStrict = classifyHardware({
        hasWebGpu: true, hasAdapter: true, isFallbackAdapter: false,
        adapterLabel: 'intel · gen-12lp', adapterInfo: { vendor: 'intel', architecture: 'gen-12lp' },
        webglRenderer: uhdRenderer,
    }, { hardwareStore: tamperStore });
    ok('positively identified integrated GPU ignores 32 GB override in hardwareStore',
        uhdStrict.state === 'integrated' && uhdStrict.safeMaxGb === 2 && uhdStrict.wasMasked === false,
        JSON.stringify(uhdStrict));

    const gtx1650Renderer = 'ANGLE (NVIDIA, NVIDIA GeForce GTX 1650 Direct3D11 vs_5_0 ps_5_0, D3D11)';
    tamperStore.set(gpuFingerprint('nvidia · turing', gtx1650Renderer), { capacityGb: 32, kind: 'discrete' });
    const gtx1650Strict = classifyHardware({
        hasWebGpu: true, hasAdapter: true, isFallbackAdapter: false,
        adapterLabel: 'nvidia · turing', adapterInfo: { vendor: 'nvidia', architecture: 'turing' },
        webglRenderer: gtx1650Renderer,
    }, { hardwareStore: tamperStore });
    ok('positively identified single-SKU discrete GPU ignores 32 GB override in hardwareStore',
        gtx1650Strict.state === 'matched' && gtx1650Strict.capacityGb === 4 && gtx1650Strict.safeMaxGb === 2
        && gtx1650Strict.wasMasked === false,
        JSON.stringify(gtx1650Strict));

    const rtx3060Renderer = 'ANGLE (NVIDIA, NVIDIA GeForce RTX 3060 Direct3D11 vs_5_0 ps_5_0, D3D11)';
    const rtx3060Key = gpuFingerprint('nvidia · ampere', rtx3060Renderer);
    tamperStore.set(rtx3060Key, { capacityGb: 32, kind: 'discrete' });
    const rtx3060Bad = classifyHardware({
        hasWebGpu: true, hasAdapter: true, isFallbackAdapter: false,
        adapterLabel: 'nvidia · ampere', adapterInfo: { vendor: 'nvidia', architecture: 'ampere' },
        webglRenderer: rtx3060Renderer,
    }, { hardwareStore: tamperStore });
    tamperStore.set(rtx3060Key, { capacityGb: 12, kind: 'discrete' });
    const rtx3060Good = classifyHardware({
        hasWebGpu: true, hasAdapter: true, isFallbackAdapter: false,
        adapterLabel: 'nvidia · ampere', adapterInfo: { vendor: 'nvidia', architecture: 'ampere' },
        webglRenderer: rtx3060Renderer,
    }, { hardwareStore: tamperStore });
    ok('multi-SKU RTX 3060 rejects 32 GB override (falls back to 8 GB) but accepts valid 12 GB variant',
        rtx3060Bad.capacityGb === 8 && rtx3060Good.capacityGb === 12 && rtx3060Good.safeMaxGb === 9,
        JSON.stringify({ bad: rtx3060Bad.capacityGb, good: rtx3060Good.capacityGb }));

    // Ambiguous Apple Silicon lifted by navigator.deviceMemory + user override.
    const macProbe = {
        hasWebGpu: true, hasAdapter: true, isFallbackAdapter: false,
        adapterLabel: 'apple · metal-3',
        webglRenderer: 'ANGLE (Apple, ANGLE Metal Renderer: Apple M4 Pro, Unspecified Version)',
        deviceMemoryGb: 32,
    };
    const macAuto = classifyHardware(macProbe, { hardwareStore: hwStore });
    ok('Apple M4 Pro lifts floor with deviceMemory=32 (safe 16 GB) and stays ambiguous for 1-click chips',
        macAuto.state === 'ambiguous' && macAuto.capacityGb === 32 && macAuto.safeMaxGb === 16
        && macAuto.choiceKind === 'ram' && macAuto.choices.includes(48));

    hwStore.set(macAuto.gpuKey, { capacityGb: 48, kind: 'unified' });
    const macPicked = classifyHardware(macProbe, { hardwareStore: hwStore });
    ok('saved hardware override unlocks 48 GB Mac (safe 24 GB, danger 36 GB)',
        macPicked.capacityGb === 48 && macPicked.safeMaxGb === 24 && macPicked.hardMaxGb === 36
        && macPicked.hasOverride === true);

    // Masked browser requires hardware pick until saved.
    const safariProbe = {
        hasWebGpu: true, hasAdapter: true, isFallbackAdapter: false,
        adapterLabel: 'apple', webglRenderer: 'Apple GPU',
    };
    const safariMasked = classifyHardware(safariProbe, { hardwareStore: hwStore });
    ok('Safari "Apple GPU" starts masked with needsHardwarePick=true',
        safariMasked.state === 'masked' && safariMasked.needsHardwarePick === true && safariMasked.vendorHint === 'apple');

    hwStore.set(safariMasked.gpuKey, { capacityGb: 16, kind: 'unified' });
    const safariUnlocked = classifyHardware(safariProbe, { hardwareStore: hwStore });
    ok('picking a tier on Safari clears needsHardwarePick and computes unified budget',
        safariUnlocked.needsHardwarePick === false && safariUnlocked.state === 'matched'
        && safariUnlocked.safeMaxGb === 8 && safariUnlocked.hardMaxGb === 12);

    // Opportunistic memoryHeaps resolves multi-SKU discrete GPU.
    const heapResolved = classifyHardware({
        hasWebGpu: true, hasAdapter: true, isFallbackAdapter: false,
        adapterLabel: 'nvidia · ada', webglRenderer: 'NVIDIA GeForce RTX 4060 Ti',
        memoryHeapBytes: 16 * 2 ** 30,
    }, { hardwareStore: createHardwareStore(memoryStorage()) });
    ok('opportunistic memoryHeaps resolves RTX 4060 Ti 16 GB variant directly',
        heapResolved.state === 'matched' && heapResolved.capacityGb === 16 && heapResolved.safeMaxGb === 12);

    // Fallback adapter -> no-gpu.
    const fallback = classifyHardware({
        hasWebGpu: true, hasAdapter: true, isFallbackAdapter: true,
        adapterLabel: 'swiftshader', webglRenderer: 'NVIDIA GeForce RTX 4090',
    });
    ok('isFallbackAdapter always yields no-gpu', fallback.state === 'no-gpu' && fallback.canLend === false);

    // High-VRAM warning above 32 GB.
    ok('highVramWarning triggers only above HIGH_VRAM_WARN_GB (32 GB)',
        highVramWarning(HIGH_VRAM_WARN_GB) === '' && highVramWarning(HIGH_VRAM_WARN_GB + 1).includes('32 GB'));
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
