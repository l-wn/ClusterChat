// Client-side GPU detection, VRAM/unified-RAM budget calculation, and
// localStorage-backed hardware override persistence.
//
// Pure and DOM-free at import time so Node unit tests and tools/parse.test.mjs
// can import it cleanly. Browser probing runs only inside `probeHardware()` /
// `detectGpu()`.

import { adapterLabel, gpuFingerprint, DEFAULT_GPU_KEY } from './gpu-ceiling.js';
import { matchGpuString, inferVendorHint } from './gpu-table.js';

export const HARDWARE_STORAGE_KEY = 'chattorrent.gpu-hardware.v1';

// Lending above 32 GB is allowed for high-VRAM workstation cards and large
// Apple Silicon Macs, but always carries a stability warning because browser
// GPU processes can still hit tab/driver allocation limits well below physical
// memory.
export const HIGH_VRAM_WARN_GB = 32;
export const ABSOLUTE_MAX_GB = 96;

// Picker tiers for masked/unknown GPUs (Firefox, Safari non-Apple, Brave,
// unrecognized cards, or WebGL/WebGPU vendor mismatches). `capacityGb: 0`
// represents "Not sure / Integrated".
export const VRAM_TIERS = Object.freeze([
    { id: 'integrated', label: 'Not sure / Integrated', shortLabel: 'Integrated', capacityGb: 0, kind: 'integrated' },
    { id: '4',  label: '4 GB',    shortLabel: '4 GB',    capacityGb: 4,  kind: 'discrete' },
    { id: '6',  label: '6 GB',    shortLabel: '6 GB',    capacityGb: 6,  kind: 'discrete' },
    { id: '8',  label: '8 GB',    shortLabel: '8 GB',    capacityGb: 8,  kind: 'discrete' },
    { id: '12', label: '12 GB',   shortLabel: '12 GB',   capacityGb: 12, kind: 'discrete' },
    { id: '16', label: '16 GB',   shortLabel: '16 GB',   capacityGb: 16, kind: 'discrete' },
    { id: '24', label: '24 GB',   shortLabel: '24 GB',   capacityGb: 24, kind: 'discrete' },
    { id: '32', label: '32+ GB',  shortLabel: '32+ GB',  capacityGb: 32, kind: 'discrete' },
]);

// Picker tiers when the browser hides the exact chip but confirms Apple
// hardware (Safari "Apple GPU" or Firefox "Apple M1, or similar").
export const MAC_RAM_TIERS = Object.freeze([
    { id: '8',  label: '8 GB',    shortLabel: '8 GB',    capacityGb: 8,  kind: 'unified' },
    { id: '16', label: '16 GB',   shortLabel: '16 GB',   capacityGb: 16, kind: 'unified' },
    { id: '24', label: '24 GB',   shortLabel: '24 GB',   capacityGb: 24, kind: 'unified' },
    { id: '32', label: '32 GB',   shortLabel: '32 GB',   capacityGb: 32, kind: 'unified' },
    { id: '48', label: '48 GB',   shortLabel: '48 GB',   capacityGb: 48, kind: 'unified' },
    { id: '64', label: '64+ GB',  shortLabel: '64+ GB',  capacityGb: 64, kind: 'unified' },
]);

// Persist user-confirmed GPU VRAM / unified RAM selections per gpuKey.
// Mirrors createCeilingStore() and never throws when storage is unavailable.
export function createHardwareStore(storage = null, { key = HARDWARE_STORAGE_KEY } = {}) {
    const store = storage ?? (() => {
        try { return globalThis.localStorage ?? null; }
        catch { return null; }
    })();

    function loadRaw() {
        if (!store) return {};
        try {
            const parsed = JSON.parse(store.getItem(key));
            if (parsed && typeof parsed === 'object' && parsed.v === 1
                && parsed.gpus && typeof parsed.gpus === 'object') {
                return { ...parsed.gpus };
            }
        } catch { /* corrupt or blocked storage */ }
        return {};
    }

    function saveRaw(gpus) {
        if (!store) return;
        try {
            store.setItem(key, JSON.stringify({ v: 1, gpus }));
        } catch { /* quota or blocked storage */ }
    }

    return {
        get(gpuKey) {
            if (!gpuKey) return null;
            const rec = loadRaw()[gpuKey];
            if (!rec || typeof rec !== 'object') return null;
            if (!['discrete', 'unified', 'integrated'].includes(rec.kind)) return null;
            if (!Number.isFinite(rec.capacityGb) || rec.capacityGb < 0) return null;
            return rec;
        },

        set(gpuKey, { capacityGb, kind }) {
            const k = gpuKey || DEFAULT_GPU_KEY;
            if (!['discrete', 'unified', 'integrated'].includes(kind)) return null;
            const cap = kind === 'integrated' ? 0 : Math.max(1, Math.round(Number(capacityGb) || 0));
            const raw = loadRaw();
            const rec = { capacityGb: cap, kind, at: Date.now() };
            raw[k] = rec;
            saveRaw(raw);
            return rec;
        },

        clear(gpuKey) {
            if (!gpuKey) return;
            const raw = loadRaw();
            if (!(gpuKey in raw)) return;
            delete raw[gpuKey];
            saveRaw(raw);
        },
    };
}

// Compute safeMaxGb (default slider ceiling) and hardMaxGb (Danger Zone upper
// bound, never Infinity) from hardware kind, total memory, deviceMemory, and
// any active learned crash ceiling. Both safeMaxGb and hardMaxGb are bounded by
// learnedCeilingBytes so the UI never offers a GB limit the engine will ignore.
export function computeBudget({ kind, capacityGb = 0, deviceMemoryGb = null, learnedCeilingBytes = null } = {}) {
    let hardwareSafeGb = 2;
    let rawHardMaxGb = 4;

    if (kind === 'discrete' && capacityGb > 0) {
        // Leave OS/browser/compositor headroom: min(75% of VRAM, VRAM - 2 GB),
        // floored at 1 GB (e.g. 4->2, 6->4, 8->6, 12->9, 16->12, 24->18, 32->24, 48->36).
        hardwareSafeGb = Math.max(1, Math.min(Math.floor(capacityGb * 0.75), Math.max(1, Math.floor(capacityGb) - 2)));
        rawHardMaxGb = Math.max(hardwareSafeGb, Math.min(ABSOLUTE_MAX_GB, Math.round(capacityGb)));
    } else if (kind === 'unified' && capacityGb > 0) {
        // Unified memory is shared with the OS and browser: ~50% is the safe
        // browser tab budget, and ~75% is the Metal wired-memory ceiling.
        hardwareSafeGb = Math.max(1, Math.min(ABSOLUTE_MAX_GB, Math.floor(capacityGb * 0.50)));
        rawHardMaxGb = Math.max(hardwareSafeGb, Math.min(ABSOLUTE_MAX_GB, Math.floor(capacityGb * 0.75)));
    } else {
        // Integrated / shared-memory GPU: conservative cap of min(4 GB, 25% of
        // system RAM), defaulting to 2 GB when system RAM is unknown or 8 GB.
        const dm = Number(deviceMemoryGb);
        hardwareSafeGb = dm > 0 ? Math.max(1, Math.min(4, Math.floor(dm * 0.25))) : 2;
        const sharedCap = dm > 0 ? Math.floor(dm * 0.50) : 4;
        rawHardMaxGb = Math.max(hardwareSafeGb + 2, Math.min(8, sharedCap));
    }

    const hasCeiling = Number.isFinite(learnedCeilingBytes) && learnedCeilingBytes > 0;
    const ceilingGb = hasCeiling ? Math.max(1, Math.floor(learnedCeilingBytes / 2 ** 30)) : Infinity;
    const safeMaxGb = Math.min(hardwareSafeGb, ceilingGb);
    const hardMaxGb = Math.max(safeMaxGb, Math.min(rawHardMaxGb, ceilingGb));
    const cappedByCeiling = hasCeiling && ceilingGb < rawHardMaxGb;

    return {
        hardwareSafeGb,
        safeMaxGb,
        hardMaxGb,
        cappedByCeiling,
        learnedCeilingBytes: hasCeiling ? learnedCeilingBytes : null,
    };
}

// Pure classification from a raw hardware probe + optional stores.
export function classifyHardware(probe, { ceilingStore = null, hardwareStore = null } = {}) {
    const {
        hasWebGpu = false,
        hasAdapter = false,
        isFallbackAdapter = false,
        adapterLabel: aLabel = null,
        adapterInfo = null,
        memoryHeapBytes = null,
        webglRenderer = null,
        deviceMemoryGb = null,
        isWindows = false,
    } = probe ?? {};

    const adapterVendor = inferVendorHint('', adapterInfo);
    const webglVendor = inferVendorHint(webglRenderer, null);
    const rawMatch = matchGpuString(webglRenderer, adapterInfo);

    // Lending capability depends on WebGPU, never on whether WebGL fell back to
    // software (SwiftShader/llvmpipe). A real WebGPU adapter with software WebGL
    // falls through to `masked` so the user can declare their GPU tier.
    if (!hasWebGpu || !hasAdapter || isFallbackAdapter) {
        const gpuKey = gpuFingerprint(aLabel, null);
        return {
            state: 'no-gpu',
            canLend: false,
            needsHardwarePick: false,
            wasMasked: false,
            gpuKey,
            adapterLabel: aLabel,
            webglRenderer,
            effectiveWebglRenderer: null,
            displayName: aLabel || 'No WebGPU adapter',
            kind: null,
            capacityGb: null,
            hardwareSafeGb: 0,
            safeMaxGb: 0,
            hardMaxGb: 0,
            cappedByCeiling: false,
            learnedCeilingBytes: null,
            choices: null,
            choiceKind: null,
            hasOverride: false,
            isWindows: !!isWindows,
            vendorHint: adapterVendor ?? rawMatch.vendorHint,
            vendorMismatch: null,
            softwareWebgl: rawMatch.kind === 'software',
        };
    }

    // Cross-check WebGL renderer against WebGPU adapter vendor so a dual-GPU
    // machine where WebGL picked the discrete card and WebGPU stayed on the
    // integrated GPU never applies the discrete card's budget to the iGPU.
    const softwareWebgl = rawMatch.kind === 'software';
    const vendorMismatch = !softwareWebgl && !!adapterVendor && !!webglVendor && adapterVendor !== webglVendor
        ? { webgpuVendor: adapterVendor, webglVendor, webglName: rawMatch.displayName }
        : null;
    const effectiveWebglRenderer = (softwareWebgl || vendorMismatch) ? null : webglRenderer;

    const gpuKey = gpuFingerprint(aLabel, effectiveWebglRenderer);
    const legacyKey = effectiveWebglRenderer && aLabel ? gpuFingerprint(aLabel) : null;
    const ceilingRec = ceilingStore?.get?.(gpuKey) ?? (legacyKey ? ceilingStore?.get?.(legacyKey) : null) ?? null;
    const learnedCeilingBytes = ceilingRec?.safeBytes ?? null;

    const match = (softwareWebgl || vendorMismatch)
        ? { kind: 'masked', displayName: aLabel || 'GPU hidden by browser', vendorHint: adapterVendor }
        : rawMatch;

    const saved = hardwareStore?.get?.(gpuKey) ?? null;

    // Helper to build a finalized report once (state, kind, capacityGb) are decided.
    const build = ({ state, kind, capacityGb, displayName, choices = null,
                     choiceKind = null, hasOverride = false, wasMasked = false }) => {
        const budget = computeBudget({ kind, capacityGb, deviceMemoryGb, learnedCeilingBytes });
        return {
            state,
            canLend: true,
            needsHardwarePick: false,
            wasMasked,
            gpuKey,
            adapterLabel: aLabel,
            webglRenderer,
            effectiveWebglRenderer,
            displayName,
            kind,
            capacityGb,
            ...budget,
            choices,
            choiceKind,
            hasOverride,
            isWindows: !!isWindows,
            vendorHint: match.vendorHint,
            vendorMismatch,
            softwareWebgl,
        };
    };

    // Opportunistic Chrome developer flag `adapter.info.memoryHeaps` (DEVICE_LOCAL).
    const heapGb = Number.isFinite(memoryHeapBytes) && memoryHeapBytes >= 2 * 2 ** 30 && memoryHeapBytes <= 512 * 2 ** 30
        ? Math.round(memoryHeapBytes / 2 ** 30) : null;

    // 1. Apple Silicon detected by name (Chrome on macOS). Only accept saved
    //    overrides that match a real unified-RAM configuration for this chip.
    if (match.kind === 'apple') {
        const dm = Number(deviceMemoryGb) || 0;
        const floorRam = Math.max(match.minRamGb, dm);
        const options = [...new Set([...match.options, ...(floorRam > match.minRamGb ? [floorRam] : [])])]
            .sort((a, b) => a - b);
        const validSaved = saved && saved.kind === 'unified' && options.includes(saved.capacityGb) ? saved : null;
        const ramGb = validSaved ? validSaved.capacityGb : floorRam;
        return build({
            state: 'ambiguous',
            kind: 'unified',
            capacityGb: ramGb,
            displayName: match.displayName,
            choices: options,
            choiceKind: 'ram',
            hasOverride: !!validSaved,
        });
    }

    // 2. Matched discrete GPU (unambiguous or multi-VRAM SKU).
    //    Positively identified single-SKU cards cannot be redeclared to a larger
    //    tier via hardwareStore; multi-SKU cards only accept their shipped variants.
    if (match.kind === 'discrete') {
        if (match.variants && match.variants.length > 1) {
            const validSaved = saved && saved.kind === 'discrete' && match.variants.includes(saved.capacityGb)
                ? saved : null;
            if (validSaved) {
                return build({
                    state: 'ambiguous',
                    kind: 'discrete',
                    capacityGb: validSaved.capacityGb,
                    displayName: match.displayName,
                    choices: match.variants,
                    choiceKind: 'vram',
                    hasOverride: true,
                });
            }
            if (heapGb && match.variants.includes(heapGb)) {
                return build({
                    state: 'matched',
                    kind: 'discrete',
                    capacityGb: heapGb,
                    displayName: match.displayName,
                });
            }
            return build({
                state: 'ambiguous',
                kind: 'discrete',
                capacityGb: match.vramGb,
                displayName: match.displayName,
                choices: match.variants,
                choiceKind: 'vram',
            });
        }
        return build({
            state: 'matched',
            kind: 'discrete',
            capacityGb: match.vramGb,
            displayName: match.displayName,
        });
    }

    // 3. Integrated / shared-memory GPU. Positively identified iGPUs cannot be
    //    redeclared as discrete cards via hardwareStore (must use Danger Zone).
    if (match.kind === 'integrated') {
        return build({
            state: 'integrated',
            kind: 'integrated',
            capacityGb: 0,
            displayName: match.displayName,
        });
    }

    // 4. Masked, unrecognized, software-WebGL, or vendor-mismatched GPU.
    if (saved) {
        const isApple = match.vendorHint === 'apple' || saved.kind === 'unified';
        const label = saved.kind === 'integrated'
            ? 'Integrated / shared-memory GPU'
            : isApple
                ? `Apple Silicon (${saved.capacityGb} GB RAM)`
                : `Your GPU (${saved.capacityGb} GB VRAM)`;
        return build({
            state: saved.kind === 'integrated' ? 'integrated' : 'matched',
            kind: saved.kind,
            capacityGb: saved.capacityGb,
            displayName: label,
            hasOverride: true,
            wasMasked: true,
        });
    }

    return {
        state: 'masked',
        canLend: true,
        needsHardwarePick: true,
        wasMasked: true,
        gpuKey,
        adapterLabel: aLabel,
        webglRenderer,
        effectiveWebglRenderer,
        displayName: vendorMismatch
            ? `WebGPU (${vendorMismatch.webgpuVendor.toUpperCase()})`
            : match.vendorHint === 'apple' ? 'Apple GPU (model hidden)' : 'GPU hidden by browser',
        kind: null,
        capacityGb: null,
        hardwareSafeGb: 0,
        safeMaxGb: 0,
        hardMaxGb: 0,
        cappedByCeiling: false,
        learnedCeilingBytes,
        choices: null,
        choiceKind: 'tier',
        hasOverride: false,
        isWindows: !!isWindows,
        vendorHint: match.vendorHint,
        vendorMismatch,
        softwareWebgl,
    };
}

// Read WebGL UNMASKED_RENDERER_WEBGL (falling back to gl.RENDERER) using
// powerPreference: 'high-performance' to match WebGPU's adapter request, and
// release the temporary context immediately so no WebGL context slots leak.
export function readWebglInfo() {
    try {
        const canvas = typeof document !== 'undefined' && typeof document.createElement === 'function'
            ? document.createElement('canvas')
            : typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(1, 1) : null;
        if (!canvas) return { renderer: null, vendor: null };
        const attrs = { powerPreference: 'high-performance' };
        const gl = canvas.getContext('webgl2', attrs) || canvas.getContext('webgl', attrs);
        if (!gl) return { renderer: null, vendor: null };
        let renderer = null, vendor = null;
        try {
            const dbg = gl.getExtension('WEBGL_debug_renderer_info');
            if (dbg) {
                renderer = gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || null;
                vendor = gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) || null;
            }
            if (!renderer) renderer = gl.getParameter(gl.RENDERER) || null;
            if (!vendor) vendor = gl.getParameter(gl.VENDOR) || null;
        } finally {
            gl.getExtension('WEBGL_lose_context')?.loseContext?.();
        }
        return {
            renderer: typeof renderer === 'string' && renderer.trim() ? renderer.trim() : null,
            vendor: typeof vendor === 'string' && vendor.trim() ? vendor.trim() : null,
        };
    } catch {
        return { renderer: null, vendor: null };
    }
}

// Extract DEVICE_LOCAL heap bytes when Chrome's developer-features flag
// exposes `adapter.info.memoryHeaps` (bit 0x1 = DEVICE_LOCAL, bit 0x2 = HOST_VISIBLE).
function readDeviceLocalHeapBytes(info) {
    const heaps = info?.memoryHeaps;
    if (!Array.isArray(heaps) || !heaps.length) return null;
    // Prefer heaps that are DEVICE_LOCAL (1) and not HOST_VISIBLE (2) so
    // unified/shared heaps are not mistaken for dedicated VRAM.
    let dedicated = 0;
    for (const h of heaps) {
        const props = Number(h?.properties) || 0;
        const size = Number(h?.size) || 0;
        if ((props & 1) && !(props & 2) && size > 0) dedicated += size;
    }
    return dedicated > 0 ? dedicated : null;
}

function detectIsWindows() {
    try {
        const nav = globalThis.navigator;
        if (!nav) return false;
        const plat = nav.userAgentData?.platform || nav.platform || nav.userAgent || '';
        return /win/i.test(String(plat));
    } catch {
        return false;
    }
}

let cachedProbePromise = null;

// Probe WebGL + WebGPU + navigator.deviceMemory once per page load. Does not
// request a GPUDevice, so it is safe to run before user consent.
export function probeHardware({ force = false } = {}) {
    if (!force && cachedProbePromise) return cachedProbePromise;
    const p = (async () => {
        const nav = globalThis.navigator;
        const webgl = readWebglInfo();
        const deviceMemoryGb = Number.isFinite(nav?.deviceMemory) && nav.deviceMemory > 0
            ? nav.deviceMemory : null;
        const isWindows = detectIsWindows();
        const hasWebGpu = !!nav?.gpu;

        let adapter = null;
        if (hasWebGpu) {
            try {
                adapter = await nav.gpu.requestAdapter({ powerPreference: 'high-performance' });
            } catch {
                adapter = null;
            }
        }
        const info = adapter
            ? (adapter.info ?? (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo().catch(() => null) : null))
            : null;
        const isFallbackAdapter = !!(info?.isFallbackAdapter ?? adapter?.isFallbackAdapter);
        const aLabel = adapter ? await adapterLabel(adapter) : null;
        const memoryHeapBytes = readDeviceLocalHeapBytes(info);

        return {
            hasWebGpu,
            hasAdapter: !!adapter,
            isFallbackAdapter,
            adapterLabel: aLabel,
            adapterInfo: info ? {
                vendor: info.vendor ?? '',
                architecture: info.architecture ?? '',
                device: info.device ?? '',
                description: info.description ?? '',
            } : null,
            memoryHeapBytes,
            webglRenderer: webgl.renderer,
            webglVendor: webgl.vendor,
            deviceMemoryGb,
            isWindows,
        };
    })();
    if (!force) cachedProbePromise = p;
    return p;
}

// Clear the memoized probe (for unit tests).
export function resetProbeCache() {
    cachedProbePromise = null;
}

// Full detection entrypoint: probes hardware (memoized) and applies any saved
// hardware overrides and learned crash ceilings.
export async function detectGpu({ ceilingStore = null, hardwareStore = null, force = false } = {}) {
    const probe = await probeHardware({ force });
    return classifyHardware(probe, { ceilingStore, hardwareStore });
}
