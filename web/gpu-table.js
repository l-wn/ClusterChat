// Original GPU name-to-VRAM lookup tables and renderer-string matching helpers.
//
// Pure and DOM-free at import time so Node unit tests and browser modules can
// import it directly. Values are authored from vendor specifications, always
// using the minimum VRAM variant as the conservative default for multi-SKU
// names while listing all shipped sizes in `variants` so the UI can offer
// one-click correction chips.

// Helper to build a discrete GPU table entry. Multi-VRAM SKUs pass an array
// (sorted ascending) and default to the smallest shipped variant.
const sku = (vram) => (Array.isArray(vram)
    ? { vram: vram[0], variants: vram }
    : { vram, variants: null });

// Discrete GPU lookup entries. Matched longest-key-first on token boundaries so
// suffixes (Laptop, Ti SUPER, Ti, SUPER, XTX, XT, Ada, PRO, Quadro) always win
// over shorter base names and short codes like "A40" never match "RTX A4000".
export const DISCRETE_GPUS = Object.freeze({
    // --- NVIDIA GeForce GTX 10 series ---
    'GT 1030': sku(2),
    'GTX 1050': sku([2, 3]),
    'GTX 1050 TI': sku(4),
    'GTX 1060': sku([3, 6]),
    'GTX 1070': sku(8),
    'GTX 1070 TI': sku(8),
    'GTX 1080': sku(8),
    'GTX 1080 TI': sku(11),
    'TITAN X': sku(12),
    'TITAN XP': sku(12),

    // --- NVIDIA GeForce GTX 16 series ---
    'GTX 1630': sku(4),
    'GTX 1650': sku(4),
    'GTX 1650 TI': sku(4),
    'GTX 1650 SUPER': sku(4),
    'GTX 1660': sku(6),
    'GTX 1660 SUPER': sku(6),
    'GTX 1660 TI': sku(6),

    // --- NVIDIA GeForce MX mobile ---
    'MX150': sku([2, 4]),
    'MX250': sku([2, 4]),
    'MX330': sku(2),
    'MX350': sku(2),
    'MX450': sku(2),
    'MX550': sku(2),
    'MX570': sku(2),

    // --- NVIDIA GeForce RTX 20 series ---
    'RTX 2050': sku(4),
    'RTX 2060': sku([6, 12]),
    'RTX 2060 SUPER': sku(8),
    'RTX 2070': sku(8),
    'RTX 2070 SUPER': sku(8),
    'RTX 2080': sku(8),
    'RTX 2080 SUPER': sku(8),
    'RTX 2080 TI': sku(11),
    'TITAN RTX': sku(24),

    // --- NVIDIA GeForce RTX 30 desktop ---
    'RTX 3050': sku([4, 6, 8]),
    'RTX 3060': sku([8, 12]),
    'RTX 3060 TI': sku(8),
    'RTX 3070': sku(8),
    'RTX 3070 TI': sku(8),
    'RTX 3080': sku([10, 12]),
    'RTX 3080 TI': sku(12),
    'RTX 3090': sku(24),
    'RTX 3090 TI': sku(24),

    // --- NVIDIA GeForce RTX 30 laptop ---
    'RTX 3050 LAPTOP': sku([4, 6]),
    'RTX 3050 TI LAPTOP': sku(4),
    'RTX 3060 LAPTOP': sku(6),
    'RTX 3070 LAPTOP': sku(8),
    'RTX 3070 TI LAPTOP': sku(8),
    'RTX 3080 LAPTOP': sku([8, 16]),
    'RTX 3080 TI LAPTOP': sku(16),

    // --- NVIDIA GeForce RTX 40 desktop ---
    'RTX 4060': sku(8),
    'RTX 4060 TI': sku([8, 16]),
    'RTX 4070': sku(12),
    'RTX 4070 SUPER': sku(12),
    'RTX 4070 TI': sku(12),
    'RTX 4070 TI SUPER': sku(16),
    'RTX 4080': sku(16),
    'RTX 4080 SUPER': sku(16),
    'RTX 4090': sku(24),
    'RTX 4090 D': sku(24),

    // --- NVIDIA GeForce RTX 40 laptop ---
    'RTX 4050 LAPTOP': sku(6),
    'RTX 4060 LAPTOP': sku(8),
    'RTX 4070 LAPTOP': sku(8),
    'RTX 4080 LAPTOP': sku(12),
    'RTX 4090 LAPTOP': sku(16),

    // --- NVIDIA GeForce RTX 50 desktop ---
    'RTX 5050': sku(8),
    'RTX 5060': sku(8),
    'RTX 5060 TI': sku([8, 16]),
    'RTX 5070': sku(12),
    'RTX 5070 TI': sku(16),
    'RTX 5080': sku(16),
    'RTX 5090': sku(32),
    'RTX 5090 D': sku(32),

    // --- NVIDIA GeForce RTX 50 laptop ---
    'RTX 5050 LAPTOP': sku(8),
    'RTX 5060 LAPTOP': sku(8),
    'RTX 5070 LAPTOP': sku([8, 12]),
    'RTX 5070 TI LAPTOP': sku(12),
    'RTX 5080 LAPTOP': sku(16),
    'RTX 5090 LAPTOP': sku(24),

    // --- NVIDIA Workstation: Quadro P / T / RTX ---
    'QUADRO P400': sku(2),
    'QUADRO P620': sku(2),
    'QUADRO P1000': sku(4),
    'QUADRO P2000': sku(5),
    'QUADRO P2200': sku(5),
    'QUADRO P4000': sku(8),
    'QUADRO P5000': sku(16),
    'QUADRO P6000': sku(24),
    'QUADRO T400': sku([2, 4]),
    'QUADRO T600': sku(4),
    'QUADRO T1000': sku([4, 8]),
    'QUADRO RTX 3000': sku(6),
    'QUADRO RTX 4000': sku(8),
    'QUADRO RTX 5000': sku(16),
    'QUADRO RTX 6000': sku(24),
    'QUADRO RTX 8000': sku(48),

    // --- NVIDIA Workstation: RTX A-series (Ampere) ---
    'RTX A1000': sku([4, 6]),
    'RTX A2000': sku([6, 12]),
    'RTX A2000 LAPTOP': sku([4, 8]),
    'RTX A3000': sku([6, 12]),
    'RTX A4000': sku(16),
    'RTX A4000 LAPTOP': sku(8),
    'RTX A4500': sku(20),
    'RTX A5000': sku(24),
    'RTX A5000 LAPTOP': sku(16),
    'RTX A5500': sku(24),
    'RTX A6000': sku(48),

    // --- NVIDIA Workstation: RTX Ada Generation ---
    'RTX 500 ADA': sku(4),
    'RTX 1000 ADA': sku(6),
    'RTX 2000 ADA': sku(16),
    'RTX 2000 ADA GENERATION LAPTOP': sku(8),
    'RTX 2000 ADA LAPTOP': sku(8),
    'RTX 3000 ADA': sku(8),
    'RTX 3500 ADA': sku(12),
    'RTX 4000 ADA': sku(20),
    'RTX 4000 ADA GENERATION LAPTOP': sku(12),
    'RTX 4000 ADA LAPTOP': sku(12),
    'RTX 4500 ADA': sku(24),
    'RTX 5000 ADA': sku(32),
    'RTX 5000 ADA GENERATION LAPTOP': sku(16),
    'RTX 5000 ADA LAPTOP': sku(16),
    'RTX 5880 ADA': sku(48),
    'RTX 6000 ADA': sku(48),

    // --- NVIDIA Workstation: RTX PRO Blackwell ---
    'RTX PRO 2000': sku(16),
    'RTX PRO 4000': sku(24),
    'RTX PRO 4500': sku(32),
    'RTX PRO 5000': sku([48, 72]),
    'RTX PRO 6000': sku(96),

    // --- NVIDIA Datacenter ---
    'TESLA P4': sku(8),
    'TESLA T4': sku(16),
    'TESLA P40': sku(24),
    'TESLA P100': sku(16),
    'TESLA V100': sku([16, 32]),
    'NVIDIA A2': sku(16),
    'NVIDIA A10': sku(24),
    'NVIDIA A10G': sku(24),
    'NVIDIA A16': sku(16),
    'NVIDIA A30': sku(24),
    'NVIDIA A40': sku(48),
    'NVIDIA L4': sku(24),
    'NVIDIA L40': sku(48),
    'NVIDIA L40S': sku(48),
    'NVIDIA A100': sku([40, 80]),
    'NVIDIA H100': sku(80),
    'NVIDIA H200': sku(141),

    // --- AMD Radeon RX 400 / 500 / Vega ---
    'RX 470': sku([4, 8]),
    'RX 480': sku([4, 8]),
    'RX 550': sku([2, 4]),
    'RX 560': sku([2, 4]),
    'RX 570': sku([4, 8]),
    'RX 580': sku([4, 8]),
    'RX 590': sku(8),
    'RX VEGA 56': sku(8),
    'RX VEGA 64': sku(8),
    'RADEON VII': sku(16),

    // --- AMD Radeon RX 5000 ---
    'RX 5300': sku(3),
    'RX 5500 XT': sku([4, 8]),
    'RX 5600': sku(6),
    'RX 5600 XT': sku(6),
    'RX 5700': sku(8),
    'RX 5700 XT': sku(8),

    // --- AMD Radeon RX 6000 desktop & mobile ---
    'RX 6400': sku(4),
    'RX 6500 XT': sku([4, 8]),
    'RX 6500M': sku(4),
    'RX 6600': sku(8),
    'RX 6600 XT': sku(8),
    'RX 6600M': sku(8),
    'RX 6650 XT': sku(8),
    'RX 6650M': sku(8),
    'RX 6700': sku(10),
    'RX 6700 XT': sku(12),
    'RX 6700M': sku(10),
    'RX 6750 XT': sku(12),
    'RX 6750 GRE': sku([10, 12]),
    'RX 6800': sku(16),
    'RX 6800 XT': sku(16),
    'RX 6800M': sku(12),
    'RX 6850M XT': sku(12),
    'RX 6900 XT': sku(16),
    'RX 6950 XT': sku(16),

    // --- AMD Radeon RX 7000 desktop & mobile ---
    'RX 7600': sku(8),
    'RX 7600 XT': sku(16),
    'RX 7600M': sku(8),
    'RX 7600M XT': sku(8),
    'RX 7600S': sku(8),
    'RX 7650 GRE': sku(8),
    'RX 7700 XT': sku(12),
    'RX 7700S': sku(8),
    'RX 7800 XT': sku(16),
    'RX 7900 GRE': sku(16),
    'RX 7900 XT': sku(20),
    'RX 7900 XTX': sku(24),
    'RX 7900M': sku(16),

    // --- AMD Radeon RX 9000 ---
    'RX 9050': sku([4, 8]),
    'RX 9060': sku(8),
    'RX 9060 XT': sku([8, 16]),
    'RX 9070': sku(16),
    'RX 9070 GRE': sku(12),
    'RX 9070 XT': sku(16),

    // --- AMD Radeon PRO W-series ---
    'PRO W6800': sku(32),
    'PRO W7700': sku(16),
    'PRO W7800': sku(32),
    'PRO W7900': sku(48),

    // --- Intel Arc discrete ---
    'ARC A310': sku(4),
    'ARC A380': sku(6),
    'ARC A580': sku(8),
    'ARC A750': sku(8),
    'ARC A770': sku([8, 16]),
    'ARC A350M': sku(4),
    'ARC A370M': sku(4),
    'ARC A530M': sku([4, 8]),
    'ARC A550M': sku(8),
    'ARC A570M': sku(8),
    'ARC A730M': sku(12),
    'ARC A770M': sku(16),
    'ARC B570': sku(10),
    'ARC B580': sku(12),
    'ARC PRO A30M': sku(4),
    'ARC PRO A40': sku(6),
    'ARC PRO A60': sku(12),
    'ARC PRO A60M': sku(8),
    'ARC PRO B50': sku(16),
    'ARC PRO B60': sku(24),
    'ARC PRO B65': sku(32),
    'ARC PRO B70': sku(32),
});

// Apple Silicon chips: Chrome on macOS exposes the chip name, never installed
// unified RAM. `minRam` is the smallest macOS configuration shipped with that
// chip; `options` lists common configurations for one-click selection.
export const APPLE_CHIPS = Object.freeze({
    'APPLE M1':       { minRam: 8,  options: [8, 16] },
    'APPLE M1 PRO':   { minRam: 16, options: [16, 32] },
    'APPLE M1 MAX':   { minRam: 32, options: [32, 64] },
    'APPLE M1 ULTRA': { minRam: 64, options: [64, 128] },
    'APPLE M2':       { minRam: 8,  options: [8, 16, 24] },
    'APPLE M2 PRO':   { minRam: 16, options: [16, 32] },
    'APPLE M2 MAX':   { minRam: 32, options: [32, 64, 96] },
    'APPLE M2 ULTRA': { minRam: 64, options: [64, 128, 192] },
    'APPLE M3':       { minRam: 8,  options: [8, 16, 24] },
    'APPLE M3 PRO':   { minRam: 18, options: [18, 36] },
    'APPLE M3 MAX':   { minRam: 36, options: [36, 48, 64, 96, 128] },
    'APPLE M3 ULTRA': { minRam: 96, options: [96, 256, 512] },
    'APPLE M4':       { minRam: 16, options: [16, 24, 32] },
    'APPLE M4 PRO':   { minRam: 24, options: [24, 48, 64] },
    'APPLE M4 MAX':   { minRam: 36, options: [36, 48, 64, 128] },
    'APPLE M5':       { minRam: 16, options: [16, 24, 32] },
    'APPLE M5 PRO':   { minRam: 24, options: [24, 48, 64] },
    'APPLE M5 MAX':   { minRam: 36, options: [36, 48, 64, 128] },
    'APPLE M5 ULTRA': { minRam: 96, options: [96, 256, 512] },
});

const SORTED_DISCRETE_KEYS = Object.keys(DISCRETE_GPUS).sort((a, b) => b.length - a.length);
const SORTED_APPLE_KEYS = Object.keys(APPLE_CHIPS).sort((a, b) => b.length - a.length);

const SOFTWARE_RE = /\b(swiftshader|llvmpipe|softpipe|lavapipe|microsoft basic render|warp\b|gdi generic|apple software renderer|virgl|svga3d)\b/i;

const INTEGRATED_PATTERNS = [
    /\bINTEL\b.*\b(UHD|HD GRAPHICS|IRIS|ARC GRAPHICS|ARC 1[34]0[VT]|GRAPHICS)\b/i,
    /\bMESA INTEL\b/i,
    /\bAMD RADEON(\s+TM)?\s+GRAPHICS\b/i,
    /\bRADEON\s+(VEGA\s+(3|6|7|8|9|10|11)\b|([678]\d0M|8060S)\b)/i,
    /\b(ADRENO|MALI|POWERVR|IMMORTALIS)\b/i,
];

// Split a comma-separated list while ignoring commas inside parentheses, so
// ANGLE wrappers around Mesa strings like `(radeonsi, navi22)` stay intact.
function splitTopLevelCommas(str) {
    const out = [];
    let depth = 0, start = 0;
    for (let i = 0; i < str.length; i++) {
        const c = str[i];
        if (c === '(') depth++;
        else if (c === ')' && depth > 0) depth--;
        else if (c === ',' && depth === 0) {
            out.push(str.slice(start, i).trim());
            start = i + 1;
        }
    }
    out.push(str.slice(start).trim());
    return out;
}

// Strip ANGLE wrappers, driver/backend suffixes, PCI hex ids, and trademark
// marks so both display labels and lookup keys see a clean GPU model name.
export function cleanRendererName(raw) {
    let s = String(raw ?? '').trim();
    if (!s) return '';

    // Unwrap `ANGLE (Vendor, Renderer, Backend)` while handling nested parens.
    const angleMatch = /^ANGLE\s*\((.*)\)$/i.exec(s);
    if (angleMatch) {
        const parts = splitTopLevelCommas(angleMatch[1]);
        s = parts.length >= 2 ? parts[1] : parts[0];
    }

    s = s
        .replace(/^ANGLE\s+Metal\s+Renderer:\s*/i, '')
        .replace(/^Google\s+Inc\.\s*\(([^)]+)\)$/i, '$1')
        .replace(/\((?:R|TM|C)\)/gi, '')
        .replace(/\(0x[0-9a-f]+\)/gi, '')
        .replace(/\s*\((?:radeonsi|llvmpipe|zink|iris|crocus|nouveau|virgl|anv|radv|nvk|mesa)[^)]*\)/gi, '')
        .replace(/\/PCIe\/SSE2\b/gi, '')
        .replace(/\s+(?:Direct3D\d*\w*|D3D\d*\w*|OpenGL(?:\s+ES)?|Vulkan|Metal)\b.*$/i, '')
        .replace(/\s+vs_\d+_\d+\b.*$/i, '')
        .replace(/\s*\((?:GLK|ICL|TGL|ADL|RPL|MTL|LNL|SKL|KBL|CFL|WHL|CML|BDW|HSW)[^)]*\)/gi, '')
        .replace(/\s+/g, ' ')
        .trim();

    return s;
}

// Extract an explicit "NN GB" figure when the driver string names its VRAM
// (e.g. "NVIDIA GeForce RTX 3060 12GB"). Returns null when absent or implausible.
export function parseExplicitGb(cleaned) {
    const m = /\b(\d{1,3})\s*GB\b/i.exec(String(cleaned ?? ''));
    if (!m) return null;
    const n = Number(m[1]);
    return Number.isFinite(n) && n >= 2 && n <= 256 ? n : null;
}

export function isSoftwareRenderer(raw) {
    return SOFTWARE_RE.test(String(raw ?? ''));
}

export function inferVendorHint(raw, adapterInfo = null) {
    const s = `${raw ?? ''} ${adapterInfo?.vendor ?? ''}`.toLowerCase();
    if (/\bapple\b/.test(s)) return 'apple';
    if (/\b(nvidia|geforce|quadro|tesla)\b/.test(s)) return 'nvidia';
    if (/\b(amd|radeon|ati)\b/.test(s)) return 'amd';
    if (/\bintel\b/.test(s)) return 'intel';
    if (/\b(qualcomm|adreno)\b/.test(s)) return 'qualcomm';
    if (/\b(arm|mali|immortalis)\b/.test(s)) return 'arm';
    return null;
}

// Detect sanitized/masked renderer placeholders from Firefox (", or similar",
// "Mozilla"), Safari ("Apple GPU"), Brave generic strings, or blank renderers.
export function isMaskedRenderer(raw, adapterInfo = null) {
    const s = String(raw ?? '').trim();
    if (!s) return true;
    if (/,\s*or similar$/i.test(s)) return true;
    const lower = s.toLowerCase();
    if (lower === 'apple gpu'
        || lower === 'mozilla'
        || lower === 'generic renderer'
        || lower === 'webkit webgl'
        || lower === 'webgl'
        || lower === 'google inc.') {
        return true;
    }
    if (/\bgeneric renderer\b/i.test(s)) return true;
    // Brave 1.93+ farbling/masking leaves WebGPU adapter.info vendor empty and
    // returns a non-ANGLE generic WebGL string.
    if (adapterInfo && !adapterInfo.vendor && !adapterInfo.architecture && !/^ANGLE\b/i.test(s)) {
        const cleaned = cleanRendererName(s);
        if (!cleaned || /^(opengl|metal|direct3d|vulkan|gpu)$/i.test(cleaned)) return true;
    }
    return false;
}

// Token-boundary-safe substring check on normalized uppercase text.
function hasTokenKey(norm, key) {
    let idx = norm.indexOf(key);
    while (idx !== -1) {
        const before = idx === 0 ? ' ' : norm[idx - 1];
        const after = idx + key.length >= norm.length ? ' ' : norm[idx + key.length];
        if (!/[A-Z0-9]/.test(before) && !/[A-Z0-9]/.test(after)) return true;
        idx = norm.indexOf(key, idx + 1);
    }
    return false;
}

export function isIntegratedRenderer(cleaned) {
    const s = String(cleaned ?? '').trim();
    if (!s) return false;
    return INTEGRATED_PATTERNS.some((re) => re.test(s));
}

// Classify a raw WebGL renderer string (plus optional WebGPU adapter.info).
export function matchGpuString(raw, adapterInfo = null) {
    const vendorHint = inferVendorHint(raw, adapterInfo);
    if (isSoftwareRenderer(raw)) {
        return { kind: 'software', displayName: cleanRendererName(raw) || 'Software renderer', vendorHint };
    }
    if (isMaskedRenderer(raw, adapterInfo)) {
        return { kind: 'masked', displayName: cleanRendererName(raw) || 'Hidden by browser', vendorHint };
    }

    const displayName = cleanRendererName(raw);
    const norm = displayName.toUpperCase().replace(/[^A-Z0-9]+/g, ' ').trim();

    for (const key of SORTED_APPLE_KEYS) {
        if (hasTokenKey(norm, key)) {
            const chip = APPLE_CHIPS[key];
            return {
                kind: 'apple',
                displayName,
                chip: key,
                minRamGb: chip.minRam,
                options: [...chip.options],
                vendorHint: 'apple',
            };
        }
    }

    const explicitGb = parseExplicitGb(displayName);
    for (const key of SORTED_DISCRETE_KEYS) {
        if (hasTokenKey(norm, key)) {
            const entry = DISCRETE_GPUS[key];
            const vramGb = explicitGb ?? entry.vram;
            const variants = explicitGb ? null : (entry.variants ? [...entry.variants] : null);
            return {
                kind: 'discrete',
                displayName,
                key,
                vramGb,
                variants,
                explicitGb,
                vendorHint,
            };
        }
    }

    if (isIntegratedRenderer(displayName)) {
        return { kind: 'integrated', displayName, vendorHint };
    }

    // Unrecognized discrete-looking card that explicitly states its VRAM (e.g.
    // a future or OEM SKU reporting "NVIDIA GeForce RTX 6080 24GB").
    if (explicitGb && /\b(NVIDIA|GEFORCE|RTX|GTX|QUADRO|AMD|RADEON|RX|ARC)\b/i.test(displayName)) {
        return {
            kind: 'discrete',
            displayName,
            key: null,
            vramGb: explicitGb,
            variants: null,
            explicitGb,
            vendorHint,
        };
    }

    return { kind: 'unknown', displayName: displayName || 'Unknown GPU', vendorHint };
}
