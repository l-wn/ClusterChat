// The hash parameters of DeepSeek V4.1's Engram n-gram tables
// (inference/engram.py), derived from config.json alone: the bucket moduli
// (primes), where each (n-gram size, head) bucket starts in its layer's table
// (offsets), and the per-layer odd multipliers.
//
// The multipliers come from numpy: default_rng(10007 * layer).integers(0,
// bound, max_ngram) with bound = (2^63 - 1) // compressed_vocab // 2, then
// 2x + 1. So this file ports exactly the numpy pieces that produces:
// SeedSequence (the entropy pool and generate_state), PCG64 (XSL-RR 128/64)
// and Lemire's bounded 64-bit draw. Checked against numpy's output in
// tools/hf.test.mjs (oracle/dsv41-engram-golden.json).
//
// No dependencies; BigInt throughout. Used by the converter (the manifest
// carries the results) and by whoever hashes tokens.

const M32 = 0xffffffffn;
const M64 = (1n << 64n) - 1n;
const M128 = (1n << 128n) - 1n;

// numpy/random/bit_generator.pyx
const INIT_A = 0x43b0d7e5n, MULT_A = 0x931e8875n, INIT_B = 0x8b51f9ddn, MULT_B = 0x58f38dedn;
const MIX_MULT_L = 0xca01f9ddn, MIX_MULT_R = 0x4973f715n, XSHIFT = 16n;
const POOL = 4;

function intToU32(n) {
    const out = [];
    if (n === 0n) out.push(0n);
    while (n > 0n) { out.push(n & M32); n >>= 32n; }
    return out;
}

// SeedSequence(entropy).generate_state(words, uint64), no spawn key.
export function seedSequenceState(entropy, words) {
    let hashConst = INIT_A;
    const hashmix = (value) => {
        value = (value ^ hashConst) & M32;
        hashConst = (hashConst * MULT_A) & M32;
        value = (value * hashConst) & M32;
        return (value ^ (value >> XSHIFT)) & M32;
    };
    const mix = (x, y) => {
        let r = (MIX_MULT_L * x - MIX_MULT_R * y) & M32;
        return (r ^ (r >> XSHIFT)) & M32;
    };
    const ent = intToU32(BigInt(entropy));
    const pool = new Array(POOL).fill(0n);
    for (let i = 0; i < POOL; i++) pool[i] = hashmix(i < ent.length ? ent[i] : 0n);
    for (let s = 0; s < POOL; s++) {
        for (let d = 0; d < POOL; d++) if (s !== d) pool[d] = mix(pool[d], hashmix(pool[s]));
    }
    for (let s = POOL; s < ent.length; s++) {
        for (let d = 0; d < POOL; d++) pool[d] = mix(pool[d], hashmix(ent[s]));
    }
    let hc = INIT_B;
    const u32 = [];
    for (let i = 0; i < 2 * words; i++) {
        let v = (pool[i % POOL] ^ hc) & M32;
        hc = (hc * MULT_B) & M32;
        v = (v * hc) & M32;
        u32.push((v ^ (v >> XSHIFT)) & M32);
    }
    return Array.from({ length: words }, (_, i) => u32[2 * i] | (u32[2 * i + 1] << 32n));
}

// numpy's PCG64 (pcg64.h): 128-bit LCG, XSL-RR output, step then output.
const PCG_MULT = 0x2360ed051fc65da44385df649fccf645n;
export class Pcg64 {
    constructor(seed) {
        const [s0, s1, i0, i1] = seedSequenceState(seed, 4);
        this.inc = ((((i0 << 64n) | i1) << 1n) | 1n) & M128;
        this.state = 0n;
        this.#step();
        this.state = (this.state + ((s0 << 64n) | s1)) & M128;
        this.#step();
    }
    #step() { this.state = (this.state * PCG_MULT + this.inc) & M128; }
    next64() {
        this.#step();
        const x = ((this.state >> 64n) ^ this.state) & M64;
        const rot = this.state >> 122n;
        return ((x >> rot) | (x << ((64n - rot) & 63n))) & M64;
    }
    // Generator.integers(0, high) for int64 with a range past 32 bits:
    // Lemire's multiply-and-reject on 64-bit draws (distributions.c
    // bounded_lemire_uint64).
    below(high) {
        const rng = BigInt(high) - 1n;
        if (rng <= M32) throw new Error(`Pcg64.below(${high}): numpy draws ranges under 2^32 from buffered 32-bit words, which is not ported`);
        const excl = rng + 1n;
        let m = this.next64() * excl;
        if ((m & M64) < excl) {
            const threshold = (M64 - rng) % excl;
            while ((m & M64) < threshold) m = this.next64() * excl;
        }
        return m >> 64n;
    }
}

function isPrime(n) {
    if (n < 2) return false;
    if (n % 2 === 0) return n === 2;
    for (let f = 3; f * f <= n; f += 2) if (n % f === 0) return false;
    return true;
}

// [layer][n-gram size 2..max][head]: successive unused primes above
// engram_vocab_size - 1, one sequence shared by every layer.
export function engramPrimes(cfg) {
    const seen = new Set();
    return cfg.engram_layer_ids.map(() => Array.from({ length: cfg.engram_max_ngram_size - 1 }, () => {
        let cur = cfg.engram_vocab_size - 1;
        return Array.from({ length: cfg.engram_n_heads }, () => {
            cur++;
            while (!isPrime(cur) || seen.has(cur)) cur++;
            seen.add(cur);
            return cur;
        });
    }));
}

// [layer][(n, head) flattened]: where each bucket starts in its layer's table.
export function engramOffsets(primes) {
    return primes.map((layer) => {
        let at = 0;
        return layer.flat().map((p) => { const o = at; at += p; return o; });
    });
}

// [layer][lookback] as decimal strings (they pass 2^53).
export function engramMultipliers(cfg) {
    const vocab = BigInt(cfg.engram_compressed_vocab_size);
    let bound = ((1n << 63n) - 1n) / vocab / 2n;
    if (bound < 1n) bound = 1n;
    return cfg.engram_layer_ids.map((layer) => {
        const g = new Pcg64(10007n * BigInt(layer));
        return Array.from({ length: cfg.engram_max_ngram_size }, () => String(g.below(bound) * 2n + 1n));
    });
}
