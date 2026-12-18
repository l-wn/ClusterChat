// Pure-JS byte-level BPE for every checkpoint tools/convert_hf.py produces.
//
// Reads <weights>/tokenizer/tokenizer.json from the same host as the model
// weights. Checkpoints differ in these ways, and ignoring any of them gives
// wrong ids with no error:
//
//   1. Vocab size and merge table are per checkpoint (ids are not GPT-2 ids).
//   2. merges are ["a","b"] pairs in older exports and "a b" strings in newer.
//   3. Added tokens (<|endoftext|>, <|im_start|>, …) are outside model.vocab
//      and must be split out of the text before BPE. Otherwise
//      "<|endoftext|>" is encoded as ordinary tokens, not its special id.
//   4. SmolLM2 exports above 135M pre-tokenize with
//      Sequence[Digits{individual_digits}, ByteLevel], and the 135M snapshot
//      with a bare ByteLevel. readPreTokenizer() accepts both.
//   5. Llama 3 and Qwen pre-tokenize with Sequence[Split{Isolated, a
//      tiktoken-style regex}, ByteLevel{use_regex: false}]. The split pattern
//      is in tokenizer.json, and readPreTokenizer() compiles it
//      (translateHfRegex()).
//
// An unsupported pre_tokenizer shape throws, so the model fails to boot
// instead of producing wrong ids.
//
// API: encode(text, { allowSpecial = false }) -> Promise<number[]>,
//      decode(ids, { skipSpecial = false }) -> Promise<string>.
// Both load the tokenizer on first call. Every tab tokenizes locally.

import { activeWeights, fetchRetry } from './loader.js';
import { isSource, openSource } from './sources.js';
import { PRETOK_RE, translateHfRegex, readPreTokenizer } from './pretokenizer.js';
export { PRETOK_RE, translateHfRegex, readPreTokenizer };

const UTF8_ENC = new TextEncoder();
const UTF8_DEC = new TextDecoder('utf-8', { fatal: false });

// Bounded LRU for BPE pre-tokens: caps RAM on adversarial/long inputs while
// skipping very long un-split tokens (URLs, base64, hex blobs).
const BPE_CACHE_MAX = 8192;
const BPE_CACHE_MAX_LEN = 256;

// Validate tokenizer.json's normalizer field and return the String.normalize()
// form to apply ('NFC' or null). Throws on any unmodelled normalizer so the
// client fails fast instead of silently producing wrong token ids.
export function readNormalizer(norm) {
    if (norm == null) return null;
    if (typeof norm === 'object' && !Array.isArray(norm) && norm.type === 'NFC') return 'NFC';
    // A Sequence of nothing (DeepSeek V4's) changes nothing; one of a single
    // supported normalizer is that normalizer.
    if (norm?.type === 'Sequence' && Array.isArray(norm.normalizers)) {
        if (norm.normalizers.length === 0) return null;
        if (norm.normalizers.length === 1) return readNormalizer(norm.normalizers[0]);
    }
    throw new Error(`unsupported normalizer ${JSON.stringify(norm)}: only null and NFC are supported`);
}

// A converted checkpoint keeps its tokenizer in tokenizer/. A source
// (sources.js) stays a reference: its tokenizer is read through the opened
// source, which for a HuggingFace repo is the original when the reference was
// a re-upload, pinned to the commit the weights come from, and authorised.
const pathFor = (baseUrl) => (isSource(baseUrl) ? baseUrl : `${baseUrl}/tokenizer/tokenizer.json`);

// Null until source() sets it (the mesh does, from the signaling server's
// weightsUrl). When null, the checkpoint /checkpoint.json names is used,
// resolved on first use.
let tokenizerPath = null;

let cache = null;
let loadPromise = null;

// Point the tokenizer at a different checkpoint. Must be called before the
// first encode/decode: load() memoizes, and changing the vocab mid-session
// would change the meaning of ids in use. The same source again is fine: a
// client that leaves and rejoins the same cluster sets it twice.
export function source(baseUrl) {
    const path = pathFor(baseUrl);
    if ((cache || loadPromise) && path !== tokenizerPath) {
        throw new Error('tokenizer already loaded; set the source before first use');
    }
    tokenizerPath = path;
}

// tokenizerPath if source() set one, otherwise the checkpoint
// /checkpoint.json names. Shared by load() and selfTest().
async function resolveTokenizerPath() {
    return tokenizerPath ?? pathFor(await activeWeights());
}

// Load and return the raw parsed tokenizer.json object for `baseUrl` (used by
// DeepSeek-V4.1's Engram tokenMap without duplicating source vs HTTP logic).
export async function loadTokenizerJson(baseUrl) {
    const target = baseUrl ? pathFor(baseUrl) : await resolveTokenizerPath();
    if (isSource(target)) {
        return (await openSource(target)).tokenizer();
    }
    const res = await fetchRetry(target);
    if (!res.ok) {
        throw new Error(`tokenizer.json not found at ${target} (status ${res.status}). ` +
            `tools/convert_hf.py writes it next to the weights.`);
    }
    return res.json();
}

export function load(path) {
    // Checked before resolving the path, so a loaded tokenizer does not fetch
    // the config, and concurrent cold-start callers share a single load.
    if (cache) return Promise.resolve(cache);
    if (loadPromise) return loadPromise;

    const p = (async () => {
        const target = path ?? await resolveTokenizerPath();

        let tk;
        if (isSource(target)) {
            tk = await (await openSource(target)).tokenizer();
        } else {
            // Fetched with retries: it is several MB and every tab needs it.
            const res = await fetchRetry(target);
            if (!res.ok) {
                throw new Error(`tokenizer.json not found at ${target} (status ${res.status}). ` +
                    `tools/convert_hf.py writes it next to the weights.`);
            }
            tk = await res.json();
        }
        if (!tk?.model?.vocab || !tk?.model?.merges) {
            throw new Error('tokenizer.json missing model.vocab or model.merges');
        }
        const normalize = readNormalizer(tk.normalizer);
        const { splitDigits, splitRe, splitChain } = readPreTokenizer(tk.pre_tokenizer);

        const vocab = tk.model.vocab;
        const ignoreMerges = Boolean(tk.model.ignore_merges);
        const idToToken = [];
        for (const [tokStr, id] of Object.entries(vocab)) idToToken[id] = tokStr;

        // Merge rank is the index in the list. Lower ranks merge first.
        const mergeRanks = new Map();
        tk.model.merges.forEach((m, i) => {
            mergeRanks.set(Array.isArray(m) ? m.join(' ') : m, i);
        });

        // Added/special tokens are exact-match literals, matched longest first, so
        // a token that is a prefix of another does not match in its place.
        const added = (tk.added_tokens ?? []).slice().sort((a, b) => b.content.length - a.content.length);
        for (const a of added) idToToken[a.id] = a.content;
        const addedById = new Map(added.map((a) => [a.id, a]));
        const addedByContent = new Map(added.map((a) => [a.content, a.id]));
        const nonEmptyAdded = added.filter((a) => a.content.length > 0);
        const specialRe = nonEmptyAdded.length
            ? new RegExp(nonEmptyAdded.map((a) => escapeRe(a.content)).join('|'), 'g')
            : null;

        const byteEncoder = makeByteEncoder();
        const byteDecoder = new Map();
        for (let b = 0; b < 256; b++) byteDecoder.set(byteEncoder[b], b);

        cache = { vocab, ignoreMerges, idToToken, mergeRanks, addedById, addedByContent, specialRe,
                  byteEncoder, byteDecoder, normalize, splitDigits, splitRe, splitChain, bpeCache: new Map() };
        return cache;
    })().catch((err) => {
        if (loadPromise === p) loadPromise = null;
        throw err;
    });
    loadPromise = p;
    return p;
}

const escapeRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

// tokenizers' Digits{individual_digits:true}: every digit is its own pre-token
// and the runs between them stay whole. Uses \p{N}, not [0-9], to match Rust's
// char::is_numeric(), which is Nd|Nl|No. JS's \p{N} is the same class, and the
// ByteLevel regex below uses it too.
export function digitSplit(text) {
    const out = [];
    let run = '';
    for (const ch of text) {
        if (/\p{N}/u.test(ch)) {
            if (run) { out.push(run); run = ''; }
            out.push(ch);
        } else {
            run += ch;
        }
    }
    if (run) out.push(run);
    return out;
}

// OpenAI's bytes_to_unicode: maps every byte 0..255 to a printable codepoint,
// so BPE operates on a string with one codepoint per byte.
function makeByteEncoder() {
    const bs = [];
    for (let b = 0x21; b <= 0x7e; b++) bs.push(b); // '!'..'~'
    for (let b = 0xa1; b <= 0xac; b++) bs.push(b); // '¡'..'¬'
    for (let b = 0xae; b <= 0xff; b++) bs.push(b); // '®'..'ÿ'
    const cs = bs.slice();
    const present = new Set(bs);
    let n = 0;
    for (let b = 0; b < 256; b++) {
        if (!present.has(b)) { bs.push(b); cs.push(256 + n); n++; }
    }
    const enc = new Array(256);
    for (let i = 0; i < bs.length; i++) enc[bs[i]] = String.fromCodePoint(cs[i]);
    return enc;
}

function bpeCacheSet(map, key, val) {
    map.delete(key);
    map.set(key, val);
    if (map.size > BPE_CACHE_MAX) map.delete(map.keys().next().value);
}

// O(L log L) byte-pair encoding via doubly-linked list + binary min-heap
// ordered by (merge rank ASC, left node index ASC), matching HuggingFace
// tokenizers' Word::merge_all tie-breaking.
function bpe(word, c) {
    const cacheable = word.length <= BPE_CACHE_MAX_LEN;
    if (cacheable) {
        const hit = c.bpeCache.get(word);
        if (hit) {
            c.bpeCache.delete(word);
            c.bpeCache.set(word, hit);
            return hit;
        }
    }

    const vals = Array.from(word);
    const n = vals.length;
    if (n < 2) {
        if (cacheable) bpeCacheSet(c.bpeCache, word, vals);
        return vals;
    }

    const prev = new Int32Array(n);
    const next = new Int32Array(n);
    const ver = new Int32Array(n); // >= 0 while live, -1 once merged away
    for (let i = 0; i < n; i++) {
        prev[i] = i - 1;
        next[i] = i + 1 < n ? i + 1 : -1;
    }

    const hRank = [];
    const hLeft = [];
    const hLeftVer = [];
    const hRight = [];
    const hRightVer = [];

    const less = (a, b) => hRank[a] < hRank[b]
        || (hRank[a] === hRank[b] && hLeft[a] < hLeft[b]);

    const swap = (a, b) => {
        let t = hRank[a]; hRank[a] = hRank[b]; hRank[b] = t;
        t = hLeft[a]; hLeft[a] = hLeft[b]; hLeft[b] = t;
        t = hLeftVer[a]; hLeftVer[a] = hLeftVer[b]; hLeftVer[b] = t;
        t = hRight[a]; hRight[a] = hRight[b]; hRight[b] = t;
        t = hRightVer[a]; hRightVer[a] = hRightVer[b]; hRightVer[b] = t;
    };

    const pushPair = (l, r) => {
        const rank = c.mergeRanks.get(vals[l] + ' ' + vals[r]);
        if (rank === undefined) return;
        let idx = hRank.length;
        hRank.push(rank);
        hLeft.push(l);
        hLeftVer.push(ver[l]);
        hRight.push(r);
        hRightVer.push(ver[r]);
        while (idx > 0) {
            const parent = (idx - 1) >> 1;
            if (!less(idx, parent)) break;
            swap(idx, parent);
            idx = parent;
        }
    };

    for (let i = 0; i < n - 1; i++) pushPair(i, i + 1);

    while (hRank.length > 0) {
        const l = hLeft[0];
        const lv = hLeftVer[0];
        const r = hRight[0];
        const rv = hRightVer[0];
        const last = hRank.length - 1;
        if (last > 0) {
            hRank[0] = hRank[last];
            hLeft[0] = hLeft[last];
            hLeftVer[0] = hLeftVer[last];
            hRight[0] = hRight[last];
            hRightVer[0] = hRightVer[last];
        }
        hRank.pop();
        hLeft.pop();
        hLeftVer.pop();
        hRight.pop();
        hRightVer.pop();
        if (hRank.length > 1) {
            let idx = 0;
            const len = hRank.length;
            for (;;) {
                const c1 = (idx << 1) + 1;
                const c2 = c1 + 1;
                let best = idx;
                if (c1 < len && less(c1, best)) best = c1;
                if (c2 < len && less(c2, best)) best = c2;
                if (best === idx) break;
                swap(idx, best);
                idx = best;
            }
        }

        if (ver[l] !== lv || ver[r] !== rv || next[l] !== r) continue;

        vals[l] = vals[l] + vals[r];
        ver[l]++;
        ver[r] = -1;
        const rr = next[r];
        next[l] = rr;
        if (rr !== -1) prev[rr] = l;

        if (prev[l] !== -1) pushPair(prev[l], l);
        if (rr !== -1) pushPair(l, rr);
    }

    const out = [];
    for (let i = 0; i !== -1; i = next[i]) out.push(vals[i]);
    if (cacheable) bpeCacheSet(c.bpeCache, word, out);
    return out;
}

// tokenizers' Split{behavior: Isolated} applied in turn: every match becomes
// its own piece and so does the text between matches; the next regex then
// splits each piece.
function isolatedSplits(text, chain) {
    let pieces = [text];
    for (const re of chain) {
        const next = [];
        for (const p of pieces) {
            let at = 0;
            for (const m of p.matchAll(re)) {
                if (m.index > at) next.push(p.slice(at, m.index));
                if (m[0].length) next.push(m[0]);
                at = m.index + m[0].length;
            }
            if (at < p.length) next.push(p.slice(at));
        }
        pieces = next;
    }
    return pieces;
}

function encodeChunk(text, c, out) {
    // The pre-tokenizers apply in order: the digit split (when the export has
    // one) cuts the text first, and the GPT-2 regex then runs inside each
    // piece.
    const segments = c.splitDigits ? digitSplit(text) : [text];
    const chunks = c.splitChain ? isolatedSplits(text, c.splitChain)
        : segments.flatMap((seg) => seg.match(c.splitRe) ?? []);
    for (const chunk of chunks) {
        let mapped = '';
        for (const b of UTF8_ENC.encode(chunk)) mapped += c.byteEncoder[b];
        // tokenizers' BPE::ignore_merges (and tiktoken's piece lookup): if the
        // whole pre-token is already in vocab, emit it directly without BPE.
        if (c.ignoreMerges && Object.hasOwn(c.vocab, mapped)) {
            out.push(c.vocab[mapped]);
            continue;
        }
        for (const t of bpe(mapped, c)) {
            if (!Object.hasOwn(c.vocab, t)) throw new Error(`unknown BPE token ${JSON.stringify(t)}`);
            out.push(c.vocab[t]);
        }
    }
}

function encodeSpecialString(raw, c, out) {
    const text = c.normalize ? raw.normalize(c.normalize) : raw;
    if (!c.specialRe) { encodeChunk(text, c, out); return; }

    // Walk the added-token matches and BPE the gaps between them.
    c.specialRe.lastIndex = 0;
    let last = 0;
    for (let m = c.specialRe.exec(text); m; m = c.specialRe.exec(text)) {
        if (m.index > last) encodeChunk(text.slice(last, m.index), c, out);
        out.push(c.addedByContent.get(m[0]));
        last = m.index + m[0].length;
    }
    if (last < text.length) encodeChunk(text.slice(last), c, out);
}

// Encode either a plain string (with optional { allowSpecial = false }) or an
// array of `{ text, special }` segments. Consecutive literal (`special: false`)
// segments are coalesced before normalization and pre-tokenization so boundary
// merges match HuggingFace bit-for-bit while making special-token injection
// from untrusted text impossible.
function encodeSync(input, c, { allowSpecial = false } = {}) {
    const out = [];
    if (Array.isArray(input)) {
        let literal = '';
        const flushLiteral = () => {
            if (!literal) return;
            encodeChunk(c.normalize ? literal.normalize(c.normalize) : literal, c, out);
            literal = '';
        };
        for (const part of input) {
            if (!part?.text) continue;
            if (part.special) {
                flushLiteral();
                encodeSpecialString(part.text, c, out);
            } else {
                literal += part.text;
            }
        }
        flushLiteral();
        return out;
    }
    if (!allowSpecial || !c.specialRe) {
        encodeChunk(c.normalize ? input.normalize(c.normalize) : input, c, out);
        return out;
    }
    encodeSpecialString(input, c, out);
    return out;
}

function decodeSync(ids, c, { skipSpecial = false } = {}) {
    let out = '';
    let mapped = '';                      // pending byte-level run
    const flush = () => {
        if (!mapped) return;
        const bytes = new Uint8Array(Array.from(mapped, (ch) => c.byteDecoder.get(ch) ?? 0));
        out += UTF8_DEC.decode(bytes);
        mapped = '';
    };

    for (const id of ids) {
        const added = c.addedById.get(id);
        if (added) {
            // Added tokens are literal text, not byte-encoded. Emit or drop
            // them without byteDecoder; non-special added tokens (e.g. <think>,
            // <tool_call>) are preserved even when skipSpecial is true.
            flush();
            if (!skipSpecial || !added.special) out += added.content;
            continue;
        }
        const t = c.idToToken[id];
        if (t === undefined) throw new Error(`unknown id ${id}`);
        mapped += t;
    }
    flush();
    return out;
}

export async function encode(text, opts) {
    return encodeSync(text, await load(), opts);
}

export async function decode(ids, opts) {
    return decodeSync(ids, await load(), opts);
}

// Incremental O(1)-per-token UTF-8 stream decoder. Buffers incomplete trailing
// multi-byte UTF-8 sequences inside a per-stream TextDecoder so callers never
// re-decode the entire token prefix on every generated token.
export async function createStreamDecoder({ skipSpecial = false } = {}) {
    const c = await load();
    const dec = new TextDecoder('utf-8', { fatal: false });
    let text = '';
    let pending = false;

    return {
        push(id) {
            const added = c.addedById.get(id);
            if (added) {
                let delta = '';
                if (pending) {
                    delta += dec.decode();
                    pending = false;
                }
                if (!skipSpecial || !added.special) delta += added.content;
                text += delta;
                return delta;
            }
            const t = c.idToToken[id];
            if (t === undefined) throw new Error(`unknown id ${id}`);
            const chars = Array.from(t);
            const bytes = new Uint8Array(chars.length);
            for (let i = 0; i < chars.length; i++) bytes[i] = c.byteDecoder.get(chars[i]) ?? 0;
            pending = true;
            const delta = dec.decode(bytes, { stream: true });
            text += delta;
            return delta;
        },
        flush() {
            if (!pending) return '';
            pending = false;
            const delta = dec.decode();
            text += delta;
            return delta;
        },
        get text() { return text; },
    };
}

// Round-trips the fixtures in oracle/<slug>/tokenizer_cases.json (ids from the
// HF tokenizer). The slug is the last path segment of the loaded checkpoint's
// URL, unless `casesUrl` is given. Returns { rows, ok }.
export async function selfTest(casesUrl) {
    const c = await load();
    if (!casesUrl) {
        const path = await resolveTokenizerPath();
        const slug = path.replace(/\/tokenizer\/tokenizer\.json$/, '').replace(/\/$/, '').split('/').pop();
        casesUrl = `/oracle/${slug}/tokenizer_cases.json`;
    }
    const res = await fetch(casesUrl);
    if (!res.ok) {
        throw new Error(`${casesUrl}: ${res.status}. Either this checkpoint has no oracle dump ` +
            `yet (run whichever tools/dump_*_oracle.py produced it) or pass an explicit fixture ` +
            `URL (dev.html's ?oracle=).`);
    }

    const rows = [];
    for (const { text, ids } of await res.json()) {
        const got = encodeSync(text, c, { allowSpecial: true });
        const same = got.length === ids.length && got.every((v, i) => v === ids[i]);
        const round = decodeSync(got, c) === text;
        rows.push({
            name: `encode ${JSON.stringify(text)}`,
            ok: same && round,
            detail: same
                ? (round ? `${got.length} ids, decode round-trips` : 'ids match but decode differs')
                : `got [${got}]  want [${ids}]`,
        });
    }
    return { rows, ok: rows.every((r) => r.ok) };
}
