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
// API: encode(text) -> Promise<number[]>,  decode(ids) -> Promise<string>.
// Both load the tokenizer on first call. Every tab tokenizes locally.

import { activeWeights, fetchRetry } from './loader.js';
import { isSource, openSource } from './sources.js';
import { PRETOK_RE, translateHfRegex, readPreTokenizer } from './pretokenizer.js';
export { PRETOK_RE, translateHfRegex, readPreTokenizer };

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

// Point the tokenizer at a different checkpoint. Must be called before the
// first encode/decode: load() memoizes, and changing the vocab mid-session
// would change the meaning of ids in use. The same source again is fine: a
// client that leaves and rejoins the same cluster sets it twice.
export function source(baseUrl) {
    const path = pathFor(baseUrl);
    if (cache && path !== tokenizerPath) throw new Error('tokenizer already loaded; set the source before first use');
    tokenizerPath = path;
}

// tokenizerPath if source() set one, otherwise the checkpoint
// /checkpoint.json names. Shared by load() and selfTest().
async function resolveTokenizerPath() {
    return tokenizerPath ?? pathFor(await activeWeights());
}

export async function load(path) {
    // Checked before resolving the path, so a loaded tokenizer does not fetch
    // the config.
    if (cache) return cache;
    path ??= await resolveTokenizerPath();

    let tk;
    if (isSource(path)) {
        tk = await (await openSource(path)).tokenizer();
    } else {
        // Fetched with retries: it is several MB and every tab needs it.
        const res = await fetchRetry(path);
        if (!res.ok) {
            throw new Error(`tokenizer.json not found at ${path} (status ${res.status}). ` +
                `tools/convert_hf.py writes it next to the weights.`);
        }
        tk = await res.json();
    }
    if (!tk?.model?.vocab || !tk?.model?.merges) {
        throw new Error('tokenizer.json missing model.vocab or model.merges');
    }
    const { splitDigits, splitRe } = readPreTokenizer(tk.pre_tokenizer);

    const vocab = tk.model.vocab;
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
    const specialRe = added.length
        ? new RegExp(added.map((a) => escapeRe(a.content)).join('|'), 'g')
        : null;

    const byteEncoder = makeByteEncoder();
    const byteDecoder = new Map();
    for (let b = 0; b < 256; b++) byteDecoder.set(byteEncoder[b], b);

    cache = { vocab, idToToken, mergeRanks, addedById, addedByContent, specialRe,
              byteEncoder, byteDecoder, splitDigits, splitRe, bpeCache: new Map() };
    return cache;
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

function bpe(word, c) {
    const hit = c.bpeCache.get(word);
    if (hit) return hit;

    let chars = Array.from(word);
    if (chars.length < 2) return chars;

    while (true) {
        let bestRank = Infinity, bestIdx = -1;
        for (let i = 0; i < chars.length - 1; i++) {
            const r = c.mergeRanks.get(chars[i] + ' ' + chars[i + 1]);
            if (r !== undefined && r < bestRank) { bestRank = r; bestIdx = i; }
        }
        if (bestIdx === -1) break;

        const a = chars[bestIdx], b = chars[bestIdx + 1];
        const next = [];
        let i = 0;
        while (i < chars.length) {
            if (i < chars.length - 1 && chars[i] === a && chars[i + 1] === b) { next.push(a + b); i += 2; }
            else { next.push(chars[i]); i++; }
        }
        chars = next;
        if (chars.length === 1) break;
    }
    c.bpeCache.set(word, chars);
    return chars;
}

function encodeChunk(text, c, out) {
    const utf8 = new TextEncoder();
    // The pre-tokenizers apply in order: the digit split (when the export has
    // one) cuts the text first, and the GPT-2 regex then runs inside each
    // piece.
    const segments = c.splitDigits ? digitSplit(text) : [text];
    for (const chunk of segments.flatMap((seg) => seg.match(c.splitRe) ?? [])) {
        let mapped = '';
        for (const b of utf8.encode(chunk)) mapped += c.byteEncoder[b];
        for (const t of bpe(mapped, c)) {
            const id = c.vocab[t];
            if (id === undefined) throw new Error(`unknown BPE token ${JSON.stringify(t)}`);
            out.push(id);
        }
    }
}

function encodeSync(text, c) {
    const out = [];
    if (!c.specialRe) { encodeChunk(text, c, out); return out; }

    // Walk the added-token matches and BPE the gaps between them.
    c.specialRe.lastIndex = 0;
    let last = 0;
    for (let m = c.specialRe.exec(text); m; m = c.specialRe.exec(text)) {
        if (m.index > last) encodeChunk(text.slice(last, m.index), c, out);
        out.push(c.addedByContent.get(m[0]));
        last = m.index + m[0].length;
    }
    if (last < text.length) encodeChunk(text.slice(last), c, out);
    return out;
}

function decodeSync(ids, c, { skipSpecial = false } = {}) {
    let out = '';
    let mapped = '';                      // pending byte-level run
    const flush = () => {
        if (!mapped) return;
        const bytes = new Uint8Array(Array.from(mapped, (ch) => c.byteDecoder.get(ch) ?? 0));
        out += new TextDecoder('utf-8', { fatal: false }).decode(bytes);
        mapped = '';
    };

    for (const id of ids) {
        const special = c.addedById.get(id);
        if (special) {
            // Added tokens are literal text, not byte-encoded. Emit or drop
            // them without byteDecoder.
            flush();
            if (!skipSpecial) out += special.content;
            continue;
        }
        const t = c.idToToken[id];
        if (t === undefined) throw new Error(`unknown id ${id}`);
        mapped += t;
    }
    flush();
    return out;
}

export async function encode(text) {
    return encodeSync(text, await load());
}

export async function decode(ids, opts) {
    return decodeSync(ids, await load(), opts);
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
        const got = encodeSync(text, c);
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
