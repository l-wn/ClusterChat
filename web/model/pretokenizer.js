// Pure pre-tokenizer validation and regex helpers shared by the BPE tokenizer
// (web/model/tokenizer.js) and HuggingFace repo pre-checks (web/hf/repo.js).
// Zero runtime dependencies so HF inspection code never pulls in loader/GPU modules.

// The GPT-2 pretokenizer regex, which tokenizers' ByteLevel{use_regex:true}
// applies. The default splitRe for a checkpoint with no explicit Split step.
export const PRETOK_RE = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

const isAsciiLetter = (ch) => (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');

// Non-ASCII codepoints that participate in Unicode simple case folding with
// ASCII letters (CaseFolding.txt C+S), matching Rust's regex crate and /iu:
//   's'/'S' <-> U+017F (ſ, LATIN SMALL LETTER LONG S)
//   'k'/'K' <-> U+212A (K, KELVIN SIGN)
const ASCII_FOLD_EXTRA = { s: '\u017f', k: '\u212a' };

const foldAsciiLetter = (ch) => {
    const lo = ch.toLowerCase();
    return lo + lo.toUpperCase() + (ASCII_FOLD_EXTRA[lo] ?? '');
};

// Expand a single Rust regex inline case-insensitive group `(?i:...)` into an
// equivalent ECMAScript non-capturing group without using the global /i flag.
// Keeping /gu (without /i) ensures \p{Lu} and \p{Ll} remain case-sensitive in
// patterns like o200k_base.
function expandCaseInsensitiveGroup(pattern, start) {
    let out = '(?:';
    let i = start;
    let depth = 1;
    let inClass = false;

    while (i < pattern.length) {
        const ch = pattern[i];
        if (ch === '\\') {
            if (i + 1 >= pattern.length) {
                throw new Error(`dangling escape in regex ${JSON.stringify(pattern)}`);
            }
            const next = pattern[i + 1];
            if ('pPxuck'.includes(next)) {
                throw new Error(`unsupported escape \\${next} inside (?i:...) in ${JSON.stringify(pattern)}`);
            }
            out += ch + next;
            i += 2;
            continue;
        }
        if (inClass) {
            if (ch === ']') {
                inClass = false;
                out += ']';
                i++;
                continue;
            }
            if (isAsciiLetter(ch) && i + 2 < pattern.length
                && pattern[i + 1] === '-' && isAsciiLetter(pattern[i + 2])) {
                const end = pattern[i + 2];
                const sameCase = (ch >= 'a' && ch <= 'z' && end >= 'a' && end <= 'z')
                    || (ch >= 'A' && ch <= 'Z' && end >= 'A' && end <= 'Z');
                if (!sameCase) {
                    throw new Error(`unsupported mixed-case range ${ch}-${end} inside (?i:...)`);
                }
                const loStart = ch.toLowerCase();
                const loEnd = end.toLowerCase();
                let extra = '';
                if (loStart <= 's' && 's' <= loEnd) extra += '\u017f';
                if (loStart <= 'k' && 'k' <= loEnd) extra += '\u212a';
                out += `${loStart}-${loEnd}${loStart.toUpperCase()}-${loEnd.toUpperCase()}${extra}`;
                i += 3;
                continue;
            }
            const sym = String.fromCodePoint(pattern.codePointAt(i));
            if (sym.length === 1 && isAsciiLetter(sym)) {
                out += foldAsciiLetter(sym);
            } else if (sym.toLowerCase() !== sym.toUpperCase()) {
                throw new Error(`unsupported non-ASCII cased character ${JSON.stringify(sym)} inside (?i:...)`);
            } else {
                out += sym;
            }
            i += sym.length;
            continue;
        }
        if (ch === '[') {
            inClass = true;
            out += '[';
            i++;
            continue;
        }
        if (ch === '(') {
            if (pattern[i + 1] === '?') {
                const ok = pattern.startsWith('(?:', i) || pattern.startsWith('(?=', i)
                    || pattern.startsWith('(?!', i) || pattern.startsWith('(?<=', i)
                    || pattern.startsWith('(?<!', i);
                if (!ok) {
                    throw new Error(`unsupported group inside (?i:...) in ${JSON.stringify(pattern)}`);
                }
            }
            depth++;
            out += '(';
            i++;
            continue;
        }
        if (ch === ')') {
            depth--;
            out += ')';
            i++;
            if (depth === 0) return { expanded: out, nextIndex: i };
            continue;
        }
        const sym = String.fromCodePoint(pattern.codePointAt(i));
        if (sym.length === 1 && isAsciiLetter(sym)) {
            out += `[${foldAsciiLetter(sym)}]`;
        } else if (sym.toLowerCase() !== sym.toUpperCase()) {
            throw new Error(`unsupported non-ASCII cased character ${JSON.stringify(sym)} inside (?i:...)`);
        } else {
            out += sym;
        }
        i += sym.length;
    }
    throw new Error(`unclosed (?i:...) group in ${JSON.stringify(pattern)}`);
}

// tokenizers' Rust regex crate supports inline case-insensitive groups,
// "(?i:...)", which older ECMAScript runtimes lack. Compiling the whole regex
// with /giu would fold \p{Lu} and \p{Ll} together under Unicode mode and break
// o200k_base camelCase splitting, so each (?i:...) group is expanded locally
// and compiled with /gu.
export function translateHfRegex(pattern) {
    let out = '';
    let i = 0;
    let inClass = false;
    while (i < pattern.length) {
        const ch = pattern[i];
        if (ch === '\\') {
            if (i + 1 >= pattern.length) {
                throw new Error(`dangling escape in regex ${JSON.stringify(pattern)}`);
            }
            out += ch + pattern[i + 1];
            i += 2;
            continue;
        }
        if (inClass) {
            if (ch === ']') inClass = false;
            out += ch;
            i++;
            continue;
        }
        if (ch === '[') {
            inClass = true;
            out += '[';
            i++;
            continue;
        }
        if (ch === '(' && pattern[i + 1] === '?') {
            if (pattern.startsWith('(?i:', i)) {
                const { expanded, nextIndex } = expandCaseInsensitiveGroup(pattern, i + 4);
                out += expanded;
                i = nextIndex;
                continue;
            }
            if (/^\(\?[a-zA-Z-]+[:)]/.test(pattern.slice(i))) {
                throw new Error(`unsupported inline regex modifier in ${JSON.stringify(pattern)}`);
            }
        }
        out += ch;
        i++;
    }
    return new RegExp(out, 'gu');
}

// Validate the pre_tokenizer and return { splitDigits, splitRe }: whether a
// digit split comes before the ByteLevel step, and the regex that chunks text
// before BPE. Accepts a bare ByteLevel, Sequence[Digits?, ByteLevel] (every
// SmolLM2 export), or Sequence[Split{Isolated regex},
// ByteLevel{use_regex:false}] (Llama 3's tokenizer, and others using
// tiktoken's split-then-BPE scheme). Anything else throws, because an
// unsupported pre-tokenizer would produce wrong ids with no error.
export function readPreTokenizer(pre) {
    const steps = pre?.type === 'Sequence' ? (pre.pretokenizers ?? []) : [pre];
    const kinds = steps.map((s) => s?.type);
    const bad = (why) => {
        throw new Error(`unsupported pre_tokenizer ${JSON.stringify(pre)}: ${why}`);
    };

    if (kinds.filter((k) => k === 'ByteLevel').length !== 1)
        bad('this encoder needs exactly one ByteLevel step');
    if (kinds.some((k) => k !== 'ByteLevel' && k !== 'Digits' && k !== 'Split'))
        bad(`only Digits, Split and ByteLevel are modelled, got ${kinds.join('+')}`);

    const byteLevel = steps.find((s) => s?.type === 'ByteLevel');
    const splits = steps.filter((s) => s?.type === 'Split');
    // Several Isolated splits in a row (DeepSeek V4: digit runs, CJK runs,
    // then words and punctuation): each applies to every piece the one
    // before left, keeping the text between matches. `splitChain` carries
    // them; a single Split keeps the one-regex path below.
    if (splits.length > 1) {
        if (kinds.includes('Digits')) bad('Split and Digits together is not a shape any export uses');
        if (kinds.lastIndexOf('Split') > kinds.indexOf('ByteLevel')) bad('Split must run before ByteLevel');
        for (const sp of splits) {
            if (sp.behavior !== 'Isolated' || sp.invert) bad('only Isolated, non-inverted Split steps are modelled');
            if (typeof sp.pattern?.Regex !== 'string') bad('Split needs a string pattern.Regex');
        }
        if (byteLevel.use_regex !== false) bad('ByteLevel after Split steps must have use_regex:false');
        if (byteLevel.add_prefix_space) bad('add_prefix_space is not implemented');
        return { splitDigits: false, splitRe: null, splitChain: splits.map((sp) => translateHfRegex(sp.pattern.Regex)) };
    }
    const split = splits[0];
    const digits = steps.find((s) => s?.type === 'Digits');
    if (split && digits) bad('Split and Digits together is not a shape any export uses');

    if (split) {
        if (kinds.indexOf('Split') > kinds.indexOf('ByteLevel'))
            bad('Split must run before ByteLevel');
        if (split.behavior !== 'Isolated')
            bad(`Split{behavior:${JSON.stringify(split.behavior)}} is not supported. Only ` +
                `Isolated (each match becomes its own pre-token) is`);
        if (split.invert) bad('Split{invert:true} is not modelled');
        const regex = split.pattern?.Regex;
        if (typeof regex !== 'string') bad('Split needs a string pattern.Regex');
        // The Split step has done the splitting. A ByteLevel after it with
        // use_regex:true would apply the GPT-2 pattern again to text already
        // cut on different boundaries.
        if (byteLevel.use_regex !== false)
            bad('ByteLevel after a Split step must have use_regex:false. The Split step ' +
                'already split the text');
        if (byteLevel.add_prefix_space) bad('add_prefix_space is not implemented');
        return { splitDigits: false, splitRe: translateHfRegex(regex) };
    }

    if (kinds.indexOf('Digits') > kinds.indexOf('ByteLevel'))
        bad('Digits must run before ByteLevel');
    // individual_digits:false groups runs of digits, which is a different
    // split and is not used by any SmolLM2 export.
    if (digits && digits.individual_digits === false)
        bad('Digits{individual_digits:false} is a different split');
    if (byteLevel.use_regex === false) bad('ByteLevel{use_regex:false} is not the GPT-2 split');
    if (byteLevel.add_prefix_space) bad('add_prefix_space is not implemented');

    return { splitDigits: Boolean(digits), splitRe: PRETOK_RE };
}
