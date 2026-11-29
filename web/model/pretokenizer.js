// Pure pre-tokenizer validation and regex helpers shared by the BPE tokenizer
// (web/model/tokenizer.js) and HuggingFace repo pre-checks (web/hf/repo.js).
// Zero runtime dependencies so HF inspection code never pulls in loader/GPU modules.

// The GPT-2 pretokenizer regex, which tokenizers' ByteLevel{use_regex:true}
// applies. The default splitRe for a checkpoint with no explicit Split step.
export const PRETOK_RE = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

// tokenizers' Rust regex crate supports an inline case-insensitive group,
// "(?i:...)", which ECMAScript regex syntax lacks. The patterns in use (GPT-4's
// o200k/cl100k split, which Llama 3 reuses) have it in one place, the literal
// ASCII contractions ('s, 't, …). Nothing else in them is case-sensitive:
// \p{L}, \p{N} and \s match either case. So removing the inline group and
// compiling the whole pattern case-insensitive gives the same matches.
export function translateHfRegex(pattern) {
    return new RegExp(pattern.replace(/\(\?i:/g, '(?:'), 'giu');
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
    const split = steps.find((s) => s?.type === 'Split');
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
