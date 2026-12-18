// How a turn is wrapped before it reaches the model, and how the end of a
// reply is detected.
//
// A format is an entry in a registry: { wrap(text, opts), stop, thinking }.
// The pages and the CLI ask for one by name and never branch on which it is,
// so a new way of formatting a prompt is a registerFormat() call. In
// particular an engine that evaluates a checkpoint's own chat template can
// register itself as a format and a classifier, and every model whose
// template the built-ins below do not cover starts using it, with no change
// anywhere else.
//
// Four formats are built in:
//
//   'chatml'      <|im_start|>role\n…<|im_end|>. <|im_end|> is an end-of-turn
//                 token the checkpoint was trained to emit.
//   'qwen'        The same tokens as 'chatml', plus a thinking mode: a
//                 reasoning-effort instruction prepended to the system turn,
//                 and a <think> block opening the assistant turn. The block is
//                 left open (the model reasons, then closes it) or closed
//                 empty (no reasoning). See wrapTurn's `thinking` option.
//   'llama3'      <|start_header_id|>role<|end_header_id|>\n\n…<|eot_id|>, the
//                 format of Llama 3/3.1's chat template.
//   'transcript'  "User:"/"Assistant:" lines, for a base model. It continues
//                 them because its training data contains dialogue. It was not
//                 trained to stop, so the reply is cut by stopRe().
//
// The checkpoint chooses the format: the converter writes it into the
// manifest as `chat_format` (it recognises the three templates above by their
// tokens). A manifest without one gets 'transcript'.

// The default system message for ChatML and Qwen: our choice, since many of
// these templates have none (Qwen3, the Qwen3 2507 Instruct releases) —
// helpful, and refusing illegal and seriously harmful requests, which the
// site's terms forbid. Kept short: a long list of prohibitions makes a model
// refuse ordinary requests too. It names no model: 'chatml' is any
// checkpoint whose template speaks <|im_start|> without a thinking mode — a
// SmolLM2, a Qwen2.5, a Qwen3 2507 Instruct converted straight from
// HuggingFace — and SmolLM2's own message ("…named SmolLM, trained by
// Hugging Face"), once the default here, made every one of them say it was
// SmolLM. Not used by 'transcript', which has no system turn.
export const SYSTEM =
    'You are a helpful assistant. Do not help with anything illegal or seriously harmful, '
    + 'such as sexual content involving minors, weapons capable of mass casualties, malware, '
    + 'or planning violence, fraud or other crimes. If asked, briefly and politely decline. '
    + 'Otherwise, be as helpful as you can.';

// Llama 3's default system message, without the tool-calling and date preamble
// its full template adds.
export const LLAMA3_SYSTEM = 'You are a helpful assistant.';

// Qwen3's chat template has no default system message either: the same one.
export const QWEN_SYSTEM = SYSTEM;

// The template's text for its default reasoning_effort ('xhigh'), prepended to
// the system turn when thinking is on. Copied verbatim, so the model sees the
// instruction it was tuned with.
const QWEN_REASONING_INSTRUCTIONS =
    'Reasoning effort is set to xhigh. Please think carefully through the task, '
    + 'validate key assumptions, consider plausible alternatives, and prioritize '
    + 'correctness, consistency, and clarity in the final answer.';

const formats = new Map();
// Classifiers, tried in order: (manifest, template text or null) → a
// registered format's name, or null to pass. The built-in one reads the
// manifest; one registered later is asked first.
const classifiers = [(manifest) => manifest?.chat_format ?? null];

// format: { wrap(text, { first, system, thinking }) → string, stop: RegExp,
//           thinking: whether it has a reasoning mode }
export function registerFormat(name, format, classify = null) {
    formats.set(name, format);
    if (classify) classifiers.unshift(classify);
}

export const formatNames = () => [...formats.keys()];

// The format a model is prompted in. `template` is its chat template's text
// when known (a source's chat(), web/model/sources.js). An unknown format
// falls back to 'transcript'; it does not throw.
export function chatFormat(manifest, template = null) {
    for (const classify of classifiers) {
        const name = classify(manifest, template);
        if (name && formats.has(name)) return name;
    }
    return 'transcript';
}

// What to tell someone when a model that has a chat template is being
// prompted as a plain transcript because nothing here speaks its template:
// it will answer, and worse than it can. Null when there is nothing to say.
export function chatNotice(manifest, template = null) {
    if (chatFormat(manifest, template) !== 'transcript' || !template) return null;
    return `${manifest?.model ?? 'This model'} has its own chat format, which this client does not `
        + 'speak yet. It is being prompted as a plain transcript, so its answers will be weaker than they should be.';
}

// One user turn, as the text to encode and feed. Only the new text is encoded,
// since everything before it is in the KV cache. `first` says whether this is
// the first turn.
//
// A later turn opens with `<|im_end|>\n` (ChatML/Qwen) or `<|eot_id|>`
// (llama3). The generator stops before feeding the end-of-turn token back (or
// stops on its budget), so the cache holds an unclosed assistant turn. Without
// the closing token the model sees nested turns.
//
// `thinking` applies only to a format that has a reasoning mode ('qwen') and
// reproduces the template's two `enable_thinking` behaviours. On: prepend a
// reasoning-effort instruction and leave the assistant's <think> block open.
// Off: no instruction, and an empty closed <think></think>.
//
// Off by default: at the mesh's token rate, a reasoning trace of hundreds to
// thousands of tokens would delay the answer.
export function wrapTurn(format, text, opts = {}) {
    const fmt = formats.get(format) ?? formats.get('transcript');
    return fmt.wrap ? fmt.wrap(text, opts) : fmt.wrapParts(text, opts).map((p) => p.text).join('');
}

// Same as wrapTurn(), but returns `[{ text, special }]` segments so the
// tokenizer encodes only template delimiters with special-token matching while
// user and system text are always encoded literally (preventing prompt/role
// injection via literal `<|im_end|>`, `<|im_start|>`, `<|eot_id|>`, etc.).
export function wrapTurnParts(format, text, opts = {}) {
    const fmt = formats.get(format) ?? formats.get('transcript');
    if (fmt.wrapParts) return fmt.wrapParts(text, opts);
    return [{ text: fmt.wrap(text, opts), special: true }];
}

// Where to cut a reply that did not stop on its own, matched against the
// decoded text so far.
//
//   transcript  a base model does not reliably reuse the labels it was given.
//               Prompted with "User:/Assistant:" it produced "The Student:",
//               "Assistant:" and "Toyotomi:" in one reply. So the pattern is
//               any speaker label at the start of a line. A false positive
//               ("\nNote:") truncates the reply.
//   chatml      EOS normally ends the reply first. This catches a reply that
//               writes one of the two markers wrapTurn uses as literal text.
//   qwen        The same two markers as chatml. <think>/</think> are not turn
//               boundaries; the pages separate the reasoning with turn.js's
//               splitReasoning().
//   llama3      The same, for its own two markers.
export function stopRe(format) {
    return (formats.get(format) ?? formats.get('transcript')).stop;
}

// Whether a format has a reasoning mode to offer a toggle for.
export const hasThinking = (format) => Boolean(formats.get(format)?.thinking);

// Model-card sampling defaults for formats that publish them, or null to keep
// the page / CLI baseline. Qwen4's model card recommends distinct presets for
// thinking vs non-thinking mode.
export function samplingDefaults(format, thinking = false) {
    if (format === 'qwen4') {
        return thinking
            ? { temp: 1.0, topP: 0.95, topK: 20, rep: 1.0, freq: 0, pres: 0.0 }
            : { temp: 0.7, topP: 0.8, topK: 20, rep: 1.0, freq: 0, pres: 1.5 };
    }
    return null;
}

registerFormat('transcript', {
    stop: /\n[ \t]*[A-Z][A-Za-z0-9 ._'-]{0,24}:/,
    wrapParts: (text, { first } = {}) => [
        { text: `${first ? '' : '\n'}User: `, special: false },
        { text, special: false },
        { text: '\nAssistant:', special: false },
    ],
});

registerFormat('chatml', {
    stop: /<\|im_(?:start|end)\|>/,
    wrapParts(text, { first, system } = {}) {
        const sys = system ?? SYSTEM;
        const parts = first
            ? [
                { text: '<|im_start|>', special: true },
                { text: `system\n${sys}`, special: false },
                { text: '<|im_end|>', special: true },
                { text: '\n', special: false },
            ]
            : [
                { text: '<|im_end|>', special: true },
                { text: '\n', special: false },
            ];
        parts.push(
            { text: '<|im_start|>', special: true },
            { text: `user\n${text}`, special: false },
            { text: '<|im_end|>', special: true },
            { text: '\n', special: false },
            { text: '<|im_start|>', special: true },
            { text: 'assistant\n', special: false },
        );
        return parts;
    },
});

registerFormat('qwen', {
    stop: /<\|im_(?:start|end)\|>/,
    thinking: true,
    wrapParts(text, { first, system, thinking = false } = {}) {
        const sys = system ?? QWEN_SYSTEM;
        const sysBody = thinking ? `${QWEN_REASONING_INSTRUCTIONS}\n\n${sys}` : sys;
        const parts = first
            ? [
                { text: '<|im_start|>', special: true },
                { text: `system\n${sysBody}`, special: false },
                { text: '<|im_end|>', special: true },
                { text: '\n', special: false },
            ]
            : [
                { text: '<|im_end|>', special: true },
                { text: '\n', special: false },
            ];
        parts.push(
            { text: '<|im_start|>', special: true },
            { text: `user\n${text}`, special: false },
            { text: '<|im_end|>', special: true },
            { text: '\n', special: false },
            { text: `<|im_start|>assistant\n${thinking ? '<think>\n' : '<think>\n\n</think>\n\n'}`, special: true },
        );
        return parts;
    },
});

// Qwen4 chat encoding protocol (encoding_qwen4.py):
// - Leading system turn carries only the short reasoning-effort line
//   ("Reasoning effort is set to high." / "...off."); any further system
//   prompt follows in its own system turn.
// - Turn scaffolding (<|im_start|>role\n, <|im_end|>\n) is its own special
//   segment so content cannot merge across the header newline or inject
//   control tokens (e.g. literal <think> in user text stays ordinary text).
// - Assistant prefill is tight <think> (thinking on) or <think></think> (off),
//   with no padding newlines.
registerFormat('qwen4', {
    stop: /<\|im_(?:start|end)\|>/,
    thinking: true,
    wrapParts(text, { first, system, thinking = false } = {}) {
        const sys = system ?? QWEN_SYSTEM;
        const effort = thinking ? 'high' : 'off';
        const parts = [];
        if (first) {
            parts.push(
                { text: '<|im_start|>system\n', special: true },
                { text: `Reasoning effort is set to ${effort}.`, special: false },
                { text: '<|im_end|>\n', special: true },
            );
            if (sys) {
                parts.push(
                    { text: '<|im_start|>system\n', special: true },
                    { text: sys, special: false },
                    { text: '<|im_end|>\n', special: true },
                );
            }
        } else {
            parts.push({ text: '<|im_end|>\n', special: true });
        }
        parts.push(
            { text: '<|im_start|>user\n', special: true },
            { text, special: false },
            { text: '<|im_end|>\n', special: true },
            { text: '<|im_start|>assistant\n', special: true },
            { text: thinking ? '<think>' : '<think></think>', special: true },
        );
        return parts;
    },
});

// DeepSeek V4.1 (encoding/encoding.py, the release's authoritative
// encoder; checked token for token in tools/prompt.test.mjs):
//   first turn  <｜begin▁of▁sentence｜>[<｜System｜>[effort line]system]<｜User｜>text<｜Assistant｜>
//   later turn  <｜end▁of▁sentence｜><｜User｜>text<｜Assistant｜>   (closing the cached reply)
//   then        </think> (chat) or <think> (thinking)
// Thinking adds the reasoning-effort line ("high" = 75) after <｜System｜>,
// which then leads the first turn even without a system prompt. Only these
// markers are special: the same strings in user text encode as text.
const DSV41_EFFORT = 'Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n';
registerFormat('deepseek_v41', {
    stop: /<｜(?:User|Assistant|end▁of▁sentence)｜>/,
    thinking: true,
    wrapParts(text, { first, system, thinking = false } = {}) {
        const sys = system === undefined ? SYSTEM : system;
        const parts = [];
        if (first) {
            parts.push({ text: '<｜begin▁of▁sentence｜>', special: true });
            if (sys || thinking) {
                parts.push({ text: '<｜System｜>', special: true });
                if (thinking) parts.push({ text: DSV41_EFFORT, special: false });
                if (sys) parts.push({ text: sys, special: false });
            }
        } else {
            parts.push({ text: '<｜end▁of▁sentence｜>', special: true });
        }
        parts.push(
            { text: '<｜User｜>', special: true },
            { text, special: false },
            { text: '<｜Assistant｜>', special: true },
            { text: thinking ? '<think>' : '</think>', special: true },
        );
        return parts;
    },
});

registerFormat('llama3', {
    stop: /<\|(?:start_header_id|eot_id)\|>/,
    wrapParts(text, { first, system } = {}) {
        const sys = system ?? LLAMA3_SYSTEM;
        const parts = first
            ? [
                { text: '<|begin_of_text|><|start_header_id|>', special: true },
                { text: 'system', special: false },
                { text: '<|end_header_id|>', special: true },
                { text: `\n\n${sys}`, special: false },
                { text: '<|eot_id|>', special: true },
            ]
            : [{ text: '<|eot_id|>', special: true }];
        parts.push(
            { text: '<|start_header_id|>', special: true },
            { text: 'user', special: false },
            { text: '<|end_header_id|>', special: true },
            { text: `\n\n${text}`, special: false },
            { text: '<|eot_id|><|start_header_id|>', special: true },
            { text: 'assistant', special: false },
            { text: '<|end_header_id|>', special: true },
            { text: '\n\n', special: false },
        );
        return parts;
    },
});
