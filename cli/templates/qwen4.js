// Qwen4 chat encoding protocol (encoding_qwen4.py), for Qwen4-35B-A3B and
// other qwen4_moe checkpoints. Renders conversations with thinking off
// (`Reasoning effort is set to off.` and tight `<think></think>`), puts tool
// results in their own `<|im_start|>tool\n` turns, and parses the XML-ish
// `<tool_call><function=...>` replies.

import { QWEN_SYSTEM } from '../../web/prompt.js';
import { parser } from './qwen.js';

export const format = 'qwen4';
export const tools = true;
export { parser };

const TOOL_PROSE_OPEN =
    '# Tools\n\n'
    + 'You may call one or more functions to assist with the user query.\n\n'
    + 'You are provided with function signatures within <tools></tools> XML tags:\n'
    + '<tools>\n';
const TOOL_PROSE_MID =
    '</tools>\n\nIf you choose to call a function, use exactly this format:\n';
const TOOL_EXAMPLE_BODY =
    '<function={function-name}>\n'
    + '<parameter={parameter-name}>\n'
    + '{parameter-value}\n'
    + '</parameter>\n'
    + '</function>\n';

// The assistant-turn opener every render() ends on. Tight <think></think>
// with no padding newlines, matching encoding_qwen4.py with effort='off'.
export const openParts = [
    { text: '<|im_start|>assistant\n', special: true },
    { text: '<think></think>', special: true },
];
export const open = openParts.map((p) => p.text).join('');

// Segmented prompt for `msgs`, matching encoding_qwen4.py's EncodeSegment
// boundaries so control tokens are emitted only for scaffolding while user,
// system, assistant and tool text stay ordinary data.
export function renderParts(msgs, { tools = [], system = null, first = true } = {}) {
    const parts = first
        ? systemTurnParts(system ?? QWEN_SYSTEM, tools)
        : [{ text: '<|im_end|>\n', special: true }];

    const ordered = reorderToolResults(msgs);
    for (const m of ordered) {
        if (m.role === 'user') {
            parts.push(
                { text: '<|im_start|>user\n', special: true },
                ...(m.text ? [{ text: m.text, special: false }] : []),
                { text: '<|im_end|>\n', special: true },
            );
        } else if (m.role === 'assistant') {
            parts.push(...assistantParts(m));
        } else if (m.role === 'tool') {
            parts.push(
                { text: '<|im_start|>tool\n', special: true },
                ...(m.text ? [{ text: m.text, special: false }] : []),
                { text: '\n<|im_end|>\n', special: true },
            );
        } else {
            throw new Error(`unexpected message role "${m.role}"`);
        }
    }
    parts.push(...openParts);
    return parts;
}

export function render(msgs, opts) {
    return renderParts(msgs, opts).map((p) => p.text).join('');
}

function systemTurnParts(system, tools) {
    const parts = [
        { text: '<|im_start|>system\n', special: true },
        { text: 'Reasoning effort is set to off.', special: false },
    ];
    if (tools.length) {
        parts.push(
            { text: '\n\n', special: true },
            { text: TOOL_PROSE_OPEN, special: true },
        );
        for (const t of tools) {
            parts.push(
                { text: pyJson({ type: 'function', function: {
                    name: t.name, description: t.description ?? '', parameters: t.schema ?? {} } }),
                  special: false },
                { text: '\n', special: true },
            );
        }
        parts.push(
            { text: TOOL_PROSE_MID, special: true },
            { text: '<tool_call>\n', special: true },
            { text: TOOL_EXAMPLE_BODY, special: false },
            { text: '</tool_call>', special: true },
        );
    }
    parts.push({ text: '<|im_end|>\n', special: true });

    const sys = system.trim();
    if (sys) {
        parts.push(
            { text: '<|im_start|>system\n', special: true },
            { text: sys, special: false },
            { text: '<|im_end|>\n', special: true },
        );
    }
    return parts;
}

function assistantParts(m) {
    const text = (m.text ?? '').trim();
    const parts = [
        { text: '<|im_start|>assistant\n', special: true },
        { text: '<think></think>', special: true },
    ];
    if (text) parts.push({ text, special: false });
    for (const c of m.calls ?? []) {
        let body = `<function=${c.name}>\n`;
        for (const [k, v] of Object.entries(c.args ?? {})) {
            body += `<parameter=${k}>\n${asText(v)}\n</parameter>\n`;
        }
        body += '</function>\n';
        parts.push(
            { text: '<tool_call>\n', special: true },
            { text: body, special: false },
            { text: '</tool_call>', special: true },
        );
    }
    parts.push(
        { text: '<|im_end|>', special: true },
        { text: '\n', special: true },
    );
    return parts;
}

// Reorder each consecutive run of `tool` messages to match the preceding
// assistant turn's `calls` order when every message in the run carries a
// matching callId (encoding_qwen4.py::_reorder_tool_results).
function reorderToolResults(msgs) {
    const out = [];
    let idPos = new Map();
    let i = 0;
    while (i < msgs.length) {
        const m = msgs[i];
        if (m.role === 'assistant') {
            idPos = new Map();
            (m.calls ?? []).forEach((c, idx) => {
                if (c?.id != null && !idPos.has(String(c.id))) idPos.set(String(c.id), idx);
            });
            out.push(m);
            i++;
            continue;
        }
        if (m.role !== 'tool') {
            out.push(m);
            i++;
            continue;
        }
        const run = [];
        let unresolved = false;
        while (i < msgs.length && msgs[i].role === 'tool') {
            const tm = msgs[i];
            const pos = tm.callId != null ? idPos.get(String(tm.callId)) : undefined;
            if (pos === undefined) unresolved = true;
            run.push({ pos, off: run.length, tm });
            i++;
        }
        if (!unresolved) run.sort((a, b) => (a.pos - b.pos) || (a.off - b.off));
        for (const r of run) out.push(r.tm);
    }
    return out;
}

// Python json.dumps(v, ensure_ascii=False): ", " and ": " separators.
function pyJson(v) {
    if (Array.isArray(v)) return `[${v.map(pyJson).join(', ')}]`;
    if (v && typeof v === 'object') {
        return `{${Object.entries(v).map(([k, x]) => `${JSON.stringify(k)}: ${pyJson(x)}`).join(', ')}}`;
    }
    return JSON.stringify(v) ?? 'null';
}

// encoding_qwen4.py::_as_text: strings verbatim, anything else JSON.
function asText(v) {
    return typeof v === 'string' ? v : pyJson(v);
}
