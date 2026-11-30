// Qwen's chat format, for the Qwen3.5 and Qwen3.8 checkpoints. Renders what
// their chat_template.jinja renders with enable_thinking=false, and parses
// the tool calls that format asks the model to write:
//
//   <tool_call>
//   <function=name>
//   <parameter=key>
//   value
//   </parameter>
//   </function>
//   </tool_call>

import { QWEN_SYSTEM } from '../../web/prompt.js';
import { settled } from './settled.js';

export const format = 'qwen';
export const tools = true;

const TOOL_INTRO = '# Tools\n\nYou have access to the following functions:\n\n<tools>';
const TOOL_RULES = '\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>';
// The assistant-turn opener every render() ends on. A context that stops here
// is ready to generate, so cli/core.js feeds just this to regenerate a reply
// it already has the prompt for.
export const openParts = [
    { text: '<|im_start|>assistant\n<think>\n\n</think>\n\n', special: true },
];
export const open = openParts[0].text;

// Segmented prompt for `msgs`, ending on an open assistant turn: template
// control tokens carry `special: true`, while system/user/assistant/tool text
// and tool definitions/arguments carry `special: false` so untrusted content
// can never emit control token IDs.
//
// `first`: `msgs` is the whole chat, so the system turn comes first.
// Otherwise `msgs` continues a chat whose context ends on the model's last
// reply, which the generator left unclosed, so the text opens by closing it.
export function renderParts(msgs, { tools = [], system = null, first = true } = {}) {
    const parts = first
        ? systemTurnParts(system ?? QWEN_SYSTEM, tools)
        : [{ text: '<|im_end|>', special: true }, { text: '\n', special: false }];
    // The template gives only the assistant turns after the last real user
    // message a <think> block.
    const lastQuery = msgs.findLastIndex((m) => m.role === 'user');
    msgs.forEach((m, i) => {
        if (m.role === 'user') {
            parts.push(
                { text: '<|im_start|>', special: true },
                { text: `user\n${m.text.trim()}`, special: false },
                { text: '<|im_end|>', special: true },
                { text: '\n', special: false },
            );
        } else if (m.role === 'assistant') {
            parts.push(...assistantParts(m, i > lastQuery),
                { text: '<|im_end|>', special: true },
                { text: '\n', special: false });
        } else if (m.role === 'tool') {
            if (msgs[i - 1]?.role !== 'tool') {
                parts.push(
                    { text: '<|im_start|>', special: true },
                    { text: 'user', special: false },
                );
            }
            parts.push(
                { text: '\n', special: false },
                { text: '<tool_response>', special: true },
                { text: `\n${m.text.trim()}\n`, special: false },
                { text: '</tool_response>', special: true },
            );
            if (msgs[i + 1]?.role !== 'tool') {
                parts.push(
                    { text: '<|im_end|>', special: true },
                    { text: '\n', special: false },
                );
            }
        } else throw new Error(`unexpected message role "${m.role}"`);
    });
    parts.push(...openParts);
    return parts;
}

export function render(msgs, opts) {
    return renderParts(msgs, opts).map((p) => p.text).join('');
}

function systemTurnParts(system, tools) {
    const text = system.trim();
    if (!tools.length) {
        return text
            ? [
                { text: '<|im_start|>', special: true },
                { text: `system\n${text}`, special: false },
                { text: '<|im_end|>', special: true },
                { text: '\n', special: false },
            ]
            : [];
    }
    const list = tools.map((t) => '\n' + pyJson({ type: 'function', function: {
        name: t.name, description: t.description ?? '', parameters: t.schema ?? {} } })).join('');
    return [
        { text: '<|im_start|>', special: true },
        { text: `system\n${TOOL_INTRO}${list}`, special: false },
        { text: TOOL_RULES, special: true },
        ...(text ? [{ text: `\n\n${text}`, special: false }] : []),
        { text: '<|im_end|>', special: true },
        { text: '\n', special: false },
    ];
}

function assistantParts(m, think) {
    const text = m.text.trim();
    const parts = [
        { text: `<|im_start|>assistant\n${think ? '<think>\n\n</think>\n\n' : ''}`, special: true },
    ];
    if (text) parts.push({ text, special: false });
    (m.calls ?? []).forEach((c, i) => {
        const sep = i ? '\n' : text ? '\n\n' : '';
        if (sep) parts.push({ text: sep, special: false });
        let body = `\n<function=${c.name}>\n`;
        for (const [k, v] of Object.entries(c.args ?? {})) {
            body += `<parameter=${k}>\n${pyString(v)}\n</parameter>\n`;
        }
        body += '</function>\n';
        parts.push(
            { text: '<tool_call>', special: true },
            { text: body, special: false },
            { text: '</tool_call>', special: true },
        );
    });
    return parts;
}

// Jinja's `tojson` (Python's json.dumps): ", " and ": " separators.
function pyJson(v) {
    if (Array.isArray(v)) return `[${v.map(pyJson).join(', ')}]`;
    if (v && typeof v === 'object') {
        return `{${Object.entries(v).map(([k, x]) => `${JSON.stringify(k)}: ${pyJson(x)}`).join(', ')}}`;
    }
    return JSON.stringify(v) ?? 'null';
}

// The template writes an object or list argument as JSON and anything else
// with Python's str().
function pyString(v) {
    if (v && typeof v === 'object') return pyJson(v);
    if (v === true) return 'True';
    if (v === false) return 'False';
    if (v == null) return 'None';
    return String(v);
}

// --- Parsing a reply ---

const OPEN = '<tool_call>';

// Reads a reply as it grows. feed() takes the whole reply so far and returns
// the text that is safe to show: up to the first <tool_call>, holding back
// what settled() holds back and anything that could be the start of the tag.
// end() returns the rest of the text and the calls.
export function parser(tools = []) {
    const schemas = new Map(tools.map((t) => [t.name, t.schema?.properties ?? {}]));
    let shown = 0, reply = '';
    const visible = () => {
        const at = reply.indexOf(OPEN);
        return at >= 0 ? reply.slice(0, at) : reply;
    };
    return {
        feed(text) {
            reply = text;
            let safe = settled(visible());
            if (reply.indexOf(OPEN) < 0) {
                for (let n = Math.min(OPEN.length - 1, safe.length); n > 0; n--) {
                    if (OPEN.startsWith(safe.slice(-n))) { safe = settled(safe.slice(0, -n)); break; }
                }
            }
            const out = safe.slice(shown);
            shown = Math.max(shown, safe.length);
            return out;
        },
        end() {
            const text = visible().trimEnd().slice(shown);
            const calls = [...reply.slice(visible().length).matchAll(
                /<function=([^>\n]+)>([\s\S]*?)<\/function>/g)].map(([, name, body]) => {
                const props = schemas.get(name.trim()) ?? {};
                const args = {};
                for (const [, k, v] of body.matchAll(/<parameter=([^>\n]+)>\n?([\s\S]*?)\n?<\/parameter>/g)) {
                    args[k.trim()] = typed(v, props[k.trim()]?.type);
                }
                return { name: name.trim(), args };
            });
            return { text, calls };
        },
    };
}

// A parameter's text as the type its schema gives. Strings stay as written.
function typed(v, type) {
    if (type === 'string' || type == null && !/^[\[{]/.test(v.trim())) return v;
    const t = v.trim();
    if (t === 'True' || t === 'False') return t === 'True';
    if (t === 'None') return null;
    try { return JSON.parse(t); } catch { return v; }
}
