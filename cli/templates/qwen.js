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
// When `tools` is empty, tool parsing is bypassed so replies mentioning
// `<tool_call>` are streamed verbatim without truncation.
export function parser(tools = []) {
    if (!tools.length) {
        let shown = 0, reply = '';
        return {
            feed(text) {
                reply = text;
                const safe = settled(text);
                const out = safe.slice(shown);
                shown = Math.max(shown, safe.length);
                return out;
            },
            end: () => ({ text: reply.trimEnd().slice(shown), calls: [] }),
        };
    }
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
            const cut = reply.indexOf(OPEN);
            if (cut < 0) return { text: reply.trimEnd().slice(shown), calls: [] };
            const { calls, firstCallAt } = parseToolCalls(reply.slice(cut), schemas);
            if (!calls.length) return { text: reply.trimEnd().slice(shown), calls: [] };
            const text = reply.slice(0, cut + firstCallAt).trimEnd().slice(shown);
            return { text, calls };
        },
    };
}

// Parse one or more `<tool_call><function=NAME>...</function></tool_call>`
// blocks structurally using balanced tag depth so:
//   - undeclared tool names, undeclared parameters, and text after `</tool_call>`
//     still parse cleanly instead of dropping calls or splicing XML into args;
//   - literal `</parameter>`, `</function>`, or embedded `<tool_call>` blocks
//     inside parameter values are preserved without truncation.
function parseToolCalls(src, schemas) {
    const calls = [];
    let firstCallAt = null;

    const nextOpener = (from) => {
        const re = /<tool_call>\s*<function=([^>\n]+)>/g;
        re.lastIndex = from;
        const m = re.exec(src);
        return m ? { start: m.index, bodyStart: m.index + m[0].length, name: m[1].trim() } : null;
    };

    // Match the balanced closing `</function>\s*</tool_call>` for the call
    // starting at `bodyStart`, tracking nested `<tool_call>\s*<function=...>`
    // blocks so an embedded example inside a parameter value does not close
    // the outer call prematurely. Falls back to balanced `<function=...>` /
    // `</function>` if the model omitted the closing `</tool_call>`.
    const findCallEnd = (bodyStart) => {
        const tcRe = /<tool_call>\s*<function=[^>\n]+>|<\/function>\s*<\/tool_call>/g;
        tcRe.lastIndex = bodyStart;
        let depth = 0, lastClose = null;
        for (let m; (m = tcRe.exec(src)); ) {
            if (m[0][1] === 't') {
                depth++;
            } else {
                const hit = { bodyEnd: m.index, nextPos: m.index + m[0].length };
                if (depth === 0) return hit;
                depth--;
                lastClose = hit;
            }
        }
        if (lastClose) return lastClose;

        // Fallback when `</tool_call>` was omitted.
        const fnRe = /<function=[^>\n]+>|<\/function>/g;
        fnRe.lastIndex = bodyStart;
        depth = 0;
        for (let m; (m = fnRe.exec(src)); ) {
            if (m[0][1] === 'f') {
                depth++;
            } else {
                const hit = { bodyEnd: m.index, nextPos: m.index + m[0].length };
                if (depth === 0) return hit;
                depth--;
                lastClose = hit;
            }
        }
        return lastClose;
    };

    let pos = 0;
    while (pos < src.length) {
        const open = nextOpener(pos);
        if (!open) break;
        const close = findCallEnd(open.bodyStart);
        if (!close) break;
        if (firstCallAt == null) firstCallAt = open.start;
        const body = src.slice(open.bodyStart, close.bodyEnd);
        const props = schemas.get(open.name) ?? {};
        calls.push({ name: open.name, args: parseParameters(body, props) });
        pos = close.nextPos;
    }
    return { calls, firstCallAt: firstCallAt ?? 0 };
}

function parseParameters(body, props) {
    const args = {};
    const propNames = new Set(Object.keys(props));

    const nextParam = (from) => {
        const re = /<parameter=([^>\n]+)>/g;
        re.lastIndex = from;
        const m = re.exec(body);
        return m ? { key: m[1].trim(), valStart: m.index + m[0].length } : null;
    };

    // Any `<parameter=...>` opener at balanced nesting depth 0 is a boundary
    // (declared or undeclared), so hallucinated parameters are never spliced
    // into a preceding argument. Declared names only disambiguate if the value
    // contained an unbalanced literal `<parameter=...>` string.
    const findParamEnd = (valStart, curKey) => {
        const tagRe = /<parameter=[^>\n]+>|<\/parameter>/g;
        tagRe.lastIndex = valStart;
        let nested = 0;
        let fallbackDeclared = null, fallbackEof = null;
        for (let m; (m = tagRe.exec(body)); ) {
            if (m[0][1] === 'p') {
                nested++;
                continue;
            }
            const after = m.index + m[0].length;
            const tail = body.slice(after);
            const atEof = /^\s*$/.test(tail);
            const nextM = !atEof ? /^\s*<parameter=([^>\n]+)>/.exec(tail) : null;
            const hit = { valEnd: m.index, nextPos: after };

            if (nested === 0) {
                if (atEof || nextM) return hit;
                // Stray literal `</parameter>` followed by non-delimiter text: keep scanning.
                continue;
            }
            nested--;
            if (atEof) fallbackEof = hit;
            else if (nextM) {
                const nextKey = nextM[1].trim();
                if (!fallbackDeclared && propNames.has(nextKey) && nextKey !== curKey && !Object.hasOwn(args, nextKey)) {
                    fallbackDeclared = hit;
                }
            }
        }
        return fallbackDeclared ?? fallbackEof;
    };

    let pos = 0;
    while (pos < body.length) {
        const p = nextParam(pos);
        if (!p) break;
        const valStart = body[p.valStart] === '\n' ? p.valStart + 1 : p.valStart;
        const matched = findParamEnd(valStart, p.key);
        if (!matched) break;
        let valEnd = matched.valEnd;
        if (valEnd > valStart && body[valEnd - 1] === '\n') valEnd--;
        args[p.key] = typed(body.slice(valStart, valEnd), props[p.key]);
        pos = matched.nextPos;
    }
    return args;
}

function schemaTypes(prop) {
    if (!prop || typeof prop !== 'object') return [];
    const types = [];
    if (typeof prop.type === 'string') types.push(prop.type);
    else if (Array.isArray(prop.type)) types.push(...prop.type);
    for (const branch of [...(prop.anyOf ?? []), ...(prop.oneOf ?? [])]) {
        types.push(...schemaTypes(branch));
    }
    return types;
}

// A parameter's text as the type its schema gives. Strings — including union
// types like `['string', 'null']` or `anyOf` containing `string` — stay as written.
function typed(v, prop) {
    const types = schemaTypes(prop);
    if (types.includes('string')) return v;
    const t = v.trim();
    if (!types.length && !/^[\[{]/.test(t)) return v;
    if (t === 'True' || t === 'False') return t === 'True';
    if (t === 'None') return null;
    try { return JSON.parse(t); } catch { return v; }
}
