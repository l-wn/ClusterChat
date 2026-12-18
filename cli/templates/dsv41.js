// DeepSeek-V4.1 chat & DSML tool encoding protocol (encoding/encoding.py).
// Renders chat mode (`</think>` assistant opener, no thinking budget prefix),
// merges tool results into `<｜User｜><tool_result>…</tool_result>` turns
// sorted by the preceding assistant's `calls` order, and parses V4.1 DSML
// `<｜DSML｜ calls>` / `<｜DSML｜ invoke>` / `<｜DSML｜ parameter>` tool calls.

import { SYSTEM } from '../../web/prompt.js';
import { settled } from './settled.js';

export const format = 'deepseek_v41';
export const tools = true;

export const openParts = [
    { text: '<｜Assistant｜>', special: true },
    { text: '</think>', special: true },
];
export const open = openParts.map((p) => p.text).join('');

const DSML = '｜DSML｜';
const OPEN = `<${DSML} calls>`;

export function renderParts(msgs, { tools = [], system = null, first = true } = {}) {
    const parts = first
        ? systemTurnParts(system ?? SYSTEM, tools)
        : [{ text: '<｜end▁of▁sentence｜>', special: true }];

    const merged = mergeAndSortMessages(msgs);
    for (let i = 0; i < merged.length; i++) {
        const m = merged[i];
        if (m.role === 'user') {
            parts.push({ text: '<｜User｜>', special: true });
            m.blocks.forEach((b, bi) => {
                if (bi > 0) parts.push({ text: '\n\n', special: false });
                if (b.type === 'tool_result') {
                    parts.push({ text: `<tool_result>${b.content ?? ''}</tool_result>`, special: false });
                } else {
                    if (b.text) parts.push({ text: b.text, special: false });
                }
            });
        } else if (m.role === 'assistant') {
            parts.push(...assistantParts(m));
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
    const parts = [{ text: '<｜begin▁of▁sentence｜>', special: true }];
    const sys = (system ?? '').trim();
    if (!sys && !tools.length) return parts;

    parts.push({ text: '<｜System｜>', special: true });
    if (sys) parts.push({ text: sys, special: false });
    if (tools.length) {
        if (sys) parts.push({ text: '\n\n', special: false });
        parts.push(...toolSystemParts(tools));
    }
    return parts;
}

function toolSystemParts(tools) {
    const spDsml = () => ({ text: DSML, special: true });
    const schemas = tools.map((t) => pyJson({
        name: t.name,
        description: t.description ?? '',
        parameters: t.schema ?? {},
    })).join('\n');

    return [
        { text: '## Tools\n\nYou have access to a set of tools to help answer the user\'s question. You can invoke tools by writing a "<', special: false },
        spDsml(),
        { text: ' calls>" block like the following:\n\n<', special: false },
        spDsml(),
        { text: ' calls>\n<', special: false },
        spDsml(),
        { text: ' invoke name="$TOOL_NAME">\n<', special: false },
        spDsml(),
        { text: ' parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</', special: false },
        spDsml(),
        { text: ' parameter>\n...\n</', special: false },
        spDsml(),
        { text: ' invoke>\n<', special: false },
        spDsml(),
        { text: ' invoke name="$TOOL_NAME2">\n...\n</', special: false },
        spDsml(),
        { text: ' invoke>\n</', special: false },
        spDsml(),
        { text: ' calls>\n\nString parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.\n\nIf thinking_mode is enabled (triggered by ', special: false },
        { text: '<think>', special: true },
        { text: '), you MUST output your complete reasoning inside ', special: false },
        { text: '<think>', special: true },
        { text: '...', special: false },
        { text: '</think>', special: true },
        { text: ' BEFORE any tool calls or final response.\n\nOtherwise, output directly after ', special: false },
        { text: '</think>', special: true },
        { text: ' with tool calls or final response.\n\n### Available Tool Schemas\n\n', special: false },
        { text: schemas, special: false },
        { text: '\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n', special: false },
    ];
}

function assistantParts(m) {
    const parts = [
        { text: '<｜Assistant｜>', special: true },
        { text: '</think>', special: true },
    ];
    const text = m.text ?? '';
    if (text) parts.push({ text, special: false });
    const calls = m.calls ?? [];
    if (calls.length) {
        parts.push(
            { text: '\n\n<', special: false },
            { text: DSML, special: true },
            { text: ' calls>\n', special: false },
        );
        calls.forEach((c, ci) => {
            if (ci > 0) parts.push({ text: '\n', special: false });
            parts.push(
                { text: '<', special: false },
                { text: DSML, special: true },
                { text: ` invoke name="${c.name}">\n`, special: false },
            );
            const entries = Object.entries(c.args ?? {});
            entries.forEach(([k, v], pi) => {
                if (pi > 0) parts.push({ text: '\n', special: false });
                const isStr = typeof v === 'string';
                const val = isStr ? v : pyJson(v);
                parts.push(
                    { text: '<', special: false },
                    { text: DSML, special: true },
                    { text: ` parameter name="${k}" string="${isStr ? 'true' : 'false'}">${val}</`, special: false },
                    { text: DSML, special: true },
                    { text: ' parameter>', special: false },
                );
            });
            parts.push(
                { text: '\n</', special: false },
                { text: DSML, special: true },
                { text: ' invoke>', special: false },
            );
        });
        parts.push(
            { text: '\n</', special: false },
            { text: DSML, special: true },
            { text: ' calls>', special: false },
        );
    }
    parts.push({ text: '<｜end▁of▁sentence｜>', special: true });
    return parts;
}

// Merge `tool` messages and consecutive `user` messages into `<｜User｜>`
// content-block lists, sorting `tool_result` blocks by the preceding assistant's
// `calls` order (encoding.py::merge_tool_messages + sort_tool_results_by_call_order).
function mergeAndSortMessages(msgs) {
    const merged = [];
    for (const m of msgs) {
        if (m.role === 'tool') {
            const block = { type: 'tool_result', callId: m.callId != null ? String(m.callId) : '', content: m.text ?? '' };
            if (merged.length && merged[merged.length - 1].role === 'user') {
                merged[merged.length - 1].blocks.push(block);
            } else {
                merged.push({ role: 'user', blocks: [block] });
            }
        } else if (m.role === 'user') {
            const block = { type: 'text', text: m.text ?? '' };
            if (merged.length && merged[merged.length - 1].role === 'user') {
                merged[merged.length - 1].blocks.push(block);
            } else {
                merged.push({ role: 'user', blocks: [block] });
            }
        } else {
            merged.push(m);
        }
    }

    let order = null;
    for (const m of merged) {
        if (m.role === 'assistant') {
            order = new Map();
            (m.calls ?? []).forEach((c, idx) => {
                if (c?.id != null && !order.has(String(c.id))) order.set(String(c.id), idx);
            });
        } else if (m.role === 'user' && order?.size) {
            const toolBlocks = m.blocks.filter((b) => b.type === 'tool_result');
            if (toolBlocks.length > 1) {
                const sorted = [...toolBlocks].sort(
                    (a, b) => (order.get(a.callId) ?? 0) - (order.get(b.callId) ?? 0));
                let si = 0;
                m.blocks = m.blocks.map((b) => (b.type === 'tool_result' ? sorted[si++] : b));
            }
        }
    }
    return merged;
}

function pyJson(v) {
    if (Array.isArray(v)) return `[${v.map(pyJson).join(', ')}]`;
    if (v && typeof v === 'object') {
        return `{${Object.entries(v).map(([k, x]) => `${JSON.stringify(k)}: ${pyJson(x)}`).join(', ')}}`;
    }
    return JSON.stringify(v) ?? 'null';
}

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
                    if (OPEN.startsWith(safe.slice(-n))) {
                        safe = settled(safe.slice(0, -n));
                        break;
                    }
                }
            }
            const out = safe.slice(shown);
            shown = Math.max(shown, safe.length);
            return out;
        },
        end() {
            const cut = reply.indexOf(OPEN);
            if (cut < 0) return { text: reply.trimEnd().slice(shown), calls: [] };
            const calls = parseDsmlCalls(reply.slice(cut));
            if (!calls.length) return { text: reply.trimEnd().slice(shown), calls: [] };
            const text = reply.slice(0, cut).trimEnd().slice(shown);
            return { text, calls };
        },
    };
}

function parseDsmlCalls(src) {
    const calls = [];
    const blockEnd = `</${DSML} calls>`;
    const endAt = src.indexOf(blockEnd);
    const body = endAt >= 0 ? src.slice(OPEN.length, endAt) : src.slice(OPEN.length);
    const invRe = new RegExp(`<${DSML} invoke name="([^"]+)">([\\s\\S]*?)<\\/${DSML} invoke>`, 'g');
    const paramRe = new RegExp(
        `<${DSML} parameter name="([^"]+)" string="(true|false)">([\\s\\S]*?)<\\/${DSML} parameter>`, 'g');
    let m;
    while ((m = invRe.exec(body)) !== null) {
        const rawName = m[1];
        const name = rawName.includes('::') ? rawName.split('::').pop() : rawName;
        const args = {};
        paramRe.lastIndex = 0;
        let pm;
        while ((pm = paramRe.exec(m[2])) !== null) {
            const [, key, isStr, val] = pm;
            if (isStr === 'true') {
                args[key] = val;
            } else {
                try { args[key] = JSON.parse(val); }
                catch { args[key] = val; }
            }
        }
        calls.push({ name, args });
    }
    return calls;
}
