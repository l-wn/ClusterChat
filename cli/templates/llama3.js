// Llama 3 / 3.1 chat format, without tools. Matches web/prompt.js's 'llama3'.

import { LLAMA3_SYSTEM } from '../../web/prompt.js';
import { settled } from './settled.js';

export const format = 'llama3';
export const tools = false;

// The assistant-turn opener every render() ends on. Starts on a special token,
// so cli/core.js can record 'prompt' marks and rewind cleanly.
export const openParts = [
    { text: '<|start_header_id|>', special: true },
    { text: 'assistant', special: false },
    { text: '<|end_header_id|>', special: true },
    { text: '\n\n', special: false },
];
export const open = openParts.map((p) => p.text).join('');

export function renderParts(msgs, { system = null, first = true } = {}) {
    const parts = first
        ? [
            { text: '<|begin_of_text|><|start_header_id|>', special: true },
            { text: 'system', special: false },
            { text: '<|end_header_id|>', special: true },
            { text: `\n\n${(system ?? LLAMA3_SYSTEM).trim()}`, special: false },
            { text: '<|eot_id|>', special: true },
        ]
        : [{ text: '<|eot_id|>', special: true }];
    for (const m of msgs) {
        if (m.role !== 'user' && m.role !== 'assistant') {
            throw new Error(`this model's format (llama3) has no "${m.role}" messages`);
        }
        parts.push(
            { text: '<|start_header_id|>', special: true },
            { text: m.role, special: false },
            { text: '<|end_header_id|>', special: true },
            { text: `\n\n${m.text.trim()}`, special: false },
            { text: '<|eot_id|>', special: true },
        );
    }
    parts.push(...openParts);
    return parts;
}

export function render(msgs, opts) {
    return renderParts(msgs, opts).map((p) => p.text).join('');
}

export function parser() {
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
