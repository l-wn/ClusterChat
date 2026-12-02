// ChatML without tools, for checkpoints like the tiny test model.

import { SYSTEM } from '../../web/prompt.js';
import { settled } from './settled.js';

export const format = 'chatml';
export const tools = false;

// The assistant-turn opener every render() ends on. A context that stops here
// is ready to generate, so cli/core.js feeds just this to regenerate a reply
// it already has the prompt for.
export const openParts = [
    { text: '<|im_start|>', special: true },
    { text: 'assistant\n', special: false },
];
export const open = openParts.map((p) => p.text).join('');

export function renderParts(msgs, { system = null, first = true } = {}) {
    const parts = first
        ? [
            { text: '<|im_start|>', special: true },
            { text: `system\n${(system ?? SYSTEM).trim()}`, special: false },
            { text: '<|im_end|>', special: true },
            { text: '\n', special: false },
        ]
        : [
            { text: '<|im_end|>', special: true },
            { text: '\n', special: false },
        ];
    for (const m of msgs) {
        if (m.role !== 'user' && m.role !== 'assistant') {
            throw new Error(`this model's format (chatml) has no "${m.role}" messages`);
        }
        parts.push(
            { text: '<|im_start|>', special: true },
            { text: `${m.role}\n${m.text.trim()}`, special: false },
            { text: '<|im_end|>', special: true },
            { text: '\n', special: false },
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
