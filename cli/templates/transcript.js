// Plain User:/Assistant: transcript format for base models and checkpoints
// without a recognized chat template. Matches web/prompt.js's 'transcript'.
// Exports no `open` (its opener is plain text, not a special token), so
// cli/core.js skips 'prompt' marks and keeps reply-level reuse intact.

import { settled } from './settled.js';

export const format = 'transcript';
export const tools = false;

export function renderParts(msgs, { system = null, first = true } = {}) {
    const parts = [];
    let needSep = !first;
    if (first && system?.trim()) {
        parts.push({ text: `${system.trim()}\n\n`, special: false });
    }
    for (const m of msgs) {
        if (m.role !== 'user' && m.role !== 'assistant') {
            throw new Error(`this model's format (transcript) has no "${m.role}" messages`);
        }
        const label = m.role === 'user' ? 'User' : 'Assistant';
        parts.push(
            { text: `${needSep ? '\n' : ''}${label}: `, special: false },
            { text: m.text.trim(), special: false },
        );
        needSep = true;
    }
    parts.push({ text: '\nAssistant:', special: false });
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
