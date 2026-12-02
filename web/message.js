// One transcript message, shared by peer.js and chat.js. Returns the element
// and setters for its parts. The caller appends it. A model reply's body is
// rendered as markdown (web/markdown.js); every other body is plain text.

import { renderMarkdownBlocks } from './markdown.js';

// The one highlighted phrase in a meta line: this tab's own GPU ran part of
// that reply. Marking it here rather than at the call site keeps a reply
// replayed from storage looking like one just written, and keeps the meta
// setter taking plain text.
const YOURS = 'yours included';

function setMeta(el, v) {
    const at = v.indexOf(YOURS);
    if (at < 0) { el.textContent = v; return; }
    const mark = document.createElement('span');
    mark.className = 'yours';
    mark.textContent = YOURS;
    el.replaceChildren(v.slice(0, at), mark, v.slice(at + YOURS.length));
}

function parseBlockNode(doc, html) {
    const tpl = doc.createElement('template');
    tpl.innerHTML = html;
    if (tpl.content?.firstElementChild) return tpl.content.firstElementChild;
    const div = doc.createElement('div');
    div.innerHTML = html;
    return div.firstElementChild;
}

export function makeMessage(who, text = '', cls = '') {
    const el = document.createElement('div');
    el.className = `msg ${cls}`;
    el.innerHTML = `<div class="who"></div><div class="body"></div><div class="meta"></div>`;
    el.querySelector('.who').textContent = who;
    const body = el.querySelector('.body');
    const meta = el.querySelector('.meta');
    const md = /\bmodel\b/.test(cls);
    if (md) body.classList.add('md');

    let shown = null;
    // Incremental markdown state: completed blocks above the active trailing
    // block stay frozen in `stablePrefix` and their DOM nodes are never
    // recreated during streaming, preserving text selection and avoiding O(N^2)
    // re-parses and DOM rebuilds.
    let stablePrefix = '';
    let stableCount = 0;
    let renderedHtml = [];

    const doc = el.ownerDocument ?? document;

    const putBlock = (idx, html) => {
        if (renderedHtml[idx] === html && body.children[idx]) return;
        const node = parseBlockNode(doc, html);
        if (!node) return;
        const existing = body.children[idx];
        if (existing) body.replaceChild(node, existing);
        else body.appendChild(node);
        renderedHtml[idx] = html;
    };

    const setMarkdown = (v, full = false) => {
        const src = String(v ?? '');
        if (!src) {
            stablePrefix = '';
            stableCount = 0;
            renderedHtml = [];
            body.replaceChildren();
            return;
        }
        if (full || (stablePrefix && !src.startsWith(stablePrefix))) {
            stablePrefix = '';
            stableCount = 0;
        }
        const tail = src.slice(stablePrefix.length);
        const tailBlocks = renderMarkdownBlocks(tail);

        // Only freeze a contiguous prefix of blocks that are permanently closed
        // (separated by a newline-terminated blank line or self-closing block),
        // so half-typed list items, nested items, or table rows never split an
        // in-progress list or table.
        let freezeCount = 0;
        if (!full) {
            while (freezeCount < tailBlocks.length && tailBlocks[freezeCount].stable) {
                freezeCount++;
            }
        }
        if (freezeCount > 0) {
            for (let k = 0; k < freezeCount; k++) {
                putBlock(stableCount + k, tailBlocks[k].html);
            }
            stablePrefix += tail.slice(0, tailBlocks[freezeCount - 1].endOffset);
            stableCount += freezeCount;
        }
        for (let k = freezeCount; k < tailBlocks.length; k++) {
            putBlock(stableCount + (k - freezeCount), tailBlocks[k].html);
        }

        const total = stableCount + (tailBlocks.length - freezeCount);
        while (body.children.length > total) body.lastElementChild.remove();
        renderedHtml.length = total;
    };

    const setBody = (v) => {
        if (v === shown) return;
        shown = v;
        if (md) setMarkdown(v);
        else body.textContent = v;
    };
    setBody(text);

    let thinkBox = null;
    let thinkSummary = null;
    let thinkBody = null;
    let shownReasoning = null;

    return {
        el,
        set body(v) { setBody(v); },
        // Reconcile the full markdown text once streaming ends, while keeping
        // unchanged block DOM nodes intact.
        finalize() { if (md && shown != null) setMarkdown(shown, true); },
        set meta(v) { setMeta(meta, v); },
        // The longer timing line, shown when hovering the meta line.
        set detail(v) {
            if (v) meta.title = v; else meta.removeAttribute('title');
        },
        // The reasoning block, collapsed. With thinking on, the opening
        // <think> is part of the prompt, so the reply starts inside it.
        set reasoning(v) {
            if (v === shownReasoning) return;
            shownReasoning = v;
            if (!thinkBox) {
                thinkBox = doc.createElement('details');
                thinkBox.className = 'think';
                thinkBox.innerHTML = '<summary></summary><div></div>';
                thinkSummary = thinkBox.querySelector('summary');
                thinkBody = thinkBox.querySelector('div');
                el.insertBefore(thinkBox, body);
            }
            thinkSummary.textContent = `Reasoning (${v.length} characters)`;
            thinkBody.textContent = v;
        },
    };
}
