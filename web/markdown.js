// A small markdown renderer for model replies. The text is HTML-escaped
// before any markup is added, so the output can only contain the tags made
// here. Links are kept only for http:, https: and mailto: URLs. Handles
// paragraphs, headings, lists, fenced and inline code, bold, italic,
// strikethrough, blockquotes, rules and simple tables. An unclosed fence (a
// reply still streaming) renders as a code block to the end.

const ESC = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
export const escapeHtml = (s) => s.replace(/[&<>"']/g, (c) => ESC[c]);

function applyEmphasis(s) {
    return s.replace(/\*\*([^*\n]+?)\*\*/g, '<strong>$1</strong>')
        .replace(/__([^_\n]+?)__/g, '<strong>$1</strong>')
        .replace(/(^|[^*\w])\*([^*\s][^*\n]*?)\*(?![*\w])/g, '$1<em>$2</em>')
        .replace(/(^|[^_\w])_([^_\s][^_\n]*?)_(?![_\w])/g, '$1<em>$2</em>')
        .replace(/~~([^~\n]+?)~~/g, '<del>$1</del>');
}

// Inline markup on one already-escaped line. Code spans are cut out first so
// nothing inside them is formatted; valid links are stashed next so emphasis
// regexes cannot corrupt characters like __ or ** inside href="...".
function inline(text) {
    const codes = [];
    let s = text.replace(/`([^`\n]+)`/g, (_, c) => {
        codes.push(c);
        return `\u0000${codes.length - 1}\u0000`;
    });
    const links = [];
    s = s.replace(/\[([^\]\n]+)\]\(([^)\s]+)\)/g, (m, label, url) => {
        const cleanUrl = url.replace(/\u0000(\d+)\u0000/g, (_, i) => `\`${codes[i]}\``);
        // `cleanUrl` is escaped already; &amp; is the only entity a URL needs.
        const raw = cleanUrl.replace(/&amp;/g, '&');
        if (!/^(https?:|mailto:)/i.test(raw)) return m;
        const formattedLabel = applyEmphasis(label)
            .replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[i]}</code>`);
        links.push(`<a href="${cleanUrl}" target="_blank" rel="noopener noreferrer">${formattedLabel}</a>`);
        return `\u0001${links.length - 1}\u0001`;
    });
    s = applyEmphasis(s);
    s = s.replace(/\u0001(\d+)\u0001/g, (_, i) => links[i]);
    return s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[i]}</code>`);
}

const isRule = (l) => /^ {0,3}([-*_])( *\1){2,} *$/.test(l);
const heading = (l) => /^ {0,3}(#{1,6}) +(.*?)(?: +#+)? *$/.exec(l);
const bullet = (l) => /^( *)([-*+]|\d{1,9}[.)]) +(.*)$/.exec(l);
const fence = (l) => /^ {0,3}(```|~~~)(.*)$/.exec(l);
const tableRow = (l) => /^ *\|.*\| *$/.test(l);
const tableSep = (l) => /^ *\|( *:?-+:? *\|)+ *$/.test(l);
const cells = (l) => l.trim().replace(/^\||\|$/g, '').split('|').map((c) => inline(c.trim()));

// Markdown to top-level HTML blocks, each with line/offset bounds and a
// `stable` flag indicating whether the block is permanently closed (cannot be
// modified by any future text appended during streaming).
export function renderMarkdownBlocks(src) {
    const raw = String(src ?? '');
    const lineStarts = [0];
    for (const m of raw.matchAll(/\r\n?|\n/g)) lineStarts.push(m.index + m[0].length);
    const lines = escapeHtml(raw).replace(/\r\n?/g, '\n').split('\n');
    const out = [];
    let para = [];
    let paraStart = 0;
    const push = (html, startLine, endLine, selfClosing = false) => {
        out.push({
            html,
            startLine,
            endLine,
            startOffset: lineStarts[startLine] ?? raw.length,
            endOffset: lineStarts[endLine] ?? raw.length,
            selfClosing,
            stable: false,
        });
    };
    const flush = (endLine) => {
        if (para.length) push(`<p>${para.map(inline).join('<br>')}</p>`, paraStart, endLine, false);
        para = [];
    };

    for (let i = 0; i < lines.length; i++) {
        const line = lines[i];

        const f = fence(line);
        if (f) {
            flush(i);
            const start = i;
            const lang = f[2].trim().split(/\s/)[0];
            const body = [];
            for (i++; i < lines.length && !new RegExp(`^ {0,3}${f[1]}\\s*$`).test(lines[i]); i++) body.push(lines[i]);
            const closed = i < lines.length;
            const cls = /^[\w+#-]+$/.test(lang) ? ` class="language-${lang}"` : '';
            push(`<pre><code${cls}>${body.join('\n')}</code></pre>`, start, closed ? i + 1 : lines.length, closed);
            continue;
        }
        if (!line.trim()) { flush(i); continue; }
        if (isRule(line)) { flush(i); push('<hr>', i, i + 1, true); continue; }

        const h = heading(line);
        if (h) { flush(i); push(`<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`, i, i + 1, true); continue; }

        if (/^ {0,3}&gt; ?/.test(line)) {
            flush(i);
            const start = i;
            const quote = [];
            for (; i < lines.length && /^ {0,3}&gt; ?/.test(lines[i]); i++) quote.push(lines[i].replace(/^ {0,3}&gt; ?/, ''));
            i--;
            push(`<blockquote>${renderMarkdownEscaped(quote)}</blockquote>`, start, i + 1, false);
            continue;
        }

        if (tableRow(line) && i + 1 < lines.length && tableSep(lines[i + 1])) {
            flush(i);
            const start = i;
            const head = cells(line);
            const rows = [];
            for (i += 2; i < lines.length && tableRow(lines[i]); i++) rows.push(cells(lines[i]));
            i--;
            push(`<table><thead><tr>${head.map((c) => `<th>${c}</th>`).join('')}</tr></thead><tbody>` +
                rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join('')}</tr>`).join('') + '</tbody></table>',
                start, i + 1, false);
            continue;
        }

        const b = bullet(line);
        if (b) {
            flush(i);
            const start = i;
            const listOut = [];
            i = list(lines, i, listOut);
            for (const html of listOut) push(html, start, i + 1, false);
            continue;
        }

        if (!para.length) paraStart = i;
        para.push(line.trim());
    }
    flush(lines.length);

    // A line strictly before the final EOF line is terminated by a newline and
    // can never be altered by appending more characters. A block is permanently
    // closed once either (a) it is self-closing (heading, rule, closed fence)
    // and newline-terminated, (b) a newline-terminated blank line follows it,
    // or (c) a newline-terminated self-closing block follows it.
    let lastTerminatedBlank = -1;
    for (let i = lines.length - 2; i >= 0; i--) {
        if (!lines[i].trim()) { lastTerminatedBlank = i; break; }
    }
    let hasTerminatedSelfClosingAfter = false;
    for (let k = out.length - 1; k >= 0; k--) {
        const b = out[k];
        const selfDone = b.selfClosing && b.endLine < lines.length;
        b.stable = selfDone || lastTerminatedBlank >= b.endLine || hasTerminatedSelfClosingAfter;
        if (selfDone) hasTerminatedSelfClosingAfter = true;
    }

    return out;
}

// Markdown to an HTML string.
export function renderMarkdown(src) {
    return renderMarkdownBlocks(src).map((b) => b.html).join('');
}

// Lines that are already escaped (a blockquote's body).
function renderMarkdownEscaped(lines) {
    const ent = { '&amp;': '&', '&lt;': '<', '&gt;': '>', '&quot;': '"', '&#39;': "'" };
    return renderMarkdown(lines.join('\n').replace(/&(amp|lt|gt|quot|#39);/g, (m) => ent[m]));
}

// A list starting at lines[i], with nested lists by indent. Pushes its HTML
// and returns the index of its last line.
function list(lines, i, out) {
    const first = bullet(lines[i]);
    const indent = first[1].length;
    const ordered = /\d/.test(first[2]);
    const start = ordered ? parseInt(first[2], 10) : 1;
    const items = [];
    for (; i < lines.length; i++) {
        const b = bullet(lines[i]);
        if (b && b[1].length === indent) { items.push({ text: [b[3]], sub: [] }); continue; }
        if (b && b[1].length > indent) {
            const sub = [];
            i = list(lines, i, sub);
            items.at(-1).sub.push(...sub);
            continue;
        }
        // A wrapped continuation line of the item above.
        if (lines[i].trim() && /^ +\S/.test(lines[i]) && !b) { items.at(-1).text.push(lines[i].trim()); continue; }
        break;
    }
    const tag = ordered ? 'ol' : 'ul';
    const attr = ordered && start !== 1 ? ` start="${start}"` : '';
    out.push(`<${tag}${attr}>${items.map((it) => `<li>${it.text.map(inline).join(' ')}${it.sub.join('')}</li>`).join('')}</${tag}>`);
    return i - 1;
}
