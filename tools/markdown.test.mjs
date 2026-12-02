// Tests web/markdown.js: model replies rendered as HTML. Escaping comes first,
// so no input can produce a tag the renderer did not make.
//
//   node tools/markdown.test.mjs

import { renderMarkdown as md, renderMarkdownBlocks } from '../web/markdown.js';
import { makeMessage } from '../web/message.js';

let pass = 0, fail = 0;
const eq = (name, got, want) => {
    if (got === want) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name}\n        got  ${got}\n        want ${want}`); }
};
const no = (name, got, re) => {
    if (!re.test(got)) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name}\n        got  ${got}`); }
};

console.log('\nescaping');
eq('HTML in the text is shown, not run', md('<script>alert(1)</script>'), '<p>&lt;script&gt;alert(1)&lt;/script&gt;</p>');
eq('an attribute cannot be injected through a link', md('[x](https://a.b/"onmouseover="alert(1))'),
    '<p><a href="https://a.b/&quot;onmouseover=&quot;alert(1" target="_blank" rel="noopener noreferrer">x</a>)</p>');
eq('a javascript: link stays text', md('[x](javascript:alert(1))'), '<p>[x](javascript:alert(1))</p>');
eq('a data: link stays text', md('[x](data:text/html,hi)'), '<p>[x](data:text/html,hi)</p>');
no('HTML inside code stays escaped', md('`<b>` and\n```\n<img src=x onerror=alert(1)>\n```'), /<img|<b>/);
no('an image tag in a table cell stays escaped', md('| a |\n|---|\n| <img src=x> |'), /<img/);
no('a quote cannot open a tag', md('> <iframe src=x>'), /<iframe/);

console.log('\ninline');
eq('bold and italic', md('**bold** and *it* and _it_'), '<p><strong>bold</strong> and <em>it</em> and <em>it</em></p>');
eq('inline code is not formatted inside', md('`**x**`'), '<p><code>**x**</code></p>');
eq('snake_case words are left alone', md('a_b_c and 2*3*4'), '<p>a_b_c and 2*3*4</p>');
eq('an https link', md('see [docs](https://x.y/a?b=1&c=2)'),
    '<p>see <a href="https://x.y/a?b=1&amp;c=2" target="_blank" rel="noopener noreferrer">docs</a></p>');
eq('lines in a paragraph keep their breaks', md('one\ntwo'), '<p>one<br>two</p>');

console.log('\nblocks');
eq('headings', md('# A\n### B'), '<h1>A</h1><h3>B</h3>');
eq('a fenced block with a language', md('```js\nconst a = 1;\n```'), '<pre><code class="language-js">const a = 1;</code></pre>');
eq('an unclosed fence runs to the end (streaming)', md('```\nline'), '<pre><code>line</code></pre>');
eq('a bullet list', md('- a\n- b'), '<ul><li>a</li><li>b</li></ul>');
eq('an ordered list keeps its start', md('3. c\n4. d'), '<ol start="3"><li>c</li><li>d</li></ol>');
eq('a nested list', md('- a\n  - b\n- c'), '<ul><li>a<ul><li>b</li></ul></li><li>c</li></ul>');
eq('a table', md('| a | b |\n|---|:-:|\n| 1 | 2 |'),
    '<table><thead><tr><th>a</th><th>b</th></tr></thead><tbody><tr><td>1</td><td>2</td></tr></tbody></table>');
eq('a blockquote', md('> hi'), '<blockquote><p>hi</p></blockquote>');
eq('a rule', md('a\n\n---\n\nb'), '<p>a</p><hr><p>b</p>');
eq('empty input', md(''), '');

console.log('\nIssue #47: markdown links with emphasis/code characters');
eq('double underscores in URL href stay intact',
    md('see [init](https://docs.python.org/3/reference/datamodel.html#object.__init__)'),
    '<p>see <a href="https://docs.python.org/3/reference/datamodel.html#object.__init__" target="_blank" rel="noopener noreferrer">init</a></p>');
eq('asterisks in URL href do not pair with outer ** or break DOM balance',
    md('[a](https://example.com/x**y) **z'),
    '<p><a href="https://example.com/x**y" target="_blank" rel="noopener noreferrer">a</a> **z</p>');
eq('strikethrough tildes in URL href stay intact',
    md('[s](https://example.com/a~~b~~c) and ~~strike~~'),
    '<p><a href="https://example.com/a~~b~~c" target="_blank" rel="noopener noreferrer">s</a> and <del>strike</del></p>');
eq('emphasis and inline code still render inside link labels',
    md('[**bold** `fn()`](https://example.com/__x__)'),
    '<p><a href="https://example.com/__x__" target="_blank" rel="noopener noreferrer"><strong>bold</strong> <code>fn()</code></a></p>');

console.log('\nIssue #41: incremental markdown blocks & stable DOM nodes');
{
    const doc = '# Title\n\nFirst **para**\n\n```js\nconst x = 1;\n```\n\n- item 1\n- item 2\n\nLast para';
    const blocks = renderMarkdownBlocks(doc);
    eq('renderMarkdownBlocks joins to exact renderMarkdown output',
        blocks.map((b) => b.html).join(''), md(doc));
    eq('tail slice from last block startOffset re-parses identically',
        renderMarkdownBlocks(doc.slice(blocks.at(-1).startOffset)).map((b) => b.html).join(''),
        blocks.at(-1).html);

    // Lightweight DOM mock to verify makeMessage keeps completed block nodes intact while streaming.
    const makeEl = (tag) => {
        const el = {
            tagName: tag.toUpperCase(),
            className: '',
            children: [],
            _html: '',
            _text: '',
            classList: {
                _set: new Set(),
                add(c) { this._set.add(c); },
                contains(c) { return this._set.has(c); },
            },
            get firstElementChild() { return this.children[0] ?? null; },
            get lastElementChild() { return this.children.at(-1) ?? null; },
            set textContent(v) { this._text = String(v); },
            get textContent() { return this._text; },
            set innerHTML(v) {
                this._html = String(v);
                if (this.tagName === 'TEMPLATE') {
                    const node = makeEl('BLOCK');
                    node._html = this._html;
                    this.content = { firstElementChild: node };
                    return;
                }
                if (v.includes('class="who"')) {
                    this._who = makeEl('div');
                    this._body = makeEl('div');
                    this._meta = makeEl('div');
                    this.children = [this._who, this._body, this._meta];
                } else if (v.includes('<summary>')) {
                    this._summary = makeEl('summary');
                    this._div = makeEl('div');
                    this.children = [this._summary, this._div];
                }
            },
            get innerHTML() { return this._html; },
            querySelector(sel) {
                if (sel === '.who') return this._who;
                if (sel === '.body') return this._body;
                if (sel === '.meta') return this._meta;
                if (sel === 'summary') return this._summary;
                if (sel === 'div') return this._div;
                return null;
            },
            appendChild(child) { child.parentNode = this; this.children.push(child); return child; },
            replaceChild(next, prev) {
                const idx = this.children.indexOf(prev);
                next.parentNode = this;
                this.children[idx] = next;
                return prev;
            },
            insertBefore(node, ref) {
                const idx = this.children.indexOf(ref);
                this.children.splice(idx < 0 ? this.children.length : idx, 0, node);
                return node;
            },
            replaceChildren(...nodes) { this.children = nodes; },
            remove() {
                if (!this.parentNode) return;
                const i = this.parentNode.children.indexOf(this);
                if (i >= 0) this.parentNode.children.splice(i, 1);
            },
        };
        el.ownerDocument = mockDoc;
        return el;
    };
    const mockDoc = { createElement: (t) => makeEl(t) };
    const prevDoc = globalThis.document;
    globalThis.document = mockDoc;
    try {
        const msg = makeMessage('model', '', 'model streaming');
        msg.body = 'Para one\n\nPara two';
        const firstNode = msg.el.querySelector('.body').children[0];
        msg.body = 'Para one\n\nPara two extended';
        const bodyChildren = msg.el.querySelector('.body').children;
        eq('streaming update keeps finalized block DOM node identity intact',
            bodyChildren[0] === firstNode, true);
        eq('streaming update only updates the trailing block HTML',
            bodyChildren[1].innerHTML, '<p>Para two extended</p>');

        // Character-by-character streamed-versus-full equivalence across lists,
        // nested lists, tables, blockquotes, headings, fences, rules, and paragraphs.
        const cases = [
            ['ordered list', '1. one\n2. two\n3. three'],
            ['bullet list', '- a\n- b\n- c'],
            ['table with two rows', '| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |'],
            ['nested list followed by top-level item', '- a\n  - b\n  - c\n- d'],
            ['mixed blocks', '> q1\n> q2\n\n# Heading\nPara 1\n\n```js\nconst x = 1;\n```\n\n---\n\n1. first\n2. second\n\n| k | v |\n|---|---|\n| x | 1 |\n| y | 2 |'],
        ];
        for (const [label, full] of cases) {
            const streamed = makeMessage('model', '', 'model streaming');
            const body = streamed.el.querySelector('.body');
            let firstMismatch = null;
            for (let i = 1; i <= full.length; i++) {
                const prefix = full.slice(0, i);
                streamed.body = prefix;
                const gotHtml = body.children.map((c) => c.innerHTML).join('');
                const wantHtml = md(prefix);
                if (gotHtml !== wantHtml && !firstMismatch) {
                    firstMismatch = `at len ${i} (${JSON.stringify(prefix)}): got ${gotHtml}, want ${wantHtml}`;
                }
            }
            eq(`char-by-char streamed render matches full renderMarkdown at every step (${label})`,
                firstMismatch, null);
            const preFinalNodes = [...body.children];
            streamed.finalize();
            eq(`finalize() matches full renderMarkdown (${label})`,
                body.children.map((c) => c.innerHTML).join(''), md(full));
            eq(`finalize() preserves unchanged DOM nodes (${label})`,
                body.children.every((c, idx) => c === preFinalNodes[idx]), true);
        }
    } finally {
        globalThis.document = prevDoc;
    }
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
