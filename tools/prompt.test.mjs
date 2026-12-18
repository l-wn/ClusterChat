// Tests web/prompt.js in Node: the turn wrapping and stop detection. With the
// wrong wrapper a checkpoint is not prompted the way it was trained, and it
// echoes or rambles. Pure functions with no weights, so this always runs.
//
//   node tools/prompt.test.mjs

import {
    chatFormat, wrapTurn, wrapTurnParts, stopRe, SYSTEM, LLAMA3_SYSTEM, QWEN_SYSTEM,
    registerFormat, formatNames, hasThinking, chatNotice,
} from '../web/prompt.js';
import { readFileSync, existsSync } from 'node:fs';

let pass = 0, fail = 0;
const ok = (name, cond, detail = '') => {
    if (cond) { pass++; console.log(`  ok    ${name}`); }
    else { fail++; console.log(`  FAIL  ${name} ${detail}`); }
};
const eq = (name, got, want) => ok(name, got === want,
    `got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);

const QWEN_REASONING =
    'Reasoning effort is set to xhigh. Please think carefully through the task, '
    + 'validate key assumptions, consider plausible alternatives, and prioritize '
    + 'correctness, consistency, and clarity in the final answer.';

console.log('\nchatFormat: manifest.chat_format maps to the right format');
{
    eq('chatml', chatFormat({ chat_format: 'chatml' }), 'chatml');
    eq('qwen', chatFormat({ chat_format: 'qwen' }), 'qwen');
    eq('qwen4', chatFormat({ chat_format: 'qwen4' }), 'qwen4');
    eq('llama3', chatFormat({ chat_format: 'llama3' }), 'llama3');
    eq('unknown string falls back to transcript', chatFormat({ chat_format: 'bogus' }), 'transcript');
    eq('missing field falls back to transcript', chatFormat({}), 'transcript');
    eq('no manifest at all falls back to transcript', chatFormat(undefined), 'transcript');
}

console.log('\nwrapTurn(\'chatml\'): no thinking block');
{
    eq('first turn opens with the SmolLM2 default system prompt',
        wrapTurn('chatml', 'hi', { first: true }),
        `<|im_start|>system\n${SYSTEM}<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n`);
    eq('later turn has no system block',
        wrapTurn('chatml', 'again', { first: false }),
        `<|im_end|>\n<|im_start|>user\nagain<|im_end|>\n<|im_start|>assistant\n`);
}

console.log('\nwrapTurn(\'qwen\'), thinking on (opt-in): reasoning instructions + open <think>');
{
    // Thinking is off by default: an xhigh reasoning trace is hundreds to
    // thousands of tokens before the answer, which is too slow on this mesh.
    eq('first turn, thinking defaulted (no option passed): reasoning suppressed',
        wrapTurn('qwen', 'hi', { first: true }),
        `<|im_start|>system\n${QWEN_SYSTEM}<|im_end|>\n`
        + `<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`);
    eq('later turn, thinking defaulted: suppressed, no system block',
        wrapTurn('qwen', 'again', { first: false }),
        `<|im_end|>\n<|im_start|>user\nagain<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`);
    eq('first turn, thinking explicitly true',
        wrapTurn('qwen', 'hi', { first: true, thinking: true }),
        `<|im_start|>system\n${QWEN_REASONING}\n\n${QWEN_SYSTEM}<|im_end|>\n`
        + `<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n`);
    eq('later turn keeps the open <think> and no system block',
        wrapTurn('qwen', 'again', { first: false, thinking: true }),
        `<|im_end|>\n<|im_start|>user\nagain<|im_end|>\n<|im_start|>assistant\n<think>\n`);
    eq('a custom system message still gets the reasoning instructions prepended',
        wrapTurn('qwen', 'hi', { first: true, thinking: true, system: 'Be terse.' }),
        `<|im_start|>system\n${QWEN_REASONING}\n\nBe terse.<|im_end|>\n`
        + `<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n`);
}

console.log('\nwrapTurn(\'qwen\'), thinking off: no reasoning instructions, pre-closed <think>');
{
    eq('first turn, thinking false',
        wrapTurn('qwen', 'hi', { first: true, thinking: false }),
        `<|im_start|>system\n${QWEN_SYSTEM}<|im_end|>\n`
        + `<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`);
    eq('later turn, thinking false',
        wrapTurn('qwen', 'again', { first: false, thinking: false }),
        `<|im_end|>\n<|im_start|>user\nagain<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`);
    eq('custom system message, thinking false: no reasoning text',
        wrapTurn('qwen', 'hi', { first: true, thinking: false, system: 'Be terse.' }),
        `<|im_start|>system\nBe terse.<|im_end|>\n`
        + `<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`);
}

console.log('\nwrapTurn(\'qwen4\'): reasoning effort line, tight <think>, separate system turn');
{
    eq('first turn, thinking on, no custom system (matches README-tokenizer.md golden)',
        wrapTurn('qwen4', 'Write a Python function. <think>', { first: true, system: '', thinking: true }),
        '<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n'
        + '<|im_start|>user\nWrite a Python function. <think><|im_end|>\n'
        + '<|im_start|>assistant\n<think>');
    eq('first turn, thinking on, default system: two system turns',
        wrapTurn('qwen4', 'hi', { first: true, thinking: true }),
        '<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n'
        + `<|im_start|>system\n${QWEN_SYSTEM}<|im_end|>\n`
        + '<|im_start|>user\nhi<|im_end|>\n'
        + '<|im_start|>assistant\n<think>');
    eq('first turn, thinking off: effort off + tight closed <think></think>',
        wrapTurn('qwen4', 'hi', { first: true, thinking: false, system: '' }),
        '<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n'
        + '<|im_start|>user\nhi<|im_end|>\n'
        + '<|im_start|>assistant\n<think></think>');
    eq('later turn, thinking on: closes previous turn, no system turns',
        wrapTurn('qwen4', 'again', { first: false, thinking: true }),
        '<|im_end|>\n<|im_start|>user\nagain<|im_end|>\n<|im_start|>assistant\n<think>');
    eq('later turn, thinking off: tight closed <think></think>',
        wrapTurn('qwen4', 'again', { first: false, thinking: false }),
        '<|im_end|>\n<|im_start|>user\nagain<|im_end|>\n<|im_start|>assistant\n<think></think>');
}

console.log('\nwrapTurn(\'llama3\'): no thinking block');
{
    eq('first turn opens with the llama3 default system prompt',
        wrapTurn('llama3', 'hi', { first: true }),
        `<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n${LLAMA3_SYSTEM}<|eot_id|>`
        + `<|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>`
        + `<|start_header_id|>assistant<|end_header_id|>\n\n`);
}

console.log('\nstopRe: qwen shares chatml\'s markers, think tags are not a stop condition');
{
    ok('chatml matches <|im_start|>', stopRe('chatml').test('<|im_start|>'));
    ok('chatml matches <|im_end|>', stopRe('chatml').test('<|im_end|>'));
    ok('qwen matches <|im_start|>', stopRe('qwen').test('<|im_start|>'));
    ok('qwen matches <|im_end|>', stopRe('qwen').test('<|im_end|>'));
    ok('qwen does NOT stop on <think>', !stopRe('qwen').test('<think>'));
    ok('qwen does NOT stop on </think>', !stopRe('qwen').test('</think>'));
    ok('qwen4 matches <|im_start|> and <|im_end|>', stopRe('qwen4').test('<|im_start|>') && stopRe('qwen4').test('<|im_end|>'));
    ok('qwen4 does NOT stop on <think> or </think>', !stopRe('qwen4').test('<think>') && !stopRe('qwen4').test('</think>'));
    ok('llama3 matches <|eot_id|>', stopRe('llama3').test('<|eot_id|>'));
    ok('llama3 does not match chatml\'s markers', !stopRe('llama3').test('<|im_end|>'));
}

console.log('\nformats are a registry');
{
    ok('the five built-ins are registered', ['transcript', 'chatml', 'qwen', 'qwen4', 'llama3'].every((n) => formatNames().includes(n)));
    ok('qwen and qwen4 offer a reasoning toggle', hasThinking('qwen') && hasThinking('qwen4') && !hasThinking('chatml') && !hasThinking('nope'));
    const mistral = { model: 'm/Mistral', chat_format: null };
    const template = "{{ bos_token }}{% for m in messages %}[INST] {{ m.content }} [/INST]{% endfor %}";
    eq('a template nothing speaks falls back to the transcript', chatFormat(mistral, template), 'transcript');
    ok('and that is said', /has its own chat format/.test(chatNotice(mistral, template) ?? ''));
    ok('a base model with no template has nothing to say', chatNotice({ chat_format: null }, null) === null);
    ok('nor has a model whose format is spoken', chatNotice({ chat_format: 'chatml' }, '<|im_start|>') === null);
    ok('an unknown format name wraps as a transcript rather than throw',
        wrapTurn('nope', 'hi', { first: true }) === wrapTurn('transcript', 'hi', { first: true }) && stopRe('nope') === stopRe('transcript'));

    // What an engine for a checkpoint's own template would do: one call.
    registerFormat('inst', {
        stop: /\[INST\]/,
        wrap: (text, { first } = {}) => `${first ? '<s>' : ''}[INST] ${text} [/INST]`,
    }, (manifest, tpl) => (tpl?.includes('[INST]') ? 'inst' : null));
    eq('a registered format is chosen by its classifier', chatFormat(mistral, template), 'inst');
    eq('and used by wrapTurn', wrapTurn('inst', 'hi', { first: true }), '<s>[INST] hi [/INST]');
    ok('the notice goes away', chatNotice(mistral, template) === null);
    eq('the built-in classification is untouched', chatFormat({ chat_format: 'qwen' }, '<|im_start|>'), 'qwen');
}

console.log('\ndeepseek_v41: the release encoder (encoding.py), token for token');
{
    eq('a manifest names it', chatFormat({ chat_format: 'deepseek_v41' }), 'deepseek_v41');
    ok('it has a thinking mode', hasThinking('deepseek_v41'));
    ok('stops on a marker written as text', stopRe('deepseek_v41').test('ok<｜User｜>'));
    const path = 'weights/.hf-dsv41-meta/tokenizer.json';
    if (!existsSync(path)) {
        console.log(`  skip  token checks: no ${path}`);
    } else {
        const tk = JSON.parse(readFileSync(path, 'utf8'));
        globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => tk });
        const T = await import('../web/model/tokenizer.js?dsv41-prompt');
        T.source('/dsv41');
        const ref = JSON.parse(readFileSync('oracle/dsv41-prompt-cases.json', 'utf8'));
        const ids = (parts) => T.encode(parts);
        const by = Object.fromEntries(ref.cases.map((c) => [c.name, c.ids]));
        const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
        const turn = (text, o) => ids(wrapTurnParts('deepseek_v41', text, o));
        ok('chat, first turn, with a system prompt',
            same(await turn(ref.u1, { first: true, system: ref.system }), by['chat, first turn, system']));
        ok('chat, first turn, no system prompt',
            same(await turn(ref.u1, { first: true, system: '' }), by['chat, first turn, no system']));
        const two = [...await turn(ref.u1, { first: true, system: ref.system }), ...ref.a1_ids,
                     ...await turn(ref.u2, { first: false, system: ref.system })];
        ok('chat, two turns: turn 1, the reply, then turn 2 continues the cache', same(two, by['chat, two turns']));
        ok('thinking, first turn, with a system prompt',
            same(await turn(ref.u1, { first: true, system: ref.system, thinking: true }), by['thinking, first turn, system']));
        ok('thinking, first turn, no system prompt',
            same(await turn(ref.u1, { first: true, system: '', thinking: true }), by['thinking, first turn, no system']));
    }
}

console.log(`\n${pass} passed, ${fail} failed`);
if (fail) process.exit(1);
