import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { formatEvent } from './log-format.js';

const translations = JSON.parse(readFileSync(new URL('./zh-CN.json', import.meta.url), 'utf8'));
const translate = (text, values = {}) => (translations[text] || text)
  .replace(/\{(\w+)\}/g, (match, key) => values[key] ?? match);
const body = '1: # Domain\u3001\u539f\u811a\u672c\n2: \u4e2d\u6587\u6b63\u6587';
const event = { time: '2026-11-16T02:27:51Z', kind: 'tool_result', stage: 2, tool: 'read_file' };

test('renders text, localized headers and line breaks', () => {
  const result = formatEvent({ ...event, summary: body }, translate);
  assert.ok(result.includes(translations.tool_result));
  assert.ok(result.includes(translate('Stage {stage}', { stage: 2 })));
  assert.ok(result.includes('\n' + body + '\n'));
  assert.ok(!result.includes('"summary"'));
});

test('decodes nested JSON and historical ASCII-escaped payloads', () => {
  const encoded = JSON.stringify({ content: body, total_lines: 2 })
    .replace(/[^\x00-\x7f]/g, char => '\\u' + char.charCodeAt(0).toString(16).padStart(4, '0'));
  for (const summary of [encoded, JSON.stringify(encoded)]) {
    const result = formatEvent({ ...event, summary }, translate);
    assert.ok(result.includes(body));
    assert.ok(!result.includes('\\u539f'));
  }
});

test('recovers historical payloads cut inside a Unicode escape', () => {
  const summary = '{"content":"1: \\u4e2d\\u6587\\n2: \\u53';
  const result = formatEvent({ ...event, summary }, translate);
  assert.ok(result.includes('1: \u4e2d\u6587\n2: '));
  assert.ok(!result.includes('\\u53'));
});

test('preserves literal code escapes, paths and HTML as text', () => {
  const summary = String.raw`C:\new\test.py <script>alert(1)</script> print("\u4e2d")`;
  assert.ok(formatEvent({ ...event, summary }, translate).includes(summary));
  for (const content of ['["one", "two"]', '"quoted text"', '{"content":"literal source code"}']) {
    assert.ok(formatEvent({ ...event, content }, translate).includes(content));
    assert.ok(formatEvent({ ...event, summary: JSON.stringify({ content }) }, translate).includes(content));
  }
});

test('renders structured output and non-tool events without losing metadata', () => {
  const result = formatEvent({ ...event, summary: { output: body, status: 'passed' } }, translate);
  assert.ok(result.includes(body));
  assert.ok(result.includes('status: passed'));
  const failure = formatEvent({ ...event, kind: 'task_failed', error: 'First line\nSecond line', usage: { tokens: 42 } }, translate);
  assert.ok(failure.includes('First line\nSecond line'));
  assert.ok(failure.includes('tokens: 42'));
});
