import assert from 'node:assert/strict';
import test from 'node:test';
import { canvasClickAction, decodeActionPath, describePathAction } from './play-input.js';

test('scales pointer coordinates inside the canvas content and rejects its border', (t) => {
  const canvas = { getBoundingClientRect: () => ({left: 100, top: 200, width: 216, height: 108}) };
  const previous = globalThis.getComputedStyle;
  globalThis.getComputedStyle = () => ({
    borderLeftWidth: '8px', borderRightWidth: '8px', borderTopWidth: '4px', borderBottomWidth: '4px',
  });
  t.after(() => { globalThis.getComputedStyle = previous; });
  const click = (clientX, clientY) => canvasClickAction(canvas, {clientX, clientY});

  assert.equal(click(108, 204), 0x1000);
  assert.equal(click(208, 254), 0x1000 | (32 << 6) | 32);
  assert.equal(click(307.99, 303.99), 0x1fff);
  assert.equal(click(107.99, 204), null);
  assert.equal(click(308, 254), null);
  assert.equal(click(200, 304), null);
});

test('reads wide action words and coordinates without counting the format header', () => {
  const header = [0, 65, 82, 67, 51, 1];
  const path = decodeActionPath(Uint8Array.from([...header, 7, 0, 0xff, 0x1f, 6, 0]), 2);
  assert.deepEqual(path, {encoding: 'uint16le/arc-actions-v1', count: 3, actions: [7, 0x1fff]});
  const ui = (text, fields) => text.replace(/\{(\w+)\}/g, (_, key) => fields[key]);
  assert.deepEqual(path.actions.map(action => describePathAction(action, ui)), ['Action 7', 'Click (63, 63)']);
  assert.equal(decodeActionPath(Uint8Array.from(header)).count, 0);
  assert.throws(() => decodeActionPath(Uint8Array.from([...header, 1])), /Invalid binary action path/);
  assert.throws(() => decodeActionPath(Uint8Array.from([...header, 0, 0x20])), /Invalid binary action path/);
});

test('legacy bytes keep their original one-action-per-byte meaning', () => {
  assert.deepEqual(decodeActionPath(Uint8Array.of(1, 2, 6)), {
    encoding: 'uint8/discrete-1-6', count: 3, actions: [1, 2, 6],
  });
  assert.throws(() => decodeActionPath(Uint8Array.of(1, 7)), /Invalid binary action path/);
});
