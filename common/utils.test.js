'use strict';

import assert from 'node:assert/strict';
import {test} from 'node:test';
import {toHalf} from './utils.js';

test('float16 fallback rounds to nearest, breaking ties to even', () => {
  assert.equal(toHalf(1 + 2 ** -11), 0x3c00);
  assert.equal(toHalf(1 + 3 * 2 ** -11), 0x3c02);
  assert.equal(toHalf(2 - 2 ** -11), 0x4000);
  assert.equal(toHalf(2 ** -25), 0);
  assert.equal(toHalf(2 ** -25 + 2 ** -48), 1);
  assert.equal(toHalf(-(5 * 2 ** -25)), 0x8002);
  assert.equal(toHalf(2 ** -14 - 2 ** -25), 0x0400);
  assert.equal(toHalf(-0), 0x8000);
});

test('float16 fallback distinguishes overflow, infinity and NaN', () => {
  assert.equal(toHalf(65504), 0x7bff);
  assert.equal(toHalf(65520), 0x7c00);
  assert.equal(toHalf(70000), 0x7c00);
  assert.equal(toHalf(-Infinity), 0xfc00);
  assert.equal(toHalf(NaN) & 0x7c00, 0x7c00);
  assert.notEqual(toHalf(NaN) & 0x03ff, 0);
});
