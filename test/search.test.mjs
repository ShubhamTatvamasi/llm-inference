/* Search ranking and stable-anchor tests. These use the same pure functions as the client palette
   and the build-time search index, without requiring a browser or a generated dist/. */
import { describe, test } from 'node:test';
import assert from 'node:assert/strict';

import { searchItems } from '../src/lib/search.ts';
import { qId, slugify, vizId } from '../src/lib/url.ts';

const item = (t, extra = {}) => ({ k: 's', n: '§', t, b: '', p: 'Section', h: '#', ...extra });
const chapters = [
  item('The KV Cache', { k: 'c', s: 'memory', h: '/kv-cache/' }),
  item('KV Cache Offloading', { k: 'c', s: 'memory', h: '/kv-offload/' }),
  item('Inference Lab', { k: 't', h: '/lab/' }),
  item('Attention', { k: 's', h: '/attention/#attention' }),
];

describe('client search', () => {
  test('an empty query shows only chapters and tools in their original order', () => {
    const got = searchItems(chapters, '  ');
    assert.deepEqual(got.map((it) => it.t), ['The KV Cache', 'KV Cache Offloading', 'Inference Lab']);
  });

  test('every query word must match', () => {
    assert.deepEqual(searchItems(chapters, 'kv offload').map((it) => it.t), ['KV Cache Offloading']);
    assert.deepEqual(searchItems(chapters, 'kv missing'), []);
  });

  test('an exact title outranks a prefix and a keyword-only match', () => {
    const items = [
      item('Cache', { s: '' }),
      item('Cache hierarchy', { s: '' }),
      item('Memory', { s: 'cache' }),
    ];
    assert.deepEqual(searchItems(items, 'cache').map((it) => it.t), ['Cache', 'Cache hierarchy', 'Memory']);
  });

  test('regex punctuation is matched literally instead of changing the query', () => {
    const items = [item('C++ tokens'), item('C tokens'), item('Cost [estimated]')];
    assert.deepEqual(searchItems(items, 'c++').map((it) => it.t), ['C++ tokens']);
    assert.deepEqual(searchItems(items, '[estimated]').map((it) => it.t), ['Cost [estimated]']);
  });

  test('results are capped at 60 with deterministic tie ordering', () => {
    const items = Array.from({ length: 80 }, (_, i) => item(`Cache ${i}`));
    const got = searchItems(items, 'cache');
    assert.equal(got.length, 60);
    assert.deepEqual(got.slice(0, 3).map((it) => it.t), ['Cache 0', 'Cache 1', 'Cache 2']);
  });
});

describe('stable anchors', () => {
  test('slugify handles accents, punctuation and repeated separators', () => {
    assert.equal(slugify('  KV caché — Attention / V  '), 'kv-cache-attention-v');
    assert.equal(vizId('KV cache growth'), 'viz-kv-cache-growth');
  });

  test('question ids stay bounded and have no trailing dash', () => {
    const id = qId(`Why? ${'long context '.repeat(20)}`);
    assert.ok(id.startsWith('q-why-long-context'));
    assert.ok(id.length <= 66);
    assert.ok(!id.endsWith('-'));
  });
});
