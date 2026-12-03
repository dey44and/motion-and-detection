import test from 'node:test';
import assert from 'node:assert/strict';
import { fetchSegmentation } from './api';
import type { SemanticClass } from './types';

test('segmentation labels follow the dataset palette and scanned point count', async (context) => {
  const classes: SemanticClass[] = [
    {id: 0, name: 'unlabeled', color: [0, 0, 0], count: 1},
    {id: 255, name: 'fixture class', color: [0, 0.5, 1], count: 1},
  ];
  let bytes = new Uint8Array([0, 255]);
  context.mock.method(globalThis, 'fetch', async () => new Response(bytes));

  assert.deepEqual(await fetchSegmentation('session', 1, 1, 2, classes), bytes);
  await assert.rejects(() => fetchSegmentation('session', 1, 1, 1, classes), /match this LiDAR scan/);
  bytes = new Uint8Array([0, 7]);
  await assert.rejects(() => fetchSegmentation('session', 1, 1, 2, classes), /match this LiDAR scan/);
});
