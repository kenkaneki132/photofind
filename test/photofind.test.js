import { test } from 'node:test';
import assert from 'node:assert/strict';
import { HNSW, bruteForce, annRecall, mulberry32, dot } from '../src/hnsw.js';
import { UnionFind, duplicateGroups, kmeans, smartAlbums } from '../src/groups.js';

function randomUnit(n, d, seed) {
  const r = mulberry32(seed);
  return Array.from({ length: n }, () => {
    // Box–Muller gaussian → uniform direction on the sphere
    const v = Array.from({ length: d }, () => Math.sqrt(-2 * Math.log(r() || 1e-12)) * Math.cos(2 * Math.PI * r()));
    const norm = Math.sqrt(dot(v, v));
    return Float32Array.from(v, (x) => x / norm);
  });
}
/** Clustered data: points near a few random centres (closer to real embedding distributions). */
function clustered(n, d, centers, spread, seed) {
  const C = randomUnit(centers, d, seed), noise = randomUnit(n, d, seed + 1);
  return noise.map((z, i) => { const c = C[i % centers]; const v = c.map((x, j) => x + spread * z[j]); const nn = Math.sqrt(dot(v, v)); return Float32Array.from(v, (x) => x / nn); });
}

test('HNSW finds exact neighbours with high recall on clustered data', () => {
  const data = clustered(2000, 48, 20, 0.6, 3), queries = clustered(50, 48, 20, 0.6, 99);
  const ids = data.map((_, i) => i);
  const index = new HNSW({ M: 12, efConstruction: 80, seed: 1 });
  data.forEach((v, i) => index.add(v, i));
  const approx = queries.map((q) => index.search(q, 10, 100));
  const exact = queries.map((q) => bruteForce(q, data, ids, 10));
  const recall = annRecall(approx, exact);
  assert.ok(recall >= 0.95, `recall@10 = ${recall}`);
});

test('HNSW: higher efSearch never lowers recall', () => {
  const data = randomUnit(1200, 32, 5), queries = randomUnit(40, 32, 6), ids = data.map((_, i) => i);
  const index = new HNSW({ M: 8, efConstruction: 60, seed: 2 });
  data.forEach((v, i) => index.add(v, i));
  const exact = queries.map((q) => bruteForce(q, data, ids, 10));
  const r = [10, 40, 160].map((ef) => annRecall(queries.map((q) => index.search(q, 10, ef)), exact));
  assert.ok(r[0] <= r[1] + 1e-9 && r[1] <= r[2] + 1e-9, JSON.stringify(r));
  assert.ok(r[2] >= 0.97, `ef=160 recall ${r[2]}`);
});

test('HNSW returns the query point itself first and respects k', () => {
  const data = randomUnit(300, 16, 8);
  const index = new HNSW({ seed: 3 });
  data.forEach((v, i) => index.add(v, `img${i}`));
  const res = index.search(data[123], 5);
  assert.equal(res.length, 5);
  assert.equal(res[0].id, 'img123');
  assert.ok(Math.abs(res[0].score - 1) < 1e-5);
  for (let i = 1; i < res.length; i++) assert.ok(res[i - 1].score >= res[i].score);
});

test('HNSW is reproducible for a seed and handles tiny indexes', () => {
  const data = randomUnit(200, 8, 11);
  const build = () => { const h = new HNSW({ seed: 9 }); data.forEach((v, i) => h.add(v, i)); return h.search(data[0], 5).map((r) => r.id); };
  assert.deepEqual(build(), build());
  assert.deepEqual(new HNSW().search(data[0]), []);
  const one = new HNSW(); one.add(data[0], 'only');
  assert.deepEqual(one.search(data[0], 3).map((r) => r.id), ['only']);
});

test('UnionFind', () => {
  const u = new UnionFind(5); u.union(0, 1); u.union(3, 4); u.union(1, 4);
  assert.equal(u.find(0), u.find(3));
  assert.notEqual(u.find(2), u.find(0));
});

test('duplicateGroups links transitive near-duplicates and ignores distinct items', () => {
  const nb = { 0: [{ id: 1, score: 0.98 }], 1: [{ id: 2, score: 0.96 }], 2: [], 3: [{ id: 4, score: 0.5 }], 4: [] };
  assert.deepEqual(duplicateGroups(5, (i) => nb[i], 0.95), [[0, 1, 2]]);
});

test('kmeans recovers well-separated clusters', () => {
  const data = clustered(300, 24, 3, 0.15, 21);         // point i belongs to centre i % 3
  const { assign } = kmeans(data, 3, { seed: 4 });
  for (let c = 0; c < 3; c++) {
    const labels = new Set(data.map((_, i) => i).filter((i) => i % 3 === c).map((i) => assign[i]));
    assert.equal(labels.size, 1, `true cluster ${c} split across ${labels.size}`);
  }
  assert.equal(new Set(assign).size, 3);
});

test('smartAlbums uses a relative margin', () => {
  const imgs = [[1, 0, 0], [0, 1, 0], [0.58, 0.58, 0.57]];
  const labels = ['beach', 'food', 'city'];
  const lv = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const a = smartAlbums(imgs, labels, lv, { margin: 0.1 });
  assert.deepEqual(a.get('beach'), [0]);
  assert.deepEqual(a.get('food'), [1]);
  assert.deepEqual(a.get('city'), []);                  // ambiguous image is not forced into an album
});

import { bruteForceFlat } from '../src/hnsw.js';

test('bruteForceFlat matches bruteForce exactly', () => {
  const data = randomUnit(500, 24, 31), q = randomUnit(5, 24, 32);
  const h = new HNSW({ seed: 4 }); data.forEach((v, i) => h.add(v, i));
  for (const x of q) {
    assert.deepEqual(bruteForceFlat(x, h, 10).map((r) => r.id), bruteForce(x, data, data.map((_, i) => i), 10).map((r) => r.id));
  }
});

test('add rejects vectors of the wrong dimension', () => {
  const h = new HNSW(); h.add(new Float32Array(8), 'a');
  assert.throws(() => h.add(new Float32Array(9), 'b'), /dimension mismatch/);
});
