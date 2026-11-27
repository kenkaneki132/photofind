// Grouping utilities: near-duplicate detection (union-find over similar pairs), k-means clustering,
// and "smart albums" by zero-shot matching against text label embeddings.
import { dot, mulberry32 } from './hnsw.js';

export class UnionFind {
  constructor(n) { this.p = Array.from({ length: n }, (_, i) => i); this.r = new Array(n).fill(0); }
  find(x) { while (this.p[x] !== x) { this.p[x] = this.p[this.p[x]]; x = this.p[x]; } return x; }
  union(a, b) {
    const [x, y] = [this.find(a), this.find(b)];
    if (x === y) return;
    if (this.r[x] < this.r[y]) this.p[x] = y; else if (this.r[x] > this.r[y]) this.p[y] = x; else { this.p[y] = x; this.r[x]++; }
  }
}

/**
 * Near-duplicate groups. neighbours(i) returns [{id(index), score}] (e.g. from HNSW), so this runs in
 * O(n·k) instead of comparing every pair. Returns groups (arrays of indices) with ≥ 2 members, largest first.
 */
export function duplicateGroups(n, neighbours, threshold = 0.95) {
  const uf = new UnionFind(n);
  for (let i = 0; i < n; i++) for (const nb of neighbours(i)) if (nb.id !== i && nb.score >= threshold) uf.union(i, nb.id);
  const g = new Map();
  for (let i = 0; i < n; i++) { const r = uf.find(i); if (!g.has(r)) g.set(r, []); g.get(r).push(i); }
  return [...g.values()].filter((x) => x.length > 1).sort((a, b) => b.length - a.length);
}

const normalize = (v) => { const n = Math.sqrt(dot(v, v)) || 1; return v.map((x) => x / n); };

/** Spherical k-means with k-means++ seeding (deterministic for a seed). Returns {assign, centroids}. */
export function kmeans(vectors, k, { iters = 25, seed = 7 } = {}) {
  const rand = mulberry32(seed);
  const n = vectors.length;
  k = Math.min(k, n);
  const centroids = [vectors[Math.floor(rand() * n)]];
  while (centroids.length < k) {
    const d = vectors.map((v) => Math.min(...centroids.map((c) => 1 - dot(v, c))));
    const total = d.reduce((a, b) => a + b, 0);
    let r = rand() * total, i = 0;
    while (i < n - 1 && (r -= d[i]) > 0) i++;
    centroids.push(vectors[i]);
  }
  let assign = new Array(n).fill(0);
  for (let it = 0; it < iters; it++) {
    const next = vectors.map((v) => { let best = 0, bs = -Infinity; centroids.forEach((c, j) => { const s = dot(v, c); if (s > bs) { bs = s; best = j; } }); return best; });
    const changed = next.some((a, i) => a !== assign[i]);
    assign = next;
    for (let j = 0; j < k; j++) {
      const members = vectors.filter((_, i) => assign[i] === j);
      if (members.length) centroids[j] = normalize(members[0].map((_, d) => members.reduce((a, m) => a + m[d], 0)));
    }
    if (!changed && it > 0) break;
  }
  return { assign, centroids };
}

/**
 * Smart albums: assign each image to the label whose text embedding it matches best, if the match is
 * clearly above that image's average label similarity (CLIP scores are compressed, so use a relative margin).
 */
export function smartAlbums(imageVecs, labels, labelVecs, { margin = 0.02 } = {}) {
  const albums = new Map(labels.map((l) => [l, []]));
  imageVecs.forEach((v, i) => {
    const sims = labelVecs.map((t) => dot(v, t));
    const mean = sims.reduce((a, b) => a + b, 0) / sims.length;
    let best = 0; sims.forEach((s, j) => { if (s > sims[best]) best = j; });
    if (sims[best] - mean >= margin) albums.get(labels[best]).push(i);
  });
  return albums;
}
