// Hierarchical Navigable Small World graph (Malkov & Yashunin, 2016) for approximate nearest-neighbour
// search over L2-normalized vectors (distance = 1 − dot product). Written from scratch, no dependencies.
//
// Performance notes: vectors live in one growable Float32Array (cache-friendly), candidate/result sets are
// binary heaps, and "visited" uses a generation-stamped Uint32Array instead of allocating a Set per search.

export const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

/** Seeded PRNG so graph construction (random levels) is reproducible. */
export function mulberry32(seed) {
  return () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

/** Binary heap of (distance, index) pairs; `max` = true makes it a max-heap. */
class Heap {
  constructor(max) { this.max = max; this.d = []; this.i = []; }
  get size() { return this.d.length; }
  topD() { return this.d[0]; }
  better(a, b) { return this.max ? this.d[a] > this.d[b] : this.d[a] < this.d[b]; }
  swap(a, b) { [this.d[a], this.d[b]] = [this.d[b], this.d[a]]; [this.i[a], this.i[b]] = [this.i[b], this.i[a]]; }
  push(dist, idx) {
    this.d.push(dist); this.i.push(idx);
    let c = this.d.length - 1;
    while (c > 0) { const p = (c - 1) >> 1; if (!this.better(c, p)) break; this.swap(c, p); c = p; }
  }
  pop() {
    const d = this.d[0], i = this.i[0];
    const ld = this.d.pop(), li = this.i.pop();
    if (this.d.length) {
      this.d[0] = ld; this.i[0] = li;
      let c = 0;
      for (;;) {
        const l = 2 * c + 1, r = l + 1; let b = c;
        if (l < this.d.length && this.better(l, b)) b = l;
        if (r < this.d.length && this.better(r, b)) b = r;
        if (b === c) break;
        this.swap(c, b); c = b;
      }
    }
    return [d, i];
  }
}

export class HNSW {
  constructor({ M = 16, efConstruction = 100, efSearch = 64, seed = 42 } = {}) {
    Object.assign(this, { M, Mmax0: 2 * M, efConstruction, efSearch });
    this.mL = 1 / Math.log(M);
    this.rand = mulberry32(seed);
    this.dim = 0;
    this.data = new Float32Array(0);   // flat storage: vector i at [i*dim, (i+1)*dim)
    this.count = 0;
    this.ids = [];
    this.layers = [];                  // layers[l]: Map(index → neighbour index array)
    this.entry = -1;
    this.maxLevel = -1;
    this.visited = new Uint32Array(0);
    this.gen = 0;
  }

  get size() { return this.count; }
  vector(i) { return this.data.subarray(i * this.dim, (i + 1) * this.dim); }

  distTo(q, i) {
    const d = this.dim, o = i * d, v = this.data;
    let s = 0;
    for (let k = 0; k < d; k++) s += q[k] * v[o + k];
    return 1 - s;
  }

  ensureCapacity(n) {
    if (this.data.length >= n * this.dim) return;
    const cap = Math.max(n, Math.ceil((this.data.length / Math.max(1, this.dim)) * 1.5), 64);
    const next = new Float32Array(cap * this.dim); next.set(this.data); this.data = next;
    const vis = new Uint32Array(cap); vis.set(this.visited); this.visited = vis;
  }

  /** Best-first search on one layer from `entries`; returns up to ef results as [dist, idx] sorted ascending. */
  searchLayer(q, entries, ef, layer) {
    if (++this.gen === 0xffffffff) { this.visited.fill(0); this.gen = 1; }
    const g = this.gen, vis = this.visited;
    const cand = new Heap(false), best = new Heap(true);
    for (const e of entries) { vis[e] = g; const d = this.distTo(q, e); cand.push(d, e); best.push(d, e); }
    while (best.size > ef) best.pop();
    const L = this.layers[layer];
    while (cand.size) {
      const [cd, ci] = cand.pop();
      if (best.size >= ef && cd > best.topD()) break;
      const nb = L.get(ci);
      if (!nb) continue;
      for (let k = 0; k < nb.length; k++) {
        const n = nb[k];
        if (vis[n] === g) continue;
        vis[n] = g;
        const d = this.distTo(q, n);
        if (best.size < ef || d < best.topD()) {
          cand.push(d, n); best.push(d, n);
          if (best.size > ef) best.pop();
        }
      }
    }
    const out = [];
    while (best.size) out.push(best.pop());
    return out.reverse();                 // ascending distance
  }

  /** Neighbour selection heuristic (paper, Alg. 4): keep a candidate only if it is closer to the base
   *  than to any already selected neighbour, which spreads links in different directions. */
  selectNeighbors(cands, m) {
    const out = [];
    for (const [d, i] of cands) {
      if (out.length >= m) break;
      const vi = this.vector(i);
      let good = true;
      for (const [, j] of out) if (this.distTo(vi, j) < d) { good = false; break; }
      if (good) out.push([d, i]);
    }
    if (out.length < m) for (const c of cands) { if (out.length >= m) break; if (!out.includes(c)) out.push(c); }
    return out;
  }

  add(vector, id = this.count) {
    if (!this.dim) this.dim = vector.length;
    if (vector.length !== this.dim) throw new Error(`dimension mismatch: ${vector.length} vs ${this.dim}`);
    const idx = this.count;
    this.ensureCapacity(idx + 1);
    this.data.set(vector, idx * this.dim);
    this.count++;
    this.ids.push(id);
    const q = this.vector(idx);
    const level = Math.floor(-Math.log(this.rand() || 1e-12) * this.mL);
    while (this.layers.length <= level) this.layers.push(new Map());
    for (let l = 0; l <= level; l++) this.layers[l].set(idx, []);
    if (this.entry < 0) { this.entry = idx; this.maxLevel = level; return; }

    let ep = [this.entry];
    for (let l = this.maxLevel; l > level; l--) ep = [this.searchLayer(q, ep, 1, l)[0][1]];
    for (let l = Math.min(level, this.maxLevel); l >= 0; l--) {
      const found = this.searchLayer(q, ep, this.efConstruction, l);
      const mmax = l === 0 ? this.Mmax0 : this.M;
      const neigh = this.selectNeighbors(found, this.M);
      this.layers[l].set(idx, neigh.map((n) => n[1]));
      for (const [, n] of neigh) {
        const list = this.layers[l].get(n);
        list.push(idx);
        if (list.length > mmax) {
          const vn = this.vector(n);
          const scored = list.map((j) => [this.distTo(vn, j), j]).sort((a, b) => a[0] - b[0]);
          this.layers[l].set(n, this.selectNeighbors(scored, mmax).map((x) => x[1]));
        }
      }
      ep = found.map((f) => f[1]);
    }
    if (level > this.maxLevel) { this.maxLevel = level; this.entry = idx; }
  }

  search(q, k = 10, ef = this.efSearch) {
    if (this.entry < 0) return [];
    let ep = [this.entry];
    for (let l = this.maxLevel; l > 0; l--) ep = [this.searchLayer(q, ep, 1, l)[0][1]];
    return this.searchLayer(q, ep, Math.max(ef, k), 0).slice(0, k).map(([d, i]) => ({ id: this.ids[i], score: 1 - d }));
  }
}

/** Exact top-k by brute force: the ground truth for recall. Uses a bounded heap (O(n log k)). */
export function bruteForce(q, vectors, ids, k = 10) {
  const h = new Heap(false);       // min-heap of scores, keeps the k largest
  for (let i = 0; i < vectors.length; i++) {
    const s = dot(q, vectors[i]);
    if (h.size < k) h.push(s, i); else if (s > h.topD()) { h.pop(); h.push(s, i); }
  }
  const out = [];
  while (h.size) { const [s, i] = h.pop(); out.push({ id: ids[i], score: s }); }
  return out.reverse();
}

/** Exact top-k over the index's own flat storage: same memory layout and inner loop as HNSW, for a fair benchmark. */
export function bruteForceFlat(q, index, k = 10) {
  const { data, dim, count } = index;
  const h = new Heap(false);
  for (let i = 0; i < count; i++) {
    const o = i * dim;
    let s = 0;
    for (let j = 0; j < dim; j++) s += q[j] * data[o + j];
    if (h.size < k) h.push(s, i); else if (s > h.topD()) { h.pop(); h.push(s, i); }
  }
  const out = [];
  while (h.size) { const [s, i] = h.pop(); out.push({ id: index.ids[i], score: s }); }
  return out.reverse();
}

/** recall@k of approximate results vs exact results, averaged over queries. */
export function annRecall(approx, exact) {
  let hit = 0, total = 0;
  approx.forEach((a, i) => { const truth = new Set(exact[i].map((r) => r.id)); hit += a.filter((r) => truth.has(r.id)).length; total += exact[i].length; });
  return total ? hit / total : 1;
}
