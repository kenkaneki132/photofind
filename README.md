# 🔎 PhotoFind: search your photos by meaning

Point PhotoFind at a folder of photos and search it in plain English (*"sunset over a lake"*, *"a receipt"*, *"dog on grass"*). It also finds visually similar shots, groups near-duplicates and sorts photos into smart albums. Everything runs **in your browser**: photos are never uploaded.

**Live:** https://kenkaneki132.github.io/photofind/ (click *Try 20 sample images* if you don't want to pick a folder)

> **Inspiration:** "Google Photos-style image matching" (large-scale similarity search with embeddings and ANN indexes) is a classic advanced ML project. PhotoFind implements it end to end, including **the ANN index itself, written from scratch**, instead of calling FAISS.

## How it works

```
photo ─► 256-px thumbnail ─► CLIP ViT-B/32 image encoder ─► 512-d unit vector ─► HNSW index
"text" ─► CLIP text encoder ("a photo of …") ─────────────► 512-d unit vector ─► k-NN search
```

| Feature | Technique |
|---|---|
| Text → photo search | CLIP joint image-text embedding space, cosine similarity |
| Similar photos | k-NN on image embeddings |
| Near-duplicates | HNSW neighbors with similarity ≥ 0.95, grouped transitively with union-find (O(n·k), not O(n²)) |
| Smart albums | zero-shot: each photo is matched to label prompts (*"a photo of food"*) using a **relative** margin, because CLIP scores are compressed |
| Clustering | spherical k-means with k-means++ seeding (deterministic) |
| Caching | embeddings in IndexedDB keyed by name + size + modified time, so re-opening a folder is instant |

## The HNSW index (`src/hnsw.js`)

A from-scratch implementation of Malkov & Yashunin's *Hierarchical Navigable Small World* graphs: random layer assignment, greedy descent through upper layers, best-first search with `efConstruction` / `efSearch`, the diversity heuristic for neighbor selection (Alg. 4), and degree-bounded pruning. It stores vectors in a flat `Float32Array`, uses binary heaps, and marks visited nodes with a generation-stamped `Uint32Array`, so a search allocates no per-query sets.

**Benchmark** (Node, 512-d embedding-like vectors, 100 queries, brute force scanning the *same* flat memory with the same inner loop):

| Vectors | Brute force | HNSW ef=64 | HNSW ef=128 |
|---|---|---|---|
| 5,000 | 13.7 ms | 3.7 ms · 94.6% recall@10 | 6.2 ms · 98.8% |
| 15,000 | 43.2 ms | 5.1 ms · 86.7% | **8.5 ms · 96.9% (5.1× faster)** |

HNSW search time grows roughly logarithmically while brute force grows linearly. **Honest caveats:** building the graph in JavaScript is slow (≈ 44 s for 5,000 vectors, CPU-bound), and for personal libraries of a few thousand photos brute force is already fast. The index matters at tens of thousands of photos and up. Run the in-app *Index benchmark* tab to reproduce.

## Verified (2026-11-26, 20 sample images)

- Searches *"a lake surrounded by mountains"*, *"a shopping receipt"*, *"a dog"*, *"a big cat in the wild"*, *"people playing soccer"* and *"airplane at the airport"* each returned the correct photo first.
- The duplicate finder grouped exactly the two planted near-duplicate pairs (`bread`/`bread_small`, `sam-car`/`sam-car_small`), with no false positives.
- Smart albums were mostly right (animals, food, documents, sports, city, nature). One miss: a beach photo landed in "handwriting and notes".

## Run it on a new machine

**Requirements:** a recent Chrome or Edge (the browsers it was tested in; picking a whole folder needs a Chromium browser, elsewhere use **Add photos**), any static web server, and **Node.js 20+** for the tests. There is no `npm install`, no API key and no build step: the app is plain HTML and JavaScript, and it loads [transformers.js](https://github.com/huggingface/transformers.js) 3.8.1 from the jsDelivr CDN.

```bash
git clone https://github.com/kenkaneki132/photofind.git
cd photofind
npx serve .                 # or: python -m http.server 8080
# open the address it prints
npm test                    # 10 tests (node:test), zero dependencies
```

The first search downloads the CLIP model (tens of MB) and caches it. Photos are read from your disk by the browser and never uploaded.

**What the tests cover:** HNSW recall ≥ 95% on clustered data, recall never decreasing as efSearch grows, self-match first, reproducibility for a seed, tiny and empty indexes, dimension checks, flat brute force matching the reference implementation, union-find, transitive duplicate grouping, k-means recovering planted clusters, and smart albums not forcing ambiguous photos into an album.

**Deploy:** push to GitHub and set *Settings → Pages → Source: GitHub Actions*. `.github/workflows/pages.yml` runs the tests on every push and pull request and publishes the folder when they pass.

## License

MIT · sample images from the [transformers.js docs dataset](https://huggingface.co/datasets/Xenova/transformers.js-docs)
