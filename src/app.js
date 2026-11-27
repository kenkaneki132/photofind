import { HNSW, bruteForceFlat, annRecall, mulberry32 } from './hnsw.js';
import { duplicateGroups, smartAlbums } from './groups.js';

const TRANSFORMERS = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
const CLIP = 'Xenova/clip-vit-base-patch32';
const SAMPLE_BASE = 'https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/';
const SAMPLES = ['airport.jpg', 'beach.png', 'bread.png', 'bread_small.png', 'butterfly.jpg', 'cats.jpg', 'city-streets.jpg', 'corgi.jpg', 'football-match.jpg', 'house.jpg',
  'moraine-lake.png', 'new-york.jpg', 'savanna.jpg', 'tiger.jpg', 'receipt.png', 'invoice.png', 'handwriting.jpg', 'beetle.png', 'sam-car.png', 'sam-car_small.png'];
const ALBUMS = ['nature and landscapes', 'animals', 'food', 'city and buildings', 'documents and receipts', 'sports', 'vehicles', 'handwriting and notes', 'people', 'screenshots'];
const THUMB = 256;

const $ = (s) => document.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const tick = () => new Promise((r) => setTimeout(r, 0));

const photos = [];            // {name, key, thumb (object URL), full (object URL), vec}
let index = new HNSW({ M: 16, efConstruction: 100, efSearch: 64 });
let models, labelVecs = null;

// ── models ───────────────────────────────────────────────────────────────────
async function getModels() {
  if (models) return models;
  const lib = await import(TRANSFORMERS);
  const files = new Map();
  const progress_callback = (p) => {
    if (p.status !== 'progress' || !p.total) return;
    files.set(p.file, p);
    const done = [...files.values()].reduce((a, f) => a + f.loaded, 0), total = [...files.values()].reduce((a, f) => a + f.total, 0);
    status(`Downloading CLIP ${(done / 1048576).toFixed(0)} / ${(total / 1048576).toFixed(0)} MB (first time only)`, done / total);
  };
  const [processor, vision, tokenizer, text] = await Promise.all([
    lib.AutoProcessor.from_pretrained(CLIP),
    lib.CLIPVisionModelWithProjection.from_pretrained(CLIP, { progress_callback }),
    lib.AutoTokenizer.from_pretrained(CLIP),
    lib.CLIPTextModelWithProjection.from_pretrained(CLIP, { progress_callback }),
  ]);
  return (models = { lib, processor, vision, tokenizer, text });
}
const unit = (data) => { let n = 0; for (const x of data) n += x * x; n = Math.sqrt(n) || 1; return Float32Array.from(data, (x) => x / n); };
async function embedImage(canvas) {
  const { lib, processor, vision } = await getModels();
  const { image_embeds } = await vision(await processor(lib.RawImage.fromCanvas(canvas)));
  return unit(image_embeds.data);
}
async function embedTexts(texts) {
  const { tokenizer, text } = await getModels();
  const { text_embeds } = await text(tokenizer(texts, { padding: true, truncation: true }));
  const d = text_embeds.dims[1];
  return texts.map((_, i) => unit(text_embeds.data.slice(i * d, (i + 1) * d)));
}

// ── embedding cache (IndexedDB) ──────────────────────────────────────────────
const dbp = new Promise((res, rej) => { const r = indexedDB.open('photofind', 1); r.onupgradeneeded = () => r.result.createObjectStore('vec'); r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
async function idb(mode, fn) {
  const db = await dbp;
  return new Promise((res, rej) => { const t = db.transaction('vec', mode); const req = fn(t.objectStore('vec')); t.oncomplete = () => res(req.result); t.onerror = () => rej(t.error); });
}
const getVec = (k) => idb('readonly', (s) => s.get(k)).catch(() => undefined);
const putVec = (k, v) => idb('readwrite', (s) => s.put(v, k)).catch(() => {});

// ── ingestion ────────────────────────────────────────────────────────────────
async function thumbnail(blob) {
  const bmp = await createImageBitmap(blob);
  const s = THUMB / Math.max(bmp.width, bmp.height);
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(bmp.width * s)); c.height = Math.max(1, Math.round(bmp.height * s));
  c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height);
  bmp.close?.();
  return c;
}
async function ingest(items) {          // items: [{name, blob, key}]
  const fresh = items.filter((it) => !photos.some((p) => p.key === it.key));
  if (!fresh.length) return;
  $('#prog').hidden = false;
  let i = 0;
  for (const it of fresh) {
    try {
      const canvas = await thumbnail(it.blob);
      let vec = await getVec(it.key);
      if (!(vec instanceof Float32Array)) { vec = await embedImage(canvas); putVec(it.key, vec); }
      const thumb = await new Promise((r) => canvas.toBlob((b) => r(URL.createObjectURL(b)), 'image/jpeg', 0.85));
      const p = { name: it.name, key: it.key, thumb, full: URL.createObjectURL(it.blob), vec, i: photos.length };
      photos.push(p);
      index.add(vec, p.i);
    } catch (err) { console.warn(it.name, err); }
    status(`Analyzing photos on-device… ${++i} / ${fresh.length}`, i / fresh.length);
    if (i % 4 === 0) renderAll();
    await tick();
  }
  $('#prog').hidden = true;
  status(`${photos.length} photos indexed · HNSW graph with ${index.size} nodes · try a search`);
  renderAll(); renderDupes(); labelVecs = null;
}
$('#folder').addEventListener('change', (e) => { ingest([...e.target.files].filter((f) => f.type.startsWith('image/')).map((f) => ({ name: f.webkitRelativePath || f.name, blob: f, key: `${f.name}|${f.size}|${f.lastModified}` }))); e.target.value = ''; });
$('#filesIn').addEventListener('change', (e) => { ingest([...e.target.files].map((f) => ({ name: f.name, blob: f, key: `${f.name}|${f.size}|${f.lastModified}` }))); e.target.value = ''; });
document.addEventListener('dragover', (e) => e.preventDefault());
document.addEventListener('drop', (e) => { e.preventDefault(); ingest([...e.dataTransfer.files].filter((f) => f.type.startsWith('image/')).map((f) => ({ name: f.name, blob: f, key: `${f.name}|${f.size}|${f.lastModified}` }))); });
$('#samples').addEventListener('click', async () => {
  status('Fetching sample images…', 0);
  const items = [];
  for (const n of SAMPLES) { try { items.push({ name: n, blob: await (await fetch(SAMPLE_BASE + n)).blob(), key: `sample|${n}` }); } catch { /* skip */ } }
  ingest(items);
});

// ── views ────────────────────────────────────────────────────────────────────
const tile = (p, extra = '') => `<button class="tile" data-i="${p.i}" title="${esc(p.name)}"><img src="${p.thumb}" alt="${esc(p.name)}" loading="lazy">${extra}</button>`;
function renderAll() {
  $('#nAll').textContent = photos.length;
  $('#view-all').innerHTML = photos.length ? photos.map((p) => tile(p)).join('') : '<p class="empty">Choose a folder of photos, or try the 20 sample images.</p>';
}
function renderDupes() {
  const groups = duplicateGroups(photos.length, (i) => index.search(photos[i].vec, 6), 0.95);
  $('#nDup').textContent = groups.length;
  $('#view-dupes').innerHTML = groups.length
    ? groups.map((g, k) => `<article class="card"><h3>Group ${k + 1} <small>${g.length} photos · similarity ≥ 0.95</small></h3><div class="mini">${g.map((i) => tile(photos[i], `<span class="score">${esc(photos[i].name.split('/').pop())}</span>`)).join('')}</div></article>`).join('')
    : '<p class="empty">No near-duplicates found.</p>';
}
async function renderAlbums() {
  if (!photos.length) { $('#view-albums').innerHTML = '<p class="empty">Add photos first.</p>'; return; }
  $('#view-albums').innerHTML = '<p class="empty">Building albums…</p>';
  labelVecs ??= await embedTexts(ALBUMS.map((a) => `a photo of ${a}`));
  const albums = smartAlbums(photos.map((p) => p.vec), ALBUMS, labelVecs, { margin: 0.015 });
  $('#view-albums').innerHTML = [...albums.entries()].filter(([, v]) => v.length).map(([name, list]) =>
    `<article class="card"><h3>${esc(name[0].toUpperCase() + name.slice(1))} <small>${list.length}</small></h3><div class="mini">${list.map((i) => tile(photos[i])).join('')}</div></article>`).join('') || '<p class="empty">No confident albums.</p>';
}
document.querySelector('.views').addEventListener('click', (e) => {
  const b = e.target.closest('button[data-view]'); if (!b) return;
  showView(b.dataset.view);
});
function showView(v) {
  document.querySelectorAll('.views button').forEach((x) => x.classList.toggle('on', x.dataset.view === v));
  for (const name of ['all', 'results', 'dupes', 'albums', 'bench']) $(`#view-${name}`).hidden = name !== v;
  if (v === 'albums') renderAlbums().catch((err) => status('⚠ ' + err.message));
}

// ── search ───────────────────────────────────────────────────────────────────
$('#searchForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const q = $('#q').value.trim();
  if (!q || !photos.length) return;
  status('Searching…');
  const t0 = performance.now();
  const [qv] = await embedTexts([`a photo of ${q}`]);
  const t1 = performance.now();
  const hits = index.search(qv, Math.min(24, photos.length), 64);
  const t2 = performance.now();
  $('#view-results').innerHTML = hits.map((h, r) => tile(photos[h.id], `<span class="rank">#${r + 1}</span><span class="score">${h.score.toFixed(3)}</span>`)).join('');
  showView('results');
  status(`“${q}”: text encoded in ${Math.round(t1 - t0)} ms, HNSW search over ${photos.length} photos in ${(t2 - t1).toFixed(2)} ms`);
});

// ── viewer ───────────────────────────────────────────────────────────────────
document.addEventListener('click', (e) => {
  const t = e.target.closest('.tile'); if (!t) return;
  const p = photos[+t.dataset.i];
  $('#vImg').src = p.full; $('#vName').textContent = p.name;
  $('#vSimilar').innerHTML = index.search(p.vec, 9).filter((h) => h.id !== p.i).slice(0, 8).map((h) => tile(photos[h.id], `<span class="score">${h.score.toFixed(2)}</span>`)).join('');
  if (!$('#viewer').open) $('#viewer').showModal();
});
$('#vClose').addEventListener('click', () => $('#viewer').close());

// ── benchmark ────────────────────────────────────────────────────────────────
// Embedding-like test data: 100 cluster centres in 512-d with variation confined to a 24-d subspace.
// Real image embeddings have low intrinsic dimensionality; isotropic noise in all 512 dims would be an
// unrealistic worst case for every ANN index.
function embeddingLike(n, seed) {
  const r = mulberry32(seed), g = () => Math.sqrt(-2 * Math.log(r() || 1e-12)) * Math.cos(2 * Math.PI * r());
  const rb = mulberry32(12345), gb = () => Math.sqrt(-2 * Math.log(rb() || 1e-12)) * Math.cos(2 * Math.PI * rb());
  const B = Array.from({ length: 24 }, () => unit(Array.from({ length: 512 }, gb)));
  const C = Array.from({ length: 100 }, () => unit(Array.from({ length: 512 }, gb)));
  return Array.from({ length: n }, (_, i) => {
    const v = Float32Array.from(C[i % 100]);
    for (const b of B) { const a = 0.35 * g(); for (let j = 0; j < 512; j++) v[j] += a * b[j]; }
    return unit(v);
  });
}
$('#runBench').addEventListener('click', async () => {
  const n = +$('#benchN').value, ef = +$('#benchEf').value, d = 512, nq = 50;
  const btn = $('#runBench'); btn.disabled = true;
  $('#benchOut').innerHTML = '<p class="muted">Generating vectors and building the index…</p>';
  await tick();
  const data = embeddingLike(n, 1), queries = embeddingLike(nq, 2);
  const h = new HNSW({ M: 16, efConstruction: 64, seed: 3 });
  const tb = performance.now();
  for (let i = 0; i < n; i++) { h.add(data[i], i); if (i % 500 === 0) { $('#benchOut').innerHTML = `<p class="muted">Building HNSW… ${i} / ${n}</p>`; await tick(); } }
  const build = performance.now() - tb;
  let t = performance.now(); const exact = queries.map((q) => bruteForceFlat(q, h, 10)); const bfMs = (performance.now() - t) / nq;   // same flat storage + loop
  const rows = [];
  for (const e of [ef / 2, ef, ef * 2].map(Math.round)) {
    t = performance.now(); const approx = queries.map((q) => h.search(q, 10, e)); const ms = (performance.now() - t) / nq;
    rows.push({ e, ms, recall: annRecall(approx, exact) });
  }
  $('#benchOut').innerHTML = `<table><thead><tr><th>Method</th><th>Recall@10</th><th>ms / query</th><th>Speed-up</th></tr></thead><tbody>
    <tr><td>Brute force (exact)</td><td>100%</td><td>${bfMs.toFixed(2)}</td><td>1×</td></tr>
    ${rows.map((r) => `<tr><td>HNSW, efSearch = ${r.e}</td><td>${(r.recall * 100).toFixed(1)}%</td><td>${r.ms.toFixed(2)}</td><td>${(bfMs / r.ms).toFixed(1)}×</td></tr>`).join('')}
  </tbody></table><p class="muted" style="margin-top:10px">${n.toLocaleString()} vectors × ${d} dims · index built in ${(build / 1000).toFixed(1)} s (M = 16, efConstruction = 64) · ${nq} queries · brute force scans the same flat Float32Array with the same inner loop, so the comparison is fair. HNSW search time grows roughly logarithmically with N while brute force grows linearly; try 10,000.</p>`;
  window.__bench = { n, build: Math.round(build), bfMs, rows };
  btn.disabled = false;
});

function status(text, frac) {
  $('#status').textContent = text;
  if (frac != null) { $('#prog').hidden = false; $('#prog').max = 1; $('#prog').value = frac; }
}
renderAll();
