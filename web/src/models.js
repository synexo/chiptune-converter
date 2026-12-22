// Model files for the browser: fetched once, kept in the Cache API.
// The Demucs model is served in pieces (GitHub Pages limits files to 100 MB);
// models/<name>.json lists them.

const CACHE = 'chiptune-models-v1';

async function fetchWithProgress(url, onBytes) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`download failed (${res.status}) for ${url}`);
  if (!res.body) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    n += value.length;
    onBytes?.(value.length);
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

async function cached(url, load) {
  let cache = null;
  try { cache = await caches.open(CACHE); } catch { /* no Cache API (e.g. file://) */ }
  if (cache) {
    const hit = await cache.match(url);
    if (hit) return new Uint8Array(await hit.arrayBuffer());
  }
  const bytes = await load();
  if (cache) { try { await cache.put(url, new Response(bytes)); } catch { /* quota */ } }
  return bytes;
}

/** Load a model that may be split in parts. onProgress(fraction) while downloading. */
export async function loadModel(baseUrl, name, onProgress) {
  const url = new URL(name, baseUrl).href;
  return cached(url, async () => {
    let parts = [name], total = 0;
    try {
      const m = await fetch(new URL(name + '.json', baseUrl));
      if (m.ok) { const j = await m.json(); parts = j.parts; total = j.bytes; }
    } catch { /* single file */ }
    let got = 0;
    const bufs = [];
    for (const p of parts) bufs.push(await fetchWithProgress(new URL(p, baseUrl), (b) => { got += b; if (total) onProgress?.(got / total); }));
    if (bufs.length === 1) return bufs[0];
    const out = new Uint8Array(bufs.reduce((a, b) => a + b.length, 0));
    let o = 0;
    for (const b of bufs) { out.set(b, o); o += b.length; }
    return out;
  });
}

export async function isCached(baseUrl, name) {
  try { const c = await caches.open(CACHE); return !!(await c.match(new URL(name, baseUrl).href)); } catch { return false; }
}
