// Shared loader for the Mini-Omni2 WASM engine (used by brain.js and voice.js).
// Picks the threaded relaxed-SIMD build when the page is cross-origin isolated, then the threaded
// plain-SIMD build, then the single-thread build; streams weight parts into WASM memory with caching.
const BASE = new URL("./", self.location.href);
const CACHE = "sophia-omni-v1";

async function compile(file) {
  const url = new URL(file, BASE);
  try { return await WebAssembly.compileStreaming(fetch(url)); }
  catch { return WebAssembly.compile(await (await fetch(url)).arrayBuffer()); }
}

export async function startEngine(threads) {
  let mod = null, threaded = false, build = "omni_st.wasm";
  if (self.crossOriginIsolated && threads > 1) {
    for (const f of ["omni_mt.wasm", "omni_mtp.wasm"]) {
      try { mod = await compile(f); build = f; threaded = true; break; } catch {}
    }
  }
  if (!mod) mod = await compile(build);
  let memory, X;
  if (threaded) {
    try { memory = new WebAssembly.Memory({ initial: 1024, maximum: 65536, shared: true }); }
    catch { memory = new WebAssembly.Memory({ initial: 1024, maximum: 32768, shared: true }); }
    X = (await WebAssembly.instantiate(mod, { env: { memory } })).exports;
    for (let i = 0; i < threads - 1; i++) {
      const stack = X.thread_alloc(1 << 20) + (1 << 20);
      const tls = X.thread_alloc(Math.max(16, X.__tls_size.value));
      new Worker(new URL("helper.js", BASE)).postMessage({ mod, memory, stack, tls });
    }
    const t0 = performance.now();
    while (X.threads() < threads && performance.now() - t0 < 10000) await new Promise((r) => setTimeout(r, 10));
  } else {
    X = (await WebAssembly.instantiate(mod, {})).exports;
    memory = X.memory;
  }
  return { X, memory, build, threads: X.threads() };
}

async function cachedFetch(url) {
  let cache = null;
  try { cache = await caches.open(CACHE); const hit = await cache.match(url); if (hit) return { res: hit, cache: null }; } catch {}
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url.pathname} HTTP ${res.status}`);
  return { res, cache };
}

/** Stream one model's parts straight into WASM memory, then build it. kind: 0 LM, 1 Whisper, 2 CLIP, 3 SNAC. */
export async function loadModel(eng, manifest, name, kind, onBytes) {
  const m = manifest[name];
  const ptr = eng.X.file_ptr(m.size);
  let off = 0;
  const jobs = m.parts.map((p, i) => ({ url: new URL("weights/" + p.file, BASE), off: (off += p.size) - p.size, size: p.size }));
  let next = 0;
  const worker = async () => {
    while (next < jobs.length) {
      const j = jobs[next++];
      const { res, cache } = await cachedFetch(j.url);
      const keep = cache ? res.clone() : null;
      const reader = res.body.getReader();
      let o = j.off;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        new Uint8Array(eng.memory.buffer, ptr + o, value.length).set(value);
        o += value.length;
        onBytes(value.length);
      }
      if (o - j.off !== j.size) throw new Error(`${j.url.pathname}: got ${o - j.off} of ${j.size} bytes`);
      if (cache && keep) cache.put(j.url, keep).catch(() => {});
    }
  };
  await Promise.all([worker(), worker(), worker()]);
  const rc = eng.X.load(kind);
  if (rc !== 0) throw new Error(`load ${name} failed (${rc})`);
}

export async function manifest() { return (await fetch(new URL("weights/manifest.json", BASE))).json(); }

/** Zero-delay yield so queued messages (e.g. "stop") get handled between decode steps. */
const ch = new MessageChannel();
let wake = null;
ch.port1.onmessage = () => { const w = wake; wake = null; w && w(); };
export const yieldNow = () => new Promise((r) => { wake = r; ch.port2.postMessage(0); });
