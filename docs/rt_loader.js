/* Loads sophia_rt, Sophia's single runtime file: Rust TTS + lip sync, plus the llm.asm engine and the
 * chat model carried as custom sections. Picks the relaxed-SIMD build (fused multiply-add, ~1.5x
 * faster) when the browser can validate a relaxed-SIMD instruction, otherwise the SIMD128 build.
 * Only one file is downloaded. Usable from the page and from workers. */
(() => {
  // (module (func (result v128) v128.const 0 v128.const 0 v128.const 0 f32x4.relaxed_madd))
  const zeros = new Array(16).fill(0);
  const v128const = [0xfd, 0x0c, ...zeros];
  const body = [0x00, ...v128const, ...v128const, ...v128const, 0xfd, 0x85, 0x02, 0x0b];
  const probe = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,                 // type: () -> v128
    0x03, 0x02, 0x01, 0x00,                                   // func 0 : type 0
    0x0a, body.length + 2, 0x01, body.length, ...body,        // code
  ]);
  let relaxed = false;
  try { relaxed = WebAssembly.validate(probe); } catch { relaxed = false; }
  self.SOPHIA_RT_RELAXED = relaxed;

  const fileName = () => (relaxed ? "sophia_rt_rs.wasm" : "sophia_rt.wasm");

  /** Download + compile the runtime once (main thread), reporting progress as a 0..1 fraction.
   *  The compiled WebAssembly.Module is then posted to every worker. */
  self.fetchSophiaRuntime = async (base = "./", onProgress) => {
    const url = new URL(fileName(), new URL(base, self.location.href)).href;
    const r = await fetch(url);
    if (!r.ok) throw new Error(`runtime fetch failed: HTTP ${r.status}`);
    // Content-Length is only an estimate for progress: servers such as GitHub Pages send the file
    // compressed, so the stream delivers more bytes than the header says.
    const total = Number(r.headers.get("content-length")) || 0;
    if (!r.body || !onProgress) return WebAssembly.compile(await r.arrayBuffer());
    const chunks = [];
    const reader = r.body.getReader();
    let at = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      at += value.length;
      if (total) onProgress(Math.min(0.99, at / Math.max(total, 40e6))); // ~40 MB uncompressed
    }
    const buf = new Uint8Array(at);
    let off = 0;
    for (const c of chunks) { buf.set(c, off); off += c.length; }
    return WebAssembly.compile(buf);
  };

  /** Instantiate the runtime from a compiled module (as posted by the page), or fetch it. */
  self.loadSophiaRuntime = async (moduleOrBase = "./") => {
    const module = moduleOrBase instanceof WebAssembly.Module ? moduleOrBase : await self.fetchSophiaRuntime(moduleOrBase);
    return (await WebAssembly.instantiate(module, {})).exports;
  };
})();
