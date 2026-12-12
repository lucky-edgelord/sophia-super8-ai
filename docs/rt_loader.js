/* Loads sophia_rt (Sophia's Rust/WASM runtime) inside a worker.
 * Picks the relaxed-SIMD build (fused multiply-add, ~1.5x faster) when the browser can validate
 * a relaxed-SIMD instruction, otherwise the plain SIMD128 build. Only one file is downloaded. */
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

  self.loadSophiaRuntime = async (base = "./") => {
    const url = new URL(relaxed ? "sophia_rt_rs.wasm" : "sophia_rt.wasm", new URL(base, self.location.href)).href;
    let instance;
    try {
      ({ instance } = await WebAssembly.instantiateStreaming(fetch(url), {}));
    } catch {
      const r = await fetch(url);
      if (!r.ok) throw new Error(`runtime fetch failed: HTTP ${r.status}`);
      ({ instance } = await WebAssembly.instantiate(await r.arrayBuffer(), {}));
    }
    return instance.exports;
  };
})();
