/* Off-main-thread TTS worker: Pocket TTS 2M (Vera voice) on sophia_rt.wasm, Sophia's single Rust
 * runtime. Tokenizer, text embedding, flow LM, flow head and the Mimi decoder are all inside the
 * .wasm (weights embedded), so there is no ONNX Runtime and nothing else to fetch.
 *
 * Messages (unchanged from the ONNX worker):
 *   { type: "load", wasmUrl? }      -> { ok }
 *   { type: "synthesize", text }    -> { ok, pcm24k: Float32Array, sampleRate, steps, ms }
 */

let rt = null;
const enc = new TextEncoder();
const TEXT_CAP = 4096;

async function loadRuntime(url) {
  let instance;
  try {
    ({ instance } = await WebAssembly.instantiateStreaming(fetch(url), {}));
  } catch {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`runtime fetch failed: HTTP ${r.status}`);
    ({ instance } = await WebAssembly.instantiate(await r.arrayBuffer(), {}));
  }
  rt = instance.exports;
  if (rt.tts_init() !== 0) throw new Error("tts_init failed");
  rt.tts_seed((Math.random() * 2 ** 32) >>> 0, (Math.random() * 2 ** 32) >>> 0);
}

function synthesize(text) {
  const t0 = performance.now();
  const bytes = enc.encode(text).subarray(0, TEXT_CAP);
  new Uint8Array(rt.memory.buffer, rt.tts_text_ptr(), bytes.length).set(bytes);
  if (rt.tts_begin(bytes.length) <= 0) throw new Error("No speakable tokens");

  // One 80 ms frame (1920 samples) per step; copy each out before the next step reuses the buffer.
  const chunks = [];
  let total = 0;
  for (;;) {
    const more = rt.tts_step();
    const n = rt.tts_audio_len();
    if (n) {
      chunks.push(new Float32Array(rt.memory.buffer, rt.tts_audio_ptr(), n).slice());
      total += n;
    }
    if (more <= 0) break;
  }
  const pcm24k = new Float32Array(total);
  let off = 0;
  for (const c of chunks) { pcm24k.set(c, off); off += c.length; }
  return { pcm24k, sampleRate: rt.tts_sample_rate(), steps: chunks.length, ms: Math.round(performance.now() - t0) };
}

self.onmessage = async ({ data }) => {
  const { id, type } = data;
  try {
    if (type === "load") {
      await loadRuntime(data.wasmUrl || "./sophia_rt.wasm");
      self.postMessage({ id, ok: true });
    } else if (type === "synthesize") {
      const res = synthesize(data.text);
      self.postMessage({ id, ok: true, ...res }, [res.pcm24k.buffer]);
    }
  } catch (e) {
    self.postMessage({ id, ok: false, error: e && e.message ? e.message : String(e) });
  }
};
