/* Lip-sync worker: SophiaTinyNet + Wav2Lip mel spectrogram on sophia_rt.wasm (its own instance,
 * so mouth frames never wait behind speech synthesis and the main thread stays free for video).
 *
 * Messages:
 *   { type: "load", module? }            -> { ok, relaxed }   module: compiled sophia_rt WebAssembly.Module
 *   { type: "audio", pcm, fps }          -> { ok, frames, ms }   pcm: Float32Array @ 24 kHz (one sentence)
 *   { type: "frame", idx, rgba }         -> { ok, rgba, ms }     rgba: 96x96 face crop in, mouth (with alpha) out
 */
importScripts("./rt_loader.js");

let rt = null;
const FACE_BYTES = 96 * 96 * 4;

self.onmessage = async ({ data }) => {
  const { id, type } = data;
  try {
    if (type === "load") {
      rt = await self.loadSophiaRuntime(data.module || "./");
      rt.lip_init();
      self.postMessage({ id, ok: true, relaxed: self.SOPHIA_RT_RELAXED });
    } else if (type === "audio") {
      const t0 = performance.now();
      const pcm = data.pcm;
      const p = rt.lip_pcm_ptr(pcm.length); // may grow memory: take the pointer before making views
      new Float32Array(rt.memory.buffer, p, pcm.length).set(pcm);
      const frames = rt.lip_set_audio(pcm.length, data.fps || 24);
      self.postMessage({ id, ok: true, frames, ms: performance.now() - t0 });
    } else if (type === "frame") {
      const t0 = performance.now();
      const fp = rt.lip_face_ptr();
      new Uint8Array(rt.memory.buffer, fp, FACE_BYTES).set(data.rgba);
      rt.lip_run(data.idx);
      const out = new Uint8Array(rt.memory.buffer, rt.lip_out_ptr(), FACE_BYTES).slice();
      self.postMessage({ id, ok: true, rgba: out, ms: performance.now() - t0 }, [out.buffer]);
    }
  } catch (e) {
    self.postMessage({ id, ok: false, error: e && e.message ? e.message : String(e) });
  }
};
