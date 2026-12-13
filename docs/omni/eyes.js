// Eyes worker: SmolVLM's vision tower (mmproj) on llama.cpp. Encodes camera frames in the background so the
// brain never waits on vision: it just drops the latest encoded view into the prompt.
import { MODELS, modelUrl, fetchBlob, startEngine } from "./llm/engine.js";

let E = null;
async function init({ threads, modelHost }) {
  const sizes = {};
  const prog = (k) => (g, t) => { sizes[k] = [g, t]; postMessage({ type: "progress", sizes }); };
  const [lm, mm] = await Promise.all([fetchBlob(modelUrl(MODELS.lm, modelHost), prog("lm")), fetchBlob(modelUrl(MODELS.mmproj, modelHost), prog("mmproj"))]);
  E = await startEngine({ "lm.gguf": lm, "mmproj.gguf": mm });
  if (E.M._brain_load(E.cstr("/m/lm.gguf"), E.cstr("/m/mmproj.gguf"), 0, threads, 1) !== 0) throw new Error("eyes: load failed");
  postMessage({ type: "ready" });
}

function see({ seq, rgb, w, h, nEmbd }) {
  const t0 = performance.now();
  const p = E.M._malloc(rgb.length);
  E.M.HEAPU8.set(rgb, p);
  const n = E.M._brain_see(p, w, h, nEmbd);
  E.M._free(p);
  if (n <= 0) { postMessage({ type: "error", message: "eyes: encode failed" }); return; }
  const embd = new Float32Array(E.M.HEAPF32.buffer, E.M._brain_embd_ptr(), n).slice();
  postMessage({ type: "seen", seq, embd, w, h, ms: Math.round(performance.now() - t0) }, [embd.buffer]);
}

let queue = Promise.resolve();
onmessage = ({ data: d }) => {
  queue = queue.then(async () => {
    try { if (d.type === "init") await init(d); else if (d.type === "see") see(d); }
    catch (err) { postMessage({ type: "error", message: String(err && err.message || err) }); }
  });
};
