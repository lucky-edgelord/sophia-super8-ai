// Brain worker: Moonshine Tiny hears the question (ONNX Runtime via Transformers.js), then SmolVLM-500M
// on llama.cpp (WebAssembly threads + SIMD) answers, using the latest view from the eyes worker.
import { MODELS, modelUrl, fetchBlob, startEngine } from "./llm/engine.js";

const ASR_ID = "onnx-community/moonshine-tiny-ONNX";
const SYSTEM = "You are Sophia, a warm, witty woman being filmed on vintage Super 8 film, talking out loud with the person in front of you. " +
  "Answer in one or two short, natural spoken sentences. Never use lists. " +
  "If there is an image, it is what you see right now through your camera.";

// Transformers.js (for Moonshine) comes from jsDelivr, pinned; ONNX Runtime's WASM loads from there too.
const TJS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";
let asr = null, E = null, out = 0, hasSeen = false, stopFlag = false;
let seenVersion = 0, prepared = null;   // what is in the KV cache: { look, version }
const post = (m) => self.postMessage(m);

async function init({ threads, modelHost, libHost }) {
  const { env, pipeline } = await import(libHost ? `${libHost}transformers.min.js` : TJS);   // libHost: test mirror only
  if (libHost) env.backends.onnx.wasm.wasmPaths = libHost;
  env.backends.onnx.wasm.numThreads = 1;
  env.allowLocalModels = false;
  if (modelHost) { env.remoteHost = modelHost; env.remotePathTemplate = "{model}/"; }
  const sizes = {};
  const report = () => { let g = 0, t = 0; for (const [a, b] of Object.values(sizes)) { g += a; t += b; } post({ type: "progress", got: g, total: t }); };
  const prog = (k) => (g, t) => { sizes[k] = [g, t]; report(); };
  const asrFiles = new Map();
  const asrP = pipeline("automatic-speech-recognition", ASR_ID, { dtype: "q8", device: "wasm", progress_callback: (p) => {
    if (p.status === "progress" && p.total) { asrFiles.set(p.file, [p.loaded, p.total]); let g = 0, t = 0; for (const [a, b] of asrFiles.values()) { g += a; t += b; } sizes.asr = [g, t]; report(); }
  } });
  const [lm, mm] = await Promise.all([fetchBlob(modelUrl(MODELS.lm, modelHost), prog("lm")), fetchBlob(modelUrl(MODELS.mmproj, modelHost), prog("mmproj"))]);
  E = await startEngine({ "lm.gguf": lm, "mmproj.gguf": mm });
  if (E.M._brain_load(E.cstr("/m/lm.gguf"), E.cstr("/m/mmproj.gguf"), 2048, threads, 0) !== 0) throw new Error("brain: load failed");
  out = E.M._malloc(512);
  asr = await asrP;
  prepare(false);
  post({ type: "ready", threads, nEmbd: E.M._brain_n_embd() });
}

const PREFIX = `<|im_start|>System: ${SYSTEM}<end_of_utterance>\nUser:`;

// Read the system prompt (and the latest view) into the KV cache ahead of time, so a question only costs its own words.
function prepare(look) {
  const t = performance.now();
  E.M._brain_prepare(E.cstr(PREFIX), look ? 1 : 0);
  prepared = { look, version: seenVersion };
  post({ type: "prepared", look, ms: Math.round(performance.now() - t) });
}

function setSeen({ embd, w, h }) {
  const p = E.M._malloc(embd.length * 4);
  E.M.HEAPF32.set(embd, p >> 2);
  hasSeen = E.M._brain_set_seen(p, embd.length, w, h) === 0;
  E.M._free(p);
  if (hasSeen) { seenVersion++; prepare(true); }
}

const ch = new MessageChannel(); let wake = null;
ch.port1.onmessage = () => { const w = wake; wake = null; w && w(); };
const yieldNow = () => new Promise((r) => { wake = r; ch.port2.postMessage(0); });

async function turn({ id, pcm, useImage }) {
  stopFlag = false;
  const t0 = performance.now();
  const heard = ((await asr(pcm)).text || "").trim();
  const tHeard = performance.now();
  post({ type: "heard", id, text: heard, ms: Math.round(tHeard - t0) });
  if (!heard || stopFlag) { post({ type: "done", id }); return; }
  const look = useImage && hasSeen;
  if (!prepared || prepared.look !== look || (look && prepared.version !== seenVersion)) prepare(look);
  const suffix = `${look ? "" : " "}${heard}<end_of_utterance>\nAssistant:`;
  const n = E.M._brain_ask(E.cstr(suffix));
  const tPre = performance.now();
  let first = 0, k = 0;
  const dec = new TextDecoder();
  for (;;) {
    const m = E.M._brain_next(out, 512);
    if (m < 0) break;
    if (!first) first = performance.now();
    k++;
    post({ type: "text", id, text: dec.decode(E.M.HEAPU8.slice(out, out + m), { stream: true }) });
    await yieldNow();
    if (stopFlag) { E.M._brain_stop(); break; }
  }
  const t1 = performance.now();
  post({ type: "done", id, looked: look, promptTokens: n, heardMs: Math.round(tHeard - t0), prefillMs: Math.round(tPre - tHeard),
         firstTextMs: first ? Math.round(first - tHeard) : 0, totalMs: Math.round(t1 - t0), pieces: k, perSec: first ? +(k / ((t1 - first) / 1000)).toFixed(1) : 0 });
}

let queue = Promise.resolve();
self.onmessage = (e) => {
  const d = e.data;
  if (d.type === "stop") { stopFlag = true; return; }
  queue = queue.then(async () => {
    try {
      if (d.type === "init") await init(d);
      else if (d.type === "seen") setSeen(d);
      else if (d.type === "turn") await turn(d);
    } catch (err) { post({ type: "error", id: d.id, message: String(err && err.message || err) }); }
  });
};
