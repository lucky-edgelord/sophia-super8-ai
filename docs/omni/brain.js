// Brain worker: Moonshine Tiny hears the question (ONNX Runtime via Transformers.js), then Qwen3-0.6B
// on llama.cpp (WebAssembly threads + SIMD) answers, using the latest caption from the eyes worker.
import { MODELS, modelUrl, fetchBlob, startEngine } from "./llm/engine.js";

const ASR_ID = "onnx-community/moonshine-tiny-ONNX";
const SYSTEM = "You are Sophia, a warm, witty woman being filmed on vintage Super 8 film, talking out loud with the person in front of you. " +
  "Answer in one or two short, natural spoken sentences. Never use lists or emoji.";
const sees = (c) => c ? ` Through your camera you can see the person you are talking to. What you see right now: ${c}` : "";

// Transformers.js (for Moonshine) comes from jsDelivr, pinned; ONNX Runtime's WASM loads from there too.
const TJS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";
let asr = null, E = null, out = 0, stopFlag = false;
let caption = "", prepared = null;   // the caption whose instructions are in the KV cache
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
  const lm = await fetchBlob(modelUrl(MODELS.lm, modelHost), prog("lm"));
  E = await startEngine({ "lm.gguf": lm });
  if (E.M._brain_load(E.cstr("/m/lm.gguf"), E.cstr(""), 2048, threads, 0) !== 0) throw new Error("brain: load failed");
  out = E.M._malloc(512);
  asr = await asrP;
  prepare("");
  post({ type: "ready", threads });
}

// Qwen3 chat format; the empty think block turns its reasoning mode off.
const prefix = (c) => `<|im_start|>system\n${SYSTEM}${sees(c)}<|im_end|>\n<|im_start|>user\n`;

// Read the instructions (with the latest caption) into the KV cache ahead of time, so a question only costs its own words.
function prepare(c) {
  const t = performance.now();
  E.M._brain_prepare(E.cstr(prefix(c)), 0);
  prepared = c;
  post({ type: "prepared", caption: c, ms: Math.round(performance.now() - t) });
}

function setSeen({ caption: c }) {
  caption = c || "";
  prepare(caption);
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
  const c = useImage ? caption : "";
  if (prepared !== c) prepare(c);
  const look = !!c;
  const suffix = `${heard}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`;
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
