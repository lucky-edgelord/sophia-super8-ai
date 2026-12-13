// Brain worker: Moonshine Tiny hears the question (ONNX Runtime via Transformers.js), then LFM2-350M
// on llama.cpp (WebAssembly threads + SIMD) answers, with a caption of the current camera frame from the eyes worker.
import { MODELS, modelUrl, fetchBlob, startEngine } from "./llm/engine.js";

const ASR_ID = "onnx-community/moonshine-tiny-ONNX";
// Tunable from the page's settings panel (see "config" below).
const CFG = { system: "You are Sophia, a warm, witty woman talking out loud. Reply in one or two short sentences.",
              keep: 4, compact: false, maxReply: 120 };
// Only added when the camera is on; with it off, her prompt says nothing about seeing.
const seeing = (c) => `[Your camera shows: ${c}. Don't invent other details.]\n`;

// Transformers.js (for Moonshine) comes from jsDelivr, pinned; ONNX Runtime's WASM loads from there too.
const TJS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";
let asr = null, E = null, out = 0, stopFlag = false;
const captions = new Map();   // turn id -> { promise, resolve } for the caption of the frame taken when you stopped talking
const captionFor = (id) => { if (!captions.has(id)) { let resolve; const promise = new Promise((r) => (resolve = r)); captions.set(id, { promise, resolve }); } return captions.get(id); };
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
  prepare();
  post({ type: "ready", threads });
}

// LFM2 chat format (the engine adds the start-of-text token). The instructions are read into the KV cache once,
// so each question only costs its own words.
// She remembers the last CFG.keep exchanges: they are read in with the instructions, after each turn, while she is idle.
// With compaction on, exchanges that fall out of memory are folded into short notes at the top of her instructions.
const history = [];
let notes = "";
const prefix = () => `<|im_start|>system\n${CFG.system}${notes ? `\nEarlier in this conversation: ${notes}` : ""}<|im_end|>\n` +
  history.map((h) => `<|im_start|>user\n${h.u}<|im_end|>\n<|im_start|>assistant\n${h.a}<|im_end|>\n`).join("") + "<|im_start|>user\n";
function prepare() {
  const t = performance.now();
  E.M._brain_prepare(E.cstr(prefix()), 0);
  post({ type: "prepared", remembered: history.length, notes: !!notes, ms: Math.round(performance.now() - t) });
}

// Generate text for internal use (the compaction notes). Runs while she is idle.
function generate(pre, ask, max) {
  E.M._brain_prepare(E.cstr(pre), 0);
  if (E.M._brain_ask(E.cstr(ask)) < 0) return "";
  const dec = new TextDecoder(); let txt = "";
  for (let k = 0; k < max; k++) { const m = E.M._brain_next(out, 512); if (m < 0) break; txt += dec.decode(E.M.HEAPU8.slice(out, out + m), { stream: true }); }
  E.M._brain_stop();
  return txt.trim();
}

// Trim memory to CFG.keep exchanges, summarizing what falls out when compaction is on.
function compact() {
  while (history.length > CFG.keep) {
    const h = history.shift();
    if (!CFG.compact) continue;
    const t = performance.now();
    const next = generate("<|im_start|>system\nYou keep very short notes about a conversation between a user and Sophia. " +
      "Keep names, facts and what was talked about. Write at most two short sentences.<|im_end|>\n<|im_start|>user\n",
      `${notes ? `Notes so far: ${notes}\n` : ""}New exchange:\nUser: ${h.u}\nSophia: ${h.a}\nWrite the updated notes.<|im_end|>\n<|im_start|>assistant\n`, 70);
    if (next) notes = next.replace(/\s+/g, " ");
    post({ type: "compacted", notes, ms: Math.round(performance.now() - t) });
  }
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
  let c = "";
  if (useImage) {
    const t = performance.now();
    c = await Promise.race([captionFor(id).promise, new Promise((r) => setTimeout(() => r(""), 30000))]);
    post({ type: "looked", id, caption: c, waitMs: Math.round(performance.now() - t) });
  }
  captions.delete(id);
  if (stopFlag) { post({ type: "done", id }); return; }
  const look = !!c;
  const suffix = `${look ? seeing(c) : ""}${heard}<|im_end|>\n<|im_start|>assistant\n`;
  const n = E.M._brain_ask(E.cstr(suffix));
  const tPre = performance.now();
  let first = 0, k = 0, said = "";
  const dec = new TextDecoder();
  for (;;) {
    const m = E.M._brain_next(out, 512);
    if (m < 0) break;
    if (!first) first = performance.now();
    k++;
    const piece = dec.decode(E.M.HEAPU8.slice(out, out + m), { stream: true });
    said += piece;
    post({ type: "text", id, text: piece });
    await yieldNow();
    if (stopFlag) { E.M._brain_stop(); break; }
    // Reply length: past the limit, finish the current sentence (up to 25 more pieces), then stop.
    if (k >= CFG.maxReply && (/[.!?]["')\]]*\s*$/.test(said) || k >= CFG.maxReply + 25)) { E.M._brain_stop(); break; }
  }
  const t1 = performance.now();
  if (said.trim()) history.push({ u: heard, a: said.trim() });
  post({ type: "done", id, looked: look, promptTokens: n, heardMs: Math.round(tHeard - t0), prefillMs: Math.round(tPre - tHeard),
         firstTextMs: first ? Math.round(first - tHeard) : 0, totalMs: Math.round(t1 - t0), pieces: k, perSec: first ? +(k / ((t1 - first) / 1000)).toFixed(1) : 0 });
}

let queue = Promise.resolve();
self.onmessage = (e) => {
  const d = e.data;
  if (d.type === "stop") { stopFlag = true; for (const c of captions.values()) c.resolve(""); return; }
  if (d.type === "seen") { captionFor(d.id).resolve(d.caption || ""); return; }   // not queued: a turn may be waiting for it
  queue = queue.then(async () => {
    try {
      if (d.type === "init") { if (d.config) Object.assign(CFG, d.config); await init(d); }
      else if (d.type === "config") { Object.assign(CFG, d.config); compact(); prepare(); }
      else if (d.type === "forget") { history.length = 0; notes = ""; prepare(); }
      else if (d.type === "turn") {
        // LFM2 is a hybrid model with a running state, so the cache can't be rewound to the end of the instructions.
        // Re-read them after every turn instead, while she is idle, so the next question starts clean.
        try { await turn(d); } finally { try { compact(); } finally { prepare(); } }
      }
    } catch (err) { post({ type: "error", id: d.id, message: String(err && err.message || err) }); }
  });
};
