// Eyes worker: Florence-2-base-ft (ONNX Runtime via Transformers.js) gives a short caption of the current camera
// frame when you stop talking, while the brain is still transcribing what you said.
const TJS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";
const MODEL = "onnx-community/Florence-2-base-ft";
let TASK = "<CAPTION>";   // or "<DETAILED_CAPTION>", from the settings panel

let model = null, processor = null, RawImage = null, prompts = null;

async function init({ threads, modelHost, libHost, task }) {
  if (task) TASK = task;
  const T = await import(libHost ? `${libHost}transformers.min.js` : TJS);   // libHost: test mirror only
  const { env, Florence2ForConditionalGeneration, AutoProcessor } = T;
  RawImage = T.RawImage;
  if (libHost) env.backends.onnx.wasm.wasmPaths = libHost;
  env.backends.onnx.wasm.numThreads = threads;
  env.allowLocalModels = false;
  if (modelHost) { env.remoteHost = modelHost; env.remotePathTemplate = "{model}/"; }
  const files = new Map(), marks = new Map();
  const progress_callback = (p) => {
    if (p.status === "done" && p.file) postMessage({ type: "log", text: `got ${p.file}` });
    if (p.status !== "progress" || !p.total) return;
    if (p.total > 20e6) {   // big model files: log every 25% so a stalled download shows up
      const q = Math.floor((p.loaded / p.total) * 4);
      if (q > (marks.get(p.file) ?? -1)) { marks.set(p.file, q); postMessage({ type: "log", text: `${p.file} ${q * 25}% of ${(p.total / 1048576).toFixed(0)} MB` }); }
    }
    files.set(p.file, [p.loaded, p.total]);
    let g = 0, t = 0; for (const [a, b] of files.values()) { g += a; t += b; }
    postMessage({ type: "progress", got: g, total: t });
  };
  postMessage({ type: "log", text: `starting (${threads} threads)` });
  [model, processor] = await Promise.all([
    Florence2ForConditionalGeneration.from_pretrained(MODEL, { dtype: "q8", device: "wasm", progress_callback }),
    AutoProcessor.from_pretrained(MODEL, { progress_callback }),
  ]);
  postMessage({ type: "log", text: "model + processor loaded" });
  prompts = processor.construct_prompts(TASK);
  postMessage({ type: "ready" });
}

async function see({ id, rgb, w, h }) {
  const t0 = performance.now();
  const image = new RawImage(rgb, w, h, 3);
  const inputs = await processor(image, prompts);
  const ids = await model.generate({ ...inputs, max_new_tokens: TASK === "<CAPTION>" ? 30 : 60, num_beams: 1, do_sample: false });
  const text = processor.batch_decode(ids, { skip_special_tokens: false })[0];
  const caption = String(processor.post_process_generation(text, TASK, image.size)[TASK] || "").trim();
  postMessage({ type: "seen", id, caption, ms: Math.round(performance.now() - t0) });
}

let queue = Promise.resolve();
onmessage = ({ data: d }) => {
  queue = queue.then(async () => {
    try {
      if (d.type === "init") await init(d);
      else if (d.type === "see") await see(d);
      else if (d.type === "config") { TASK = d.task; if (processor) prompts = processor.construct_prompts(TASK); }
    }
    catch (err) { postMessage({ type: "error", id: d.id, message: String(err && err.message || err) }); }
  });
};
