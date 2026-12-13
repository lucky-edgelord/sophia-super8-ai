// Eyes worker: Florence-2-base-ft (ONNX Runtime via Transformers.js) captions camera frames in the background,
// so the brain never waits on vision: it just reads the latest caption as part of its instructions.
const TJS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";
const MODEL = "onnx-community/Florence-2-base-ft";
const TASK = "<DETAILED_CAPTION>";

let model = null, processor = null, RawImage = null, prompts = null;

async function init({ threads, modelHost, libHost }) {
  const T = await import(libHost ? `${libHost}transformers.min.js` : TJS);   // libHost: test mirror only
  const { env, Florence2ForConditionalGeneration, AutoProcessor } = T;
  RawImage = T.RawImage;
  if (libHost) env.backends.onnx.wasm.wasmPaths = libHost;
  env.backends.onnx.wasm.numThreads = threads;
  env.allowLocalModels = false;
  if (modelHost) { env.remoteHost = modelHost; env.remotePathTemplate = "{model}/"; }
  const files = new Map();
  const progress_callback = (p) => {
    if (p.status !== "progress" || !p.total) return;
    files.set(p.file, [p.loaded, p.total]);
    let g = 0, t = 0; for (const [a, b] of files.values()) { g += a; t += b; }
    postMessage({ type: "progress", got: g, total: t });
  };
  [model, processor] = await Promise.all([
    Florence2ForConditionalGeneration.from_pretrained(MODEL, { dtype: "q8", device: "wasm", progress_callback }),
    AutoProcessor.from_pretrained(MODEL, { progress_callback }),
  ]);
  prompts = processor.construct_prompts(TASK);
  postMessage({ type: "ready" });
}

async function see({ seq, rgb, w, h }) {
  const t0 = performance.now();
  const image = new RawImage(rgb, w, h, 3);
  const inputs = await processor(image, prompts);
  const ids = await model.generate({ ...inputs, max_new_tokens: 60, num_beams: 1, do_sample: false });
  const text = processor.batch_decode(ids, { skip_special_tokens: false })[0];
  const caption = String(processor.post_process_generation(text, TASK, image.size)[TASK] || "").trim();
  postMessage({ type: "seen", seq, caption, ms: Math.round(performance.now() - t0) });
}

let queue = Promise.resolve();
onmessage = ({ data: d }) => {
  queue = queue.then(async () => {
    try { if (d.type === "init") await init(d); else if (d.type === "see") await see(d); }
    catch (err) { postMessage({ type: "error", message: String(err && err.message || err) }); }
  });
};
