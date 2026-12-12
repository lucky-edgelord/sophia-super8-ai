// Brain worker: Whisper (ears) + CLIP (eyes) + Mini-Omni2 Qwen2-0.5B, streaming SNAC codes to the voice worker.
import { startEngine, loadModel, manifest, yieldNow } from "./runtime.js";

let eng = null, voice = null, turnId = 0, stopRequested = false, busy = false;
const post = (m, t) => self.postMessage(m, t || []);

async function init({ threads }) {
  eng = await startEngine(threads);
  const man = await manifest();
  const total = man.lm.size + man.whisper.size + man.clip.size;
  let got = 0, last = 0;
  const onBytes = (n) => { got += n; const now = performance.now(); if (now - last > 150) { last = now; post({ type: "progress", got, total }); } };
  await loadModel(eng, man, "whisper", 1, onBytes);
  await loadModel(eng, man, "clip", 2, onBytes);
  await loadModel(eng, man, "lm", 0, onBytes);
  post({ type: "ready", build: eng.build, threads: eng.threads });
}

function setImage(img) {
  new Float32Array(eng.memory.buffer, eng.X.image_ptr(), img.length).set(img);
  eng.X.set_image();
}

function sendCodes(id, f0, f1) {
  const n = f1 - f0;
  const codes = new Uint32Array(eng.memory.buffer, eng.X.codes(f0, f1), 7 * n).slice();
  voice.postMessage({ type: "codes", id, n, codes }, [codes.buffer]);
}

async function turn({ id, pcm, image }) {
  busy = true;
  stopRequested = false;
  try {
    const t0 = performance.now();
    if (image) setImage(image); else if (image === null) eng.X.clear_image();
    new Float32Array(eng.memory.buffer, eng.X.pcm_ptr(pcm.length), pcm.length).set(pcm);
    eng.X.begin(pcm.length);
    post({ type: "thinking-done", id, ms: Math.round(performance.now() - t0) });
    let sent = 0, steps = 0;
    const ts = performance.now();
    for (;;) {
      const more = eng.X.step();
      steps++;
      const ready = eng.X.frames_ready();
      while (ready - sent >= 4) { sendCodes(id, sent, sent + 4); sent += 4; }
      if (!more) break;
      await yieldNow();
      if (stopRequested || id !== turnId) { eng.X.stop(); return; }
    }
    const ready = eng.X.frames_ready();
    if (ready > sent) sendCodes(id, sent, ready);
    voice.postMessage({ type: "end", id });
    post({ type: "answered", id, steps, sps: +(steps / ((performance.now() - ts) / 1000)).toFixed(1) });
  } finally { busy = false; }
}

let queue = Promise.resolve();
self.onmessage = (e) => {
  const d = e.data;
  if (d.type === "voice-port") { voice = d.port; return; }
  if (d.type === "stop") { stopRequested = true; turnId = d.id; return; }
  if (d.type === "turn") turnId = d.id;
  queue = queue.then(async () => {
    try {
      if (d.type === "init") await init(d);
      else if (d.type === "image") setImage(d.image);
      else if (d.type === "turn" && d.id === turnId) await turn(d);
    } catch (err) { post({ type: "error", message: String(err && err.message || err) }); }
  });
};
