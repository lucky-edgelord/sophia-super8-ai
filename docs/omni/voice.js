// Voice worker: SNAC 24 kHz decoder. Turns streamed codes (4 frames = 341 ms) into audio for the page.
import { startEngine, loadModel, manifest } from "./runtime.js";

let eng = null, current = 0;
const post = (m, t) => self.postMessage(m, t || []);

function decode({ id, n, codes }) {
  if (id < current) return;
  current = id;
  new Uint32Array(eng.memory.buffer, eng.X.codes_in_ptr(n), 7 * n).set(codes);
  const t0 = performance.now();
  const len = eng.X.snac_decode(n);
  const pcm = new Float32Array(eng.memory.buffer, eng.X.audio_ptr(), len).slice();
  post({ type: "pcm", id, pcm, ms: performance.now() - t0 }, [pcm.buffer]);
}

let queue = Promise.resolve();
const handle = (d) => {
  if (d.type === "cancel") { current = Math.max(current, d.id + 1); return; }
  queue = queue.then(async () => {
    try {
      if (d.type === "init") {
        eng = await startEngine(d.threads);
        const man = await manifest();
        await loadModel(eng, man, "snac", 3, () => {});
        post({ type: "ready", build: eng.build, threads: eng.threads });
      } else if (d.type === "codes") decode(d);
      else if (d.type === "end") { if (d.id >= current) post({ type: "end", id: d.id }); }
    } catch (err) { post({ type: "error", message: String(err && err.message || err) }); }
  });
};
self.onmessage = (e) => {
  if (e.data.type === "brain-port") { e.data.port.onmessage = (m) => handle(m.data); return; }
  handle(e.data);
};
