// Voice worker: Sophia's Pocket TTS (Rust, WebAssembly, weights embedded). Speaks queued sentences and
// streams 24 kHz audio back in ~320 ms pieces as it goes.
const relaxed = (() => {
  // (module (func (result v128) v128.const 0 v128.const 0 v128.const 0 f32x4.relaxed_madd))
  const z = new Array(16).fill(0), c = [0xfd, 0x0c, ...z], body = [0x00, ...c, ...c, ...c, 0xfd, 0x85, 0x02, 0x0b];
  try { return WebAssembly.validate(new Uint8Array([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0, 1, 5, 1, 0x60, 0, 1, 0x7b, 3, 2, 1, 0, 0x0a, body.length + 2, 1, body.length, ...body])); }
  catch { return false; }
})();
let X = null, current = 0;
const enc = new TextEncoder();
const queue = [];
let busy = false;

async function init() {
  const url = new URL(relaxed ? "sophia_tts_rs.wasm" : "sophia_tts.wasm", self.location.href);
  let mod;
  try { mod = await WebAssembly.compileStreaming(fetch(url)); } catch { mod = await WebAssembly.compile(await (await fetch(url)).arrayBuffer()); }
  X = (await WebAssembly.instantiate(mod, {})).exports;
  X.tts_init();
  X.tts_seed((Math.random() * 2 ** 32) >>> 0, (Math.random() * 2 ** 32) >>> 0);
  postMessage({ type: "ready", relaxed });
}

const yieldNow = () => new Promise((r) => setTimeout(r, 0));
async function speak({ id, text }) {
  const bytes = enc.encode(text).subarray(0, 4000);
  new Uint8Array(X.memory.buffer, X.tts_text_ptr(), bytes.length).set(bytes);
  if (X.tts_begin(bytes.length) <= 0) return;
  let parts = [], len = 0;
  const flush = () => {
    if (!len) return;
    const pcm = new Float32Array(len); let o = 0; for (const p of parts) { pcm.set(p, o); o += p.length; }
    parts = []; len = 0;
    postMessage({ type: "pcm", id, pcm }, [pcm.buffer]);
  };
  for (;;) {
    const more = X.tts_step();
    const n = X.tts_audio_len();
    if (n) { parts.push(new Float32Array(X.memory.buffer, X.tts_audio_ptr(), n).slice()); len += n; }
    if (len >= 7680) { flush(); await yieldNow(); if (id < current) return; }   // 4 frames = 320 ms
    if (more <= 0) break;
  }
  flush();
}

async function pump() {
  if (busy) return;
  busy = true;
  while (queue.length) {
    const job = queue.shift();
    if (job.id < current) continue;
    try { if (job.type === "say") await speak(job); else if (job.type === "end") postMessage({ type: "end", id: job.id }); }
    catch (err) { postMessage({ type: "error", message: String(err && err.message || err) }); }
  }
  busy = false;
}

onmessage = async (e) => {
  const d = e.data;
  if (d.type === "init") { try { await init(); } catch (err) { postMessage({ type: "error", message: String(err.message || err) }); } return; }
  if (d.type === "cancel") { current = Math.max(current, d.id + 1); queue.length = 0; return; }
  if (d.id > current) current = d.id;
  queue.push(d);
  pump();
};
