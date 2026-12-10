// Standalone Supra 2.5 65M WASM worker for Sophia Solo (Web + WebXDC).
// Implements strict 2-exchange sliding window with NO summarization.
importScripts('pretok.js', 'chatfmt.js');

const family = 'qwen3';
const T = { IM_END: SPECIALS_BY_FAMILY.qwen3['<|im_end|>'], NL: 198 };
NO_THINK = '<think>\n\n</think>\n\n';

let w = null, mem = null, tbuf = 0, obuf = 0, stopFlag = false, threads = 1, simd = 'simd128';
const helpers = [];
const TXT_MAX = 16384;
const post = (type, d = {}) => postMessage({ type, ...d });

const mc = new MessageChannel();
let tickRes = null;
mc.port1.onmessage = () => { const r = tickRes; tickRes = null; r && r(); };
const tick = () => new Promise(r => { tickRes = r; mc.port2.postMessage(0); });

async function compileUrl(u) {
  try { return await WebAssembly.compileStreaming(fetch(u)); }
  catch {
    const r = await fetch(u);
    if (!r.ok) throw Error('missing ' + u);
    return WebAssembly.compile(await r.arrayBuffer());
  }
}
async function compileBest(base) {
  try { const m = await compileUrl(base + '_rs.wasm'); simd = 'relaxed-simd'; return m; }
  catch { simd = 'simd128'; return compileUrl(base + '.wasm'); }
}
function sharedMemory(bytes) {
  const need = Math.ceil((bytes + (640 << 20)) / 65536);
  let err;
  for (const max of [65535, 49152, 32768, need]) {
    if (max < need) continue;
    try { return new WebAssembly.Memory({ initial: 64, maximum: max, shared: true }); } catch (e) { err = e; }
  }
  throw err;
}

async function instantiate(wantThreads, bytes) {
  if (wantThreads > 1 && self.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined') {
    try {
      mem = sharedMemory(bytes);
      const module = await compileBest('inference_mt');
      w = (await WebAssembly.instantiate(module, { env: { memory: mem } })).exports;
      const STACK = 1 << 18;
      await Promise.all(Array.from({ length: wantThreads - 1 }, () => new Promise((res, rej) => {
        const sp = w.alloc(STACK) + STACK;
        const t = new Worker('thread.js');
        helpers.push(t);
        t.onmessage = res;
        t.onerror = e => rej(Error('thread failed: ' + e.message));
        t.postMessage({ module, memory: mem, sp });
      })));
      w.set_threads(wantThreads);
      threads = wantThreads;
      return;
    } catch {}
  }
  w = (await WebAssembly.instantiate(await compileBest('inference'), {})).exports;
  mem = w.memory;
  threads = 1;
}

async function load(ctx, wantThreads, url, bytes) {
  const t0 = performance.now();
  await instantiate(wantThreads, bytes);
  const mp = w.alloc(bytes);
  if (!mp) throw Error('out of WASM memory');

  const resp = await fetch(url);
  if (!resp.ok) throw Error(`model fetch failed: HTTP ${resp.status}`);
  const reader = resp.body.getReader();
  let at = 0, last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    new Uint8Array(mem.buffer, mp + at, value.length).set(value);
    at += value.length;
    if (at - last > 4e6) {
      last = at;
      post('progress', { loaded: at, total: bytes });
    }
  }
  if (at !== bytes) throw Error(`model truncated (${at} / ${bytes})`);
  const rc = w.init(mp, ctx);
  if (rc !== 0) throw Error('init failed rc=' + rc);
  tbuf = w.alloc(TXT_MAX);
  obuf = w.alloc(TXT_MAX * 4);
  w.seed((Math.random() * 2 ** 32) >>> 0);
  post('ready', { ms: Math.round(performance.now() - t0), threads, simd, ctx });
}

function encode(text) {
  const out = [];
  for (const piece of pretokenize(text.slice(0, TXT_MAX), family)) {
    const b = new TextEncoder().encode(piece).subarray(0, TXT_MAX);
    new Uint8Array(mem.buffer, tbuf, b.length).set(b);
    const n = w.encode(tbuf, b.length, obuf, TXT_MAX);
    for (const t of new Uint32Array(mem.buffer, obuf, n)) out.push(t);
  }
  return out;
}

async function prefillIds(ids) {
  const n = ids.length - 1;
  const CHUNK = 32;
  for (let i = 0; i < n; i += CHUNK) {
    const len = Math.min(CHUNK, n - i);
    new Uint32Array(mem.buffer, obuf, len).set(ids.slice(i, i + len));
    if (w.prefill(obuf, len) !== 0) throw Error('context full');
    await tick();
  }
  if (ids.length && w.step(ids[n], 1) !== 0) throw Error('context full');
}

async function chatWindow({ system, history, message, temp = 0.7, maxTokens = 96 }) {
  stopFlag = false;
  w.reset(); // Fresh KV for exact 2-exchange window (no summarization)

  // Build strictly alternating [trusted, untrusted, trusted, ...] parts for encodeParts()
  const turns = [];
  if (system) turns.push({ role: 'system', content: String(system) });
  for (const m of (history || []).slice(-4)) {
    turns.push({ role: m.role === 'assistant' ? 'assistant' : 'user', content: String(m.content || '') });
  }
  turns.push({ role: 'user', content: String(message || '') });

  const parts = [];
  for (let i = 0; i < turns.length; i++) {
    const prefix = (i === 0 ? '' : '<|im_end|>\n') + `<|im_start|>${turns[i].role}\n`;
    parts.push(prefix, turns[i].content);
  }
  parts.push('<|im_end|>\n<|im_start|>assistant\n' + NO_THINK);

  const ids = encodeParts(parts, encode, family);
  const t0 = performance.now();
  await prefillIds(ids);

  const dec = new TextDecoder('utf-8');
  let text = '';
  let genTokens = 0;
  for (;;) {
    const tok = temp > 0 ? w.sample(temp, 0.8, 20) : w.sample(0, 1, 1);
    if (w.is_eos(tok) || tok === T.IM_END || tok === 0) break;
    const piece = dec.decode(new Uint8Array(mem.buffer, w.tok_ptr(tok), w.tok_len(tok)).slice(), { stream: true });
    text += piece;
    if (text.includes('<|im_end|>') || text.includes('<|im_start|>') || text.includes('<|endoftext|>')) {
      text = text.split('<|')[0];
      break;
    }
    genTokens++;
    post('token', { text: piece });
    await tick();
    if (stopFlag || genTokens >= maxTokens || w.get_pos() + 3 >= w.get_ctx()) break;
    if (w.step(tok, 1) !== 0) break;
  }
  const ms = Math.round(performance.now() - t0);
  post('done', { text, genTokens, ms });
}

let queue = Promise.resolve();
onmessage = ({ data }) => {
  if (data.type === 'stop') { stopFlag = true; return; }
  queue = queue.then(async () => {
    try {
      if (data.type === 'load') await load(data.ctx || 512, data.threads || 1, data.url, data.bytes);
      else if (data.type === 'chatWindow') await chatWindow(data);
    } catch (e) {
      post('error', { text: String(e && e.message || e) });
    }
  });
};
