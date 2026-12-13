// Lip-sync worker: SophiaTinyNet (same model as the main page) on ONNX Runtime WASM, fed by an
// incremental mel spectrogram, so the page's main thread only crops and composites.
importScripts("../ort/ort.wasm.min.js");
ort.env.wasm.wasmPaths = new URL("../ort/", self.location.href).href;
ort.env.wasm.numThreads = 1;

// ---- mel internals copied verbatim from ../mel.js (Wav2Lip hparams) ----
const SAMPLE_RATE = 16000;
const N_FFT = 800, HOP = 200, N_MELS = 80, FMIN = 55, FMAX = 7600;
const N_BINS = N_FFT / 2 + 1;
const MEL_STEP = 16;

function hzToMel(f) {
  const fsp = 200 / 3, minLogHz = 1000, minLogMel = minLogHz / fsp, logstep = Math.log(6.4) / 27;
  return f >= minLogHz ? minLogMel + Math.log(f / minLogHz) / logstep : f / fsp;
}
function melToHz(m) {
  const fsp = 200 / 3, minLogHz = 1000, minLogMel = minLogHz / fsp, logstep = Math.log(6.4) / 27;
  return m >= minLogMel ? minLogHz * Math.exp(logstep * (m - minLogMel)) : fsp * m;
}

function melFilterbank() {
  const fft = Float64Array.from({ length: N_BINS }, (_, k) => (k * SAMPLE_RATE) / N_FFT);
  const mMin = hzToMel(FMIN), mMax = hzToMel(FMAX);
  const pts = Float64Array.from({ length: N_MELS + 2 }, (_, i) => melToHz(mMin + ((mMax - mMin) * i) / (N_MELS + 1)));
  const fb = new Float32Array(N_MELS * N_BINS);
  for (let m = 0; m < N_MELS; m++) {
    const lo = pts[m], c = pts[m + 1], hi = pts[m + 2];
    const enorm = 2 / (hi - lo);
    for (let k = 0; k < N_BINS; k++) {
      const w = Math.max(0, Math.min((fft[k] - lo) / (c - lo), (hi - fft[k]) / (hi - c)));
      fb[m * N_BINS + k] = w * enorm;
    }
  }
  return fb;
}

// Real FFT of size 800 = 32 * 25 via a mixed-radix (2, 5) recursive complex FFT.
function makeFft(n) {
  const cos = new Float64Array(n), sin = new Float64Array(n);
  for (let i = 0; i < n; i++) { cos[i] = Math.cos((2 * Math.PI * i) / n); sin[i] = -Math.sin((2 * Math.PI * i) / n); }
  function rec(re, im, off, stride, len, outRe, outIm, outOff) {
    if (len === 1) { outRe[outOff] = re[off]; outIm[outOff] = im[off]; return; }
    const p = len % 2 === 0 ? 2 : 5;
    const m = len / p;
    for (let r = 0; r < p; r++) rec(re, im, off + r * stride, stride * p, m, outRe, outIm, outOff + r * m);
    const tRe = new Float64Array(p), tIm = new Float64Array(p);
    const step = n / len;
    for (let k = 0; k < m; k++) {
      for (let r = 0; r < p; r++) {
        const tw = (r * k * step) % n;
        const xr = outRe[outOff + r * m + k], xi = outIm[outOff + r * m + k];
        tRe[r] = xr * cos[tw] - xi * sin[tw];
        tIm[r] = xr * sin[tw] + xi * cos[tw];
      }
      for (let q = 0; q < p; q++) {
        let sr = 0, si = 0;
        for (let r = 0; r < p; r++) {
          const tw = (r * q * m * step) % n;
          sr += tRe[r] * cos[tw] - tIm[r] * sin[tw];
          si += tRe[r] * sin[tw] + tIm[r] * cos[tw];
        }
        outRe[outOff + q * m + k] = sr;
        outIm[outOff + q * m + k] = si;
      }
    }
  }
  return (re, im, outRe, outIm) => rec(re, im, 0, 1, n, outRe, outIm, 0);
}


// ---- incremental mel over a growing 24 kHz stream ----
const FB = melFilterbank(), FFT = makeFft(N_FFT);
const WIN = Float64Array.from({ length: N_FFT }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N_FFT));
const MIN_LEVEL = Math.exp((-100 / 20) * Math.log(10));
const re = new Float64Array(N_FFT), im = new Float64Array(N_FFT), oRe = new Float64Array(N_FFT), oIm = new Float64Array(N_FFT), mag = new Float64Array(N_BINS);

const S = { id: -1, p24: new Float32Array(24000 * 8), n24: 0, p16: new Float32Array(16000 * 8), n16: 0, mel: new Float32Array(80 * 800), frames: 0, ended: false };
const grow = (a, need) => { if (need <= a.length) return a; const b = new Float32Array(Math.max(need, a.length * 2)); b.set(a); return b; };

function resampleNew() {                 // 24 kHz -> 16 kHz, box low-pass + decimate (as the page did)
  const r = 1.5;
  for (;;) {
    const c = S.n16 * r, a = Math.floor(c - r / 2), b = Math.ceil(c + r / 2);
    if (S.ended ? a >= S.n24 : b >= S.n24) break;
    let s = 0, k = 0;
    for (let j = Math.max(0, a); j <= Math.min(S.n24 - 1, b); j++) { s += S.p24[j]; k++; }
    S.p16 = grow(S.p16, S.n16 + 1);
    S.p16[S.n16++] = k ? s / k : 0;
  }
}

function computeFrames() {               // frame t needs 16 kHz samples up to t*200+400 (centred, zero padded at the ends)
  const pad = N_FFT / 2;
  for (;;) {
    const t = S.frames;
    if (S.ended ? t >= 1 + Math.floor(S.n16 / HOP) : t * HOP + pad > S.n16) break;
    for (let i = 0; i < N_FFT; i++) {
      const j = t * HOP + i - pad;
      const e = j >= 0 && j < S.n16 ? S.p16[j] - (j ? 0.97 * S.p16[j - 1] : 0) : 0;
      re[i] = e * WIN[i]; im[i] = 0;
    }
    FFT(re, im, oRe, oIm);
    for (let k = 0; k < N_BINS; k++) mag[k] = Math.hypot(oRe[k], oIm[k]);
    S.mel = grow(S.mel, (t + 1) * 80);
    for (let m = 0; m < N_MELS; m++) {
      let v = 0;
      for (let k = 0; k < N_BINS; k++) v += FB[m * N_BINS + k] * mag[k];
      const db = 20 * Math.log10(Math.max(MIN_LEVEL, v)) - 20;
      S.mel[t * 80 + m] = Math.min(4, Math.max(-4, 8 * ((db + 100) / 100) - 4));
    }
    S.frames++;
  }
}

// ---- face model ----
let sess = null;
const FACE_ALPHA = (() => {
  const a = new Uint8Array(96 * 96), cx = 47.5, cy = 49.0, rx = 43.5, ry = 43.5;
  for (let y = 0; y < 96; y++) { const dy = Math.abs((y - cy) / ry), dy4 = dy ** 4;
    for (let x = 0; x < 96; x++) { const dx = Math.abs((x - cx) / rx), r = Math.pow(dx ** 4 + dy4, 0.25);
      const al = r <= 0.86 ? 1 : r >= 1 ? 0 : (1 - r) / 0.14; a[y * 96 + x] = Math.round(al * al * (3 - 2 * al) * 255); } }
  return a;
})();
const melChunk = new Float32Array(80 * 16), faceBuf = new Float32Array(6 * 96 * 96);

async function frame({ id, seq, pos, face }) {
  if (id !== S.id || S.frames < MEL_STEP) { postMessage({ type: "mouth", id, seq, rgba: null }); return; }
  const start = Math.max(0, Math.min(Math.floor((pos / 24000) * 80), S.frames - MEL_STEP));
  for (let m = 0; m < 80; m++) for (let j = 0; j < MEL_STEP; j++) melChunk[m * MEL_STEP + j] = S.mel[(start + j) * 80 + m];
  const HW = 9216;
  for (let p = 0; p < HW; p++) {
    const r = face[p * 4] / 255, g = face[p * 4 + 1] / 255, b = face[p * 4 + 2] / 255, masked = p >= 48 * 96;
    faceBuf[p] = masked ? 0 : b; faceBuf[HW + p] = masked ? 0 : g; faceBuf[2 * HW + p] = masked ? 0 : r;
    faceBuf[3 * HW + p] = b; faceBuf[4 * HW + p] = g; faceBuf[5 * HW + p] = r;
  }
  const t0 = performance.now();
  const out = await sess.run({ mel: new ort.Tensor("float32", melChunk, [1, 1, 80, 16]), face: new ort.Tensor("float32", faceBuf, [1, 6, 96, 96]) });
  const P = out.prediction.data, rgba = new Uint8ClampedArray(HW * 4);
  for (let p = 0, j = 0; p < HW; p++, j += 4) {
    rgba[j] = P[2 * HW + p] * 255 + 0.5; rgba[j + 1] = P[HW + p] * 255 + 0.5; rgba[j + 2] = P[p] * 255 + 0.5; rgba[j + 3] = FACE_ALPHA[p];
  }
  postMessage({ type: "mouth", id, seq, rgba, ms: performance.now() - t0 }, [rgba.buffer]);
}

let queue = Promise.resolve();
onmessage = (e) => {
  const d = e.data;
  if (d.type === "begin") { Object.assign(S, { id: d.id, n24: 0, n16: 0, frames: 0, ended: false }); return; }
  if (d.type === "pcm") {
    if (d.id !== S.id) return;
    S.p24 = grow(S.p24, S.n24 + d.pcm.length); S.p24.set(d.pcm, S.n24); S.n24 += d.pcm.length;
    resampleNew(); computeFrames(); return;
  }
  if (d.type === "end") { if (d.id === S.id) { S.ended = true; resampleNew(); computeFrames(); } return; }
  queue = queue.then(async () => {
    try {
      if (d.type === "init") {
        const buf = await (await fetch(new URL("../sophia_tiny.onnx", self.location.href))).arrayBuffer();
        sess = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
        postMessage({ type: "ready" });
      } else if (d.type === "frame") await frame(d);
    } catch (err) { postMessage({ type: "error", message: String(err && err.message || err) }); }
  });
};
