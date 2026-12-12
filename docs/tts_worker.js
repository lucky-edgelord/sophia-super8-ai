/* Off-main-thread Pocket TTS 2M ONNX worker (Vera voice).
 * Keeps the main UI thread (WebGL2 Super 8 canvas + idle video) 100% smooth during synthesis.
 */
importScripts("./ort/ort.wasm.min.js");

self.ort.env.wasm.wasmPaths = new URL("./ort/", self.location.href).href;
self.ort.env.wasm.numThreads = 1;

function float16ToFloat32(u16) {
  const s = (u16 & 0x8000) >> 15;
  const e = (u16 & 0x7c00) >> 10;
  const f = u16 & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function gaussianRand() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

class SentencePieceUnigram {
  constructor(pieces, unkId) {
    this.unkId = unkId;
    this.vocab = new Map();
    this.maxLen = 1;
    for (let i = 0; i < pieces.length; i++) {
      const [piece, score] = pieces[i];
      if (!piece || piece.startsWith("<")) continue;
      this.vocab.set(piece, { id: i, score });
      if (piece.length > this.maxLen) this.maxLen = piece.length;
    }
  }

  encode(text) {
    let s = text
      .replace(/[–—]/g, ",")
      .replace(/[’‘]/g, "'")
      .replace(/\s+/g, " ")
      .trim();
    if (!s) return [];
    if (!/[.!?]$/.test(s)) s += ".";
    s = "\u2581" + s.replace(/ /g, "\u2581");

    const n = s.length;
    const best = new Float64Array(n + 1).fill(-Infinity);
    const prev = new Int32Array(n + 1).fill(-1);
    const tok = new Int32Array(n + 1).fill(this.unkId);
    best[0] = 0;

    for (let i = 0; i < n; i++) {
      if (best[i] === -Infinity) continue;
      const limit = Math.min(n, i + this.maxLen);
      let matched = false;
      for (let j = i + 1; j <= limit; j++) {
        const sub = s.slice(i, j);
        const entry = this.vocab.get(sub);
        if (entry) {
          matched = true;
          const sc = best[i] + entry.score;
          if (sc > best[j]) {
            best[j] = sc;
            prev[j] = i;
            tok[j] = entry.id;
          }
        }
      }
      if (!matched) {
        const sc = best[i] - 20.0;
        if (sc > best[i + 1]) {
          best[i + 1] = sc;
          prev[i + 1] = i;
          tok[i + 1] = this.unkId;
        }
      }
    }

    const out = [];
    for (let pos = n; pos > 0; pos = prev[pos]) {
      out.push(tok[pos]);
      if (prev[pos] < 0) break;
    }
    return out.reverse();
  }
}

let meta = null, tokenizer = null, bosEmbed = null, veraKvShape = null, veraKv = null;
let sessText = null, sessFlow = null, sessMimi = null;

async function loadTts(baseUrl) {
  const base = baseUrl.replace(/\/$/, "");
  const [tokMeta, kvMeta, kvBuf] = await Promise.all([
    fetch(`${base}/tokenizer.json`).then((r) => r.json()),
    fetch(`${base}/vera_kv.json`).then((r) => r.json()),
    fetch(`${base}/vera_kv.bin`).then((r) => r.arrayBuffer()),
  ]);
  meta = tokMeta;
  tokenizer = new SentencePieceUnigram(tokMeta.pieces, tokMeta.unk_id);
  bosEmbed = new Float32Array(tokMeta.bos_embed);
  veraKvShape = kvMeta.shape;
  const u16 = new Uint16Array(kvBuf);
  veraKv = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) veraKv[i] = float16ToFloat32(u16[i]);

  const opts = { executionProviders: ["wasm"] };
  [sessText, sessFlow, sessMimi] = await Promise.all([
    self.ort.InferenceSession.create(`${base}/text_embed.onnx`, opts),
    self.ort.InferenceSession.create(`${base}/flow_lm_step.onnx`, opts),
    self.ort.InferenceSession.create(`${base}/mimi_decoder.onnx`, opts),
  ]);
}

async function synthesize(text) {
  const t0 = performance.now();
  const ids = tokenizer.encode(text);
  if (!ids.length) throw new Error("No speakable tokens");

  const tokTensor = new self.ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]);
  const textEmb = (await sessText.run({ tokens: tokTensor })).embeds;

  let kv = new self.ort.Tensor("float32", new Float32Array(veraKv), veraKvShape);
  const zeroNoise = new self.ort.Tensor("float32", new Float32Array(32), [1, 32]);
  let res = await sessFlow.run({ input_embeds: textEmb, kv_in: kv, noise: zeroNoise });
  kv = res.kv_out;

  let curEmb = new self.ort.Tensor("float32", new Float32Array(bosEmbed), [1, 1, 112]);
  const std = Math.sqrt(meta.temp);
  const eosThresh = meta.eos_threshold;
  const maxSteps = Math.min(200, Math.max(30, Math.round(ids.length * 4.5) + 24));
  const latents = [];
  let eosCountdown = -1;

  for (let step = 0; step < maxSteps; step++) {
    const nArr = new Float32Array(32);
    for (let k = 0; k < 32; k++) nArr[k] = gaussianRand() * std;
    const noise = new self.ort.Tensor("float32", nArr, [1, 32]);
    res = await sessFlow.run({ input_embeds: curEmb, kv_in: kv, noise });
    kv = res.kv_out;
    curEmb = res.next_embed;
    latents.push(new Float32Array(res.next_latent.data));

    const eosLogit = res.eos_logit.data[0];
    if (eosCountdown < 0 && step >= 6 && eosLogit > eosThresh) {
      eosCountdown = 2;
    } else if (eosCountdown > 0) {
      eosCountdown--;
      if (eosCountdown === 0) break;
    }
  }

  const T = latents.length;
  const flat = new Float32Array(T * 32);
  for (let i = 0; i < T; i++) flat.set(latents[i], i * 32);
  const latTensor = new self.ort.Tensor("float32", flat, [1, T, 32]);
  const audioOut = (await sessMimi.run({ latents: latTensor })).audio;
  const pcm24k = new Float32Array(audioOut.data);

  return {
    pcm24k,
    sampleRate: meta.sample_rate || 24000,
    steps: T,
    ms: Math.round(performance.now() - t0),
  };
}

self.onmessage = async ({ data }) => {
  const { id, type } = data;
  try {
    if (type === "load") {
      await loadTts(data.baseUrl);
      self.postMessage({ id, ok: true });
    } else if (type === "synthesize") {
      const res = await synthesize(data.text);
      self.postMessage({ id, ok: true, ...res }, [res.pcm24k.buffer]);
    }
  } catch (e) {
    self.postMessage({ id, ok: false, error: e && e.message ? e.message : String(e) });
  }
};
