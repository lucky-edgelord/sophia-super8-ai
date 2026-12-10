/* 100% in-browser Kyutai Pocket TTS 2M (english_2m_2026-10, Vera voice)
 * powered by ONNX Runtime Web (WASM).
 */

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
    // Normalize punctuation like english_2m_2026-10.yaml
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

export class PocketTTSBrowser {
  constructor(baseUrl = "./assets/browser/pocket_tts") {
    this.baseUrl = baseUrl.replace(/\/$/, "");
    this.ready = false;
  }

  async load(onStatus = () => {}) {
    if (this.ready) return;
    const ort = window.ort;
    if (!ort) throw new Error("onnxruntime-web (window.ort) not loaded");
    ort.env.wasm.numThreads = self.crossOriginIsolated
      ? Math.min(4, navigator.hardwareConcurrency || 2)
      : 1;

    onStatus("Loading Pocket TTS tokenizer & Vera voice…");
    const [tokMeta, kvMeta, kvBuf] = await Promise.all([
      fetch(`${this.baseUrl}/tokenizer.json`).then((r) => r.json()),
      fetch(`${this.baseUrl}/vera_kv.json`).then((r) => r.json()),
      fetch(`${this.baseUrl}/vera_kv.bin`).then((r) => r.arrayBuffer()),
    ]);

    this.meta = tokMeta;
    this.tokenizer = new SentencePieceUnigram(tokMeta.pieces, tokMeta.unk_id);
    this.bosEmbed = new Float32Array(tokMeta.bos_embed);
    this.veraKvShape = kvMeta.shape;
    const u16 = new Uint16Array(kvBuf);
    this.veraKv = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) this.veraKv[i] = float16ToFloat32(u16[i]);

    const opts = { executionProviders: ["wasm"] };
    onStatus("Loading Pocket TTS 2M ONNX (text + flow + mimi)…");
    [this.sessText, this.sessFlow, this.sessMimi] = await Promise.all([
      ort.InferenceSession.create(`${this.baseUrl}/text_embed.onnx`, opts),
      ort.InferenceSession.create(`${this.baseUrl}/flow_lm_step.onnx`, opts),
      ort.InferenceSession.create(`${this.baseUrl}/mimi_decoder.onnx`, opts),
    ]);
    this.ready = true;
  }

  async synthesize(text, onProgress = () => {}) {
    if (!this.ready) await this.load();
    const ort = window.ort;
    const t0 = performance.now();

    const ids = this.tokenizer.encode(text);
    if (!ids.length) throw new Error("No speakable tokens");

    const tokTensor = new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]);
    const textEmb = (await this.sessText.run({ tokens: tokTensor })).embeds;

    // Prefill text tokens onto Vera's cached KV state
    let kv = new ort.Tensor("float32", new Float32Array(this.veraKv), this.veraKvShape);
    const zeroNoise = new ort.Tensor("float32", new Float32Array(32), [1, 32]);
    let res = await this.sessFlow.run({
      input_embeds: textEmb,
      kv_in: kv,
      noise: zeroNoise,
    });
    kv = res.kv_out;

    // Autoregressive latent generation starting from BOS
    let curEmb = new ort.Tensor("float32", new Float32Array(this.bosEmbed), [1, 1, 112]);
    const std = Math.sqrt(this.meta.temp);
    const eosThresh = this.meta.eos_threshold;
    const maxSteps = Math.min(200, Math.max(30, Math.round(ids.length * 4.5) + 24));
    const latents = [];
    let eosCountdown = -1;

    for (let step = 0; step < maxSteps; step++) {
      const nArr = new Float32Array(32);
      for (let k = 0; k < 32; k++) nArr[k] = gaussianRand() * std;
      const noise = new ort.Tensor("float32", nArr, [1, 32]);
      res = await this.sessFlow.run({ input_embeds: curEmb, kv_in: kv, noise });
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
      if (step % 8 === 0) onProgress(Math.min(0.85, step / maxSteps));
    }

    onProgress(0.9);
    const T = latents.length;
    const flat = new Float32Array(T * 32);
    for (let i = 0; i < T; i++) flat.set(latents[i], i * 32);
    const latTensor = new ort.Tensor("float32", flat, [1, T, 32]);
    const audioOut = (await this.sessMimi.run({ latents: latTensor })).audio;
    const pcm24k = new Float32Array(audioOut.data);
    onProgress(1.0);

    return {
      pcm24k,
      sampleRate: this.meta.sample_rate || 24000,
      steps: T,
      ms: Math.round(performance.now() - t0),
    };
  }
}
