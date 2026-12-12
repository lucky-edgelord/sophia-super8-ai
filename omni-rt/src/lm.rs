//! Qwen2-0.5B backbone of Mini-Omni2: 24 layers, 896 wide, 14 query heads / 2 KV heads of 64,
//! SwiGLU 4864, RMSNorm, RoPE base 1e6. Inputs are the mean of 8 token embeddings (7 SNAC layers + text);
//! the tied 181120-row embedding is also the output head (text slice + 7 audio slices).
use crate::q8::{qmatmul, qmatmul_range, row, QAct};
use crate::store::{Store, Q8};

pub const D: usize = 896;
const NH: usize = 14;
const NKV: usize = 2;
const HS: usize = 64;
const FF: usize = 4864;
const NL: usize = 24;
pub const MAXLEN: usize = 2048;
pub const TEXT_VOCAB: usize = 152000;
pub const AUDIO_VOCAB: usize = 4160;

struct Layer { norm1: Vec<f32>, qkv: Q8, qkv_b: Vec<f32>, o: Q8, norm2: Vec<f32>, fc1: Q8, fc2: Q8, down: Q8 }
struct Mlp { fc1: Q8, fc2: Q8, proj: Q8 }

pub struct Lm {
    pub wte: Q8,
    layers: Vec<Layer>,
    ln_f: Vec<f32>,
    wad: Mlp,
    vad: Mlp,
    inv_freq: Vec<f32>,
    // kv[row][layer] = [kv head][pos][64], separate K and V
    kc: Vec<Vec<Vec<f32>>>,
    vc: Vec<Vec<Vec<f32>>>,
    qa: QAct,
    qb: QAct,
}

fn rms(x: &[f32], w: &[f32], y: &mut [f32]) {
    let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ss + 1e-6).sqrt();
    for i in 0..x.len() { y[i] = x[i] * r * w[i]; }
}

fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }

impl Lm {
    pub fn new(s: &Store) -> Lm {
        let layers = (0..NL).map(|i| Layer {
            norm1: s.f32(&format!("h{i}.norm1")), qkv: s.q8(&format!("h{i}.qkv")), qkv_b: s.f32(&format!("h{i}.qkv_b")),
            o: s.q8(&format!("h{i}.o")), norm2: s.f32(&format!("h{i}.norm2")),
            fc1: s.q8(&format!("h{i}.fc1")), fc2: s.q8(&format!("h{i}.fc2")), down: s.q8(&format!("h{i}.down")),
        }).collect();
        let mlp = |p: &str| Mlp { fc1: s.q8(&format!("{p}.fc_1")), fc2: s.q8(&format!("{p}.fc_2")), proj: s.q8(&format!("{p}.proj")) };
        let inv_freq = (0..HS / 2).map(|i| 1.0 / 1e6f64.powf(2.0 * i as f64 / HS as f64) as f32).collect();
        let cache = || (0..2).map(|_| (0..NL).map(|_| vec![0f32; NKV * MAXLEN * HS]).collect()).collect();
        Lm { wte: s.q8("wte"), layers, ln_f: s.f32("ln_f"), wad: mlp("whisper_adapter"), vad: mlp("vision_adapter"),
             inv_freq, kc: cache(), vc: cache(), qa: QAct::new(), qb: QAct::new() }
    }

    /// Whisper (768) or CLIP (512) features -> 896 via the SwiGLU adapter.
    pub fn adapt(&mut self, feat: &[f32], t: usize, vision: bool) -> Vec<f32> {
        let a = if vision { &self.vad } else { &self.wad };
        let k = a.fc1.k;
        self.qa.quantize(feat, t, k);
        let mut h1 = vec![0f32; t * FF];
        let mut h2 = vec![0f32; t * FF];
        qmatmul(&self.qa, &a.fc1, None, &mut h1);
        qmatmul(&self.qa, &a.fc2, None, &mut h2);
        for i in 0..t * FF { h1[i] = silu(h1[i]) * h2[i]; }
        self.qb.quantize(&h1, t, FF);
        let mut out = vec![0f32; t * D];
        qmatmul(&self.qb, &a.proj, None, &mut out);
        out
    }

    /// Mean of the 8 stream embeddings for one position.
    pub fn embed(&self, ids: &[usize; 8], out: &mut [f32]) {
        let mut tmp = vec![0f32; D];
        out[..D].fill(0.0);
        for &id in ids { row(&self.wte, id, &mut tmp); for j in 0..D { out[j] += tmp[j]; } }
        for j in 0..D { out[j] /= 8.0; }
    }

    /// Position whose 7 audio streams are replaced by a feature vector (text stream keeps its token).
    pub fn embed_feat(&self, feat: &[f32], text_id: usize, out: &mut [f32]) {
        let mut tmp = vec![0f32; D];
        row(&self.wte, text_id, &mut tmp);
        for j in 0..D { out[j] = (7.0 * feat[j] + tmp[j]) / 8.0; }
    }

    pub fn copy_cache(&mut self, from: usize, to: usize, len: usize) {
        for l in 0..NL {
            for h in 0..NKV {
                let r = h * MAXLEN * HS..h * MAXLEN * HS + len * HS;
                let k = self.kc[from][l][r.clone()].to_vec();
                self.kc[to][l][r.clone()].copy_from_slice(&k);
                let v = self.vc[from][l][r.clone()].to_vec();
                self.vc[to][l][r].copy_from_slice(&v);
            }
        }
    }

    /// Run m tokens through the stack. Token i belongs to sequence rows[i] at position pos[i].
    /// x: m x 896 in, final normed hidden out.
    pub fn forward(&mut self, x: &mut [f32], rows: &[usize], pos: &[usize]) {
        let m = rows.len();
        let nq = NH * HS;
        let nkv = NKV * HS;
        let mut h = vec![0f32; m * D];
        let mut qkv = vec![0f32; m * (nq + 2 * nkv)];
        let mut att = vec![0f32; m * nq];
        let mut tmp = vec![0f32; m * D];
        let mut g1 = vec![0f32; m * FF];
        let mut g2 = vec![0f32; m * FF];
        let mut cs = vec![0f32; m * HS]; // cos | sin per token
        for i in 0..m {
            for j in 0..HS / 2 {
                let a = pos[i] as f32 * self.inv_freq[j];
                cs[i * HS + j] = a.cos();
                cs[i * HS + HS / 2 + j] = a.sin();
            }
        }
        let rope = |v: &mut [f32], c: &[f32]| {
            for j in 0..HS / 2 {
                let (a, b) = (v[j], v[j + HS / 2]);
                let (co, si) = (c[j], c[HS / 2 + j]);
                v[j] = a * co - b * si;
                v[j + HS / 2] = b * co + a * si;
            }
        };
        let scale = 1.0 / (HS as f32).sqrt();
        for l in 0..NL {
            let ly = &self.layers[l];
            for i in 0..m { rms(&x[i * D..(i + 1) * D], &ly.norm1, &mut h[i * D..(i + 1) * D]); }
            self.qa.quantize(&h, m, D);
            qmatmul(&self.qa, &ly.qkv, Some(&ly.qkv_b), &mut qkv);
            let w = nq + 2 * nkv;
            // rope + write K/V into the caches
            for i in 0..m {
                let r = &mut qkv[i * w..(i + 1) * w];
                let c = &cs[i * HS..(i + 1) * HS];
                for hh in 0..NH + NKV { rope(&mut r[hh * HS..(hh + 1) * HS], c); }
                for g in 0..NKV {
                    let o = g * MAXLEN * HS + pos[i] * HS;
                    self.kc[rows[i]][l][o..o + HS].copy_from_slice(&r[nq + g * HS..nq + (g + 1) * HS]);
                    self.vc[rows[i]][l][o..o + HS].copy_from_slice(&r[nq + nkv + g * HS..nq + nkv + (g + 1) * HS]);
                }
            }
            // causal attention per (token, head) over the token's own row, in parallel
            {
                let (kc, vc) = (&self.kc, &self.vc);
                let qkv = &qkv;
                let ap = crate::par::SyncPtr(att.as_mut_ptr());
                let (rows, pos) = (rows, pos);
                crate::par::parallel_for(m * NH, &|job| {
                    let (i, hh) = (job / NH, job % NH);
                    let n = pos[i] + 1;
                    let g = hh / (NH / NKV);
                    let q = &qkv[i * w + hh * HS..i * w + (hh + 1) * HS];
                    let kb = &kc[rows[i]][l][g * MAXLEN * HS..];
                    let vb = &vc[rows[i]][l][g * MAXLEN * HS..];
                    let mut sc = vec![0f32; n];
                    let mut mx = f32::NEG_INFINITY;
                    for t in 0..n { sc[t] = crate::nn::dot(q, &kb[t * HS..(t + 1) * HS]) * scale; mx = mx.max(sc[t]); }
                    let mut sum = 0f32;
                    for t in 0..n { sc[t] = (sc[t] - mx).exp(); sum += sc[t]; }
                    let o = unsafe { core::slice::from_raw_parts_mut(ap.get().add(i * nq + hh * HS), HS) };
                    o.fill(0.0);
                    let inv = 1.0 / sum;
                    for t in 0..n { crate::nn::axpy(sc[t] * inv, &vb[t * HS..(t + 1) * HS], o); }
                });
            }
            self.qa.quantize(&att, m, nq);
            qmatmul(&self.qa, &ly.o, None, &mut tmp);
            for i in 0..m * D { x[i] += tmp[i]; }
            for i in 0..m { rms(&x[i * D..(i + 1) * D], &ly.norm2, &mut h[i * D..(i + 1) * D]); }
            self.qa.quantize(&h, m, D);
            qmatmul(&self.qa, &ly.fc1, None, &mut g1);
            qmatmul(&self.qa, &ly.fc2, None, &mut g2);
            for i in 0..m * FF { g1[i] = silu(g1[i]) * g2[i]; }
            self.qb.quantize(&g1, m, FF);
            qmatmul(&self.qb, &ly.down, None, &mut tmp);
            for i in 0..m * D { x[i] += tmp[i]; }
        }
        for i in 0..m {
            rms(&x[i * D..(i + 1) * D], &self.ln_f, &mut h[i * D..(i + 1) * D]);
        }
        x[..m * D].copy_from_slice(&h[..m * D]);
    }

    fn argmax_range(&mut self, hidden: &[f32], n0: usize, n1: usize, buf: &mut Vec<f32>) -> usize {
        self.qa.quantize(hidden, 1, D);
        buf.resize(n1, 0.0);
        qmatmul_range(&self.qa, &self.wte, None, buf, 0, n0, n1);
        let mut best = n0;
        for n in n0..n1 { if buf[n] > buf[best] { best = n; } }
        best - n0
    }

    /// Greedy text token from a normed hidden state.
    pub fn text_token(&mut self, hidden: &[f32], buf: &mut Vec<f32>) -> usize { self.argmax_range(hidden, 0, TEXT_VOCAB, buf) }

    /// Greedy audio tokens (one per SNAC stream, 0..4160) from a normed hidden state.
    pub fn audio_tokens(&mut self, hidden: &[f32], buf: &mut Vec<f32>) -> [usize; 7] {
        let mut out = [0usize; 7];
        for i in 0..7 {
            let n0 = TEXT_VOCAB + i * AUDIO_VOCAB;
            out[i] = self.argmax_range(hidden, n0, n0 + AUDIO_VOCAB, buf);
        }
        out
    }
}
