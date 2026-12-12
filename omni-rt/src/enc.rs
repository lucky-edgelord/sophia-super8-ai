//! Whisper-small encoder (mel -> 768-d features) and CLIP ViT-B/32 image tower (-> 50 x 512).
//! Both are 12-layer, 768-wide, 12-head pre-LayerNorm transformers.
use crate::nn::matmul;
use crate::q8::{qmatmul, QAct};
use crate::store::{Store, Q8};

const D: usize = 768;
const NH: usize = 12;
const HS: usize = 64;
const FF: usize = 3072;

struct Layer { ln1: (Vec<f32>, Vec<f32>), qkv: Q8, qkv_b: Vec<f32>, out: Q8, out_b: Vec<f32>, ln2: (Vec<f32>, Vec<f32>), fc1: Q8, fc1_b: Vec<f32>, fc2: Q8, fc2_b: Vec<f32> }

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], y: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let r = 1.0 / (var + 1e-5).sqrt();
    for i in 0..x.len() { y[i] = (x[i] - mean) * r * w[i] + b[i]; }
}

fn gelu(x: f32) -> f32 { 0.5 * x * (1.0 + libm::erff(x / std::f32::consts::SQRT_2)) }
fn quick_gelu(x: f32) -> f32 { x / (1.0 + (-1.702 * x).exp()) }

struct Tower { layers: Vec<Layer>, quick: bool, qa: QAct }

impl Tower {
    fn load(s: &Store, quick: bool, ln: (&str, &str)) -> Tower {
        let f = |i: usize, n: &str| s.f32(&format!("b{i}.{n}"));
        let layers = (0..12).map(|i| Layer {
            ln1: (f(i, &format!("{}.w", ln.0)), f(i, &format!("{}.b", ln.0))),
            qkv: s.q8(&format!("b{i}.qkv")), qkv_b: f(i, "qkv_b"), out: s.q8(&format!("b{i}.out")), out_b: f(i, "out_b"),
            ln2: (f(i, &format!("{}.w", ln.1)), f(i, &format!("{}.b", ln.1))),
            fc1: s.q8(&format!("b{i}.fc1")), fc1_b: f(i, "fc1_b"), fc2: s.q8(&format!("b{i}.fc2")), fc2_b: f(i, "fc2_b"),
        }).collect();
        Tower { layers, quick, qa: QAct::new() }
    }

    /// x: t x 768, in place. Full (bidirectional) attention.
    fn run(&mut self, x: &mut [f32], t: usize) {
        let mut h = vec![0f32; t * D];
        let mut qkv = vec![0f32; t * 3 * D];
        let mut att = vec![0f32; t * D];
        let mut tmp = vec![0f32; t * D];
        let mut g = vec![0f32; t * FF];
        let scale = 1.0 / (HS as f32).sqrt();
        for l in &self.layers {
            for i in 0..t { layer_norm(&x[i * D..(i + 1) * D], &l.ln1.0, &l.ln1.1, &mut h[i * D..(i + 1) * D]); }
            self.qa.quantize(&h, t, D);
            qmatmul(&self.qa, &l.qkv, Some(&l.qkv_b), &mut qkv);
            {
                let qkv = &qkv;
                let ap = crate::par::SyncPtr(att.as_mut_ptr());
                crate::par::parallel_for(t * NH, &|job| {
                    let (i, hh) = (job / NH, job % NH);
                    let q = &qkv[i * 3 * D + hh * HS..i * 3 * D + (hh + 1) * HS];
                    let mut sc = vec![0f32; t];
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..t {
                        sc[j] = crate::nn::dot(q, &qkv[j * 3 * D + D + hh * HS..j * 3 * D + D + (hh + 1) * HS]) * scale;
                        mx = mx.max(sc[j]);
                    }
                    let mut sum = 0f32;
                    for j in 0..t { sc[j] = (sc[j] - mx).exp(); sum += sc[j]; }
                    let o = unsafe { core::slice::from_raw_parts_mut(ap.get().add(i * D + hh * HS), HS) };
                    o.fill(0.0);
                    let inv = 1.0 / sum;
                    for j in 0..t { crate::nn::axpy(sc[j] * inv, &qkv[j * 3 * D + 2 * D + hh * HS..j * 3 * D + 2 * D + (hh + 1) * HS], o); }
                });
            }
            self.qa.quantize(&att, t, D);
            qmatmul(&self.qa, &l.out, Some(&l.out_b), &mut tmp);
            for i in 0..t * D { x[i] += tmp[i]; }
            for i in 0..t { layer_norm(&x[i * D..(i + 1) * D], &l.ln2.0, &l.ln2.1, &mut h[i * D..(i + 1) * D]); }
            self.qa.quantize(&h, t, D);
            qmatmul(&self.qa, &l.fc1, Some(&l.fc1_b), &mut g);
            if self.quick { for v in g.iter_mut() { *v = quick_gelu(*v); } } else { for v in g.iter_mut() { *v = gelu(*v); } }
            self.qa.quantize(&g, t, FF);
            qmatmul(&self.qa, &l.fc2, Some(&l.fc2_b), &mut tmp);
            for i in 0..t * D { x[i] += tmp[i]; }
        }
    }
}

// ------------------------------------------------------------------ Whisper
pub struct Whisper { filters: Vec<f32>, conv1: Vec<f32>, conv1_b: Vec<f32>, conv2: Q8, conv2_b: Vec<f32>, pos: Vec<f32>, tower: Tower, ln_post: (Vec<f32>, Vec<f32>), cos: Vec<f32>, sin: Vec<f32> }

const NFFT: usize = 400;
const HOP: usize = 160;
const NB: usize = 201;

impl Whisper {
    pub fn new(s: &Store) -> Whisper {
        let c1 = s.f32("conv1"); // [768][240]
        let mut conv1 = vec![0f32; 240 * D];
        for o in 0..D { for k in 0..240 { conv1[k * D + o] = c1[o * 240 + k]; } }
        let mut cos = vec![0f32; NB * NFFT];
        let mut sin = vec![0f32; NB * NFFT];
        for b in 0..NB { for n in 0..NFFT {
            let a = 2.0 * std::f64::consts::PI * (b * n) as f64 / NFFT as f64;
            cos[b * NFFT + n] = a.cos() as f32; sin[b * NFFT + n] = a.sin() as f32;
        } }
        Whisper {
            filters: s.f32("mel_filters"), conv1, conv1_b: s.f32("conv1_b"), conv2: s.q8("conv2"), conv2_b: s.f32("conv2_b"),
            pos: s.f32("pos"), tower: Tower::load(s, false, ("attn_ln", "mlp_ln")), ln_post: (s.f32("ln_post.w"), s.f32("ln_post.b")), cos, sin,
        }
    }

    /// Number of feature positions Mini-Omni2 uses for `samples` of 16 kHz audio.
    pub fn feature_len(samples: usize) -> usize { (samples as f64 / 16000.0 * 1000.0 / 20.0) as usize + 1 }

    /// Log-mel (80 x frames, time-major output [frames][80]) like whisper.log_mel_spectrogram on 30 s-padded audio.
    pub fn mel(&self, pcm: &[f32], frames: usize) -> Vec<f32> {
        let get = |i: isize| -> f32 {
            let i = if i < 0 { -i } else { i } as usize; // reflect at the start
            if i < pcm.len() { pcm[i] } else { 0.0 }
        };
        let win: Vec<f32> = (0..NFFT).map(|n| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / NFFT as f64).cos()) as f32).collect();
        let mut out = vec![0f32; frames * 80];
        let mut buf = vec![0f32; NFFT];
        let mut pw = vec![0f32; NB];
        let mut gmax = f32::NEG_INFINITY;
        for f in 0..frames {
            for n in 0..NFFT { buf[n] = get((f * HOP + n) as isize - (NFFT / 2) as isize) * win[n]; }
            for b in 0..NB {
                let (c, s) = (&self.cos[b * NFFT..(b + 1) * NFFT], &self.sin[b * NFFT..(b + 1) * NFFT]);
                let (mut re, mut im) = (0f32, 0f32);
                for n in 0..NFFT { re += buf[n] * c[n]; im += buf[n] * s[n]; }
                pw[b] = re * re + im * im;
            }
            for m in 0..80 {
                let fr = &self.filters[m * NB..(m + 1) * NB];
                let mut v = 0f32;
                for b in 0..NB { v += fr[b] * pw[b]; }
                let l = v.max(1e-10).log10();
                out[f * 80 + m] = l;
                gmax = gmax.max(l);
            }
        }
        // whisper pads to 30 s: the trailing silence contributes log10(1e-10) = -10 to the max
        if frames < 3000 { gmax = gmax.max(-10.0); }
        for v in out.iter_mut() { *v = ((*v).max(gmax - 8.0) + 4.0) / 4.0; }
        out
    }

    /// 16 kHz audio -> (features [t][768], t)
    pub fn encode(&mut self, pcm: &[f32]) -> (Vec<f32>, usize) {
        let leng = Self::feature_len(pcm.len());
        let frames = 2 * leng;
        let mel = self.mel(pcm, frames);
        // conv1 (k3, pad 1) + GELU
        let mut col = vec![0f32; frames * 240];
        for t in 0..frames { for j in 0..3 {
            let src = t as isize + j as isize - 1;
            if src >= 0 && (src as usize) < frames { col[t * 240 + j * 80..t * 240 + j * 80 + 80].copy_from_slice(&mel[src as usize * 80..src as usize * 80 + 80]); }
        } }
        let mut x1 = vec![0f32; frames * D];
        for t in 0..frames { x1[t * D..(t + 1) * D].copy_from_slice(&self.conv1_b); }
        matmul(&col, frames, 240, &self.conv1, D, &mut x1, true);
        for v in x1.iter_mut() { *v = gelu(*v); }
        // conv2 (k3, stride 2, pad 1) + GELU
        let t2 = frames / 2;
        let mut col2 = vec![0f32; t2 * 3 * D];
        for t in 0..t2 { for j in 0..3 {
            let src = (2 * t) as isize + j as isize - 1;
            if src >= 0 && (src as usize) < frames { col2[t * 3 * D + j * D..t * 3 * D + (j + 1) * D].copy_from_slice(&x1[src as usize * D..(src as usize + 1) * D]); }
        } }
        let mut x = vec![0f32; t2 * D];
        let mut qa = QAct::new();
        qa.quantize(&col2, t2, 3 * D);
        qmatmul(&qa, &self.conv2, Some(&self.conv2_b), &mut x);
        for t in 0..t2 { for c in 0..D { x[t * D + c] = gelu(x[t * D + c]) + self.pos[t * D + c]; } }
        self.tower.run(&mut x, t2);
        let mut y = vec![0f32; leng * D];
        for t in 0..leng { layer_norm(&x[t * D..(t + 1) * D], &self.ln_post.0, &self.ln_post.1, &mut y[t * D..(t + 1) * D]); }
        (y, leng)
    }
}

// ------------------------------------------------------------------ CLIP
pub struct Clip { conv1: Q8, cls: Vec<f32>, pos: Vec<f32>, ln_pre: (Vec<f32>, Vec<f32>), tower: Tower, ln_post: (Vec<f32>, Vec<f32>), proj: Q8 }

pub const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
pub const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

impl Clip {
    pub fn new(s: &Store) -> Clip {
        Clip { conv1: s.q8("conv1"), cls: s.f32("cls"), pos: s.f32("pos"), ln_pre: (s.f32("ln_pre.w"), s.f32("ln_pre.b")),
               tower: Tower::load(s, true, ("ln_1", "ln_2")), ln_post: (s.f32("ln_post.w"), s.f32("ln_post.b")), proj: s.q8("proj") }
    }

    /// Normalised image, CHW 3 x 224 x 224 -> 50 x 512
    pub fn encode(&mut self, img: &[f32]) -> Vec<f32> {
        let mut patches = vec![0f32; 49 * 3072];
        for py in 0..7 { for px in 0..7 {
            let p = &mut patches[(py * 7 + px) * 3072..(py * 7 + px + 1) * 3072];
            for c in 0..3 { for ky in 0..32 { for kx in 0..32 {
                p[c * 1024 + ky * 32 + kx] = img[c * 224 * 224 + (py * 32 + ky) * 224 + px * 32 + kx];
            } } }
        } }
        let mut qa = QAct::new();
        qa.quantize(&patches, 49, 3072);
        let mut pe = vec![0f32; 49 * D];
        qmatmul(&qa, &self.conv1, None, &mut pe);
        let mut x = vec![0f32; 50 * D];
        x[..D].copy_from_slice(&self.cls);
        x[D..].copy_from_slice(&pe);
        for i in 0..50 * D { x[i] += self.pos[i]; }
        let mut h = vec![0f32; 50 * D];
        for t in 0..50 { layer_norm(&x[t * D..(t + 1) * D], &self.ln_pre.0, &self.ln_pre.1, &mut h[t * D..(t + 1) * D]); }
        self.tower.run(&mut h, 50);
        for t in 0..50 { layer_norm(&h[t * D..(t + 1) * D], &self.ln_post.0, &self.ln_post.1, &mut x[t * D..(t + 1) * D]); }
        qa.quantize(&x, 50, D);
        let mut out = vec![0f32; 50 * 512];
        qmatmul(&qa, &self.proj, None, &mut out);
        out
    }
}
