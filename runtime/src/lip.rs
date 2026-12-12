//! Lip sync for Sophia: Wav2Lip-style mel spectrogram + SophiaTinyNet, ported from index.html,
//! mel.js and sophia_tiny.onnx. Activations are NHWC so channel loops vectorize.

use crate::nn::{fast_exp, matmul};

static BLOB: &[u8] = include_bytes!("../assets/sophia_lip.bin");

pub const FACE: usize = 96;
const N_FFT: usize = 800;
const HOP: usize = 200;
const N_MELS: usize = 80;
const N_BINS: usize = N_FFT / 2 + 1;
const MEL_STEP: usize = 16;

#[derive(Clone, Copy, PartialEq)]
enum Kind { Dense, Dw, Pw }

struct ConvW { kind: Kind, kh: usize, kw: usize, s: usize, p: usize, relu: bool, cin: usize, cout: usize, w: Vec<f32>, b: Vec<f32> }

#[derive(Clone, Default)]
struct Img { h: usize, w: usize, c: usize, d: Vec<f32> }
impl Img {
    fn new(h: usize, w: usize, c: usize) -> Img { Img { h, w, c, d: vec![0.0; h * w * c] } }
}

fn load() -> Vec<ConvW> {
    assert!(&BLOB[0..4] == b"SLIP");
    let n = u32::from_le_bytes([BLOB[4], BLOB[5], BLOB[6], BLOB[7]]) as usize;
    let mut p = 8;
    let rdf = |p: &mut usize, n: usize| -> Vec<f32> {
        let v = BLOB[*p..*p + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        *p += 4 * n;
        v
    };
    (0..n)
        .map(|_| {
            let h = &BLOB[p..p + 10];
            let kind = match h[0] { 0 => Kind::Dense, 1 => Kind::Dw, _ => Kind::Pw };
            let (kh, kw, s, pd, relu) = (h[1] as usize, h[2] as usize, h[3] as usize, h[4] as usize, h[5] != 0);
            let cin = u16::from_le_bytes([h[6], h[7]]) as usize;
            let cout = u16::from_le_bytes([h[8], h[9]]) as usize;
            p += 10;
            let nw = match kind { Kind::Dense => kh * kw * cin * cout, Kind::Dw => kh * kw * cout, Kind::Pw => cin * cout };
            let w = rdf(&mut p, nw);
            let b = rdf(&mut p, cout);
            ConvW { kind, kh, kw, s, p: pd, relu, cin, cout, w, b }
        })
        .collect()
}

fn pad(x: &Img, p: usize) -> Img {
    if p == 0 { return x.clone(); }
    let mut o = Img::new(x.h + 2 * p, x.w + 2 * p, x.c);
    for y in 0..x.h {
        let src = &x.d[y * x.w * x.c..(y + 1) * x.w * x.c];
        let off = ((y + p) * o.w + p) * x.c;
        o.d[off..off + x.w * x.c].copy_from_slice(src);
    }
    o
}

fn conv(x: &Img, c: &ConvW) -> Img {
    let oh = (x.h + 2 * c.p - c.kh) / c.s + 1;
    let ow = (x.w + 2 * c.p - c.kw) / c.s + 1;
    let mut y = Img::new(oh, ow, c.cout);
    for px in 0..oh * ow { y.d[px * c.cout..(px + 1) * c.cout].copy_from_slice(&c.b); }
    match c.kind {
        Kind::Pw => matmul(&x.d, x.h * x.w, c.cin, &c.w, c.cout, &mut y.d, true),
        Kind::Dw => {
            let xp = pad(x, c.p);
            let ch = c.cout;
            for oy in 0..oh {
                for ox in 0..ow {
                    let acc = &mut y.d[(oy * ow + ox) * ch..(oy * ow + ox + 1) * ch];
                    for ky in 0..c.kh {
                        for kx in 0..c.kw {
                            let xi = ((oy * c.s + ky) * xp.w + ox * c.s + kx) * ch;
                            let wi = (ky * c.kw + kx) * ch;
                            for (a, (&xv, &wv)) in acc.iter_mut().zip(xp.d[xi..xi + ch].iter().zip(&c.w[wi..wi + ch])) {
                                *a += xv * wv;
                            }
                        }
                    }
                }
            }
        }
        Kind::Dense => {
            let xp = pad(x, c.p);
            if c.s == 1 {
                // per output row: gather a (ow x kh*kw*cin) patch matrix, then one GEMM with the
                // weights viewed as (kh*kw*cin) x cout (their [kh][kw][cin][cout] layout already is)
                let kk = c.kh * c.kw * c.cin;
                let mut patch = vec![0f32; ow * kk];
                for oy in 0..oh {
                    for ox in 0..ow {
                        let dst = &mut patch[ox * kk..(ox + 1) * kk];
                        for ky in 0..c.kh {
                            let xi = ((oy + ky) * xp.w + ox) * c.cin;
                            let di = ky * c.kw * c.cin;
                            dst[di..di + c.kw * c.cin].copy_from_slice(&xp.d[xi..xi + c.kw * c.cin]);
                        }
                    }
                    let yr = &mut y.d[oy * ow * c.cout..(oy + 1) * ow * c.cout];
                    matmul(&patch, ow, kk, &c.w, c.cout, yr, true);
                }
            } else {
                for oy in 0..oh {
                    for ox in 0..ow {
                        let yo = (oy * ow + ox) * c.cout;
                        for ky in 0..c.kh {
                            for kx in 0..c.kw {
                                let xi = ((oy * c.s + ky) * xp.w + ox * c.s + kx) * c.cin;
                                let wi = (ky * c.kw + kx) * c.cin * c.cout;
                                matmul(&xp.d[xi..xi + c.cin], 1, c.cin, &c.w[wi..], c.cout, &mut y.d[yo..yo + c.cout], true);
                            }
                        }
                    }
                }
            }
        }
    }
    if c.relu { y.d.iter_mut().for_each(|v| *v = v.max(0.0)); }
    y
}

/// ONNX Resize, linear, half_pixel, scale 2 (source coordinate clamped at 0, neighbour clamped at edge).
fn up2(x: &Img) -> Img {
    let (oh, ow, c) = (x.h * 2, x.w * 2, x.c);
    let mut y = Img::new(oh, ow, c);
    let coord = |o: usize, n: usize| -> (usize, usize, f32) {
        let s = ((o as f32 + 0.5) / 2.0 - 0.5).max(0.0);
        let i0 = s as usize;
        let i0 = i0.min(n - 1);
        (i0, (i0 + 1).min(n - 1), s - i0 as f32)
    };
    for oy in 0..oh {
        let (y0, y1, fy) = coord(oy, x.h);
        for ox in 0..ow {
            let (x0, x1, fx) = coord(ox, x.w);
            let (a, b) = ((y0 * x.w + x0) * c, (y0 * x.w + x1) * c);
            let (cc, d) = ((y1 * x.w + x0) * c, (y1 * x.w + x1) * c);
            let o = (oy * ow + ox) * c;
            for ch in 0..c {
                let top = x.d[a + ch] * (1.0 - fx) + x.d[b + ch] * fx;
                let bot = x.d[cc + ch] * (1.0 - fx) + x.d[d + ch] * fx;
                y.d[o + ch] = top * (1.0 - fy) + bot * fy;
            }
        }
    }
    y
}

fn concat(a: &Img, b: &Img) -> Img {
    let mut y = Img::new(a.h, a.w, a.c + b.c);
    for px in 0..a.h * a.w {
        y.d[px * y.c..px * y.c + a.c].copy_from_slice(&a.d[px * a.c..(px + 1) * a.c]);
        y.d[px * y.c + a.c..(px + 1) * y.c].copy_from_slice(&b.d[px * b.c..(px + 1) * b.c]);
    }
    y
}

// ------------------------------------------------------------------ mel spectrogram (mel.js, f64)
fn hz_to_mel(f: f64) -> f64 {
    let (fsp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let (min_log_mel, logstep) = (min_log_hz / fsp, (6.4f64).ln() / 27.0);
    if f >= min_log_hz { min_log_mel + (f / min_log_hz).ln() / logstep } else { f / fsp }
}
fn mel_to_hz(m: f64) -> f64 {
    let (fsp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let (min_log_mel, logstep) = (min_log_hz / fsp, (6.4f64).ln() / 27.0);
    if m >= min_log_mel { min_log_hz * (logstep * (m - min_log_mel)).exp() } else { fsp * m }
}

struct MelTables { fb: Vec<f32>, win: Vec<f64>, cos: Vec<f64>, sin: Vec<f64> }

fn mel_tables() -> MelTables {
    let fft: Vec<f64> = (0..N_BINS).map(|k| (k as f64 * 16000.0) / N_FFT as f64).collect();
    let (m_min, m_max) = (hz_to_mel(55.0), hz_to_mel(7600.0));
    let pts: Vec<f64> = (0..N_MELS + 2).map(|i| mel_to_hz(m_min + ((m_max - m_min) * i as f64) / (N_MELS + 1) as f64)).collect();
    let mut fb = vec![0f32; N_MELS * N_BINS];
    for m in 0..N_MELS {
        let (lo, c, hi) = (pts[m], pts[m + 1], pts[m + 2]);
        let enorm = 2.0 / (hi - lo);
        for k in 0..N_BINS {
            let w = ((fft[k] - lo) / (c - lo)).min((hi - fft[k]) / (hi - c)).max(0.0);
            fb[m * N_BINS + k] = (w * enorm) as f32; // JS stores the filterbank in a Float32Array
        }
    }
    let win = (0..N_FFT).map(|i| 0.5 - 0.5 * ((2.0 * core::f64::consts::PI * i as f64) / N_FFT as f64).cos()).collect();
    let cos = (0..N_FFT).map(|i| ((2.0 * core::f64::consts::PI * i as f64) / N_FFT as f64).cos()).collect();
    let sin = (0..N_FFT).map(|i| -((2.0 * core::f64::consts::PI * i as f64) / N_FFT as f64).sin()).collect();
    MelTables { fb, win, cos, sin }
}

/// Mixed-radix (2, 5) recursive FFT, same order of operations as mel.js.
#[allow(clippy::too_many_arguments)]
fn fft_rec(t: &MelTables, re: &[f64], im: &[f64], off: usize, stride: usize, len: usize, o_re: &mut [f64], o_im: &mut [f64], o_off: usize) {
    if len == 1 { o_re[o_off] = re[off]; o_im[o_off] = im[off]; return; }
    let p = if len % 2 == 0 { 2 } else { 5 };
    let m = len / p;
    for r in 0..p { fft_rec(t, re, im, off + r * stride, stride * p, m, o_re, o_im, o_off + r * m); }
    let mut t_re = [0f64; 5];
    let mut t_im = [0f64; 5];
    let n = N_FFT;
    let step = n / len;
    for k in 0..m {
        for r in 0..p {
            let tw = (r * k * step) % n;
            let (xr, xi) = (o_re[o_off + r * m + k], o_im[o_off + r * m + k]);
            t_re[r] = xr * t.cos[tw] - xi * t.sin[tw];
            t_im[r] = xr * t.sin[tw] + xi * t.cos[tw];
        }
        for q in 0..p {
            let (mut sr, mut si) = (0.0, 0.0);
            for r in 0..p {
                let tw = (r * q * m * step) % n;
                sr += t_re[r] * t.cos[tw] - t_im[r] * t.sin[tw];
                si += t_re[r] * t.sin[tw] + t_im[r] * t.cos[tw];
            }
            o_re[o_off + q * m + k] = sr;
            o_im[o_off + q * m + k] = si;
        }
    }
}

/// index.html resampleLinear (24 kHz -> 16 kHz), JS doubles stored as f32.
fn resample_linear(src: &[f32], from: f64, to: f64) -> Vec<f32> {
    let out_len = ((src.len() as f64 * to / from).round() as usize).max(1);
    let ratio = from / to;
    (0..out_len)
        .map(|i| {
            let pos = i as f64 * ratio;
            let idx = pos.floor() as usize;
            let frac = pos - idx as f64;
            let a = *src.get(idx).unwrap_or(&0.0) as f64;
            let b = src[(idx + 1).min(src.len() - 1)] as f64;
            (a * (1.0 - frac) + b * frac) as f32
        })
        .collect()
}

pub struct Lip {
    convs: Vec<ConvW>,
    tables: MelTables,
    mel: Vec<f32>, // [80][T]
    mel_t: usize,
    pub starts: Vec<usize>,
    pub face_rgba: Vec<u8>,
    pub out_rgba: Vec<u8>,
    alpha: Vec<u8>,
    pub pcm: Vec<f32>,
}

impl Lip {
    pub fn new() -> Lip {
        let mut alpha = vec![0u8; FACE * FACE];
        let (cx, cy, rx, ry) = (47.5f64, 49.0f64, 43.5f64, 43.5f64);
        for y in 0..FACE {
            let dy = ((y as f64 - cy) / ry).abs();
            let dy4 = dy * dy * dy * dy;
            for x in 0..FACE {
                let dx = ((x as f64 - cx) / rx).abs();
                let r = (dx * dx * dx * dx + dy4).powf(0.25);
                let a = if r <= 0.86 { 1.0 } else if r >= 1.0 { 0.0 } else { (1.0 - r) / 0.14 };
                alpha[y * FACE + x] = js_round(a * a * (3.0 - 2.0 * a) * 255.0) as u8;
            }
        }
        Lip {
            convs: load(), tables: mel_tables(), mel: vec![], mel_t: 0, starts: vec![],
            face_rgba: vec![0; FACE * FACE * 4], out_rgba: vec![0; FACE * FACE * 4], alpha, pcm: vec![],
        }
    }

    /// Mel spectrogram of the sentence audio (24 kHz) and the per-video-frame window starts.
    pub fn set_audio(&mut self, pcm24k: &[f32], fps: f64) -> usize {
        let wav = resample_linear(pcm24k, 24000.0, 16000.0);
        let n = wav.len();
        let pad = N_FFT / 2;
        let mut padded = vec![0f32; n + 2 * pad];
        for i in 0..n {
            // pre-emphasis in f64 then stored as f32, like the JS Float32Array
            padded[pad + i] = (wav[i] as f64 - if i > 0 { 0.97 * wav[i - 1] as f64 } else { 0.0 }) as f32;
        }
        let t_frames = 1 + (padded.len() - N_FFT) / HOP;
        let t = &self.tables;
        let (mut re, mut im) = (vec![0f64; N_FFT], vec![0f64; N_FFT]);
        let (mut o_re, mut o_im) = (vec![0f64; N_FFT], vec![0f64; N_FFT]);
        let mut mag = vec![0f64; N_BINS];
        self.mel = vec![0f32; N_MELS * t_frames];
        let min_level = ((-100.0f64 / 20.0) * (10.0f64).ln()).exp();
        for f in 0..t_frames {
            let s = f * HOP;
            for i in 0..N_FFT { re[i] = padded[s + i] as f64 * t.win[i]; im[i] = 0.0; }
            fft_rec(t, &re, &im, 0, 1, N_FFT, &mut o_re, &mut o_im, 0);
            for k in 0..N_BINS { mag[k] = o_re[k].hypot(o_im[k]); }
            for m in 0..N_MELS {
                let row = &t.fb[m * N_BINS..(m + 1) * N_BINS];
                let mut v = 0.0f64;
                for k in 0..N_BINS { v += row[k] as f64 * mag[k]; }
                let db = 20.0 * v.max(min_level).log10() - 20.0;
                let norm = 8.0 * ((db + 100.0) / 100.0) - 4.0;
                self.mel[m * t_frames + f] = norm.clamp(-4.0, 4.0) as f32;
            }
        }
        self.mel_t = t_frames;
        // melChunkStarts
        self.starts.clear();
        let mult = 80.0 / fps;
        let mut i = 0usize;
        loop {
            let s = (i as f64 * mult).floor() as usize;
            if s + MEL_STEP > t_frames { self.starts.push(t_frames.saturating_sub(MEL_STEP)); break; }
            self.starts.push(s);
            i += 1;
        }
        self.starts.len()
    }

    /// Run the net for video frame `idx` on `face_rgba`; writes RGBA (with feathered alpha) to `out_rgba`.
    pub fn run(&mut self, idx: usize) {
        let idx = idx.min(self.starts.len().saturating_sub(1));
        let start = *self.starts.get(idx).unwrap_or(&0);
        // mel chunk [80 x 16] as an 80x16x1 image
        let mut mel = Img::new(N_MELS, MEL_STEP, 1);
        for m in 0..N_MELS {
            for j in 0..MEL_STEP {
                mel.d[m * MEL_STEP + j] = *self.mel.get(m * self.mel_t + start + j).unwrap_or(&0.0);
            }
        }
        // face: 6 channels [masked b,g,r | b,g,r], lower half masked
        let mut face = Img::new(FACE, FACE, 6);
        for p in 0..FACE * FACE {
            let (r, g, b) = (self.face_rgba[p * 4] as f32 / 255.0, self.face_rgba[p * 4 + 1] as f32 / 255.0, self.face_rgba[p * 4 + 2] as f32 / 255.0);
            let masked = p / FACE >= FACE / 2;
            let o = &mut face.d[p * 6..p * 6 + 6];
            if !masked { o[0] = b; o[1] = g; o[2] = r; }
            o[3] = b; o[4] = g; o[5] = r;
        }
        let c = &self.convs;
        // audio encoder: 8 convs -> 1x1x96
        let mut a = mel;
        for cw in &c[0..8] { a = conv(&a, cw); }
        // face encoder
        let e0 = conv(&face, &c[8]);
        let e1 = conv(&conv(&e0, &c[9]), &c[10]);
        let e2 = conv(&conv(&e1, &c[11]), &c[12]);
        let e3 = conv(&conv(&e2, &c[13]), &c[14]);
        let e4 = conv(&conv(&e3, &c[15]), &c[16]);
        // broadcast the audio vector to 6x6 and fuse
        let mut ab = Img::new(e4.h, e4.w, a.c);
        for px in 0..e4.h * e4.w { ab.d[px * a.c..(px + 1) * a.c].copy_from_slice(&a.d[..a.c]); }
        let mut x = conv(&concat(&e4, &ab), &c[17]);
        x = conv(&conv(&x, &c[18]), &c[19]);
        // decoder: up2, concat skip, (dw, pw) x 2
        let mut ci = 20;
        for skip in [&e3, &e2, &e1] {
            x = concat(&up2(&x), skip);
            for _ in 0..2 { x = conv(&conv(&x, &c[ci]), &c[ci + 1]); ci += 2; }
        }
        x = concat(&up2(&x), &e0);
        x = conv(&x, &c[ci]);
        x = conv(&x, &c[ci + 1]);
        x = conv(&x, &c[ci + 2]); // 16 -> 3, no ReLU
        debug_assert_eq!(ci + 3, c.len());
        // sigmoid, BGR -> RGBA with the feathered mask
        for p in 0..FACE * FACE {
            let px = &x.d[p * 3..p * 3 + 3];
            let to8 = |v: f32| -> u8 { js_round(((1.0 / (1.0 + fast_exp(-v))) * 255.0) as f64).clamp(0.0, 255.0) as u8 };
            self.out_rgba[p * 4] = to8(px[2]);
            self.out_rgba[p * 4 + 1] = to8(px[1]);
            self.out_rgba[p * 4 + 2] = to8(px[0]);
            self.out_rgba[p * 4 + 3] = self.alpha[p];
        }
    }

    pub fn mel_debug(&self) -> (&[f32], usize) { (&self.mel, self.mel_t) }

    /// Raw network output (sigmoid, NCHW BGR) for verification.
    pub fn run_raw(&mut self, idx: usize) -> Vec<f32> {
        self.run(idx);
        self.out_rgba.chunks_exact(4).flat_map(|p| [p[2] as f32, p[1] as f32, p[0] as f32]).collect()
    }
}

/// JS Math.round (half up).
fn js_round(v: f64) -> f64 { (v + 0.5).floor() }
