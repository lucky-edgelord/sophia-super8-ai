//! SNAC 24 kHz decoder: 3 codebooks (12/23/47 Hz) -> 768-d latent (47 Hz) -> 24 kHz audio.
//! Activations are time-major [t][c] so 1x1 and transposed convolutions are plain matmuls.
use crate::par::{par_ranges, SyncPtr};
use crate::q8::{qmatmul, QAct};
use crate::store::Q8;

/// Quantise a row-major [n][k] float matrix to int8 panels (k multiple of 32, n multiple of 4).
fn q8_of(w: &[f32], n: usize, k: usize) -> Q8 {
    let mut q = vec![0i8; n * k];
    let mut sc = vec![0f32; n * k / 32];
    for (b, blk) in w.chunks_exact(32).enumerate() {
        let amax = blk.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let s = amax / 127.0;
        sc[b] = s;
        let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
        for j in 0..32 { q[b * 32 + j] = (blk[j] * inv).round().clamp(-127.0, 127.0) as i8; }
    }
    Q8::from_rows(n, k, q.leak(), &sc)
}

/// y (t x n) (+)= x (t x k) @ w (k x n), rows split across threads.
fn matmul(x: &[f32], t: usize, k: usize, w: &[f32], n: usize, y: &mut [f32], acc: bool) {
    let yp = SyncPtr(y.as_mut_ptr());
    par_ranges(t, 8, &|a, b| {
        let ys = unsafe { core::slice::from_raw_parts_mut(yp.get().add(a * n), (b - a) * n) };
        crate::nn::matmul(&x[a * k..b * k], b - a, k, w, n, ys, acc);
    });
}
use crate::store::Store;

struct Dw { w: Vec<f32>, b: Vec<f32>, c: usize, k: usize }            // depthwise, w [c][k]
struct Pw { w: Q8, b: Vec<f32>, cin: usize, cout: usize }             // 1x1, int8 [cout][cin]
struct Tr { w: Q8, b: Vec<f32>, cin: usize, cout: usize, k: usize, s: usize } // int8 [cout*k][cin]
struct Res { a1: Vec<f32>, dw: Dw, a2: Vec<f32>, pw: Pw, dil: usize }
struct Block { a: Vec<f32>, tr: Tr, noise: Q8, res: Vec<Res> }    // noise int8 [c][c]

pub struct Snac {
    cb: Vec<Vec<f32>>,      // [4096][8] x3
    outp: Vec<Vec<f32>>,    // [8][768] x3
    outb: Vec<Vec<f32>>,
    d0: Dw,
    d1: Pw,
    blocks: Vec<Block>,
    fa: Vec<f32>,
    fw: Vec<f32>,           // [64][7]
    fb: f32,
    rng: u64,
}

fn transpose(w: &[f32], r: usize, c: usize) -> Vec<f32> {
    let mut o = vec![0f32; r * c];
    for i in 0..r { for j in 0..c { o[j * r + i] = w[i * c + j]; } }
    o
}

/// sin(x)^2 = (1 - cos 2x) / 2, with a fast range-reduced cosine (abs error ~1e-6 on the result).
#[inline(always)]
fn sin2(x: f32) -> f32 {
    // reduce 2x to [-pi, pi]
    let y = 2.0 * x;
    let k = (y * (0.5 / core::f32::consts::PI) + if y >= 0.0 { 0.5 } else { -0.5 }) as i32 as f32;
    let r = y - k * (2.0 * core::f32::consts::PI);
    // cos on [-pi, pi]: fold to [0, pi/2] then minimax polynomial
    let a = r.abs();
    let (z, sign) = if a > core::f32::consts::FRAC_PI_2 { (core::f32::consts::PI - a, -1.0) } else { (a, 1.0) };
    let z2 = z * z;
    let c = 1.0 + z2 * (-0.5 + z2 * (0.041666638 + z2 * (-0.0013888378 + z2 * (2.4760495e-5 + z2 * -2.6051615e-7))));
    0.5 - 0.5 * sign * c
}

fn snake(x: &mut [f32], alpha: &[f32]) {
    let c = alpha.len();
    let inv: Vec<f32> = alpha.iter().map(|a| 1.0 / (a + 1e-9)).collect();
    let t = x.len() / c;
    let xp = SyncPtr(x.as_mut_ptr());
    par_ranges(t, 64, &|a, b| {
        let xs = unsafe { core::slice::from_raw_parts_mut(xp.get().add(a * c), (b - a) * c) };
        for row in xs.chunks_exact_mut(c) {
            for ch in 0..c { row[ch] += sin2(alpha[ch] * row[ch]) * inv[ch]; }
        }
    });
}

impl Snac {
    pub fn new(s: &Store) -> Snac {
        let n = |i: usize, f: &str| format!("d{i}.{f}");
        let dw = |i: usize| { let sh = s.shape(&n(i, "w")); Dw { w: s.f32(&n(i, "w")), b: s.f32(&n(i, "b")), c: sh[0], k: sh[2] } };
        let pw = |i: usize| {
            let sh = s.shape(&n(i, "w"));
            Pw { w: q8_of(&s.f32(&n(i, "w")), sh[0], sh[1]), b: s.f32(&n(i, "b")), cin: sh[1], cout: sh[0] }
        };
        let mut blocks = vec![];
        let mut i = 2;
        for st in [8usize, 8, 4, 2] {
            let a = s.f32(&n(i, "alpha"));
            let sh = s.shape(&n(i + 1, "w"));
            // [cin][cout*k] -> int8 [cout*k][cin]
            let tw = transpose(&s.f32(&n(i + 1, "w")), sh[0], sh[1] * sh[2]);
            let tr = Tr { w: q8_of(&tw, sh[1] * sh[2], sh[0]), b: s.f32(&n(i + 1, "b")), cin: sh[0], cout: sh[1], k: sh[2], s: st };
            let c = sh[1];
            let noise = q8_of(&s.f32(&n(i + 2, "noise")), c, c);
            i += 3;
            let mut res = vec![];
            for dil in [1usize, 3, 9] {
                res.push(Res { a1: s.f32(&n(i, "alpha")), dw: dw(i + 1), a2: s.f32(&n(i + 2, "alpha")), pw: pw(i + 3), dil });
                i += 4;
            }
            blocks.push(Block { a, tr, noise, res });
        }
        let fa = s.f32(&n(i, "alpha"));
        let fw = s.f32(&n(i + 1, "w"));
        let fb = s.f32(&n(i + 1, "b"))[0];
        Snac {
            cb: (0..3).map(|q| s.f32(&format!("vq{q}.codebook"))).collect(),
            outp: (0..3).map(|q| transpose(&s.f32(&format!("vq{q}.out")), 768, 8)).collect(),
            outb: (0..3).map(|q| s.f32(&format!("vq{q}.out_b"))).collect(),
            d0: dw(0), d1: pw(1), blocks, fa, fw, fb, rng: 0x9E3779B97F4A7C15,
        }
    }

    pub fn seed(&mut self, s: u64) { self.rng = s | 1; }

    fn randn(&mut self) -> f32 {
        let mut u = || { self.rng ^= self.rng << 13; self.rng ^= self.rng >> 7; self.rng ^= self.rng << 17; ((self.rng >> 11) as f64 + 0.5) / (1u64 << 53) as f64 };
        let (a, b) = (u(), u());
        ((-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()) as f32
    }

    fn depthwise(x: &[f32], t: usize, d: &Dw, dil: usize) -> Vec<f32> {
        let c = d.c;
        let pad = (d.k - 1) / 2 * dil;
        let mut y = vec![0f32; t * c];
        let yp = SyncPtr(y.as_mut_ptr());
        par_ranges(t, 64, &|ta, tb| for tt in ta..tb {
            let yo = unsafe { core::slice::from_raw_parts_mut(yp.get().add(tt * c), c) };
            yo.copy_from_slice(&d.b);
            for j in 0..d.k {
                let src = tt as isize + (j * dil) as isize - pad as isize;
                if src < 0 || src >= t as isize { continue; }
                let xi = &x[src as usize * c..(src as usize + 1) * c];
                for ch in 0..c { yo[ch] += d.w[ch * d.k + j] * xi[ch]; }
            }
        });
        y
    }

    fn pointwise(x: &[f32], t: usize, p: &Pw, qa: &mut QAct) -> Vec<f32> {
        let mut y = vec![0f32; t * p.cout];
        qa.quantize(x, t, p.cin);
        qmatmul(qa, &p.w, Some(&p.b), &mut y);
        y
    }

    /// codes: c0 [n], c1 [2n], c2 [4n]  ->  4n*512 samples at 24 kHz
    pub fn decode(&mut self, c0: &[usize], c1: &[usize], c2: &[usize], noise: bool) -> Vec<f32> {
        let t = c2.len();
        let mut z = vec![0f32; t * 768];
        for (q, (codes, st)) in [(c0, 4usize), (c1, 2), (c2, 1)].into_iter().enumerate() {
            for (j, &code) in codes.iter().enumerate() {
                let e = &self.cb[q][code * 8..code * 8 + 8];
                let mut v = self.outb[q].clone();
                matmul(e, 1, 8, &self.outp[q], 768, &mut v, true);
                for r in 0..st { let tt = j * st + r; for c in 0..768 { z[tt * 768 + c] += v[c]; } }
            }
        }
        let mut qa = QAct::new();
        let x = Self::depthwise(&z, t, &self.d0, 1);
        let mut x = Self::pointwise(&x, t, &self.d1, &mut qa);
        let mut t = t;
        for bi in 0..self.blocks.len() {
            let (cin, cout, k, s) = { let tr = &self.blocks[bi].tr; (tr.cin, tr.cout, tr.k, tr.s) };
            snake(&mut x, &self.blocks[bi].a);
            // transposed conv: out[ti*s - p + j] += sum_ci x[ti][ci] * w[ci][co][j]
            let p = (s + 1) / 2;
            let mut tmp = vec![0f32; t * cout * k];
            qa.quantize(&x, t, cin);
            qmatmul(&qa, &self.blocks[bi].tr.w, None, &mut tmp);
            let tn = t * s;
            let mut y = vec![0f32; tn * cout];
            for to in 0..tn { y[to * cout..(to + 1) * cout].copy_from_slice(&self.blocks[bi].tr.b); }
            for ti in 0..t {
                for j in 0..k {
                    let to = (ti * s + j) as isize - p as isize;
                    if to < 0 || to >= tn as isize { continue; }
                    let yo = &mut y[to as usize * cout..(to as usize + 1) * cout];
                    let src = &tmp[ti * cout * k..(ti + 1) * cout * k];
                    for co in 0..cout { yo[co] += src[co * k + j]; }
                }
            }
            t = tn;
            x = y;
            if noise {
                let mut h = vec![0f32; t * cout];
                qa.quantize(&x, t, cout);
                qmatmul(&qa, &self.blocks[bi].noise, None, &mut h);
                for tt in 0..t {
                    let r = self.randn();
                    for c in 0..cout { x[tt * cout + c] += r * h[tt * cout + c]; }
                }
            }
            for ri in 0..3 {
                let r = &self.blocks[bi].res[ri];
                let mut y = x.clone();
                snake(&mut y, &r.a1);
                let mut y = Self::depthwise(&y, t, &r.dw, r.dil);
                snake(&mut y, &r.a2);
                let y = Self::pointwise(&y, t, &r.pw, &mut qa);
                for i in 0..x.len() { x[i] += y[i]; }
            }
        }
        snake(&mut x, &self.fa);
        let c = self.fa.len();
        let mut out = vec![0f32; t];
        for tt in 0..t {
            let mut acc = self.fb;
            for j in 0..7 {
                let src = tt as isize + j as isize - 3;
                if src < 0 || src >= t as isize { continue; }
                let xi = &x[src as usize * c..(src as usize + 1) * c];
                for ch in 0..c { acc += self.fw[ch * 7 + j] * xi[ch]; }
            }
            out[tt] = acc.tanh();
        }
        out
    }
}
