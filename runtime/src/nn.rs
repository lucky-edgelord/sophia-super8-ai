//! Shared neural-net kernels. Plain loops written so LLVM vectorizes them to wasm simd128
//! (contiguous inner loops over the output dimension).

use libm::{erff, sqrtf};

/// exp(x) for f32, branch-free so loops over it vectorize (max rel. error ~2e-7 on [-87, 88]).
#[inline(always)]
pub fn fast_exp(x: f32) -> f32 {
    const LOG2E: f32 = core::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23: adding it rounds to an integer in the low mantissa bits
    let x = x.max(-87.0).min(88.0);
    let kf = x * LOG2E + MAGIC;
    let n = kf - MAGIC;
    let ki = (kf.to_bits() as i32).wrapping_sub(MAGIC.to_bits() as i32);
    let r = x - n * LN2_HI - n * LN2_LO;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * (0.008_333_334 + r * 0.001_388_889)))));
    p * f32::from_bits(((ki + 127) << 23) as u32)
}

/// y[t][n] (+)= sum_k x[t][k] * w[k][n]   (w is K x N, row-major: "x @ W")
/// Register-blocked: 4 rows x 8 columns of partial sums stay in registers across the k loop.
#[inline]
pub fn matmul(x: &[f32], t: usize, k: usize, w: &[f32], n: usize, y: &mut [f32], accumulate: bool) {
    debug_assert!(x.len() >= t * k && w.len() >= k * n && y.len() >= t * n);
    let n8 = n / 8 * 8;
    let mut r0 = 0;
    while r0 + 4 <= t {
        let mut c0 = 0;
        while c0 < n8 {
            let mut acc = [[0f32; 8]; 4];
            if accumulate {
                for i in 0..4 { acc[i].copy_from_slice(&y[(r0 + i) * n + c0..(r0 + i) * n + c0 + 8]); }
            }
            let (x0, x1, x2, x3) = (&x[r0 * k..], &x[(r0 + 1) * k..], &x[(r0 + 2) * k..], &x[(r0 + 3) * k..]);
            for kk in 0..k {
                let wr: &[f32; 8] = w[kk * n + c0..kk * n + c0 + 8].try_into().unwrap();
                let (a0, a1, a2, a3) = (x0[kk], x1[kk], x2[kk], x3[kk]);
                for j in 0..8 {
                    acc[0][j] += a0 * wr[j];
                    acc[1][j] += a1 * wr[j];
                    acc[2][j] += a2 * wr[j];
                    acc[3][j] += a3 * wr[j];
                }
            }
            for i in 0..4 { y[(r0 + i) * n + c0..(r0 + i) * n + c0 + 8].copy_from_slice(&acc[i]); }
            c0 += 8;
        }
        if n8 < n { matmul_tail(x, r0, r0 + 4, k, w, n, n8, y, accumulate); }
        r0 += 4;
    }
    for r in r0..t {
        let mut c0 = 0;
        while c0 < n8 {
            let mut acc = [0f32; 8];
            if accumulate { acc.copy_from_slice(&y[r * n + c0..r * n + c0 + 8]); }
            let xr = &x[r * k..(r + 1) * k];
            for (kk, &a) in xr.iter().enumerate() {
                let wr: &[f32; 8] = w[kk * n + c0..kk * n + c0 + 8].try_into().unwrap();
                for j in 0..8 { acc[j] += a * wr[j]; }
            }
            y[r * n + c0..r * n + c0 + 8].copy_from_slice(&acc);
            c0 += 8;
        }
        if n8 < n { matmul_tail(x, r, r + 1, k, w, n, n8, y, accumulate); }
    }
}

/// Columns c0..n for rows r_lo..r_hi (n not a multiple of 8).
#[inline(never)]
fn matmul_tail(x: &[f32], r_lo: usize, r_hi: usize, k: usize, w: &[f32], n: usize, c0: usize, y: &mut [f32], accumulate: bool) {
    let mut c0 = c0;
    if n - c0 >= 4 {
        for r in r_lo..r_hi {
            let mut acc = [0f32; 4];
            if accumulate { acc.copy_from_slice(&y[r * n + c0..r * n + c0 + 4]); }
            for kk in 0..k {
                let a = x[r * k + kk];
                let wr: &[f32; 4] = w[kk * n + c0..kk * n + c0 + 4].try_into().unwrap();
                for j in 0..4 { acc[j] += a * wr[j]; }
            }
            y[r * n + c0..r * n + c0 + 4].copy_from_slice(&acc);
        }
        c0 += 4;
    }
    for r in r_lo..r_hi {
        for c in c0..n {
            let mut s = if accumulate { y[r * n + c] } else { 0.0 };
            for kk in 0..k { s += x[r * k + kk] * w[kk * n + c]; }
            y[r * n + c] = s;
        }
    }
}

/// y[t][n] = b[n] + sum_k x[t][k] * w[k][n]
#[inline]
pub fn linear(x: &[f32], t: usize, k: usize, w: &[f32], b: &[f32], n: usize, y: &mut [f32]) {
    for r in 0..t {
        y[r * n..(r + 1) * n].copy_from_slice(&b[..n]);
    }
    matmul(x, t, k, w, n, y, true);
}

/// Row-wise LayerNorm, optional affine.
pub fn layer_norm(x: &[f32], t: usize, n: usize, w: Option<(&[f32], &[f32])>, eps: f32, y: &mut [f32]) {
    for r in 0..t {
        let xr = &x[r * n..(r + 1) * n];
        let mean = xr.iter().sum::<f32>() / n as f32;
        let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
        let inv = 1.0 / sqrtf(var + eps);
        let yr = &mut y[r * n..(r + 1) * n];
        match w {
            Some((g, b)) => {
                for i in 0..n {
                    yr[i] = (xr[i] - mean) * inv * g[i] + b[i];
                }
            }
            None => {
                for i in 0..n {
                    yr[i] = (xr[i] - mean) * inv;
                }
            }
        }
    }
}

#[inline]
pub fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + erff(x * core::f32::consts::FRAC_1_SQRT_2))
}

#[inline]
pub fn gelu_tanh(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // sqrt(2/pi)
    // 0.5*(1+tanh(u)) == sigmoid(2u)
    let u = C * (x + 0.044715 * x * x * x);
    x / (1.0 + fast_exp(-2.0 * u))
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + fast_exp(-x))
}

#[inline]
pub fn elu(x: f32) -> f32 {
    let e = fast_exp(x.min(0.0)) - 1.0;
    if x > 0.0 { x } else { e }
}

/// cos/sin table for one position: cs[2i] = cos(f_i*pos), cs[2i+1] = sin(f_i*pos).
pub fn rope_table(pos: f32, inv_freq: &[f32], cs: &mut [f32]) {
    for (i, &f) in inv_freq.iter().enumerate() {
        let a = f * pos;
        cs[2 * i] = libm::cosf(a);
        cs[2 * i + 1] = libm::sinf(a);
    }
}

/// RoPE on one head vector (interleaved pairs) with a precomputed table from `rope_table`.
#[inline]
pub fn rope_apply(v: &mut [f32], cs: &[f32]) {
    for i in 0..v.len() / 2 {
        let (c, s) = (cs[2 * i], cs[2 * i + 1]);
        let (r, im) = (v[2 * i], v[2 * i + 1]);
        v[2 * i] = r * c - im * s;
        v[2 * i + 1] = r * s + im * c;
    }
}

pub fn rope_inv_freq(d: usize, max_period: f32) -> Vec<f32> {
    let k = -libm::logf(max_period) * 2.0 / d as f32;
    (0..d / 2).map(|i| libm::expf(i as f32 * k)).collect()
}

/// In-place softmax over `s`.
#[inline]
pub fn softmax(s: &mut [f32]) {
    let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in s.iter_mut() {
        *v = fast_exp(*v - m);
        sum += *v;
    }
    let inv = 1.0 / sum;
    s.iter_mut().for_each(|v| *v *= inv);
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    // 4 independent accumulators so LLVM can keep it in one f32x4
    let mut acc = [0.0f32; 4];
    let n4 = a.len() / 4 * 4;
    for i in (0..n4).step_by(4) {
        for j in 0..4 {
            acc[j] += a[i + j] * b[i + j];
        }
    }
    let mut s = acc[0] + acc[1] + acc[2] + acc[3];
    for i in n4..a.len() {
        s += a[i] * b[i];
    }
    s
}

/// y += a * x
#[inline]
pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    for (yv, &xv) in y.iter_mut().zip(x) {
        *yv += a * xv;
    }
}
