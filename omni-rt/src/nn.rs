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
/// On wasm32 the block kernel uses explicit simd128 (fused multiply-add with relaxed-simd).
#[inline]
pub fn matmul(x: &[f32], t: usize, k: usize, w: &[f32], n: usize, y: &mut [f32], accumulate: bool) {
    assert!(x.len() >= (t.max(1) - 1) * k + k.min(x.len()) && w.len() >= k * n && y.len() >= t * n);
    assert!(t == 0 || x.len() >= t * k);
    let n8 = n / 8 * 8;
    let mut r0 = 0;
    while r0 + 4 <= t {
        let mut c0 = 0;
        while c0 < n8 {
            // SAFETY: bounds asserted above (rows r0..r0+4 < t, columns c0..c0+8 <= n, kk < k)
            unsafe { block_4x8(x.as_ptr().add(r0 * k), k, w.as_ptr().add(c0), n, y.as_mut_ptr().add(r0 * n + c0), accumulate) };
            c0 += 8;
        }
        if n8 < n { matmul_tail(x, r0, r0 + 4, k, w, n, n8, y, accumulate); }
        r0 += 4;
    }
    for r in r0..t {
        let mut c0 = 0;
        while c0 < n8 {
            unsafe { block_1x8(x.as_ptr().add(r * k), k, w.as_ptr().add(c0), n, y.as_mut_ptr().add(r * n + c0), accumulate) };
            c0 += 8;
        }
        if n8 < n { matmul_tail(x, r, r + 1, k, w, n, n8, y, accumulate); }
    }
}

#[cfg(target_arch = "wasm32")]
mod simd {
    pub use core::arch::wasm32::*;
    #[inline(always)]
    pub fn madd(a: v128, b: v128, c: v128) -> v128 {
        #[cfg(target_feature = "relaxed-simd")]
        { f32x4_relaxed_madd(a, b, c) }
        #[cfg(not(target_feature = "relaxed-simd"))]
        { f32x4_add(f32x4_mul(a, b), c) }
    }
}

/// 4 rows (stride k) x 8 columns (stride n) block.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
unsafe fn block_4x8(x: *const f32, k: usize, w: *const f32, n: usize, y: *mut f32, acc_in: bool) {
    use simd::*;
    let ld = |p: *const f32| v128_load(p as *const v128);
    let z = f32x4_splat(0.0);
    let (mut a00, mut a01, mut a10, mut a11, mut a20, mut a21, mut a30, mut a31) = if acc_in {
        (ld(y), ld(y.add(4)), ld(y.add(n)), ld(y.add(n + 4)), ld(y.add(2 * n)), ld(y.add(2 * n + 4)), ld(y.add(3 * n)), ld(y.add(3 * n + 4)))
    } else { (z, z, z, z, z, z, z, z) };
    let (x0, x1, x2, x3) = (x, x.add(k), x.add(2 * k), x.add(3 * k));
    for kk in 0..k {
        let wp = w.add(kk * n);
        let (w0, w1) = (ld(wp), ld(wp.add(4)));
        let s0 = f32x4_splat(*x0.add(kk));
        let s1 = f32x4_splat(*x1.add(kk));
        let s2 = f32x4_splat(*x2.add(kk));
        let s3 = f32x4_splat(*x3.add(kk));
        a00 = madd(s0, w0, a00); a01 = madd(s0, w1, a01);
        a10 = madd(s1, w0, a10); a11 = madd(s1, w1, a11);
        a20 = madd(s2, w0, a20); a21 = madd(s2, w1, a21);
        a30 = madd(s3, w0, a30); a31 = madd(s3, w1, a31);
    }
    let st = |p: *mut f32, v: v128| v128_store(p as *mut v128, v);
    st(y, a00); st(y.add(4), a01);
    st(y.add(n), a10); st(y.add(n + 4), a11);
    st(y.add(2 * n), a20); st(y.add(2 * n + 4), a21);
    st(y.add(3 * n), a30); st(y.add(3 * n + 4), a31);
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
unsafe fn block_1x8(x: *const f32, k: usize, w: *const f32, n: usize, y: *mut f32, acc_in: bool) {
    use simd::*;
    let ld = |p: *const f32| v128_load(p as *const v128);
    let (mut a0, mut a1) = if acc_in { (ld(y), ld(y.add(4))) } else { (f32x4_splat(0.0), f32x4_splat(0.0)) };
    for kk in 0..k {
        let wp = w.add(kk * n);
        let s = f32x4_splat(*x.add(kk));
        a0 = madd(s, ld(wp), a0);
        a1 = madd(s, ld(wp.add(4)), a1);
    }
    v128_store(y as *mut v128, a0);
    v128_store(y.add(4) as *mut v128, a1);
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
unsafe fn block_4x8(x: *const f32, k: usize, w: *const f32, n: usize, y: *mut f32, acc_in: bool) {
    let mut acc = [[0f32; 8]; 4];
    if acc_in { for i in 0..4 { for j in 0..8 { acc[i][j] = *y.add(i * n + j); } } }
    for kk in 0..k {
        let wr = core::slice::from_raw_parts(w.add(kk * n), 8);
        let a = [*x.add(kk), *x.add(k + kk), *x.add(2 * k + kk), *x.add(3 * k + kk)];
        for i in 0..4 { for j in 0..8 { acc[i][j] += a[i] * wr[j]; } }
    }
    for i in 0..4 { for j in 0..8 { *y.add(i * n + j) = acc[i][j]; } }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
unsafe fn block_1x8(x: *const f32, k: usize, w: *const f32, n: usize, y: *mut f32, acc_in: bool) {
    let mut acc = [0f32; 8];
    if acc_in { for j in 0..8 { acc[j] = *y.add(j); } }
    for kk in 0..k {
        let a = *x.add(kk);
        let wr = core::slice::from_raw_parts(w.add(kk * n), 8);
        for j in 0..8 { acc[j] += a * wr[j]; }
    }
    for j in 0..8 { *y.add(j) = acc[j]; }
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
