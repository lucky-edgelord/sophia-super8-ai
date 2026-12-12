//! int8 x int8 matrix products on panel-packed weights (see store::Q8).
//! Activations are quantised on the fly to 7 bits (-63..63) per block of 32 and stored offset by +64
//! (1..127): exactly what WebAssembly relaxed SIMD's i8 x i7 dot product takes. The offset is undone with
//! the per-block weight sums. Relaxed SIMD, plain SIMD and native builds compute the same integers.
use crate::store::Q8;

pub struct QAct {
    pub m: usize,
    pub k: usize,
    pub u: Vec<u8>,  // m x k, value + 64
    pub s: Vec<f32>, // m x k/32
}

impl QAct {
    pub fn new() -> QAct { QAct { m: 0, k: 0, u: vec![], s: vec![] } }

    pub fn quantize(&mut self, x: &[f32], m: usize, k: usize) {
        self.m = m;
        self.k = k;
        self.u.resize(m * k, 64);
        self.s.resize(m * k / 32, 0.0);
        for (bi, blk) in x[..m * k].chunks_exact(32).enumerate() {
            let amax = blk.iter().fold(0f32, |a, &v| a.max(v.abs()));
            let s = amax / 63.0;
            self.s[bi] = s;
            let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
            let u = &mut self.u[bi * 32..bi * 32 + 32];
            for j in 0..32 {
                let v = blk[j] * inv;
                // round half away from zero without libm
                let r = if v >= 0.0 { (v + 0.5) as i32 } else { -((-v + 0.5) as i32) };
                u[j] = (r + 64) as u8;
            }
        }
    }
}

/// y[m][n] = sum_k x[m][k] * w[n][k] (+ bias[n]) for n in [n0, n1) (multiples of 4)
pub fn qmatmul_range(x: &QAct, w: &Q8, bias: Option<&[f32]>, y: &mut [f32], ldy: usize, n0: usize, n1: usize) {
    assert_eq!(x.k, w.k);
    assert!(n0 % 4 == 0 && n1 % 4 == 0);
    assert!(y.len() >= (x.m - 1) * ldy + n1);
    let yp = crate::par::SyncPtr(y.as_mut_ptr());
    let ylen = y.len();
    crate::par::par_ranges((n1 - n0) / 4, 8, &|a, b| {
        let y = unsafe { core::slice::from_raw_parts_mut(yp.get(), ylen) };
        serial(x, w, bias, y, ldy, n0 + 4 * a, n0 + 4 * b);
    });
}

fn serial(x: &QAct, w: &Q8, bias: Option<&[f32]>, y: &mut [f32], ldy: usize, n0: usize, n1: usize) {
    let mut m0 = 0;
    while m0 < x.m {
        let rows = (x.m - m0).min(2);
        for g in n0 / 4..n1 / 4 {
            if rows == 2 {
                let r = unsafe { imp::panel::<2>(w, g, x, m0) };
                for rr in 0..2 { for i in 0..4 { y[(m0 + rr) * ldy + 4 * g + i] = r[rr][i] + bias.map_or(0.0, |b| b[4 * g + i]); } }
            } else {
                let r = unsafe { imp::panel::<1>(w, g, x, m0) };
                for i in 0..4 { y[m0 * ldy + 4 * g + i] = r[0][i] + bias.map_or(0.0, |b| b[4 * g + i]); }
            }
        }
        m0 += rows;
    }
}

pub fn qmatmul(x: &QAct, w: &Q8, bias: Option<&[f32]>, y: &mut [f32]) {
    qmatmul_range(x, w, bias, y, w.n, 0, w.n);
}

#[cfg(target_arch = "wasm32")]
mod imp {
    use super::*;
    use core::arch::wasm32::*;

    // 32-wide dot of one weight row (two halves) with activations, as 4 partial i32 lanes
    #[cfg(target_feature = "relaxed-simd")]
    #[inline(always)]
    fn d32(w0: v128, w1: v128, u0: v128, u1: v128) -> v128 {
        i32x4_relaxed_dot_i8x16_i7x16_add(w1, u1, i32x4_relaxed_dot_i8x16_i7x16_add(w0, u0, i32x4_splat(0)))
    }
    #[cfg(not(target_feature = "relaxed-simd"))]
    #[inline(always)]
    fn d32(w0: v128, w1: v128, u0: v128, u1: v128) -> v128 {
        i32x4_add(
            i32x4_add(i32x4_dot_i16x8(i16x8_extend_low_i8x16(w0), u16x8_extend_low_u8x16(u0)), i32x4_dot_i16x8(i16x8_extend_high_i8x16(w0), u16x8_extend_high_u8x16(u0))),
            i32x4_add(i32x4_dot_i16x8(i16x8_extend_low_i8x16(w1), u16x8_extend_low_u8x16(u1)), i32x4_dot_i16x8(i16x8_extend_high_i8x16(w1), u16x8_extend_high_u8x16(u1))),
        )
    }
    // [sum a, sum b, sum c, sum d]
    #[inline(always)]
    fn reduce4(a: v128, b: v128, c: v128, d: v128) -> v128 {
        let t0 = i32x4_add(i32x4_shuffle::<0, 4, 1, 5>(a, b), i32x4_shuffle::<2, 6, 3, 7>(a, b));
        let t1 = i32x4_add(i32x4_shuffle::<0, 4, 1, 5>(c, d), i32x4_shuffle::<2, 6, 3, 7>(c, d));
        i32x4_add(i32x4_shuffle::<0, 1, 4, 5>(t0, t1), i32x4_shuffle::<2, 3, 6, 7>(t0, t1))
    }

    #[inline(always)]
    pub unsafe fn panel<const R: usize>(w: &Q8, g: usize, x: &QAct, m0: usize) -> [[f32; 4]; R] {
        let k = w.k;
        let nb = k / 32;
        let wp = w.p.as_ptr().add(g * nb * 128);
        let sp = w.ps.as_ptr().add(g * nb * 4);
        let cp = w.pc.as_ptr().add(g * nb * 4);
        let mut acc = [f32x4_splat(0.0); R];
        for b in 0..nb {
            let q = wp.add(b * 128);
            let l = |o: usize| v128_load(q.add(o) as *const v128);
            let (a0, a1, b0, b1, c0, c1, e0, e1) = (l(0), l(16), l(32), l(48), l(64), l(80), l(96), l(112));
            let sc = v128_load(sp.add(b * 4) as *const v128);
            let co = v128_load(cp.add(b * 4) as *const v128);
            for r in 0..R {
                let u = x.u.as_ptr().add((m0 + r) * k + b * 32);
                let (u0, u1) = (v128_load(u as *const v128), v128_load(u.add(16) as *const v128));
                let d = i32x4_add(reduce4(d32(a0, a1, u0, u1), d32(b0, b1, u0, u1), d32(c0, c1, u0, u1), d32(e0, e1, u0, u1)), co);
                let s = f32x4_mul(sc, f32x4_splat(*x.s.get_unchecked((m0 + r) * nb + b)));
                acc[r] = f32x4_add(acc[r], f32x4_mul(f32x4_convert_i32x4(d), s));
            }
        }
        let mut out = [[0f32; 4]; R];
        for r in 0..R {
            out[r] = [f32x4_extract_lane::<0>(acc[r]), f32x4_extract_lane::<1>(acc[r]), f32x4_extract_lane::<2>(acc[r]), f32x4_extract_lane::<3>(acc[r])];
        }
        out
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    use super::*;
    #[inline(always)]
    pub unsafe fn panel<const R: usize>(w: &Q8, g: usize, x: &QAct, m0: usize) -> [[f32; 4]; R] {
        let k = w.k;
        let nb = k / 32;
        let mut out = [[0f32; 4]; R];
        for r in 0..R {
            for b in 0..nb {
                let u = &x.u[(m0 + r) * k + b * 32..(m0 + r) * k + b * 32 + 32];
                let xs = x.s[(m0 + r) * nb + b];
                for i in 0..4 {
                    let o = ((g * nb + b) * 4 + i) * 32;
                    let wq = &w.p[o..o + 32];
                    let mut d = w.pc[(g * nb + b) * 4 + i];
                    for j in 0..32 { d += wq[j] as i32 * u[j] as i32; }
                    out[r][i] += d as f32 * (w.ps[(g * nb + b) * 4 + i] * xs);
                }
            }
        }
        out
    }
}

/// Dequantise one weight row (e.g. an embedding row).
pub fn row(w: &Q8, n: usize, out: &mut [f32]) {
    let nb = w.k / 32;
    let (g, i) = (n / 4, n % 4);
    for b in 0..nb {
        let s = w.ps[(g * nb + b) * 4 + i];
        let o = ((g * nb + b) * 4 + i) * 32;
        for j in 0..32 { out[b * 32 + j] = w.p[o + j] as f32 * s; }
    }
}
