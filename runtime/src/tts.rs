//! Pocket TTS 2M (Sophia's "Vera" voice) in plain Rust.
//!
//! Text -> SentencePiece ids -> LUT text embedding -> flow-LM transformer (KV cache kept in place,
//! primed with the Vera voice prompt) -> one pointwise flow-head step per 80 ms frame ->
//! streaming Mimi decoder (transformer + SEANet, all causal) -> 1920 samples @ 24 kHz per frame.
//! Matches the ONNX export to ~1e-5 (see examples/verify_tts.rs).

use crate::nn::*;
use crate::tok::Unigram;

#[cfg(feature = "prof")]
pub static mut PROF: [f64; 8] = [0.0; 8];
#[cfg(feature = "prof")]
macro_rules! prof { ($i:expr, $t:expr) => { unsafe { PROF[$i] += $t.elapsed().as_secs_f64() * 1000.0; } let _ = &$t; $t = std::time::Instant::now(); }; }
#[cfg(not(feature = "prof"))]
macro_rules! prof { ($i:expr, $t:expr) => {}; }
#[cfg(feature = "prof")]
macro_rules! tstart { () => { std::time::Instant::now() }; }
#[cfg(not(feature = "prof"))]
macro_rules! tstart { () => { () }; }

// ---- architecture constants (Pocket TTS 2M as exported for Sophia)
const D: usize = 112; // flow-LM width
const NL: usize = 8; // flow-LM layers
const NH: usize = 3; // query heads
const HD: usize = 64; // head dim (1 shared KV head)
const FF: usize = 96;
const ZD: usize = 64; // z_proj / flow-net width
const LAT: usize = 32; // latent dim
const TXT_V: usize = 4001;
const TXT_R: usize = 32; // LUT rank
const MAX_CTX: usize = 640; // voice prompt (136) + text + up to 200 frames, with margin

const MD: usize = 128; // Mimi transformer width
const MNL: usize = 4;
const MNH: usize = 4;
const MHD: usize = 32;
const MFF: usize = 384;
const MCTX: usize = 50; // Mimi attention window (steps)
const UP: usize = 16; // upsample stride (12.5 Hz -> 200 Hz)
pub const FRAME: usize = 1920; // samples per latent frame

static BLOB: &[u8] = include_bytes!("../assets/sophia_tts.bin");

struct Rd {
    data: &'static [f32],
    pos: usize,
}
impl Rd {
    fn take(&mut self, n: usize) -> &'static [f32] {
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        s
    }
}

struct FlowLayer {
    n1w: &'static [f32], n1b: &'static [f32], n2w: &'static [f32], n2b: &'static [f32],
    w_in: &'static [f32], w_out: &'static [f32], l1: &'static [f32], l2: &'static [f32],
}
struct ResBlock {
    lnw: &'static [f32], lnb: &'static [f32],
    m0w: &'static [f32], m0b: &'static [f32], m2w: &'static [f32], m2b: &'static [f32],
    adaw: &'static [f32], adab: &'static [f32],
}
struct MimiLayer {
    n1w: &'static [f32], n1b: &'static [f32], n2w: &'static [f32], n2b: &'static [f32],
    ls1: &'static [f32], ls2: &'static [f32],
    w_in: &'static [f32], w_out: &'static [f32], l1: &'static [f32], l2: &'static [f32],
}
#[derive(Clone, Copy)]
struct Conv { w: &'static [f32], b: &'static [f32], k: usize, cin: usize, cout: usize }

struct Weights {
    txt_emb: &'static [f32], txt_proj: &'static [f32],
    layers: Vec<FlowLayer>,
    out_nw: &'static [f32], out_nb: &'static [f32],
    z_proj: &'static [f32], in_lin: &'static [f32], eos_w: &'static [f32], eos_b: f32,
    cond_w: &'static [f32], cond_b: &'static [f32], inp_w: &'static [f32], inp_b: &'static [f32],
    res: Vec<ResBlock>,
    fin_adaw: &'static [f32], fin_adab: &'static [f32], fin_w: &'static [f32], fin_b: &'static [f32],
    m_std: &'static [f32], m_mean: &'static [f32], m_proj: &'static [f32], m_up: &'static [f32],
    m_layers: Vec<MimiLayer>,
    c0: Conv, ct: [Conv; 3], r1: [Conv; 3], r3: [Conv; 3], c_last: Conv,
    voice_kv: &'static [f32], voice_len: usize,
    bos: &'static [f32], temp: f32, eos_thr: f32,
}

fn load() -> (Weights, Unigram) {
    let rd32 = |o: usize| u32::from_le_bytes([BLOB[o], BLOB[o + 1], BLOB[o + 2], BLOB[o + 3]]) as usize;
    assert!(&BLOB[0..4] == b"STTS");
    let n_floats = rd32(8);
    let voice_len = rd32(12);
    // copy floats into an aligned, leaked buffer (include_bytes has no alignment guarantee)
    let mut v = vec![0f32; n_floats];
    for (i, c) in BLOB[16..16 + 4 * n_floats].chunks_exact(4).enumerate() {
        v[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    }
    let data: &'static [f32] = Box::leak(v.into_boxed_slice());
    let mut r = Rd { data, pos: 0 };
    let txt_emb = r.take(TXT_V * TXT_R);
    let txt_proj = r.take(TXT_R * D);
    let layers = (0..NL)
        .map(|_| FlowLayer {
            n1w: r.take(D), n1b: r.take(D), n2w: r.take(D), n2b: r.take(D),
            w_in: r.take(D * 320), w_out: r.take(192 * D), l1: r.take(D * FF), l2: r.take(FF * D),
        })
        .collect();
    let out_nw = r.take(D);
    let out_nb = r.take(D);
    let z_proj = r.take(D * ZD);
    let in_lin = r.take(LAT * D);
    let eos_w = r.take(ZD);
    let eos_b = r.take(1)[0];
    let cond_w = r.take(ZD * ZD);
    let cond_b = r.take(ZD);
    let inp_w = r.take(LAT * ZD);
    let inp_b = r.take(ZD);
    let res = (0..4)
        .map(|_| ResBlock {
            lnw: r.take(ZD), lnb: r.take(ZD),
            m0w: r.take(ZD * ZD), m0b: r.take(ZD), m2w: r.take(ZD * ZD), m2b: r.take(ZD),
            adaw: r.take(ZD * 3 * ZD), adab: r.take(3 * ZD),
        })
        .collect();
    let fin_adaw = r.take(ZD * 2 * ZD);
    let fin_adab = r.take(2 * ZD);
    let fin_w = r.take(ZD * LAT);
    let fin_b = r.take(LAT);
    let m_std = r.take(LAT);
    let m_mean = r.take(LAT);
    let m_proj = r.take(LAT * MD);
    let m_up = r.take(MD * 2 * UP);
    let m_layers = (0..MNL)
        .map(|_| MimiLayer {
            n1w: r.take(MD), n1b: r.take(MD), n2w: r.take(MD), n2b: r.take(MD),
            ls1: r.take(MD), ls2: r.take(MD),
            w_in: r.take(MD * 3 * MD), w_out: r.take(MD * MD), l1: r.take(MD * MFF), l2: r.take(MFF * MD),
        })
        .collect();
    let mut conv = |k: usize, cin: usize, cout: usize| Conv { w: r.take(k * cin * cout), b: r.take(cout), k, cin, cout };
    let c0 = conv(3, 128, 192);
    let (mut ct, mut r1, mut r3) = ([c0; 3], [c0; 3], [c0; 3]);
    for (i, (cin, k)) in [(192usize, 12usize), (96, 10), (48, 8)].iter().enumerate() {
        let c = cin / 2;
        ct[i] = conv(*k, *cin, c);
        r1[i] = conv(3, c, c / 2);
        r3[i] = conv(1, c / 2, c);
    }
    let c_last = conv(3, 24, 1);
    let voice_kv = r.take(NL * 2 * voice_len * HD);
    let bos = r.take(D);
    let meta = r.take(2);
    let w = Weights {
        txt_emb, txt_proj, layers, out_nw, out_nb, z_proj, in_lin, eos_w, eos_b, cond_w, cond_b, inp_w, inp_b, res,
        fin_adaw, fin_adab, fin_w, fin_b, m_std, m_mean, m_proj, m_up, m_layers, c0, ct, r1, r3, c_last,
        voice_kv, voice_len, bos, temp: meta[0], eos_thr: meta[1],
    };
    assert_eq!(r.pos, n_floats, "weight blob layout mismatch");
    let (tok, _) = Unigram::from_blob(&BLOB[16 + 4 * n_floats..]);
    (w, tok)
}

// ------------------------------------------------------------------ streaming conv state
struct ConvState { prev: Vec<f32> } // (k-1) rows of cin, time-major
struct ConvTrState { partial: Vec<f32> } // (k-stride) rows of cout

/// Causal conv1d (stride 1, dilation 1), time-major. x: t x cin -> y: t x cout.
fn conv_stream(c: &Conv, st: &mut ConvState, x: &[f32], t: usize, y: &mut Vec<f32>, scratch: &mut Vec<f32>) {
    let p = c.k - 1;
    scratch.clear();
    scratch.extend_from_slice(&st.prev);
    scratch.extend_from_slice(&x[..t * c.cin]);
    y.clear();
    y.resize(t * c.cout, 0.0);
    for r in 0..t {
        y[r * c.cout..(r + 1) * c.cout].copy_from_slice(c.b);
    }
    if c.cout == 1 {
        // single output channel: each sample is one dot product over a contiguous k*cin window
        let win = c.k * c.cin;
        for r in 0..t {
            y[r] += dot(&scratch[r * c.cin..r * c.cin + win], c.w);
        }
    } else {
        for k in 0..c.k {
            // rows r+k of the padded input times W[k]
            matmul(&scratch[k * c.cin..], t, c.cin, &c.w[k * c.cin * c.cout..], c.cout, y, true);
        }
    }
    if p > 0 {
        let tot = p + t;
        st.prev.copy_from_slice(&scratch[(tot - p) * c.cin..tot * c.cin]);
    }
}

/// Streaming transposed conv1d, time-major. x: t x cin -> y: t*s x cout.
fn convtr_stream(c: &Conv, s: usize, st: &mut ConvTrState, x: &[f32], t: usize, y: &mut Vec<f32>, tmp: &mut Vec<f32>) {
    let full = (t - 1) * s + c.k;
    let pt = c.k - s;
    y.clear();
    y.resize(full * c.cout, 0.0);
    for r in 0..full {
        y[r * c.cout..(r + 1) * c.cout].copy_from_slice(c.b);
    }
    tmp.resize(t * c.cout, 0.0);
    for k in 0..c.k {
        matmul(x, t, c.cin, &c.w[k * c.cin * c.cout..], c.cout, tmp, false);
        for r in 0..t {
            let yo = (r * s + k) * c.cout;
            for (a, b) in y[yo..yo + c.cout].iter_mut().zip(&tmp[r * c.cout..(r + 1) * c.cout]) { *a += *b; }
        }
    }
    for (a, b) in y[..pt * c.cout].iter_mut().zip(&st.partial) {
        *a += *b;
    }
    let tail = t * s * c.cout;
    for i in 0..pt * c.cout {
        st.partial[i] = y[tail + i] - c.b[i % c.cout];
    }
    y.truncate(t * s * c.cout);
}

struct MimiState {
    up_partial: Vec<f32>, // 16 x 128
    pos: usize,
    k_hist: Vec<Vec<f32>>, // per layer: up to MCTX+UP rows of (MNH*MHD)
    v_hist: Vec<Vec<f32>>,
    hist_len: usize,
    c0: ConvState,
    ct: [ConvTrState; 3],
    r1: [ConvState; 3],
    r3: [ConvState; 3],
    c_last: ConvState,
}

impl MimiState {
    fn new(w: &Weights) -> Self {
        let cs = |c: &Conv| ConvState { prev: vec![0.0; (c.k - 1) * c.cin] };
        let ts = |c: &Conv, s: usize| ConvTrState { partial: vec![0.0; (c.k - s) * c.cout] };
        MimiState {
            up_partial: vec![0.0; UP * MD],
            pos: 0,
            k_hist: vec![Vec::with_capacity((MCTX + 2 * UP) * MD); MNL],
            v_hist: vec![Vec::with_capacity((MCTX + 2 * UP) * MD); MNL],
            hist_len: 0,
            c0: cs(&w.c0),
            ct: [ts(&w.ct[0], 6), ts(&w.ct[1], 5), ts(&w.ct[2], 4)],
            r1: [cs(&w.r1[0]), cs(&w.r1[1]), cs(&w.r1[2])],
            r3: [cs(&w.r3[0]), cs(&w.r3[1]), cs(&w.r3[2])],
            c_last: cs(&w.c_last),
        }
    }
}

pub struct Tts {
    w: Weights,
    tok: Unigram,
    inv_freq: Vec<f32>,
    m_inv_freq: Vec<f32>,
    // flow-LM KV cache: [layer][k|v][pos][HD]
    kv: Vec<f32>,
    pos: usize,
    cur_embed: Vec<f32>,
    mimi: MimiState,
    rng: u64,
    pub step_idx: usize,
    pub max_steps: usize,
    eos_countdown: i32,
    pub done: bool,
    pub noise_override: Option<Vec<f32>>,
    pub last_latent: [f32; LAT],
    pub last_eos: f32,
    pub audio: Vec<f32>,
    // scratch
    s_x: Vec<f32>, s_h: Vec<f32>, s_p: Vec<f32>, s_a: Vec<f32>, s_m: Vec<f32>, s_sc: Vec<f32>,
    s_y: Vec<f32>, s_y2: Vec<f32>, s_z: Vec<f32>, s_pad: Vec<f32>,
}

impl Tts {
    pub fn new() -> Tts {
        let (w, tok) = load();
        let mimi = MimiState::new(&w);
        Tts {
            inv_freq: rope_inv_freq(HD, 10000.0),
            m_inv_freq: rope_inv_freq(MHD, 10000.0),
            kv: vec![0.0; NL * 2 * MAX_CTX * HD],
            pos: 0,
            cur_embed: vec![0.0; D],
            mimi,
            rng: 0x9E37_79B9_7F4A_7C15,
            step_idx: 0,
            max_steps: 0,
            eos_countdown: -1,
            done: true,
            noise_override: None,
            last_latent: [0.0; LAT],
            last_eos: 0.0,
            audio: Vec::with_capacity(FRAME),
            s_x: vec![], s_h: vec![], s_p: vec![], s_a: vec![], s_m: vec![], s_sc: vec![],
            s_y: vec![], s_y2: vec![], s_z: vec![], s_pad: vec![],
            w, tok,
        }
    }

    pub fn seed(&mut self, s: u64) {
        self.rng = s ^ 0x9E37_79B9_7F4A_7C15;
        if self.rng == 0 { self.rng = 1; }
    }

    fn next_u32(&mut self) -> u32 {
        // xorshift64*
        let mut x = self.rng;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        self.rng = x;
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }
    fn gauss(&mut self) -> f32 {
        let u = ((self.next_u32() as f64 + 1.0) / 4_294_967_297.0) as f32;
        let v = ((self.next_u32() as f64 + 1.0) / 4_294_967_297.0) as f32;
        libm::sqrtf(-2.0 * libm::logf(u)) * libm::cosf(2.0 * core::f32::consts::PI * v)
    }

    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        self.tok.encode(text)
    }

    /// Start a sentence: reset to the Vera voice prompt, prefill the text. Returns token count.
    pub fn begin(&mut self, text: &str) -> usize {
        let ids = self.tok.encode(text);
        self.mimi = MimiState::new(&self.w);
        self.done = ids.is_empty();
        self.step_idx = 0;
        self.eos_countdown = -1;
        if ids.is_empty() { return 0; }
        // voice prompt KV
        let vl = self.w.voice_len;
        for l in 0..NL {
            for kvi in 0..2 {
                let src = &self.w.voice_kv[((l * 2 + kvi) * vl) * HD..((l * 2 + kvi) * vl + vl) * HD];
                let dst = ((l * 2 + kvi) * MAX_CTX) * HD;
                self.kv[dst..dst + vl * HD].copy_from_slice(src);
            }
        }
        self.pos = vl;
        // text embedding: LUT row @ proj
        let n = ids.len().min(MAX_CTX - vl - 210);
        let mut x = vec![0.0; n * D];
        for (i, &id) in ids[..n].iter().enumerate() {
            let row = &self.w.txt_emb[(id as usize).min(TXT_V - 1) * TXT_R..][..TXT_R];
            matmul(row, 1, TXT_R, self.w.txt_proj, D, &mut x[i * D..(i + 1) * D], false);
        }
        self.transformer(&mut x, n);
        self.cur_embed.copy_from_slice(self.w.bos);
        self.max_steps = 200.min(30.max(((n as f32) * 4.5 + 0.5).floor() as usize + 24));
        n
    }

    /// Flow-LM transformer over t new rows (in place); appends to the KV cache.
    fn transformer(&mut self, x: &mut [f32], t: usize) {
        let base = self.pos;
        let (h, p, a, m) = (&mut self.s_h, &mut self.s_p, &mut self.s_a, &mut self.s_m);
        h.resize(t * D, 0.0); p.resize(t * 320, 0.0); a.resize(t * 192, 0.0); m.resize(t * FF, 0.0);
        let scale = 1.0 / libm::sqrtf(HD as f32);
        let mut cs = vec![0f32; t * HD];
        for i in 0..t { rope_table((base + i) as f32, &self.inv_freq, &mut cs[i * HD..(i + 1) * HD]); }
        for (l, lw) in self.w.layers.iter().enumerate() {
            layer_norm(x, t, D, Some((lw.n1w, lw.n1b)), 1e-5, h);
            matmul(h, t, D, lw.w_in, 320, p, false);
            let kb = ((l * 2) * MAX_CTX) * HD;
            let vb = ((l * 2 + 1) * MAX_CTX) * HD;
            for i in 0..t {
                let pr = &mut p[i * 320..(i + 1) * 320];
                let c = &cs[i * HD..(i + 1) * HD];
                for hd in 0..NH { rope_apply(&mut pr[hd * HD..(hd + 1) * HD], c); }
                rope_apply(&mut pr[192..256], c);
                self.kv[kb + (base + i) * HD..kb + (base + i + 1) * HD].copy_from_slice(&pr[192..256]);
                self.kv[vb + (base + i) * HD..vb + (base + i + 1) * HD].copy_from_slice(&pr[256..320]);
            }
            for i in 0..t {
                let nk = base + i + 1; // causal: keys 0..=base+i
                self.s_sc.resize(nk, 0.0);
                for hd in 0..NH {
                    let q = &p[i * 320 + hd * HD..i * 320 + (hd + 1) * HD];
                    for j in 0..nk {
                        self.s_sc[j] = dot(q, &self.kv[kb + j * HD..kb + (j + 1) * HD]) * scale;
                    }
                    softmax(&mut self.s_sc[..nk]);
                    let o = &mut a[i * 192 + hd * HD..i * 192 + (hd + 1) * HD];
                    o.iter_mut().for_each(|v| *v = 0.0);
                    for j in 0..nk {
                        axpy(self.s_sc[j], &self.kv[vb + j * HD..vb + (j + 1) * HD], o);
                    }
                }
            }
            matmul(a, t, 192, lw.w_out, D, x, true);
            layer_norm(x, t, D, Some((lw.n2w, lw.n2b)), 1e-5, h);
            matmul(h, t, D, lw.l1, FF, m, false);
            m.iter_mut().for_each(|v| *v = gelu_erf(*v));
            matmul(m, t, FF, lw.l2, D, x, true);
        }
        self.pos += t;
    }

    fn flow_net(&mut self, z: &[f32], noise: &[f32], out: &mut [f32]) {
        let w = &self.w;
        let mut x = [0f32; ZD];
        let mut y = [0f32; ZD];
        linear(noise, 1, LAT, w.inp_w, w.inp_b, ZD, &mut x);
        linear(z, 1, ZD, w.cond_w, w.cond_b, ZD, &mut y);
        let sy: Vec<f32> = y.iter().map(|&v| silu(v)).collect();
        let mut md = [0f32; 3 * ZD];
        let mut h = [0f32; ZD];
        let mut h2 = [0f32; ZD];
        for rb in &w.res {
            linear(&sy, 1, ZD, rb.adaw, rb.adab, 3 * ZD, &mut md);
            layer_norm(&x, 1, ZD, Some((rb.lnw, rb.lnb)), 1e-6, &mut h);
            for i in 0..ZD { h[i] = h[i] * (1.0 + md[ZD + i]) + md[i]; }
            linear(&h, 1, ZD, rb.m0w, rb.m0b, ZD, &mut h2);
            h2.iter_mut().for_each(|v| *v = silu(*v));
            linear(&h2, 1, ZD, rb.m2w, rb.m2b, ZD, &mut h);
            for i in 0..ZD { x[i] += md[2 * ZD + i] * h[i]; }
        }
        let mut mf = [0f32; 2 * ZD];
        linear(&sy, 1, ZD, w.fin_adaw, w.fin_adab, 2 * ZD, &mut mf);
        layer_norm(&x, 1, ZD, None, 1e-6, &mut h);
        for i in 0..ZD { h[i] = h[i] * (1.0 + mf[ZD + i]) + mf[i]; }
        linear(&h, 1, ZD, w.fin_w, w.fin_b, LAT, out);
    }

    /// One 80 ms frame: flow-LM step + flow head + streaming Mimi decode into `self.audio`.
    /// Returns false once the sentence is finished (the last frame's audio is still in `audio`).
    pub fn step(&mut self) -> bool {
        if self.done { self.audio.clear(); return false; }
        let mut x = self.cur_embed.clone();
        self.transformer(&mut x, 1);
        let mut hn = [0f32; D];
        layer_norm(&x, 1, D, Some((self.w.out_nw, self.w.out_nb)), 1e-5, &mut hn);
        let mut z = [0f32; ZD];
        matmul(&hn, 1, D, self.w.z_proj, ZD, &mut z, false);
        let eos = dot(&z, self.w.eos_w) + self.w.eos_b;
        let noise: Vec<f32> = match &self.noise_override {
            Some(n) => n.clone(),
            None => {
                let std = libm::sqrtf(self.w.temp);
                (0..LAT).map(|_| self.gauss() * std).collect()
            }
        };
        let mut v = [0f32; LAT];
        self.flow_net(&z, &noise, &mut v);
        let mut lat = [0f32; LAT];
        for i in 0..LAT { lat[i] = noise[i] + v[i]; }
        matmul(&lat, 1, LAT, self.w.in_lin, D, &mut self.cur_embed, false);
        self.last_latent = lat;
        self.last_eos = eos;
        self.mimi_frame(&lat);
        // stopping rule, as in the JS worker
        let s = self.step_idx;
        self.step_idx += 1;
        if self.eos_countdown < 0 && s >= 6 && eos > self.w.eos_thr {
            self.eos_countdown = 2;
        } else if self.eos_countdown > 0 {
            self.eos_countdown -= 1;
            if self.eos_countdown == 0 { self.done = true; }
        }
        if self.step_idx >= self.max_steps || self.pos + 2 >= MAX_CTX { self.done = true; }
        !self.done
    }

    /// Decode one latent frame into 1920 samples (self.audio).
    pub fn mimi_frame(&mut self, lat: &[f32]) {
        #[allow(unused_mut, unused_variables)]
        let mut tp = tstart!();
        let w = &self.w;
        let st = &mut self.mimi;
        // de-normalize + quantizer output projection
        let mut xl = [0f32; LAT];
        for i in 0..LAT { xl[i] = lat[i] * w.m_std[i] + w.m_mean[i]; }
        let mut e = [0f32; MD];
        matmul(&xl, 1, LAT, w.m_proj, MD, &mut e, false);
        // depthwise transposed conv, k=32, stride=16: 1 frame -> 16 steps
        let mut h = vec![0f32; UP * MD];
        for s in 0..UP {
            for c in 0..MD {
                h[s * MD + c] = e[c] * w.m_up[c * 2 * UP + s] + st.up_partial[s * MD + c];
                st.up_partial[s * MD + c] = e[c] * w.m_up[c * 2 * UP + UP + s];
            }
        }
        // transformer, window MCTX, causal, positions continue across frames
        let t = UP;
        let (n, p, a, m) = (&mut self.s_x, &mut self.s_p, &mut self.s_a, &mut self.s_m);
        n.resize(t * MD, 0.0); p.resize(t * 3 * MD, 0.0); a.resize(t * MD, 0.0); m.resize(t * MFF, 0.0);
        let scale = 1.0 / libm::sqrtf(MHD as f32);
        let old = st.hist_len;
        let mut cs = [0f32; UP * MHD];
        for i in 0..t { rope_table((st.pos + i) as f32, &self.m_inv_freq, &mut cs[i * MHD..(i + 1) * MHD]); }
        for (l, lw) in w.m_layers.iter().enumerate() {
            layer_norm(&h, t, MD, Some((lw.n1w, lw.n1b)), 1e-5, n);
            matmul(n, t, MD, lw.w_in, 3 * MD, p, false);
            let (kh, vh) = (&mut st.k_hist[l], &mut st.v_hist[l]);
            kh.truncate(old * MD); vh.truncate(old * MD);
            for i in 0..t {
                let pr = &mut p[i * 3 * MD..(i + 1) * 3 * MD];
                let c = &cs[i * MHD..(i + 1) * MHD];
                for hd in 0..MNH {
                    rope_apply(&mut pr[hd * MHD..(hd + 1) * MHD], c);
                    rope_apply(&mut pr[MD + hd * MHD..MD + (hd + 1) * MHD], c);
                }
                kh.extend_from_slice(&pr[MD..2 * MD]);
                vh.extend_from_slice(&pr[2 * MD..3 * MD]);
            }
            for i in 0..t {
                let qi = old + i; // index of this query in the history
                let lo = (qi + 1).saturating_sub(MCTX);
                let nk = qi + 1 - lo;
                self.s_sc.resize(nk, 0.0);
                for hd in 0..MNH {
                    let q = &p[i * 3 * MD + hd * MHD..i * 3 * MD + (hd + 1) * MHD];
                    for j in 0..nk {
                        let kr = (lo + j) * MD + hd * MHD;
                        self.s_sc[j] = dot(q, &kh[kr..kr + MHD]) * scale;
                    }
                    softmax(&mut self.s_sc[..nk]);
                    let o = &mut a[i * MD + hd * MHD..i * MD + (hd + 1) * MHD];
                    o.iter_mut().for_each(|v| *v = 0.0);
                    for j in 0..nk {
                        let vr = (lo + j) * MD + hd * MHD;
                        axpy(self.s_sc[j], &vh[vr..vr + MHD], o);
                    }
                }
            }
            matmul(a, t, MD, lw.w_out, MD, n, false);
            for i in 0..t * MD { h[i] += lw.ls1[i % MD] * n[i]; }
            layer_norm(&h, t, MD, Some((lw.n2w, lw.n2b)), 1e-5, n);
            matmul(n, t, MD, lw.l1, MFF, m, false);
            m.iter_mut().for_each(|v| *v = gelu_tanh(*v));
            matmul(m, t, MFF, lw.l2, MD, n, false);
            for i in 0..t * MD { h[i] += lw.ls2[i % MD] * n[i]; }
        }
        // keep only the last MCTX-1 steps of history (all a future query can see)
        let total = old + t;
        let keep = total.min(MCTX - 1);
        if total > keep {
            for l in 0..MNL {
                st.k_hist[l].drain(..(total - keep) * MD);
                st.v_hist[l].drain(..(total - keep) * MD);
            }
        }
        st.hist_len = keep;
        st.pos += t;
        prof!(0, tp);

        // SEANet decoder
        let (y, y2, pad) = (&mut self.s_y, &mut self.s_y2, &mut self.s_pad);
        conv_stream(&w.c0, &mut st.c0, &h, t, y, pad);
        prof!(1, tp);
        let mut tt = t;
        for (i, s) in [6usize, 5, 4].iter().enumerate() {
            y.iter_mut().for_each(|v| *v = elu(*v));
            convtr_stream(&w.ct[i], *s, &mut st.ct[i], y, tt, y2, &mut self.s_z);
            prof!(2 + i, tp);
            tt *= s;
            // residual block: x + conv1(elu(conv3(elu(x))))
            let e1 = &mut self.s_h;
            e1.clear();
            e1.extend(y2.iter().map(|&v| elu(v)));
            conv_stream(&w.r1[i], &mut st.r1[i], e1, tt, y, pad);
            e1.clear();
            e1.extend(y.iter().map(|&v| elu(v)));
            conv_stream(&w.r3[i], &mut st.r3[i], e1, tt, y, pad);
            for (a, b) in y.iter_mut().zip(y2.iter()) { *a += *b; }
            prof!(5, tp);
        }
        y.iter_mut().for_each(|v| *v = elu(*v));
        conv_stream(&w.c_last, &mut st.c_last, y, tt, &mut self.audio, pad);
        prof!(6, tp);
        debug_assert_eq!(self.audio.len(), FRAME);
    }

    pub fn text_embed_debug(&self, ids: &[u32]) -> Vec<f32> {
        let mut x = vec![0.0; ids.len() * D];
        for (i, &id) in ids.iter().enumerate() {
            let row = &self.w.txt_emb[(id as usize) * TXT_R..][..TXT_R];
            matmul(row, 1, TXT_R, self.w.txt_proj, D, &mut x[i * D..(i + 1) * D], false);
        }
        x
    }
}
