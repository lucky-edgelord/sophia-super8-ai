//! One spoken turn of Mini-Omni2: (voice [+ camera frame]) -> streamed SNAC frames of the spoken answer.
//! Mirrors the reference "text-guided delayed parallel" batch decode: row 0 generates audio, row 1 text;
//! both rows are fed the text token so the speech follows the text.
use crate::lm::{Lm, D, MAXLEN};

const TEXT_VOCAB: usize = 151936;
const EOT: usize = TEXT_VOCAB;
const PAD_T: usize = TEXT_VOCAB + 1;
const INPUT_T: usize = TEXT_VOCAB + 2;
const ANSWER_T: usize = TEXT_VOCAB + 3;
const EOA: usize = 4096;
const PAD_A: usize = 4097;
const INPUT_A: usize = 4098;
const ANSWER_A: usize = 4099;
const IMAGE: usize = 4101;
const EOIMAGE: usize = 4102;

fn shift(id: usize, layer: usize) -> usize { id + 152000 + layer * 4160 }

pub struct Turn {
    pub out: [Vec<usize>; 8], // generated tokens per stream (7 audio + text)
    pos: usize,
    text_end: bool,
    pub done: bool,
    last_a: [usize; 7],
    last_t: usize,
    buf: Vec<f32>,
    pub frames_taken: usize,
}

impl Turn {
    /// Prefill the prompt. `audio` = adapted whisper features (a x 896); `image` = adapted clip (50 x 896).
    pub fn start(lm: &mut Lm, audio: &[f32], a: usize, image: Option<&[f32]>) -> Turn {
        // per-position stream ids (7 audio layers share the same base id) and optional feature rows
        let mut aud: Vec<usize> = vec![];
        let mut txt: Vec<usize> = vec![];
        let mut feat: Vec<Option<&[f32]>> = vec![];
        if let Some(img) = image {
            aud.push(IMAGE); aud.extend(std::iter::repeat(PAD_A).take(50)); aud.push(EOIMAGE);
            aud.push(INPUT_A); aud.extend(std::iter::repeat(PAD_A).take(a)); aud.push(EOA); aud.push(ANSWER_A);
            txt.extend(std::iter::repeat(PAD_T).take(54 + a)); txt.push(ANSWER_T);
            feat.resize(aud.len(), None);
            for i in 0..50 { feat[1 + i] = Some(&img[i * D..(i + 1) * D]); }
            for i in 0..a { feat[52 + i] = Some(&audio[i * D..(i + 1) * D]); }
        } else {
            aud.push(INPUT_A); aud.extend(std::iter::repeat(PAD_A).take(a)); aud.push(EOA); aud.push(ANSWER_A);
            txt.push(INPUT_T); txt.extend(std::iter::repeat(PAD_T).take(a)); txt.push(EOT); txt.push(ANSWER_T);
            feat.resize(aud.len(), None);
            for i in 0..a { feat[1 + i] = Some(&audio[i * D..(i + 1) * D]); }
        }
        let l = aud.len();
        assert!(l + 8 < MAXLEN);
        let emb = |lm: &Lm, p: usize, last_audio: usize, out: &mut [f32]| {
            if let Some(f) = feat[p] { lm.embed_feat(f, txt[p], out); } else {
                let ab = if p == l - 1 { last_audio } else { aud[p] };
                let mut ids = [0usize; 8];
                for i in 0..7 { ids[i] = shift(ab, i); }
                ids[7] = txt[p];
                lm.embed(&ids, out);
            }
        };
        // shared prefix on row 0, copied to row 1; the last position differs (answer_a vs pad_a)
        let n = l - 1;
        let mut x = vec![0f32; n * D];
        for p in 0..n { emb(lm, p, ANSWER_A, &mut x[p * D..(p + 1) * D]); }
        let rows = vec![0usize; n];
        let pos: Vec<usize> = (0..n).collect();
        lm.forward(&mut x, &rows, &pos);
        lm.copy_cache(0, 1, n);
        let mut x2 = vec![0f32; 2 * D];
        emb(lm, n, ANSWER_A, &mut x2[..D]);
        emb(lm, n, PAD_A, &mut x2[D..]);
        lm.forward(&mut x2, &[0, 1], &[n, n]);
        let mut buf = vec![];
        let ta = lm.audio_tokens(&x2[..D], &mut buf);
        let tt = lm.text_token(&x2[D..], &mut buf);
        let mut t = Turn { out: Default::default(), pos: l, text_end: false, done: false, last_a: ta, last_t: tt, buf, frames_taken: 0 };
        for i in 0..7 { t.out[i].push(ta[i]); }
        t.out[7].push(tt);
        t
    }

    /// One decode step (~85 ms of audio). Returns false when the answer is finished.
    pub fn step(&mut self, lm: &mut Lm) -> bool {
        if self.done { return false; }
        if self.pos + 1 >= MAXLEN { self.done = true; return false; }
        let mut ids0 = [0usize; 8];
        let mut ids1 = [0usize; 8];
        for i in 0..7 { ids0[i] = shift(self.last_a[i], i); ids1[i] = shift(PAD_A, i); }
        ids0[7] = self.last_t;
        ids1[7] = self.last_t;
        let (ta, mut tt);
        if self.text_end {
            // the text row no longer matters: its token is forced to padding
            let mut x = vec![0f32; D];
            lm.embed(&ids0, &mut x);
            lm.forward(&mut x, &[0], &[self.pos]);
            ta = lm.audio_tokens(&x, &mut self.buf);
            tt = PAD_T;
        } else {
            let mut x = vec![0f32; 2 * D];
            lm.embed(&ids0, &mut x[..D]);
            lm.embed(&ids1, &mut x[D..]);
            lm.forward(&mut x, &[0, 1], &[self.pos, self.pos]);
            ta = lm.audio_tokens(&x[..D], &mut self.buf);
            tt = lm.text_token(&x[D..], &mut self.buf);
        }
        if self.text_end { tt = PAD_T; }
        if ta[6] == EOA { self.done = true; return false; }
        if tt == EOT { self.text_end = true; }
        for i in 0..7 { self.out[i].push(ta[i]); }
        self.out[7].push(tt);
        self.last_a = ta;
        self.last_t = tt;
        self.pos += 1;
        true
    }

    /// Complete SNAC frames so far (frame f uses stream j's token at index f + j + 1).
    pub fn frames_ready(&self) -> usize { self.out[6].len().saturating_sub(7) }

    /// Codes for frames [f0, f1): (c0 [n], c1 [2n], c2 [4n])
    pub fn codes(&self, f0: usize, f1: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let (mut c0, mut c1, mut c2) = (vec![], vec![], vec![]);
        for f in f0..f1 {
            let g = |j: usize| self.out[j][f + j + 1].min(4095);
            c0.push(g(0));
            c1.push(g(1)); c1.push(g(4));
            c2.push(g(2)); c2.push(g(3)); c2.push(g(5)); c2.push(g(6));
        }
        (c0, c1, c2)
    }

    pub fn text_tokens(&self) -> Vec<usize> { self.out[7].iter().copied().take_while(|&t| t != EOT).collect() }
}
