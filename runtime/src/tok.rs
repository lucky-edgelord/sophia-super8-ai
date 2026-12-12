//! SentencePiece unigram tokenizer for Pocket TTS, ported from Sophia's tts_worker.js.
//! Works on UTF-16 code units (like the JS string slicing) so token ids match exactly.

use std::collections::HashMap;

pub struct Unigram {
    vocab: HashMap<Vec<u16>, (u32, f32)>,
    max_len: usize,
    unk: u32,
}

const SPACE_MARK: u16 = 0x2581; // ▁

fn is_js_space(c: char) -> bool {
    // JS \s: WhiteSpace + LineTerminator (includes U+FEFF, which Rust's is_whitespace lacks)
    c.is_whitespace() || c == '\u{FEFF}'
}

impl Unigram {
    /// blob: u32 n, u32 unk, then n x (f32 score, u16 len, len utf8 bytes); len 0 = skipped piece.
    pub fn from_blob(b: &[u8]) -> (Unigram, usize) {
        let rd32 = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let n = rd32(0) as usize;
        let unk = rd32(4);
        let mut p = 8;
        let mut vocab = HashMap::with_capacity(n);
        let mut max_len = 1;
        for id in 0..n {
            let score = f32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]);
            let len = u16::from_le_bytes([b[p + 4], b[p + 5]]) as usize;
            p += 6;
            if len > 0 {
                let s = core::str::from_utf8(&b[p..p + len]).unwrap_or("");
                let u: Vec<u16> = s.encode_utf16().collect();
                max_len = max_len.max(u.len());
                vocab.insert(u, (id as u32, score)); // later duplicates override, like Map.set
            }
            p += len;
        }
        (Unigram { vocab, max_len, unk }, p)
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        // normalize exactly like the JS: dashes -> ",", curly quotes -> "'", collapse whitespace, trim
        let mut s = String::with_capacity(text.len() + 4);
        let mut in_space = false;
        for c in text.chars() {
            let c = match c {
                '\u{2013}' | '\u{2014}' => ',',
                '\u{2019}' | '\u{2018}' => '\'',
                c => c,
            };
            if is_js_space(c) {
                if !in_space {
                    s.push(' ');
                }
                in_space = true;
            } else {
                s.push(c);
                in_space = false;
            }
        }
        let s = s.trim_matches(|c: char| is_js_space(c));
        if s.is_empty() {
            return Vec::new();
        }
        let mut s = s.to_string();
        if !s.ends_with(['.', '!', '?']) {
            s.push('.');
        }
        let mut u: Vec<u16> = vec![SPACE_MARK];
        u.extend(s.encode_utf16().map(|c| if c == b' ' as u16 { SPACE_MARK } else { c }));

        let n = u.len();
        let mut best = vec![f64::NEG_INFINITY; n + 1];
        let mut prev = vec![-1i64; n + 1];
        let mut tok = vec![self.unk; n + 1];
        best[0] = 0.0;
        for i in 0..n {
            if best[i] == f64::NEG_INFINITY {
                continue;
            }
            let limit = n.min(i + self.max_len);
            let mut matched = false;
            for j in i + 1..=limit {
                if let Some(&(id, score)) = self.vocab.get(&u[i..j]) {
                    matched = true;
                    let sc = best[i] + score as f64;
                    if sc > best[j] {
                        best[j] = sc;
                        prev[j] = i as i64;
                        tok[j] = id;
                    }
                }
            }
            if !matched {
                let sc = best[i] - 20.0;
                if sc > best[i + 1] {
                    best[i + 1] = sc;
                    prev[i + 1] = i as i64;
                    tok[i + 1] = self.unk;
                }
            }
        }
        let mut out = Vec::new();
        let mut pos = n as i64;
        while pos > 0 {
            out.push(tok[pos as usize]);
            if prev[pos as usize] < 0 {
                break;
            }
            pos = prev[pos as usize];
        }
        out.reverse();
        out
    }
}
