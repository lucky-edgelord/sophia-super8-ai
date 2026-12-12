//! Check the Rust engine against the PyTorch reference dumps.
//!   cargo run --release --example verify -- <ref prefix> [image|audio]
use omni_rt::{enc::{Clip, Whisper}, lm::Lm, omni::Turn, snac::Snac, store::Store};
use std::time::Instant;

fn npy(path: &str) -> (Vec<f32>, Vec<usize>) {
    let b = std::fs::read(path).unwrap();
    let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
    let h = std::str::from_utf8(&b[10..10 + hl]).unwrap();
    let shape: Vec<usize> = h[h.find('(').unwrap() + 1..h.find(')').unwrap()].split(',').filter_map(|s| s.trim().parse().ok()).collect();
    let d = &b[10 + hl..];
    let v = if h.contains("<f4") { d.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() } else { panic!("dtype {h}") };
    (v, shape)
}
fn cos(a: &[f32], b: &[f32]) -> f32 { let d: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum(); d / (a.iter().map(|x| x * x).sum::<f32>().sqrt() * b.iter().map(|x| x * x).sum::<f32>().sqrt()) }
fn wav16k(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).unwrap();
    let mut p = 12; let (mut rate, mut ch, mut bits, mut data) = (0u32, 0u16, 0u16, vec![]);
    while p + 8 <= b.len() {
        let id = &b[p..p + 4]; let n = u32::from_le_bytes(b[p + 4..p + 8].try_into().unwrap()) as usize;
        if id == b"fmt " { ch = u16::from_le_bytes([b[p + 10], b[p + 11]]); rate = u32::from_le_bytes(b[p + 12..p + 16].try_into().unwrap()); bits = u16::from_le_bytes([b[p + 22], b[p + 23]]); }
        if id == b"data" { data = b[p + 8..p + 8 + n].to_vec(); }
        p += 8 + n + (n & 1);
    }
    assert!(bits == 16);
    let s: Vec<f32> = data.chunks_exact(2 * ch as usize).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect();
    if rate == 16000 { return s; }
    let n = (s.len() as f64 * 16000.0 / rate as f64) as usize; // linear resample (test only)
    (0..n).map(|i| { let x = i as f64 * rate as f64 / 16000.0; let j = x as usize; let f = (x - j as f64) as f32; s[j.min(s.len() - 1)] * (1.0 - f) + s[(j + 1).min(s.len() - 1)] * f }).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let pre = &a[1];
    let dir = "/home/claude/omni/export";
    let rd = |n: &str| Store::new(std::fs::read(format!("{dir}/{n}.bin")).unwrap()).unwrap();
    let t = Instant::now();
    let mut lm = Lm::new(&rd("lm"));
    let mut wh = Whisper::new(&rd("whisper"));
    eprintln!("load {:?}", t.elapsed());
    let refj: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{pre}_tokens.json")).unwrap()).unwrap();
    let prompt: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{pre}_prompt.json")).unwrap()).unwrap();
    let image = prompt["image"].as_bool().unwrap();
    // whisper: from the reference's own input wav
    let wav = &a[2];
    let pcm = wav16k(wav);
    let t = Instant::now();
    let (wf, leng) = wh.encode(&pcm);
    let (rf, rs) = npy(&format!("{pre}_whisper_feat.npy"));
    let mut cs = vec![]; for i in 0..leng.min(rs[0]) { cs.push(cos(&wf[i * 768..(i + 1) * 768], &rf[i * 768..(i + 1) * 768])); }
    eprintln!("whisper {:?}: len {} vs ref {}, cosine min {:.4} mean {:.4}", t.elapsed(), leng, rs[0], cs.iter().cloned().fold(1.0, f32::min), cs.iter().sum::<f32>() / cs.len() as f32);
    let img = if image {
        let mut clip = Clip::new(&rd("clip"));
        let (ci, _) = npy(&format!("{pre}_clip_in.npy"));
        let t = Instant::now();
        let cf = clip.encode(&ci);
        let (rc, _) = npy(&format!("{pre}_clip_feat.npy"));
        let c: Vec<f32> = (0..50).map(|i| cos(&cf[i * 512..(i + 1) * 512], &rc[i * 512..(i + 1) * 512])).collect();
        eprintln!("clip {:?}: cosine min {:.4} mean {:.4}", t.elapsed(), c.iter().cloned().fold(1.0, f32::min), c.iter().sum::<f32>() / 50.0);
        Some(lm.adapt(&cf, 50, true))
    } else { None };
    let af = lm.adapt(&wf, leng, false);
    let t = Instant::now();
    let mut turn = Turn::start(&mut lm, &af, leng, img.as_deref());
    eprintln!("prefill {:?}", t.elapsed());
    let t = Instant::now();
    let mut steps = 1;
    while turn.step(&mut lm) { steps += 1; if steps > 600 { break; } }
    let dt = t.elapsed().as_secs_f64();
    eprintln!("decode {steps} steps in {dt:.2} s = {:.1} steps/s", steps as f64 / dt);
    let rt = &refj["tokens"];
    let n = rt[0].as_array().unwrap().len().min(turn.out[0].len());
    let first_diff = (0..n).find(|&k| (0..8).any(|l| rt[l][k].as_u64().unwrap() as usize != turn.out[l][k])).unwrap_or(n);
    let rtext: Vec<usize> = rt[7].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).take_while(|&t| t != 151936).collect();
    let mytext = turn.text_tokens();
    let tdiff = (0..rtext.len().min(mytext.len())).find(|&k| rtext[k] != mytext[k]).unwrap_or(rtext.len().min(mytext.len()));
    eprintln!("tokens identical for {first_diff} of {} (ref) / {} (rust) steps; text identical for {tdiff} of {} / {} tokens", rt[0].as_array().unwrap().len(), turn.out[0].len(), rtext.len(), mytext.len());
    std::fs::write(format!("{pre}_rust_text.json"), serde_json::to_string(&mytext).unwrap()).unwrap();
    // speech
    let mut snac = Snac::new(&rd("snac"));
    let f = turn.frames_ready();
    let (c0, c1, c2) = turn.codes(0, f);
    let t = Instant::now();
    let pcm = snac.decode(&c0, &c1, &c2, true);
    eprintln!("snac {} frames -> {:.2} s audio in {:?}", f, pcm.len() as f64 / 24000.0, t.elapsed());
    let mut w = vec![]; w.extend_from_slice(b"RIFF"); w.extend_from_slice(&(36 + pcm.len() as u32 * 2).to_le_bytes()); w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes()); w.extend_from_slice(&1u16.to_le_bytes()); w.extend_from_slice(&1u16.to_le_bytes()); w.extend_from_slice(&24000u32.to_le_bytes()); w.extend_from_slice(&48000u32.to_le_bytes()); w.extend_from_slice(&2u16.to_le_bytes()); w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data"); w.extend_from_slice(&(pcm.len() as u32 * 2).to_le_bytes());
    for v in &pcm { w.extend_from_slice(&((v.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()); }
    std::fs::write(format!("{pre}_rust.wav"), w).unwrap();
}
