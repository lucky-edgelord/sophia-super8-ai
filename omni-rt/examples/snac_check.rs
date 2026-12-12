//! Decode the reference tokens with the Rust SNAC (noise off) and write raw f32 for comparison.
use omni_rt::{snac::Snac, store::Store};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    let t: Vec<Vec<usize>> = (0..7).map(|l| j["tokens"][l].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect()).collect();
    let nf = t[6].len() - 7;
    let (mut c0, mut c1, mut c2) = (vec![], vec![], vec![]);
    for f in 0..nf { let g = |l: usize| t[l][f + l + 1].min(4095); c0.push(g(0)); c1.push(g(1)); c1.push(g(4)); c2.push(g(2)); c2.push(g(3)); c2.push(g(5)); c2.push(g(6)); }
    let mut s = Snac::new(&Store::new(std::fs::read("/home/claude/omni/export/snac.bin").unwrap()).unwrap());
    let pcm = s.decode(&c0, &c1, &c2, false);
    std::fs::write(&a[2], pcm.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    eprintln!("{} frames -> {} samples", nf, pcm.len());
}
