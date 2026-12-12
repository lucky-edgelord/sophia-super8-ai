//! usage: verify_lip <pcm24k.f32> <face96.rgba> <out_prefix> <frame,frame,...>
use std::io::Write;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let pcm: Vec<f32> = std::fs::read(&a[1]).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let face = std::fs::read(&a[2]).unwrap();
    let mut lip = sophia_rt::lip::Lip::new();
    let t = std::time::Instant::now();
    let n = lip.set_audio(&pcm, 24.0);
    let t_mel = t.elapsed();
    let (mel, mt) = lip.mel_debug();
    let mut f = std::fs::File::create(format!("{}_mel.f32", a[3])).unwrap();
    for v in mel { f.write_all(&v.to_le_bytes()).unwrap(); }
    lip.face_rgba.copy_from_slice(&face);
    let frames: Vec<usize> = a[4].split(',').map(|s| s.parse().unwrap()).collect();
    let mut out = std::fs::File::create(format!("{}_pred.rgba", a[3])).unwrap();
    let t = std::time::Instant::now();
    for &fi in &frames { lip.run(fi); out.write_all(&lip.out_rgba).unwrap(); }
    let per = t.elapsed().as_secs_f64() * 1000.0 / frames.len() as f64;
    std::fs::write(format!("{}_starts.json", a[3]), format!("{:?}", lip.starts)).unwrap();
    eprintln!("mel {mt} frames in {t_mel:?}; {n} video frames; lip net {per:.2} ms/frame (native)");
}
