//! Native harness: run the Rust TTS with noise read from a file and dump token ids,
//! per-step latents / eos logits and the audio, for comparison against ONNX in Python.
//! usage: verify_tts <noise.f32> <out_prefix> "<text>"
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let noise: Vec<f32> = std::fs::read(&a[1]).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let prefix = &a[2];
    let text = &a[3];
    let t0 = std::time::Instant::now();
    let mut tts = sophia_rt::tts::Tts::new();
    let t_init = t0.elapsed();
    let ids = tts.tokenize(text);
    let t1 = std::time::Instant::now();
    let n = tts.begin(text);
    let t_begin = t1.elapsed();
    let (mut lat, mut eos, mut audio) = (Vec::new(), Vec::new(), Vec::new());
    let t2 = std::time::Instant::now();
    let mut step = 0;
    loop {
        tts.noise_override = Some(noise[step * 32..(step + 1) * 32].to_vec());
        let more = tts.step();
        lat.extend_from_slice(&tts.last_latent);
        eos.push(tts.last_eos);
        audio.extend_from_slice(&tts.audio);
        step += 1;
        if !more { break; }
    }
    let t_gen = t2.elapsed();
    let wr = |name: &str, v: &[f32]| {
        let mut f = std::fs::File::create(format!("{prefix}_{name}.f32")).unwrap();
        for x in v { f.write_all(&x.to_le_bytes()).unwrap(); }
    };
    wr("latents", &lat);
    wr("eos", &eos);
    wr("audio", &audio);
    std::fs::write(format!("{prefix}_ids.json"), format!("{:?}", ids)).unwrap();
    eprintln!(
        "tokens {n}, steps {step}, audio {:.2}s | init {:?}, prefill {:?}, generate+decode {:?} ({:.2} ms/frame)",
        audio.len() as f32 / 24000.0, t_init, t_begin, t_gen, t_gen.as_secs_f64() * 1000.0 / step as f64
    );
}
