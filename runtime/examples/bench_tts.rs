//! Time the flow-LM step and the Mimi frame decode separately.
fn main() {
    let mut tts = sophia_rt::tts::Tts::new();
    tts.begin("I like how old film lets me see through the screen, especially the grain.");
    tts.max_steps = 1000;
    let lat = [0.1f32; 32];
    for _ in 0..5 { tts.mimi_frame(&lat); }
    let n = 100;
    let t = std::time::Instant::now();
    for _ in 0..n { tts.mimi_frame(&lat); }
    let mimi = t.elapsed().as_secs_f64() * 1000.0 / n as f64;
    let t = std::time::Instant::now();
    let mut steps = 0;
    for _ in 0..40 { tts.step(); steps += 1; }
    let both = t.elapsed().as_secs_f64() * 1000.0 / steps as f64;
    #[cfg(feature = "prof")]
    unsafe { let names = ["transformer", "conv0", "convtr x6", "convtr x5", "convtr x4", "res blocks (all)", "final conv"];
        let tot: f64 = sophia_rt::tts::PROF.iter().sum();
        for (i, nm) in names.iter().enumerate() { println!("  {nm:18} {:6.1}%", sophia_rt::tts::PROF[i] / tot * 100.0); } }
    println!("mimi frame {mimi:.2} ms | full step (flow + mimi) {both:.2} ms | flow-LM ~{:.2} ms", both - mimi);
}
