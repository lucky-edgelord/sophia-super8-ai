#![cfg_attr(all(target_arch = "wasm32", target_feature = "atomics"), feature(stdarch_wasm_atomic_wait))]
//! Mini-Omni2 in Rust/WebAssembly: Whisper-small + CLIP ViT-B/32 + Qwen2-0.5B (int8) + SNAC decoder.
pub mod nn;
pub mod store;
pub mod q8;
pub mod lm;
pub mod enc;
pub mod snac;
pub mod omni;
pub mod par;

// ---------------------------------------------------------------- WebAssembly API
// One instance per worker. Typical use:
//   brain worker: load(0 lm), load(1 whisper), load(2 clip); [image_ptr + set_image]; pcm_ptr(n) + begin(n);
//                 loop step() while 1, reading codes(f0, f1) as frames_ready() grows
//   voice worker: load(3 snac); codes_in_ptr(n) + snac_decode(n) -> audio_ptr()/audio_len()
mod api {
    use crate::{enc::{Clip, Whisper}, lm::Lm, omni::Turn, snac::Snac, store::Store};
    struct G { lm: Option<Lm>, wh: Option<Whisper>, clip: Option<Clip>, snac: Option<Snac>, img: Option<Vec<f32>>, turn: Option<Turn>,
               inbuf: Vec<u8>, pcm: Vec<f32>, image: Vec<f32>, codes: Vec<u32>, audio: Vec<f32> }
    static mut S: Option<G> = None;
    fn g() -> &'static mut G {
        unsafe {
            let s = &mut *core::ptr::addr_of_mut!(S);
            s.get_or_insert_with(|| G { lm: None, wh: None, clip: None, snac: None, img: None, turn: None, inbuf: vec![], pcm: vec![], image: vec![0.0; 3 * 224 * 224], codes: vec![], audio: vec![] })
        }
    }
    /// Space for a weight file of `n` bytes; fill it, then call load().
    #[no_mangle] pub extern "C" fn file_ptr(n: usize) -> *mut u8 { let g = g(); g.inbuf = vec![0u8; n]; g.inbuf.as_mut_ptr() }
    /// kind: 0 LM, 1 Whisper, 2 CLIP, 3 SNAC. Returns 0 on success.
    #[no_mangle] pub extern "C" fn load(kind: u32) -> i32 {
        let g = g();
        let st = match Store::new(core::mem::take(&mut g.inbuf)) { Ok(s) => s, Err(_) => return -1 };
        match kind { 0 => g.lm = Some(Lm::new(&st)), 1 => g.wh = Some(Whisper::new(&st)), 2 => g.clip = Some(Clip::new(&st)), 3 => g.snac = Some(Snac::new(&st)), _ => return -2 }
        0
    }
    /// 3 x 224 x 224 floats, CLIP-normalised, channel-major.
    #[no_mangle] pub extern "C" fn image_ptr() -> *mut f32 { g().image.as_mut_ptr() }
    #[no_mangle] pub extern "C" fn set_image() -> i32 {
        let g = g();
        let (Some(c), Some(lm)) = (g.clip.as_mut(), g.lm.as_mut()) else { return -1 };
        let f = c.encode(&g.image);
        g.img = Some(lm.adapt(&f, 50, true));
        0
    }
    #[no_mangle] pub extern "C" fn clear_image() { g().img = None; }
    /// 16 kHz mono float samples.
    #[no_mangle] pub extern "C" fn pcm_ptr(n: usize) -> *mut f32 { let g = g(); g.pcm = vec![0.0; n]; g.pcm.as_mut_ptr() }
    /// Hear the question (and see the image, if set) and start answering. Returns feature positions.
    #[no_mangle] pub extern "C" fn begin(n: usize) -> i32 {
        let g = g();
        let (Some(wh), Some(lm)) = (g.wh.as_mut(), g.lm.as_mut()) else { return -1 };
        let n = n.min(g.pcm.len()).min(16000 * 30);
        let (f, a) = wh.encode(&g.pcm[..n]);
        let af = lm.adapt(&f, a, false);
        g.turn = Some(Turn::start(lm, &af, a, g.img.as_deref()));
        a as i32
    }
    /// One decode step (~85 ms of speech). 1 = more to come, 0 = finished.
    #[no_mangle] pub extern "C" fn step() -> i32 {
        let g = g();
        match (g.turn.as_mut(), g.lm.as_mut()) { (Some(t), Some(lm)) => t.step(lm) as i32, _ => 0 }
    }
    /// Interrupt: stop the current answer.
    #[no_mangle] pub extern "C" fn stop() { if let Some(t) = g().turn.as_mut() { t.done = true; } }
    #[no_mangle] pub extern "C" fn frames_ready() -> u32 { g().turn.as_ref().map_or(0, |t| t.frames_ready() as u32) }
    /// SNAC codes for frames [f0, f1): c0 (n), c1 (2n), c2 (4n) as u32.
    #[no_mangle] pub extern "C" fn codes(f0: u32, f1: u32) -> *const u32 {
        let g = g();
        let Some(t) = g.turn.as_ref() else { return core::ptr::null() };
        let (a, b, c) = t.codes(f0 as usize, f1 as usize);
        g.codes = a.into_iter().chain(b).chain(c).map(|v| v as u32).collect();
        g.codes.as_ptr()
    }
    /// Voice worker: space for 7n codes laid out as above, then decode n frames to 24 kHz audio.
    #[no_mangle] pub extern "C" fn codes_in_ptr(n: u32) -> *mut u32 { let g = g(); g.codes = vec![0; 7 * n as usize]; g.codes.as_mut_ptr() }
    #[no_mangle] pub extern "C" fn snac_decode(n: u32) -> u32 {
        let g = g();
        let Some(s) = g.snac.as_mut() else { return 0 };
        let n = n as usize;
        let c: Vec<usize> = g.codes.iter().map(|&v| v as usize).collect();
        g.audio = s.decode(&c[..n], &c[n..3 * n], &c[3 * n..7 * n], true);
        g.audio.len() as u32
    }
    #[no_mangle] pub extern "C" fn audio_ptr() -> *const f32 { g().audio.as_ptr() }

    // ---- threads (builds with the `atomics` feature) ----
    /// Memory for one helper thread's stack (and TLS block), 16-byte aligned. Called on the main instance.
    #[no_mangle] pub extern "C" fn thread_alloc(bytes: usize) -> *mut u8 {
        let v = vec![0u8; bytes + 16].leak();
        ((v.as_mut_ptr() as usize + 15) & !15) as *mut u8
    }
    /// Helper threads call this after setting their stack pointer and TLS; it never returns.
    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    #[no_mangle] pub extern "C" fn worker_entry() { crate::par::worker_entry() }
    #[no_mangle] pub extern "C" fn threads() -> u32 { crate::par::threads() as u32 }
}
