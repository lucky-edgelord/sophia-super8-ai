//! sophia_rt: one WebAssembly runtime for Sophia (TTS now; lip sync and LLM to follow).
//!
//! JS calling convention (all exports are plain C ABI, no bindgen):
//!   tts_init()                      -> 0 on success (unpacks embedded weights)
//!   tts_text_ptr()                  -> *mut u8, write UTF-8 text here (TEXT_CAP bytes)
//!   tts_begin(len)                  -> number of text tokens (0 = nothing to say)
//!   tts_step()                      -> 1 while more frames follow, 0 on the last frame
//!   tts_audio_ptr()/tts_audio_len() -> f32 samples @ 24 kHz produced by the last step (1920)
//!   tts_seed(lo, hi)                   seeds the sampling noise

pub mod lip;
pub mod nn;
pub mod tok;
pub mod tts;

use std::cell::UnsafeCell;

const TEXT_CAP: usize = 4096;

struct Global {
    tts: Option<tts::Tts>,
    lip: Option<lip::Lip>,
    text: [u8; TEXT_CAP],
    noise: [f32; 32],
}

struct G(UnsafeCell<Global>);
// WebAssembly instances here are single-threaded; each worker gets its own instance.
unsafe impl Sync for G {}
static GLOBAL: G = G(UnsafeCell::new(Global { tts: None, lip: None, text: [0; TEXT_CAP], noise: [0.0; 32] }));

#[allow(clippy::mut_from_ref)]
fn g() -> &'static mut Global {
    unsafe { &mut *GLOBAL.0.get() }
}

#[no_mangle]
pub extern "C" fn tts_init() -> i32 {
    if g().tts.is_none() {
        g().tts = Some(tts::Tts::new());
    }
    0
}

#[no_mangle]
pub extern "C" fn tts_text_ptr() -> *mut u8 {
    g().text.as_mut_ptr()
}

#[no_mangle]
pub extern "C" fn tts_begin(len: usize) -> i32 {
    let len = len.min(TEXT_CAP);
    let text = String::from_utf8_lossy(&g().text[..len]).into_owned();
    match g().tts.as_mut() {
        Some(t) => t.begin(&text) as i32,
        None => -1,
    }
}

#[no_mangle]
pub extern "C" fn tts_step() -> i32 {
    match g().tts.as_mut() {
        Some(t) => t.step() as i32,
        None => -1,
    }
}

#[no_mangle]
pub extern "C" fn tts_audio_ptr() -> *const f32 {
    g().tts.as_ref().map(|t| t.audio.as_ptr()).unwrap_or(core::ptr::null())
}

#[no_mangle]
pub extern "C" fn tts_audio_len() -> usize {
    g().tts.as_ref().map(|t| t.audio.len()).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn tts_seed(lo: u32, hi: u32) {
    if let Some(t) = g().tts.as_mut() {
        t.seed(((hi as u64) << 32) | lo as u64);
    }
}

#[no_mangle]
pub extern "C" fn tts_sample_rate() -> u32 {
    24000
}

// ---- testing hooks: fixed noise per step, last latent / eos
#[no_mangle]
pub extern "C" fn tts_noise_ptr() -> *mut f32 {
    g().noise.as_mut_ptr()
}

#[no_mangle]
pub extern "C" fn tts_use_fixed_noise(on: i32) {
    let n = g().noise;
    if let Some(t) = g().tts.as_mut() {
        t.noise_override = if on != 0 { Some(n.to_vec()) } else { None };
    }
}

// ---------------------------------------------------------------- lip sync
//   lip_init()                      -> 0
//   lip_pcm_ptr(n)                  -> *mut f32: write n samples of 24 kHz sentence audio here
//   lip_set_audio(n, fps)           -> number of video frames for that audio
//   lip_face_ptr()                  -> *mut u8: 96x96 RGBA face crop for the next frame
//   lip_run(frame)                     predicts the mouth; result at lip_out_ptr() (96x96 RGBA, feathered alpha)

#[no_mangle]
pub extern "C" fn lip_init() -> i32 {
    if g().lip.is_none() {
        g().lip = Some(lip::Lip::new());
    }
    0
}

#[no_mangle]
pub extern "C" fn lip_pcm_ptr(n: usize) -> *mut f32 {
    let l = g().lip.as_mut().expect("lip_init");
    l.pcm.resize(n, 0.0);
    l.pcm.as_mut_ptr()
}

#[no_mangle]
pub extern "C" fn lip_set_audio(n: usize, fps: f64) -> i32 {
    let l = g().lip.as_mut().expect("lip_init");
    let pcm = core::mem::take(&mut l.pcm);
    let r = l.set_audio(&pcm[..n.min(pcm.len())], fps) as i32;
    l.pcm = pcm;
    r
}

#[no_mangle]
pub extern "C" fn lip_face_ptr() -> *mut u8 {
    g().lip.as_mut().expect("lip_init").face_rgba.as_mut_ptr()
}

#[no_mangle]
pub extern "C" fn lip_run(frame: usize) {
    g().lip.as_mut().expect("lip_init").run(frame);
}

#[no_mangle]
pub extern "C" fn lip_out_ptr() -> *const u8 {
    g().lip.as_ref().expect("lip_init").out_rgba.as_ptr()
}
