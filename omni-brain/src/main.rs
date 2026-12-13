//! Sophia's brain in the browser: llama.cpp (via llama-cpp-4) + mtmd vision, compiled with Emscripten.
//! JavaScript drives it through exported C functions. Two instances run in separate workers:
//!   eyes:  brain_load(model, mmproj, 0, threads, vocab_only=1); brain_see(rgb, w, h) -> floats at brain_embd_ptr()
//!   brain: brain_load(model, mmproj, n_ctx, threads, 0); brain_set_seen(embd, n, w, h);
//!          brain_begin(prefix, suffix, use_image) -> prompt tokens  (prefix + [what she sees] + suffix)
//!   brain_next(out, cap) -> bytes of the next text piece written to out, or -1 when the answer is finished
//!   brain_stop()        -> end the current answer early
//!   brain_marker(out, cap) -> the media marker string to put in the prompt
use std::ffi::{c_char, CStr};
use std::num::NonZeroU32;

use llama_cpp_4::context::params::LlamaContextParams;
use llama_cpp_4::context::LlamaContext;
use llama_cpp_4::llama_backend::LlamaBackend;
use llama_cpp_4::llama_batch::LlamaBatch;
use llama_cpp_4::model::params::LlamaModelParams;
use llama_cpp_4::model::{LlamaModel, Special};
use llama_cpp_4::mtmd::{MtmdBitmap, MtmdContext, MtmdContextParams, MtmdInputChunks, MtmdInputText};
use llama_cpp_4::token::LlamaToken;

struct Brain {
    model: &'static LlamaModel,
    mtmd: Option<MtmdContext>,
    ctx: Option<LlamaContext<'static>>,
    seen: Option<(MtmdInputChunks, usize, Vec<f32>)>, // tokenized marker, image chunk index, embeddings
    embd: Vec<f32>,
    n_past: i32,
    n_base: i32, // KV positions holding the prepared prefix (+ image)
    recent: Vec<LlamaToken>,
    generated: usize,
    done: bool,
    pending: Vec<u8>, // bytes of a UTF-8 character split across tokens
}

static mut BRAIN: Option<Brain> = None;
static mut BACKEND: Option<LlamaBackend> = None;
const MAX_NEW: usize = 120;

fn brain() -> Option<&'static mut Brain> { unsafe { (*std::ptr::addr_of_mut!(BRAIN)).as_mut() } }
fn cstr<'a>(p: *const c_char) -> &'a str { unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("") }

#[no_mangle]
pub extern "C" fn brain_load(model_path: *const c_char, mmproj_path: *const c_char, n_ctx: u32, n_threads: i32, vocab_only: i32) -> i32 {
    let r = (|| -> Result<(), String> {
        let backend = unsafe { (*std::ptr::addr_of_mut!(BACKEND)).get_or_insert(LlamaBackend::init().map_err(|e| e.to_string())?) };
        let backend: &'static LlamaBackend = unsafe { &*(backend as *const LlamaBackend) };
        let mp = LlamaModelParams::default().with_vocab_only(vocab_only != 0).with_load_mode(llama_cpp_4::model::params::LlamaLoadMode::None);
        let model = LlamaModel::load_from_file(backend, cstr(model_path), &mp).map_err(|e| e.to_string())?;
        let model: &'static LlamaModel = Box::leak(Box::new(model));
        let mm = cstr(mmproj_path);
        let mtmd = if mm.is_empty() { None } else {
            let p = MtmdContextParams::default().use_gpu(false).n_threads(n_threads).print_timings(false).warmup(false);
            Some(MtmdContext::init_from_file(mm, model, p).map_err(|e| e.to_string())?)
        };
        let ctx = if vocab_only != 0 { None } else {
            let cp = LlamaContextParams::default()
                .with_n_ctx(NonZeroU32::new(n_ctx))
                .with_n_batch(512)
                .with_n_threads(n_threads)
                .with_n_threads_batch(n_threads);
            Some(model.new_context(backend, cp).map_err(|e| e.to_string())?)
        };
        unsafe { *std::ptr::addr_of_mut!(BRAIN) = Some(Brain { model, mtmd, ctx, seen: None, embd: vec![], n_past: 0, n_base: 0, recent: vec![], generated: 0, done: true, pending: vec![] }); }
        Ok(())
    })();
    match r { Ok(()) => 0, Err(e) => { eprintln!("brain_load: {e}"); -1 } }
}

#[no_mangle]
pub extern "C" fn brain_marker(out: *mut u8, cap: usize) -> i32 {
    let m = MtmdContext::default_marker().as_bytes();
    let n = m.len().min(cap);
    unsafe { std::ptr::copy_nonoverlapping(m.as_ptr(), out, n); }
    n as i32
}

/// Tokenize the media marker with a bitmap; returns the chunks and the image chunk's index.
fn image_chunks(mtmd: &mut MtmdContext, bm: &MtmdBitmap) -> Result<(MtmdInputChunks, usize), String> {
    let mut chunks = MtmdInputChunks::new();
    mtmd.tokenize(&MtmdInputText::new(MtmdContext::default_marker(), false, true), &[bm], &mut chunks).map_err(|e| e.to_string())?;
    let idx = (0..chunks.len()).find(|&i| chunks.get(i).map_or(false, |c| c.chunk_type() == llama_cpp_4::mtmd::MtmdInputChunkType::Image)).ok_or("no image chunk")?;
    Ok((chunks, idx))
}

/// Eyes: encode one RGB frame with the vision tower. Returns the number of floats at brain_embd_ptr().
#[no_mangle]
pub extern "C" fn brain_see(rgb: *const u8, w: u32, h: u32, n_embd: u32) -> i32 {
    let Some(b) = brain() else { return -1 };
    let r = (|| -> Result<i32, String> {
        let mtmd = b.mtmd.as_mut().ok_or("no mmproj")?;
        let data = unsafe { std::slice::from_raw_parts(rgb, (w * h * 3) as usize) };
        let bm = MtmdBitmap::from_rgb(w, h, data).map_err(|e| e.to_string())?;
        let (chunks, idx) = image_chunks(mtmd, &bm)?;
        let chunk = chunks.get(idx).unwrap();
        mtmd.encode_chunk(b.model, &chunk).map_err(|e| e.to_string())?;
        // Read the output directly: with a vocab-only model the crate's own length bookkeeping reports 0.
        let n = chunk.n_tokens() * n_embd as usize;
        let p = unsafe { llama_cpp_sys_4::mtmd_get_output_embd(mtmd.as_ptr()) };
        if p.is_null() || n == 0 { return Err(format!("no embeddings (n={n})")); }
        b.embd = unsafe { std::slice::from_raw_parts(p, n) }.to_vec();
        Ok(b.embd.len() as i32)
    })();
    match r { Ok(n) => n, Err(e) => { eprintln!("brain_see: {e}"); -1 } }
}

/// Width of the language model's input embeddings (the eyes need it; a vocab-only model cannot tell).
#[no_mangle]
pub extern "C" fn brain_n_embd() -> i32 { brain().map_or(0, |b| b.model.n_embd()) }

#[no_mangle]
pub extern "C" fn brain_embd_ptr() -> *mut f32 { brain().map_or(std::ptr::null_mut(), |b| b.embd.as_mut_ptr()) }

/// Brain: take the eyes' embeddings for a w x h frame (copied from `embd`, n floats).
#[no_mangle]
pub extern "C" fn brain_set_seen(embd: *const f32, n: usize, w: u32, h: u32) -> i32 {
    let Some(b) = brain() else { return -1 };
    let r = (|| -> Result<(), String> {
        let mtmd = b.mtmd.as_mut().ok_or("no mmproj")?;
        // same-sized blank frame: only the chunk's layout is needed, the pixels come from the eyes
        let blank = vec![0u8; (w * h * 3) as usize];
        let bm = MtmdBitmap::from_rgb(w, h, &blank).map_err(|e| e.to_string())?;
        let (chunks, idx) = image_chunks(mtmd, &bm)?;
        let want = chunks.get(idx).unwrap().n_tokens() * b.model.n_embd() as usize;
        if want != n { return Err(format!("embedding size {n} != {want}")); }
        let v = unsafe { std::slice::from_raw_parts(embd, n) }.to_vec();
        b.seen = Some((chunks, idx, v));
        Ok(())
    })();
    match r { Ok(()) => 0, Err(e) => { eprintln!("brain_set_seen: {e}"); -1 } }
}

fn eval_text(b: &mut Brain, text: &str, add_special: bool) -> Result<(), String> {
    let toks = b.model.str_to_token_with_special(text, if add_special { llama_cpp_4::model::AddBos::Always } else { llama_cpp_4::model::AddBos::Never }, Special::Tokenize).map_err(|e| e.to_string())?;
    let ctx = b.ctx.as_mut().ok_or("no context")?;
    for part in toks.chunks(512) {
        let mut batch = LlamaBatch::new(part.len(), 1);
        for (i, t) in part.iter().enumerate() { batch.add(*t, b.n_past + i as i32, &[0], i + 1 == part.len()).map_err(|e| e.to_string())?; }
        ctx.decode(&mut batch).map_err(|e| e.to_string())?;
        b.n_past += part.len() as i32;
    }
    Ok(())
}

/// While idle: read the system prompt (+ the latest view from the eyes) into the KV cache.
#[no_mangle]
pub extern "C" fn brain_prepare(prefix: *const c_char, use_image: i32) -> i32 {
    let Some(b) = brain() else { return -1 };
    let Some(ctx) = b.ctx.as_mut() else { return -1 };
    ctx.clear_kv_cache();
    b.n_past = 0; b.n_base = 0; b.done = true;
    let r = (|| -> Result<i32, String> {
        eval_text(b, cstr(prefix), true)?;
        if use_image != 0 {
            if let (Some(mtmd), Some((chunks, idx, embd))) = (b.mtmd.as_mut(), b.seen.as_ref()) {
                let chunk = chunks.get(*idx).unwrap();
                let mut np = b.n_past;
                mtmd.decode_image_chunk(b.ctx.as_mut().unwrap(), &chunk, embd, b.n_past, 0, 512, &mut np).map_err(|e| e.to_string())?;
                b.n_past = np;
            }
        }
        b.n_base = b.n_past;
        Ok(b.n_base)
    })();
    match r { Ok(n) => n, Err(e) => { eprintln!("brain_prepare: {e}"); -1 } }
}

/// Answer: drop the previous answer, keep the prepared prefix, read the question (suffix) and start.
#[no_mangle]
pub extern "C" fn brain_ask(suffix: *const c_char) -> i32 {
    let Some(b) = brain() else { return -1 };
    let Some(ctx) = b.ctx.as_mut() else { return -1 };
    let _ = ctx.clear_kv_cache_seq(Some(0), Some(b.n_base as u32), None);
    b.n_past = b.n_base; b.recent.clear(); b.generated = 0; b.done = false; b.pending.clear();
    let before = b.n_past;
    match eval_text(b, cstr(suffix), false) { Ok(()) => b.n_past - before, Err(e) => { eprintln!("brain_ask: {e}"); b.done = true; -1 } }
}

#[no_mangle]
pub extern "C" fn brain_stop() { if let Some(b) = brain() { b.done = true; } }

#[no_mangle]
pub extern "C" fn brain_next(out: *mut u8, cap: usize) -> i32 {
    let Some(b) = brain() else { return -1 };
    loop {
        if b.done || b.generated >= MAX_NEW { b.done = true; return -1; }
        // greedy, with a light repetition penalty over the last 64 tokens (small models love to loop)
        let Some(ctx) = b.ctx.as_mut() else { return -1 };
        let mut logits = ctx.get_logits().to_vec();
        for t in b.recent.iter().rev().take(64) {
            let l = &mut logits[t.0 as usize];
            *l = if *l > 0.0 { *l / 1.15 } else { *l * 1.15 };
        }
        let (best, _) = logits.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a });
        let tok = LlamaToken::new(best as i32);
        if b.model.is_eog_token(tok) { b.done = true; return -1; }
        let mut batch = LlamaBatch::new(1, 1);
        if batch.add(tok, b.n_past, &[0], true).is_err() || b.ctx.as_mut().unwrap().decode(&mut batch).is_err() { b.done = true; return -1; }
        b.n_past += 1;
        b.generated += 1;
        b.recent.push(tok);
        let piece = b.model.token_to_bytes(tok, Special::Plaintext).unwrap_or_default();
        b.pending.extend_from_slice(&piece);
        // hand back only complete UTF-8
        let valid = match std::str::from_utf8(&b.pending) { Ok(s) => s.len(), Err(e) => e.valid_up_to() };
        if valid == 0 { continue; }
        let n = valid.min(cap);
        unsafe { std::ptr::copy_nonoverlapping(b.pending.as_ptr(), out, n); }
        b.pending.drain(..n);
        return n as i32;
    }
}

fn main() {}
