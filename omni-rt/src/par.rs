//! Tiny fork-join pool for WebAssembly threads (shared memory + memory.atomic.wait/notify).
//! Helper workers instantiate the same module on the same shared memory, set up their own stack and
//! TLS, then call `worker_entry()`, which never returns. The calling thread always takes part, and
//! `parallel_for` returns only after every helper has finished, so borrowed data stays valid.
//! Without the `atomics` target feature (single-thread builds, native tests) it runs sequentially.

pub struct SyncPtr<T>(pub *mut T);
unsafe impl<T> Sync for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}
impl<T> Clone for SyncPtr<T> { fn clone(&self) -> Self { SyncPtr(self.0) } }
impl<T> Copy for SyncPtr<T> {}
impl<T> SyncPtr<T> { #[inline(always)] pub fn get(&self) -> *mut T { self.0 } }

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
mod imp {
    use core::arch::wasm32::{memory_atomic_notify, memory_atomic_wait32};
    use core::sync::atomic::{AtomicI32, AtomicUsize, Ordering::*};

    static GEN: AtomicI32 = AtomicI32::new(0);
    static PENDING: AtomicI32 = AtomicI32::new(0);
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    static TOTAL: AtomicUsize = AtomicUsize::new(0);
    static HELPERS: AtomicI32 = AtomicI32::new(0);
    static mut JOB: [usize; 2] = [0, 0]; // fat pointer to the current &dyn Fn(usize)

    unsafe fn run_chunks() {
        let f: &(dyn Fn(usize) + Sync) = core::mem::transmute(JOB);
        loop {
            let i = NEXT.fetch_add(1, AcqRel);
            if i >= TOTAL.load(Acquire) { break; }
            f(i);
        }
    }

    pub fn threads() -> usize { HELPERS.load(Acquire) as usize + 1 }

    pub fn worker_entry() -> ! {
        let mut seen = GEN.load(Acquire);
        HELPERS.fetch_add(1, AcqRel);
        loop {
            while GEN.load(Acquire) == seen {
                unsafe { memory_atomic_wait32(GEN.as_ptr(), seen, -1); }
            }
            seen = GEN.load(Acquire);
            unsafe { run_chunks(); }
            if PENDING.fetch_sub(1, AcqRel) == 1 {
                unsafe { memory_atomic_notify(PENDING.as_ptr(), 1); }
            }
        }
    }

    pub fn parallel_for(n: usize, f: &(dyn Fn(usize) + Sync)) {
        let h = HELPERS.load(Acquire);
        if h == 0 || n <= 1 { for i in 0..n { f(i); } return; }
        unsafe {
            JOB = core::mem::transmute(f as *const (dyn Fn(usize) + Sync));
        }
        TOTAL.store(n, Release);
        NEXT.store(0, Release);
        PENDING.store(h, Release);
        GEN.fetch_add(1, AcqRel);
        unsafe { memory_atomic_notify(GEN.as_ptr(), h as u32); run_chunks(); }
        loop {
            let p = PENDING.load(Acquire);
            if p == 0 { break; }
            unsafe { memory_atomic_wait32(PENDING.as_ptr(), p, -1); }
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "atomics")))]
mod imp {
    pub fn threads() -> usize { 1 }
    pub fn parallel_for(n: usize, f: &(dyn Fn(usize) + Sync)) { for i in 0..n { f(i); } }
}

pub use imp::*;

/// Split [0, n) into chunks of at least `min` items, a few per thread, and run them in parallel.
pub fn par_ranges(n: usize, min: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    let t = threads();
    if t == 1 || n <= min { f(0, n); return; }
    let chunks = (n / min.max(1)).min(t * 4).max(1);
    let size = (n + chunks - 1) / chunks;
    parallel_for(chunks, &|c| { let a = c * size; let b = ((c + 1) * size).min(n); if a < b { f(a, b); } });
}
