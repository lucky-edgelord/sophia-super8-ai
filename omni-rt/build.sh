#!/bin/sh
# Rebuild the three WASM variants of the Mini-Omni2 engine into ../docs/omni/.
# Needs Rust stable + nightly (for threads): rustup toolchain install nightly -c rust-src -t wasm32-unknown-unknown
set -e
cd "$(dirname "$0")"
MT="-C target-feature=+atomics,+bulk-memory,+mutable-globals -C link-arg=--shared-memory -C link-arg=--import-memory -C link-arg=--max-memory=4294967296 -C link-arg=--export=__stack_pointer -C link-arg=--export=__wasm_init_tls -C link-arg=--export=__tls_size -C link-arg=--export=__tls_align"
RUSTFLAGS="$MT -C target-feature=+simd128,+relaxed-simd" cargo +nightly build -Zbuild-std=std,panic_abort --release --target wasm32-unknown-unknown --lib --target-dir target/mt
RUSTFLAGS="$MT -C target-feature=+simd128" cargo +nightly build -Zbuild-std=std,panic_abort --release --target wasm32-unknown-unknown --lib --target-dir target/mtp
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-unknown-unknown --lib --target-dir target/st
cp target/mt/wasm32-unknown-unknown/release/omni_rt.wasm ../docs/omni/omni_mt.wasm
cp target/mtp/wasm32-unknown-unknown/release/omni_rt.wasm ../docs/omni/omni_mtp.wasm
cp target/st/wasm32-unknown-unknown/release/omni_rt.wasm ../docs/omni/omni_st.wasm
