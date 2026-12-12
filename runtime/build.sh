#!/bin/sh
# Build docs/sophia_rt.wasm (SIMD128) and docs/sophia_rt_rs.wasm (SIMD128 + relaxed SIMD).
# Needs: rustup target add wasm32-unknown-unknown. rt_loader.js picks the build at runtime.
set -e
cd "$(dirname "$0")"
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-unknown-unknown --lib --target-dir target/simd128
RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd" cargo build --release --target wasm32-unknown-unknown --lib --target-dir target/relaxed
cp target/simd128/wasm32-unknown-unknown/release/sophia_rt.wasm ../docs/sophia_rt.wasm
cp target/relaxed/wasm32-unknown-unknown/release/sophia_rt.wasm ../docs/sophia_rt_rs.wasm
ls -la ../docs/sophia_rt.wasm ../docs/sophia_rt_rs.wasm
