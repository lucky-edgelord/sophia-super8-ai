#!/bin/sh
# Build docs/sophia_rt.wasm (WebAssembly SIMD128). Needs: rustup target add wasm32-unknown-unknown
set -e
cd "$(dirname "$0")"
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-unknown-unknown --lib
cp target/wasm32-unknown-unknown/release/sophia_rt.wasm ../docs/sophia_rt.wasm
ls -la ../docs/sophia_rt.wasm
