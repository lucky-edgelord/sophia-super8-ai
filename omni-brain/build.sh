#!/bin/bash
# Build Sophia's llama.cpp brain for the browser (threads + SIMD + mtmd) and copy it into the site.
set -e
source /tmp/emsdk/emsdk_env.sh >/dev/null 2>&1
cd /tmp/llrs
export LIBCLANG_PATH=/tmp/llvm21/LLVM-21.1.8-Linux-X64/lib RUSTUP_TOOLCHAIN=nightly
export CFLAGS_wasm32_unknown_emscripten="-msimd128 -pthread" CXXFLAGS_wasm32_unknown_emscripten="-msimd128 -pthread"
EXPORTS=_brain_load,_brain_prepare,_brain_ask,_brain_next,_brain_stop,_brain_marker,_brain_see,_brain_embd_ptr,_brain_set_seen,_brain_n_embd,_malloc,_free
export RUSTFLAGS="-C target-feature=+atomics,+bulk-memory,+simd128 -C panic=abort -C link-arg=-pthread -C link-arg=-sPTHREAD_POOL_SIZE=4 -C link-arg=-sALLOW_MEMORY_GROWTH=1 -C link-arg=-sMAXIMUM_MEMORY=4GB -C link-arg=-sINITIAL_MEMORY=128MB -C link-arg=-sSTACK_SIZE=8MB -C link-arg=-sMODULARIZE=1 -C link-arg=-sEXPORT_ES6=1 -C link-arg=-sEXPORT_NAME=createBrain -C link-arg=-sENVIRONMENT=web,worker -C link-arg=-sFORCE_FILESYSTEM=1 -C link-arg=-lworkerfs.js -C link-arg=-sINVOKE_RUN=0 -C link-arg=-sEXPORTED_FUNCTIONS=$EXPORTS -C link-arg=-sEXPORTED_RUNTIME_METHODS=FS,WORKERFS,HEAPU8,HEAPF32,UTF8ToString,stringToUTF8,lengthBytesUTF8"
cargo build -Zbuild-std=std,panic_abort --release --target wasm32-unknown-emscripten -p sophia-brain 2>&1 | grep -E "^error|wasm-ld: error" -A7 | head -20
cp target/wasm32-unknown-emscripten/release/sophia-brain.js /home/claude/sophia-super8-ai/docs/omni/llm/sophia_brain.js
cp target/wasm32-unknown-emscripten/release/sophia_brain.wasm /home/claude/sophia-super8-ai/docs/omni/llm/
ls -la /home/claude/sophia-super8-ai/docs/omni/llm/sophia_brain.*
