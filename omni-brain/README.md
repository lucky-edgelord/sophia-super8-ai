# Sophia's brain: llama.cpp in the browser

`src/main.rs` is a small program on [llama-cpp-rs](https://github.com/eugenehp/llama-cpp-rs) (`llama-cpp-4`, with
`mtmd` multimodal support), compiled to WebAssembly with Emscripten, threads and SIMD. The Omni page runs it as Sophia's **brain**
(`docs/omni/brain.js`) with Qwen3-0.6B Q4_K_M: `brain_prepare` reads the system prompt and the latest camera caption
(from Florence-2 in `docs/omni/eyes.js`) into the KV cache while Sophia is idle; `brain_ask` then reads only the
question, and `brain_next` streams the answer.

The engine can also run a vision model: `brain_load` with an mmproj file, plus `brain_see` / `brain_set_seen`
(used by the earlier SmolVLM-500M version of the page).

## Build

1. `git clone --recursive https://github.com/eugenehp/llama-cpp-rs` and copy this folder to `examples/sophia-brain`
   (add it to the workspace members).
2. Apply `llama-cpp-sys-4-emscripten-mtmd.patch`: llama.cpp skips its tools (and so `mtmd`) under Emscripten; the
   patch builds `libmtmd` standalone instead (`LLAMA_BUILD_MTMD`).
3. Install the Emscripten SDK, the nightly Rust toolchain with `wasm32-unknown-emscripten`, and a libclang ≥ 21 for
   bindgen (Emscripten's libc++ headers need it); adjust the paths at the top of `build.sh`, then run it.
