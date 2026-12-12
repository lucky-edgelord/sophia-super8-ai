# Sophia // Super 8

A talking-head chat app styled like a Super 8 projector. The language model, speech and lip sync all run in your browser, with no backend server.

**Live site:** https://lucky-edgelord.github.io/sophia-super8-ai/

## Features

- **Chat:** talk to Sophia. Replies stream in and are spoken sentence by sentence. Each message is answered on its own, with no memory of earlier ones.
- **Speak:** type lines and she says them word for word.
- Lip-synced video with Super 8 film effects and audio.
- Fullscreen mode and a mobile layout.

## What's inside

| Job | Model | Runs on |
| --- | --- | --- |
| Chat | Sophia-25M, a small Supra-family model (Q6_K) | llm.asm WebAssembly engine |
| Voice | [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) 2M by Kyutai (Vera voice) | sophia_rt (Rust) |
| Lip sync | SophiaTinyNet + Wav2Lip mel spectrogram | sophia_rt (Rust) |

Everything ships in **one file**, `docs/sophia_rt.wasm` (or `sophia_rt_rs.wasm` on browsers with
relaxed SIMD; `rt_loader.js` picks one, and only that one is downloaded). The first load is about
40 MB, so give it a moment.

## The runtime (`runtime/`)

`sophia_rt` is a Rust crate compiled to WebAssembly. It contains:

- **TTS:** tokenizer, text embedding, flow-LM transformer, flow head and a streaming Mimi decoder,
  ported from Kyutai's reference code. With the same random noise, its audio matches the original ONNX
  export to within 58–71 dB below the voice.
- **Lip sync:** the Wav2Lip mel spectrogram (bit-identical to the old `mel.js`) and SophiaTinyNet
  (pixels within 1/255 of the ONNX model).
- **LLM:** the llm.asm engine builds and the chat model, carried unchanged as WebAssembly *custom
  sections*. Custom sections are not copied into instance memory, so the voice and lip instances don't
  pay for the 30 MB model. The LLM worker reads them with `WebAssembly.Module.customSections`.

The page downloads and compiles the file once, then sends the compiled module to three workers (LLM,
voice, lip sync), so all three keep running in parallel. Measured in V8 on one thread, against the old
ONNX Runtime Web setup:

| | ONNX Runtime Web | sophia_rt |
| --- | --- | --- |
| Speech for a 2.2 s sentence | 401 ms | 72 ms (relaxed SIMD) / 114 ms (SIMD128) |
| Lip-sync net, per video frame | 14.8 ms (main thread) | 10.4 ms (in a worker) |

Build with `runtime/build.sh` (needs Rust and `rustup target add wasm32-unknown-unknown`). The weight
blobs in `runtime/assets` are made from the original models by `runtime/tools/pack_tts.py` and
`pack_lip.py`.

## Threads on GitHub Pages

Multithreaded WASM for the LLM needs a cross-origin-isolated page, which needs COOP/COEP
headers that GitHub Pages can't send. `docs/coi-serviceworker.js`
([coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker), MIT) adds them in a service worker.
It touches only the page and worker scripts, so large files load at full speed. The first visit reloads
once. Without service workers (e.g. WebXDC) everything still runs, on one thread.

## Run locally

```sh
python3 -m http.server 8000 -d docs
```

Then open http://localhost:8000. Opening `index.html` directly from disk will not work.

## Deploy with GitHub Pages

In the repository's **Settings → Pages**, choose **Deploy from a branch**, then branch `main` and folder `/docs`.

## Credits

- **[SupraLabs](https://huggingface.co/SupraLabs)** for the Supra 2.5 language model family that the chat model is built on.
- **[Kyutai](https://kyutai.org/pocket-tts)** for [Pocket TTS](https://github.com/kyutai-labs/pocket-tts), the lightweight text-to-speech model that gives Sophia her voice. Paper: [arXiv:2509.06926](https://arxiv.org/abs/2509.06926).
- **[llm.asm](https://github.com/alesha-pro/llm.asm)** (MIT), which the chat engine is based on.
