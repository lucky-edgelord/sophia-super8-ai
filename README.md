# Sophia // Super 8

A talking-head chat app styled like a Super 8 projector. The language model, speech and lip sync all run in your browser, with no backend server.

**Live site:** https://lucky-edgelord.github.io/sophia-super8-ai/

**Omni page (camera + mic, she talks back):** https://lucky-edgelord.github.io/sophia-super8-ai/omni.html

## Features

- **Chat:** talk to Sophia. Replies stream in and are spoken sentence by sentence. Each message is answered on its own, with no memory of earlier ones.
- **Speak:** type lines and she says them word for word.
- Lip-synced video with Super 8 film effects and audio.
- Fullscreen mode and a mobile layout.

## What's inside

| Job | Model / runtime |
| --- | --- |
| Chat | Sophia-25M, a small Supra-family model (Q6_K), on a custom WebAssembly runtime |
| Voice | [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) by Kyutai, ONNX on ONNX Runtime Web |
| Lip sync | SophiaTinyNet ONNX on ONNX Runtime Web |

The first load downloads about 55 MB, so give it a moment.

## Threads on GitHub Pages

Multithreaded WASM (LLM, TTS, lip sync) needs a cross-origin-isolated page, which needs COOP/COEP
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
- **[ONNX Runtime Web](https://onnxruntime.ai/)** for running the voice and lip-sync models in the browser.


## Omni page: camera + mic, no text (`docs/omni.html`)

**Open it:** https://lucky-edgelord.github.io/sophia-super8-ai/omni.html

A second Sophia page whose only controls are **mic**, **camera** and **fullscreen**. You talk; she answers
out loud, with lip sync, and if the camera is on she can see you. Everything runs in the browser.

- **Model:** [Mini-Omni2](https://huggingface.co/gpt-omni/mini-omni2) (MIT): Whisper-small ears, CLIP ViT-B/32 eyes,
  Qwen2-0.5B brain that speaks directly (SNAC 24 kHz codec). Same SophiaTinyNet lip sync and Super 8 look as the main page.
- **Engine:** a Rust → WebAssembly port in `omni-rt/` (int8 weights, relaxed-SIMD int8 dot products,
  WebAssembly threads). Verified token-for-token against the PyTorch reference.
- **Workers:** `omni/brain.js` (hear, see, think; streams speech codes) → `omni/voice.js` (SNAC decoder, int8) → page
  (playback), with `omni/lip.js` running lip sync at 24 fps on an incrementally built mel spectrogram. Voice activity detection on the mic; talking over her interrupts her.
- **Download:** ~790 MB of weights on first visit (`omni/weights/`, cached afterwards).
- **Needs:** a recent Chrome/Edge/Firefox/Safari with WebAssembly SIMD. Threads need cross-origin isolation
  (the existing `coi-serviceworker.js` provides it); without it a single-thread build is used and she will pause to buffer.
- **Rebuild:** `python3 omni-rt/export.py` (weights) and `omni-rt/build.sh` (WASM).
