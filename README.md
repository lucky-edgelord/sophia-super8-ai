# Sophia // Super 8

A talking-head chat app styled like a Super 8 projector. The language model, speech and lip sync all run in your browser, with no backend server.

**Live site:** https://lucky-edgelord.github.io/sophia-super8-ai/

## Features

- **Chat:** talk to Sophia. Replies stream in and are spoken sentence by sentence. Each message is answered on its own, with no memory of earlier ones.
- **Speak:** type lines and she says them word for word.
- Lip-synced video with Super 8 film effects and audio.
- 2x neural super-resolution before the Super 8 filter (512 → 1024), run on the GPU. Add `?sr=0` to the URL to compare without it.
- Fullscreen mode and a mobile layout.

## What's inside

| Job | Model / runtime |
| --- | --- |
| Chat | Sophia-25M, a small Supra-family model (Q6_K), on a custom WebAssembly runtime |
| Voice | [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) by Kyutai, ONNX on ONNX Runtime Web |
| Lip sync | SophiaTinyNet ONNX on ONNX Runtime Web |
| 2x super-resolution | Sophia SR student (12 channels, ~6k params) distilled from [dlss5-distill](https://github.com/lucky-edgelord/dlss5-distill), as WebGL2 shaders with FP16 activations |

The first load downloads about 55 MB, so give it a moment.

## Super-resolution

`docs/sr_student.js` runs a tiny network trained only on Sophia's frames to reproduce the
dlss5-distill model's 2x output. It slots into the WebGL2 FX chain right after the idle/speech
crossfade, so frames stay on the GPU: crossfade → 2x SR → Kodak LUT → Inkwell → Super 8 → RGB shift.
The film passes then run at 1024×1024, with grain size and halation radius kept at the 512 look.

- Training targets take the teacher's fine detail (eyes, lips, hair edges) and the original video's
  broad tones. The raw teacher amplifies the video's compression banding into blotches on the backdrop.
- On held-out frames the student reaches 45 dB PSNR against those targets.
- SR switches itself off if the GPU can't render to half-float textures, or if frames average over 50 ms.
- Weights are in `docs/models/sophia_sr_weights.json`. ONNX versions (FP32/FP16/INT8) and the training
  scripts are in [dlss5-distill-browser](https://github.com/lucky-edgelord/dlss5-distill-browser).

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
- **[dlss5-distill](https://github.com/lucky-edgelord/dlss5-distill)** (Apache 2.0) as the teacher for the super-resolution student. No affiliation with NVIDIA.
