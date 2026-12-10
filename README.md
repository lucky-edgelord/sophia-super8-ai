# Sophia // Super 8

A talking-head chat app styled like a Super 8 projector. The language model, speech and lip sync all run in your browser, with no backend server.

**Live site:** https://lucky-edgelord.github.io/sophia-super8-ai/

## Features

- **Chat:** talk to Sophia. Each message is answered on its own, with no memory of earlier ones.
- **Speak:** type lines and she says them word for word.
- Lip-synced video with Super 8 film effects and audio.
- Fullscreen mode and a mobile layout.

## What's inside

| Job | Model / runtime |
| --- | --- |
| Chat | Supra 2.5 65M (Q4_K_M) on a custom WebAssembly runtime |
| Voice | Pocket TTS ONNX on ONNX Runtime Web |
| Lip sync | SophiaTinyNet ONNX on ONNX Runtime Web (WebGPU, with WebAssembly fallback) |

The first load downloads about 90 MB or more, so give it a moment.

## Run locally

```sh
python3 -m http.server 8000 -d docs
```

Then open http://localhost:8000. Opening `index.html` directly from disk will not work.

## Deploy with GitHub Pages

In the repository's **Settings → Pages**, choose **Deploy from a branch**, then branch `main` and folder `/docs`.
