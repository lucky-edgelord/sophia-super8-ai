# Sophia // Super 8

A talking-head chat app styled like a Super 8 projector. The language model, speech and lip sync all run in your browser, with no backend server.

**Live site:** https://lucky-edgelord.github.io/sophia-super8-ai/

## Features

- **Chat:** talk to Sophia. She remembers the last two exchanges.
- **Speak:** type lines and she says them word for word.
- Lip-synced video with Super 8 film effects and audio.
- Fullscreen mode and a mobile layout.

## What's inside

| Job | Model / runtime |
| --- | --- |
| Chat | SmolLM2-135M-Instruct (Q4_K_M GGUF) on wllama |
| Voice | Pocket TTS ONNX on ONNX Runtime Web |
| Lip sync | SophiaTinyNet ONNX on ONNX Runtime Web |

The first load downloads well over 100 MB, so give it a moment. Some browsers may also fetch a fallback wllama build from jsDelivr.

## Run locally

```sh
python3 -m http.server 8000 -d docs
```

Then open http://localhost:8000. Opening `index.html` directly from disk will not work.

## Deploy with GitHub Pages

In the repository's **Settings → Pages**, choose **Deploy from a branch**, then branch `main` and folder `/docs`.

## Model file parts

GitHub rejects files over 100 MB, so the GGUF model is stored as three parts in `docs/models/`. The page joins them while loading. To rebuild the single file:

```sh
cat docs/models/SmolLM2-135M-Instruct-Q4_K_M.gguf.part* > SmolLM2-135M-Instruct-Q4_K_M.gguf
```
