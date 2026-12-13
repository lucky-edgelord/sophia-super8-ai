// Shared loader for Sophia's llama.cpp engine (sophia_brain.wasm, built from llama-cpp-rs with Emscripten,
// threads + SIMD + mtmd). Models are downloaded once into Cache Storage and mounted read-only (WORKERFS),
// so the file bytes are never copied into WebAssembly memory.
import createBrain from "./sophia_brain.js";

const CACHE = "sophia-llm-v1";
export const MODELS = {
  lm: { repo: "mradermacher/SmolVLM-500M-Instruct-GGUF", file: "SmolVLM-500M-Instruct.Q4_K_M.gguf" },
  mmproj: { repo: "ggml-org/SmolVLM-500M-Instruct-GGUF", file: "mmproj-SmolVLM-500M-Instruct-Q8_0.gguf" },
};
export const modelUrl = (m, host) => host ? `${host}${m.repo}/${m.file}` : `https://huggingface.co/${m.repo}/resolve/main/${m.file}`;

/** Fetch a model file as a Blob, from Cache Storage when possible. onBytes(got, total) reports progress. */
export async function fetchBlob(url, onBytes) {
  let cache = null;
  try { cache = await caches.open(CACHE); const hit = await cache.match(url); if (hit) { const b = await hit.blob(); onBytes(b.size, b.size); return b; } } catch {}
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length; onBytes(got, total || got); }
  const blob = new Blob(parts);
  if (cache) await cache.put(url, new Response(blob)).catch(() => {});
  return blob;
}

/** Start an engine instance and mount the given blobs at /m/<name>. */
export async function startEngine(blobs) {
  const M = await createBrain({ print: () => {}, printErr: (s) => { if (/error|fail|brain_/i.test(s)) console.warn("[llama]", s); } });
  M.FS.mkdir("/m");
  M.FS.mount(M.WORKERFS, { blobs: Object.entries(blobs).map(([name, data]) => ({ name, data })) }, "/m");
  const cstr = (s) => { const n = M.lengthBytesUTF8(s) + 1, p = M._malloc(n); M.stringToUTF8(s, p, n); return p; };
  return { M, cstr };
}
