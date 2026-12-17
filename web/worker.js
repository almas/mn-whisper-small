// Speech recognition worker: loads a Whisper ONNX model with transformers.js and transcribes
// 16 kHz mono Float32Array audio sent from the page.
import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

let asr = null, loadedKey = null, device = null;

async function pickDevice(want) {
  if (want !== "wasm" && navigator.gpu) {
    try { if (await navigator.gpu.requestAdapter()) return "webgpu"; } catch (e) { /* fall through */ }
  }
  return "wasm";
}

async function load({ model, host, dtype, want }) {
  const key = JSON.stringify([model, host, dtype, want]);
  if (asr && key === loadedKey) return;
  // Treat our own server as the "remote hub": files land in the browser Cache API
  // (transformers-cache) on first download and are read from there afterwards.
  env.allowLocalModels = false;
  env.allowRemoteModels = true;
  env.remoteHost = host;
  env.remotePathTemplate = "{model}/";
  env.useBrowserCache = true;
  // onnxruntime-web defaults to at most 4 threads; phones have 6-8 cores, desktops more
  if (self.crossOriginIsolated) env.backends.onnx.wasm.numThreads = Math.min(navigator.hardwareConcurrency || 4, 8);
  device = await pickDevice(want);
  const dt = dtype[device];
  asr = await pipeline("automatic-speech-recognition", model, {
    device, dtype: dt,
    progress_callback: (p) => self.postMessage({ type: "progress", ...p }),
  });
  loadedKey = key;
  self.postMessage({ type: "ready", device, dtype: dt });
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") await load(data);
    else if (data.type === "transcribe") {
      const t0 = performance.now();
      const out = await asr(data.audio, {
        language: "mongolian", task: "transcribe",
        chunk_length_s: data.audio.length > 16000 * 30 ? 30 : undefined, stride_length_s: 5,
        num_beams: 1, max_new_tokens: 200,
      });
      const ms = performance.now() - t0;
      self.postMessage({ type: "result", id: data.id, text: out.text.trim(), ms,
                         audioSec: data.audio.length / 16000, device });
    }
  } catch (e) {
    self.postMessage({ type: "error", id: data.id, message: String(e && e.stack || e) });
  }
};
