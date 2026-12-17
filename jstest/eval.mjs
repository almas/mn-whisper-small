// Check an exported ONNX model with transformers.js under Node (onnxruntime-node, CPU):
//   node jstest/eval.mjs dist/mn-whisper-small q4 [n=100] [encoder_dtype]
// Prints CER/WER on the first n distinct FLEURS test sentences and the CPU real-time factor.
import { pipeline, env } from "@huggingface/transformers";
import fs from "node:fs";
import path from "node:path";
import wavefile from "wavefile";
const { WaveFile } = wavefile;

const [dir, dtype = "q8", n = "100", encDtype] = process.argv.slice(2);
const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
env.allowRemoteModels = false;
env.localModelPath = path.dirname(path.resolve(dir)) + "/";
const asr = await pipeline("automatic-speech-recognition", path.basename(dir), {
  dtype: { encoder_model: encDtype || dtype, decoder_model_merged: dtype },
});

export const norm = (s) => s.toLowerCase().replaceAll("ё", "е").replace(/[^\p{L}\p{N}_\s]/gu, " ")
  .replace(/\s+/g, " ").trim();
function lev(a, b) {
  const d = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    let prev = d[0]; d[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const t = d[j];
      d[j] = Math.min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] === b[j - 1] ? 0 : 1));
      prev = t;
    }
  }
  return d[b.length];
}

const seen = new Set(), items = [];
for (const line of fs.readFileSync(`${root}/data/fleurs_mn_test.tsv`, "utf8").split("\n")) {
  const r = line.split("\t");
  if (r.length > 2 && !seen.has(r[2])) { seen.add(r[2]); items.push([r[1], r[2]]); }
}
let ce = 0, cn = 0, we = 0, wn = 0, audio = 0, wall = 0;
for (const [wav, ref] of items.slice(0, +n)) {
  const w = new WaveFile(fs.readFileSync(`${root}/data/fleurs/test/${wav}`));
  w.toBitDepth("32f"); w.toSampleRate(16000);
  let s = w.getSamples(false, Float32Array);
  if (Array.isArray(s)) s = s[0];
  const t0 = performance.now();
  const out = await asr(s, { language: "mongolian", task: "transcribe", max_new_tokens: 200 });
  wall += (performance.now() - t0) / 1000; audio += s.length / 16000;
  const R = norm(ref), H = norm(out.text);
  ce += lev([...R], [...H]); cn += [...R].length;
  const rw = R.split(" "), hw = H.split(" ");
  we += lev(rw, hw); wn += rw.length;
}
console.log(JSON.stringify({ dir, dtype, encDtype: encDtype || dtype, n: +n,
  cer: +(100 * ce / cn).toFixed(2), wer: +(100 * we / wn).toFixed(2),
  audio_s: +audio.toFixed(1), wall_s: +wall.toFixed(1), rtf_cpu: +(wall / audio).toFixed(3) }));
