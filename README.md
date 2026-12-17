# mn-whisper-small — Mongolian speech recognition that runs in the browser

Small Whisper models fine-tuned for **Mongolian (Cyrillic)** speech-to-text, exported to ONNX for
[transformers.js](https://github.com/huggingface/transformers.js) so transcription runs
**client-side** (WebGPU, falling back to WASM), including on phones. Code is MIT. All weights and
training data are commercially usable (no NC data, no scraped audio).

| model | params | download (default weights) | FLEURS CER / WER | CV-24 test CER / WER |
|---|---|---|---|---|
| **mn-whisper-small** (this repo) | 242 M | **211 MB** (q4 encoder + q8 decoder) | **12.6% / 34.0%** | **14.5% / 36.6%** |
| **mn-whisper-base** (this repo, distilled from small) | 73 M | **68 MB** (q4 encoder + q8 decoder) | **15.5% / 40.1%** | **16.3% / 41.0%** |
| teacher: BuzzASR/mongolian (Whisper-large-v3, server-side) | 1.55 B | 2.9 GB | 8.7% / 23.0% (beam 5) | 0.8%\* |

Greedy decoding (what transformers.js does), full-precision PyTorch weights. FLEURS = first 300
distinct sentences of FLEURS `mn_mn` test (same protocol as mn-voice-ocr's baseline);
CV = all 1,934 clips of the Common Voice 24.0 `mn` test split. CER/WER after lowercasing,
ё→е and removing punctuation (`mnw/common.py`).
\*The teacher was evidently trained on the CV test set; its CV number is not comparable.
With beam search 5 (PyTorch) mn-whisper-small reaches 11.0% (FLEURS) / 12.4% (CV).

## Browser demo

```bash
python web/serve.py          # http://127.0.0.1:8791 ; web/models -> a folder of models with models.json
                             # (dist/ from export_onnx.py, or release/browser/ from package_release.py)
```

`web/index.html` is a minimal page: a text box with a microphone button (records, then
transcribes in a Web Worker), a first-use dialog with download progress, and a benchmark over 12
bundled FLEURS clips that reports CER and real-time factor. Models are fetched from
`web/models/` (= `dist/`) and stored in the browser's Cache API (`transformers-cache`), so the
second visit downloads nothing (checked: no `.onnx` requests after reload). `serve.py` sets
COOP/COEP headers so ONNX Runtime can use multi-threaded WASM.

Measured in the Claude desktop app's built-in browser (Chromium 156, Linux, x86 desktop; no WebGPU
adapter there, so these are **WASM** numbers, 8 threads), 12 FLEURS clips, 119 s of audio, while other GPU/CPU jobs were running on the machine:

| model / weights | download | CER (12 clips) | RTF (processing ÷ audio) |
|---|---|---|---|
| small, q4 enc + q8 dec | 211 MB | 10.3% | 0.87 – 1.82 |
| base, q4 enc + q8 dec | 68 MB | 13.1% | 0.38 – 0.61 |

RTF ranges are repeated runs under different background load (and a hidden browser pane);
the CER is identical between runs.

The microphone path (MediaRecorder → decode → transcribe → insert into the text box) was
checked by feeding a FLEURS clip through a stand-in `getUserMedia`; a real microphone and the
permission prompt were not exercised in automation.

RTF < 1 means faster than real time. Phones are typically 2–5× slower than this desktop on
WASM; on phones without WebGPU, **mn-whisper-base** is the practical choice, while small is the
better choice on desktops and on devices with WebGPU (not measured here: the test browser had no
WebGPU adapter).

## Weights (download)

Release [v1.0](https://github.com/almas/mn-whisper-small/releases/tag/v1.0) has the default
browser weights (4-bit encoder + 8-bit decoder) with config and tokenizer, one archive per model:

| asset | size (packed / unpacked) |
|---|---|
| [mn-whisper-small-browser-q4q8.tar.gz](https://github.com/almas/mn-whisper-small/releases/download/v1.0/mn-whisper-small-browser-q4q8.tar.gz) | 164.5 MB / 225.6 MB |
| [mn-whisper-base-browser-q4q8.tar.gz](https://github.com/almas/mn-whisper-small/releases/download/v1.0/mn-whisper-base-browser-q4q8.tar.gz) | 52.7 MB / 75.8 MB |
| [SHA256SUMS.txt](https://github.com/almas/mn-whisper-small/releases/download/v1.0/SHA256SUMS.txt) | checksums of every file |

Each archive unpacks to the folder transformers.js loads:

```
mn-whisper-small/
  config.json  generation_config.json  preprocessor_config.json
  tokenizer.json  tokenizer_config.json  LICENSE
  onnx/encoder_model_q4.onnx                 # dtype "q4"
  onnx/decoder_model_merged_quantized.onnx   # dtype "q8"
```

Serve the parent folder (e.g. `https://example.org/models/`), set `env.remoteHost` to it and
`env.remotePathTemplate = "{model}/"`, and load `"mn-whisper-small"` or `"mn-whisper-base"`
with `dtype: { encoder_model: "q4", decoder_model_merged: "q8" }` (see `web/worker.js`).
`scripts/package_release.py` builds these folders (plus a `models.json` for the demo page) from
`dist/`. Other precisions (fp32/fp16/q8/q4 for both graphs) can be rebuilt with
`scripts/export_onnx.py`.

## ONNX export and quantisation

`scripts/export_onnx.py CKPT dist/NAME` writes the transformers.js layout
(`config.json`, tokenizer, `onnx/encoder_model*.onnx`, `onnx/decoder_model_merged*.onnx`):

| file suffix | transformers.js `dtype` | small enc / dec (MB) | base enc / dec (MB) |
|---|---|---|---|
| (none) | `fp32` | 336 / 587 | 79 / 199 |
| `_fp16` | `fp16` | 168 / 294 | 39 / 100 |
| `_quantized` | `q8` | 88 / 148 | 22 / 50 |
| `_q4` | `q4` | 63 / 131 | 18 / 57 |

q4 = 4-bit block-wise `MatMulNBits` (block 32) with the token embedding in 8 bits; the tied
output projection is untied first so it is quantised too (onnx-community's whisper-small q4
decoder is 222 MB, ours 131 MB). Accuracy of each variant through transformers.js
(Node, onnxruntime-node, first 100 FLEURS sentences, `jstest/eval.mjs`):

| small weights (encoder + decoder) | MB | CER | WER |
|---|---|---|---|
| fp32 + fp32 | 923 | 12.1% | 32.3% |
| **q4 + q8 (default)** | **211** | **12.8%** | **34.3%** |
| q8 + q8 | 236 | 13.5% | 36.2% |
| q4 + q4 | 194 | 14.2% | 38.5% |

| base weights (encoder + decoder) | MB | CER | WER |
|---|---|---|---|
| fp32 + fp32 | 277 | 15.2% | 39.9% |
| **q4 + q8 (default)** | **68** | **16.4%** | **42.5%** |
| q8 + q8 | 72 | 15.9% | 40.7% |
| q4 + q4 | 75 | 18.9% | 50.3% |

For base, q8 + q8 is slightly more accurate for 4 MB more; the release uses q4 + q8 for both
models so one loader setting fits both. Note: transformers.js only accepts `"q8"` as the dtype
name for the `_quantized` files; an unknown name such as `"quantized"` silently falls back to
the device default (q8 in the browser, fp32 in Node).

On top of the weights the browser downloads ~4 MB of tokenizer/config JSON once.
Whisper-base without distillation (same data, plain cross-entropy) scored 16.8% / 18.0%
(FLEURS / CV); distillation from small gives 15.5% / 16.3%.

Use it from a page:

```js
import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const asr = await pipeline("automatic-speech-recognition", "mn-whisper-small", {
  device: navigator.gpu ? "webgpu" : "wasm",
  dtype: { encoder_model: "q4", decoder_model_merged: "q8" },
  progress_callback: (p) => { /* show download progress */ },
});
const { text } = await asr(float32Audio16k, { language: "mongolian", task: "transcribe" });
```

(set `env.remoteHost` / `env.remotePathTemplate` to wherever the model folder is hosted; see `web/worker.js`).

## Training

* Base checkpoints: `openai/whisper-small`, `openai/whisper-base` (MIT).
* Data (69 h after filtering), all speaker- and sentence-disjoint from the CV test split:
  CV validated (24.8 h), CV "other" clips whose teacher transcript matches the prompt
  sentence (CER ≤ 15%, 33.8 h of 35.8 h), FLEURS train (10.5 h, upsampled ×2; FLEURS dev held
  out for validation). 300 CV clips from 30 held-out speakers are the CV validation set.
* Augmentation: speed 0.9–1.1, gain, white/brown noise at 10–35 dB SNR, SpecAugment-style masks.
* whisper-small: lr 1e-5, effective batch 32, 6,000 steps, bf16, one RTX 3090 (2.4 h).
* whisper-base: word-level knowledge distillation from mn-whisper-small (same tokenizer;
  0.5·CE + 0.5·KL at T=2), lr 2e-5, batch 32, 5,000 steps.
* The large teacher (BuzzASR/mongolian) is used only to filter unvalidated CV clips; its tokenizer
  differs from stock Whisper, so logit distillation from it is not possible.

```bash
uv venv --python 3.11 .venv && uv pip install -r requirements.txt
# data/cv -> Common Voice 24.0 mn, data/fleurs -> FLEURS mn_mn test wavs, data/fleurs_full -> train/dev
python scripts/prep_data.py                                   # manifests + int16 audio
~/workspace/mn-voice-ocr/.venv/bin/python scripts/teacher_label.py cv_other   # teacher filter
python scripts/train.py --base openai/whisper-small --out exp/small-v1 --bs 16 --accum 2 --lr 1e-5 --warmup 500
python scripts/train.py --base openai/whisper-base --out exp/base-kd --bs 16 --accum 2 --lr 2e-5 --steps 5000 --kd-teacher exp/small-v1/best
python scripts/eval_hf.py exp/small-v1/best                   # FLEURS + CV test
python scripts/export_onnx.py exp/small-v1/best dist/mn-whisper-small
node jstest/eval.mjs dist/mn-whisper-small q8 100 q4    # (cd jstest && npm install) first
```

## Existing Mongolian Whisper models (survey, Dec 2026)

FLEURS CER/WER, same protocol, greedy:

| model | size | license (card) | FLEURS CER / WER | why not used |
|---|---|---|---|---|
| openai/whisper-small | small | MIT | 102% / 123% | no usable Mongolian |
| bayartsogt/whisper-small-mn-12 | small | Apache-2.0 | 11.5% / 28.9% | trained on `bayartsogt/youtube-mongolian-v1` and `ulaanbal-v0` (scraped audio, no clear rights) |
| erkhem-gantulga/whisper-small-mn | small | Apache-2.0 | 12.2% / 34.7% | training data undocumented |
| Cafet/whisper-small-mongolian | small | Apache-2.0 | 3.4% / 6.8% | training data undocumented; a 3.4% score on FLEURS strongly suggests FLEURS test was in its training data |
| bayartsogt/whisper-tiny-mn-9 | tiny | Apache-2.0 | 17.9% / 42.2% | as above, scraped data |
| Ojro/whisper-tiny-mn | tiny | Apache-2.0 | 20.1% / 52.2% | weaker |

mn-whisper-small is close to the best clean-looking existing small model while using only
CC0/CC-BY data with known provenance.

## Licenses

| component | license | commercial use | used for |
|---|---|---|---|
| this repo's code | MIT | yes | — |
| openai/whisper-small, whisper-base | MIT | yes | initial weights |
| **mn-whisper-small / -base weights** | MIT | yes | — |
| Common Voice 24.0 Mongolian (Mozilla) | CC0-1.0 | yes | training + CV test |
| FLEURS mn_mn (Google) | CC-BY-4.0 | yes, with attribution | training (train), validation (dev), evaluation (test), 12 demo clips in `web/samples/` (re-encoded to 16-bit PCM) |
| BuzzASR/mongolian (teacher) | MIT | yes | filtering CV "other" clips only |
| transformers.js, onnxruntime-web | Apache-2.0 / MIT | yes | browser runtime |

Not used: YODAS/YODAS2 Mongolian (CC-BY, but only ~4 h, mostly songs); VoxLingua107 and
other YouTube-derived sets (rights of the underlying videos unclear); MMS / Bible recordings
(non-commercial); synthetic speech from the in-house TTS (its round-trip CER is still ~19%).

### FLEURS attribution (CC-BY-4.0)

The mn-whisper weights were trained in part on, and the demo bundles 12 clips from, the Mongolian
(`mn_mn`) portion of **FLEURS** by Google: A. Conneau, M. Ma, S. Khanuja, Y. Zhang, V. Axelrod,
S. Dalmia, J. Riesa, C. Rivera, A. Bapna, *FLEURS: Few-shot Learning Evaluation of Universal
Representations of Speech*, IEEE SLT 2022 ([arXiv:2205.12446](https://arxiv.org/abs/2205.12446)),
dataset at <https://huggingface.co/datasets/google/fleurs>, licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The demo clips were converted from
their original format to 16-bit PCM WAV; no other changes.

Common Voice: Mozilla Common Voice 24.0, Mongolian, <https://commonvoice.mozilla.org>, CC0-1.0.
