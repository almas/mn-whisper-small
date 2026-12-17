"""CER/WER of a Hugging Face Whisper checkpoint on FLEURS mn test and CV mn test.

usage: python scripts/eval_hf.py MODEL [--sets fleurs,cv] [--beams 1] [--n-cv 600] [--out results.json]
"""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jiwer
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from mnw.common import cv_test, fleurs_test, load_audio, normalize_for_eval, SR

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--sets", default="fleurs,cv")
ap.add_argument("--beams", type=int, default=1)
ap.add_argument("--n-fleurs", type=int, default=300)
ap.add_argument("--n-cv", type=int, default=0, help="0 = whole CV test split")
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--device", default="cuda")
ap.add_argument("--out", default=None)
ap.add_argument("--show", type=int, default=2)
a = ap.parse_args()

proc = WhisperProcessor.from_pretrained(a.model)
model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float16).to(a.device).eval()
if not getattr(model.generation_config, "lang_to_id", None):  # old fine-tunes: borrow stock config
    from transformers import GenerationConfig
    size = {384: "tiny", 512: "base", 768: "small", 1024: "medium", 1280: "large-v2"}[model.config.d_model]
    model.generation_config = GenerationConfig.from_pretrained(f"openai/whisper-{size}")
model.generation_config.forced_decoder_ids = None
gen = dict(language="mn", task="transcribe", num_beams=a.beams, max_new_tokens=200)

results = {"model": a.model, "beams": a.beams}
for name in a.sets.split(","):
    items = fleurs_test(a.n_fleurs) if name == "fleurs" else cv_test(a.n_cv or None)
    with ThreadPoolExecutor(16) as ex:
        audios = list(ex.map(load_audio, [p for p, _ in items]))
    refs, hyps, t0 = [], [], time.time()
    order = sorted(range(len(items)), key=lambda i: len(audios[i]))  # batch similar lengths
    out = [None] * len(items)
    for s in range(0, len(order), a.bs):
        idx = order[s:s + a.bs]
        feats = proc([audios[i] for i in idx], sampling_rate=SR, return_tensors="pt").input_features
        with torch.inference_mode():
            ids = model.generate(feats.to(a.device, torch.float16), **gen)
        for i, t in zip(idx, proc.batch_decode(ids, skip_special_tokens=True)):
            out[i] = t.strip()
    el = time.time() - t0
    refs = [normalize_for_eval(r) for _, r in items]
    hyps = [normalize_for_eval(h) for h in out]
    for r, h in list(zip(refs, hyps))[: a.show]:
        print("  REF:", r, "\n  HYP:", h)
    dur = sum(len(x) for x in audios) / SR
    cer, wer = jiwer.cer(refs, hyps) * 100, jiwer.wer(refs, hyps) * 100
    print(f"{a.model} [{name}] n={len(items)} beams={a.beams} CER={cer:.2f}% WER={wer:.2f}% "
          f"audio={dur:.0f}s gpu_wall={el:.1f}s", flush=True)
    results[name] = {"n": len(items), "cer": round(cer, 2), "wer": round(wer, 2),
                     "pairs": [[r, h] for r, h in zip(refs, hyps)]}
if a.out:
    json.dump(results, open(a.out, "w"), ensure_ascii=False, indent=1)
