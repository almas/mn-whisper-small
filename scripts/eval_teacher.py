"""CER/WER of the large teacher (BuzzASR/mongolian via mn-voice-ocr's CTranslate2 build) on the
same eval sets. Run with mn-voice-ocr's venv:
  ~/workspace/mn-voice-ocr/.venv/bin/python scripts/eval_teacher.py
"""
import json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get("MN_VOICE_OCR", Path.home() / "workspace/mn-voice-ocr"))))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jiwer
from stt.mnstt import Transcriber
from mnw.common import cv_test, fleurs_test, load_audio, normalize_for_eval

t = Transcriber(backend="ct2", beams=5)
res = {"model": "BuzzASR/mongolian (ct2 int8, beam 5)"}
for name, items in [("fleurs", fleurs_test(300)), ("cv", cv_test())]:
    refs, hyps = [], []
    for i in range(0, len(items), 16):
        part = items[i:i + 16]
        hyps += t._decode([load_audio(p) for p, _ in part])
        refs += [r for _, r in part]
    refs = [normalize_for_eval(r) for r in refs]; hyps = [normalize_for_eval(h) for h in hyps]
    res[name] = {"n": len(items), "cer": round(jiwer.cer(refs, hyps) * 100, 2), "wer": round(jiwer.wer(refs, hyps) * 100, 2)}
    print(name, res[name], flush=True)
json.dump(res, open(Path(__file__).resolve().parent.parent / "exp/results/teacher.json", "w"), indent=1)
