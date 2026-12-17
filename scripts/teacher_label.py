"""Transcribe a prepared set with the large teacher (BuzzASR/mongolian, MIT, via mn-voice-ocr's
CTranslate2 build) and store the hypothesis next to each clip.

Runs with mn-voice-ocr's own venv, e.g.
  CUDA_VISIBLE_DEVICES=0 ~/workspace/mn-voice-ocr/.venv/bin/python scripts/teacher_label.py cv_other

Writes data/prep/<set>.teacher.jsonl: {id, hyp, cer} where cer compares the teacher's
hypothesis with the Common Voice prompt sentence (after eval normalisation).
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

PARENT = Path(os.environ.get("MN_VOICE_OCR", Path.home() / "workspace/mn-voice-ocr"))
sys.path.insert(0, str(PARENT))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jiwer
from stt.mnstt import Transcriber  # noqa: E402
from mnw.common import DATA, normalize_for_eval  # noqa: E402

name = sys.argv[1]
bs = int(os.environ.get("BS", 32))
rows = [json.loads(l) for l in open(DATA / f"prep/{name}.jsonl")]
audio = np.load(DATA / f"prep/{name}.npy", mmap_mode="r")
out_p = DATA / f"prep/{name}.teacher.jsonl"
done = {json.loads(l)["id"] for l in open(out_p)} if out_p.exists() else set()
todo = sorted([r for r in rows if r["id"] not in done], key=lambda r: r["n"])
t = Transcriber(backend="ct2", beams=int(os.environ.get("BEAMS", 2)))
t0, n = time.time(), 0
with open(out_p, "a") as f:
    for i in range(0, len(todo), bs):
        part = todo[i:i + bs]
        pieces = [audio[r["off"]:r["off"] + r["n"]].astype(np.float32) / 32768 for r in part]
        for r, h in zip(part, t._decode(pieces)):
            ref, hyp = normalize_for_eval(r["text"]), normalize_for_eval(h)
            cer = jiwer.cer(ref, hyp) if ref else 1.0
            f.write(json.dumps(dict(id=r["id"], hyp=h, cer=round(min(cer, 9.99), 4)), ensure_ascii=False) + "\n")
        n += len(part)
        if (i // bs) % 50 == 0:
            print(f"{n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
print("done", n, f"{time.time() - t0:.0f}s")
