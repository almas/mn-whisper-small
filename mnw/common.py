"""Shared helpers: audio loading, eval text normalisation, eval sets."""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SR = 16000

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_for_eval(s: str) -> str:
    """Same normalisation as mn-voice-ocr/stt: lowercase, ё→е, drop punctuation."""
    s = s.lower().replace("ё", "е")
    return re.sub(r"\s+", " ", _PUNCT.sub(" ", s)).strip()


def load_audio(path: str | Path) -> np.ndarray:
    a, sr = sf.read(str(path), dtype="float32", always_2d=True)
    a = a.mean(1)
    if sr != SR:
        import librosa
        a = librosa.resample(a, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    return np.ascontiguousarray(a, dtype=np.float32)


def fleurs_test(n: int | None = 300):
    """First n distinct sentences of FLEURS mn_mn test (same protocol as the teacher's baseline)."""
    seen, items = set(), []
    for r in csv.reader(open(DATA / "fleurs_mn_test.tsv"), delimiter="\t"):
        if r[2] not in seen:
            seen.add(r[2])
            items.append((str(DATA / "fleurs/test" / r[1]), r[2]))
    return items[:n] if n else items


def cv_test(n: int | None = None):
    """Common Voice 24.0 mn official test split (speaker-disjoint from CV train)."""
    rows = list(csv.DictReader(open(DATA / "cv/test.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE))
    items = [(str(DATA / "cv/clips" / r["path"]), r["sentence"]) for r in rows]
    return items[:n] if n else items
