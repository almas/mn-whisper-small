"""Build training manifests and decode all audio to 16 kHz int16 arrays.

Outputs data/prep/<set>.jsonl (one row per clip: id, text, dur, spk, src) and
data/prep/<set>.npy (all audio concatenated, int16) + offsets in the jsonl.

Sets:
  cv_val    CV 24.0 mn validated  minus CV-test sentences and CV-test speakers   (CC0)
  cv_other  CV 24.0 mn other (not yet validated), same exclusions; filtered later
            against the teacher in scripts/teacher_label.py                     (CC0)
  cv_dev    CV dev clips from the above pool, 300 clips for validation loss      (CC0)
  fl_train  FLEURS mn_mn train+dev                                               (CC-BY-4.0)
"""
import csv, json, sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from mnw.common import DATA, SR, load_audio

OUT = DATA / "prep"
OUT.mkdir(exist_ok=True)
Q = csv.QUOTE_NONE


def rd(name):
    return list(csv.DictReader(open(DATA / f"cv/{name}.tsv"), delimiter="\t", quoting=Q))


def _load(p):
    try:
        a = load_audio(p)
        return np.clip(a * 32767, -32768, 32767).astype(np.int16)
    except Exception as e:  # corrupt clip
        print("skip", p, e, file=sys.stderr)
        return None


def write(name, rows):
    with Pool(48) as pool:
        auds = pool.map(_load, [r.pop("path") for r in rows], chunksize=64)
    keep, off = [], 0
    for r, a in zip(rows, auds):
        if a is None or len(a) < SR * 0.5 or len(a) > SR * 30:
            continue
        r.update(off=off, n=len(a), dur=round(len(a) / SR, 2)); off += len(a); keep.append((r, a))
    np.save(OUT / f"{name}.npy", np.concatenate([a for _, a in keep]))
    with open(OUT / f"{name}.jsonl", "w") as f:
        for r, _ in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(keep), "clips", round(off / SR / 3600, 1), "h", flush=True)


test = rd("test")
bad_sent = {r["sentence"] for r in test}
bad_spk = {r["client_id"] for r in test}


def cv_rows(name):
    return [dict(id=r["path"][:-4], text=r["sentence"].strip(), spk=r["client_id"][:12], src="cv",
                 path=str(DATA / "cv/clips" / r["path"]))
            for r in rd(name) if r["sentence"] not in bad_sent and r["client_id"] not in bad_spk
            and r["sentence"].strip()]


if __name__ == "__main__":
    val = cv_rows("validated")
    # validation subset: 300 clips from 30 speakers, sentence- and speaker-disjoint from training
    rng = np.random.default_rng(0)
    from collections import Counter
    cnt = Counter(r["spk"] for r in val)
    spks = sorted(s for s, c in cnt.items() if 5 <= c <= 100)  # small speakers only
    dev_spk = set(rng.choice(spks, 30, replace=False))
    dev = [r for r in val if r["spk"] in dev_spk]
    dev = [dev[i] for i in rng.choice(len(dev), min(300, len(dev)), replace=False)]
    dev_sent = {r["text"] for r in dev}
    train = [r for r in val if r["spk"] not in dev_spk and r["text"] not in dev_sent]
    other = [r for r in cv_rows("other") if r["spk"] not in dev_spk and r["text"] not in dev_sent]

    fl = []
    for split in ["train", "dev"]:
        d = DATA / "fleurs_full/data/mn_mn"
        for r in csv.reader(open(d / f"{split}.tsv"), delimiter="\t", quoting=Q):
            fl.append(dict(id="fl_" + r[1][:-4], text=r[2].strip(), spk="fl_" + r[0], src="fleurs",
                           path=str(d / split / r[1])))
    for name, rows in [("cv_dev", dev), ("fl_train", fl), ("cv_val", train), ("cv_other", other)]:
        if not (OUT / f"{name}.jsonl").exists():
            write(name, rows)
