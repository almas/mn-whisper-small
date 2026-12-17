"""Collect the files transformers.js needs for the default browser weights
(encoder q4 + decoder q8) into release/browser/<name>/ and pack each into a .tar.gz.

usage: python scripts/package_release.py mn-whisper-small mn-whisper-base
"""
import hashlib, json, shutil, sys, tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json",
         "tokenizer_config.json", "onnx/encoder_model_q4.onnx", "onnx/decoder_model_merged_quantized.onnx"]
out = ROOT / "release"
for name in sys.argv[1:]:
    dst = out / "browser" / name
    shutil.rmtree(dst, ignore_errors=True)
    (dst / "onnx").mkdir(parents=True)
    for f in FILES:
        shutil.copy(ROOT / "dist" / name / f, dst / f)
    shutil.copy(ROOT / "LICENSE", dst / "LICENSE")
    sizes = {"encoder_model:q4": (dst / FILES[5]).stat().st_size,
             "decoder_model_merged:q8": (dst / FILES[6]).stat().st_size}
    idx_p = out / "browser/models.json"   # index read by web/index.html
    idx = [m for m in (json.load(open(idx_p)) if idx_p.exists() else []) if m["name"] != name]
    json.dump(sorted(idx + [{"name": name, "sizes": sizes}], key=lambda m: m["name"]), open(idx_p, "w"), indent=1)
    tgz = out / f"{name}-browser-q4q8.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(dst, arcname=name)
    for p in sorted(dst.rglob("*")) + [tgz]:
        if p.is_file():
            h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            print(f"{p.stat().st_size:>11,d}  {h}  {p.relative_to(out)}")
