"""Fine-tune a Whisper checkpoint on the prepared Mongolian sets.

usage: python scripts/train.py --base openai/whisper-small --out exp/small-v1 [--steps 6000]

Training mix (see data/prep/*.jsonl, built by scripts/prep_data.py):
  cv_val    CV validated, prompt sentence as label
  cv_other  CV not-yet-validated clips whose teacher transcript matches the prompt
            (teacher CER <= --other-max-cer), prompt sentence as label
  fl_train  FLEURS train (FLEURS dev is held out for validation)
Augmentation: random speed (0.9-1.1, resampling), gain, additive noise, SpecAugment-style
time/freq masking on the log-mel features.
"""
import argparse, csv, json, math, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jiwer
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor, get_cosine_schedule_with_warmup

from mnw.common import DATA, SR, normalize_for_eval

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="openai/whisper-small")
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=6000)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--warmup", type=int, default=400)
ap.add_argument("--eval-every", type=int, default=1000)
ap.add_argument("--other-max-cer", type=float, default=0.15)
ap.add_argument("--weights", default="cv_val=1,cv_other=1,fl_train=2",
                help="per-set sampling weight multipliers (fleurs upsampled)")
ap.add_argument("--kd-teacher", default=None, help="fine-tuned Whisper with the same tokenizer for word-level distillation")
ap.add_argument("--kd-alpha", type=float, default=0.5)
ap.add_argument("--kd-temp", type=float, default=2.0)
ap.add_argument("--no-aug", action="store_true")
ap.add_argument("--workers", type=int, default=12)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
json.dump(vars(a), open(out / "args.json", "w"), indent=1)
proc = WhisperProcessor.from_pretrained(a.base)
tok = proc.tokenizer
tok.set_prefix_tokens(language="mongolian", task="transcribe", predict_timestamps=False)
fe = proc.feature_extractor

fl_dev_ids = {"fl_" + r[1][:-4] for r in csv.reader(open(DATA / "fleurs_full/data/mn_mn/dev.tsv"),
                                                     delimiter="\t", quoting=csv.QUOTE_NONE)}


def load_set(name):
    rows = [json.loads(l) for l in open(DATA / f"prep/{name}.jsonl")]
    arr = np.load(DATA / f"prep/{name}.npy", mmap_mode="r")
    for r in rows:
        r["set"] = name
    return rows, arr


arrays, train_rows, dev_rows = {}, [], []
weights = dict(kv.split("=") for kv in a.weights.split(","))
for name in ["cv_val", "cv_other", "fl_train", "cv_dev"]:
    if not (DATA / f"prep/{name}.jsonl").exists():
        print("missing", name); continue
    rows, arrays[name] = load_set(name)
    if name == "cv_dev":
        dev_rows += rows; continue
    if name == "fl_train":
        dev_rows += [r for r in rows if r["id"] in fl_dev_ids]
        rows = [r for r in rows if r["id"] not in fl_dev_ids]
    if name == "cv_other":
        tp = DATA / "prep/cv_other.teacher.jsonl"
        cer = {json.loads(l)["id"]: json.loads(l)["cer"] for l in open(tp)} if tp.exists() else {}
        rows = [r for r in rows if cer.get(r["id"], 9) <= a.other_max_cer]
    w = float(weights.get(name, 1))
    for r in rows:
        r["w"] = w
    print(f"{name}: {len(rows)} clips {sum(r['dur'] for r in rows) / 3600:.1f} h weight {w}")
    train_rows += rows
print(f"train {len(train_rows)} clips, dev {len(dev_rows)} clips")


def get_audio(r):
    return arrays[r["set"]][r["off"]:r["off"] + r["n"]].astype(np.float32) / 32768


def augment(x, rng):
    if rng.random() < 0.6:  # speed perturbation by resampling (changes pitch too, like Kaldi sp)
        f = rng.uniform(0.9, 1.1)
        n = int(len(x) / f)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    if rng.random() < 0.5:
        x = x * 10 ** (rng.uniform(-10, 6) / 20)
    if rng.random() < 0.4:  # white/brown noise at 10-35 dB SNR
        p = float(np.mean(x ** 2)) + 1e-8
        nz = rng.standard_normal(len(x)).astype(np.float32)
        if rng.random() < 0.5:
            nz = np.cumsum(nz); nz -= np.convolve(nz, np.ones(400) / 400, "same"); nz /= nz.std() + 1e-8
        snr = rng.uniform(10, 35)
        x = x + nz * math.sqrt(p / 10 ** (snr / 10))
    return np.clip(x, -1, 1)


def spec_mask(f, rng):
    f = f.copy()
    T = int(min(3000, (f != f.min()).any(0).nonzero()[0].max() + 1 if (f != f.min()).any() else 3000))
    for _ in range(2):
        w = rng.integers(0, 12); s = rng.integers(0, 80 - w); f[s:s + w] = f.mean()
    for _ in range(2):
        w = rng.integers(0, max(1, min(60, T // 10))); s = rng.integers(0, max(1, T - w)); f[:, s:s + w] = f.mean()
    return f


class DS(Dataset):
    def __init__(self, rows, aug):
        self.rows, self.aug = rows, aug

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        rng = np.random.default_rng()
        x = get_audio(r)
        if self.aug:
            x = augment(x, rng)
        f = fe(x[: SR * 30], sampling_rate=SR, return_tensors="np").input_features[0]
        if self.aug and rng.random() < 0.8:
            f = spec_mask(f, rng)
        ids = tok(r["text"]).input_ids[:440]
        return f.astype(np.float32), ids


def collate(b):
    feats = torch.from_numpy(np.stack([x[0] for x in b]))
    L = max(len(x[1]) for x in b)
    lab = torch.full((len(b), L), -100, dtype=torch.long)
    for i, (_, ids) in enumerate(b):
        lab[i, :len(ids)] = torch.tensor(ids)
    dec_in = lab[:, :-1].clone(); dec_in[dec_in == -100] = tok.eos_token_id
    return feats, dec_in, lab[:, 1:]


# weighted sampling with replacement over the whole mix
w = torch.tensor([r["w"] for r in train_rows], dtype=torch.double)
sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=a.steps * a.bs * a.accum + a.bs, replacement=True)
dl = DataLoader(DS(train_rows, not a.no_aug), batch_size=a.bs, sampler=sampler, num_workers=a.workers,
                collate_fn=collate, persistent_workers=True, prefetch_factor=4, drop_last=True)

dev = "cuda"
model = WhisperForConditionalGeneration.from_pretrained(a.base, torch_dtype=torch.float32, attn_implementation="sdpa").to(dev)
model.config.forced_decoder_ids = None
model.generation_config.forced_decoder_ids = None
if not getattr(model.generation_config, "lang_to_id", None):
    from transformers import GenerationConfig
    size = {384: "tiny", 512: "base", 768: "small", 1024: "medium"}[model.config.d_model]
    model.generation_config = GenerationConfig.from_pretrained(f"openai/whisper-{size}")
kd = None
if a.kd_teacher:
    kd = WhisperForConditionalGeneration.from_pretrained(a.kd_teacher, torch_dtype=torch.bfloat16,
                                                         attn_implementation="sdpa").to(dev).eval()
    for p_ in kd.parameters():
        p_.requires_grad_(False)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98), eps=1e-6)
sched = get_cosine_schedule_with_warmup(opt, a.warmup, a.steps)

dev_items = [(get_audio(r), r["text"], r["set"]) for r in dev_rows]


@torch.inference_mode()
def evaluate():
    torch.cuda.empty_cache()
    model.eval()
    res = {}
    for s in ["cv_dev", "fl_train"]:
        it = [(x, t) for x, t, ss in dev_items if ss == s]
        hyps = []
        for i in range(0, len(it), 16):
            f = fe([x for x, _ in it[i:i + 16]], sampling_rate=SR, return_tensors="pt").input_features
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ids = model.generate(f.to(dev), language="mn", task="transcribe", num_beams=1, max_new_tokens=200)
            hyps += tok.batch_decode(ids, skip_special_tokens=True)
        refs = [normalize_for_eval(t) for _, t in it]
        hyps = [normalize_for_eval(h) for h in hyps]
        res["cv_dev" if s == "cv_dev" else "fl_dev"] = round(jiwer.cer(refs, hyps) * 100, 2)
    model.train()
    return res


log = open(out / "log.jsonl", "a")
model.train()
step, t0, losses, best = 0, time.time(), [], 1e9
it = iter(dl)
while step < a.steps:
    for _ in range(a.accum):
        feats, dec_in, lab = next(it)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_features=feats.to(dev, non_blocking=True),
                           decoder_input_ids=dec_in.to(dev, non_blocking=True), use_cache=False).logits
        lab = lab.to(dev)
        loss = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), lab, ignore_index=-100)
        if kd is not None:
            with torch.no_grad():
                tl = kd(input_features=feats.to(dev, torch.bfloat16), decoder_input_ids=dec_in.to(dev),
                        use_cache=False).logits.float()
            T, m = a.kd_temp, lab != -100
            kl = torch.nn.functional.kl_div(torch.log_softmax(logits.float()[m] / T, -1),
                                            torch.log_softmax(tl[m] / T, -1), log_target=True,
                                            reduction="batchmean") * T * T
            loss = (1 - a.kd_alpha) * loss + a.kd_alpha * kl
        (loss / a.accum).backward()
        losses.append(loss.item())
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    step += 1
    if step % 50 == 0 or step == 10:
        print(f"step {step} loss {np.mean(losses):.4f} lr {sched.get_last_lr()[0]:.2e} "
              f"{(time.time() - t0) / step:.2f}s/step mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
        log.write(json.dumps(dict(step=step, loss=float(np.mean(losses)))) + "\n"); log.flush(); losses = []
    if step % a.eval_every == 0 or step == a.steps:
        r = evaluate()
        print(f"EVAL step {step} {r}", flush=True)
        log.write(json.dumps(dict(step=step, **r)) + "\n"); log.flush()
        score = r["cv_dev"] + r["fl_dev"]
        if score < best:
            best = score
            model.save_pretrained(out / "best", safe_serialization=True); proc.save_pretrained(out / "best")
            json.dump(dict(step=step, **r), open(out / "best/dev_scores.json", "w"))
model.save_pretrained(out / "last", safe_serialization=True); proc.save_pretrained(out / "last")
