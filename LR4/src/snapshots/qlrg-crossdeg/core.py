"""CPU-only protocol, binding, and paired statistics for cross-degradation S1b."""
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

CONDITIONS = ("CLEAN", "LR4", "BLUR")
BUDGETS = ("fair576", "native")
LAYOUTS = ("full", "fusion")
MODELS = ("A0", "S1b_11305", "S1b_LR4_6400", "S1b_BLUR_6400")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".atomic-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, sort_keys=True, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def bind(path, value):
    if Path(path).exists() and read(path) != value:
        raise ValueError(f"Changed experiment binding: {path}")
    write(path, value)


def ranked(images, seed):
    return sorted(images, key=lambda im: (digest([seed, str(im["image_id"])]), im["image_id"]))


def cohort(manifests, size, seed):
    if type(size) is not int or size < 1 or len(manifests["train_inner"]["images"]) < size:
        raise ValueError("Insufficient unique training images")
    selected = ranked(manifests["train_inner"]["images"], seed)[:size]
    train_ids = {r["image_id"] for r in selected}
    train_hashes = {r["image_sha256"] for r in selected}
    train_qids = {q["question_id"] for im in selected for q in im["questions"]}
    for split in ("val_inner", "official_val"):
        rows = manifests[split]["images"]
        if (train_ids & {r["image_id"] for r in rows}
            or train_hashes & {r["image_sha256"] for r in rows}
            or train_qids & {q["question_id"] for im in rows for q in im["questions"]}):
            raise ValueError(f"Training overlap with {split}")
    return selected


def degrade(clean, condition):
    from PIL import Image, ImageFilter
    if condition == "CLEAN":
        return clean.copy()
    if condition == "BLUR":
        return clean.filter(ImageFilter.GaussianBlur(radius=2.0))
    if condition == "LR4":
        w, h = clean.size
        return clean.resize((max(1, w // 4), max(1, h // 4)), Image.Resampling.BICUBIC).resize(
            clean.size, Image.Resampling.BICUBIC)
    raise ValueError(condition)


def padded_box(box, size, padding=0.2):
    if box is None:
        return None
    if len(box) != 4 or not all(math.isfinite(x) for x in box):
        raise ValueError("Nonfinite/invalid selector box")
    x0, y0, x1, y1 = box
    if not 0 <= x0 < x1 <= size[0] or not 0 <= y0 < y1 <= size[1]:
        raise ValueError("Selector box outside source image")
    dx, dy = (x1 - x0) * padding, (y1 - y0) * padding
    return [max(0, math.floor(x0-dx)), max(0, math.floor(y0-dy)),
            min(size[0], math.ceil(x1+dx)), min(size[1], math.ceil(y1+dy))]


def schedule(total_updates, saves=5):
    if total_updates < 1 or saves < 1:
        raise ValueError("Positive updates/saves required")
    return {math.ceil(total_updates*i/saves) for i in range(1, saves+1)}


def arm(model, condition, budget, layout):
    return "__".join((model, condition, budget, layout))


def expected_arms(models=MODELS):
    return {arm(m, c, b, l) for m in models for c in CONDITIONS for b in BUDGETS for l in LAYOUTS}


def validate_rows(rows, images, models):
    expected = {(im["image_id"], q["question_id"]) for im in images for q in im["questions"]}
    by_arm = {}
    for r in rows:
        a, key = r["arm"], (r["image_id"], r["question_id"])
        records = by_arm.setdefault(a, {})
        if key in records:
            raise ValueError(f"Duplicate prediction {a} {key}")
        if not math.isfinite(r["score"]) or not 0 <= r["score"] <= 1:
            raise ValueError("Invalid VQA score")
        if r["budget"] == "fair576" and sum(r["view_tokens"]) != 576:
            raise ValueError("Fair reader token budget violated")
        if r["restored_views"] != ([] if r["model"] == "A0" else ["full"]):
            raise ValueError("Unexpected restoration on crop or missing full restoration")
        records[key] = r
    if set(by_arm) != expected_arms(models) or any(set(v) != expected for v in by_arm.values()):
        raise ValueError("Incomplete or unmatched evaluation cohorts; no report permitted")
    return by_arm


def bootstrap(values, image_ids, repeats=10000, seed=42):
    import numpy as np
    values = np.asarray(values, dtype=float)
    if len(values) != len(image_ids) or not len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid bootstrap inputs")
    _, index = np.unique(np.asarray(image_ids), return_inverse=True)
    counts = np.bincount(index)
    sums = np.bincount(index, weights=values)
    rng, draws = np.random.default_rng(seed), []
    for i in range(0, repeats, 128):
        ix = rng.integers(0, len(counts), size=(min(128, repeats-i), len(counts)))
        draws.append(sums[ix].sum(1)/counts[ix].sum(1))
    lo, hi = np.quantile(np.concatenate(draws), [0.025, 0.975])
    return {"mean": float(values.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def summarize(rows, images, models):
    import numpy as np
    by_arm = validate_rows(rows, images, models)
    keys = sorted(next(iter(by_arm.values())))
    groups = [k[0] for k in keys]
    scores = {a: np.array([records[k]["score"]*100 for k in keys]) for a, records in by_arm.items()}
    accuracy = {}
    for a in sorted(by_arm):
        records = [by_arm[a][k] for k in keys]
        accuracy[a] = {"accuracy_pct": bootstrap(scores[a], groups), "questions": len(keys),
                       "images": len(set(groups)),
                       "mean_visual_tokens": float(np.mean([sum(r["view_tokens"]) for r in records])),
                       "fallback_questions": sum(r["fallback"] for r in records)}
    pairs = set()
    for c in CONDITIONS:
        for b in BUDGETS:
            for l in LAYOUTS:
                for m in models:
                    if m != "A0": pairs.add((arm(m,c,b,l), arm("A0",c,b,l)))
                if "S1b_LR4_6400" in models and "S1b_BLUR_6400" in models:
                    pairs.add((arm("S1b_BLUR_6400",c,b,l), arm("S1b_LR4_6400",c,b,l)))
            for m in models:
                pairs.add((arm(m,c,b,"fusion"), arm(m,c,b,"full")))
    comparisons = []
    for target, ref in sorted(pairs):
        delta = scores[target]-scores[ref]
        comparisons.append({"target": target, "reference": ref,
                            "delta_pp": bootstrap(delta, groups),
                            "improved": int((delta>0).sum()), "worsened": int((delta<0).sum())})
    return {"questions": len(keys), "images": len(set(groups)), "accuracy": accuracy,
            "comparisons": comparisons, "bootstrap_unit": "image_id", "bootstrap_resamples": 10000,
            "training_seed_count": 1, "ci_scope": "evaluation image sampling at fixed checkpoints"}
