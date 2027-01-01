"""Notebook 04: immutable cohort selection, paired validation, and error rows."""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict

import numpy as np

from .manifest import manifest_hash
from .metrics import paired_bootstrap_ci, paired_counts, vqa_accuracy


EPS = 1e-9


def verify_original(manifest, c_rows: dict, d_rows: dict) -> list[dict]:
    """Recompute both scores from the ten answers; return exactly score-changing rows."""
    entries = {int(e.question_id): e for e in manifest.entries}
    if len(entries) != 1000 or set(entries) != set(c_rows) or set(entries) != set(d_rows):
        raise ValueError("Notebook 03 IDs do not match the locked 1,000-question manifest")
    changed = []
    for qid, e in entries.items():
        c, d = c_rows[qid], d_rows[qid]
        if c.get("error") or d.get("error"):
            raise ValueError(f"Notebook 03 prediction has an error: {qid}")
        if str(c["image_id"]) != str(e.image_id) or str(d["image_id"]) != str(e.image_id):
            raise ValueError(f"image_id mismatch at {qid}")
        if c["roi_bbox_expanded"] != e.roi_bbox_expanded or d["roi_bbox_expanded"] != e.roi_bbox_expanded:
            raise ValueError(f"ROI mismatch at {qid}")
        if c.get("image_tokens_each") != d.get("image_tokens_each"):
            raise ValueError(f"Image token budget mismatch at {qid}")
        if c.get("config_hash") != d.get("config_hash") or c.get("checkpoint_step") != d.get("checkpoint_step"):
            raise ValueError(f"Model/checkpoint metadata mismatch at {qid}")
        sc = vqa_accuracy(c["pred"], e.answers)
        sd = vqa_accuracy(d["pred"], e.answers)
        if abs(sc - float(c["vqa_acc"])) > EPS or abs(sd - float(d["vqa_acc"])) > EPS:
            raise ValueError(f"Saved soft score differs from recomputation at {qid}")
        delta = sd - sc
        if abs(delta) <= EPS:
            continue
        changed.append({
            "question_id": qid, "image_id": str(e.image_id), "question": e.question,
            "answers": list(e.answers), "prediction_C": c["pred"], "prediction_D": d["pred"],
            "score_C": sc, "score_D": sd, "delta": delta,
            "direction": "improved" if delta > 0 else "worsened",
            "roi_bbox_original": e.roi_bbox_original,
            "roi_bbox_expanded": e.roi_bbox_expanded,
            "roi_fallback": e.roi_fallback, "blur_radius": e.blur_radius,
            "image_tokens_C": c["image_tokens_each"], "image_tokens_D": d["image_tokens_each"],
            "category": "uncertain", "review_status": "pending_visual_review",
            "reviewer_1": "", "reviewer_2": "", "review_note": "",
        })
    if (sum(r["direction"] == "improved" for r in changed),
            sum(r["direction"] == "worsened" for r in changed)) != (31, 23):
        raise ValueError("Expected 31 improved and 23 worsened questions")
    return sorted(changed, key=lambda r: (r["direction"] != "improved", -abs(r["delta"]), r["question_id"]))


def select_independent(samples, excluded_qids, excluded_image_ids, seed=1338, target=1000) -> list:
    """Precommit one question per unseen image, independent of answers and model outputs."""
    by_image = defaultdict(list)
    for s in samples:
        if int(s.question_id) not in excluded_qids and str(s.image_id) not in excluded_image_ids:
            by_image[str(s.image_id)].append(s)
    rng = random.Random(seed)
    image_ids = sorted(by_image)
    rng.shuffle(image_ids)
    selected = []
    for iid in image_ids[:target]:
        choices = sorted(by_image[iid], key=lambda x: int(x.question_id))
        selected.append(choices[rng.randrange(len(choices))])
    return sorted(selected, key=lambda x: int(x.question_id))


def cohort_lock_blob(samples, seed, old_manifest_hash, source_annotation, source_sha256):
    pairs = [{"question_id": int(s.question_id), "image_id": str(s.image_id)} for s in samples]
    body = {"seed": seed, "source": "TextVQA val", "source_annotation": source_annotation,
            "source_sha256": source_sha256,
            "old_manifest_hash": old_manifest_hash, "n": len(pairs), "pairs": pairs}
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return body


def validate_cohort_lock(blob, samples, seed, old_manifest_hash):
    expected = cohort_lock_blob(samples, seed, old_manifest_hash, blob["source_annotation"],blob["source_sha256"])
    if blob != expected:
        raise ValueError("Independent cohort lock differs from deterministic selection")


def independent_metrics(manifest, paired_rows: dict, seed=1338, n_boot=10000) -> dict:
    ids = [int(e.question_id) for e in manifest.entries]
    if len(ids) != len(set(ids)) or set(ids) != set(paired_rows):
        raise ValueError("Paired predictions are incomplete or contain extra IDs")
    c, d, images = [], [], []
    for e in manifest.entries:
        r = paired_rows[int(e.question_id)]
        if r.get("error") or str(r["image_id"]) != str(e.image_id):
            raise ValueError(f"Invalid paired row at {e.question_id}")
        sc, sd = vqa_accuracy(r["prediction_C"], e.answers), vqa_accuracy(r["prediction_D"], e.answers)
        if abs(sc - r["score_C"]) > EPS or abs(sd - r["score_D"]) > EPS:
            raise ValueError(f"Score mismatch at {e.question_id}")
        c.append(sc); d.append(sd); images.append(str(e.image_id))
    lo, hi = paired_bootstrap_ci(c, d, n=n_boot, seed=seed)
    by_image = defaultdict(list)
    for iid, a, b in zip(images, c, d):
        by_image[iid].append(b - a)
    groups = list(by_image.values())
    sums = np.array([sum(g) for g in groups], dtype=float)
    sizes = np.array([len(g) for g in groups], dtype=float)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for start in range(0, n_boot, 500):
        end = min(start + 500, n_boot)
        ix = rng.integers(len(groups), size=(end - start, len(groups)))
        boot[start:end] = sums[ix].sum(axis=1) / sizes[ix].sum(axis=1)
    clo, chi = np.percentile(boot, [2.5, 97.5])
    return {
        "n_questions": len(ids), "n_images": len(groups),
        "accuracy_C": float(np.mean(c)), "accuracy_D": float(np.mean(d)),
        "D_minus_C": float(np.mean(np.asarray(d) - np.asarray(c))),
        "question_bootstrap_ci95": [float(lo), float(hi)],
        "image_cluster_bootstrap_ci95": [float(clo), float(chi)],
        **paired_counts(c, d),
        "n_changed_predictions": sum(paired_rows[q]["prediction_C"] != paired_rows[q]["prediction_D"] for q in ids),
        "n_changed_scores": sum(abs(a - b) > EPS for a, b in zip(c, d)),
        "mean_latency_C_s": float(np.mean([paired_rows[q]["latency_C_s"] for q in ids])),
        "mean_latency_D_s": float(np.mean([paired_rows[q]["latency_D_s"] for q in ids])),
        "manifest_hash": manifest_hash(manifest),
    }
