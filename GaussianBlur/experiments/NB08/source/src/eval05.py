"""Notebook 05 helpers: frozen residual scaling and paired evaluation."""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SCALES = (0.0, 0.25, 0.5, 0.75, 1.0)
SEED = 20261127


class ScaledEnhancer(nn.Module):
    """Apply scale after the trained Enhancer's per-token cap, before VisionGuard."""

    def __init__(self, enhancer: nn.Module, scale: float):
        super().__init__()
        if scale not in SCALES:
            raise ValueError(scale)
        self.enhancer = enhancer
        self.scale = float(scale)

    def forward(self, levels, post, hw):
        if self.scale == 0.0:
            return post
        enhanced = self.enhancer(levels, post, hw)
        if self.scale == 1.0:
            return enhanced
        return post + self.scale * (enhanced - post)


def choose_cohorts(rows, image_paths, excluded_images, dev_n=300, confirm_n=1000, seed=SEED):
    """One question per new image; selection is independent of answers/model outputs."""
    by_image = defaultdict(list)
    for row in rows:
        iid = str(row["image_id"])
        if iid not in excluded_images and iid in image_paths:
            by_image[iid].append(row)
    images = sorted(by_image)
    rng = random.Random(seed)
    rng.shuffle(images)
    if len(images) <= dev_n:
        raise ValueError(f"Only {len(images)} unseen images; need > {dev_n}")
    dev_n = min(dev_n, len(images) - 1)
    selected = images[:dev_n + min(confirm_n, len(images) - dev_n)]
    chosen = []
    for iid in selected:
        candidates = sorted(by_image[iid], key=lambda r: int(r["question_id"]))
        chosen.append(candidates[rng.randrange(len(candidates))])
    return (sorted(chosen[:dev_n], key=lambda r: int(r["question_id"])),
            sorted(chosen[dev_n:], key=lambda r: int(r["question_id"])))


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def cluster_pair(rows_a, rows_b, entries, seed=SEED, n_boot=4000):
    ids = [int(e.question_id) for e in entries]
    if set(rows_a) != set(ids) or set(rows_b) != set(ids):
        raise ValueError("Incomplete paired predictions")
    if any(rows_a[q].get("error") or rows_b[q].get("error") for q in ids):
        raise ValueError("Prediction errors in paired cohort")
    a = np.array([rows_a[q]["vqa_acc"] for q in ids], dtype=float)
    b = np.array([rows_b[q]["vqa_acc"] for q in ids], dtype=float)
    dif = b - a
    groups = defaultdict(list)
    for i, e in enumerate(entries):
        groups[str(e.image_id)].append(i)
    clusters = list(groups.values())
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        ix = [j for k in rng.integers(len(clusters), size=len(clusters)) for j in clusters[k]]
        boot.append(float(dif[ix].mean()))
    return {"n_questions": len(ids), "n_images": len(clusters),
            "accuracy_a": float(a.mean()), "accuracy_b": float(b.mean()),
            "delta_b_minus_a": float(dif.mean()),
            "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
            "improved": int((dif > 1e-9).sum()), "worsened": int((dif < -1e-9).sum()),
            "unchanged": int((abs(dif) <= 1e-9).sum()),
            "changed_predictions": sum(rows_a[q]["pred"] != rows_b[q]["pred"] for q in ids),
            "mean_latency_a_s": float(np.mean([rows_a[q]["latency_s"] for q in ids])),
            "mean_latency_b_s": float(np.mean([rows_b[q]["latency_s"] for q in ids]))}


def select_scale(development, recognition):
    """Predeclared: within 0.2 pp of best, choose smallest scale retaining >=50% CER gain."""
    raw = recognition[0.0]["macro_cer_capped"]
    original = recognition[1.0]["macro_cer_capped"]
    gain = raw - original
    if gain <= 0:
        return {"scale": None, "reason": "Original enhancer did not improve capped macro CER"}
    eligible = [s for s in SCALES[1:] if recognition[s]["macro_cer_capped"] <= raw - 0.5 * gain]
    if not eligible:
        return {"scale": None, "reason": "No nonzero scale retained half of original CER gain"}
    best = max(development[s]["accuracy"] for s in eligible)
    near = [s for s in eligible if development[s]["accuracy"] >= best - 0.002]
    selected = min(near)
    return {"scale": selected, "rule": "max development TextVQA accuracy among scales retaining >=50% original capped-macro-CER gain; within 0.2 pp choose smaller scale",
            "eligible": eligible, "best_accuracy": best, "equivalence_pp": 0.2}


def feature_rows(visual, enhancer, samples, preprocess, device, scales=SCALES):
    """Measure full cap once per crop; derive each scale from the same capped residual."""
    from .qwen_wrap import EnhancedROIHook, FP16_MAX, merged_from_output
    rows = []
    with torch.no_grad():
        for sample in samples:
            observed = {}
            def measure(levels, post, hw):
                u = enhancer.alpha * enhancer.delta(levels, post, hw)
                enhanced = enhancer(levels, post, hw)
                observed.update(raw=post.detach(), enhanced=enhanced.detach(),
                                pre_ratio=(u.norm(dim=1) / post.norm(dim=1).clamp_min(1e-6)).detach())
                return enhanced
            pv, grid = preprocess(sample.blur_crop)
            with EnhancedROIHook(visual, measure, 0) as hook:
                visual(pv.to(device, next(visual.parameters()).dtype),
                       grid_thw=torch.tensor([grid], device=device))
            assert hook.calls == 1
            clean_pv, clean_grid = preprocess(sample.clean_crop)
            capture = {}
            handle = visual.register_forward_hook(lambda _m, _a, out: capture.update(clean=merged_from_output(out).detach().float()), prepend=True)
            try:
                visual(clean_pv.to(device, next(visual.parameters()).dtype),
                       grid_thw=torch.tensor([clean_grid], device=device))
            finally:
                handle.remove()
            raw, full, clean = observed["raw"], observed["enhanced"], capture["clean"]
            assert raw.shape == clean.shape
            cap = observed["pre_ratio"] >= float(enhancer.max_rel) - 1e-6
            for scale in scales:
                scaled = raw if scale == 0 else full if scale == 1 else raw + scale * (full - raw)
                delta = scaled - raw
                rows.append({"key": sample.key, "image_id": sample.image_id, "scale": scale,
                             "n_tokens": len(raw), "feature_norm": float(scaled.norm(dim=1).mean()),
                             "residual_norm": float(delta.norm(dim=1).mean()),
                             "residual_ratio": float((delta.norm(dim=1) / raw.norm(dim=1).clamp_min(1e-6)).mean()),
                             "cos_raw_scaled": float(F.cosine_similarity(raw, scaled, dim=1).mean()),
                             "cos_clean_scaled": float(F.cosine_similarity(clean, scaled, dim=1).mean()),
                             "relative_l2_clean": float(((scaled-clean).norm(dim=1)/clean.norm(dim=1).clamp_min(1e-6)).mean()),
                             "clamp_fraction": float((scaled.abs() > FP16_MAX).float().mean()),
                             "token_cap_fraction_before_scale": float(cap.float().mean()),
                             "crop_has_capped_token": bool(cap.any())})
    return rows
