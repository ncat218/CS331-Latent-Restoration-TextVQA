"""Read-only evaluation helpers for notebook 03.

The checkpoint and all evaluation IDs are fixed before any predictions are made.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Any, Dict, Sequence

import numpy as np

from .metrics import paired_bootstrap_ci, paired_counts


def find_best(input_root: str, expected_hash: str, expected_step: int = 300) -> str:
    """Find exactly one usable best.pt under an attached Kaggle output."""
    from .checkpoint import load_ckpt

    paths = []
    for root, _, names in os.walk(input_root):
        if os.path.basename(root) == "ckpt_llm" and "best.pt" in names:
            paths.append(os.path.join(root, "best.pt"))
    if not paths:
        raise FileNotFoundError("Attach Kaggle Saved Version containing ckpt_llm/best.pt (step 300).")
    usable = []
    errors = []
    for path in paths:
        try:
            state = load_ckpt(path, expected_hash)
            if int(state["step"]) == expected_step:
                usable.append(path)
            else:
                errors.append(f"{path}: step {state['step']} != {expected_step}")
        except Exception as exc:
            errors.append(f"{path}: {exc}")
    if len(usable) != 1:
        raise RuntimeError(f"Expected one best.pt at step {expected_step}; found {len(usable)}. Details: {errors}; matches: {usable}")
    return usable[0]


def recognition_summary(samples: Sequence[Any], scores: Dict[str, Dict[str, Any]], seed: int = 1337) -> dict:
    from .train_llm import bootstrap_crop_diff

    n = len(samples)
    if not n or any(len(sc["ed"]) != n for sc in scores.values()):
        raise ValueError("Recognition results must contain one prediction per fixed crop")
    out = {"n_crops": n, "systems": {}, "paired_enhanced_minus_raw": {}}
    for name, sc in scores.items():
        lengths = np.maximum(np.asarray(sc["len"], dtype=float), 1)
        edits = np.asarray(sc["ed"], dtype=float)
        out["systems"][name] = {
            "corpus_cer": sc["cer"],
            "macro_cer_uncapped": float(np.mean(edits / lengths)),
            "macro_cer_capped": sc["cer_crop"],
            "word_accuracy": sc["word_acc"],
            "teacher_forced_ce": sc["tf_loss"],
        }
    a, b = scores["raw"], scores["enhanced"]
    out["paired_enhanced_minus_raw"]["capped_macro"] = bootstrap_crop_diff(b["crop_cer"], a["crop_cer"], 2000, seed)
    rng = np.random.default_rng(seed)
    ea, eb = np.asarray(a["ed"]), np.asarray(b["ed"])
    lengths = np.asarray(a["len"])
    diffs = []
    for _ in range(2000):
        idx = rng.integers(n, size=n)
        diffs.append(float((eb[idx].sum() - ea[idx].sum()) / max(lengths[idx].sum(), 1)))
    out["paired_enhanced_minus_raw"]["corpus"] = {
        "diff": float(b["cer"] - a["cer"]),
        "ci95": [float(x) for x in np.percentile(diffs, [2.5, 97.5])],
    }
    out["predictions"] = [
        {"key": s.key, "image_id": s.image_id, "target": s.target_text,
         "raw": a["preds"][i], "enhanced": b["preds"][i], "clean": scores["clean"]["preds"][i],
         "raw_cer": a["crop_cer"][i], "enhanced_cer": b["crop_cer"][i]}
        for i, s in enumerate(samples)
    ]
    return out


def feature_diagnostics(visual, enhancer, samples, preprocess, device) -> dict:
    """Per-token cap diagnostics and per-crop recognition correlation inputs.

    The cap in Enhancer.forward is computed for each token row, not per crop.
    """
    import torch
    import torch.nn.functional as F

    from .qwen_wrap import EnhancedROIHook, FP16_MAX, merged_from_output

    enhancer.eval()
    rows = []
    with torch.no_grad():
        for s in samples:
            observed = {}

            def measured(levels, post, hw):
                u = enhancer.alpha * enhancer.delta(levels, post, hw)
                inp_norm = post.norm(dim=1)
                pre_ratio = u.norm(dim=1) / inp_norm.clamp_min(1e-6)
                y = enhancer(levels, post, hw)
                observed.update(pre_ratio=pre_ratio.detach(), inp=post.detach(), out=y.detach())
                return y

            pv, grid = preprocess(s.blur_crop)
            grid = torch.tensor([grid], device=device)
            with EnhancedROIHook(visual, measured, 0, keep_debug=True) as hook:
                visual(pv.to(device, next(visual.parameters()).dtype), grid_thw=grid)
            inp, out = observed["inp"], observed["out"]
            ratio = (out - inp).norm(dim=1) / inp.norm(dim=1).clamp_min(1e-6)
            cap = observed["pre_ratio"] >= float(enhancer.max_rel) - 1e-6
            cpv, cgrid = preprocess(s.clean_crop)
            clean_capture = {}
            def capture_clean(_module, _args, output):
                clean_capture["tokens"] = merged_from_output(output).detach().float()
            handle = visual.register_forward_hook(capture_clean, prepend=True)
            try:
                visual(cpv.to(device, next(visual.parameters()).dtype),
                       grid_thw=torch.tensor([cgrid], device=device))
            finally:
                handle.remove()
            clean = clean_capture["tokens"]
            if clean.shape != inp.shape:
                raise ValueError(f"Clean/blur token geometry differs: {s.key}")
            rows.append({
                "key": s.key, "n_tokens": int(len(cap)),
                "input_norm_mean": float(inp.norm(dim=1).mean()),
                "enhanced_norm_mean": float(out.norm(dim=1).mean()),
                "residual_norm_mean": float((out - inp).norm(dim=1).mean()),
                "residual_ratio_mean": float(ratio.mean()),
                "residual_ratio_median": float(ratio.median()),
                "token_cap_fraction": float(cap.float().mean()),
                "crop_cap_any": bool(cap.any()),
                "clamp_fraction_pre_lm": float((out.abs() > FP16_MAX).float().mean()),
                "cos_raw_clean": float(F.cosine_similarity(inp, clean, dim=1).mean()),
                "cos_enhanced_clean": float(F.cosine_similarity(out, clean, dim=1).mean()),
                "rel_l2_raw_clean": float(((inp - clean).norm(dim=1) / clean.norm(dim=1).clamp_min(1e-6)).mean()),
                "rel_l2_enhanced_clean": float(((out - clean).norm(dim=1) / clean.norm(dim=1).clamp_min(1e-6)).mean()),
            })
    return {"cap_scope": "per token", "rows": rows,
            "token_cap_fraction": sum(r["token_cap_fraction"] * r["n_tokens"] for r in rows) / max(sum(r["n_tokens"] for r in rows), 1),
            "crop_cap_fraction": sum(r["crop_cap_any"] for r in rows) / max(len(rows), 1)}


def textvqa_summary(manifest, c_rows: dict, d_rows: dict, seed: int = 1337) -> dict:
    ids = [int(e.question_id) for e in manifest.entries]
    if len(ids) != 1000 or set(c_rows) != set(ids) or set(d_rows) != set(ids):
        raise ValueError("C and D must each have exactly the locked 1,000 question IDs")
    if any(c_rows[q].get("error") or d_rows[q].get("error") for q in ids):
        raise RuntimeError("Evaluation has errors; resume before computing accuracy")
    c = [float(c_rows[q]["vqa_acc"]) for q in ids]
    d = [float(d_rows[q]["vqa_acc"]) for q in ids]
    lo, hi = paired_bootstrap_ci(c, d, n=10000, seed=seed)
    return {"n": 1000, "accuracy_C": float(np.mean(c)), "accuracy_D": float(np.mean(d)),
            "D_minus_C": float(np.mean(np.asarray(d) - np.asarray(c))), "ci95": [lo, hi],
            **paired_counts(c, d),
            "mean_latency_C_s": float(np.mean([c_rows[q]["latency_s"] for q in ids])),
            "mean_latency_D_s": float(np.mean([d_rows[q]["latency_s"] for q in ids]))}
