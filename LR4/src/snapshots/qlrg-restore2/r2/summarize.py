"""Summarize the restoration-v2 run: accuracy, paired contrasts, text-height groups and feature errors."""

import argparse
import json
from pathlib import Path

import numpy as np

from qlrg.common import read_json, write_json
from r2.common import BIN_LABELS, cluster_bootstrap, load_grounding

STAGES = ("eval_sr", "eval_vr")
CONTRASTS = [
    ("SR", "LR4", "A0", "LR4"), ("SR_A2", "LR4", "A2", "LR4"), ("SR", "LR4", "S1b", "LR4"),
    ("SR", "LR4", "A2", "LR4"), ("S1b", "LR4", "A0", "LR4"), ("A2", "LR4", "A0", "LR4"),
    ("VR", "LR4", "A0", "LR4"), ("VR", "CLEAN", "A0", "CLEAN"), ("VR", "LR4", "S1b", "LR4"),
    ("VR", "LR4", "A2", "LR4"), ("VR_A2", "LR4", "A2", "LR4"), ("VR_A2", "CLEAN", "A2", "CLEAN"),
    ("S1b", "CLEAN", "A0", "CLEAN"),
]
INTERACTIONS = [("VR", "A0"), ("VR_A2", "A2"), ("S1b", "A0"), ("A2", "A0")]
HEIGHT_CONTRASTS = [("SR", "A0"), ("VR", "A0"), ("S1b", "A0"), ("SR_A2", "A2"), ("VR_A2", "A2")]


def load_stage(path):
    rows, regions = [], {}
    for shard_path in sorted((path / "shards").glob("*.json")):
        shard = read_json(shard_path)
        rows.extend(shard["rows"])
        for source, by_region in shard["regions"].items():
            for region, s in by_region.items():
                slot = regions.setdefault(source, {}).setdefault(region, {"tokens": 0, "err": 0.0, "cos": 0.0})
                for key in slot:
                    slot[key] += s[key]
    return rows, regions


def tables(rows):
    scores, images = {}, {}
    for row in rows:
        scores.setdefault((row["arm"], row["condition"]), {})[row["question_id"]] = 100.0 * row["score"]
        images[row["question_id"]] = row["image_id"]
    return scores, images


def paired(scores, images, target, reference, qids=None, repeats=2000):
    left, right = scores.get(reference), scores.get(target)
    if left is None or right is None:
        return None
    keys = sorted(set(left) & set(right) if qids is None else set(left) & set(right) & set(qids))
    if not keys:
        return None
    delta = np.array([right[k] - left[k] for k in keys])
    mean, low, high = cluster_bootstrap(delta, [images[k] for k in keys], repeats)
    return {"n": len(keys), "delta_pp": mean, "ci_low": low, "ci_high": high,
            "improved": int((delta > 0).sum()), "worsened": int((delta < 0).sum())}


def stage_summary(path, grounding):
    rows, regions = load_stage(path)
    scores, images = tables(rows)
    accuracy = {f"{arm}|{cond}": {"accuracy": float(np.mean(list(v.values()))), "n": len(v)}
                for (arm, cond), v in sorted(scores.items())}
    contrasts = {}
    for target, tc, reference, rc in CONTRASTS:
        result = paired(scores, images, (target, tc), (reference, rc))
        if result:
            contrasts[f"{target} {tc} - {reference} {rc}"] = result
    interactions = {}
    for target, reference in INTERACTIONS:
        needed = [(target, "LR4"), (reference, "LR4"), (target, "CLEAN"), (reference, "CLEAN")]
        if all(k in scores for k in needed):
            keys = sorted(set.intersection(*(set(scores[k]) for k in needed)))
            delta = np.array([(scores[(target, "LR4")][q] - scores[(reference, "LR4")][q])
                              - (scores[(target, "CLEAN")][q] - scores[(reference, "CLEAN")][q]) for q in keys])
            mean, low, high = cluster_bootstrap(delta, [images[q] for q in keys])
            interactions[f"{target} vs {reference}"] = {"n": len(keys), "delta_pp": mean, "ci_low": low, "ci_high": high}
    groups = {}
    for qid, row in grounding.items():
        if qid not in images:
            continue
        if row["status"] == "grounded":
            groups.setdefault(row["bin"], []).append(qid)
            groups.setdefault("grounded_all", []).append(qid)
            if row["bin"] in BIN_LABELS[:3]:
                groups.setdefault("h<16", []).append(qid)
        else:
            groups.setdefault("ungrounded:" + row["status"], []).append(qid)
    by_height = {}
    for name in ["grounded_all", "h<16", *BIN_LABELS, *sorted(k for k in groups if k.startswith("ungrounded"))]:
        if name not in groups:
            continue
        entry = {"n": len(groups[name])}
        for arm in sorted({a for a, _ in scores}):
            if (arm, "LR4") in scores:
                vals = [scores[(arm, "LR4")][q] for q in groups[name] if q in scores[(arm, "LR4")]]
                entry[f"acc {arm} LR4"] = float(np.mean(vals)) if vals else None
        for target, reference in HEIGHT_CONTRASTS:
            result = paired(scores, images, (target, "LR4"), (reference, "LR4"), groups[name])
            if result:
                entry[f"{target} - {reference} LR4"] = result
        by_height[name] = entry
    features = {}
    base = regions.get("base", {})
    for source, by_region in regions.items():
        features[source] = {}
        for region, s in by_region.items():
            n = max(s["tokens"], 1)
            raw = base.get(region)
            features[source][region] = {
                "tokens": s["tokens"], "mse": s["err"] / n, "mean_cos": s["cos"] / n,
                "reduction_vs_frozen_lr4_pct": (100 * (1 - s["err"] / raw["err"]) if raw and raw["err"] and "@" not in source
                                                else None)}
    return {"images": len({r["image_id"] for r in rows}), "questions": len(images), "accuracy": accuracy,
            "contrasts": contrasts, "interactions": interactions, "by_height": by_height, "features": features}


def sanitize(obj):
    """Replace NaN/inf by None so the canonical JSON writer accepts the summary."""
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, (np.floating, np.integer)):
        return sanitize(obj.item())
    return obj


def fmt(x, digits=2):
    return "" if x is None else f"{x:.{digits}f}"


def markdown(summary):
    lines = ["# Restoration v2 summary", ""]
    for stage, s in summary.items():
        lines += [f"## {stage}: {s['images']} images, {s['questions']} questions", "", "| arm | condition | accuracy | n |",
                  "|---|---|---:|---:|"]
        for key, v in s["accuracy"].items():
            arm, cond = key.split("|")
            lines.append(f"| {arm} | {cond} | {fmt(v['accuracy'])} | {v['n']} |")
        lines += ["", "| contrast | delta pp | 95% CI | up / down |", "|---|---:|---|---|"]
        for key, v in s["contrasts"].items():
            lines.append(f"| {key} | {fmt(v['delta_pp'])} | [{fmt(v['ci_low'])}; {fmt(v['ci_high'])}] | "
                         f"{v['improved']} / {v['worsened']} |")
        for key, v in s["interactions"].items():
            lines.append(f"| interaction {key} | {fmt(v['delta_pp'])} | [{fmt(v['ci_low'])}; {fmt(v['ci_high'])}] | |")
        lines += ["", "| feature source | region | MSE vs CLEAN | reduction vs frozen LR4 % | mean cos |",
                  "|---|---|---:|---:|---:|"]
        for source, by_region in s["features"].items():
            for region in ("text", "ring", "background"):
                if region in by_region:
                    v = by_region[region]
                    lines.append(f"| {source} | {region} | {fmt(v['mse'], 3)} | {fmt(v['reduction_vs_frozen_lr4_pct'], 1)} "
                                 f"| {fmt(v['mean_cos'], 3)} |")
        lines += ["", "| group | n | " + " | ".join(f"{t} - {r}" for t, r in HEIGHT_CONTRASTS) + " |",
                  "|---|---:|" + "---|" * len(HEIGHT_CONTRASTS)]
        for name, entry in s["by_height"].items():
            cells = []
            for t, r in HEIGHT_CONTRASTS:
                v = entry.get(f"{t} - {r} LR4")
                cells.append(f"{fmt(v['delta_pp'])} [{fmt(v['ci_low'])}; {fmt(v['ci_high'])}]" if v else "")
            lines.append(f"| {name} | {entry['n']} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", default="val_inner")
    args = parser.parse_args()
    grounding = load_grounding(args.split)
    summary = {stage: stage_summary(args.run / stage, grounding)
               for stage in STAGES if (args.run / stage / "shards").is_dir()}
    if not summary:
        raise SystemExit(f"No evaluation shards under {args.run}")
    train_probes = args.run / "train" / "probes.json"
    if train_probes.is_file():
        summary["train_probes"] = read_json(train_probes)
    write_json(args.run / "summary.json", sanitize(summary))
    text = markdown({k: v for k, v in summary.items() if k in STAGES})
    if "train_probes" in summary:
        text += "\n## Training probes (val_inner subset, feature MSE vs CLEAN)\n\n```\n"
        text += "\n".join(json.dumps(p) for p in summary["train_probes"]) + "\n```\n"
    (args.run / "summary.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
