"""Official-validation matrix: LR4 pixels versus SwinIR-restored pixels.

Factors: source {LR4, SR} x reader {A0, A2} x budget {fair576, native} x layout {full, crop, fusion}.
Crops use the archived Vision-RL² 7B boxes (chosen from LR4 + question, 20% padding) of the completed
selector benchmark; the same box cuts the LR4 and the SR image. A missing box falls back to the full
image and the question stays in the denominator. View construction is the crop_matrix view_plan.
Every arm answers the same 5,000 questions in this allocation, so all contrasts are paired.
"""

import argparse
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from qlrg.common import atomic_write, read_json, sha256, write_json
from qlrg.evaluation import evaluator
from qlrg.experiment import paired_images
from r2.common import BIN_LABELS, TUAN, cluster_bootstrap, load_grounding, setup

SELECTOR_BENCHMARK = TUAN / "Q-LRG-crop/runs/crop-benchmark-02j6px_m"
SELECTOR = "visionrl2_7b"
SOURCES = ("LR4", "SR")
READERS = ("A0", "A2")
BUDGETS = ("fair576", "native")
LAYOUTS = ("full", "crop", "fusion")


def arm_name(source, reader, budget, layout):
    return f"{source}__{reader}__{budget}__{layout}"


ARM_NAMES = [arm_name(s, r, b, l) for s in SOURCES for r in READERS for b in BUDGETS for l in LAYOUTS]


class Context:
    def __init__(self, S):
        from r2.evaluate import load_checkpoint
        from r2.sr import WEIGHTS, load_swinir, weights_sha256
        from scripts.crop_fusion import FusionQwen
        from scripts.crop_restore_followup import load_boxes

        self.S = S
        self.model = FusionQwen(S["model_config"], S["paths"]["hf_hub"])
        torch.backends.cuda.matmul.allow_tf32 = False
        self.lora, a2 = load_checkpoint(self.model, S["s1_config"], "A2")
        proposals, archived = load_boxes(SELECTOR_BENCHMARK, S["dataset_hashes"]["official_val"], a2)
        self.proposals = proposals[SELECTOR]
        expected = {(im["image_id"], q["question_id"])
                    for im in S["manifests"]["official_val"]["images"] for q in im["questions"]}
        if self.proposals.keys() != expected:
            raise ValueError("Archived boxes do not cover the 5,000 official validation questions")
        self.swinir = load_swinir(self.model.device)
        self.scorer = evaluator()
        self.gates = {}
        self.provenance = {"A2": a2, "SwinIR": {"path": str(WEIGHTS), "sha256": weights_sha256()},
                           "selector_benchmark": {"path": str(SELECTOR_BENCHMARK),
                                                  "predictions_sha256": sha256(SELECTOR_BENCHMARK / "predictions.jsonl"),
                                                  "selector": SELECTOR}}


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    value = fn()
    torch.cuda.synchronize()
    return value, time.perf_counter() - start


@torch.inference_mode()
def predict_image(ctx, image, check_protocol):
    from r2.sr import BICUBIC, restore
    from scripts.crop_matrix import view_plan

    model, scorer = ctx.model, ctx.scorer
    clean, lr4 = paired_images(ctx.S["paths"]["textvqa"], image)
    (low, restored), sr_seconds = timed(lambda: restore(ctx.swinir, clean))
    if check_protocol and low.resize(clean.size, BICUBIC).tobytes() != lr4.tobytes():
        raise RuntimeError("SR input does not match the LR4 protocol")
    if restored.size != lr4.size:
        raise RuntimeError("SR image has a different canvas from LR4")
    pixels = {"LR4": lr4, "SR": restored}
    rows, cache = [], {}
    for question in image["questions"]:
        qid = question["question_id"]
        proposal = ctx.proposals[(image["image_id"], qid)]
        box = proposal["box"]
        if box is not None and not (0 <= box[0] < box[2] <= lr4.width and 0 <= box[1] < box[3] <= lr4.height):
            raise ValueError(f"Archived box is outside the image: {qid} {box}")
        refs = scorer._compute_answer_scores(question["answers"])
        for source in SOURCES:
            for budget in BUDGETS:
                for layout in LAYOUTS:
                    flags = (False, False) if layout == "fusion" else (False,)
                    views, names, _, tokens = view_plan(pixels[source], box, layout, budget, flags)
                    batch, grids = model.prepare_views(list(views), question["question"],
                                                       exact_budget=tokens is not None)
                    key = (source, budget, tuple(names), tuple(tuple(g) for g in grids),
                           None if tuple(names) == ("full",) else qid)
                    if key not in cache:
                        cache[key] = timed(lambda: tuple(model.encode_views(batch)))
                    features, vision_seconds = cache[key]
                    gate = f"{budget}__{layout}"
                    if gate not in ctx.gates and (layout == "full" or box is not None):
                        if not torch.equal(model.prefill_logits(batch), model.prefill_logits(batch, features)):
                            raise RuntimeError(f"Identity injection changed logits: {gate}")
                        ctx.gates[gate] = {"question_id": qid, "logits_exact": True}
                    for reader in READERS:
                        with ctx.lora.attached() if reader == "A2" else nullcontext():
                            result = model.generate(batch, features)
                        normalized = scorer.answer_processor(result["answer"])
                        rows.append({
                            "arm": arm_name(source, reader, budget, layout), "source": source, "reader": reader,
                            "budget": budget, "layout": layout, "image_id": image["image_id"], "question_id": qid,
                            "answer": result["answer"], "normalized_answer": normalized,
                            "score": refs.get(normalized, 0.0), "answer_tokens": len(result["token_ids"]),
                            "fallback": box is None and layout != "full", "crop_xyxy": list(box) if box else None,
                            "visual_tokens": int(sum(h * w for h, w in grids)),
                            "view_tokens": [int(h * w) for h, w in grids],
                            "vision_seconds": vision_seconds, "generation_seconds": result["generation_seconds"],
                            "selector_seconds": proposal["selector_seconds"] if layout != "full" else 0.0,
                            "sr_seconds": sr_seconds if source == "SR" else 0.0})
        cache = {k: v for k, v in cache.items() if k[4] is None}
    return {"image_id": image["image_id"], "rows": rows, "sr_seconds": sr_seconds}


def contrasts(scores, images, pairs, qids=None, repeats=10000):
    out = {}
    for target, reference in pairs:
        if target not in scores or reference not in scores:
            continue
        keys = sorted(set(scores[target]) & set(scores[reference]) & (set(qids) if qids is not None else set(scores[target])))
        if not keys:
            continue
        delta = np.array([scores[target][k] - scores[reference][k] for k in keys])
        mean, low, high = cluster_bootstrap(delta, [images[k] for k in keys], repeats)
        out[f"{target} - {reference}"] = {"n": len(keys), "delta_pp": mean, "ci_low": low, "ci_high": high,
                                          "improved": int((delta > 0).sum()), "worsened": int((delta < 0).sum())}
    return out


def summarize(run, split="official_val"):
    rows = []
    for path in sorted((run / "shards").glob("*.json")):
        rows.extend(read_json(path)["rows"])
    scores, images, meta = {}, {}, {}
    for row in rows:
        scores.setdefault(row["arm"], {})[row["question_id"]] = 100.0 * row["score"]
        images[row["question_id"]] = row["image_id"]
        m = meta.setdefault(row["arm"], {"tokens": [], "fallbacks": 0, "generation": [], "pipeline": []})
        m["tokens"].append(row["visual_tokens"])
        m["fallbacks"] += int(row["fallback"])
        m["generation"].append(row["generation_seconds"])
        m["pipeline"].append(row["vision_seconds"] + row["generation_seconds"] + row["selector_seconds"] + row["sr_seconds"])
    accuracy = {arm: {"accuracy": float(np.mean(list(scores[arm].values()))), "n": len(scores[arm]),
                      "mean_visual_tokens": float(np.mean(meta[arm]["tokens"])), "fallbacks": meta[arm]["fallbacks"],
                      "pipeline_p50_ms_approx": 1000 * float(np.median(meta[arm]["pipeline"]))}
                for arm in ARM_NAMES if arm in scores}
    restore_pairs = [(arm_name("SR", r, b, l), arm_name("LR4", r, b, l)) for r in READERS for b in BUDGETS for l in LAYOUTS]
    layout_pairs = []
    for s in SOURCES:
        for r in READERS:
            for b in BUDGETS:
                layout_pairs += [(arm_name(s, r, b, "crop"), arm_name(s, r, b, "full")),
                                 (arm_name(s, r, b, "fusion"), arm_name(s, r, b, "full")),
                                 (arm_name(s, r, b, "fusion"), arm_name(s, r, b, "crop"))]
    headline = [(arm_name("SR", "A0", "native", "fusion"), arm_name("LR4", "A0", "native", "full")),
                (arm_name("SR", "A2", "native", "fusion"), arm_name("LR4", "A2", "native", "full")),
                (arm_name("SR", "A2", "native", "fusion"), arm_name("LR4", "A0", "native", "full")),
                (arm_name("SR", "A0", "native", "full"), arm_name("LR4", "A2", "native", "full")),
                (arm_name("SR", "A0", "fair576", "fusion"), arm_name("LR4", "A0", "fair576", "full"))]
    result = {"questions": len(images), "images": len(set(images.values())), "accuracy": accuracy,
              "sr_vs_lr4": contrasts(scores, images, restore_pairs),
              "layouts": contrasts(scores, images, layout_pairs), "headline": contrasts(scores, images, headline)}
    interactions = {}
    for r in READERS:
        for b in BUDGETS:
            for layout in ("crop", "fusion"):
                keys = sorted(images)
                need = [arm_name(s, r, b, l) for s in SOURCES for l in (layout, "full")]
                if not all(a in scores for a in need):
                    continue
                delta = np.array([(scores[arm_name("SR", r, b, layout)][k] - scores[arm_name("LR4", r, b, layout)][k])
                                  - (scores[arm_name("SR", r, b, "full")][k] - scores[arm_name("LR4", r, b, "full")][k])
                                  for k in keys])
                mean, low, high = cluster_bootstrap(delta, [images[k] for k in keys], 10000)
                interactions[f"{r} {b}: SR gain in {layout} minus SR gain in full"] = {
                    "delta_pp": mean, "ci_low": low, "ci_high": high}
    result["interactions"] = interactions
    grounding = load_grounding(split)
    groups = {}
    for qid, g in grounding.items():
        if qid not in images:
            continue
        if g["status"] == "grounded":
            groups.setdefault(g["bin"], []).append(qid)
            groups.setdefault("grounded_all", []).append(qid)
        else:
            groups.setdefault("ungrounded:" + g["status"], []).append(qid)
    height_pairs = [(arm_name("SR", "A0", "native", "full"), arm_name("LR4", "A0", "native", "full")),
                    (arm_name("SR", "A2", "native", "full"), arm_name("LR4", "A2", "native", "full")),
                    (arm_name("SR", "A2", "native", "fusion"), arm_name("LR4", "A2", "native", "fusion"))]
    result["by_height"] = {name: {"n": len(groups[name]), **contrasts(scores, images, height_pairs, groups[name], 2000)}
                           for name in ["grounded_all", *BIN_LABELS, *sorted(k for k in groups if k.startswith("ungrounded"))]
                           if name in groups}
    return result


def to_markdown(summary):
    def ci(v):
        return f"{v['delta_pp']:+.2f} [{v['ci_low']:+.2f}; {v['ci_high']:+.2f}]"

    lines = [f"# SR matrix: {summary['images']} images, {summary['questions']} questions", "",
             "| arm | accuracy | tokens | fallbacks | pipeline p50 ms (approx) |", "|---|---:|---:|---:|---:|"]
    for arm, v in summary["accuracy"].items():
        lines.append(f"| {arm} | {v['accuracy']:.2f} | {v['mean_visual_tokens']:.0f} | {v['fallbacks']} | "
                     f"{v['pipeline_p50_ms_approx']:.0f} |")
    for title, key in (("SR minus LR4", "sr_vs_lr4"), ("Layouts", "layouts"), ("Headline", "headline")):
        lines += ["", f"## {title}", "", "| contrast | delta pp [95% CI] | up / down |", "|---|---|---|"]
        for name, v in summary[key].items():
            lines.append(f"| {name} | {ci(v)} | {v['improved']} / {v['worsened']} |")
    lines += ["", "## Interactions", "", "| contrast | delta pp [95% CI] |", "|---|---|"]
    lines += [f"| {k} | {ci(v)} |" for k, v in summary["interactions"].items()]
    lines += ["", "## By answer-text height (TextOCR, original pixels)", ""]
    for name, entry in summary["by_height"].items():
        cells = [f"{k}: {ci(v)}" for k, v in entry.items() if k != "n"]
        lines.append(f"- {name} (n = {entry['n']}): " + "; ".join(cells))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--limit-images", type=int)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if args.summary_only:
        summary = summarize(args.run)
        write_json(args.run / "summary.json", summary)
        (args.run / "summary.md").write_text(to_markdown(summary), encoding="utf-8")
        print(to_markdown(summary), flush=True)
        return
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run the SR matrix inside a Slurm GPU allocation")
    if (args.run / "COMPLETE").exists():
        print(f"SR matrix already complete: {args.run}", flush=True)
        return
    S = setup()
    manifest = S["manifests"]["official_val"]
    images = manifest["images"][:args.limit_images] if args.limit_images else manifest["images"]
    ctx = Context(S)
    settings = {"split": "official_val", "images": len(images), "arms": ARM_NAMES,
                "dataset_hashes": S["dataset_hashes"], "provenance": ctx.provenance, "model": S["model_config"]}
    args.run.mkdir(parents=True, exist_ok=True)
    marker = args.run / "settings.json"
    if marker.exists() and read_json(marker) != read_json_roundtrip(settings):
        raise ValueError(f"{args.run} belongs to different settings")
    write_json(marker, settings)
    shards = args.run / "shards"
    shards.mkdir(exist_ok=True)
    started, done_before = time.time(), 0
    for index, image in enumerate(images, 1):
        path = shards / f"{image['image_id']}.json"
        if path.exists():
            done_before += 1
            continue
        write_json(path, predict_image(ctx, image, check_protocol=(index - done_before == 1)))
        finished = index - done_before
        if finished % 50 == 0 or index == len(images) or finished <= 2:
            rate = (time.time() - started) / max(1, finished)
            print(f"SR matrix: {index}/{len(images)} images, {rate:.2f} s/image, "
                  f"eta {rate * (len(images) - index) / 3600:.2f} h, gates {sorted(ctx.gates)}", flush=True)
    write_json(args.run / "identity.json", ctx.gates)
    atomic_write(args.run / "COMPLETE", b"ok\n")
    print(f"SR matrix complete: {args.run}", flush=True)


def read_json_roundtrip(obj):
    import json
    return json.loads(json.dumps(obj, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
