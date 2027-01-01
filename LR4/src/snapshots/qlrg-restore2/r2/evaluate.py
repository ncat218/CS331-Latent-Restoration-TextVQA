"""Evaluate restoration arms on one split with the pinned Q-LRG protocol.

Arm      feature source                                  reader
A0       frozen encoder                                  frozen Qwen2.5-VL-3B
A2       frozen encoder                                  Qwen + LLM LoRA A2 (job 11305)
S1b      frozen encoder + S1b post-Merger (job 11305)    frozen Qwen
SR       SwinIR x4 on the true low-resolution image      frozen Qwen        (LR4 only)
SR_A2    SwinIR x4                                       Qwen + A2          (LR4 only)
VR       encoder with the trained vision LoRA            frozen Qwen
VR_A2    encoder with the trained vision LoRA            Qwen + A2

All arms of one run answer the same questions in the same allocation, so contrasts are paired.
Feature errors are measured against the frozen encoder's CLEAN features, by TextOCR region.
"""

import argparse
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from qlrg.common import atomic_write, read_json, sha256, write_json
from qlrg.evaluation import evaluator
from qlrg.experiment import paired_images
from qlrg.grid_alignment import image_grid
from qlrg.qwen_wrapper import Qwen, assert_aligned
from qlrg.s1_run import make_adapter
from r2.common import MAIN_S1, load_split_words, region_errors, region_masks, setup

ARMS = {"A0": ("base", None), "A2": ("base", "A2"), "S1b": ("s1b", None), "SR": ("sr", None),
        "SR_A2": ("sr", "A2"), "VR": ("vr", None), "VR_A2": ("vr", "A2")}
LR4_ONLY = {"SR", "SR_A2"}


def load_checkpoint(qwen, config, arm, examples=62258):
    path = MAIN_S1 / "variants" / arm / "checkpoint.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["arm"] != arm or state["examples"] != examples:
        raise ValueError(f"Unexpected {arm} checkpoint provenance")
    adapter = make_adapter(qwen, arm, config)
    adapter.load_state_dict(state["adapter"], strict=True)
    adapter.eval().requires_grad_(False)
    return adapter, {"path": str(path), "sha256": sha256(path)}


@torch.inference_mode()
def encode(qwen, batch):
    return qwen.model.model.get_image_features(batch["pixel_values"], batch["image_grid_thw"])[0]


class Context:
    def __init__(self, args, S):
        self.args, self.S = args, S
        self.qwen = Qwen(S["model_config"], S["paths"]["hf_hub"])
        sources = {ARMS[a][0] for a in args.arms}
        readers = {ARMS[a][1] for a in args.arms}
        self.provenance = {}
        self.s1b = self.a2 = self.swinir = self.vr = None
        if "s1b" in sources:
            self.s1b, self.provenance["S1b"] = load_checkpoint(self.qwen, S["s1_config"], "S1b")
        if "A2" in readers:
            self.a2, self.provenance["A2"] = load_checkpoint(self.qwen, S["s1_config"], "A2")
        if "sr" in sources:
            from r2.sr import WEIGHTS, load_swinir, weights_sha256
            self.swinir = load_swinir(self.qwen.device)
            self.provenance["SwinIR"] = {"path": str(WEIGHTS), "sha256": weights_sha256()}
        if "vr" in sources:
            from r2.vit_lora import VisionLoRA
            state = torch.load(args.vr, map_location="cpu", weights_only=True)
            self.vr = VisionLoRA(self.qwen.model.model.visual, state["rank"], state["alpha"], state["merger"])
            self.vr.load_state_dict(state["lora"])
            self.provenance["VR"] = {"path": str(args.vr), "sha256": sha256(args.vr), "parameters": self.vr.count()}
        self.scorer = evaluator()

    def frozen(self):
        return self.vr.disabled() if self.vr is not None else nullcontext()


def image_record(ctx, image, words, check_identity):
    qwen, root = ctx.qwen, ctx.S["paths"]["textvqa"]
    clean, lr4 = paired_images(root, image)
    first_question = image["questions"][0]["question"]
    bc, bx = qwen.prepare(clean, first_question), qwen.prepare(lr4, first_question)
    assert_aligned(bc, bx)
    grid = image_grid(bx["image_grid_thw"][0].tolist())
    masks = region_masks(words.get(image["image_id"], []), image["size"], grid)
    sources = {ARMS[a][0] for a in ctx.args.arms}
    feats, timing = {}, {}
    with ctx.frozen():
        feats[("base", "CLEAN")], feats[("base", "LR4")] = encode(qwen, bc), encode(qwen, bx)
        if check_identity:
            qwen.compare(bx, bx, feats[("base", "LR4")])
    if "s1b" in sources:
        with torch.inference_mode():
            for cond in ("CLEAN", "LR4"):
                feats[("s1b", cond)] = ctx.s1b(feats[("base", cond)], grid)[0].to(qwen.dtype)
    if "sr" in sources:
        from r2.sr import BICUBIC, restore
        torch.cuda.synchronize()
        started = time.perf_counter()
        low, restored = restore(ctx.swinir, clean)
        torch.cuda.synchronize()
        timing["sr_seconds"] = time.perf_counter() - started
        if check_identity and low.resize(clean.size, BICUBIC).tobytes() != lr4.tobytes():
            raise RuntimeError("SR input does not match the LR4 protocol")
        bs = qwen.prepare(restored, first_question)
        if bs["image_grid_thw"][0].tolist() != bx["image_grid_thw"][0].tolist():
            raise RuntimeError("SR image changed the token grid")
        with ctx.frozen():
            feats[("sr", "LR4")] = encode(qwen, bs)
    if "vr" in sources:
        feats[("vr", "CLEAN")], feats[("vr", "LR4")] = encode(qwen, bc), encode(qwen, bx)
    clean_ref = feats[("base", "CLEAN")]
    regions = {}
    for (source, cond), value in feats.items():
        if source == "base" and cond == "CLEAN":
            continue
        regions[source if cond == "LR4" else f"{source}@CLEAN"] = region_errors(value, clean_ref, masks)
    rows = []
    for question in image["questions"]:
        refs = ctx.scorer._compute_answer_scores(question["answers"])
        prompts = {"CLEAN": qwen.prepare(clean, question["question"]), "LR4": qwen.prepare(lr4, question["question"])}
        for arm in ctx.args.arms:
            source, reader = ARMS[arm]
            for cond in ("CLEAN", "LR4"):
                if arm in LR4_ONLY and cond == "CLEAN":
                    continue
                context = ctx.a2.attached() if reader == "A2" else nullcontext()
                with context:
                    answer = qwen.generate(prompts[cond], feats[(source, cond)])
                normalized = ctx.scorer.answer_processor(answer["answer"])
                rows.append({"image_id": image["image_id"], "question_id": question["question_id"], "arm": arm,
                             "condition": cond, "answer": answer["answer"], "normalized_answer": normalized,
                             "score": refs.get(normalized, 0.0), "answer_tokens": len(answer["token_ids"])})
    return {"image_id": image["image_id"], "grid": list(grid), "regions": regions, "rows": rows, "timing": timing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=("val_inner", "official_val"), default="val_inner")
    parser.add_argument("--arms", nargs="+", choices=sorted(ARMS), required=True)
    parser.add_argument("--vr", type=Path, help="final.pt of r2.train_vitlora (required for VR arms)")
    parser.add_argument("--limit-images", type=int)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run evaluation inside a Slurm GPU allocation")
    if any(ARMS[a][0] == "vr" for a in args.arms) and not (args.vr and args.vr.is_file()):
        raise ValueError("VR arms need --vr pointing to a trained final.pt")
    if (args.run / "COMPLETE").exists():
        print(f"Evaluation already complete: {args.run}", flush=True)
        return

    S = setup()
    manifest = S["manifests"][args.split]
    images = manifest["images"][:args.limit_images] if args.limit_images else manifest["images"]
    words = load_split_words(args.split)
    ctx = Context(args, S)
    settings = {"split": args.split, "arms": args.arms, "images": len(images), "dataset_hashes": S["dataset_hashes"],
                "provenance": ctx.provenance, "model": S["model_config"]}
    args.run.mkdir(parents=True, exist_ok=True)
    marker = args.run / "settings.json"
    if marker.exists() and read_json(marker) != read_json_roundtrip(settings):
        raise ValueError(f"{args.run} belongs to different evaluation settings")
    write_json(marker, settings)
    shards = args.run / "shards"
    shards.mkdir(exist_ok=True)
    started, done_before = time.time(), 0
    for index, image in enumerate(images, 1):
        path = shards / f"{image['image_id']}.json"
        if path.exists():
            done_before += 1
            continue
        write_json(path, image_record(ctx, image, words, check_identity=(index == 1)))
        finished = index - done_before
        if finished % 50 == 0 or index == len(images):
            rate = (time.time() - started) / max(1, finished)
            print(f"{args.split}: {index}/{len(images)} images, {rate:.2f} s/image, "
                  f"eta {rate * (len(images) - index) / 3600:.2f} h", flush=True)
    atomic_write(args.run / "COMPLETE", b"ok\n")
    print(f"Evaluation complete: {args.run}", flush=True)


def read_json_roundtrip(obj):
    import json
    return json.loads(json.dumps(obj, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
