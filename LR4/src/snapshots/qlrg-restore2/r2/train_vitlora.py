"""Train vision-tower LoRA so LR4 images yield the frozen encoder's CLEAN post-Merger features.

Teacher: frozen Qwen2.5-VL-3B vision tower + merger on the CLEAN image (adapters switched off).
Student: the same tower with LoRA on the LR4 image (or on the CLEAN image, as an identity target).
Loss: token MSE over the 2048 channels, weighted (1 + text_weight) on TextOCR text tokens.
The LLM is not used, so the objective contains no answer-format signal. TextOCR is used only for the
training weights and the probe; inference needs only the image.
"""

import argparse
import io
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from qlrg.common import atomic_write, read_json, write_json
from qlrg.experiment import paired_images
from qlrg.grid_alignment import image_grid
from qlrg.qwen_wrapper import Qwen, assert_aligned
from r2.common import fraction, ids_hash, load_textocr_words, region_errors, region_masks, setup
from r2.vit_lora import VisionLoRA


class Pairs(Dataset):
    def __init__(self, root, images):
        self.root, self.images = root, images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        clean, lr4 = paired_images(self.root, image)
        return image, clean, lr4


def first(batch):
    return batch[0]


def features(qwen, batch):
    return qwen.model.model.get_image_features(batch["pixel_values"], batch["image_grid_thw"])[0]


def weighted_mse(student, teacher, weight):
    err = (student.float() - teacher.float()).pow(2).mean(-1)
    return (weight * err).sum() / weight.sum()


def save(path, obj):
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    atomic_write(path, buffer.getvalue())


@torch.no_grad()
def probe(qwen, vr, root, images, words):
    """Feature error against CLEAN, by region: frozen LR4, adapted LR4, and adapted CLEAN (drift)."""
    visual = qwen.model.model.visual
    was_training = visual.training
    visual.eval()
    totals = {}
    for image in images:
        clean, lr4 = paired_images(root, image)
        bc, bx = qwen.prepare(clean, "x"), qwen.prepare(lr4, "x")
        grid = image_grid(bx["image_grid_thw"][0].tolist())
        masks = region_masks(words.get(image["image_id"], []), image["size"], grid)
        with vr.disabled():
            fc, fx = features(qwen, bc), features(qwen, bx)
        sx, sc = features(qwen, bx), features(qwen, bc)
        for name, value in (("frozen_lr4", fx), ("adapted_lr4", sx), ("adapted_clean", sc)):
            for region, s in region_errors(value, fc, masks).items():
                slot = totals.setdefault(name, {}).setdefault(region, {"tokens": 0, "err": 0.0, "cos": 0.0})
                for key in slot:
                    slot[key] += s[key]
    if was_training:
        visual.train()
    result = {}
    for region in ("text", "ring", "background"):
        raw = totals["frozen_lr4"][region]
        new = totals["adapted_lr4"][region]
        drift = totals["adapted_clean"][region]
        n = max(raw["tokens"], 1)
        result[region] = {"tokens": raw["tokens"], "frozen_mse": raw["err"] / n, "adapted_mse": new["err"] / n,
                          "reduction_pct": 100 * (1 - new["err"] / raw["err"]) if raw["err"] > 0 else None,
                          "clean_drift_mse": drift["err"] / max(drift["tokens"], 1)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--images", type=int, default=10000)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--accumulate", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--clean-fraction", type=float, default=0.25)
    parser.add_argument("--text-weight", type=float, default=3.0)
    parser.add_argument("--probe-images", type=int, default=24)
    parser.add_argument("--probe-every", type=int, default=250)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run training inside a Slurm GPU allocation")
    if (args.run / "final.pt").exists():
        print(f"Training already complete: {args.run}", flush=True)
        return

    torch.manual_seed(args.seed)
    S = setup()
    root = S["paths"]["textvqa"]
    train = S["manifests"]["train_inner"]["images"]
    order = np.random.default_rng(args.seed).permutation(len(train))[:args.images]
    images = [train[int(i)] for i in order]
    probe_images = S["manifests"]["val_inner"]["images"][:args.probe_images]
    words, mismatched = load_textocr_words(S["paths"]["textocr"], images + probe_images)
    with_text = sum(1 for im in images if words.get(im["image_id"]))
    print(f"Training images {len(images)}, with TextOCR words {with_text}, size mismatches {mismatched}", flush=True)

    settings = {key: getattr(args, key) for key in ("images", "rank", "alpha", "lr", "accumulate", "warmup",
                                                    "clean_fraction", "text_weight", "probe_images", "seed")}
    settings.update({"train_ids_hash": ids_hash([im["image_id"] for im in images]),
                     "dataset_hashes": S["dataset_hashes"], "objective": "weighted feature MSE to frozen CLEAN",
                     "targets": "vision blocks qkv/proj/gate/up/down + merger mlp.0/mlp.2"})
    args.run.mkdir(parents=True, exist_ok=True)
    marker = args.run / "settings.json"
    if marker.exists() and read_json(marker) != json.loads(json.dumps(settings)):
        raise ValueError(f"{args.run} belongs to different training settings")
    write_json(marker, settings)

    qwen = Qwen(S["model_config"], S["paths"]["hf_hub"])
    visual = qwen.model.model.visual
    vr = VisionLoRA(visual, args.rank, args.alpha)
    params = list(vr.parameters())
    print(f"Vision LoRA parameters: {vr.count():,} on {len(vr.layers)} linear layers", flush=True)

    total_steps = math.ceil(len(images) / args.accumulate)

    def lr_factor(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, total_steps - args.warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    start, history, probes = 0, [], []
    latest = args.run / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        vr.load_state_dict(state["lora"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, history, probes = state["images_done"], state["history"], state["probes"]
        torch.set_rng_state(state["rng_cpu"])
        torch.cuda.set_rng_state(state["rng_cuda"])
        print(f"Resumed at {start} images, step {len(history)}", flush=True)
    else:
        # Identity gate: zero-initialized adapters must reproduce the frozen encoder exactly.
        clean, lr4 = paired_images(root, probe_images[0])
        bx = qwen.prepare(lr4, "x")
        with torch.inference_mode():
            on = features(qwen, bx)
            with vr.disabled():
                off = features(qwen, bx)
        if not torch.equal(on, off):
            raise RuntimeError("Zero-initialized vision LoRA changed the encoder output")
        print("Identity gate passed: zero-initialized adapters reproduce the frozen features", flush=True)
        probes.append({"step": 0, **probe(qwen, vr, root, probe_images, words)})
        print("probe", json.dumps(probes[-1]), flush=True)

    qwen.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    loader = DataLoader(Pairs(root, images[start:]), batch_size=1, shuffle=False, num_workers=args.workers,
                        collate_fn=first, prefetch_factor=4 if args.workers else None)
    step = len(history)
    window = []
    started = time.time()
    optimizer.zero_grad(set_to_none=True)
    for seen, (image, clean, lr4) in enumerate(loader, start=start + 1):
        use_clean = fraction(f"cond:{args.seed}:{image['image_id']}") < args.clean_fraction
        bc = qwen.prepare(clean, "x")
        bx = bc if use_clean else qwen.prepare(lr4, "x")
        if not use_clean:
            assert_aligned(bc, bx)
        grid = image_grid(bc["image_grid_thw"][0].tolist())
        mask = region_masks(words.get(image["image_id"], []), image["size"], grid)["text"]
        weight = 1.0 + args.text_weight * torch.as_tensor(mask, dtype=torch.float32, device=qwen.device)
        visual.eval()
        with torch.no_grad(), vr.disabled():
            teacher = features(qwen, bc)
        visual.train()
        student = features(qwen, bx)
        loss = weighted_mse(student, teacher, weight)
        if step == 0 and len(window) == 0 and not use_clean and loss.item() <= 0:
            raise RuntimeError("LR4 loss is zero before training; teacher and student are not distinct")
        (loss / args.accumulate).backward()
        window.append((loss.item(), use_clean))
        if seen % args.accumulate == 0 or seen == len(images):
            norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
            if step == 0 and norm == 0.0:
                raise RuntimeError("Vision LoRA received no gradient")
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            lr4_losses = [v for v, c in window if not c]
            clean_losses = [v for v, c in window if c]
            history.append({"step": step, "images": seen, "lr": scheduler.get_last_lr()[0], "grad_norm": norm,
                            "loss_lr4": float(np.mean(lr4_losses)) if lr4_losses else None,
                            "loss_clean": float(np.mean(clean_losses)) if clean_losses else None})
            window = []
            if step % 25 == 0 or seen == len(images):
                rate = (time.time() - started) / max(1, seen - start)
                print(json.dumps(history[-1]), f"{rate:.2f} s/image, eta {rate * (len(images) - seen) / 3600:.2f} h",
                      flush=True)
            if step % args.probe_every == 0 or seen == len(images):
                probes.append({"step": step, **probe(qwen, vr, root, probe_images, words)})
                print("probe", json.dumps(probes[-1]), flush=True)
            if step % args.save_every == 0 or seen == len(images):
                save(latest, {"lora": vr.state_dict(), "optimizer": optimizer.state_dict(),
                              "scheduler": scheduler.state_dict(), "images_done": seen, "history": history,
                              "probes": probes, "rng_cpu": torch.get_rng_state(),
                              "rng_cuda": torch.cuda.get_rng_state()})
    qwen.model.gradient_checkpointing_disable()
    visual.eval()
    save(args.run / "final.pt", {"lora": vr.state_dict(), "rank": args.rank, "alpha": args.alpha, "merger": True,
                                 "settings": settings, "history": history, "probes": probes})
    write_json(args.run / "probes.json", probes)
    print(f"Training complete: {args.run / 'final.pt'}", flush=True)


if __name__ == "__main__":
    main()
