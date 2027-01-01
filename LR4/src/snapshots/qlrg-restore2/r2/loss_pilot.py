"""Loss pilot for encoder-side latent restoration (vision-tower LoRA), all arms in one allocation.

Every arm uses the same architecture (LoRA rank 16 on the 32 vision blocks + merger), the same
training images in the same order, the same CLEAN/LR4 assignment, seed and optimizer. Only the
training signal changes:

  feature  MSE to the frozen encoder's CLEAN post-Merger features, uniform or x4 on TextOCR tokens
  kd       KL between the frozen LLM's answer distribution on CLEAN features (teacher, its own greedy
           answer as the prefix) and on the restored features. Uses no VQA labels.
  vqa      answer cross-entropy on the majority human answer through the frozen LLM (task labels)
  ocr      cross-entropy for reading one TextOCR word inside a box through the frozen LLM

The LLM stays frozen in every arm. Inference needs only the image and the question.
Stages: prepare (choose question/word, cache teacher answers) -> train -> eval -> summary.
"""

import argparse
import json
import math
import os
import sys
import time
import traceback
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from qlrg.common import atomic_write, read_json, sha256, write_json
from qlrg.evaluation import evaluator
from qlrg.experiment import paired_images
from qlrg.grid_alignment import image_grid
from qlrg.qwen_wrapper import Qwen, assert_aligned
from qlrg.s1_model import text_training
from r2.common import (BIN_LABELS, TUAN, cluster_bootstrap, fraction, ids_hash, load_grounding,
                       load_split_words, region_errors, region_masks, setup)
from r2.vit_lora import VisionLoRA

ARMS = {
    "mse":             {"feat": "uniform", "kd": 0, "vqa": 0, "ocr": 0, "source": "lr4"},
    "mse_text":        {"feat": "text", "kd": 0, "vqa": 0, "ocr": 0, "source": "lr4"},
    "kd":              {"feat": None, "kd": 1, "vqa": 0, "ocr": 0, "source": "lr4"},
    "vqa":             {"feat": None, "kd": 0, "vqa": 1, "ocr": 0, "source": "lr4"},
    "ocr":             {"feat": None, "kd": 0, "vqa": 0, "ocr": 1, "source": "lr4"},
    "mse_text_kd":     {"feat": "text", "kd": 1, "vqa": 0, "ocr": 0, "source": "lr4"},
    "mse_text_vqa":    {"feat": "text", "kd": 0, "vqa": 1, "ocr": 0, "source": "lr4"},
    "mse_text_ocr":    {"feat": "text", "kd": 0, "vqa": 0, "ocr": 1, "source": "lr4"},
    "mse_text_kd_ocr": {"feat": "text", "kd": 1, "vqa": 0, "ocr": 1, "source": "lr4"},
    "sr_mse_text_kd":  {"feat": "text", "kd": 1, "vqa": 0, "ocr": 0, "source": "sr"},
}
VR10K = TUAN / "qlrg-restore2/runs/r2-20261126/train/final.pt"
EVAL_ONLY = {"frozen": {"source": "lr4"}, "sr_frozen": {"source": "sr"}, "vr10k": {"source": "lr4"}}
RANK, ALPHA, TEXT_WEIGHT = 16, 32.0, 3.0


# ----------------------------------------------------------------------------------------- helpers
def short_side(polygon):
    pts = np.asarray(polygon, dtype=float)
    best = None
    for i in range(len(pts)):
        edge = pts[(i + 1) % len(pts)] - pts[i]
        length = float(np.hypot(*edge))
        if length < 1e-6:
            continue
        u = edge / length
        v = np.array([-u[1], u[0]])
        a, b = pts @ u, pts @ v
        w, h = float(a.max() - a.min()), float(b.max() - b.min())
        if best is None or w * h < best[0]:
            best = (w * h, w, h)
    return 0.0 if best is None else min(best[1], best[2])


def readable(word, size):
    text = word["text"].strip()
    if not (2 <= len(text) <= 24) or text in {".", "###"} or not any(c.isalnum() for c in text):
        return False
    xs, ys = zip(*word["polygon"])
    if min(xs) < 0 or min(ys) < 0 or max(xs) > size[0] or max(ys) > size[1]:
        return False
    return short_side(word["polygon"]) >= 8.0


def ocr_question(word, size, thw):
    """Box in the pixel space of the processed image, as Qwen2.5-VL grounding uses absolute coordinates."""
    _, h, w = (int(v) for v in thw)
    sx, sy = (w * 14) / size[0], (h * 14) / size[1]
    xs, ys = zip(*word["polygon"])
    x1, y1, x2, y2 = (round(min(xs) * sx), round(min(ys) * sy), round(max(xs) * sx), round(max(ys) * sy))
    return f"What is the text inside the box ({x1}, {y1}), ({x2}, {y2})?"


def encode(qwen, batch):
    return qwen.model.model.get_image_features(batch["pixel_values"], batch["image_grid_thw"])[0]


def answer_logits(qwen, prompt, feature, target_ids):
    """Teacher-forced logits that predict target_ids, with the image features replaced."""
    ids = prompt["input_ids"]
    answer = ids.new_tensor([target_ids])
    positions = torch.arange(ids.shape[1] - 1, ids.shape[1] + answer.shape[1] - 1, device=ids.device)
    full = dict(prompt)
    full["input_ids"] = torch.cat((ids, answer), dim=1)
    full["attention_mask"] = torch.cat((prompt["attention_mask"], prompt["attention_mask"].new_ones(answer.shape)), dim=1)
    with qwen.replacement(full, feature):
        logits = qwen.model(**full, use_cache=False, logits_to_keep=positions).logits
    return logits[0].float(), answer[0]


def kd_loss(teacher_logits, student_logits):
    t = F.log_softmax(teacher_logits, dim=-1)
    s = F.log_softmax(student_logits, dim=-1)
    return (t.exp() * (t - s)).sum(-1).mean()


def reset_lora(vr, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        for layer in vr.layers.values():
            torch.nn.init.kaiming_uniform_(layer.down.weight, a=math.sqrt(5))
            torch.nn.init.zeros_(layer.up.weight)
    vr.set_enabled(True)


def save(path, obj):
    import io
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    atomic_write(path, buffer.getvalue())


def recovery_root(args):
    default = Path.home() / ".local/state/qlrg" / args.run.parent.parent.name
    return Path(os.environ.get("QLRG_RECOVERY_DIR", str(default))) / args.run.name


def resume_binding(args, arm, cfg, weights, data_digest):
    return {"schema": 1, "arm": arm, "config": cfg, "weights": weights,
            "train_data_sha256": data_digest, "seed": args.seed, "lr": args.lr,
            "accumulate": args.accumulate, "warmup": args.warmup,
            "clean_fraction": args.clean_fraction, "max_answer_tokens": args.max_answer_tokens,
            "rank": RANK, "alpha": ALPHA}


def restore_training(state, vr, optimizer, scheduler, binding, total, accumulate):
    if state.get("resume_binding") != binding:
        raise ValueError("Resume checkpoint differs in data, objective or training configuration")
    seen, step = int(state["seen"]), int(state["step"])
    if not 0 < seen <= total or (seen != total and seen % accumulate):
        raise ValueError(f"Resume is not at an optimizer boundary: {seen}/{total}")
    if step != math.ceil(seen / accumulate) or len(state["history"]) != step:
        raise ValueError("Resume step/history does not match the saved image offset")
    vr.load_state_dict(state["lora"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    optimizer.zero_grad(set_to_none=True)
    return seen, step, state["history"], float(state["training_seconds"])


def restore_rng(state):
    torch.set_rng_state(state["torch_rng"])
    if state.get("cuda_rng"):
        torch.cuda.set_rng_state_all(state["cuda_rng"])


def save_progress(path, fallback, vr, optimizer, scheduler, binding, seen, step, history, elapsed):
    state = {"resume_binding": binding, "lora": vr.state_dict(),
             "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
             "seen": seen, "step": step, "history": history, "training_seconds": elapsed,
             "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}
    try:
        save(path, state)
    except OSError as error:
        fallback.parent.mkdir(parents=True, exist_ok=True)
        save(fallback, state)
        raise OSError(f"Checkpoint write failed at {path}; recoverable state saved at {fallback}: {error}") from error


def report_failure(args):
    diagnostic = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "job_id": os.environ.get("SLURM_JOB_ID"), "stage": args.stage,
                  "run": str(args.run), "context": getattr(args, "failure_context", None),
                  "traceback": traceback.format_exc()}
    destinations = [recovery_root(args) / f"failure-{args.stage}-{os.environ.get('SLURM_JOB_ID', 'local')}.json",
                    args.run / "failure.json"]
    for path in destinations:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, diagnostic)
        except OSError:
            pass
    try:
        sys.stderr.write(diagnostic["traceback"])
        sys.stderr.flush()
    except OSError:
        pass


class Pairs(Dataset):
    def __init__(self, root, images):
        self.root, self.images = root, images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        clean, lr4 = paired_images(self.root, self.images[index])
        return index, clean, lr4


def first(batch):
    return batch[0]


# ----------------------------------------------------------------------------------------- prepare
@torch.inference_mode()
def prepare(args):
    out = args.run / "train_data.json"
    if out.exists():
        print(f"prepare: already done ({out})", flush=True)
        return
    S = setup()
    train = S["manifests"]["train_inner"]["images"]
    order = np.random.default_rng(args.seed).permutation(len(train))[:args.images]
    images = [train[int(i)] for i in order]
    with open(S["paths"]["textocr"], encoding="utf-8") as handle:
        ocr = json.load(handle)
    qwen = Qwen(S["model_config"], S["paths"]["hf_hub"])
    records, with_word, with_text = [], 0, 0
    for index, image in enumerate(images, 1):
        iid = image["image_id"]
        questions = image["questions"]
        question = questions[int(fraction(f"q:{args.seed}:{iid}") * len(questions))]
        majority = Counter(a.strip() for a in question["answers"] if a.strip()).most_common(1)[0][0]
        words = []
        meta = ocr["imgs"].get(iid)
        if meta is not None and [meta["width"], meta["height"]] == image["size"]:
            for annotation_id in ocr["imgToAnns"].get(iid, []):
                row = ocr["anns"][str(annotation_id)]
                points = row["points"]
                if len(points) >= 6 and len(points) % 2 == 0:
                    words.append({"polygon": [[float(points[i]), float(points[i + 1])] for i in range(0, len(points), 2)],
                                  "text": row["utf8_string"]})
        candidates = [w for w in words if readable(w, image["size"])]
        word = candidates[int(fraction(f"w:{args.seed}:{iid}") * len(candidates))] if candidates else None
        with_word += word is not None
        with_text += bool(words)
        clean, _ = paired_images(S["paths"]["textvqa"], image)
        answer = qwen.generate(qwen.prepare(clean, question["question"]))
        records.append({"image_id": iid, "question_id": question["question_id"], "question": question["question"],
                        "majority": majority, "teacher_tokens": answer["token_ids"], "teacher_answer": answer["answer"],
                        "word": word, "polygons": [{"polygon": w["polygon"]} for w in words]})
        if index % 250 == 0 or index == len(images):
            print(f"prepare: {index}/{len(images)} images", flush=True)
    del ocr
    settings = {"images": len(images), "seed": args.seed, "train_ids_hash": ids_hash([im["image_id"] for im in images]),
                "with_textocr_words": with_text, "with_readable_word": with_word, "dataset_hashes": S["dataset_hashes"]}
    write_json(out, {"settings": settings, "records": records})
    print("prepare:", json.dumps(settings), flush=True)


# ----------------------------------------------------------------------------------------- train
def train(args):
    data = read_json(args.run / "train_data.json")
    data_digest = sha256(args.run / "train_data.json")
    records = data["records"]
    S = setup()
    root = S["paths"]["textvqa"]
    by_id = {im["image_id"]: im for im in S["manifests"]["train_inner"]["images"]}
    images = [by_id[r["image_id"]] for r in records]
    qwen = Qwen(S["model_config"], S["paths"]["hf_hub"])
    visual = qwen.model.model.visual
    vr = VisionLoRA(visual, RANK, ALPHA)
    params = list(vr.parameters())
    tokenizer = qwen.processor.tokenizer
    eos = tokenizer.eos_token_id
    swinir = None
    if any(ARMS[a]["source"] == "sr" for a in args.arms):
        from r2.sr import load_swinir
        swinir = load_swinir(qwen.device)
    weights = {"mse": args.w_mse, "kd": args.w_kd, "vqa": args.w_vqa, "ocr": args.w_ocr}
    for arm in args.arms:
        cfg = ARMS[arm]
        args.failure_context = {"arm": arm}
        out = args.run / "train" / arm
        if (out / "final.pt").exists():
            print(f"=== train {arm}: already done", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        reset_lora(vr, args.seed)
        steps = math.ceil(len(images) / args.accumulate)
        warmup = max(1, min(args.warmup, steps // 5))

        def lr_factor(step):
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(1, steps - warmup)
            return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
        history, window, started, step = [], [], time.time(), 0
        offset, prior_seconds, resume_state = 0, 0.0, None
        binding = resume_binding(args, arm, cfg, weights, data_digest)
        latest = out / "latest.pt"
        fallback = recovery_root(args) / "train" / arm / "latest.pt"
        candidates = sorted((p for p in (latest, fallback) if p.is_file()),
                            key=lambda p: p.stat().st_mtime, reverse=True)
        if candidates:
            resume_state = torch.load(candidates[0], map_location="cpu", weights_only=True)
            offset, step, history, prior_seconds = restore_training(
                resume_state, vr, optimizer, scheduler, binding, len(images), args.accumulate)
            print(f"=== resume {arm}: image {offset}/{len(images)}, step {step}, from {candidates[0]}", flush=True)
        loader = DataLoader(Subset(Pairs(root, images), range(offset, len(images))), batch_size=1,
                            shuffle=False, num_workers=args.workers, collate_fn=first,
                            prefetch_factor=4 if args.workers else None)
        iterator = iter(loader)
        # Worker initialization can consume CPU RNG; restore after constructing the iterator.
        if resume_state is not None:
            restore_rng(resume_state)
            del resume_state
        checkpoint_every = max(1, math.ceil(steps / 5))
        print(f"=== train {arm}: {json.dumps(cfg)} on {len(images)} images, {steps} steps", flush=True)
        optimizer.zero_grad(set_to_none=True)
        with text_training(qwen.model, True):
            for seen, (index, clean, lr4) in enumerate(iterator, offset + 1):
                rec, image = records[index], images[index]
                args.failure_context = {"arm": arm, "image_number": seen,
                                        "image_id": rec["image_id"], "optimizer_step": step}
                use_clean = fraction(f"cond:{args.seed}:{rec['image_id']}") < args.clean_fraction
                if use_clean:
                    student_image = clean
                elif cfg["source"] == "sr":
                    from r2.sr import restore
                    with torch.no_grad():
                        student_image = restore(swinir, clean)[1]
                else:
                    student_image = lr4
                bc = qwen.prepare(clean, rec["question"])
                bs = qwen.prepare(student_image, rec["question"])
                assert_aligned(bc, bs)
                grid = image_grid(bs["image_grid_thw"][0].tolist())
                visual.eval()
                with torch.no_grad(), vr.disabled():
                    teacher = encode(qwen, bc)
                visual.train()
                student = encode(qwen, bs)
                parts = {}
                if cfg["feat"]:
                    weight = torch.ones(student.shape[0], device=qwen.device)
                    if cfg["feat"] == "text":
                        mask = region_masks(rec["polygons"], image["size"], grid)["text"]
                        weight = weight + TEXT_WEIGHT * torch.as_tensor(mask, dtype=torch.float32, device=qwen.device)
                    err = (student.float() - teacher.float()).pow(2).mean(-1)
                    parts["mse"] = (weight * err).sum() / weight.sum()
                if cfg["kd"] and rec["teacher_tokens"]:
                    tokens = rec["teacher_tokens"][:args.max_answer_tokens]
                    with torch.no_grad():
                        teacher_logits, _ = answer_logits(qwen, bc, teacher, tokens)
                    student_logits, _ = answer_logits(qwen, bs, student, tokens)
                    parts["kd"] = kd_loss(teacher_logits, student_logits)
                if cfg["vqa"]:
                    tokens = tokenizer.encode(rec["majority"], add_special_tokens=False)[:args.max_answer_tokens] + [eos]
                    logits, target = answer_logits(qwen, bs, student, tokens)
                    parts["vqa"] = F.cross_entropy(logits, target)
                if cfg["ocr"] and rec["word"] is not None:
                    bo = qwen.prepare(student_image, ocr_question(rec["word"], image["size"], bs["image_grid_thw"][0].tolist()))
                    if bo["image_grid_thw"][0].tolist() != bs["image_grid_thw"][0].tolist():
                        raise RuntimeError("OCR prompt changed the image grid")
                    tokens = tokenizer.encode(rec["word"]["text"].strip(), add_special_tokens=False)[:args.max_answer_tokens] + [eos]
                    logits, target = answer_logits(qwen, bo, student, tokens)
                    parts["ocr"] = F.cross_entropy(logits, target)
                if parts:
                    loss = sum(weights[k] * v for k, v in parts.items())
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"{arm}: nonfinite loss at image {seen}")
                    (loss / args.accumulate).backward()
                window.append({"clean": use_clean, **{k: float(v.detach()) for k, v in parts.items()}})
                if seen % args.accumulate == 0 or seen == len(images):
                    norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
                    if step == 0 and norm == 0.0:
                        raise RuntimeError(f"{arm}: vision LoRA received no gradient")
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    entry = {"step": step, "images": seen, "lr": scheduler.get_last_lr()[0], "grad_norm": norm}
                    for key in ("mse", "kd", "vqa", "ocr"):
                        values = [w[key] for w in window if key in w and not w["clean"]]
                        if values:
                            entry[f"{key}_lr4"] = float(np.mean(values))
                    history.append(entry)
                    window = []
                    if step % checkpoint_every == 0 and seen < len(images):
                        save_progress(latest, fallback, vr, optimizer, scheduler, binding,
                                      seen, step, history, prior_seconds + time.time() - started)
                    if step % 25 == 0 or seen == len(images):
                        rate = (prior_seconds + time.time() - started) / seen
                        print(f"{arm}", json.dumps(entry), f"{rate:.2f} s/image, eta {rate * (len(images) - seen) / 3600:.2f} h",
                              flush=True)
        visual.eval()
        elapsed = prior_seconds + time.time() - started
        try:
            save(out / "final.pt", {"lora": vr.state_dict(), "rank": RANK, "alpha": ALPHA, "merger": True, "arm": arm,
                                    "config": cfg, "weights": weights, "history": history,
                                    "resume_binding": binding,
                                    "train_ids_hash": data["settings"]["train_ids_hash"], "seconds": elapsed})
        except OSError:
            save_progress(fallback, fallback, vr, optimizer, scheduler, binding,
                          len(images), step, history, elapsed)
            raise
        # Final checkpoint supersedes this arm's restart state; retain one completed file.
        latest.unlink(missing_ok=True)
        fallback.unlink(missing_ok=True)
        print(f"=== train {arm}: done in {elapsed / 3600:.2f} h", flush=True)


# ----------------------------------------------------------------------------------------- eval
@torch.inference_mode()
def evaluate(args):
    from r2.evaluate import load_checkpoint

    S = setup()
    root = S["paths"]["textvqa"]
    manifest = S["manifests"]["val_inner"]
    images = manifest["images"][:args.limit_images] if args.limit_images else manifest["images"]
    words = load_split_words("val_inner")
    qwen = Qwen(S["model_config"], S["paths"]["hf_hub"])
    vr = VisionLoRA(qwen.model.model.visual, RANK, ALPHA)
    a2, _ = load_checkpoint(qwen, S["s1_config"], "A2")
    swinir = None
    sources = {(ARMS.get(a) or EVAL_ONLY[a])["source"] for a in args.arms}
    if "sr" in sources:
        from r2.sr import load_swinir
        swinir = load_swinir(qwen.device)
    scorer = evaluator()
    checked = False
    for arm in args.arms:
        out = args.run / "eval" / arm
        if (out / "COMPLETE").exists():
            print(f"=== eval {arm}: already done", flush=True)
            continue
        shards = out / "shards"
        shards.mkdir(parents=True, exist_ok=True)
        source = (ARMS.get(arm) or EVAL_ONLY[arm])["source"]
        if arm in ARMS:
            path = args.run / "train" / arm / "final.pt"
        elif arm == "vr10k":
            path = VR10K
        else:
            path = None
        if path is not None:
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["rank"] != RANK or state["alpha"] != ALPHA or not state["merger"]:
                raise ValueError(f"{arm}: checkpoint has a different LoRA shape")
            vr.load_state_dict(state["lora"])
            write_json(out / "checkpoint.json", {"path": str(path), "sha256": sha256(path)})
        vr.set_enabled(True)
        adapted = path is not None
        started, done = time.time(), 0
        for index, image in enumerate(images, 1):
            shard = shards / f"{image['image_id']}.json"
            if shard.exists():
                continue
            clean, lr4 = paired_images(root, image)
            src = lr4
            if source == "sr":
                from r2.sr import restore
                src = restore(swinir, clean)[1]
            q0 = image["questions"][0]["question"]
            bc, bs = qwen.prepare(clean, q0), qwen.prepare(src, q0)
            assert_aligned(bc, bs)
            grid = image_grid(bs["image_grid_thw"][0].tolist())
            # Frozen features are always computed with the adapters switched off, whatever was loaded before.
            with vr.disabled():
                f_clean_frozen = encode(qwen, bc)
                f_src_frozen = encode(qwen, bs)
                if not checked:
                    qwen.compare(bs, bs, f_src_frozen)
                    checked = True
            if adapted:
                f_src, f_clean = encode(qwen, bs), encode(qwen, bc)
            else:
                f_src, f_clean = f_src_frozen, f_clean_frozen
            masks = region_masks(words.get(image["image_id"], []), image["size"], grid)
            regions = {"lr4": region_errors(f_src, f_clean_frozen, masks),
                       "clean_drift": region_errors(f_clean, f_clean_frozen, masks)}
            rows = []
            for question in image["questions"]:
                refs = scorer._compute_answer_scores(question["answers"])
                pc, ps = qwen.prepare(clean, question["question"]), qwen.prepare(src, question["question"])
                for reader, condition, prompt, feature in (("A0", "CLEAN", pc, f_clean), ("A0", "LR4", ps, f_src),
                                                          ("A2", "LR4", ps, f_src)):
                    with a2.attached() if reader == "A2" else nullcontext():
                        answer = qwen.generate(prompt, feature)
                    normalized = scorer.answer_processor(answer["answer"])
                    rows.append({"question_id": question["question_id"], "image_id": image["image_id"], "reader": reader,
                                 "condition": condition, "answer": answer["answer"], "score": refs.get(normalized, 0.0)})
            write_json(shard, {"image_id": image["image_id"], "regions": regions, "rows": rows})
            done += 1
            if done % 100 == 0 or index == len(images):
                rate = (time.time() - started) / done
                print(f"eval {arm}: {index}/{len(images)} images, {rate:.2f} s/image, eta {rate * (len(images) - index) / 3600:.2f} h",
                      flush=True)
        atomic_write(out / "COMPLETE", b"ok\n")
        print(f"=== eval {arm}: done in {(time.time() - started) / 3600:.2f} h", flush=True)


# ----------------------------------------------------------------------------------------- summary
def load_arm(path):
    scores, images, regions = {}, {}, {}
    for shard_path in sorted((path / "shards").glob("*.json")):
        shard = read_json(shard_path)
        for row in shard["rows"]:
            scores.setdefault((row["reader"], row["condition"]), {})[row["question_id"]] = 100.0 * row["score"]
            images[row["question_id"]] = row["image_id"]
        for kind, by_region in shard["regions"].items():
            for region, s in by_region.items():
                slot = regions.setdefault(kind, {}).setdefault(region, {"tokens": 0, "err": 0.0, "cos": 0.0})
                for key in slot:
                    slot[key] += s[key]
    return scores, images, regions


def paired(a, b, images, qids=None, repeats=2000):
    keys = sorted(set(a) & set(b) if qids is None else set(a) & set(b) & set(qids))
    if not keys:
        return None
    delta = np.array([b[k] - a[k] for k in keys])
    mean, low, high = cluster_bootstrap(delta, [images[k] for k in keys], repeats)
    return {"n": len(keys), "delta": mean, "low": low, "high": high}


def summary(args):
    arms = [a for a in [*EVAL_ONLY, *ARMS] if (args.run / "eval" / a / "shards").is_dir()]
    data = {a: load_arm(args.run / "eval" / a) for a in arms}
    if "frozen" not in data:
        raise SystemExit("frozen baseline is missing")
    grounding = load_grounding("val_inner")
    groups = {}
    for qid, g in grounding.items():
        if g["status"] == "grounded":
            label = g["bin"]
            groups.setdefault("h<16" if label in BIN_LABELS[:3] else label, []).append(qid)
        elif g["status"] == "not_in_ocr":
            groups.setdefault("not_in_ocr", []).append(qid)
    base_scores, images, base_regions = data["frozen"]
    result = {"arms": {}}
    lines = [f"# Loss pilot on val_inner ({len(images)} questions)", "",
             "Differences are percentage points against the frozen encoder (reference `frozen`, or `sr_frozen` for SR "
             "inputs), paired 95% image-cluster bootstrap. Interaction = LR4 gain minus CLEAN gain (reader A0).", "",
             "| arm | A0 CLEAN | A0 LR4 | A2 LR4 | LR4 gain (A0) | CLEAN change (A0) | interaction | LR4 gain (A2) | "
             "text-token MSE cut | CLEAN drift (text) | train h |",
             "|---|---:|---:|---:|---|---|---|---|---:|---:|---:|"]
    for arm in arms:
        scores, _, regions = data[arm]
        ref = "sr_frozen" if (ARMS.get(arm) or EVAL_ONLY[arm])["source"] == "sr" and "sr_frozen" in data and arm != "sr_frozen" else "frozen"
        rs = data[ref][0]
        acc = {f"{r} {c}": float(np.mean(list(v.values()))) for (r, c), v in scores.items()}
        gain = paired(rs[("A0", "LR4")], scores[("A0", "LR4")], images)
        clean = paired(base_scores[("A0", "CLEAN")], scores[("A0", "CLEAN")], images)
        keys = sorted(images)
        inter = np.array([(scores[("A0", "LR4")][k] - rs[("A0", "LR4")][k])
                          - (scores[("A0", "CLEAN")][k] - base_scores[("A0", "CLEAN")][k]) for k in keys])
        im, il, ih = cluster_bootstrap(inter, [images[k] for k in keys])
        gain_a2 = paired(rs[("A2", "LR4")], scores[("A2", "LR4")], images)
        text_raw = base_regions["lr4"]["text"]["err"]
        text_cut = 100 * (1 - regions["lr4"]["text"]["err"] / text_raw) if text_raw else float("nan")
        drift = regions["clean_drift"]["text"]["err"] / max(regions["clean_drift"]["text"]["tokens"], 1)
        train_path = args.run / "train" / arm / "final.pt"
        hours = torch.load(train_path, map_location="cpu", weights_only=True)["seconds"] / 3600 if train_path.exists() else None
        by_group = {name: paired(rs[("A0", "LR4")], scores[("A0", "LR4")], images, qids) for name, qids in groups.items()}
        result["arms"][arm] = {"reference": ref, "accuracy": acc, "lr4_gain_a0": gain, "clean_change_a0": clean,
                               "interaction": {"delta": im, "low": il, "high": ih}, "lr4_gain_a2": gain_a2,
                               "text_mse_cut_pct": text_cut, "clean_drift_text_mse": drift, "train_hours": hours,
                               "by_group_a0_lr4": by_group}

        def f(v):
            return f"{v['delta']:+.2f} [{v['low']:+.2f}; {v['high']:+.2f}]" if v else ""

        lines.append(f"| {arm} | {acc.get('A0 CLEAN', float('nan')):.2f} | {acc.get('A0 LR4', float('nan')):.2f} | "
                     f"{acc.get('A2 LR4', float('nan')):.2f} | {f(gain) if arm != ref else 'ref'} | "
                     f"{f(clean) if arm != 'frozen' else 'ref'} | "
                     f"{f({'delta': im, 'low': il, 'high': ih}) if arm != ref else ''} | {f(gain_a2) if arm != ref else ''} | "
                     f"{text_cut:.1f} | {drift:.3f} | {'' if hours is None else f'{hours:.2f}'} |")
    lines += ["", "## A0 LR4 gain by answer-text height", "",
              "| arm | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
    for arm, entry in result["arms"].items():
        if arm in ("frozen", "sr_frozen"):
            continue
        cells = [entry["by_group_a0_lr4"][g] for g in groups]
        lines.append(f"| {arm} | " + " | ".join(f"{c['delta']:+.2f} [{c['low']:+.2f}; {c['high']:+.2f}]" if c else ""
                                              for c in cells) + " |")
    lines += ["", "## Pairwise against mse_text (A0 LR4)", "", "| arm | delta [95% CI] |", "|---|---|"]
    if "mse_text" in data:
        ref_scores = data["mse_text"][0][("A0", "LR4")]
        for arm in arms:
            if arm in ("mse_text", "frozen", "sr_frozen"):
                continue
            v = paired(ref_scores, data[arm][0][("A0", "LR4")], images)
            lines.append(f"| {arm} | {v['delta']:+.2f} [{v['low']:+.2f}; {v['high']:+.2f}] |")
    text = "\n".join(lines) + "\n"
    write_json(args.run / "summary.json", json.loads(json.dumps(result, default=float).replace("NaN", "null")))
    (args.run / "summary.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "eval", "summary"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--images", type=int, default=2500)
    parser.add_argument("--limit-images", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--accumulate", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--clean-fraction", type=float, default=0.25)
    parser.add_argument("--max-answer-tokens", type=int, default=24)
    parser.add_argument("--w-mse", type=float, default=1.0)
    parser.add_argument("--w-kd", type=float, default=1.0)
    parser.add_argument("--w-vqa", type=float, default=1.0)
    parser.add_argument("--w-ocr", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.stage != "summary" and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run GPU stages inside a Slurm allocation")
    args.run.mkdir(parents=True, exist_ok=True)
    try:
        {"prepare": prepare, "train": train, "eval": evaluate, "summary": summary}[args.stage](args)
    except BaseException:
        report_failure(args)
        raise


if __name__ == "__main__":
    main()
