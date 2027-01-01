"""Sequential, resumable Kaggle training for the two PSU ablation arms."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import torch


def state_hash(module):
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def append_jsonl(path, row):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=float) + "\n")
        f.flush()


def resume_path(work, input_root, arm):
    candidates = []
    local = Path(work, "checkpoints", arm, "last.pt")
    if local.is_file():
        candidates.append(local)
    for p in Path(input_root).rglob("last.pt"):
        if p.parent.name == arm and p.parent.parent.name == "checkpoints":
            candidates.append(p)
    return candidates


def train_arm(arm, model, processor, cfg, train_dataset, loader_factory, holdout, count,
              work, input_root, initial_rng, initial_hash, total=800, max_wall_s=4*3600):
    """Uses the original optimizer and train_step; aborts rather than counting skipped updates."""
    from src import checkpoint as ck, train_llm as TL

    assert arm in ("original_psu", "no_psu")
    assert total == 800 and cfg.llm_reader.grad_accum == 8
    device = "cuda:0"
    enhancer, psu_init = TL.build_trainables(cfg, device)
    assert state_hash(enhancer) == initial_hash, "Fresh Enhancer initialization differs"
    psu = psu_init if arm == "original_psu" else None
    del psu_init
    optimizer, scheduler = TL.build_optimizer(cfg, enhancer, psu, total)
    scaler = TL.make_scaler(cfg, device)
    model_ids = {id(p) for p in model.parameters()}
    assert not any(id(p) in model_ids for group in optimizer.param_groups for p in group["params"])
    assert all(not p.requires_grad for p in model.parameters())
    ckpt_dir = Path(work, "checkpoints", arm)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(work, "logs", arm, "train.jsonl")
    eval_path = Path(work, "logs", arm, "holdout.jsonl")
    found = []
    for p in resume_path(work, input_root, arm):
        st = ck.load_ckpt(str(p), TL.llm_config_hash(cfg))
        assert st.get("arm") == arm and st.get("initial_hash") == initial_hash
        found.append((int(st["step"]), p, st))
    if found:
        step, source, state = max(found, key=lambda x: x[0])
        TL.load_llm_state(state, enhancer, psu, optimizer, scheduler, scaler)
        best = float(state["best_holdout_metric"])
        if not math.isfinite(best):
            best = None
        history = state.get("history") or {"train": [], "eval": []}
        for name in ("last.pt", "best.pt"):
            previous = source.parent/name
            target = ckpt_dir/name
            if previous.is_file() and not target.is_file():
                shutil.copy2(previous, target)
    else:
        ck.restore_rng(initial_rng)
        step, best, history = 0, None, {"train": [], "eval": []}

    def save(name):
        state = TL.make_llm_state(cfg, enhancer, psu, optimizer, scheduler, scaler, step, best, history)
        state.update(arm=arm, initial_hash=initial_hash, requested_updates=total)
        ck.save_ckpt(state, str(ckpt_dir/name))

    started = time.monotonic()
    loader = iter(loader_factory(train_dataset, step, total))
    for index in range(step, total):
        if time.monotonic() - started >= max_wall_s - 15*60:
            save("last.pt")
            return {"arm": arm, "step": step, "complete": False, "reason": "session time guard"}
        batch = [sample for _ in range(cfg.llm_reader.grad_accum) for sample in next(loader)]
        keys = [s.key for s in batch]
        t0 = time.monotonic()
        stats = TL.train_step(model, processor, enhancer, psu, optimizer, scheduler, scaler,
                              batch, cfg, device, count)
        if stats["skipped"] or stats["n_nonfinite_loss"] or stats["n_crops"] != 8 or not math.isfinite(stats["grad_norm"]):
            raise RuntimeError(f"{arm}: invalid optimizer update at candidate step {index+1}: {stats}. Resume from last.pt")
        step = index + 1
        row = {"step": step, "arm": arm, "sample_keys": keys, "seconds": time.monotonic()-t0, **stats}
        history["train"].append(row)
        append_jsonl(log_path, row)
        if step % cfg.llm_reader.eval_every == 0:
            ev = TL.eval_reader(model, processor, holdout, cfg, device, count, "main", enhancer)
            metric = float(ev["cer_crop"])
            assert math.isfinite(metric)
            eval_row = {"step": step, "arm": arm, "cer_crop": metric, "cer": ev["cer"],
                        "word_acc": ev["word_acc"], "tf_loss": ev["tf_loss"]}
            history["eval"].append(eval_row)
            append_jsonl(eval_path, eval_row)
            if ck.select_best(metric, best):
                best = metric
                save("best.pt")
        if step % cfg.llm_reader.ckpt_every == 0 or step == total:
            save("last.pt")
        if step in (300, 800):
            save(f"step_{step}.pt")
        if step % 10 == 0:
            print(arm, step, "/", total, "CE", round(stats["ce"], 4), "PSU", round(stats["sr"], 4), flush=True)
    assert step == total
    return {"arm": arm, "step": step, "complete": True, "best_holdout_cer_crop": best}
