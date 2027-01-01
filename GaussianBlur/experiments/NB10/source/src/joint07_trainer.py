"""Resumable matched-budget continuation for Notebook 07."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

import torch

from . import checkpoint as CK
from . import train_llm as TL
from . import joint07 as J
from .enhancer import Enhancer


def state_hash(module):
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def make_optimizer(enhancer, psu, cfg, total):
    groups = [{"params": list(enhancer.parameters()), "lr": 1e-4}]
    if psu is not None:
        groups.append({"params": list(psu.parameters()), "lr": 5e-5})
    opt = torch.optim.AdamW(groups, lr=1e-4, weight_decay=cfg.llm_reader.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, TL.lr_lambda(min(cfg.llm_reader.warmup_steps, total // 3), total))
    return opt, sched


def train_arm(arm, model, processor, cfg, reference, ocr_dataset, ocr_indices,
              vqa_samples, work, run_hash, total=300, seconds_available=None,
              expected_reference_hash=None, reference_path=None, expected_reference_sha=None):
    assert arm in ("ocr_only", "joint")
    assert len(ocr_indices) >= total * 8 and len(vqa_samples) >= total * 4
    device = "cuda:0"
    if "psu" not in reference["modules"]:
        torch.manual_seed(cfg.seed)
        enhancer = Enhancer(cfg).to(device)
        psu = None
    else:
        enhancer, psu = TL.build_trainables(cfg, device)
    enhancer.load_state_dict(reference["modules"]["enhancer"], strict=True)
    if psu is not None:
        assert "psu" in reference["modules"]
        psu.load_state_dict(reference["modules"]["psu"], strict=True)
    ref_hash = state_hash(enhancer)
    if expected_reference_hash is not None:
        assert ref_hash == expected_reference_hash, f"{arm}: loaded Enhancer hash differs from reference"
    if expected_reference_sha is not None:
        assert reference_path is not None
        file_sha = hashlib.sha256(Path(reference_path).read_bytes()).hexdigest()
        assert file_sha == expected_reference_sha, f"{arm}: reference checkpoint file SHA-256 changed"
    opt, sched = make_optimizer(enhancer, psu, cfg, total)
    if psu is None:
        assert len(opt.param_groups) == 1, f"{arm}: unexpected PSU optimizer group"
        assert all("psu" not in name.lower() for name, _ in enhancer.named_parameters())
    scaler = TL.make_scaler(cfg, device)
    ckpt_dir = Path(work, "checkpoints", arm)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last = ckpt_dir / "last.pt"
    log = Path(work, f"branch_{'a' if arm == 'ocr_only' else 'b'}_training_logs.jsonl")
    step = 0
    if last.exists():
        saved = CK.load_ckpt(str(last), run_hash)
        assert saved["arm"] == arm and saved["reference_hash"] == ref_hash
        if psu is None:
            assert "psu" not in saved["modules"], f"{arm}: PSU weights in no-PSU resume checkpoint"
            assert len(saved["optimizers"]["main"]["param_groups"]) == 1
        enhancer.load_state_dict(saved["modules"]["enhancer"], strict=True)
        if psu is not None:
            psu.load_state_dict(saved["modules"]["psu"], strict=True)
        opt.load_state_dict(saved["optimizers"]["main"])
        sched.load_state_dict(saved["scheduler"])
        if saved.get("scaler") is not None:
            scaler.load_state_dict(saved["scaler"])
        CK.restore_rng(saved["rng"])
        step = int(saved["step"])
    rows = [json.loads(x) for x in log.read_text(encoding="utf8").splitlines()] if log.exists() else []
    assert [int(x["step"]) for x in rows[:step]] == list(range(1, step + 1)), f"Log/checkpoint mismatch: {arm}"
    if len(rows) > step:
        # A prior session may have logged updates after its last saved checkpoint.
        # Those updates are replayed from the saved optimizer/data state.
        with log.open("w", encoding="utf8") as f:
            for row in rows[:step]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def save():
        state = {"step": step, "best_holdout_metric": float("inf"), "config_hash": run_hash,
                 "rng": CK.capture_rng(), "modules": {"enhancer": enhancer.state_dict()},
                 "optimizers": {"main": opt.state_dict()}, "scheduler": sched.state_dict(),
                 "scaler": scaler.state_dict(), "arm": arm, "reference_hash": ref_hash,
                 "requested_updates": total}
        if psu is not None:
            state["modules"]["psu"] = psu.state_dict()
        CK.save_ckpt(state, str(last))

    if step == 0:
        save()
        CK.save_ckpt(CK.load_ckpt(str(last), run_hash), str(ckpt_dir / "step_000.pt"))
    if step == total:
        return {"arm": arm, "step": step, "complete": True, "reference_hash": ref_hash}
    started = time.monotonic()
    for ix in range(step, total):
        if seconds_available is not None and time.monotonic() - started > seconds_available - 900:
            save()
            return {"arm": arm, "step": step, "complete": False, "reason": "session guard"}
        enhancer.train()
        if psu is not None:
            psu.train()
        opt.zero_grad(set_to_none=True)
        weights = J.task_weights(arm, psu is not None)
        if psu is None:
            assert weights["psu"] == 0.0
        ocr_count = 8 if arm == "ocr_only" else 4
        ocr_ce = vqa_ce = sr_sum = 0.0
        ocr_tokens = vqa_tokens = visual_tokens = 0
        t0 = time.monotonic()
        for j in range(ocr_count):
            sample = ocr_dataset[ocr_indices[ix * 8 + j]]
            TL.attach_target(sample, TL.make_counter(processor), cfg)
            loss = TL.micro_loss(model, processor, enhancer, psu, sample, cfg, device)
            assert torch.isfinite(loss["ce"])
            part = weights["ocr"] * loss["ce"]
            if psu is not None:
                assert loss["sr"] is not None and torch.isfinite(loss["sr"])
                part = part + weights["psu"] * loss["sr"]
                sr_sum += float(loss["sr"].detach())
            scaler.scale(part).backward()
            ocr_ce += float(loss["ce"].detach())
            ocr_tokens += int(loss["n_tgt"])
        if arm == "joint":
            for j in range(4):
                sample = vqa_samples[ix * 4 + j]
                loss = J.vqa_micro_loss(model, processor, enhancer, psu, sample, cfg, device)
                assert torch.isfinite(loss["ce"])
                part = weights["vqa"] * loss["ce"]
                if psu is not None:
                    assert loss["sr"] is not None and torch.isfinite(loss["sr"])
                    part = part + weights["psu"] * loss["sr"]
                    sr_sum += float(loss["sr"].detach())
                scaler.scale(part).backward()
                vqa_ce += float(loss["ce"].detach())
                vqa_tokens += int(loss["n_target_tokens"])
                visual_tokens += int(loss["n_image_tokens"])
        scaler.unscale_(opt)
        params = [p for group in opt.param_groups for p in group["params"]]
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.llm_reader.grad_clip))
        assert math.isfinite(grad_norm), f"Nonfinite gradient at {arm} step {ix+1}"
        old_scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        assert scaler.get_scale() >= old_scale, f"Skipped update at {arm} step {ix+1}"
        sched.step()
        step = ix + 1
        row = {"arm": arm, "step": step, "ocr_ce": ocr_ce / ocr_count,
               "vqa_ce": vqa_ce / 4 if arm == "joint" else None,
               "psu_l1": sr_sum / 8 if psu is not None else None,
               "weighted_ocr": ocr_ce * weights["ocr"],
               "weighted_vqa": vqa_ce * weights["vqa"],
               "weighted_psu": sr_sum * weights["psu"],
               "total_loss": ocr_ce * weights["ocr"] + vqa_ce * weights["vqa"] + sr_sum * weights["psu"],
               "ocr_target_tokens": ocr_tokens, "vqa_target_tokens": vqa_tokens,
               "vqa_visual_tokens": visual_tokens, "grad_norm": grad_norm,
               "lr": opt.param_groups[0]["lr"], "step_seconds": time.monotonic() - t0,
               "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
               "skipped": 0, "nonfinite": False}
        if psu is None:
            assert row["psu_l1"] is None and row["weighted_psu"] == 0.0
        with log.open("a", encoding="utf8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
        if step % 100 == 0 or step == total:
            save()
            CK.save_ckpt(CK.load_ckpt(str(last), run_hash), str(ckpt_dir / f"step_{step:03d}.pt"))
        if step % 10 == 0:
            print(arm, step, '/', total, 'OCR', round(row['ocr_ce'], 3),
                  'VQA', None if row['vqa_ce'] is None else round(row['vqa_ce'], 3), flush=True)
    return {"arm": arm, "step": step, "complete": True, "reference_hash": ref_hash}
