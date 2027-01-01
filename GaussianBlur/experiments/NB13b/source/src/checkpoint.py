"""Checkpoint/resume cho notebook 02. Chỉ lưu module huấn luyện được (Enhancer/head/PSU), KHÔNG lưu Qwen.

Ghi nguyên tử (file tạm rồi ``os.replace``) để session bị ngắt giữa chừng không để lại file hỏng.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from typing import Any, Dict, List, Optional

import numpy as np

REQUIRED_FIELDS = ("step", "best_holdout_metric", "config_hash", "rng", "modules", "optimizers", "scheduler")
ALLOWED_MODULES = ("enhancer", "head", "psu", "head_raw", "head_clean")
LAST, BEST = "last.pt", "best.pt"


class CheckpointError(RuntimeError):
    """Checkpoint thiếu/hỏng trường: thông báo nêu đúng tên trường và file."""


def config_hash(cfg) -> str:
    """Hash của các tham số làm thay đổi mô hình/dữ liệu (không gồm số step, chu kỳ lưu/eval)."""
    d = cfg.to_dict()
    keep = {"seed": d["seed"], "blur_radius": d["blur_radius"], "roi_expand_ratio": d["roi_expand_ratio"],
            "vit_tap_levels": d["vit_tap_levels"], "enhancer": d["enhancer"], "rec_head": d["rec_head"],
            "psu": d["psu"], "loss_weights": d["loss_weights"], "data": d["data"],
            "train": {k: d["train"][k] for k in ("lr", "weight_decay", "warmup_steps", "grad_clip", "effective_bs",
                                                  "use_probes", "precision") if k in d["train"]},
            "use_clean_probe": d["train"].get("use_clean_probe", True)}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]


def capture_rng() -> Dict[str, Any]:
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(rng: Dict[str, Any]) -> None:
    import torch
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])


def validate_state(state: Dict[str, Any], where: str = "<state>") -> None:
    if not isinstance(state, dict):
        raise CheckpointError(f"{where}: không phải dict ({type(state).__name__})")
    for k in REQUIRED_FIELDS:
        if k not in state or state[k] is None:
            raise CheckpointError(f"{where}: thiếu trường bắt buộc '{k}'")
    bad = [m for m in state["modules"] if m not in ALLOWED_MODULES]
    if bad:
        raise CheckpointError(f"{where}: module không được phép trong checkpoint: {bad} (không lưu Qwen)")
    if "enhancer" not in state["modules"]:
        raise CheckpointError(f"{where}: thiếu 'modules.enhancer'")
    for m, sd in state["modules"].items():
        if any(k.startswith(("visual.", "model.", "lm_head")) for k in sd):
            raise CheckpointError(f"{where}: modules.{m} chứa tham số có tên giống Qwen")


def save_ckpt(state: Dict[str, Any], path: str) -> str:
    import torch
    validate_state(state, path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)
    return path


def load_ckpt(path: str, expect_config_hash: Optional[str] = None) -> Dict[str, Any]:
    import torch
    if not os.path.isfile(path):
        raise CheckpointError(f"{path}: không tồn tại")
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:  # noqa: BLE001
        raise CheckpointError(f"{path}: không đọc được file ({type(e).__name__}: {e})") from e
    validate_state(state, path)
    if expect_config_hash is not None and state["config_hash"] != expect_config_hash:
        raise CheckpointError(f"{path}: config_hash {state['config_hash']} != {expect_config_hash} "
                              "(cấu hình đã đổi; xoá checkpoint hoặc dùng đúng cấu hình)")
    return state


def select_best(metric: float, best: Optional[float], lower_is_better: bool = True) -> bool:
    """True nếu ``metric`` (đo trên Holdout_Split, KHÔNG phải TextVQA val) tốt hơn ``best``. NaN không bao giờ tốt hơn."""
    if metric is None or not np.isfinite(metric):
        return False
    if best is None or not np.isfinite(best):
        return True
    return metric < best if lower_is_better else metric > best


def find_resume_ckpt(work_dir: str, input_root: Optional[str] = None, expect_config_hash: Optional[str] = None) -> Optional[str]:
    """Checkpoint ``last.pt`` có step lớn nhất trong ``work_dir`` hoặc dưới ``input_root`` (output phiên trước được
    attach). File hỏng/thiếu trường -> ``CheckpointError`` (không âm thầm bỏ qua)."""
    cands: List[str] = []
    p = os.path.join(work_dir, LAST)
    if os.path.isfile(p):
        cands.append(p)
    if input_root and os.path.isdir(input_root):
        for dp, _dn, fns in os.walk(input_root):
            if LAST in fns and os.path.basename(dp) == os.path.basename(os.path.abspath(work_dir)):
                cands.append(os.path.join(dp, LAST))
    best_p, best_step = None, -1
    for c in cands:
        st = load_ckpt(c, expect_config_hash)
        if int(st["step"]) > best_step:
            best_p, best_step = c, int(st["step"])
    return best_p
