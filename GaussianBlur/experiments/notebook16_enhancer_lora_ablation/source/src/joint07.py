"""Notebook 07: matched OCR-only and joint OCR/VQA continuation helpers.

Uses the existing frozen-Qwen forward and EnhancedROIHook. No model architecture changes.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import train_llm as TL
from . import qwen_wrap as Q
from .metrics import normalize_answer


def choose_answer(answers: list[str]) -> str:
    """Most frequent official-normalized group, then lexical representative."""
    groups: dict[str, list[str]] = {}
    for answer in answers:
        key = normalize_answer(answer)
        if key:
            groups.setdefault(key, []).append(answer)
    if not groups:
        raise ValueError("No nonempty TextVQA answer")
    key = min(groups, key=lambda k: (-len(groups[k]), k))
    return min(groups[key], key=lambda a: (len(a), a.casefold(), a))


def task_weights(arm: str, psu_enabled: bool) -> dict[str, float]:
    if arm == "ocr_only":
        return {"ocr": 1.0 / 8, "vqa": 0.0, "psu": 0.01 / 8 if psu_enabled else 0.0}
    if arm == "joint":
        return {"ocr": 0.5 / 4, "vqa": 0.5 / 4, "psu": 0.01 / 8 if psu_enabled else 0.0}
    raise ValueError(arm)


@dataclass
class VQATrainSample:
    question_id: int
    image_id: str
    question: str
    answers: list[str]
    target: str
    image_path: str
    roi_bbox_expanded: tuple[float, float, float, float]
    blur_radius: float
    roi_fallback: str | None = None


def render_vqa(sample: VQATrainSample):
    """Match eval_runner.config_inputs: blur global before cropping ROI."""
    from .blur import blur_image

    with Image.open(sample.image_path) as im:
        clean = im.convert("RGB")
    blurred = blur_image(clean, sample.blur_radius)
    if sample.roi_fallback == "full_image":
        return blurred, blurred.copy(), clean.copy()
    box = tuple(map(int, (math.floor(sample.roi_bbox_expanded[0]), math.floor(sample.roi_bbox_expanded[1]),
                          math.ceil(sample.roi_bbox_expanded[2]), math.ceil(sample.roi_bbox_expanded[3]))))
    assert 0 <= box[0] < box[2] <= clean.width and 0 <= box[1] < box[3] <= clean.height
    return blurred, blurred.crop(box), clean.crop(box)


def vqa_micro_loss(model, processor, enhancer, psu, sample: VQATrainSample, cfg, device, debug=False):
    global_blur, roi_blur, roi_clean = render_vqa(sample)
    roi_blur = Q.fit_roi_crop(roi_blur)
    messages = Q.build_messages(global_blur, sample.question, roi_blur, cfg.prompt_template)
    instruction = messages[0]["content"][-1]["text"]
    inputs, n_prompt = TL.build_inputs(processor, [global_blur, roi_blur], instruction, sample.target, device)
    rows, target_ids = TL.target_rows(inputs, n_prompt)
    assert target_ids.numel() > 0
    with TL.lm_train_mode(model, cfg.llm_reader.grad_checkpointing):
        logits, hook = TL.forward_with_enhanced_roi(model, enhancer, inputs, rows, roi_index=1,
                                                    keep_debug=debug)
    assert hook.last is not None
    ce = F.cross_entropy(logits.float(), target_ids, reduction="mean")
    sr = None
    if psu is not None:
        mh, mw = hook.last["hw"]
        scale = cfg.psu.scale
        target_img = np.asarray(roi_clean.resize((scale * mw, scale * mh), Image.BICUBIC), dtype=np.uint8)
        target_img = torch.from_numpy(target_img.copy()).to(device).permute(2, 0, 1).float() / 255.0
        sr = F.l1_loss(psu(hook.last["enh"], hook.last["hw"]), target_img)
    result = {"ce": ce, "sr": sr, "n_target_tokens": int(target_ids.numel()),
              "n_image_tokens": int(sum(Q.n_tokens_from_grid(inputs["image_grid_thw"]))) }
    if debug:
        before, after = hook.last["merged_before"], hook.last["merged_after"]
        lo, hi = hook.last["roi_slice"]
        result["global_unchanged"] = bool(torch.equal(before[:lo], after[:lo]))
        result["roi_changed"] = bool(not torch.equal(before[lo:hi], after[lo:hi]))
        result["roi_tokens"] = int(hi - lo)
        result["hook_calls"] = hook.calls
    return result


def accumulated_loss(ocr_losses, vqa_losses, psu_losses, arm: str, psu_enabled: bool):
    """One optimizer update. Each task first averages per-sample token-mean CE."""
    if len(ocr_losses) != (8 if arm == "ocr_only" else 4):
        raise ValueError("Wrong OCR microbatch count")
    if len(vqa_losses) != (0 if arm == "ocr_only" else 4):
        raise ValueError("Wrong VQA microbatch count")
    if psu_enabled and len(psu_losses) != 8:
        raise ValueError("PSU must cover all eight ROI samples")
    if not psu_enabled and psu_losses:
        raise ValueError("Unexpected PSU loss")
    total = torch.stack(ocr_losses).mean() * (1 if arm == "ocr_only" else 0.5)
    if vqa_losses:
        total = total + 0.5 * torch.stack(vqa_losses).mean()
    if psu_losses:
        total = total + 0.01 * torch.stack(psu_losses).mean()
    return total
