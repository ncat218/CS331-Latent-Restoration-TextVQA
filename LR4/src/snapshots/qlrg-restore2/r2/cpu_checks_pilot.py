"""Login-node checks for r2.loss_pilot. No GPU and no Qwen weights."""

import json
import py_compile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn


def main():
    here = Path(__file__).resolve().parent
    py_compile.compile(str(here / "loss_pilot.py"), doraise=True)
    from qlrg.s1_model import text_training  # noqa: F401  (import path used by the pilot)
    from r2.common import fraction, setup
    from r2.loss_pilot import ARMS, EVAL_ONLY, kd_loss, ocr_question, readable, reset_lora, short_side
    from r2.vit_lora import VisionLoRA

    assert abs(short_side([[0, 0], [40, 0], [40, 10], [0, 10]]) - 10) < 1e-6
    rotated = [[0, 0], [30, 30], [23, 37], [-7, 7]]
    assert abs(short_side(rotated) - np.hypot(7, 7)) < 1e-6
    t = torch.randn(3, 11)
    assert kd_loss(t, t).abs() < 1e-6 and kd_loss(t, torch.randn(3, 11)) > 0
    word = {"text": "OPEN", "polygon": [[100, 50], [300, 50], [300, 90], [100, 90]]}
    assert readable(word, [1000, 800]) and not readable({**word, "text": "."}, [1000, 800])
    q = ocr_question(word, [1000, 800], [1, 40, 50])
    # Processed image is 50 x 40 patches of 14 px = 700 x 560, so both axes scale by 0.7.
    assert q == "What is the text inside the box (70, 35), (210, 63)?", q

    class Visual(nn.Module):
        def __init__(self):
            super().__init__()
            block = nn.Module()
            block.attn, block.mlp = nn.Module(), nn.Module()
            block.attn.qkv, block.attn.proj = nn.Linear(8, 24), nn.Linear(8, 8)
            block.mlp.gate_proj, block.mlp.up_proj, block.mlp.down_proj = nn.Linear(8, 12), nn.Linear(8, 12), nn.Linear(12, 8)
            self.blocks = nn.ModuleList([block])
            self.merger = nn.Module()
            self.merger.mlp = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 16))

    vr = VisionLoRA(Visual().requires_grad_(False), 2, 4)
    reset_lora(vr, 42)
    first = {k: v.clone() for k, v in vr.state_dict().items()}
    with torch.no_grad():
        for layer in vr.layers.values():
            layer.up.weight.normal_()
    reset_lora(vr, 42)
    again = vr.state_dict()
    assert all(torch.equal(first[k], again[k]) for k in first), "reset must be deterministic"
    assert all(v.abs().sum() == 0 for k, v in again.items() if k.endswith(".up"))

    S = setup()
    train = S["manifests"]["train_inner"]["images"]
    order = np.random.default_rng(42).permutation(len(train))[:200]
    images = [train[int(i)] for i in order]
    with open(S["paths"]["textocr"], encoding="utf-8") as handle:
        ocr = json.load(handle)
    with_word = 0
    examples = []
    for image in images:
        iid = image["image_id"]
        question = image["questions"][int(fraction(f"q:42:{iid}") * len(image["questions"]))]
        majority = Counter(a.strip() for a in question["answers"] if a.strip()).most_common(1)[0][0]
        words = []
        meta = ocr["imgs"].get(iid)
        if meta is not None and [meta["width"], meta["height"]] == image["size"]:
            for annotation_id in ocr["imgToAnns"].get(iid, []):
                row = ocr["anns"][str(annotation_id)]
                p = row["points"]
                if len(p) >= 6 and len(p) % 2 == 0:
                    words.append({"polygon": [[p[i], p[i + 1]] for i in range(0, len(p), 2)], "text": row["utf8_string"]})
        candidates = [w for w in words if readable(w, image["size"])]
        if candidates:
            with_word += 1
            if len(examples) < 4:
                examples.append((question["question"], majority, candidates[0]["text"]))
    print(f"arms: {len(ARMS)} trained + {len(EVAL_ONLY)} eval-only")
    print(f"readable OCR word available for {with_word}/{len(images)} training images")
    for example in examples:
        print("  example:", example)
    print("PILOT CPU CHECKS PASSED")


if __name__ == "__main__":
    main()
