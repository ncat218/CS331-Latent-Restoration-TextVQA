"""CPU checks on the login node before submitting the GPU job. No model weights of Qwen are loaded."""

import py_compile
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

HERE = Path(__file__).resolve().parent


def check_compile():
    for path in sorted(HERE.glob("*.py")):
        py_compile.compile(str(path), doraise=True)
    print("compile ok:", ", ".join(p.name for p in sorted(HERE.glob("*.py"))))


def check_lora():
    from r2.vit_lora import LoRALinear, VisionLoRA

    torch.manual_seed(0)
    base = nn.Linear(16, 24).to(torch.bfloat16).requires_grad_(False)
    layer = LoRALinear(base, rank=4, alpha=8)
    x = torch.randn(5, 16, dtype=torch.bfloat16)
    assert torch.equal(layer(x), base(x)), "zero-initialized LoRA must be an exact identity"
    layer(x).float().sum().backward()
    assert layer.up.weight.grad is not None and layer.up.weight.grad.abs().sum() > 0, "no gradient to LoRA up"
    with torch.no_grad():
        layer.up.weight.normal_()
    assert not torch.equal(layer(x), base(x))
    layer.enabled = False
    assert torch.equal(layer(x), base(x)), "disabled LoRA must return the base output"

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv, self.proj = nn.Linear(8, 24), nn.Linear(8, 8)

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj, self.up_proj, self.down_proj = nn.Linear(8, 12), nn.Linear(8, 12), nn.Linear(12, 8)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn, self.mlp = Attn(), MLP()

    class Merger(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 16))

    class Visual(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([Block(), Block()])
            self.merger = Merger()

    visual = Visual().requires_grad_(False)
    vr = VisionLoRA(visual, rank=2, alpha=4)
    assert len(vr.layers) == 2 * 5 + 2, len(vr.layers)
    assert isinstance(visual.merger.mlp[0], LoRALinear) and isinstance(visual.merger.mlp[1], nn.GELU)
    state = vr.state_dict()
    other = VisionLoRA(Visual().requires_grad_(False), rank=2, alpha=4)
    other.load_state_dict(state)
    with vr.disabled():
        assert all(not layer.enabled for layer in vr.layers.values())
    assert all(layer.enabled for layer in vr.layers.values())
    print(f"lora ok: {len(vr.layers)} sites, {vr.count()} parameters in the toy tower")


def check_swinir():
    from r2.sr import WEIGHTS, load_swinir, low_resolution, super_resolve, weights_sha256

    assert WEIGHTS.is_file(), f"missing {WEIGHTS}"
    model = load_swinir(torch.device("cpu"))
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 255, size=(30, 40, 3), dtype=np.uint8))
    out = super_resolve(model, image)
    assert out.size == (160, 120), out.size
    tiled = super_resolve(model, image, tile=16, overlap=4)
    assert tiled.size == (160, 120), tiled.size
    diff = np.abs(np.asarray(out, dtype=float) - np.asarray(tiled, dtype=float)).mean()
    assert diff < 20, f"tiled output differs too much: {diff}"
    clean = Image.fromarray(rng.integers(0, 255, size=(83, 101, 3), dtype=np.uint8))
    assert low_resolution(clean).size == (25, 20)
    print(f"swinir ok: weights {weights_sha256()[:16]}..., mean tile difference {diff:.2f}")


def check_data():
    from qlrg.experiment import paired_images
    from r2.common import load_grounding, load_split_words, region_masks, setup
    from r2.sr import BICUBIC, low_resolution

    S = setup()
    sizes = {k: (len(m["images"]), sum(len(i["questions"]) for i in m["images"])) for k, m in S["manifests"].items()}
    print("manifests:", sizes)
    image = S["manifests"]["val_inner"]["images"][0]
    clean, lr4 = paired_images(S["paths"]["textvqa"], image)
    assert low_resolution(clean).resize(clean.size, BICUBIC).tobytes() == lr4.tobytes(), "LR protocol mismatch"
    words = load_split_words("val_inner")
    grid = (max(1, image["size"][1] // 28), max(1, image["size"][0] // 28))
    masks = region_masks(words.get(image["image_id"], []), image["size"], grid)
    print("data ok:", image["image_id"], image["size"], {k: int(v.sum()) for k, v in masks.items()},
          "grounding rows:", len(load_grounding("val_inner")))


def check_textocr():
    from r2.common import load_textocr_words, setup

    S = setup()
    images = S["manifests"]["train_inner"]["images"][:200]
    words, mismatched = load_textocr_words(S["paths"]["textocr"], images)
    with_words = sum(1 for im in images if words[im["image_id"]])
    print(f"textocr ok: {with_words}/{len(images)} train_inner images with words, size mismatches {mismatched}")


if __name__ == "__main__":
    checks = sys.argv[1:] or ["compile", "lora", "swinir", "data", "textocr"]
    for name in checks:
        globals()[f"check_{name}"]()
    print("CPU CHECKS PASSED")
