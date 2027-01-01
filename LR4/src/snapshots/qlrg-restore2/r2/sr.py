"""SwinIR-M x4 classical super-resolution as a pixel-restoration arm.

The model was trained on bicubic x4 degradation, which is the first step of the Q-LRG LR4 protocol.
The arm takes the true low-resolution image (W//4 x H//4), restores it x4, and resizes the result to
the CLEAN canvas only when the sizes differ by the floor division (at most 3 px per side).
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "swinir"
WEIGHTS = ASSETS / "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth"
WINDOW = 8
SCALE = 4
BICUBIC = Image.Resampling.BICUBIC


def weights_sha256():
    digest = hashlib.sha256()
    with WEIGHTS.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_swinir(device):
    from r2.swinir_arch import SwinIR

    # Settings of the official classical SR x4 (DF2K, patch 64, window 8, SwinIR-M) test script.
    model = SwinIR(upscale=SCALE, in_chans=3, img_size=64, window_size=WINDOW, img_range=1.0,
                   depths=[6, 6, 6, 6, 6, 6], embed_dim=180, num_heads=[6, 6, 6, 6, 6, 6], mlp_ratio=2,
                   upsampler="pixelshuffle", resi_connection="1conv")
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    state = state.get("params", state)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


def _pad(x):
    _, _, h, w = x.shape
    h_pad = (h // WINDOW + 1) * WINDOW - h
    w_pad = (w // WINDOW + 1) * WINDOW - w
    x = torch.cat([x, torch.flip(x, [2])], 2)[:, :, :h + h_pad, :]
    return torch.cat([x, torch.flip(x, [3])], 3)[:, :, :, :w + w_pad]


def _run(model, x):
    _, _, h, w = x.shape
    return model(_pad(x))[..., :h * SCALE, :w * SCALE]


def _starts(size, tile, stride):
    if size <= tile:
        return [0]
    return sorted(set(list(range(0, size - tile, stride)) + [size - tile]))


@torch.inference_mode()
def super_resolve(model, image, tile=256, overlap=32):
    """Return the x4 output of a PIL RGB image, using overlapping tiles for large inputs."""
    device = next(model.parameters()).device
    x = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0)
    x = x.permute(2, 0, 1)[None].to(device)
    _, _, h, w = x.shape
    if max(h, w) <= tile:
        y = _run(model, x)
    else:
        y = torch.zeros(1, 3, h * SCALE, w * SCALE, device=device)
        count = torch.zeros_like(y)
        stride = tile - overlap
        for top in _starts(h, tile, stride):
            for left in _starts(w, tile, stride):
                out = _run(model, x[:, :, top:top + tile, left:left + tile])
                rows = slice(top * SCALE, top * SCALE + out.shape[2])
                cols = slice(left * SCALE, left * SCALE + out.shape[3])
                y[:, :, rows, cols] += out
                count[:, :, rows, cols] += 1
        y = y / count
    array = y.clamp(0, 1)[0].permute(1, 2, 0).mul(255.0).round().to(torch.uint8).cpu().numpy()
    return Image.fromarray(array)


def low_resolution(clean):
    """The same first resize as qlrg.data.bicubic_control."""
    width, height = clean.size
    return clean.resize((max(1, width // 4), max(1, height // 4)), BICUBIC)


def restore(model, clean):
    """Return (low-resolution input, restored image on the CLEAN canvas)."""
    low = low_resolution(clean)
    restored = super_resolve(model, low)
    if restored.size != clean.size:
        restored = restored.resize(clean.size, BICUBIC)
    return low, restored
