"""Đồ giả cho test notebook 02 (CPU, nhỏ): vision tower mini có hoán vị cửa sổ thật, processor giả dùng image processor thật."""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.config import get_config  # noqa: E402
from src.data_textocr import WordBox  # noqa: E402

C_VIS = 8
IMG_TOKEN_ID = 151655


def small_cfg():
    cfg = get_config()
    cfg.enhancer.d_model, cfg.enhancer.d_hidden, cfg.enhancer.level_dim = 64, 16, 4 * C_VIS
    cfg.psu.n_feats = 8
    cfg.rec_head.seq_len = 16
    cfg.train.batch_size, cfg.train.grad_accum, cfg.train.effective_bs = 1, 2, 2
    cfg.train.log_every_steps, cfg.train.eval_every_steps, cfg.train.ckpt_every_steps = 1, 2, 2
    cfg.train.warmup_steps = 1
    return cfg


def ref_window_order(gh, gw, ws=4):
    """Tham chiếu vét cạn (độc lập với src): cửa sổ ws x ws ô merge, duyệt cửa sổ row-major, trong cửa sổ row-major."""
    order = []
    for wr in range(0, gh, ws):
        for wc in range(0, gw, ws):
            for r in range(wr, min(wr + ws, gh)):
                for c in range(wc, min(wc + ws, gw)):
                    order.append(r * gw + c)
    return torch.tensor(order, dtype=torch.long)


def ref_window_index(grid_thw, ws=4, merge=2):
    out, off = [], 0
    for t, h, w in torch.as_tensor(grid_thw).reshape(-1, 3).tolist():
        gh, gw = h // merge, w // merge
        for _ in range(t):
            out.append(ref_window_order(gh, gw, ws) + off)
            off += gh * gw
    return torch.cat(out)


class _Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.lin = nn.Linear(c, c)

    def forward(self, x):
        return x + torch.tanh(self.lin(x))


class _Merger(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.hidden_size = 4 * c
        self.ln_q = nn.LayerNorm(c)
        self.mlp = nn.Sequential(nn.Linear(4 * c, 4 * c), nn.GELU(), nn.Linear(4 * c, d))

    def forward(self, x):
        return self.mlp(self.ln_q(x).view(-1, self.hidden_size))


class TinyVisual(nn.Module):
    """32 block, patch_embed 1176->8, merger 8x4->d; hoán vị cửa sổ theo tham chiếu vét cạn; cùng giao diện với Qwen vision."""
    spatial_merge_size, window_size, patch_size = 2, 112, 14

    def __init__(self, d=64, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.patch_embed = nn.Linear(1176, C_VIS)
        self.blocks = nn.ModuleList([_Block(C_VIS) for _ in range(32)])
        self.merger = _Merger(C_VIS, d)

    def forward(self, pixel_values, grid_thw):
        x = self.patch_embed(pixel_values)
        wi = ref_window_index(grid_thw)
        x = x.reshape(-1, 4, C_VIS)[wi].reshape(-1, C_VIS)
        for b in self.blocks:
            x = b(x)
        return self.merger(x)[torch.argsort(wi)]


def make_tiny_visual(d=64):
    v = TinyVisual(d)
    for p in v.parameters():
        p.requires_grad_(False)
    return v.eval()


class FakeQwenProcessor:
    """image_processor THẬT của Qwen (chỉ cần transformers, không cần trọng số) + chat template/tokenizer giả."""
    image_token_id = IMG_TOKEN_ID

    def __init__(self, min_tokens=256, max_tokens=1024):
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
        self.image_processor = Qwen2VLImageProcessor(min_pixels=min_tokens * 784, max_pixels=max_tokens * 784)
        self.calls = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "<chat>" + "<image>" * sum(c["type"] == "image" for c in messages[0]["content"])

    def __call__(self, text=None, images=None, return_tensors="pt"):
        self.calls.append((text, images))
        o = self.image_processor(images=list(images), return_tensors="pt")
        ids = [1, 2]
        for t, h, w in o["image_grid_thw"].tolist():
            ids += [IMG_TOKEN_ID] * (t * h * w // 4) + [3]
        return {"input_ids": torch.tensor([ids]), "pixel_values": o["pixel_values"], "image_grid_thw": o["image_grid_thw"]}


def fake_words(image_id, W, H, n=6, seed=0):
    """n từ giả, hộp xywh nằm trong ảnh W x H."""
    rng = np.random.default_rng(seed)
    texts = ["Hello", "world", "CAT", "dog12", "STOP", "exit", "Open", "No5"]
    out = []
    for i in range(n):
        w, h = int(rng.integers(30, 60)), int(rng.integers(10, 20))
        x, y = int(rng.integers(0, W - w)), int(rng.integers(0, H - h))
        out.append(WordBox(image_id, [float(x), float(y), float(w), float(h)], texts[i % len(texts)]))
    return out


def fake_image(W=640, H=480, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
