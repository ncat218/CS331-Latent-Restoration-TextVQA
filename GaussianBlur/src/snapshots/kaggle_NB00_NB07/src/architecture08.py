"""Notebook 08 architecture ablations of the existing Qwen ROI Enhancer.

The Qwen hook still captures all four frozen vision levels in the same order.
Only the trainable Enhancer computation changes. No legacy source is modified.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .enhancer import Enhancer


class SingleLevelEnhancer(Enhancer):
    """Use the final tapped block alone, keeping post-merger residual and spatial path."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.level_norm = nn.ModuleList([self.level_norm[-1]])
        self.level_proj = nn.ModuleList([self.level_proj[-1]])

    def delta(self, levels, post, merged_hw):
        assert len(levels) == self.n_levels
        h, w = merged_hw
        assert post.shape[0] == h * w and levels[-1].shape[0] == h * w
        z = self.post_proj(self.post_norm(post))
        z = F.gelu(z + self.level_proj[0](self.level_norm[0](levels[-1])))
        z = z + self.dw(z.t().reshape(1, self.d, h, w)).reshape(self.d, h * w).t()
        return self.out(self.mlp(z))


class NoSpatialEnhancer(Enhancer):
    """Keep fusion/MLP; replace the 3x3 depthwise operation by token-wise 1x1."""

    def __init__(self, cfg):
        super().__init__(cfg)
        old = self.dw
        assert old.kernel_size == (3, 3) and old.groups == self.d
        self.dw = nn.Conv2d(self.d, self.d, 1, groups=self.d)
        with torch.no_grad():
            self.dw.weight.copy_(old.weight[:, :, 1:2, 1:2])
            self.dw.bias.copy_(old.bias)


VARIANTS = {"full": Enhancer, "single_level": SingleLevelEnhancer,
            "no_spatial": NoSpatialEnhancer}


def build_variant(cfg, name, device="cpu"):
    """Same seed and construction sequence as Notebook 06 for shared weights."""
    if name not in VARIANTS:
        raise ValueError(name)
    torch.manual_seed(cfg.seed)
    return VARIANTS[name](cfg).to(device)
