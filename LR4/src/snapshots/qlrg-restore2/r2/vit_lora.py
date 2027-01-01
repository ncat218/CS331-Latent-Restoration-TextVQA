"""Low-rank adapters inside the frozen Qwen2.5-VL vision tower (encoder-side latent restoration).

LoRA is added to every vision block (qkv, proj, gate/up/down) and to the two linear layers of the
patch merger. The up projection starts at zero, so the attached tower reproduces the frozen encoder
exactly until training changes it. Adapters can be switched off to obtain the frozen teacher.
"""

import math
from contextlib import contextmanager

import torch
from torch import nn

BLOCK_TARGETS = ("attn.qkv", "attn.proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRA expects nn.Linear, got {type(base).__name__}")
        self.base = base
        device = base.weight.device
        self.down = nn.Linear(base.in_features, rank, bias=False, device=device, dtype=torch.float32)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=device, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank
        self.enabled = True

    def forward(self, x):
        out = self.base(x)
        if not self.enabled:
            return out
        return out + (self.up(self.down(x.float())) * self.scale).to(out.dtype)


class VisionLoRA:
    """Owns the adapters; the frozen base layers stay inside the Qwen module tree."""

    def __init__(self, visual, rank=16, alpha=32.0, merger=True):
        self.rank, self.alpha, self.merger = rank, alpha, merger
        self.layers = {}
        sites = []
        for index, block in enumerate(visual.blocks):
            for path in BLOCK_TARGETS:
                owner_path, name = path.rsplit(".", 1)
                sites.append((block.get_submodule(owner_path), name, f"blocks.{index}.{path}"))
        if merger:
            for name in ("0", "2"):
                sites.append((visual.merger.mlp, name, f"merger.mlp.{name}"))
        for owner, name, key in sites:
            base = getattr(owner, name)
            if isinstance(base, LoRALinear):
                raise RuntimeError(f"Vision LoRA is already attached at {key}")
            layer = LoRALinear(base, rank, alpha)
            setattr(owner, name, layer)
            self.layers[key] = layer

    def parameters(self):
        for layer in self.layers.values():
            yield layer.down.weight
            yield layer.up.weight

    def count(self):
        return sum(p.numel() for p in self.parameters())

    def set_enabled(self, value):
        for layer in self.layers.values():
            layer.enabled = value

    @contextmanager
    def disabled(self):
        self.set_enabled(False)
        try:
            yield
        finally:
            self.set_enabled(True)

    def state_dict(self):
        return {f"{key}.{part}": getattr(layer, part).weight.detach().cpu().clone()
                for key, layer in self.layers.items() for part in ("down", "up")}

    def load_state_dict(self, state):
        expected = {f"{key}.{part}" for key in self.layers for part in ("down", "up")}
        if set(state) != expected:
            raise ValueError("Vision LoRA state does not match the attached sites")
        with torch.no_grad():
            for key, layer in self.layers.items():
                for part in ("down", "up"):
                    weight = getattr(layer, part).weight
                    weight.copy_(state[f"{key}.{part}"].to(weight.device, weight.dtype))
