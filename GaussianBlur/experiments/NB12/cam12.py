"""Dynamic-grid CAM-inspired latent branches for frozen Qwen ROI tokens.

Training targets never enter forward(). All tensors from Qwen are row-major after
the vision merger. Auxiliary heads are connected to the historical shared trunk.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from src.enhancer import Enhancer


def positional_grid(h: int, w: int, channels: int, device, dtype):
    """Resolution-independent 2D sinusoidal coordinates, row-major."""
    assert channels % 4 == 0 and h > 0 and w > 0
    yy, xx = torch.meshgrid(torch.arange(h, device=device),
                            torch.arange(w, device=device), indexing='ij')
    scale = torch.exp(torch.arange(channels // 4, device=device,
                                   dtype=torch.float32) * (-math.log(10000) / max(channels//4-1, 1)))
    y = yy.reshape(-1, 1).float() * scale
    x = xx.reshape(-1, 1).float() * scale
    return torch.cat([y.sin(), y.cos(), x.sin(), x.cos()], dim=-1).to(dtype)


def sample_reference(h: int, w: int, stride: int, device, dtype):
    """Cell-centre references in grid_sample x/y order for align_corners=False."""
    assert h > 0 and w > 0 and stride >= 1
    kh, kw = math.ceil(h/stride), math.ceil(w/stride)
    yy, xx = torch.meshgrid(torch.arange(kh, device=device),
                            torch.arange(kw, device=device), indexing='ij')
    # At stride 1 this is exactly the identity grid for both odd/even dimensions.
    py = torch.minimum((yy + .5) * stride, torch.tensor(h-.5, device=device))
    px = torch.minimum((xx + .5) * stride, torch.tensor(w-.5, device=device))
    return torch.stack([2*px/w-1, 2*py/h-1], -1).to(dtype)


class GroupedDeformable(nn.Module):
    """CAM-like grouped offset sampling with dynamic grids and shared MHA core."""
    def __init__(self, width=128, heads=4, groups=4, stride=2, offset_range=2.):
        super().__init__()
        assert width % heads == 0 and width % groups == 0 and heads % groups == 0
        self.width, self.groups, self.stride, self.offset_range = width, groups, stride, offset_range
        self.offset = nn.Conv2d(width*2, groups*2, 3, stride=stride, padding=1, groups=groups)
        nn.init.zeros_(self.offset.weight); nn.init.zeros_(self.offset.bias)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.last_grid = None

    def forward(self, recognition: torch.Tensor, canonical: torch.Tensor, hw):
        h,w = hw
        assert recognition.shape == canonical.shape == (h*w,self.width)
        rec = recognition.T.reshape(1,self.width,h,w)
        can = canonical.T.reshape(1,self.width,h,w)
        grouped_pair=torch.cat([rec.reshape(1,self.groups,self.width//self.groups,h,w),
                                can.reshape(1,self.groups,self.width//self.groups,h,w)],dim=2)
        off = self.offset(grouped_pair.reshape(1,2*self.width,h,w)).reshape(1,self.groups,2,math.ceil(h/self.stride),math.ceil(w/self.stride))
        kh,kw = off.shape[-2:]
        ref = sample_reference(h,w,self.stride,rec.device,rec.dtype)
        limits = off.new_tensor([self.offset_range/w,self.offset_range/h]).reshape(1,1,1,1,2)
        grid = ref[None,None] + off.permute(0,1,3,4,2).tanh()*limits
        self.last_grid = grid.detach()
        sampled = F.grid_sample(rec.reshape(self.groups,self.width//self.groups,h,w),
                                grid.reshape(self.groups,kh,kw,2),
                                mode='bilinear',padding_mode='zeros',align_corners=False)
        sampled = sampled.reshape(1,self.width,kh*kw).transpose(1,2)
        # G and H both use the same spatial encoding policy and attention direction.
        query = canonical[None] + positional_grid(h,w,self.width,rec.device,rec.dtype)[None]
        sample_pos = F.grid_sample(positional_grid(h,w,self.width,rec.device,rec.dtype).T.reshape(1,self.width,h,w),
                                   grid.mean(1),align_corners=False).reshape(1,self.width,kh*kw).transpose(1,2)
        key = sampled + sample_pos
        out,_ = self.attn(query,key,sampled,need_weights=False)
        return out[0]


class GlyphBranch(nn.Module):
    def __init__(self, width=128, classes=96):
        super().__init__()
        self.in_norm = nn.LayerNorm(width)
        self.up = nn.Sequential(nn.Conv2d(width,width,3,padding=1,groups=width),nn.GELU(),
                                nn.Conv2d(width,width,1),nn.GELU())
        self.logits = nn.Conv2d(width,classes,1)
        self.down = nn.Sequential(nn.Conv2d(width,width,3,stride=2,padding=1,groups=width),
                                  nn.GELU(),nn.Conv2d(width,width,1))

    def forward(self, shared, hw):
        h,w=hw
        x=self.in_norm(shared).T.reshape(1,-1,h,w)
        high=self.up(F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False))
        logits=self.logits(high)
        low=self.down(high)
        assert low.shape[-2:]==(h,w)
        canonical=(x+low).flatten(2).transpose(1,2)[0]
        return canonical,logits[0]


class CamEnhancer(nn.Module):
    """A-H/E0 variants with the historical shared Enhancer initialization."""
    def __init__(self,cfg,arm:str,n_glyph_classes:int=96):
        super().__init__()
        assert arm in ('b','c','d','e0','e','f','g','h','h0')
        self.arm=arm
        self.base=Enhancer(cfg)
        torch.manual_seed(cfg.seed+12)
        d=cfg.enhancer.d_hidden
        self.binary=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,128),nn.GELU(),nn.Linear(128,1)) if arm in 'bcd' else None
        self.glyph=GlyphBranch(d,n_glyph_classes) if arm in ('e0','e','f','g','h','h0') else None
        self.fusion_out=nn.Linear(d,cfg.enhancer.d_model) if arm in ('f','g','h','h0') else None
        if self.fusion_out is not None:
            nn.init.zeros_(self.fusion_out.weight);nn.init.zeros_(self.fusion_out.bias)
        self.regular_attn=nn.MultiheadAttention(d,4,batch_first=True) if arm=='g' else None
        self.deform=GroupedDeformable(d,4,4,2,2.) if arm in ('h','h0') else None
        if arm=='h0':
            for p in self.deform.offset.parameters():p.requires_grad_(False)
        self.last={}

    def shared(self,levels:Sequence[torch.Tensor],post:torch.Tensor,hw):
        b=self.base;h,w=hw
        assert len(levels)==b.n_levels and post.shape[0]==h*w
        z=b.post_proj(b.post_norm(post))
        for x,norm,proj in zip(levels,b.level_norm,b.level_proj):
            assert x.shape[0]==h*w
            z=z+proj(norm(x))
        z=F.gelu(z)
        z=z+b.dw(z.T.reshape(1,b.d,h,w)).reshape(b.d,h*w).T
        return b.mlp(z)

    def forward(self,levels,post,hw):
        h,w=hw;b=self.base
        z=self.shared(levels,post,hw)
        residual=b.out(z)
        binary_logits=None;glyph_logits=None;canonical=None
        if self.binary is not None:
            binary_logits=self.binary(z).flatten()
            if self.arm=='c':residual=residual*binary_logits.sigmoid()[:,None]
            if self.arm=='d':residual=residual*(.5+.5*binary_logits.sigmoid())[:,None]
        if self.glyph is not None:
            canonical,glyph_logits=self.glyph(z,hw)
            if self.fusion_out is not None:
                if self.arm=='f':fused=canonical
                elif self.arm=='g':
                    pos=positional_grid(h,w,z.shape[-1],z.device,z.dtype)
                    fused=self.regular_attn((canonical+pos)[None],(z+pos)[None],z[None],need_weights=False)[0][0]
                else:fused=self.deform(z,canonical,hw)
                residual=residual+self.fusion_out(fused)
        u=b.alpha*residual
        cap=b.max_rel*post.norm(dim=1,keepdim=True) if b.max_rel is not None else None
        if cap is not None:u=u*torch.clamp(cap/u.norm(dim=1,keepdim=True).clamp_min(1e-6),max=1.)
        self.last={'shared':z,'binary_logits':binary_logits,'glyph_logits':glyph_logits,
                   'canonical':canonical,'post':post,'residual':u,'hw':hw}
        return post+u
