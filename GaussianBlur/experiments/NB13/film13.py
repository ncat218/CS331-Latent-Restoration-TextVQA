"""Notebook 13: FiLM and exactly parameter-matched question-blind modulation.

The frozen NB06 Enhancer is copied without changing its weights or token geometry.
Only norm+affine FiLM generator is trainable in either branch.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from src.enhancer import Enhancer

class ConditionedEnhancer(nn.Module):
    def __init__(self, cfg, arm: str):
        super().__init__()
        assert arm in ('film','control')
        self.arm=arm
        self.base=Enhancer(cfg)
        for p in self.base.parameters():p.requires_grad_(False)
        self.cond_norm=nn.LayerNorm(cfg.enhancer.d_model)
        self.affine=nn.Linear(cfg.enhancer.d_model,2*cfg.enhancer.d_hidden)
        nn.init.zeros_(self.affine.weight);nn.init.zeros_(self.affine.bias)
        self.condition=None
        self.last_diagnostics={}
    def set_question(self, embedding:torch.Tensor|None):
        self.condition=embedding.detach().float() if embedding is not None else None
    def trainable(self):return [p for p in self.parameters() if p.requires_grad]
    def forward(self, levels, post, merged_hw):
        h,w=merged_hw
        assert post.shape==(h*w,self.base.post_proj.in_features)
        z=self.base.post_proj(self.base.post_norm(post.float()))
        for f,norm,proj in zip(levels,self.base.level_norm,self.base.level_proj):
            z=z+proj(norm(f.float()))
        z=F.gelu(z)
        if self.arm=='film':
            if self.condition is None:raise RuntimeError('FiLM question condition not set')
            cond=self.condition.to(device=z.device,dtype=torch.float32).reshape(-1)
        else:
            cond=post.float().mean(dim=0)
        assert cond.numel()==self.base.post_proj.in_features
        gamma_delta,beta=self.affine(self.cond_norm(cond)).chunk(2)
        z=z*(1+gamma_delta)+beta
        z=z+self.base.dw(z.t().reshape(1,self.base.d,h,w)).reshape(self.base.d,h*w).t()
        u=self.base.alpha*self.base.out(self.base.mlp(z))
        cap=self.base.max_rel*post.float().norm(dim=1,keepdim=True)
        ratio=u.norm(dim=1,keepdim=True)/post.float().norm(dim=1,keepdim=True).clamp_min(1e-6)
        factor=torch.clamp(cap/u.norm(dim=1,keepdim=True).clamp_min(1e-6),max=1.0)
        out=post.float()+u*factor
        self.last_diagnostics={'gamma_mean_abs':float(gamma_delta.detach().abs().mean()),
            'beta_mean_abs':float(beta.detach().abs().mean()),
            'residual_ratio':float(((out-post.float()).norm(dim=1)/post.float().norm(dim=1).clamp_min(1e-6)).detach().mean()),
            'cap_fraction':float((ratio.detach()>=self.base.max_rel-1e-6).float().mean())}
        return out

def question_embedding(model,processor,question:str):
    """Frozen Qwen input token embeddings for *question text only*; no LLM forward."""
    tok=getattr(processor,'tokenizer',processor)
    ids=tok(question,add_special_tokens=False,return_tensors='pt')['input_ids'].to(model.device)
    if ids.numel()==0:raise ValueError('empty question')
    with torch.no_grad():
        return model.get_input_embeddings()(ids).float().mean(dim=1).squeeze(0).detach()

def empty_condition(model):
    return torch.zeros(model.get_input_embeddings().embedding_dim,device=model.device,dtype=torch.float32)
