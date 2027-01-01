"""Frozen-Qwen OCR loss plus optional training-only CAM-inspired supervision."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from losses12 import binary_loss,glyph_loss
from targets12 import binary_target,glyph_target,matched_words
from src import train_llm as TL


def auxiliary_objective(arm,network,annotation_words,sample,font_path,device):
    matched=matched_words(annotation_words,sample)
    if arm in ('b','c','d'):
        target,weight,info=binary_target(matched,sample)
        logits=network.last['binary_logits']
        loss=binary_loss(logits,torch.from_numpy(target.reshape(-1)).to(device),
                         torch.from_numpy(weight.reshape(-1)).to(device))
        return loss,dict(info,target_kind='word_polygon_coverage')
    target,valid,info=glyph_target(matched,sample,font_path)
    logits=network.last['glyph_logits']
    truth=torch.from_numpy(target).to(device)
    support=torch.from_numpy(valid).to(device)
    if arm=='e0':
        foreground=truth[1:].sum(0).clamp(0,1)
        binary_logits=logits[1:].logsumexp(0)-logits[0]
        loss=binary_loss(binary_logits,foreground,support.float())
    else:
        loss=glyph_loss(logits,truth,support)
    return loss,dict(info,target_kind='synthetic_spatial_canonical_glyph')


def micro_objective(model,processor,network,sample,annotation_words,cfg,device,
                    font_path,lambda_aux):
    inp,n_prompt=TL.build_inputs(processor,sample.blur_crop,cfg.llm_reader.instruction,
                                 sample.target_text,device)
    rows,target_ids=TL.target_rows(inp,n_prompt)
    with TL.lm_train_mode(model,cfg.llm_reader.grad_checkpointing):
        logits,hook=TL.forward_with_enhanced_roi(model,network,inp,rows)
    assert hook.calls==1 and tuple(hook.last['hw'])==tuple(sample.merged_hw)
    ce=F.cross_entropy(logits.float(),target_ids)
    aux,info=auxiliary_objective(network.arm,network,annotation_words,sample,font_path,device)
    total=ce+lambda_aux*aux
    assert torch.isfinite(total)
    post=hook.last['post'].detach()
    residual=hook.last['enh'].detach()-post
    ratio=(residual.norm(dim=1)/post.norm(dim=1).clamp_min(1e-6))
    assert (ratio<=cfg.enhancer.max_rel_update+1e-4).all()
    return {'ce':ce,'aux':aux,'total':total,'target_info':info,
            'residual_ratio':float(ratio.mean()),'cap_fraction':float((ratio>=cfg.enhancer.max_rel_update-1e-3).float().mean())}
