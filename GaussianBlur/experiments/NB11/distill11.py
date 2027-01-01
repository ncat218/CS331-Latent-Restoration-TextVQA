"""Notebook 11 training-only KD and annotation-guided visual focus losses."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


TEMPERATURE = 4.0


def token_kd(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
             temperature: float = TEMPERATURE, chunk_rows: int = 16) -> torch.Tensor:
    """Exact full-vocabulary KL(teacher || student), mean over valid target rows."""
    assert student_logits.shape == teacher_logits.shape and student_logits.ndim == 2
    assert student_logits.shape[0] > 0 and temperature > 0
    total = student_logits.new_zeros((), dtype=torch.float32)
    for start in range(0, student_logits.shape[0], chunk_rows):
        s = student_logits[start:start+chunk_rows].float()/temperature
        t = teacher_logits[start:start+chunk_rows].float().detach()/temperature
        log_teacher = F.log_softmax(t, dim=-1)
        p_teacher = log_teacher.exp()
        log_student = F.log_softmax(s, dim=-1)
        total = total + (p_teacher*(log_teacher-log_student)).sum(dim=-1).sum()
    loss = total*(temperature**2/student_logits.shape[0])
    if not torch.isfinite(loss): raise FloatingPointError('nonfinite token KD')
    return loss


def polygon_token_mask(words, crop_box, fitted_size, merged_hw):
    """Rasterize original-image TextOCR polygons into post-merger row-major cells."""
    x1,y1,x2,y2 = crop_box
    width,height = fitted_size
    mh,mw = merged_hw
    assert x2>x1 and y2>y1 and width>0 and height>0
    assert width==mw*28 and height==mh*28
    mask = Image.new('L',(width,height),0)
    draw = ImageDraw.Draw(mask)
    count=0
    for word in words:
        points=word.polygon_points
        if len(points)<6 or len(points)%2: continue
        poly=[((points[i]-x1)*width/(x2-x1),(points[i+1]-y1)*height/(y2-y1))
              for i in range(0,len(points),2)]
        if not all(math.isfinite(v) for point in poly for v in point): continue
        draw.polygon(poly,fill=255)
        count+=1
    pooled=np.asarray(mask.resize((mw,mh),Image.Resampling.BOX),dtype=np.float32)/255.
    pooled=np.clip(pooled,0,1)
    return pooled.reshape(-1),{'polygon_count':count,'text_token_coverage':float(np.mean(pooled>0)),
                                'text_area_fraction':float(pooled.mean()),
                                'nonzero_tokens':int(np.count_nonzero(pooled))}


def supervised_polygons(raw_words, sample):
    """Match raw polygons only to labels retained by the historical crop policy."""
    x1,y1,x2,y2=sample.crop_box
    fw,fh=sample.blur_crop.size
    sx,sy=fw/(x2-x1),fh/(y2-y1)
    chosen=[];used=set()
    for label in sample.words[:sample.n_words_kept or len(sample.words)]:
        candidates=[]
        for index,word in enumerate(raw_words):
            if index in used or word.utf8_string.strip()!=label.text:continue
            a,b,c,d=word.xyxy
            projected=[max(0,min(fw,(a-x1)*sx)),max(0,min(fh,(b-y1)*sy)),
                       max(0,min(fw,(c-x1)*sx)),max(0,min(fh,(d-y1)*sy))]
            err=sum(abs(u-v) for u,v in zip(projected,label.box))
            candidates.append((err,index,word))
        if candidates:
            error,index,word=min(candidates,key=lambda x:x[0])
            if error<=4:
                chosen.append(word);used.add(index)
    return chosen


def visual_focus(student: torch.Tensor, teacher: torch.Tensor, mask: torch.Tensor,
                 eps: float = 1e-6, min_tokens: int = 2):
    """Mean channelwise spatial cosine after per-channel spatial normalization."""
    assert student.ndim==teacher.ndim==2 and student.shape==teacher.shape
    n,c=student.shape
    assert mask.numel()==n
    m=mask.reshape(1,n).float().to(student.device).clamp(0,1)
    support=int(torch.count_nonzero(m>0))
    if support<min_tokens:
        return None,{'reason':'insufficient_spatial_support','valid_channels':0,'support_tokens':support}
    s=student.float().T
    t=teacher.float().detach().T
    s=(s-s.mean(dim=1,keepdim=True))/s.std(dim=1,keepdim=True,unbiased=False).clamp_min(eps)
    t=(t-t.mean(dim=1,keepdim=True))/t.std(dim=1,keepdim=True,unbiased=False).clamp_min(eps)
    s=s*m;t=t*m
    valid=(s.norm(dim=1)>eps)&(t.norm(dim=1)>eps)
    count=int(valid.sum())
    if count==0:return None,{'reason':'zero_norm_channels','valid_channels':0,'support_tokens':support}
    cosine=F.cosine_similarity(s[valid],t[valid],dim=1,eps=eps)
    loss=(1-cosine).mean()
    if not torch.isfinite(loss):raise FloatingPointError('nonfinite visual focus')
    return loss,{'reason':None,'valid_channels':count,'support_tokens':support,
                 'mask_area_fraction':float(m.mean())}


def student_teacher_loss(model,processor,enhancer,sample,word_annotations,config,device,
                         lambda_k: float,lambda_v: float,mask_mode: str='none',
                         attention_rule: str='middle_late'):
    """One paired crop, same OCR target and causal rows, no teacher gradients."""
    from src import qwen_wrap as Q, train_llm as TL
    assert sample.clean_crop is not None
    assert mask_mode in ('none','polygon','attention','both')
    clean_input,nc=TL.build_inputs(processor,sample.clean_crop,config.llm_reader.instruction,
                                   sample.target_text,device)
    blur_input,nb=TL.build_inputs(processor,sample.blur_crop,config.llm_reader.instruction,
                                  sample.target_text,device)
    cr,ct=TL.target_rows(clean_input,nc);br,bt=TL.target_rows(blur_input,nb)
    assert torch.equal(ct,bt) and cr.numel()==br.numel()
    attention_bundle=None
    with torch.no_grad():
        if mask_mode in ('attention','both'):
            from attention11 import teacher_attention
            attention_bundle=teacher_attention(model,processor,sample.clean_crop,
                                               sample.target_text,config,device)
            teacher_logits=attention_bundle['logits']
            assert torch.equal(ct,attention_bundle['target_ids'])
        else:teacher_logits=TL.lm_forward(model,clean_input,cr).detach()
        clean_features=None
        if mask_mode!='none':
            pre=Q.make_preprocess(processor)
            pv,grid=pre(sample.clean_crop)
            clean_features=Q.vision_features(Q.get_visual(model),pv,
                torch.tensor([grid],device=device),want_levels=False)
    with TL.lm_train_mode(model,config.llm_reader.grad_checkpointing):
        student_logits,hook=TL.forward_with_enhanced_roi(model,enhancer,blur_input,br)
    assert hook.calls==1 and tuple(hook.last['hw'])==tuple(sample.merged_hw)
    ce=F.cross_entropy(student_logits.float(),bt)
    kd=token_kd(student_logits,teacher_logits)
    vf=None;vf_poly=None;diagnostic={'reason':'not_requested','valid_channels':0,'support_tokens':0}
    if mask_mode!='none':
        assert clean_features is not None and clean_features.merged_hw==hook.last['hw']
        assert clean_features.post.shape==hook.last['enh'].shape
        if mask_mode=='polygon':
            eligible=supervised_polygons(word_annotations,sample)
            m,mask_info=polygon_token_mask(eligible,sample.crop_box,
                                           sample.blur_crop.size,sample.merged_hw)
        else:
            candidate=attention_bundle['candidates'][attention_rule]
            m=candidate['mask'].cpu().numpy()
            mask_info={'raw_roi_attention_mass':candidate['raw_roi_mass'],
                       'text_token_coverage':candidate['coverage'],
                       'nonzero_tokens':int(np.count_nonzero(m)),
                       'attention_layer_indices':attention_bundle['layer_indices'],
                       'attention_rule':attention_rule}
        assert len(m)==hook.last['enh'].shape[0]
        vf,diagnostic=visual_focus(hook.last['enh'],clean_features.post,
                                   torch.from_numpy(m).to(device))
        diagnostic.update(mask_info)
        if mask_mode=='both':
            eligible=supervised_polygons(word_annotations,sample)
            polygon,poly_info=polygon_token_mask(eligible,sample.crop_box,
                                                 sample.blur_crop.size,sample.merged_hw)
            vf_poly,poly_diag=visual_focus(hook.last['enh'],clean_features.post,
                                           torch.from_numpy(polygon).to(device))
            diagnostic['polygon']=dict(poly_diag,**poly_info)
    total=ce+lambda_k*kd+(lambda_v*vf if vf is not None else 0.)
    assert torch.isfinite(total)
    return {'ce':ce,'kd':kd,'vf':vf,'vf_polygon':vf_poly,'total':total,'mask':diagnostic,
            'n_target_tokens':int(bt.numel()),
            'residual_ratio':float(((hook.last['enh'].detach()-hook.last['post']).norm(dim=1)/
                                    hook.last['post'].norm(dim=1).clamp_min(1e-6)).mean())}
