"""Extract real Qwen decoder attention from OCR prediction queries to ROI keys."""
from __future__ import annotations

from contextlib import contextmanager
import math

import torch


def selected_layers(n_layers):
    assert n_layers>=4
    return {'early':n_layers//4,'middle':n_layers//2,
            'late':3*n_layers//4,'last':n_layers-1}


@contextmanager
def eager_teacher_capture(model, layers, query_rows, visual_positions):
    """Temporarily use installed eager attention, capture selected submatrices."""
    from src import train_llm as TL
    lm=TL._lm_module(model)
    config=lm.config
    original=config._attn_implementation
    handles=[];captured={}
    q=query_rows.to(model.device).long()
    k=visual_positions.to(model.device).long()
    assert q.numel()>0 and k.numel()>0
    def make_hook(index):
        def hook(_module,_inputs,output):
            weights=output[1]
            if weights is None:raise RuntimeError('eager attention returned no weights')
            assert weights.ndim==4 and weights.shape[0]==1
            assert int(q.max())<weights.shape[-2] and int(k.max())<weights.shape[-1]
            selected=weights[0].index_select(1,q).index_select(2,k).float()
            captured[index]=selected.detach() # [heads, OCR queries, ROI keys]
        return hook
    try:
        config._attn_implementation='eager'
        for index in layers:
            handles.append(lm.layers[index].self_attn.register_forward_hook(make_hook(index)))
        yield captured
    finally:
        for handle in handles:handle.remove()
        config._attn_implementation=original


def attention_candidates(captured, names, key_positions, full_sequence_length):
    """Return raw mass and deterministic [0,1] mask candidates."""
    assert captured and key_positions.numel()>0
    groups={'late':(names['late'],),'middle':(names['middle'],),
            'middle_late':(names['middle'],names['late'])}
    result={}
    for label,indices in groups.items():
        data=torch.stack([captured[i].mean(dim=0) for i in indices]).mean(dim=0)
        assert data.ndim==2 and data.shape[1]==key_positions.numel()
        raw=data.max(dim=0).values
        mx=float(raw.max())
        if not math.isfinite(mx) or mx<=0:raise FloatingPointError('invalid attention mask')
        mask=(raw/mx).clamp(0,1)
        # Attention normalized over the full causal key set; this sum is not
        # inferred from the max-pooled mask.
        mass=float(data.sum(dim=1).mean())
        result[label]={'mask':mask.detach(),'raw_roi_mass':mass,
                       'raw_max':mx,'coverage':float((mask>0).float().mean()),
                       'concentration':float(mask.max()/mask.mean().clamp_min(1e-8))}
    return result


def teacher_attention(model,processor,clean_crop,target_text,cfg,device,
                      layer_indices=None):
    """Teacher-only forward; returns target-row logits and real attention maps."""
    from src import qwen_wrap as Q,train_llm as TL
    inp,n_prompt=TL.build_inputs(processor,clean_crop,cfg.llm_reader.instruction,target_text,device)
    rows,target=TL.target_rows(inp,n_prompt)
    assert rows.numel()==target.numel() and rows.numel()>1
    # Exclude the final query predicting EOS from localization, while keeping
    # EOS in CE/KD exactly as Notebook 06 did.
    localization_rows=rows[:-1]
    image_id=Q.get_image_token_id(processor)
    roi_mask=Q.build_roi_mask(inp['input_ids'],image_id,inp['image_grid_thw'],roi_index=0)
    visual_positions=roi_mask.nonzero().flatten()
    lm=TL._lm_module(model)
    names=selected_layers(len(lm.layers))
    indices=tuple(sorted(set(layer_indices or names.values())))
    with torch.no_grad():
        with eager_teacher_capture(model,indices,localization_rows,visual_positions) as captured:
            logits=TL.lm_forward(model,inp,rows).detach()
    assert set(captured)==set(indices)
    candidates=attention_candidates(captured,names,visual_positions,inp['input_ids'].shape[1])
    return {'logits':logits,'target_ids':target,'rows':rows,
            'visual_positions':visual_positions,'layer_indices':names,
            'candidates':candidates,'attention_backend':'eager',
            'n_sequence_tokens':int(inp['input_ids'].shape[1])}
