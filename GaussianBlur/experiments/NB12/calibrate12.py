"""Training-only gradient calibration and live Qwen integration gates."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from context12 import PROJECT,INPUT,WORK,FONT,load_context,sample_at
from cam12 import CamEnhancer
from objective12 import micro_objective
from targets12 import N_CLASSES,font_identity
from src import train_llm as TL

ctx=load_context();cfg=ctx['cfg'];model=ctx['model'];processor=ctx['processor']
assert all(not p.requires_grad for p in model.parameters())
assert not (WORK/'loss_calibration.json').exists(), 'Calibration already locked'
checks={};norms={};scratch={}
for arm in ('b','e'):
    torch.manual_seed(cfg.seed)
    net=CamEnhancer(cfg,arm,N_CLASSES).to('cuda:0')
    opt,_=TL.build_optimizer(cfg,net,None,2,warmup=0,constant=True)
    initial={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    # Short deterministic warm-up on a disposable copy unlocks CE gradients
    # through the historical zero-initialized output projection.
    for index in (0,1):
        sample=sample_at(ctx,index)
        opt.zero_grad(set_to_none=True)
        result=micro_objective(model,processor,net,sample,ctx['words'][sample.image_id],
                               cfg,'cuda:0',FONT,0.)
        result['ce'].backward()
        assert torch.isfinite(net.base.out.weight.grad).all()
        opt.step()
    shared=list(net.base.post_proj.parameters())
    for module in net.base.level_proj:shared.extend(module.parameters())
    shared.extend(net.base.dw.parameters())
    shared.extend(net.base.mlp.parameters())
    arm_rows=[]
    for index in (2,3,4,5,6,7,8,9):
        sample=sample_at(ctx,index)
        result=micro_objective(model,processor,net,sample,ctx['words'][sample.image_id],
                               cfg,'cuda:0',FONT,1.)
        def gradnorm(loss,retain):
            gs=torch.autograd.grad(loss,shared,retain_graph=retain,allow_unused=True)
            return math.sqrt(sum(float(g.float().square().sum()) for g in gs if g is not None))
        ce=gradnorm(result['ce'],True)
        aux=gradnorm(result['aux'],False)
        assert math.isfinite(ce) and math.isfinite(aux) and ce>0 and aux>0
        arm_rows.append({'sample_key':sample.key,'ce_grad_norm':ce,'aux_grad_norm':aux,
                         'ce':float(result['ce']),'aux':float(result['aux']),
                         'target_info':result['target_info']})
    norms[arm]=arm_rows
    ratio=np.median([x['ce_grad_norm'] for x in arm_rows])/np.median([x['aux_grad_norm'] for x in arm_rows])
    scratch[arm]=float(.25*ratio)
    checks[arm]={'finite':True,'warmup_steps':2,'gradient_samples':len(arm_rows),
                 'shared_aux_gradient_nonzero':True,'post_warmup_grad_ratio':ratio,
                 'discarded_warmup_state':True}
    del net,opt
    torch.cuda.empty_cache()
weights={'lambda_binary':scratch['b'],'lambda_glyph':scratch['e']}
assert all(1e-5<v<1e5 for v in weights.values())
config={'weights':weights,'glyph_font':font_identity(FONT),'glyph_classes':N_CLASSES,
        'binary_target_policy':'annotated polygon positive weight 1; uncertain exterior weak negative weight 0.1',
        'glyph_target_policy':'G1 spatial approximate per-word synthetic font',
        'arms':['a','b','c','d','e0','e','f','g','h','h0'],
        'main_train_arms':['b','c','d','e0','e','f','g','h','h0'],
        'updates':800,'effective_batch_size':8,'blur_radius':2.0,
        'inference_ground_truth_allowed':False,'initialization':'same zero-output historical Enhancer',
        'losses':'OCR CE + fixed auxiliary coefficient; no PSU, KD, VF or VQA loss',
        'position_policy':'dynamic row-major post-merger sinusoidal 2D coordinates for G/H/H0',
        'attention_direction':'canonical query, recognition keys and values',
        'deformable':{'width':128,'heads':4,'groups':4,'stride':2,'offset_range':2.,
                      'align_corners':False,'padding_mode':'zeros'},
        'gating':{'c':'predicted sigmoid mask','d':'0.5 + 0.5 * predicted sigmoid mask'}}
for name,payload in [('loss_calibration.json',{'weights':weights,'strategy':'median shared-trunk gradient norm, weighted aux ~25% CE after disposable two-step CE warm-up','rows':norms}),
                     ('training_config.json',config),('correctness_checks.json',checks),
                     ('branch_matrix.json',{'main':config['arms'],'planned_primary':['b-a','c-b','d-c','e-a','f-e','g-f','h-g'],
                                            'controlled':['e-e0','h-h0']})]:
    (WORK/name).write_text(json.dumps(payload,indent=2,ensure_ascii=False,default=float))
print('NB12_CALIBRATION_COMPLETE',weights,flush=True)
