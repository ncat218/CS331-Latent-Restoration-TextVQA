"""One GPU allocation gate: real teacher masks, quality and fixed loss weights."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook11_h200')
INPUT,WORK=PROJECT/'input',PROJECT/'work'
WORK.mkdir(exist_ok=True)
sys.path[:0]=[str(PROJECT/'source'),str(PROJECT)]
from attention11 import teacher_attention
from distill11 import polygon_token_mask,student_teacher_loss,supervised_polygons
from src import checkpoint as CK,qwen_wrap as Q,train_data as TD,train_llm as TL
from src.config import get_config
from src.data_textocr import load_textocr

def write(name,data):
    (WORK/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,default=float),encoding='utf8')
def state_hash(module):
    h=hashlib.sha256()
    for name,t in sorted(module.state_dict().items()):
        h.update(name.encode());h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
def grad_pack(loss,params,retain):
    if loss is None:return None
    values=torch.autograd.grad(loss,params,retain_graph=retain,allow_unused=True)
    return [torch.zeros_like(p,device='cpu') if g is None else g.detach().float().cpu()
            for p,g in zip(params,values)]
def norm(parts):return math.sqrt(sum(float((x*x).sum()) for x in parts))
def cosine(a,b):
    na,nb=norm(a),norm(b)
    return sum(float((x*y).sum()) for x,y in zip(a,b))/(na*nb) if na>0 and nb>0 else float('nan')

cfg=get_config();cfg.paths.input_root,cfg.paths.work_root=str(INPUT),str(WORK)
assert TL.llm_config_hash(cfg)=='8f6e2cb52947fb61'
assert cfg.blur_radius==2. and cfg.enhancer.max_rel_update==.5
old=CK.load_ckpt(str(INPUT/'nb06/no_psu_last.pt'),TL.llm_config_hash(cfg))
assert old['step']==800 and old['arm']=='no_psu' and 'psu' not in old['modules']
train=json.loads((INPUT/'nb06/train_manifest.json').read_text())
history=[json.loads(x) for x in (INPUT/'nb06/train_log.jsonl').read_text().splitlines()]
words,_=load_textocr('train',ann_path=str(INPUT/'textocr_train.json'),return_sizes=True)
pool=[(str(i),int(j)) for i,j in train['pool']]
root=Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
paths={i:str(root/f'{i}.jpg') for i,_ in pool}
base=TD.TrainCropDataset(pool,words,paths,cfg,None,train['area_params'],'stream',False,False,False)
model,processor,info=Q.load_qwen(cfg,max_pixels=Q.GLOBAL_MAX_PIXELS,min_pixels=Q.MIN_PIXELS)
model.eval();assert all(not p.requires_grad for p in model.parameters())
counter=TL.make_counter(processor)
enhancer,_=TL.build_trainables(cfg,'cuda:0')
assert state_hash(enhancer)==old['initial_hash']
params=[p for p in enhancer.parameters() if p.requires_grad]
assert sum(p.numel() for p in params)>0
write('initialization_audit.json',{'historical_hash':old['initial_hash'],'branch_initial_hash':state_hash(enhancer),
    'same':True,'trainable_parameters':sum(p.numel() for p in params),
    'qwen_frozen':True,'precision':info['vram']})
print('NB11_INIT_OK',old['initial_hash'],flush=True)

samples=[]
for index in range(64):
    render=base.render(index,keep_full=True)
    sample=TL.attach_target(TL.make_llm_sample(render,cfg,with_clean=True,with_target=False),counter,cfg)
    assert sample.key==history[index//8]['sample_keys'][index%8]
    assert sample.blur_crop.size==sample.clean_crop.size
    samples.append(sample)

# Teacher quality uses free-running OCR and teacher-forced target statistics.
quality=[]
for index,s in enumerate(samples[:32]):
    clean_pred=TL.generate_text(model,processor,s.clean_crop,cfg,None,'cuda:0')
    raw_pred=TL.generate_text(model,processor,s.blur_crop,cfg,None,'cuda:0')
    inp,n=TL.build_inputs(processor,s.clean_crop,cfg.llm_reader.instruction,s.target_text,'cuda:0')
    rows,tgt=TL.target_rows(inp,n)
    with torch.no_grad():cl=TL.lm_forward(model,inp,rows).float()
    inp2,n2=TL.build_inputs(processor,s.blur_crop,cfg.llm_reader.instruction,s.target_text,'cuda:0')
    rows2,tgt2=TL.target_rows(inp2,n2)
    assert torch.equal(tgt,tgt2)
    with torch.no_grad():bl=TL.lm_forward(model,inp2,rows2).float()
    pc=cl.softmax(-1);pb=bl.softmax(-1)
    quality.append({'sample_key':s.key,'target':s.target_text,'clean_pred':clean_pred,
        'blur_pred':raw_pred,'teacher_ce':float(F.cross_entropy(cl,tgt)),
        'blur_ce':float(F.cross_entropy(bl,tgt2)),
        'teacher_target_probability':float(pc.gather(1,tgt[:,None]).mean()),
        'teacher_entropy':float(-(pc*pc.clamp_min(1e-30).log()).sum(-1).mean()),
        'blur_entropy':float(-(pb*pb.clamp_min(1e-30).log()).sum(-1).mean())})
    if (index+1)%8==0:print('NB11_TEACHER_QUALITY',index+1,flush=True)
clean_scores=TL.score_transcripts([x['clean_pred'] for x in quality],[x['target'] for x in quality])
blur_scores=TL.score_transcripts([x['blur_pred'] for x in quality],[x['target'] for x in quality])
write('teacher_quality_audit.json',{'n':32,'clean_capped_macro_cer':clean_scores['cer_crop'],
    'blur_capped_macro_cer':blur_scores['cer_crop'],
    'mean_teacher_ce':float(np.mean([x['teacher_ce'] for x in quality])),
    'mean_blur_ce':float(np.mean([x['blur_ce'] for x in quality])),
    'mean_teacher_target_probability':float(np.mean([x['teacher_target_probability'] for x in quality])),
    'mean_teacher_entropy':float(np.mean([x['teacher_entropy'] for x in quality])),
    'mean_blur_entropy':float(np.mean([x['blur_entropy'] for x in quality])),
    'changed_predictions':sum(x['clean_pred']!=x['blur_pred'] for x in quality),
    'samples':quality})

# Source-level extraction must also agree numerically with the original SDPA teacher.
diagnostics=[];raw_checks=[]
gallery=WORK/'mask_comparison_gallery';gallery.mkdir(exist_ok=True)
for index,s in enumerate(samples):
    bundle=teacher_attention(model,processor,s.clean_crop,s.target_text,cfg,'cuda:0')
    assert bundle['logits'].shape[0]==bundle['target_ids'].numel()
    assert bundle['visual_positions'].numel()==s.merged_hw[0]*s.merged_hw[1]
    eligible=supervised_polygons(words[s.image_id],s)
    poly,poly_stats=polygon_token_mask(eligible,s.crop_box,s.clean_crop.size,s.merged_hw)
    if index<12:
        s.clean_crop.save(gallery/f'{index:02d}_clean.png')
        s.blur_crop.save(gallery/f'{index:02d}_blur.png')
        Image.fromarray(np.uint8(poly.reshape(s.merged_hw)*255),'L').resize(
            s.clean_crop.size,Image.Resampling.NEAREST).save(gallery/f'{index:02d}_polygon.png')
        for candidate_name,candidate in bundle['candidates'].items():
            array=candidate['mask'].cpu().numpy().reshape(s.merged_hw)
            Image.fromarray(np.uint8(array*255),'L').resize(
                s.clean_crop.size,Image.Resampling.NEAREST).save(
                gallery/f'{index:02d}_attention_{candidate_name}.png')
    for rule,item in bundle['candidates'].items():
        m=item['mask'].cpu().numpy()
        assert len(m)==len(poly) and np.isfinite(m).all()
        weighted=float(np.dot(m,poly)/max(float(m.sum()),1e-8))
        baseline=float(poly.mean())
        diagnostics.append({'sample_key':s.key,'candidate':rule,
            'raw_roi_attention_mass':item['raw_roi_mass'],'mask_mean':float(m.mean()),
            'mask_std':float(m.std()),'mask_coverage':item['coverage'],
            'polygon_coverage':baseline,'text_region_enrichment':weighted/max(baseline,1e-8),
            'attention_polygon_overlap':float(np.minimum(m,poly).sum()/max(np.maximum(m,poly).sum(),1e-8)),
            'near_uniform':bool(m.std()<.03),'valid':bool(item['raw_roi_mass']>0 and np.isfinite(m).all())})
    if index<4:
        inp,n=TL.build_inputs(processor,s.clean_crop,cfg.llm_reader.instruction,s.target_text,'cuda:0')
        rows,tgt=TL.target_rows(inp,n)
        with torch.no_grad():sdpa=TL.lm_forward(model,inp,rows).float()
        eager=bundle['logits'].float()
        raw_checks.append({'sample_key':s.key,'max_abs_logit_diff':float((sdpa-eager).abs().max()),
            'mean_abs_logit_diff':float((sdpa-eager).abs().mean()),
            'ce_diff':float(abs(F.cross_entropy(sdpa,tgt)-F.cross_entropy(eager,tgt))),
            'top1_agreement':float((sdpa.argmax(-1)==eager.argmax(-1)).float().mean())})
    if (index+1)%8==0:print('NB11_ATTENTION_DIAGNOSTIC',index+1,flush=True)
assert all(x['ce_diff']<.05 and x['top1_agreement']>.95 for x in raw_checks),raw_checks
with (WORK/'attention_layer_diagnostics.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=list(diagnostics[0]));w.writeheader();w.writerows(diagnostics)
summary={}
for name in ('middle','late','middle_late'):
    subset=[x for x in diagnostics if x['candidate']==name]
    summary[name]={'valid_rate':float(np.mean([x['valid'] for x in subset])),
        'median_raw_mass':float(np.median([x['raw_roi_attention_mass'] for x in subset])),
        'median_enrichment':float(np.median([x['text_region_enrichment'] for x in subset])),
        'near_uniform_rate':float(np.mean([x['near_uniform'] for x in subset]))}
eligible=[name for name,x in summary.items() if x['valid_rate']>=.95]
assert eligible,'No numerically valid attention aggregation rule'
rule=max(eligible,key=lambda name:(summary[name]['median_enrichment'],
                                   -int(name=='middle_late')))
config={'rule':rule,'normalization':'divide by within-ROI maximum',
    'queries':'OCR target prediction rows excluding EOS',
    'keys':'clean ROI image tokens only','heads':'mean','queries_aggregation':'max',
    'layer_groups':'middle / late / mean middle+late',
    'layer_indices':bundle['layer_indices'],'selection_cohort':'first 64 Notebook 06 OCR train presentations',
    'selection_criterion':'highest median text-region enrichment among >=95% numerically valid candidates; no TextVQA results'}
write('attention_mask_config.json',config)
write('attention_mask_validation.json',{'candidate_summary':summary,
    'eager_vs_original_teacher':raw_checks,'selected_rule':rule,'n_samples':64,
    'polygon_overlap_is_diagnostic_not_ground_truth':True})
write('polygon_mask_validation.json',json.loads((WORK/'mask_validation.json').read_text()))
print('NB11_ATTENTION_RULE',rule,summary[rule],flush=True)

# Gradients on four 8-sample effective batches; no optimizer update.
batch_grads=[];calibration_rows=[]
for batch in range(4):
    accum={tag:[torch.zeros_like(p,device='cpu',dtype=torch.float32) for p in params]
           for tag in ('ce','kd','attention','polygon')}
    valid={'attention':0,'polygon':0}
    for index in range(batch*8,(batch+1)*8):
        s=samples[index]
        out=student_teacher_loss(model,processor,enhancer,s,words[s.image_id],cfg,'cuda:0',
                                 0.,0.,mask_mode='both',attention_rule=rule)
        losses=[('ce',out['ce']),('kd',out['kd']),('attention',out['vf']),('polygon',out['vf_polygon'])]
        nonnull=[tag for tag,value in losses if value is not None]
        for tag,value in losses:
            if value is None:continue
            parts=grad_pack(value,params,retain=(tag!=nonnull[-1]))
            for target,part in zip(accum[tag],parts):target.add_(part/8)
            if tag in valid:valid[tag]+=1
        calibration_rows.append({'sample_key':s.key,'ce':float(out['ce']),
            'kd':float(out['kd']),'attention_vf':float(out['vf']) if out['vf'] is not None else None,
            'polygon_vf':float(out['vf_polygon']) if out['vf_polygon'] is not None else None,
            'attention_support':out['mask']['support_tokens'],
            'polygon_support':out['mask'].get('polygon',{}).get('support_tokens')})
        print('NB11_CAL_SAMPLE',index+1,flush=True)
    norms={tag:norm(parts) for tag,parts in accum.items()}
    assert norms['ce']>0 and norms['kd']>0 and valid['attention']>=4 and valid['polygon']>=4
    batch_grads.append({'batch':batch,'norms':norms,
        'cosines':{'ce_kd':cosine(accum['ce'],accum['kd']),
            'ce_attention':cosine(accum['ce'],accum['attention']),
            'ce_polygon':cosine(accum['ce'],accum['polygon']),
            'attention_polygon':cosine(accum['attention'],accum['polygon'])},'valid':valid})
med={tag:float(np.median([row['norms'][tag] for row in batch_grads]))
     for tag in ('ce','kd','attention','polygon')}
assert all(math.isfinite(v) and v>1e-9 for v in med.values()),med
lambda_k=.5*med['ce']/med['kd']
ratio=med['attention']/med['polygon']
if .5<=ratio<=2.:
    shared=.25*med['ce']/float(np.median([med['attention'],med['polygon']]))
    lambda_attn=lambda_poly=shared;strategy='shared'
else:
    lambda_attn=.25*med['ce']/med['attention']
    lambda_poly=.25*med['ce']/med['polygon']
    strategy='separate_due_to_gradient_scale'
weights={'lambda_k':lambda_k,'lambda_attention':lambda_attn,'lambda_polygon':lambda_poly}
assert all(math.isfinite(v) and 1e-7<v<100. for v in weights.values()),weights
write('loss_calibration.json',{'weights':weights,'strategy':strategy,
    'median_unweighted_grad_norms':med,'effective_batches':batch_grads,
    'sample_losses':calibration_rows,
    'weighted_ratios':{'kd_to_ce':lambda_k*med['kd']/med['ce'],
        'attention_to_ce':lambda_attn*med['attention']/med['ce'],
        'polygon_to_ce':lambda_poly*med['polygon']/med['ce']},
    'no_optimizer_updates':True,'calibration_only':True})
write('training_config.json',{'architecture':'Full Enhancer','reference':'Notebook 06 no_psu step 800',
    'branches':{'b':'OCR CE + token KD','c':'OCR CE + token KD + teacher attention VF',
                'd':'OCR CE + token KD + TextOCR polygon VF'},
    'optimizer':'Notebook 06 AdamW','learning_rate':cfg.llm_reader.lr,
    'weight_decay':cfg.llm_reader.weight_decay,'warmup_steps':cfg.llm_reader.warmup_steps,
    'updates_per_branch':800,'effective_batch':8,'blur_radius':2.0,
    'kd_temperature':4.0,'loss_weights':weights,'attention_rule':rule,
    'psu':False,'vqa_loss':False,'semantic_contrastive':False,
    'residual_scale':1.0,'residual_cap':cfg.enhancer.max_rel_update,
    'vision_dtype':'fp32','llm_dtype':'fp16','ocr_holdout_selection':'minimum capped macro CER every 100 steps'})
write('correctness_checks.json',{'initialization_matched':True,'qwen_frozen':True,
    'attention_teacher_logits_agree_with_sdpa':True,'attention_submatrix_real':True,
    'polygon_geometry_cpu_preflight':True,'kd_identical_logits_cpu_test':True,
    'vf_identity_empty_mask_cpu_test':True,'calibration_finite':True,
    'teacher_quality_not_used_for_sample_filtering':True})
print('NB11_CALIBRATION_COMPLETE',weights,flush=True)
