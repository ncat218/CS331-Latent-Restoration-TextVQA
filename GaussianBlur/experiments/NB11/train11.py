"""Resumable matched 800-update OCR+KD training for branches B/C/D."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

PROJECT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook11_h200')
INPUT,WORK=PROJECT/'input',PROJECT/'work'
sys.path[:0]=[str(PROJECT/'source'),str(PROJECT)]
from distill11 import student_teacher_loss
from src import checkpoint as CK,qwen_wrap as Q,train_data as TD,train_llm as TL
from src.config import get_config
from src.data_textocr import load_textocr

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def state_hash(module):
    h=hashlib.sha256()
    for name,t in sorted(module.state_dict().items()):
        h.update(name.encode());h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
def write(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,default=float),encoding='utf8')
def append(path,row):
    with path.open('a',encoding='utf8') as f:
        f.write(json.dumps(row,ensure_ascii=False,default=float)+'\n');f.flush()

cfg=get_config();cfg.paths.input_root,cfg.paths.work_root=str(INPUT),str(WORK)
assert TL.llm_config_hash(cfg)=='8f6e2cb52947fb61'
old=CK.load_ckpt(str(INPUT/'nb06/no_psu_last.pt'),TL.llm_config_hash(cfg))
assert old['step']==800 and old['arm']=='no_psu' and 'psu' not in old['modules']
cal=json.loads((WORK/'loss_calibration.json').read_text())
attn=json.loads((WORK/'attention_mask_config.json').read_text())
weights=cal['weights'];rule=attn['rule']
train=json.loads((INPUT/'nb06/train_manifest.json').read_text())
hold_manifest=json.loads((INPUT/'nb06/holdout_manifest.json').read_text())
history=[json.loads(x) for x in (INPUT/'nb06/train_log.jsonl').read_text().splitlines()]
assert len(history)==800
words,_=load_textocr('train',ann_path=str(INPUT/'textocr_train.json'),return_sizes=True)
pool=[(str(i),int(j)) for i,j in train['pool']]
held=[(str(i),int(j)) for i,j in hold_manifest['entries']]
root=Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
paths={i:str(root/f'{i}.jpg') for i,_ in pool+held}
assert all(Path(p).is_file() for p in paths.values())
base=TD.TrainCropDataset(pool,words,paths,cfg,None,train['area_params'],'stream',False,False,False)
hold_base=TD.TrainCropDataset(held,words,paths,cfg,None,train['area_params'],'fixed',False,False,False)

source_paths=[PROJECT/p for p in ('train11.py','distill11.py','attention11.py',
    'source/src/enhancer.py','source/src/qwen_wrap.py','source/src/train_llm.py',
    'source/src/train_data.py','source/src/blur.py','source/src/config.py')]
input_paths=[INPUT/p for p in ('nb06/train_manifest.json','nb06/holdout_manifest.json',
    'nb06/train_log.jsonl','nb06/no_psu_last.pt','textocr_train.json')]
work_paths=[WORK/p for p in ('loss_calibration.json','attention_mask_config.json')]
fingerprints={str(p.relative_to(PROJECT)):sha(p) for p in source_paths+input_paths+work_paths}
run_hash=hashlib.sha256(json.dumps(fingerprints,sort_keys=True).encode()).hexdigest()
lock=WORK/'training_run_lock.json'
payload={'run_hash':run_hash,'fingerprints':fingerprints}
if lock.exists():assert json.loads(lock.read_text())==payload
else:write(lock,payload)

model,processor,info=Q.load_qwen(cfg,max_pixels=Q.GLOBAL_MAX_PIXELS,min_pixels=Q.MIN_PIXELS)
model.eval();assert all(not p.requires_grad for p in model.parameters())
counter=TL.make_counter(processor)
hold=[TL.attach_target(TL.make_llm_sample(hold_base.render(i),cfg,with_clean=True,with_target=False),counter,cfg)
      for i in range(150)]
initial,_=TL.build_trainables(cfg,'cpu')
assert state_hash(initial)==old['initial_hash']
del initial

def sample_at(index):
    s=TL.attach_target(TL.make_llm_sample(base.render(index),cfg,with_clean=True,with_target=False),counter,cfg)
    assert s.key==history[index//8]['sample_keys'][index%8]
    assert s.clean_crop is not None and s.blur_crop.size==s.clean_crop.size
    return s

arms={'b':('none',weights['lambda_k'],0.),
      'c':('attention',weights['lambda_k'],weights['lambda_attention']),
      'd':('polygon',weights['lambda_k'],weights['lambda_polygon'])}

def update(enhancer,optimizer,scheduler,scaler,samples,mode,lam_k,lam_v):
    optimizer.zero_grad(set_to_none=True)
    totals={'ce':0.,'kd':0.,'vf':0.,'total':0.,'residual_ratio':0.,
            'valid_vf':0,'skipped_vf':0,'raw_roi_attention_mass':0.,
            'mask_coverage':0.,'valid_channels':0,'nonfinite_loss':0}
    reasons={}
    scale_before=float(scaler.get_scale())
    for s in samples:
        out=student_teacher_loss(model,processor,enhancer,s,words[s.image_id],cfg,'cuda:0',
                                 lam_k,lam_v,mask_mode=mode,attention_rule=rule)
        if not torch.isfinite(out['total']):
            totals['nonfinite_loss']+=1
            raise FloatingPointError(f'Nonfinite loss on {s.key}')
        scaler.scale(out['total']/len(samples)).backward()
        for key in ('ce','kd','total'):totals[key]+=float(out[key].detach())
        totals['residual_ratio']+=out['residual_ratio']
        if out['vf'] is not None:
            totals['vf']+=float(out['vf'].detach());totals['valid_vf']+=1
            totals['mask_coverage']+=out['mask'].get('text_token_coverage',0.)
            totals['valid_channels']+=out['mask'].get('valid_channels',0)
            totals['raw_roi_attention_mass']+=out['mask'].get('raw_roi_attention_mass',0.)
        elif mode!='none':
            totals['skipped_vf']+=1
            reason=out['mask'].get('reason','unknown')
            reasons[reason]=reasons.get(reason,0)+1
    scaler.unscale_(optimizer)
    gn=float(torch.nn.utils.clip_grad_norm_(enhancer.parameters(),cfg.llm_reader.grad_clip))
    skipped=not math.isfinite(gn)
    scaler.step(optimizer);scaler.update();scheduler.step()
    n=len(samples)
    return {'ce':totals['ce']/n,'kd':totals['kd']/n,
        'vf':totals['vf']/max(totals['valid_vf'],1),'total':totals['total']/n,
        'weighted_kd':lam_k*totals['kd']/n,
        'weighted_vf':lam_v*totals['vf']/n,
        'residual_ratio':totals['residual_ratio']/n,
        'valid_vf':totals['valid_vf'],'skipped_vf':totals['skipped_vf'],
        'vf_skip_reasons':reasons,'raw_roi_attention_mass':totals['raw_roi_attention_mass']/max(totals['valid_vf'],1),
        'mask_coverage':totals['mask_coverage']/max(totals['valid_vf'],1),
        'valid_channels':totals['valid_channels']/max(totals['valid_vf'],1),
        'nonfinite_loss':totals['nonfinite_loss'],'grad_norm':gn,'skipped':int(skipped),
        'loss_scale':scale_before,'lr':optimizer.param_groups[0]['lr'],
        'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9}

# One short learning probe per branch, then reconstruct the initial state.
gate={}
probe_samples=[sample_at(0),sample_at(1)]
for arm,(mode,lam_k,lam_v) in arms.items():
    enhancer,_=TL.build_trainables(cfg,'cuda:0')
    optimizer,scheduler=TL.build_optimizer(cfg,enhancer,None,3,warmup=0,constant=True)
    scaler=TL.make_scaler(cfg,'cuda:0')
    before=state_hash(enhancer)
    stats=[]
    for _ in range(2):stats.append(update(enhancer,optimizer,scheduler,scaler,
                                           probe_samples,mode,lam_k,lam_v))
    gate[arm]={'weights_changed':state_hash(enhancer)!=before,
               'finite':all(math.isfinite(x['total']) and not x['skipped'] for x in stats),
               'probe_steps':stats}
    assert gate[arm]['weights_changed'] and gate[arm]['finite']
    del enhancer,optimizer,scheduler,scaler
    torch.cuda.empty_cache()
write(WORK/'small_set_gate.json',gate)
print('NB11_SMALL_SET_GATES_PASSED',flush=True)

for arm,(mode,lam_k,lam_v) in arms.items():
    enhancer,_=TL.build_trainables(cfg,'cuda:0')
    assert state_hash(enhancer)==old['initial_hash']
    optimizer,scheduler=TL.build_optimizer(cfg,enhancer,None,800)
    scaler=TL.make_scaler(cfg,'cuda:0')
    assert {id(p) for group in optimizer.param_groups for p in group['params']}=={id(p) for p in enhancer.parameters()}
    directory=WORK/'checkpoints'/arm;directory.mkdir(parents=True,exist_ok=True)
    step=0;best=float('inf');train_rows=[];eval_rows=[]
    if (directory/'last.pt').is_file():
        saved=CK.load_ckpt(str(directory/'last.pt'),TL.llm_config_hash(cfg))
        assert saved['run_hash']==run_hash and saved['arm']==arm and saved['initial_hash']==old['initial_hash']
        TL.load_llm_state(saved,enhancer,None,optimizer,scheduler,scaler)
        step=int(saved['step']);best=float(saved['best_holdout_metric'])
        train_rows=saved['history']['train'];eval_rows=saved['history']['eval']
        assert len(train_rows)==step
        print('NB11_RESUME',arm,step,flush=True)
    def save(name):
        state=TL.make_llm_state(cfg,enhancer,None,optimizer,scheduler,scaler,step,best,
                                {'train':train_rows,'eval':eval_rows})
        state.update(arm=arm,run_hash=run_hash,initial_hash=old['initial_hash'],
                     lambda_k=lam_k,lambda_v=lam_v,mask_mode=mode,attention_rule=rule)
        CK.save_ckpt(state,str(directory/name))
    if step==0:save('step_0.pt');save('last.pt')
    began=time.monotonic()
    while step<800:
        samples=[sample_at(step*8+i) for i in range(8)]
        scheduler_before=scheduler.state_dict()
        lr_before=[g['lr'] for g in optimizer.param_groups]
        retry=0;start=time.monotonic()
        while True:
            stats=update(enhancer,optimizer,scheduler,scaler,samples,mode,lam_k,lam_v)
            if not stats['skipped']:break
            scheduler.load_state_dict(scheduler_before)
            for group,lr in zip(optimizer.param_groups,lr_before):group['lr']=lr
            retry+=1
            print('NB11_OVERFLOW_RETRY',arm,step+1,retry,stats['loss_scale'],scaler.get_scale(),flush=True)
            if retry>=5 or scaler.get_scale()>=stats['loss_scale']:
                raise RuntimeError(f'Unrecoverable gradient overflow {arm} step {step+1}')
        step+=1
        row={'step':step,'sample_keys':[s.key for s in samples],
             'seconds':time.monotonic()-start,'overflow_retries':retry,**stats}
        train_rows.append(row);append(WORK/f'branch_{arm}_training_logs.jsonl',row)
        if arm=='b':
            for offset,s in enumerate(samples):
                append(WORK/'train_manifest.jsonl',{'presentation_index':(step-1)*8+offset,
                    'image_id':s.image_id,'sample_key':s.key,'crop_box':list(s.crop_box),
                    'target_text':s.target_text,'blur_radius':2.0,
                    'source_image_path':paths[s.image_id]})
        if step%100==0:
            score=TL.eval_reader(model,processor,hold,cfg,'cuda:0',counter,'main',enhancer)
            metric=float(score['cer_crop']);assert math.isfinite(metric)
            record={'step':step,'cer_crop':metric,'corpus_cer':float(score['cer']),
                    'word_accuracy':float(score['word_acc']),'teacher_forced_ce':float(score['tf_loss'])}
            eval_rows.append(record);append(WORK/f'branch_{arm}_holdout.jsonl',record)
            if metric<best:
                best=metric;save('best.pt')
            save(f'step_{step}.pt');save('last.pt')
        if step%10==0:
            print('NB11_TRAIN',arm,step,'ce',round(stats['ce'],4),
                  'kd',round(stats['kd'],4),'vf',round(stats['vf'],4),
                  'elapsed_min',round((time.monotonic()-began)/60,1),flush=True)
    assert (directory/'step_800.pt').is_file() and (directory/'best.pt').is_file()
    if arm=='b':
        latest={}
        for line in (WORK/'train_manifest.jsonl').read_text().splitlines():
            item=json.loads(line);latest[item['presentation_index']]=item
        assert len(latest)==6400
        write(WORK/'train_manifest.json',{'origin':'Notebook 06 train manifest and sample order',
            'origin_manifest_sha256':sha(INPUT/'nb06/train_manifest.json'),
            'preprocessing':'GaussianBlur(radius=2) on original full RGB image before crop',
            'presentations':[latest[i] for i in range(6400)]})
    print('NB11_BRANCH_COMPLETE',arm,flush=True)
    del enhancer,optimizer,scheduler,scaler
    torch.cuda.empty_cache()
print('NB11_TRAINING_COMPLETE',flush=True)
