"""Resumable, matched-order 800-update CAM-inspired branch training."""
from __future__ import annotations

import hashlib
import json
import math
import os
import time

import torch

from context12 import PROJECT,INPUT,WORK,FONT,load_context,sample_at
from cam12 import CamEnhancer
from objective12 import micro_objective
from targets12 import N_CLASSES
from src import checkpoint as CK,train_llm as TL

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def write(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=float))
def append(path,obj):
    with path.open('a',encoding='utf8') as f:f.write(json.dumps(obj,ensure_ascii=False,default=float)+'\n')
def state_hash(module):
    h=hashlib.sha256()
    for name,value in sorted(module.state_dict().items()):
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

cfg_pre=load_context(False)['cfg']
cal=json.loads((WORK/'loss_calibration.json').read_text())
plan=json.loads((WORK/'training_config.json').read_text())
assert plan['updates']==800 and plan['effective_batch_size']==8
source=[PROJECT/p for p in ('train12.py','cam12.py','targets12.py','losses12.py','objective12.py','context12.py',
                           'source/src/enhancer.py','source/src/train_llm.py','source/src/qwen_wrap.py',
                           'source/src/train_data.py','source/src/blur.py')]
inputs=[INPUT/p for p in ('nb06/train_manifest.json','nb06/holdout_manifest.json','nb06/train_log.jsonl',
                         'nb06/no_psu_last.pt','textocr_train.json')]
controls=[WORK/p for p in ('glyph_vocabulary.json','glyph_target_audit.json','mask_geometry_audit.json',
                           'loss_calibration.json','training_config.json','branch_matrix.json')]
fingerprints={str(p.relative_to(PROJECT)):sha(p) for p in source+inputs+controls}
run_hash=hashlib.sha256(json.dumps(fingerprints,sort_keys=True).encode()).hexdigest()
lock=WORK/'training_run_lock.json'
payload={'run_hash':run_hash,'fingerprints':fingerprints}
if lock.exists():assert json.loads(lock.read_text())==payload
else:write(lock,payload)
recovery_sha=sha(PROJECT/'train12_recovery.py')
recovery_manifest={'original_run_hash':run_hash,'recovery_source_sha256':recovery_sha,
    'failed_job_id':202654,'policy':'On AMP nonfinite gradient, let GradScaler skip the optimizer update, lower its scale and retry the identical eight samples without advancing step or scheduler; maximum eight retries.',
    'completed_original_arms':['b','c'],'restart_arm':'d','restart_checkpoint_step':0}
recovery_lock=WORK/'training_recovery_manifest.json'
if recovery_lock.exists():assert json.loads(recovery_lock.read_text())==recovery_manifest
else:write(recovery_lock,recovery_manifest)

ctx=load_context();cfg=ctx['cfg'];model=ctx['model'];processor=ctx['processor']
assert all(not p.requires_grad for p in model.parameters())
(WORK/'training_logs').mkdir(exist_ok=True)
torch.manual_seed(cfg.seed)
initial=CamEnhancer(cfg,'b',N_CLASSES)
assert state_hash(initial.base)==ctx['ref']['initial_hash']
initial_hash=state_hash(initial.base)
del initial
write(WORK/'initialization_audit.json',{'historical_nb06_hash':ctx['ref']['initial_hash'],
                                        'nb12_shared_hash':initial_hash,'same':True})

arms=('b','c','d','e0','e','f','g','h','h0')
def coefficient(arm):return cal['weights']['lambda_binary' if arm in 'bcd' else 'lambda_glyph']

def train_update(net,opt,scheduler,scaler,samples,lam):
    opt.zero_grad(set_to_none=True)
    sums={'ce':0.,'aux':0.,'total':0.,'residual_ratio':0.,'cap_fraction':0.}
    reasons={};scale_before=float(scaler.get_scale())
    for sample in samples:
        result=micro_objective(model,processor,net,sample,ctx['words'][sample.image_id],cfg,
                               'cuda:0',FONT,lam)
        scaler.scale(result['total']/len(samples)).backward()
        for key in sums:sums[key]+=float(result[key].detach() if torch.is_tensor(result[key]) else result[key])
        target=result['target_info']['target_kind']
        reasons[target]=reasons.get(target,0)+1
    scaler.unscale_(opt)
    grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),cfg.llm_reader.grad_clip))
    scaler.step(opt);scaler.update()
    skipped=scaler.get_scale()<scale_before
    if not math.isfinite(grad) and not skipped:
        raise FloatingPointError('Nonfinite gradient without AMP scale reduction')
    if not skipped:scheduler.step()
    return {'ce':sums['ce']/len(samples),'aux':sums['aux']/len(samples),
            'weighted_aux':lam*sums['aux']/len(samples),'total':sums['total']/len(samples),
            'residual_ratio':sums['residual_ratio']/len(samples),
            'cap_fraction':sums['cap_fraction']/len(samples),
            'target_kinds':reasons,'grad_norm':grad,'loss_scale':scale_before,
            'skipped':bool(skipped),'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9}

# Live small-set gradient gate on disposable network; never contributes to main state.
for arm in arms:
    torch.manual_seed(cfg.seed)
    net=CamEnhancer(cfg,arm,N_CLASSES).to('cuda:0')
    assert state_hash(net.base)==initial_hash
    opt,scheduler=TL.build_optimizer(cfg,net,None,2,warmup=0,constant=True)
    scaler=TL.make_scaler(cfg,'cuda:0')
    before=state_hash(net)
    gate=train_update(net,opt,scheduler,scaler,[sample_at(ctx,0),sample_at(ctx,1)],coefficient(arm))
    assert state_hash(net)!=before and math.isfinite(gate['total']) and not gate['skipped']
    append(WORK/'small_set_gates.jsonl',{'arm':arm,**gate})
    del net,opt,scheduler,scaler
    torch.cuda.empty_cache()
print('NB12_SMALL_SET_GATES_PASSED',flush=True)

for arm in arms:
    torch.manual_seed(cfg.seed)
    net=CamEnhancer(cfg,arm,N_CLASSES).to('cuda:0')
    assert state_hash(net.base)==initial_hash
    opt,scheduler=TL.build_optimizer(cfg,net,None,800)
    scaler=TL.make_scaler(cfg,'cuda:0')
    directory=WORK/'checkpoints'/arm;directory.mkdir(parents=True,exist_ok=True)
    step=0;best=float('inf');train_rows=[];eval_rows=[]
    if (directory/'last.pt').exists():
        saved=CK.load_ckpt(str(directory/'last.pt'),TL.llm_config_hash(cfg))
        assert saved['run_hash']==run_hash and saved['arm']==arm and saved['initial_hash']==initial_hash
        if 'recovery_source_sha256' in saved:
            assert saved['recovery_source_sha256']==recovery_sha
        TL.load_llm_state(saved,net,None,opt,scheduler,scaler)
        step=int(saved['step']);best=float(saved['best_holdout_metric'])
        train_rows=saved['history']['train'];eval_rows=saved['history']['eval']
        assert len(train_rows)==step
        print('NB12_RESUME',arm,step,flush=True)
    lam=coefficient(arm)
    def save(name,full):
        if full:
            state=TL.make_llm_state(cfg,net,None,opt,scheduler,scaler,step,best,
                                    {'train':train_rows,'eval':eval_rows})
        else:
            state={'step':step,'best_holdout_metric':best,'config_hash':TL.llm_config_hash(cfg),
                   'rng':CK.capture_rng(),'modules':{'enhancer':net.state_dict()},
                   'optimizers':{},'scheduler':{},'history':{'eval':eval_rows},
                   'compact_weights_only':True}
        state.update(arm=arm,run_hash=run_hash,initial_hash=initial_hash,
                     lambda_aux=lam,architecture=arm,
                     recovery_source_sha256=recovery_sha)
        CK.save_ckpt(state,str(directory/name))
    if step==0:
        save('step_0.pt',False);save('last.pt',True)
    began=time.monotonic()
    while step<800:
        samples=[sample_at(ctx,step*8+i) for i in range(8)]
        started=time.monotonic()
        retries=0
        while True:
            result=train_update(net,opt,scheduler,scaler,samples,lam)
            if not result['skipped']:break
            retries+=1
            append(WORK/'training_recovery_events.jsonl',
                   {'arm':arm,'attempted_step':step+1,'retry':retries,
                    'sample_keys':[s.key for s in samples],
                    'old_loss_scale':result['loss_scale'],
                    'new_loss_scale':float(scaler.get_scale()),
                    'grad_norm':str(result['grad_norm'])})
            print('NB12_AMP_RETRY',arm,step+1,retries,
                  result['loss_scale'],scaler.get_scale(),flush=True)
            if retries>=8:
                raise RuntimeError(f'Eight AMP retries failed at {arm} step {step+1}; checkpoint remains at {step}')
        step+=1
        row={'step':step,'sample_keys':[s.key for s in samples],
             'seconds':time.monotonic()-started,**result}
        train_rows.append(row);append(WORK/f'training_logs/{arm}.jsonl',row)
        if step%100==0:
            score=TL.eval_reader(model,processor,ctx['hold_samples'],cfg,'cuda:0',ctx['counter'],'main',net)
            metric=float(score['cer_crop']);assert math.isfinite(metric)
            record={'step':step,'cer_crop':metric,'corpus_cer':float(score['cer']),
                    'word_accuracy':float(score['word_acc']),'teacher_forced_ce':float(score['tf_loss'])}
            eval_rows.append(record);append(WORK/f'training_logs/{arm}_holdout.jsonl',record)
            save(f'step_{step}.pt',False)
            if metric<best:
                best=metric;save('best.pt',False)
            save('last.pt',True)
            # Keep the requested step-0, 300, 800, best and last; optional
            # intermediate weights may be archived externally if quota is low.
        if step%10==0:
            print('NB12_TRAIN',arm,step,'ce',round(result['ce'],4),
                  'aux',round(result['aux'],4),'minutes',round((time.monotonic()-began)/60,1),flush=True)
    assert (directory/'step_800.pt').is_file() and (directory/'best.pt').is_file()
    print('NB12_BRANCH_COMPLETE',arm,flush=True)
    del net,opt,scheduler,scaler
    torch.cuda.empty_cache()
print('NB12_TRAINING_COMPLETE',flush=True)
