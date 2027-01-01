"""Notebook 13b: matched VQA-only FiLM and image-conditioned control.

Both receive the same eight question-bearing samples on each of 800 updates.
No OCR microbatch or localization target enters the optimizer. OCR is evaluated later.
"""
from __future__ import annotations
import hashlib,json,math,random,time
import numpy as np
import torch
from common13b import P,I,MODEL_PATH,preflight,sample,write,sha
from film13b import ConditionedEnhancer,question_embedding
from src import checkpoint as CK,qwen_wrap as Q,train_llm as TL,joint07 as J

def append(path,row):
 with path.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False,default=float)+'\n');f.flush()
def state_hash(module):
 h=hashlib.sha256()
 for k,v in sorted(module.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()

cfg,c,reference,train,val,schedule,geometry,manifest,run_hash=preflight()
assert c['arms']==['film','control'] and c['microbatch_ocr']==0 and c['microbatch_vqa']==8
assert c['ocr_weight']==0 and c['vqa_weight']==1 and c['updates_per_arm']==800
assert cfg.decoding.do_sample is False and cfg.decoding.num_beams==1
assert len(schedule)==6400
random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed']);torch.cuda.manual_seed_all(c['seed'])
vqa=[sample(z,geometry) for z in schedule];validation=[sample(z,geometry) for z in val]
model,processor,info=Q.load_qwen(cfg,model_id=str(MODEL_PATH),max_pixels=Q.GLOBAL_MAX_PIXELS,min_pixels=Q.MIN_PIXELS)
model.eval();assert all(not p.requires_grad for p in model.parameters())
assert model.get_input_embeddings().weight.shape[1]==cfg.enhancer.d_model
q1=question_embedding(model,processor,train[0]['question']);q2=question_embedding(model,processor,train[1]['question'])
assert q1.shape==q2.shape==(cfg.enhancer.d_model,) and not torch.equal(q1,q2)
qwen_before=(model.get_input_embeddings().weight[0].detach().clone(),next(Q.get_visual(model).parameters()).detach().flatten()[:1000].clone())
write(P/'results/conditioning_precheck.json',{'question_embeddings_differ':True,'question_embedding_dim':int(q1.numel()),
 'qwen_frozen':True,'vqa_train_unique':len(train),'vqa_validation_unique':len(val),
 'vqa_microbatch_per_update':8,'ocr_training_samples':0,'qwen_model':info['model_id'],'initial_gpu_vram':info['vram']})

def bind(adapter,question):
 if adapter.arm=='film':adapter.set_question(question_embedding(model,processor,question))
 else:adapter.set_question(None)

def validate(adapter):
 adapter.eval();vals=[]
 with torch.no_grad():
  for s in validation:
   bind(adapter,s.question)
   out=J.vqa_micro_loss(model,processor,adapter,None,s,cfg,'cuda:0')
   vals.append(float(out['ce']))
 adapter.train();return sum(vals)/len(vals)

ref=ConditionedEnhancer(cfg,'film').base
ref.load_state_dict(reference['modules']['enhancer'],strict=True)
ref_hash=state_hash(ref);del ref
param_count=sum(x.numel() for x in ConditionedEnhancer(cfg,'film').trainable())
assert param_count==sum(x.numel() for x in ConditionedEnhancer(cfg,'control').trainable())==2102272
write(P/'results/initialization.json',{'checkpoint_sha256':sha(I/'nb06/no_psu_best.pt'),
 'baseline_step':300,'reference_enhancer_state_hash':ref_hash,
 'question_embeddings_differ':True,'trainable_parameters_per_arm':param_count,'run_hash':run_hash})

for arm in c['arms']:
 torch.manual_seed(c['seed']);torch.cuda.manual_seed_all(c['seed'])
 adapter=ConditionedEnhancer(cfg,arm).to('cuda:0')
 adapter.base.load_state_dict(reference['modules']['enhancer'],strict=True)
 assert state_hash(adapter.base)==ref_hash and all(not p.requires_grad for p in adapter.base.parameters())
 params=adapter.trainable();assert len(params)==4 and all(p.requires_grad for p in params)
 opt=torch.optim.AdamW(params,lr=c['learning_rate'],weight_decay=c['weight_decay'])
 assert {id(p) for group in opt.param_groups for p in group['params']}=={id(p) for p in params}
 sched=torch.optim.lr_scheduler.LambdaLR(opt,TL.lr_lambda(c['warmup_steps'],c['updates_per_arm']))
 scaler=TL.make_scaler(cfg,'cuda:0')
 directory=P/'checkpoints'/arm;directory.mkdir(parents=True,exist_ok=True)
 last=directory/'last.pt';log=P/'logs'/(arm+'_train.jsonl');vlog=P/'logs'/(arm+'_validation.jsonl')
 step=0;best=float('inf');best_step=None
 if last.exists():
  saved=CK.load_ckpt(str(last),run_hash)
  assert saved['arm']==arm and saved['run_hash']==run_hash and saved['reference_sha256']==c['baseline_sha256']
  assert saved['ocr_training_samples']==0 and saved['vqa_microbatch_per_update']==8
  adapter.load_state_dict(saved['modules']['enhancer'],strict=True)
  assert state_hash(adapter.base)==ref_hash
  opt.load_state_dict(saved['optimizers']['main']);sched.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler']);CK.restore_rng(saved['rng'])
  step=int(saved['step']);best=float(saved['best_holdout_metric']);best_step=saved.get('best_step')
  print('NB13B_RESUME',arm,step,flush=True)
 rows=[json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
 assert len(rows)>=step and [z['step'] for z in rows[:step]]==list(range(1,step+1))
 if len(rows)>step:log.write_text(''.join(json.dumps(z)+'\n' for z in rows[:step]))
 if vlog.exists():
  records=[json.loads(x) for x in vlog.read_text().splitlines()]
  kept=[x for x in records if int(x['step'])<=step]
  if len(kept)<len(records):vlog.write_text(''.join(json.dumps(x)+'\n' for x in kept))
 def save(path):
  state={'step':step,'best_holdout_metric':best,'best_step':best_step,'config_hash':run_hash,
   'rng':CK.capture_rng(),'modules':{'enhancer':adapter.state_dict()},'optimizers':{'main':opt.state_dict()},
   'scheduler':sched.state_dict(),'scaler':scaler.state_dict(),'arm':arm,'run_hash':run_hash,
   'reference_sha256':c['baseline_sha256'],'reference_enhancer_hash':ref_hash,
   'ocr_training_samples':0,'vqa_microbatch_per_update':8,'requested_updates':800}
  CK.save_ckpt(state,str(path))
 if step==0:save(last)
 began=time.monotonic()
 while step<800:
  t0=time.monotonic();adapter.train();opt.zero_grad(set_to_none=True)
  losses=[];target_tokens=0;question_ids=[]
  for j in range(8):
   s=vqa[step*8+j];bind(adapter,s.question)
   out=J.vqa_micro_loss(model,processor,adapter,None,s,cfg,'cuda:0')
   assert torch.isfinite(out['ce'])
   scaler.scale(out['ce']/8).backward()
   losses.append(float(out['ce'].detach()));target_tokens+=int(out['n_target_tokens']);question_ids.append(int(s.question_id))
  scaler.unscale_(opt)
  grad=float(torch.nn.utils.clip_grad_norm_(params,c['gradient_clip']))
  assert math.isfinite(grad) and grad>0,('zero/nonfinite adapter gradient',arm,step)
  old_scale=float(scaler.get_scale());scaler.step(opt);scaler.update()
  assert scaler.get_scale()>=old_scale,('optimizer step skipped',arm,step)
  sched.step();step+=1
  row={'arm':arm,'step':step,'question_ids':question_ids,'vqa_ce':sum(losses)/8,
       'grad_norm':grad,'gamma_mean_abs':adapter.last_diagnostics['gamma_mean_abs'],
       'beta_mean_abs':adapter.last_diagnostics['beta_mean_abs'],
       'residual_ratio':adapter.last_diagnostics['residual_ratio'],
       'cap_fraction':adapter.last_diagnostics['cap_fraction'],
       'vqa_target_tokens':target_tokens,'ocr_training_samples':0,
       'lr':opt.param_groups[0]['lr'],'seconds':time.monotonic()-t0,
       'gpu_peak_gb':torch.cuda.max_memory_allocated()/1e9}
  append(log,row)
  if step in (1,10,100,400,800) or step%50==0:assert state_hash(adapter.base)==ref_hash
  if step==10:
   with torch.no_grad():
    qa=adapter.affine(adapter.cond_norm(q1));qb=adapter.affine(adapter.cond_norm(q2))
    if arm=='film':assert float((qa-qb).abs().max())>0
    _,roi_blur,_=J.render_vqa(vqa[0]);roi_blur=Q.fit_roi_crop(roi_blur)
    pv,grid=Q.make_preprocess(processor)(roi_blur)
    feats=Q.vision_features(Q.get_visual(model),pv,torch.tensor([grid],device='cuda:0'))
    bind(adapter,vqa[0].question)
    adapted=adapter(feats.levels,feats.post.float(),feats.merged_hw)
    original=adapter.base(feats.levels,feats.post.float(),feats.merged_hw)
    feature_change=float((adapted-original).abs().max());assert feature_change>0
   write(P/'results'/(arm+'_conditioning_check.json'),{'step':10,
     'question_affine_max_diff':float((qa-qb).abs().max()) if arm=='film' else None,
     'feature_max_abs_change_vs_nb06':feature_change,
     'gamma_mean_abs':adapter.last_diagnostics['gamma_mean_abs'],
     'beta_mean_abs':adapter.last_diagnostics['beta_mean_abs']})
  if step%100==0:
   metric=validate(adapter);append(vlog,{'arm':arm,'step':step,'val_vqa_ce':metric,'elapsed_seconds':time.monotonic()-began})
   if metric<best:best=metric;best_step=step;save(directory/'best.pt')
   save(last)
   if step in (200,400,600,800):save(directory/f'step_{step}.pt')
   print('NB13B_PROGRESS',arm,step,'train_vqa_ce',round(row['vqa_ce'],4),'val_ce',round(metric,4),
         'best_step',best_step,'elapsed_min',round((time.monotonic()-began)/60,1),flush=True)
  elif step%20==0:print('NB13B_PROGRESS',arm,step,'train_vqa_ce',round(row['vqa_ce'],4),flush=True)
 assert (directory/'step_800.pt').is_file() and (directory/'best.pt').is_file()
 assert torch.equal(qwen_before[0],model.get_input_embeddings().weight[0])
 assert torch.equal(qwen_before[1],next(Q.get_visual(model).parameters()).flatten()[:1000])
 write(P/'results'/(arm+'_training_complete.json'),{'arm':arm,'step':800,'primary_step':800,
   'best_step':best_step,'best_validation_ce':best,'elapsed_seconds':time.monotonic()-began,
   'step800_sha256':sha(directory/'step_800.pt'),'qwen_unchanged_samples':True,
   'base_enhancer_hash':ref_hash,'run_hash':run_hash})
 print('NB13B_BRANCH_COMPLETE',arm,800,'best',best_step,flush=True)
 del adapter,opt,sched,scaler;torch.cuda.empty_cache()
print('NB13B_TRAINING_COMPLETE',flush=True)
