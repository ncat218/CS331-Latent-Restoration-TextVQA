"""One resumable GPU job: matched FiLM and image-conditioned control, 800 updates each."""
from __future__ import annotations
import json,math,random,time,hashlib
import numpy as np
import torch
from pathlib import Path
from common13 import P,I,W,IMAGES,MODEL_PATH,preflight,sample,write,sha
from film13 import ConditionedEnhancer,question_embedding,empty_condition
from src import checkpoint as CK,qwen_wrap as Q,train_data as TD,train_llm as TL,joint07 as J
from src.data_textocr import load_textocr

def append(path,row):
 with path.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False,default=float)+'\n');f.flush()
def hash_state(module):
 h=hashlib.sha256()
 for k,v in sorted(module.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()

cfg,c,reference,train,val,schedule,geometry,manifest,run_hash=preflight()
assert c['arms']==['film','control'] and c['microbatch_ocr']==c['microbatch_vqa']==4
assert cfg.decoding.do_sample is False and cfg.decoding.num_beams==1
random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed']);torch.cuda.manual_seed_all(c['seed'])
words,_=load_textocr('train',ann_path=str(I/'textocr_train.json'),return_sizes=True)
nb06=json.loads((I/'nb06/train_manifest.json').read_text());held_images=set(json.loads((P/'configs/split.json').read_text())['val_images'])
pool=[(str(i),int(j)) for i,j in nb06['pool'] if str(i) not in held_images]
assert len(pool)>100000 and not ({i for i,_ in pool}&held_images)
paths={i:str(IMAGES/(i+'.jpg')) for i,_ in pool};assert all(Path(p).is_file() for p in paths.values())
ocr=TD.TrainCropDataset(pool,words,paths,cfg,None,nb06['area_params'],'stream',False,False,False)
vqa=[sample(z,geometry) for z in schedule];validation=[sample(z,geometry) for z in val]
model,processor,info=Q.load_qwen(cfg,model_id=str(MODEL_PATH),max_pixels=Q.GLOBAL_MAX_PIXELS,min_pixels=Q.MIN_PIXELS)
model.eval();assert all(not p.requires_grad for p in model.parameters())
assert model.get_input_embeddings().weight.shape[1]==cfg.enhancer.d_model
q1=question_embedding(model,processor,train[0]['question']);q2=question_embedding(model,processor,train[1]['question'])
assert q1.shape==q2.shape==(cfg.enhancer.d_model,) and not torch.equal(q1,q2)
base_qwen=(model.get_input_embeddings().weight[0].detach().clone(),next(Q.get_visual(model).parameters()).detach().flatten()[:1000].clone())
write(P/'results/conditioning_precheck.json',{'question_embeddings_differ':True,'question_embedding_dim':int(q1.numel()),
 'qwen_frozen':True,'vqa_train_unique':len(train),'vqa_validation_unique':len(val),'ocr_pool_after_exclusion':len(pool),
 'qwen_model':info['model_id'],'initial_gpu_vram':info['vram']})
zero=empty_condition(model)

def bind(adapter,question=None):
 if adapter.arm=='film':adapter.set_question(zero if question is None else question_embedding(model,processor,question))
 else:adapter.set_question(None)

def validate(adapter):
 adapter.eval();vals=[]
 with torch.no_grad():
  for s in validation:
   bind(adapter,s.question);out=J.vqa_micro_loss(model,processor,adapter,None,s,cfg,'cuda:0')
   vals.append(float(out['ce']))
 adapter.train();return sum(vals)/len(vals)

def make_adapter(arm):
 a=ConditionedEnhancer(cfg,arm).to('cuda:0');a.base.load_state_dict(reference['modules']['enhancer'],strict=True)
 assert hash_state(a.base)==hash_state_from_ref
 assert all(not p.requires_grad for p in a.base.parameters())
 return a

# Reference state hash is calculated from the same module layout used in each branch.
ref_module=ConditionedEnhancer(cfg,'film').base
ref_module.load_state_dict(reference['modules']['enhancer'],strict=True)
hash_state_from_ref=hash_state(ref_module);del ref_module
write(P/'results/initialization.json',{'checkpoint_sha256':sha(I/'nb06/no_psu_best.pt'),
 'baseline_step':300,'reference_enhancer_state_hash':hash_state_from_ref,
 'question_embeddings_differ':True,'trainable_parameters_per_arm':sum(x.numel() for x in ConditionedEnhancer(cfg,'film').trainable()),
 'run_hash':run_hash})
for arm in c['arms']:
 torch.manual_seed(c['seed']);torch.cuda.manual_seed_all(c['seed'])
 adapter=make_adapter(arm)
 params=adapter.trainable();assert len(params)==4 and all(p.requires_grad for p in params)
 opt=torch.optim.AdamW(params,lr=c['learning_rate'],weight_decay=c['weight_decay'])
 sched=torch.optim.lr_scheduler.LambdaLR(opt,TL.lr_lambda(c['warmup_steps'],c['updates_per_arm']))
 scaler=TL.make_scaler(cfg,'cuda:0')
 directory=P/'checkpoints'/arm;directory.mkdir(parents=True,exist_ok=True)
 last=directory/'last.pt';log=P/'logs'/(arm+'_train.jsonl')
 step=0;best=float('inf');best_step=None
 if last.exists():
  saved=CK.load_ckpt(str(last),run_hash)
  assert saved['arm']==arm and saved['run_hash']==run_hash and saved['reference_sha256']==c['baseline_sha256']
  adapter.load_state_dict(saved['modules']['enhancer'],strict=True)
  assert hash_state(adapter.base)==hash_state_from_ref
  opt.load_state_dict(saved['optimizers']['main']);sched.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler']);CK.restore_rng(saved['rng'])
  step=int(saved['step']);best=float(saved['best_holdout_metric']);best_step=saved.get('best_step')
  print('NB13_RESUME',arm,step,flush=True)
 rows=[json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
 assert len(rows)>=step and [z['step'] for z in rows[:step]]==list(range(1,step+1))
 if len(rows)>step:log.write_text(''.join(json.dumps(z)+'\n' for z in rows[:step]))
 vlog=P/'logs'/(arm+'_validation.jsonl')
 if vlog.exists():
  records=[json.loads(x) for x in vlog.read_text().splitlines()]
  kept=[x for x in records if int(x['step'])<=step]
  if len(kept)<len(records):vlog.write_text(''.join(json.dumps(x)+'\n' for x in kept))
 def save(path):
  state={'step':step,'best_holdout_metric':best,'best_step':best_step,'config_hash':run_hash,
   'rng':CK.capture_rng(),'modules':{'enhancer':adapter.state_dict()},'optimizers':{'main':opt.state_dict()},
   'scheduler':sched.state_dict(),'scaler':scaler.state_dict(),'arm':arm,'run_hash':run_hash,
   'reference_sha256':c['baseline_sha256'],'reference_enhancer_hash':hash_state_from_ref,
   'requested_updates':c['updates_per_arm']}
  CK.save_ckpt(state,str(path))
 if step==0:save(last)
 begin=time.monotonic()
 while step<c['updates_per_arm']:
  t0=time.monotonic();adapter.train();opt.zero_grad(set_to_none=True)
  ce_ocr=ce_vqa=0.;n_ocr_tok=n_vqa_tok=0
  for j in range(4):
   index=step*4+j
   s=TL.attach_target(TL.make_llm_sample(ocr.render(index),cfg,with_clean=True,with_target=False),TL.make_counter(processor),cfg)
   bind(adapter)
   out=TL.micro_loss(model,processor,adapter,None,s,cfg,'cuda:0')
   assert torch.isfinite(out['ce'])
   scaler.scale(c['ocr_weight']*out['ce']/4).backward()
   ce_ocr+=float(out['ce'].detach());n_ocr_tok+=int(out['n_tgt'])
  for j in range(4):
   s=vqa[step*4+j];bind(adapter,s.question)
   out=J.vqa_micro_loss(model,processor,adapter,None,s,cfg,'cuda:0')
   assert torch.isfinite(out['ce'])
   scaler.scale(c['vqa_weight']*out['ce']/4).backward()
   ce_vqa+=float(out['ce'].detach());n_vqa_tok+=int(out['n_target_tokens'])
  scaler.unscale_(opt)
  grad=float(torch.nn.utils.clip_grad_norm_(params,c['gradient_clip']))
  assert math.isfinite(grad) and grad>0,('zero/nonfinite adapter gradient',arm,step)
  before_scale=float(scaler.get_scale());scaler.step(opt);scaler.update()
  assert scaler.get_scale()>=before_scale,('optimizer step skipped',arm,step)
  sched.step();step+=1
  row={'arm':arm,'step':step,'ocr_ce':ce_ocr/4,'vqa_ce':ce_vqa/4,
       'weighted_loss':c['ocr_weight']*ce_ocr/4+c['vqa_weight']*ce_vqa/4,
       'grad_norm':grad,'gamma_mean_abs':adapter.last_diagnostics['gamma_mean_abs'],
       'beta_mean_abs':adapter.last_diagnostics['beta_mean_abs'],
       'residual_ratio':adapter.last_diagnostics['residual_ratio'],
       'cap_fraction':adapter.last_diagnostics['cap_fraction'],
       'ocr_target_tokens':n_ocr_tok,'vqa_target_tokens':n_vqa_tok,
       'lr':opt.param_groups[0]['lr'],'seconds':time.monotonic()-t0,
       'gpu_peak_gb':torch.cuda.max_memory_allocated()/1e9}
  append(log,row)
  if step in (1,10,100,400,800) or step%50==0:
   assert hash_state(adapter.base)==hash_state_from_ref
  if step==10:
   # The trained generator must respond to distinct questions and alter real ROI visual features.
   with torch.no_grad():
    qa=adapter.affine(adapter.cond_norm(q1));qb=adapter.affine(adapter.cond_norm(q2))
    if arm=='film':assert float((qa-qb).abs().max())>0
    global_blur,roi_blur,_=J.render_vqa(vqa[0])
    roi_blur=Q.fit_roi_crop(roi_blur)
    pv,grid=Q.make_preprocess(processor)(roi_blur)
    feats=Q.vision_features(Q.get_visual(model),pv,torch.tensor([grid],device='cuda:0'))
    bind(adapter,vqa[0].question)
    adapted=adapter(feats.levels,feats.post.float(),feats.merged_hw)
    original=adapter.base(feats.levels,feats.post.float(),feats.merged_hw)
    feature_change=float((adapted-original).abs().max())
    assert feature_change>0
   write(P/'results'/(arm+'_conditioning_check.json'),{'step':step,'question_affine_max_diff':float((qa-qb).abs().max()) if arm=='film' else None,
     'feature_max_abs_change_vs_nb06':feature_change,'gamma_mean_abs':adapter.last_diagnostics['gamma_mean_abs'],
     'beta_mean_abs':adapter.last_diagnostics['beta_mean_abs']})
  if step%100==0:
   metric=validate(adapter);record={'arm':arm,'step':step,'val_vqa_ce':metric,'elapsed_seconds':time.monotonic()-begin}
   append(P/'logs'/(arm+'_validation.jsonl'),record)
   if metric<best:best=metric;best_step=step;save(directory/'best.pt')
   save(last)
   if step in (200,400,600,800):save(directory/f'step_{step}.pt')
   print('NB13_PROGRESS',arm,step,'train_vqa_ce',round(row['vqa_ce'],4),'val_ce',round(metric,4),
         'best_step',best_step,'elapsed_min',round((time.monotonic()-begin)/60,1),flush=True)
  elif step%20==0:print('NB13_PROGRESS',arm,step,'train_vqa_ce',round(row['vqa_ce'],4),flush=True)
 assert (directory/'best.pt').is_file() and (directory/'last.pt').is_file()
 assert torch.equal(base_qwen[0],model.get_input_embeddings().weight[0])
 assert torch.equal(base_qwen[1],next(Q.get_visual(model).parameters()).flatten()[:1000])
 write(P/'results'/(arm+'_training_complete.json'),{'arm':arm,'step':step,'best_step':best_step,
   'best_validation_ce':best,'elapsed_seconds':time.monotonic()-begin,
   'checkpoint_sha256':sha(directory/'best.pt'),'qwen_unchanged_samples':True,
   'base_enhancer_hash':hash_state_from_ref,'run_hash':run_hash})
 print('NB13_BRANCH_COMPLETE',arm,step,'best',best_step,flush=True)
 del adapter,opt,sched,scaler;torch.cuda.empty_cache()
print('NB13_TRAINING_COMPLETE',flush=True)
