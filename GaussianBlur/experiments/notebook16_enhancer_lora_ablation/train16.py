"""Train one independent LoRA adapter with exact NB06 visual input path."""
from __future__ import annotations
import argparse,hashlib,json,math,random,time
from pathlib import Path
import torch
from common16 import P,sha,jsonwrite,preflight_data,model_load,enhancer_load,locked_schedule,loss
def frozen_sha(model):
 h=hashlib.sha256()
 for n,p in model.named_parameters():
  if not p.requires_grad:
   h.update(n.encode());h.update(p.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def enhancer_sha(enh):
 h=hashlib.sha256()
 for n,p in enh.named_parameters():
  h.update(n.encode());h.update(p.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def adapter_state(model):
 return {n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
def adapter_sha(model):
 h=hashlib.sha256()
 for n,t in sorted(adapter_state(model).items()):
  h.update(n.encode());h.update(t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def run_lock():
 files=sorted((P/'source/src').rglob('*.py'))+[P/x for x in [
  'common16.py','train16.py','config/experiment_config.json','config/lora_config.json','config/data_split.json','config/training_schedule.json',
  'input/vqa_train_manifest.json','input/training_roi_manifest.json','input/evaluation_manifest.json','input/no_psu_best.pt']]
 hashes={str(x.relative_to(P)):sha(x) for x in files}
 payload={'files':hashes,'peft_version':__import__('peft').__version__,'torch_version':torch.__version__}
 digest=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
 path=P/'config/run_lock.json'
 if path.exists():assert json.loads(path.read_text())=={'hash':digest,**payload},'Run lock changed'
 else:jsonwrite(path,{'hash':digest,**payload})
 return digest
def atomic_torch(path,obj):
 tmp=path.with_suffix(path.suffix+'.tmp')
 torch.save(obj,tmp);tmp.replace(path)
def main(arm):
 assert arm in ('raw','enhanced')
 cfg,c,ref,train,dev,e,geom=preflight_data()
 schedule=locked_schedule(train,c['steps_per_adapter'],c['gradient_accumulation'],c['seed'])
 schedule_data={'seed':c['seed'],'question_ids':schedule}
 schedule_path=P/'config/training_schedule.json'
 if schedule_path.exists():assert json.loads(schedule_path.read_text())==schedule_data
 else:jsonwrite(schedule_path,schedule_data)
 lock=run_lock()
 by_q={int(z['question_id']):z for z in train}
 random.seed(c['seed']);torch.manual_seed(c['seed']);torch.cuda.manual_seed_all(c['seed'])
 model,processor,visual,info,targets=model_load(cfg,c['seed'])
 enh=enhancer_load(cfg,ref)
 base_start=frozen_sha(model);enh_start=enhancer_sha(enh)
 initial_adapter_sha=adapter_sha(model)
 print('INITIAL',arm,'adapter_sha',initial_adapter_sha,'base_sha',base_start,'enh_sha',enh_start,flush=True)
 opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=c['learning_rate'],weight_decay=c['weight_decay'])
 def factor(step):
  if step<c['warmup_steps']:return max(1,step+1)/c['warmup_steps']
  t=(step-c['warmup_steps'])/max(1,c['steps_per_adapter']-c['warmup_steps'])
  return 0.5*(1+math.cos(math.pi*min(1.,t)))
 scheduler=torch.optim.lr_scheduler.LambdaLR(opt,factor)
 out=P/'checkpoints'/('lora_'+arm);out.mkdir(parents=True,exist_ok=True)
 last=out/'last.pt';history=[];start=0
 if last.exists():
  state=torch.load(last,map_location='cpu',weights_only=False)
  assert state['run_hash']==lock and state['arm']==arm and state['base_sha']==base_start and state['enh_sha']==enh_start
  names=dict(model.named_parameters())
  for n,t in state['adapter'].items():names[n].data.copy_(t.to(names[n].device))
  opt.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
  torch.set_rng_state(state['rng_cpu']);torch.cuda.set_rng_state_all(state['rng_cuda'])
  start=int(state['step']);history=state['history']
  print('RESUME',arm,start,flush=True)
 steps=c['steps_per_adapter'];micro=c['gradient_accumulation']
 for step in range(start,steps):
  t0=time.monotonic();model.train();visual.eval();enh.eval();opt.zero_grad(set_to_none=True)
  losses=[];tok=[]
  for q in schedule[step*micro:(step+1)*micro]:
   ce,tokens=loss(model,visual,processor,enh,by_q[q],geom,cfg,arm)
   (ce/micro).backward()
   losses.append(float(ce.detach()));tok.append(tokens)
  grad=float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],c['max_grad_norm']))
  assert math.isfinite(grad)
  opt.step();scheduler.step()
  rec={'step':step+1,'train_ce':sum(losses)/len(losses),'lr':opt.param_groups[0]['lr'],
       'grad_norm':grad,'step_time_s':time.monotonic()-t0,
       'peak_gpu_gb':torch.cuda.max_memory_allocated()/2**30,
       'mean_global_tokens':sum(x[0] for x in tok)/len(tok),
       'mean_roi_tokens':sum(x[1] for x in tok)/len(tok)}
  if (step+1) in c['dev_steps']:
   model.eval();vals=[]
   with torch.no_grad():
    for z in dev:
     ce,_=loss(model,visual,processor,enh,z,geom,cfg,arm)
     vals.append(float(ce))
   rec['dev_ce']=sum(vals)/len(vals)
  history.append(rec)
  if (step+1)%10==0:print('TRAIN',arm,step+1,'/',steps,'ce',round(rec['train_ce'],4),'seconds',round(rec['step_time_s'],2),'peak',round(rec['peak_gpu_gb'],2),flush=True)
  save=(step+1)%25==0 or step+1 in c['save_steps'] or step+1==steps
  if save:
   state={'run_hash':lock,'arm':arm,'step':step+1,'base_sha':base_start,'enh_sha':enh_start,
          'initial_adapter_sha':initial_adapter_sha,'adapter':adapter_state(model),
          'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'history':history,
          'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all()}
   atomic_torch(last,state)
   jsonwrite(out/'history.json',history)
  if (step+1) in c['save_steps']:
   snap=out/('step_'+str(step+1));snap.mkdir(exist_ok=True)
   model.save_pretrained(snap,safe_serialization=True)
   jsonwrite(snap/'audit.json',{'run_hash':lock,'arm':arm,'step':step+1,'adapter_sha':adapter_sha(model),
     'dev_ce':rec.get('dev_ce'),'base_sha':base_start,'enh_sha':enh_start})
 assert frozen_sha(model)==base_start,'Frozen Qwen weights changed'
 assert enhancer_sha(enh)==enh_start,'Frozen Enhancer weights changed'
 jsonwrite(out/'complete.json',{'run_hash':lock,'arm':arm,'steps':steps,'initial_adapter_sha':initial_adapter_sha,
  'final_adapter_sha':adapter_sha(model),'base_sha':base_start,'enh_sha':enh_start,
  'peak_gpu_gb':torch.cuda.max_memory_allocated()/2**30,'dev_ce_by_step':{str(r['step']):r['dev_ce'] for r in history if 'dev_ce' in r}})
 print('TRAIN_COMPLETE',arm,flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['raw','enhanced'],required=True)
 main(parser.parse_args().arm)
