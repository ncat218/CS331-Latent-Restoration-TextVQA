"""Internal-dev-selected LoRA checkpoints, evaluated only after primary six arms."""
from __future__ import annotations
import argparse,json,time,shutil
from pathlib import Path
import torch
from common16 import P,MODEL_PATH,preflight_data,enhancer_load,sha,jsonwrite
from src import qwen_wrap as Q
from src.metrics import vqa_accuracy
from peft import PeftModel
from eval16 import render_entry,existing,append
def best_step(arm):
 h=json.loads((P/'checkpoints'/('lora_'+arm)/'history.json').read_text())
 vals=[x for x in h if 'dev_ce' in x]
 assert [x['step'] for x in vals]==[200,400,600,800]
 best=min(vals,key=lambda x:(x['dev_ce'],x['step']))
 return int(best['step']),float(best['dev_ce'])
def main(group):
 assert group in ('raw','enhanced')
 cfg,c,ref,train,dev,entries,geom=preflight_data()
 best,dev_ce=best_step(group)
 arms=[('C','raw'),('D','enhanced')] if group=='raw' else [('E','raw'),('F','enhanced')]
 if best==800:
  for arm,_ in arms:
   src=P/'predictions'/(arm+'.jsonl');assert len(src.read_text().splitlines())==1000
   shutil.copyfile(src,P/'predictions'/('best_'+arm+'.jsonl'))
  jsonwrite(P/'predictions'/('best_'+group+'_complete.json'),{'best_step':800,'dev_ce':dev_ce,'same_as_primary':True})
  print('BEST_SAME_AS_PRIMARY',group,flush=True);return
 assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
 base,processor,info=Q.load_qwen(cfg,model_id=str(MODEL_PATH),vision_dtype='fp32',lm_dtype='bf16')
 visual=Q.get_visual(base);enh=enhancer_load(cfg,ref)
 stepdir=P/'checkpoints'/('lora_'+group)/('step_'+str(best))
 adapter_sha=sha(stepdir/'adapter_model.safetensors')
 model=PeftModel.from_pretrained(base,str(stepdir),is_trainable=False).eval()
 assert all(not p.requires_grad for p in model.parameters())
 lock=json.loads((P/'config/run_lock.json').read_text())['hash']
 recs={arm:existing(P/'predictions'/('best_'+arm+'.jsonl')) for arm,_ in arms}
 for i,z in enumerate(entries):
  q=int(z['question_id']);gb,rb=render_entry(z)
  for arm,feature in arms:
   if q in recs[arm]:
    old=recs[arm][q];assert old['image_id']==z['image_id'] and old['adapter_sha256']==adapter_sha and old['best_step']==best
    continue
   t=time.monotonic()
   if feature=='enhanced':
    with Q.EnhancedROIHook(visual,enh,1,cfg.vit_tap_levels) as hook:
     out=Q.generate_answer(model,processor,gb,z['question'],cfg,rb,info['guard'])
    assert hook.calls==1
   else:out=Q.generate_answer(model,processor,gb,z['question'],cfg,rb,info['guard'])
   assert not out['vision_nonfinite'] and not out['nonfinite_scores']
   pred=out['raw'].strip()
   row={'arm':arm,'question_id':q,'image_id':z['image_id'],'prediction':pred,
    'answers':z['answers'],'soft_accuracy':vqa_accuracy(pred,z['answers']),
    'image_tokens_each':out['image_tokens_each'],'latency_s':time.monotonic()-t,
    'run_hash':lock,'adapter_sha256':adapter_sha,'best_step':best,'dev_ce':dev_ce}
   append(P/'predictions'/('best_'+arm+'.jsonl'),row);recs[arm][q]=row
  if (i+1)%25==0:print('BEST_EVAL',group,best,i+1,'/',len(entries),flush=True)
 assert all(len(recs[arm])==1000 for arm,_ in arms)
 jsonwrite(P/'predictions'/('best_'+group+'_complete.json'),{'best_step':best,'dev_ce':dev_ce,
  'adapter_sha256':adapter_sha,'n':1000,'same_as_primary':False})
 print('BEST_EVAL_COMPLETE',group,best,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--group',choices=['raw','enhanced'],required=True)
 main(p.parse_args().group)
