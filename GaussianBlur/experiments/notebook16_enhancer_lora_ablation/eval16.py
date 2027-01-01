"""Resumable paired TextVQA evaluation; no answer is passed to generation."""
from __future__ import annotations
import argparse,json,time,hashlib
from pathlib import Path
import torch
from common16 import P,IMAGES,MODEL_PATH,sha,jsonwrite,preflight_data,enhancer_load
from src import qwen_wrap as Q,joint07 as J
from src.metrics import vqa_accuracy,normalize_answer
from peft import PeftModel
def append(path,row):
 with path.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False,default=float)+'\n');f.flush()
def existing(path):
 out={}
 if path.exists():
  for line in path.read_text().splitlines():
   z=json.loads(line);q=int(z['question_id']);assert q not in out;out[q]=z
 return out
def load_group(group,cfg):
 assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
 base,processor,info=Q.load_qwen(cfg,model_id=str(MODEL_PATH),vision_dtype='fp32',lm_dtype='bf16')
 visual=Q.get_visual(base)
 if group=='frozen':return base,processor,visual,info,None
 arm='raw' if group=='raw' else 'enhanced'
 step=P/'checkpoints'/('lora_'+arm)/'step_800'
 complete=json.loads((P/'checkpoints'/('lora_'+arm)/'complete.json').read_text())
 assert complete['steps']==800
 assert (step/'adapter_model.safetensors').is_file()
 adapter_sha=sha(step/'adapter_model.safetensors')
 model=PeftModel.from_pretrained(base,str(step),is_trainable=False)
 assert all(not p.requires_grad for p in model.parameters())
 model.eval()
 return model,processor,visual,info,adapter_sha
def render_entry(z):
 s=J.VQATrainSample(question_id=int(z['question_id']),image_id=z['image_id'],question=z['question'],
  answers=z['answers'],target='',image_path=str(IMAGES/(z['image_id']+'.jpg')),
  roi_bbox_expanded=tuple(z['roi_bbox_expanded']) if z['roi_bbox_expanded'] is not None else (0.,0.,1.,1.),
  blur_radius=2.,roi_fallback=z['roi_fallback'])
 gb,rb,_=J.render_vqa(s)
 return gb,Q.fit_roi_crop(rb)
def exact_match(pred,answers):
 try: target=J.choose_answer(answers)
 except ValueError: return 0
 return int(normalize_answer(pred)==normalize_answer(target))
def main(group,limit):
 cfg,c,ref,train,dev,entries,geom=preflight_data()
 assert group in ('frozen','raw','enhanced')
 model,processor,visual,info,adapter_sha=load_group(group,cfg)
 enh=enhancer_load(cfg,ref)
 assert all(not p.requires_grad for p in enh.parameters())
 model.eval();enh.eval()
 modes=[('A','raw'),('B','enhanced')] if group=='frozen' else ([('C','raw'),('D','enhanced')] if group=='raw' else [('E','raw'),('F','enhanced')])
 records={arm:existing(P/'predictions'/(arm+'.jsonl')) for arm,_ in modes}
 run_hash=json.loads((P/'config/run_lock.json').read_text())['hash']
 for n,z in enumerate(entries):
  if limit and n>=limit:break
  q=int(z['question_id']);gb,rb=render_entry(z)
  for arm,feature in modes:
   if q in records[arm]:
    old=records[arm][q]
    assert old['image_id']==z['image_id'] and old['run_hash']==run_hash and old['adapter_sha256']==adapter_sha
    continue
   guard=info['guard'];guard.reset();t0=time.monotonic()
   if feature=='enhanced':
    with Q.EnhancedROIHook(visual,enh,1,cfg.vit_tap_levels) as hook:
     out=Q.generate_answer(model,processor,gb,z['question'],cfg,rb,guard)
    assert hook.calls==1 and hook.last is not None
   else:
    out=Q.generate_answer(model,processor,gb,z['question'],cfg,rb,guard)
   assert len(out['image_tokens_each'])==2 and not out['vision_nonfinite'] and not out['nonfinite_scores']
   pred=out['raw'].strip()
   rec={'arm':arm,'question_id':q,'image_id':z['image_id'],'prediction':pred,
    'answers':z['answers'],'soft_accuracy':vqa_accuracy(pred,z['answers']),
    'exact_match':exact_match(pred,z['answers']),
    'image_tokens_each':out['image_tokens_each'],'latency_s':time.monotonic()-t0,
    'roi_fallback':z['roi_fallback'],'run_hash':run_hash,'adapter_sha256':adapter_sha,
    'checkpoint_sha256':c['checkpoint_sha256'],'precision':c['precision'],
    'peak_gpu_gb':torch.cuda.max_memory_allocated()/2**30}
   append(P/'predictions'/(arm+'.jsonl'),rec);records[arm][q]=rec
  if (n+1)%25==0:print('EVAL',group,n+1,'/',len(entries),flush=True)
 if not limit:
  for arm,_ in modes:assert len(records[arm])==len(entries)
  jsonwrite(P/'predictions'/(group+'_complete.json'),{'run_hash':run_hash,'group':group,
   'arms':[x[0] for x in modes],'count_per_arm':len(entries),'adapter_sha256':adapter_sha})
  print('EVAL_COMPLETE',group,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--group',choices=['frozen','raw','enhanced'],required=True)
 p.add_argument('--limit',type=int,default=0)
 a=p.parse_args();main(a.group,a.limit)
