"""Resumable six-arm NB16 evaluation on a locked local-inference-unseen val cohort."""
import argparse,hashlib,json,subprocess,sys,time
from pathlib import Path
import torch
ROOT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_confirmation_v1')
NB16=ROOT.parent/'notebook16_enhancer_lora_ablation'
sys.path.insert(0,str(NB16))
from common16 import preflight_data,enhancer_load,sha
from eval16 import load_group,render_entry,exact_match
from src import qwen_wrap as Q,roi_gen as RG
from src.metrics import vqa_accuracy

def readrows(path):
 out={}
 if path.exists():
  for line in path.read_text().splitlines():
   x=json.loads(line);q=int(x['question_id']);assert q not in out;out[q]=x
 return out

def main(group,limit):
 cfg,c,ref,train,dev,historical,geom=preflight_data()
 manifest_path=ROOT/'roi_manifest.json';m=json.loads(manifest_path.read_text());entries=m['entries']
 cohort_path=ROOT/'cohort_manifest.json';cohort_sha=sha(cohort_path)
 assert m['cohort_manifest_sha256']==cohort_sha and len(entries)==len(json.loads(cohort_path.read_text())['entries'])
 assert m['roi_source_hash_sha256']==sha(NB16/'source/src/roi_gen.py') and m['roi_generation_code_sha256']==sha(ROOT/'roi_generate.py')
 assert m['grounding_prompt']==RG.GROUNDING_PROMPT and m['blur_radius']==2.0 and m['expand_ratio']==0.2
 assert len(entries)==len({z['question_id'] for z in entries})==len({z['image_id'] for z in entries})
 hist_images={z['image_id'] for z in historical};train_images={z['image_id'] for z in train+dev}
 assert {z['image_id'] for z in entries}.isdisjoint(hist_images|train_images)
 assert all(float(z['blur_radius'])==2.0 and len(z['answers'])==10 for z in entries)
 roi_sha=sha(manifest_path)
 model,processor,visual,info,adapter_sha=load_group(group,cfg)
 enh=enhancer_load(cfg,ref);assert all(not p.requires_grad for p in enh.parameters())
 arms=[('A','raw'),('B','enhanced')] if group=='frozen' else ([('C','raw'),('D','enhanced')] if group=='raw' else [('E','raw'),('F','enhanced')])
 records={arm:readrows(ROOT/'predictions'/f'confirm_{arm}.jsonl') for arm,_ in arms}
 model.eval();enh.eval()
 for i,z in enumerate(entries):
  if limit and i>=limit:break
  q=int(z['question_id']);global_img,roi_img=render_entry(z)
  for arm,feature in arms:
   if q in records[arm]:
    old=records[arm][q]
    assert old['image_id']==z['image_id'] and old['roi_manifest_sha256']==roi_sha and old['adapter_sha256']==adapter_sha
    continue
   guard=info['guard'];guard.reset();start=time.monotonic()
   if feature=='enhanced':
    with Q.EnhancedROIHook(visual,enh,1,cfg.vit_tap_levels) as hook:
     out=Q.generate_answer(model,processor,global_img,z['question'],cfg,roi_img,guard)
    assert hook.calls==1
   else:out=Q.generate_answer(model,processor,global_img,z['question'],cfg,roi_img,guard)
   assert not out['vision_nonfinite'] and not out['nonfinite_scores'] and len(out['image_tokens_each'])==2
   pred=out['raw'].strip()
   row={'arm':arm,'question_id':q,'image_id':z['image_id'],'prediction':pred,
    'soft_accuracy':vqa_accuracy(pred,z['answers']),'exact_match':exact_match(pred,z['answers']),
    'image_tokens_each':out['image_tokens_each'],'latency_s':time.monotonic()-start,
    'roi_fallback':z['roi_fallback'],'cohort_manifest_sha256':cohort_sha,'roi_manifest_sha256':roi_sha,
    'adapter_sha256':adapter_sha,'reference_checkpoint_sha256':c['checkpoint_sha256'],
    'precision':c['precision'],'peak_gpu_gb':torch.cuda.max_memory_allocated()/2**30}
   with (ROOT/'predictions'/f'confirm_{arm}.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
   records[arm][q]=row
  if (i+1)%25==0:print('CONFIRM',group,i+1,'/',len(entries),flush=True)
 if not limit:
  for arm,_ in arms:assert len(records[arm])==len(entries)
  print('CONFIRM_COMPLETE',group,len(entries),flush=True)
  subprocess.run([sys.executable,str(ROOT/'maybe_analyze.py')],check=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--group',choices=['frozen','raw','enhanced'],required=True)
 ap.add_argument('--limit',type=int,default=0)
 a=ap.parse_args();main(a.group,a.limit)
