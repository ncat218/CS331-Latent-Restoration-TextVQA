"""Secondary clean-image check using the same frozen adapters and locked ROIs."""
from __future__ import annotations
import argparse,json,time,math
from pathlib import Path
import torch
from PIL import Image
from common16 import P,IMAGES,preflight_data,enhancer_load
from src import qwen_wrap as Q
from src.metrics import vqa_accuracy
from eval16 import load_group,existing,append
def clean_pair(z):
 with Image.open(IMAGES/(z['image_id']+'.jpg')) as im:full=im.convert('RGB')
 if z['roi_fallback']=='full_image':roi=full.copy()
 else:
  x1,y1,x2,y2=z['roi_bbox_expanded']
  box=(math.floor(x1),math.floor(y1),math.ceil(x2),math.ceil(y2))
  assert 0<=box[0]<box[2]<=full.width and 0<=box[1]<box[3]<=full.height
  roi=full.crop(box)
 return full,Q.fit_roi_crop(roi)
def main(group):
 cfg,c,ref,train,dev,entries,geom=preflight_data()
 model,processor,visual,info,adapter_sha=load_group(group,cfg)
 enh=enhancer_load(cfg,ref);model.eval();enh.eval()
 arms={'frozen':[('A','raw'),('B','enhanced')],'raw':[('C','raw'),('D','enhanced')],'enhanced':[('E','raw'),('F','enhanced')]}[group]
 outdir=P/'predictions/clean';outdir.mkdir(parents=True,exist_ok=True)
 records={a:existing(outdir/(a+'.jsonl')) for a,_ in arms}
 lock=json.loads((P/'config/run_lock.json').read_text())['hash']
 for i,z in enumerate(entries):
  q=int(z['question_id']);full,roi=clean_pair(z)
  for arm,feature in arms:
   if q in records[arm]:
    r=records[arm][q];assert r['image_id']==z['image_id'] and r['run_hash']==lock and r['adapter_sha256']==adapter_sha
    continue
   t=time.monotonic()
   if feature=='enhanced':
    with Q.EnhancedROIHook(visual,enh,1,cfg.vit_tap_levels) as hook:
     pred=Q.generate_answer(model,processor,full,z['question'],cfg,roi,info['guard'])
    assert hook.calls==1
   else:pred=Q.generate_answer(model,processor,full,z['question'],cfg,roi,info['guard'])
   assert not pred['vision_nonfinite'] and not pred['nonfinite_scores']
   rec={'arm':arm,'condition':'clean','question_id':q,'image_id':z['image_id'],
    'prediction':pred['raw'].strip(),'soft_accuracy':vqa_accuracy(pred['raw'].strip(),z['answers']),
    'image_tokens_each':pred['image_tokens_each'],'latency_s':time.monotonic()-t,
    'run_hash':lock,'adapter_sha256':adapter_sha,'peak_gpu_gb':torch.cuda.max_memory_allocated()/2**30}
   append(outdir/(arm+'.jsonl'),rec);records[arm][q]=rec
  if (i+1)%25==0:print('CLEAN',group,i+1,'/',len(entries),flush=True)
 assert all(len(records[a])==len(entries) for a,_ in arms)
 print('CLEAN_COMPLETE',group,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--group',choices=['frozen','raw','enhanced'],required=True)
 main(p.parse_args().group)
