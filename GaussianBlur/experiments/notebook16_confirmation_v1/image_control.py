"""NB16 image-content controls: gray and deterministic other-image replacement."""
import argparse,hashlib,json,subprocess,sys,time
from pathlib import Path
from PIL import Image
import torch
ROOT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_confirmation_v1')
NB16=ROOT.parent/'notebook16_enhancer_lora_ablation'
sys.path.insert(0,str(NB16))
from common16 import preflight_data,enhancer_load,sha
from eval16 import load_group,render_entry
from src import qwen_wrap as Q

def readrows(path):
 out={}
 if path.exists():
  for line in path.read_text().splitlines():
   x=json.loads(line);q=int(x['question_id']);assert q not in out;out[q]=x
 return out

def main(group):
 cohort_path=ROOT/'image_control_manifest.json';manifest=json.loads(cohort_path.read_text())
 cohort_hash=hashlib.sha256(cohort_path.read_bytes()).hexdigest();entries=manifest['entries'];assert len(entries)==200
 cfg,c,ref,train,dev,historical,geom=preflight_data()
 by_q={int(z['question_id']):z for z in historical}
 assert all(z['question_id'] in by_q and z['donor_question_id'] in by_q for z in entries)
 model,processor,visual,info,adapter_sha=load_group(group,cfg)
 enh=enhancer_load(cfg,ref);assert all(not p.requires_grad for p in enh.parameters())
 arms=[('A','raw'),('B','enhanced')] if group=='frozen' else ([('C','raw'),('D','enhanced')] if group=='raw' else [('E','raw'),('F','enhanced')])
 records={}
 for variant in ('gray','other_image'):
  for arm,_ in arms:
   path=ROOT/'predictions'/f'control_{variant}_{arm}.jsonl'
   records[(variant,arm)]=(path,readrows(path))
 model.eval();enh.eval()
 for i,item in enumerate(entries):
  q=item['question_id'];orig=by_q[q];donor=by_q[item['donor_question_id']]
  gb,rb=render_entry(orig)
  dg,dr=render_entry(donor)
  assert item['image_id']==orig['image_id'] and item['donor_image_id']==donor['image_id']
  variants={'gray':(Image.new('RGB',gb.size,(128,128,128)),Image.new('RGB',rb.size,(128,128,128))),
            'other_image':(dg,dr)}
  for variant,(global_img,roi_img) in variants.items():
   for arm,feature in arms:
    path,seen=records[(variant,arm)]
    if q in seen:
     old=seen[q];assert old['cohort_sha256']==cohort_hash and old['adapter_sha256']==adapter_sha
     continue
    guard=info['guard'];guard.reset();start=time.monotonic()
    if feature=='enhanced':
     with Q.EnhancedROIHook(visual,enh,1,cfg.vit_tap_levels) as hook:
      out=Q.generate_answer(model,processor,global_img,orig['question'],cfg,roi_img,guard)
     assert hook.calls==1
    else:out=Q.generate_answer(model,processor,global_img,orig['question'],cfg,roi_img,guard)
    assert not out['vision_nonfinite'] and not out['nonfinite_scores'] and len(out['image_tokens_each'])==2
    row={'question_id':q,'image_id':orig['image_id'],'donor_image_id':donor['image_id'],
      'arm':arm,'variant':variant,'prediction':out['raw'].strip(),'image_tokens_each':out['image_tokens_each'],
      'latency_s':time.monotonic()-start,'cohort_sha256':cohort_hash,'adapter_sha256':adapter_sha,
      'reference_checkpoint_sha256':c['checkpoint_sha256'],'precision':c['precision']}
    with path.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
    seen[q]=row
  if (i+1)%25==0:print('CONTROL',group,i+1,'/200',flush=True)
 for key,(path,seen) in records.items():assert len(seen)==200,(key,len(seen))
 print('CONTROL_COMPLETE',group,flush=True)
 if group=='enhanced':subprocess.run([sys.executable,str(ROOT/'maybe_analyze.py')],check=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--group',choices=['frozen','raw','enhanced'],required=True)
 main(ap.parse_args().group)
