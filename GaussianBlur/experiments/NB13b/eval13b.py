"""Resumable matched A/B/C TextVQA and OCR evaluation of fixed step 800."""
from __future__ import annotations
import hashlib,json,math,time,sys
from pathlib import Path
import torch
from PIL import Image
from common13b import P,I,IMAGES,MODEL_PATH,preflight,sha,write
from film13b import ConditionedEnhancer,question_embedding,empty_condition
from src import qwen_wrap as Q,train_llm as TL,train_data as TD,checkpoint as CK
from src.blur import blur_image
from src.data_textocr import load_textocr
from src.enhancer import Enhancer
from src.metrics import vqa_accuracy

cfg,c,reference,train,val,schedule,geometry,manifest,run_hash=preflight()
assert (P/'results/film_training_complete.json').is_file() and (P/'results/control_training_complete.json').is_file()
states={'baseline':reference}
for arm in ('film','control'):
 path=P/'checkpoints'/arm/'step_800.pt';x=CK.load_ckpt(str(path),run_hash)
 assert x['arm']==arm and x['reference_sha256']==c['baseline_sha256'] and x['step']==800 and x['ocr_training_samples']==0
 states[arm]=x
checkpoint_shas={'baseline':sha(I/'nb06/no_psu_best.pt'),**{arm:sha(P/'checkpoints'/arm/'step_800.pt') for arm in ('film','control')}}
lock={'run_hash':run_hash,'checkpoint_shas':checkpoint_shas,'evaluation_manifest_sha256':sha(I/'evaluation_manifest.json'),
      'recognition_selection_sha256':sha(I/'recognition_selection.json'),'radius':2.0,'arms':['baseline','film','control']}
lockfile=P/'results/evaluation_lock.json'
if lockfile.exists():assert json.loads(lockfile.read_text())==lock
else:write(lockfile,lock)
model,processor,info=Q.load_qwen(cfg,model_id=str(MODEL_PATH),max_pixels=Q.GLOBAL_MAX_PIXELS,min_pixels=Q.MIN_PIXELS)
model.eval();assert all(not p.requires_grad for p in model.parameters())
visual,guard=Q.get_visual(model),info['guard'];zero=empty_condition(model)
mods={'baseline':Enhancer(cfg).to('cuda:0').eval()}
mods['baseline'].load_state_dict(reference['modules']['enhancer'],strict=True)
for arm in ('film','control'):
 a=ConditionedEnhancer(cfg,arm).to('cuda:0').eval();a.load_state_dict(states[arm]['modules']['enhancer'],strict=True);mods[arm]=a
for a in mods.values():
 for p in a.parameters():p.requires_grad_(False)
def bind(arm,q=None):
 if arm=='film':mods[arm].set_question(question_embedding(model,processor,q) if q else zero)
def append(path,row):
 with path.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False,default=float)+'\n');f.flush()
def existing(path,key):
 out={}
 if path.exists():
  for line in path.read_text().splitlines():
   z=json.loads(line);k=(z['arm'],z[key]);assert k not in out;out[k]=z
 return out
vpath=P/'results/textvqa_predictions.jsonl';rpath=P/'results/recognition_predictions.jsonl'
vdone=existing(vpath,'question_id');rdone=existing(rpath,'crop_key')

def render(entry):
 with Image.open(IMAGES/(entry.image_id+'.jpg')) as im:clean=im.convert('RGB')
 image=blur_image(clean,2.)
 if entry.roi_fallback=='full_image':return image,image.copy()
 x1,y1,x2,y2=entry.roi_bbox_expanded
 assert 0<=x1<x2<=clean.width and 0<=y1<y2<=clean.height
 return image,image.crop((math.floor(x1),math.floor(y1),math.ceil(x2),math.ceil(y2)))

for i,entry in enumerate(manifest.entries):
 image,roi=render(entry);digest=hashlib.sha256(image.tobytes()+roi.tobytes()).hexdigest();counts=[]
 for arm in ('baseline','film','control'):
  key=(arm,int(entry.question_id))
  if key in vdone:
   z=vdone[key];assert z['image_id']==entry.image_id and z['input_sha256']==digest and z['checkpoint_sha256']==checkpoint_shas[arm]
  else:
   bind(arm,entry.question);start=time.monotonic()
   with Q.EnhancedROIHook(visual,mods[arm],1,cfg.vit_tap_levels) as hook:
    out=Q.generate_answer(model,processor,image,entry.question,cfg,roi,guard)
   assert hook.calls==1 and not out['vision_nonfinite'] and not out['nonfinite_scores']
   z={'arm':arm,'question_id':int(entry.question_id),'image_id':str(entry.image_id),
      'input_sha256':digest,'checkpoint_sha256':checkpoint_shas[arm],
      'pred':out['raw'].strip(),'vqa_acc':vqa_accuracy(out['raw'].strip(),entry.answers),
      'latency_s':time.monotonic()-start,'n_image_tokens':out['n_image_tokens'],
      'image_tokens_each':out['image_tokens_each'],'error':None}
   append(vpath,z);vdone[key]=z
  counts.append(z['image_tokens_each'])
 assert counts[0]==counts[1]==counts[2],('token mismatch',entry.question_id,counts)
 if (i+1)%50==0:print('NB13B_VQA',i+1,'/',len(manifest.entries),flush=True)

sel=json.loads((I/'recognition_selection.json').read_text())['entries'];assert len(sel)==200
words,_=load_textocr('val',ann_path=str(I/'textocr_val.json'),return_sizes=True)
area=json.loads((I/'nb06/train_manifest.json').read_text())['area_params'];counter=TL.make_counter(processor)
for i,(iid,wi) in enumerate(sel):
 iid=str(iid);wi=int(wi)
 with Image.open(IMAGES/(iid+'.jpg')) as im:clean=im.convert('RGB')
 blurred=blur_image(clean,2.)
 render_crop=TD.render_crop(clean,words[iid],wi,cfg,area['mu'],area['sigma'],0,iid,keep_full=False,blurred=blurred)
 s=TL.attach_target(TL.make_llm_sample(render_crop,cfg,with_clean=False,with_target=False),counter,cfg)
 for arm in ('baseline','film','control'):
  key=(arm,s.key)
  if key in rdone:
   z=rdone[key];assert z['image_id']==iid and z['target']==s.target_text and z['checkpoint_sha256']==checkpoint_shas[arm]
  else:
   bind(arm);start=time.monotonic()
   pred=TL.generate_text(model,processor,s.blur_crop,cfg,mods[arm],'cuda:0')
   z={'arm':arm,'crop_key':s.key,'image_id':iid,'target':s.target_text,'pred':pred,
      'crop_box':list(render_crop.crop_box),'latency_s':time.monotonic()-start,
      'checkpoint_sha256':checkpoint_shas[arm],'error':None}
   append(rpath,z);rdone[key]=z
 if (i+1)%25==0:print('NB13B_OCR',i+1,'/',len(sel),flush=True)
assert len(vdone)==3000 and len(rdone)==600
# Diagnostic: keep image, ROI, and LLM question fixed; shuffle only the FiLM condition.
shuffle_path=P/'results/question_shuffle.jsonl';seen={z['question_id'] for z in (json.loads(x) for x in shuffle_path.read_text().splitlines())} if shuffle_path.exists() else set()
for i,entry in enumerate(manifest.entries[:c['question_shuffle_n']]):
 if int(entry.question_id) in seen:continue
 image,roi=render(entry);other=manifest.entries[(i+17)%len(manifest.entries)]
 bind('film',other.question)
 with Q.EnhancedROIHook(visual,mods['film'],1,cfg.vit_tap_levels) as hook:
  out=Q.generate_answer(model,processor,image,entry.question,cfg,roi,guard)
 assert hook.calls==1
 orig=vdone[('film',int(entry.question_id))]
 append(shuffle_path,{'question_id':int(entry.question_id),'image_id':entry.image_id,
   'original_film_pred':orig['pred'],'shuffled_film_pred':out['raw'].strip(),
   'original_llm_question':entry.question,'film_condition_question':other.question,
   'same_answer':orig['pred']==out['raw'].strip()})
print('NB13B_EVALUATION_COMPLETE',flush=True)
