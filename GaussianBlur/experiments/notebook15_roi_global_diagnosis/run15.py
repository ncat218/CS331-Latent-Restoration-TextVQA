"""Frozen Qwen inference for all locked NB15 token/crop arms."""
from __future__ import annotations
import hashlib,json,time,traceback
from contextlib import nullcontext
import torch
from common15 import P,I,MODEL_PATH,preflight,render,letterbox,write
from src import qwen_wrap as Q
from src.enhancer import Enhancer
from src.metrics import vqa_accuracy

cfg,c,ref,manifest,run_hash=preflight()
assert torch.cuda.is_available() and c['branch288_hw']==[16,18]
model,processor,info=Q.load_qwen(cfg,model_id=str(MODEL_PATH),max_pixels=Q.GLOBAL_MAX_PIXELS,min_pixels=Q.MIN_PIXELS)
model.eval();assert all(not p.requires_grad for p in model.parameters())
visual,guard=Q.get_visual(model),info['guard']
enh=Enhancer(cfg).to('cuda:0').eval();enh.load_state_dict(ref['modules']['enhancer'],strict=True)
for p in enh.parameters():p.requires_grad_(False)
assert all(not p.requires_grad for p in enh.parameters())
qwen_before=(model.get_input_embeddings().weight[0].detach().clone(),next(visual.parameters()).detach().flatten()[:1000].clone())
write(P/'audit/runtime.json',{'run_hash':run_hash,'qwen_model':info['model_id'],'vram':info['vram'],'trainable_parameters':0,'enhancer_step':300})
ARMS=['B1','B2','B3','B4','B5','B6','B7','B8','B9','B10','B11','B12','B13','B14','C35_ROI','C50_ROI','C35_FUSION','C50_FUSION']
EXPECTED={a:([288,288] if a in ('B6','B7','B8','B9','B10','C35_FUSION','C50_FUSION') else [288] if a in ('B11','B12','B13','B14','C35_ROI','C50_ROI') else [576]) for a in ARMS}
records={}
for arm in ARMS:
 path=P/'predictions'/(arm+'.jsonl');seen={}
 if path.exists():
  for line in path.read_text().splitlines():
   z=json.loads(line);assert z['run_hash']==run_hash and z['arm']==arm
   q=int(z['question_id']);assert q not in seen;seen[q]=z
 records[arm]=seen

def digest(*images):
 h=hashlib.sha256()
 for im in images:h.update(str(im.size).encode());h.update(im.tobytes())
 return h.hexdigest()
def append(path,row):
 with path.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False,default=float)+'\n');f.flush()
def input_for(arm,imgs):
 if arm=='B1':return imgs['gb576'],None,None
 if arm=='B2':return imgs['gc576'],None,None
 if arm=='B3':return imgs['rb20_576'],None,None
 if arm=='B4':return imgs['rb20_576'],None,0
 if arm=='B5':return imgs['rc20_576'],None,None
 if arm=='B6':return imgs['gb288'],imgs['rb20_288'],None
 if arm=='B7':return imgs['gb288'],imgs['rb20_288'],1
 if arm=='B8':return imgs['gb288'],imgs['rc20_288'],None
 if arm=='B9':return imgs['gc288'],imgs['rb20_288'],None
 if arm=='B10':return imgs['gc288'],imgs['rc20_288'],None
 if arm=='B11':return imgs['gb288'],None,None
 if arm=='B12':return imgs['rb20_288'],None,None
 if arm=='B13':return imgs['gc288'],None,None
 if arm=='B14':return imgs['rb20_288'],None,0
 if arm=='C35_ROI':return imgs['rb35_288'],None,None
 if arm=='C50_ROI':return imgs['rb50_288'],None,None
 if arm=='C35_FUSION':return imgs['gb288'],imgs['rb35_288'],None
 if arm=='C50_FUSION':return imgs['gb288'],imgs['rb50_288'],None
 raise KeyError(arm)

pre=Q.make_preprocess(processor)
for n,e in enumerate(manifest.entries):
 clean,blur,crops=render(e)
 imgs={'gb576':letterbox(blur,c['global576_hw']),
       'gc576':letterbox(clean,c['global576_hw']),
       'gb288':letterbox(blur,c['branch288_hw']),
       'gc288':letterbox(clean,c['branch288_hw'])}
 for ratio,tag in ((.20,'20'),(.35,'35'),(.50,'50')):
  imgs['rb'+tag+'_288']=letterbox(crops[ratio]['blur'],c['branch288_hw'])
  if ratio==.20:
   imgs['rb20_576']=letterbox(crops[ratio]['blur'],c['roi576_hw'])
   imgs['rc20_576']=letterbox(crops[ratio]['clean'],c['roi576_hw'])
   imgs['rc20_288']=letterbox(crops[ratio]['clean'],c['branch288_hw'])
 if n<10:
  for k,im in imgs.items():
   _,grid=pre(im);tokens=grid[0]*grid[1]*grid[2]//4
   assert tokens==(576 if k.endswith('576') else 288),(e.question_id,k,grid,tokens)
  assert imgs['rb20_288'].size==imgs['rc20_288'].size
 for arm in ARMS:
  first,second,hook_idx=input_for(arm,imgs);qid=int(e.question_id)
  images=(first,) if second is None else (first,second)
  h=digest(*images)
  if qid in records[arm]:
   z=records[arm][qid];assert z['image_id']==e.image_id and z['input_sha256']==h and z['image_tokens_each']==EXPECTED[arm]
   continue
  t=time.monotonic()
  ctx=Q.EnhancedROIHook(visual,enh,hook_idx,cfg.vit_tap_levels) if hook_idx is not None else nullcontext()
  with ctx as hook:out=Q.generate_answer(model,processor,first,e.question,cfg,second,guard)
  if hook_idx is not None:assert hook.calls==1
  assert out['image_tokens_each']==EXPECTED[arm],(arm,e.question_id,out['image_tokens_each'],EXPECTED[arm])
  assert not out['vision_nonfinite'] and not out['nonfinite_scores']
  z={'arm':arm,'question_id':qid,'image_id':e.image_id,'question':e.question,
     'answers':e.answers,'pred':out['raw'].strip(),'soft_accuracy':vqa_accuracy(out['raw'].strip(),e.answers),
     'image_tokens_each':out['image_tokens_each'],'input_sha256':h,'run_hash':run_hash,
     'roi_fallback':e.roi_fallback,'latency_s':time.monotonic()-t}
  append(P/'predictions'/(arm+'.jsonl'),z);records[arm][qid]=z
 if (n+1)%25==0:print('NB15_PROGRESS',n+1,'/',len(manifest.entries),flush=True)
assert all(len(records[a])==1000 for a in ARMS)
assert torch.equal(qwen_before[0],model.get_input_embeddings().weight[0])
assert torch.equal(qwen_before[1],next(visual.parameters()).flatten()[:1000])
write(P/'audit/inference_complete.json',{'run_hash':run_hash,'arms':ARMS,'predictions_per_arm':1000,'token_counts':EXPECTED,'qwen_unchanged_samples':True,'trainable_parameters':0})
print('NB15_INFERENCE_COMPLETE',flush=True)
