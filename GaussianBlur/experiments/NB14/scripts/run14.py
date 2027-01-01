"""One-GPU, resumable Notebook 14 main factorial and feature diagnostics."""
from __future__ import annotations
import hashlib,json,math,random,time,traceback
import torch
from PIL import Image
from common14 import P,I,IMAGES,MODEL_PATH,preflight,sha,write
from src import qwen_wrap as Q
from src.blur import blur_image
from src.enhancer import Enhancer
from src.metrics import vqa_accuracy
cfg,c,reference,manifest,run_hash=preflight()
PRED=P/'results/predictions.jsonl';FSTAT=P/'results/feature_diagnostics.jsonl'
def append(path,row):
 with path.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False,default=float)+'\n');f.flush()
def read_rows(path):return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
def render(entry):
 with Image.open(IMAGES/(entry.image_id+'.jpg')) as im:clean=im.convert('RGB')
 blurred=blur_image(clean,2.)
 if entry.roi_fallback=='full_image':return clean,blurred,clean.copy(),blurred.copy()
 box=tuple([math.floor(v) if i<2 else math.ceil(v) for i,v in enumerate(entry.roi_bbox_expanded)])
 return clean,blurred,clean.crop(box),blurred.crop(box)
model,processor,info=Q.load_qwen(cfg,model_id=str(MODEL_PATH),max_pixels=Q.GLOBAL_MAX_PIXELS,min_pixels=Q.MIN_PIXELS)
model.eval();assert all(not p.requires_grad for p in model.parameters())
visual,guard=Q.get_visual(model),info['guard']
enh=Enhancer(cfg).to('cuda:0').eval();enh.load_state_dict(reference['modules']['enhancer'],strict=True)
for p in enh.parameters():p.requires_grad_(False)
write(P/'audit/model_load.json',{'model_path':str(MODEL_PATH),'vision_dtypes':info['vision_param_dtypes'],'llm_dtypes':info['lm_param_dtypes'],'vram':info['vram'],'checkpoint_sha256':c['checkpoint_sha256'],'run_hash':run_hash})
# Processor grid sanity: same image/ROI geometry for clean and blurred inputs.
pre=Q.make_preprocess(processor)
for entry in manifest.entries[:20]:
 clean,blur,cr,br=render(entry)
 for x,y in ((clean,blur),(Q.fit_roi_crop(cr),Q.fit_roi_crop(br))):
  _,gx=pre(x);_,gy=pre(y);assert gx==gy,(entry.question_id,gx,gy)
write(P/'audit/processor_grid_check.json',{'n_checked':20,'clean_blur_grid_equal':True,'per_question_token_parity_checked_in_main':True})
rows=read_rows(PRED);seen={}
for z in rows:
 assert z['run_hash']==run_hash
 key=(z['arm'],z['question_id']);assert key not in seen;seen[key]=z
arms=c['primary_configs']
for i,e in enumerate(manifest.entries):
 clean,blur,cr,br=render(e)
 inputs={'O00':(blur,br),'R1':(blur,br),'O01':(blur,cr),'O10':(clean,br),'O11':(clean,cr)}
 existing_counts=[]
 for arm in arms:
  key=(arm,int(e.question_id));global_image,roi=inputs[arm]
  digest=hashlib.sha256(global_image.tobytes()+roi.tobytes()).hexdigest()
  if key in seen:
   z=seen[key];assert z['image_id']==e.image_id and z['input_sha256']==digest
  else:
   start=time.monotonic()
   if arm=='R1':
    with Q.EnhancedROIHook(visual,enh,1,cfg.vit_tap_levels) as hook:
     out=Q.generate_answer(model,processor,global_image,e.question,cfg,roi,guard)
    assert hook.calls==1
   else:out=Q.generate_answer(model,processor,global_image,e.question,cfg,roi,guard)
   assert not out['vision_nonfinite'] and not out['nonfinite_scores']
   z={'arm':arm,'question_id':int(e.question_id),'image_id':str(e.image_id),'question':e.question,
      'answers':e.answers,'pred':out['raw'].strip(),'soft_accuracy':vqa_accuracy(out['raw'].strip(),e.answers),
      'image_tokens_each':out['image_tokens_each'],'input_sha256':digest,'run_hash':run_hash,
      'latency_s':time.monotonic()-start,'roi_bbox_expanded':list(e.roi_bbox_expanded or []),
      'roi_fallback':e.roi_fallback,'oracle':arm in ('O01','O10','O11')}
   append(PRED,z);seen[key]=z
  existing_counts.append(tuple(z['image_tokens_each']))
 assert len(set(existing_counts))==1,('token parity failure',e.question_id,existing_counts)
 if (i+1)%25==0:print('NB14_FACTORIAL',i+1,'/',len(manifest.entries),flush=True)
assert len(seen)==len(manifest.entries)*len(arms)
write(P/'results/factorial_complete.json',{'run_hash':run_hash,'n_questions':len(manifest.entries),'n_predictions':len(seen),'token_parity':True})
# Fixed random 200-question feature subset. No VQA result determines this sample.
random.seed(c['seed']);selected=sorted(random.sample([int(e.question_id) for e in manifest.entries],c['feature_subset_n']))
write(P/'configs/feature_subset.json',{'seed':c['seed'],'question_ids':selected})
fseen={z['question_id']:z for z in read_rows(FSTAT)}
byid={int(e.question_id):e for e in manifest.entries}
def cosine(x,y):
 a=x.float().reshape(-1);b=y.float().reshape(-1)
 return float(torch.nn.functional.cosine_similarity(a,b,dim=0))
def rel_l2(x,y):return float((x.float()-y.float()).norm()/y.float().norm().clamp_min(1e-6))
for j,qid in enumerate(selected):
 if qid in fseen:continue
 e=byid[qid];clean,blur,cr,br=render(e)
 cr=Q.fit_roi_crop(cr);br=Q.fit_roi_crop(br)
 pc,gc=pre(cr);pb,gb=pre(br);assert gc==gb
 grid=torch.tensor([gb],device='cuda:0')
 with torch.no_grad():
  fb=Q.vision_features(visual,pb,grid,cfg.vit_tap_levels)
  fc=Q.vision_features(visual,pc,grid,cfg.vit_tap_levels)
  assert fb.post.shape==fc.post.shape and fb.merged_hw==fc.merged_hw
  b=fb.post.float();cl=fc.post.float();h=enh(fb.levels,b,fb.merged_hw).float()
  target=cl-b;pred=h-b
  cap=(pred.norm(dim=1)/b.norm(dim=1).clamp_min(1e-6))
  z={'question_id':qid,'image_id':e.image_id,'run_hash':run_hash,'grid_thw':list(gb),'merged_hw':list(fb.merged_hw),
     'n_tokens':b.shape[0],'blur_norm':float(b.norm(dim=1).mean()),'clean_norm':float(cl.norm(dim=1).mean()),
     'enh_norm':float(h.norm(dim=1).mean()),'blur_clean_cosine':cosine(b,cl),
     'enh_clean_cosine':cosine(h,cl),'blur_enh_cosine':cosine(b,h),
     'blur_clean_rel_l2':rel_l2(b,cl),'enh_clean_rel_l2':rel_l2(h,cl),
     'residual_ratio':float(cap.mean()),'cap_fraction':float((cap>=enh.max_rel-1e-5).float().mean()),
     'delta_alignment_cosine':cosine(pred,target),'delta_projection_ratio':float((pred*target).sum()/target.square().sum().clamp_min(1e-6)),
     'orthogonal_fraction':float((pred-(pred*target).sum()/target.square().sum().clamp_min(1e-6)*target).norm()/pred.norm().clamp_min(1e-6)),
     'token_variance_blur':float(b.var(dim=0).mean()),'token_variance_enh':float(h.var(dim=0).mean()),
     'channel_variance_blur':float(b.var(dim=1).mean()),'channel_variance_enh':float(h.var(dim=1).mean())}
 append(FSTAT,z)
 if (j+1)%25==0:print('NB14_FEATURES',j+1,'/',len(selected),flush=True)
write(P/'results/features_complete.json',{'n':len(read_rows(FSTAT)),'run_hash':run_hash})
# Separate historical 200-crop OCR diagnostic. This is not per-question TextVQA OCR.
from src import train_data as TD,train_llm as TL
from src.data_textocr import load_textocr
sel=json.loads((I/'recognition_selection.json').read_text())['entries'];assert len(sel)==200
words,_=load_textocr('val',ann_path=str(I/'textocr_val.json'),return_sizes=True)
area=json.loads((I/'nb06/train_manifest.json').read_text())['area_params']
counter=TL.make_counter(processor)
OCR=P/'results/general_ocr_predictions.jsonl';ocr_seen={(z['arm'],z['crop_key']):z for z in read_rows(OCR)}
for i,(iid,wi) in enumerate(sel):
 iid=str(iid);wi=int(wi)
 with Image.open(IMAGES/(iid+'.jpg')) as im:clean=im.convert('RGB')
 blurred=blur_image(clean,2.)
 r=TD.render_crop(clean,words[iid],wi,cfg,area['mu'],area['sigma'],0,iid,keep_full=False,blurred=blurred)
 sample=TL.attach_target(TL.make_llm_sample(r,cfg,with_clean=False,with_target=False),counter,cfg)
 for arm,image,enhancer in [('raw',r.blur_crop,None),('R1',r.blur_crop,enh),('clean_oracle',r.clean_crop,None)]:
  key=(arm,sample.key)
  if key in ocr_seen:assert ocr_seen[key]['target']==sample.target_text;continue
  pred=TL.generate_text(model,processor,image,cfg,enhancer,'cuda:0')
  z={'arm':arm,'crop_key':sample.key,'image_id':iid,'target':sample.target_text,'pred':pred,'run_hash':run_hash}
  append(OCR,z);ocr_seen[key]=z
 if (i+1)%25==0:print('NB14_OCR',i+1,'/',len(sel),flush=True)
assert len(ocr_seen)==600
write(P/'results/ocr_complete.json',{'n_crops':200,'n_predictions':600,'run_hash':run_hash})
print('NB14_GPU_COMPLETE',flush=True)
