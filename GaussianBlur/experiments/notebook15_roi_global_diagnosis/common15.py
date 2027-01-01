"""Locked Notebook 15 inputs, letterbox geometry, and resume fingerprints."""
from __future__ import annotations
import hashlib,json,math,sys
from pathlib import Path
from PIL import Image
P=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook15_roi_global_diagnosis')
I=P/'input'
IMAGES=Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
MODEL_PATH=Path('/datastore/dungmt/textvqa/data/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3')
sys.path[:0]=[str(P/'source'),str(P)]
from src import checkpoint as CK,train_llm as TL
from src.config import get_config
from src.manifest import load_manifest
from src.blur import blur_image

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def write(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+'.tmp')
 with tmp.open('w',encoding='utf8') as f:f.write(json.dumps(obj,indent=2,ensure_ascii=False,default=float)+'\n');f.flush()
 tmp.replace(path)
def config():return json.loads((P/'config/experiment_config.json').read_text())
def expand_box(box,ratio,size):
 x1,y1,x2,y2=map(float,box);w,h=size;bw=x2-x1;bh=y2-y1
 return (max(0.,x1-ratio*bw),max(0.,y1-ratio*bh),min(float(w),x2+ratio*bw),min(float(h),y2+ratio*bh))
def render(entry):
 with Image.open(IMAGES/(entry.image_id+'.jpg')) as im:clean=im.convert('RGB')
 blur=blur_image(clean,2.)
 crops={}
 for ratio in (.20,.35,.50):
  if entry.roi_fallback=='full_image':box=(0.,0.,float(clean.width),float(clean.height))
  else:box=expand_box(entry.roi_bbox_original,ratio,clean.size)
  x1,y1,x2,y2=box
  ibox=(math.floor(x1),math.floor(y1),math.ceil(x2),math.ceil(y2))
  crops[ratio]={'bbox':box,'clean':clean.crop(ibox),'blur':blur.crop(ibox)}
 return clean,blur,crops
def letterbox(image,hw,color=(127,127,127)):
 h,w=hw;W,H=28*w,28*h
 scale=min(W/image.width,H/image.height)
 nw=max(1,min(W,round(image.width*scale)));nh=max(1,min(H,round(image.height*scale)))
 resized=image.resize((nw,nh),Image.Resampling.BICUBIC)
 canvas=Image.new('RGB',(W,H),color);canvas.paste(resized,((W-nw)//2,(H-nh)//2))
 return canvas

def preflight():
 c=config();cfg=get_config();cfg.paths.input_root=str(I);cfg.paths.work_root=str(P/'work')
 assert TL.llm_config_hash(cfg)=='8f6e2cb52947fb61'
 assert c['cohort_size']==1000 and c['blur_radius']==2. and MODEL_PATH.is_dir()
 assert sha(I/'nb06/no_psu_best.pt')==c['checkpoint_sha256']
 ref=CK.load_ckpt(str(I/'nb06/no_psu_best.pt'),TL.llm_config_hash(cfg))
 assert ref['step']==300 and ref['arm']=='no_psu' and set(ref['modules'])=={'enhancer'}
 manifest=load_manifest(str(I/'evaluation_manifest.json'));e=manifest.entries
 assert len(e)==1000 and len({z.question_id for z in e})==1000
 assert all(z.roi_source=='fallback_qwen3b_grounding' and z.blur_radius==2. for z in e)
 fallback=0;sizes={}
 for z in e:
  f=IMAGES/(z.image_id+'.jpg');assert f.is_file()
  with Image.open(f) as im:size=im.size
  sizes[z.image_id]=size
  if z.roi_fallback=='full_image':fallback+=1;continue
  assert z.roi_bbox_original is not None and z.roi_bbox_expanded is not None
  x1,y1,x2,y2=expand_box(z.roi_bbox_original,.20,size)
  assert max(abs(a-b) for a,b in zip((x1,y1,x2,y2),z.roi_bbox_expanded))<1.1,(z.question_id,(x1,y1,x2,y2),z.roi_bbox_expanded)
 assert fallback==20 and cfg.decoding.do_sample is False and cfg.decoding.num_beams==1
 files=sorted((P/'source/src').rglob('*.py'))+sorted(P.glob('*.py'))
 files += [P/'config/experiment_config.json',I/'evaluation_manifest.json',I/'nb06/no_psu_best.pt']
 hashes={str(f.relative_to(P)):sha(f) for f in files}
 run_hash=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
 lock={'run_hash':run_hash,'fingerprints':hashes,'n_questions':1000,'n_images':len(sizes),'fallback_full_image':fallback}
 dest=P/'config/run_lock.json'
 if dest.exists():assert json.loads(dest.read_text())==lock,'Source or inputs changed after run lock'
 else:write(dest,lock)
 write(P/'audit/data_integrity.json',{'n_questions':1000,'n_images':len(sizes),'fallback_full_image':fallback,'real_roi':1000-fallback,'roi_source':'fallback_qwen3b_grounding','radius':2.0,'run_hash':run_hash})
 write(P/'audit/checkpoint_audit.json',{'path':str((I/'nb06/no_psu_best.pt').resolve()),'sha256':c['checkpoint_sha256'],'step':300,'arm':'no_psu','modules':['enhancer'],'config_hash':TL.llm_config_hash(cfg)})
 return cfg,c,ref,manifest,run_hash
if __name__=='__main__':
 cfg,c,ref,m,h=preflight();print('NB15_PREFLIGHT_OK',len(m.entries),h,flush=True)
