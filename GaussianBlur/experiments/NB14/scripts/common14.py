"""Notebook 14 locked data and checkpoint checks; no GPU inference."""
from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
from PIL import Image
P=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook14_h200')
I=P/'input'
IMAGES=Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
MODEL_PATH=Path('/datastore/dungmt/textvqa/data/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3')
sys.path[:0]=[str(P/'source'),str(P/'scripts')]
from src import checkpoint as CK,train_llm as TL
from src.config import get_config
from src.manifest import load_manifest

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def write(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=float)+'\n',encoding='utf8')
def preflight():
 c=json.loads((P/'configs/experiment.json').read_text())
 cfg=get_config();cfg.paths.input_root=str(I);cfg.paths.work_root=str(P/'work')
 assert TL.llm_config_hash(cfg)=='8f6e2cb52947fb61'
 assert c['cohort_size']==1000 and c['blur_radius']==2. and c['primary_configs']==['O00','R1','O01','O10','O11']
 assert MODEL_PATH.is_dir() and sha(I/'nb06/no_psu_best.pt')==c['checkpoint_sha256']
 ref=CK.load_ckpt(str(I/'nb06/no_psu_best.pt'),TL.llm_config_hash(cfg))
 assert ref['step']==300 and ref['arm']=='no_psu' and set(ref['modules'])=={'enhancer'}
 manifest=load_manifest(str(I/'evaluation_manifest.json'))
 assert len(manifest.entries)==1000 and len({e.question_id for e in manifest.entries})==1000
 assert all(e.blur_radius==2. and e.roi_source=='fallback_qwen3b_grounding' for e in manifest.entries)
 sizes={}
 for e in manifest.entries:
  f=IMAGES/(e.image_id+'.jpg');assert f.is_file(),f
  if e.image_id not in sizes:
   with Image.open(f) as im:sizes[e.image_id]=im.size
  w,h=sizes[e.image_id]
  if e.roi_fallback!='full_image':
   x1,y1,x2,y2=e.roi_bbox_expanded
   assert 0<=x1<x2<=w and 0<=y1<y2<=h,(e.question_id,e.image_id,e.roi_bbox_expanded,(w,h))
 assert cfg.decoding.do_sample is False and cfg.decoding.num_beams==1
 files=sorted((P/'source/src').rglob('*.py'))+sorted((P/'scripts').glob('*.py'))
 files += [P/'configs/experiment.json',I/'evaluation_manifest.json',I/'recognition_selection.json',I/'textocr_val.json',I/'nb06/no_psu_best.pt']
 hashes={str(f.relative_to(P)):sha(f) for f in files}
 run_hash=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
 lock={'run_hash':run_hash,'fingerprints':hashes,'n_questions':1000,'n_images':len(sizes),'n_unique_rois':len({(e.image_id,tuple(e.roi_bbox_expanded or [])) for e in manifest.entries})}
 dest=P/'configs/run_lock.json'
 if dest.exists():assert json.loads(dest.read_text())==lock,'Input/source changed after lock'
 else:write(dest,lock)
 write(P/'audit/preflight.json',{'run_hash':run_hash,'checkpoint_step':300,'checkpoint_sha256':c['checkpoint_sha256'],'n_questions':1000,'n_images':len(sizes),'n_unique_rois':lock['n_unique_rois'],'roi_source':'fallback_qwen3b_grounding','validation':'image and ROI bounds checked'})
 return cfg,c,ref,manifest,run_hash
if __name__=='__main__':
 cfg,c,ref,manifest,rh=preflight();print('NB14_PREFLIGHT_OK',len(manifest.entries),rh,flush=True)
