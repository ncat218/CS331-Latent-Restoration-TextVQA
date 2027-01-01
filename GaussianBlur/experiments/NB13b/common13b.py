"""Locked Notebook 13 paths, manifests, and CPU preflight."""
from __future__ import annotations
import hashlib,json,random,sys
from pathlib import Path
P=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook13b_h200')
I,W=P/'input',P/'work'
IMAGES=Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
MODEL_PATH=Path('/datastore/dungmt/textvqa/data/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3')
sys.path[:0]=[str(P/'source'),str(P)]
from src import checkpoint as CK,train_llm as TL
from src.config import get_config
from src.manifest import load_manifest
from src.joint07 import VQATrainSample

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def write(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=float),encoding='utf8')
def config():return json.loads((P/'configs/experiment.json').read_text())
def settings():
 cfg=get_config();cfg.paths.input_root=str(I);cfg.paths.work_root=str(W)
 assert TL.llm_config_hash(cfg)=='8f6e2cb52947fb61'
 return cfg

def preflight():
 c=config();cfg=settings()
 assert MODEL_PATH.is_dir()
 assert sha(I/'nb06/no_psu_best.pt')==c['baseline_sha256']
 state=CK.load_ckpt(str(I/'nb06/no_psu_best.pt'),TL.llm_config_hash(cfg))
 assert state['step']==300 and state['arm']=='no_psu' and set(state['modules'])=={'enhancer'}
 v=json.loads((I/'vqa_train_manifest.json').read_text())['entries']
 g=json.loads((I/'training_roi_manifest.json').read_text())
 geometry={int(z['question_id']):z for z in g['geometry']}
 assert len(v)==len(geometry)==1200 and len({z['question_id'] for z in v})==1200
 assert g['n_real']==1185 and g['n_full_image']==15 and g['model_id']=='Qwen/Qwen2.5-VL-3B-Instruct'
 for z in v:
  q=int(z['question_id']);gg=geometry[q];assert z['image_id']==gg['image_id']
  assert (IMAGES/(z['image_id']+'.jpg')).is_file()
  w,h=gg['image_size_wh'];x1,y1,x2,y2=gg['bbox_expanded_xyxy']
  assert 0<=x1<x2<=w and 0<=y1<y2<=h
 manifest=load_manifest(str(I/'evaluation_manifest.json'))
 assert len(manifest.entries)==1000 and len({e.question_id for e in manifest.entries})==1000
 assert all(e.blur_radius==2.0 for e in manifest.entries)
 assert not ({z['image_id'] for z in v}&{e.image_id for e in manifest.entries})
 assert not ({z['question_id'] for z in v}&{e.question_id for e in manifest.entries})
 rng=random.Random(c['seed']);shuffled=sorted(v,key=lambda z:int(z['question_id']));rng.shuffle(shuffled)
 val=shuffled[:c['validation_questions']];train=shuffled[c['validation_questions']:]
 assert not ({z['image_id'] for z in train}&{z['image_id'] for z in val})
 schedule=[];epoch=[];i=0
 while len(schedule)<c['updates_per_arm']*c['microbatch_vqa']:
  epoch=list(train);random.Random(c['seed']+i+1).shuffle(epoch)
  schedule.extend(epoch);i+=1
 schedule=schedule[:c['updates_per_arm']*c['microbatch_vqa']]
 split={'seed':c['seed'],'train_qids':[z['question_id'] for z in train],
        'val_qids':[z['question_id'] for z in val],
        'vqa_schedule_qids':[z['question_id'] for z in schedule],
        'train_images':sorted({z['image_id'] for z in train}),
        'val_images':sorted({z['image_id'] for z in val}),
        'retrospective_eval':True}
 sp=P/'configs/split.json'
 if sp.exists():assert json.loads(sp.read_text())==split
 else:write(sp,split)
 files=[P/'film13b.py',P/'common13b.py',P/'train13b.py',P/'eval13b.py',P/'postprocess13b.py',P/'configs/experiment.json',sp,
        I/'nb06/no_psu_best.pt',I/'nb06/train_manifest.json',I/'nb06/holdout_manifest.json',
        I/'vqa_train_manifest.json',I/'training_roi_manifest.json',I/'evaluation_manifest.json',
        I/'recognition_selection.json',P/'source/src/enhancer.py',P/'source/src/qwen_wrap.py',
        P/'source/src/train_llm.py',P/'source/src/joint07.py',P/'source/src/roi.py']
 files+=sorted((P/'source/src').rglob('*.py'))
 fingerprints={str(x.relative_to(P)):sha(x) for x in files}
 run_hash=hashlib.sha256(json.dumps(fingerprints,sort_keys=True).encode()).hexdigest()
 lock={'run_hash':run_hash,'fingerprints':fingerprints,'baseline_step':300,'baseline_sha256':c['baseline_sha256']}
 lp=P/'configs/run_lock.json'
 if lp.exists():assert json.loads(lp.read_text())==lock
 else:write(lp,lock)
 write(P/'results/preflight.json',{'n_train_vqa':len(train),'n_val_vqa':len(val),'n_eval':len(manifest.entries),
       'roi_source':'fallback_qwen3b_grounding','run_hash':run_hash,
       'checkpoint_step':state['step'],'checkpoint_arm':state['arm'],
       'train_eval_image_overlap':0,'train_val_image_overlap':0})
 return cfg,c,state,train,val,schedule,geometry,manifest,run_hash

def sample(z,geometry):
 g=geometry[int(z['question_id'])]
 return VQATrainSample(question_id=int(z['question_id']),image_id=str(z['image_id']),
   question=z['question'],answers=list(z['answers']),target=z['target'],
   image_path=str(IMAGES/(z['image_id']+'.jpg')),
   roi_bbox_expanded=tuple(g['bbox_expanded_xyxy']),blur_radius=2.0,roi_fallback=g.get('fallback'))

if __name__=='__main__':
 cfg,c,state,train,val,schedule,geometry,manifest,run_hash=preflight()
 print('NB13B_PREFLIGHT_OK',len(train),len(val),len(manifest.entries),run_hash,flush=True)
