"""CPU checks of locked inputs, data identity, ROI geometry and Slurm readiness."""
from pathlib import Path
import hashlib
import json
import sys
from collections import Counter

PROJECT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook10_h200')
INPUT=PROJECT/'input'
sys.path.insert(0,str(PROJECT/'source'))
from src import checkpoint as CK, train_data as TD, train_llm as TL
from src.config import get_config
from src.data_textocr import load_textocr
from src.manifest import load_manifest

cfg=get_config()
assert TL.llm_config_hash(cfg)=='8f6e2cb52947fb61'
s=json.loads((INPUT/'training_severity_schedule.json').read_text())
assert len(s['radii'])==6400 and Counter(s['radii'])=={0:640,1:1280,2:2560,3:1280,4:640}
train=json.loads((INPUT/'nb06/train_manifest.json').read_text())
hold=json.loads((INPUT/'nb06/holdout_manifest.json').read_text())
history=[json.loads(x) for x in (INPUT/'nb06/train_log.jsonl').read_text().splitlines()]
assert len(history)==800 and [x['step'] for x in history]==list(range(1,801))
last=CK.load_ckpt(str(INPUT/'nb06/no_psu_last.pt'),TL.llm_config_hash(cfg))
best=CK.load_ckpt(str(INPUT/'nb06/no_psu_best.pt'),TL.llm_config_hash(cfg))
assert last['step']==800 and best['step']==300
assert last['arm']==best['arm']=='no_psu' and 'psu' not in last['modules']
assert [x['sample_keys'] for x in last['history']['train']]==[x['sample_keys'] for x in history]
words,_=load_textocr('train',ann_path=str(INPUT/'textocr_train.json'),return_sizes=True)
images=Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
pool=[(str(i),int(j)) for i,j in train['pool']]
held=[(str(i),int(j)) for i,j in hold['entries']]
assert len(held)==150 and set(i for i,_ in pool).isdisjoint(i for i,_ in held)
paths={i:str(images/f'{i}.jpg') for i,_ in pool+held}
assert all(Path(x).is_file() for x in paths.values())
assert all(i in words for i,_ in pool+held)
base=TD.TrainCropDataset(pool,words,paths,cfg,None,train['area_params'],'stream',False,False,False)
for i in range(8):
    sample=TL.make_llm_sample(base.render(i),cfg,with_target=True)
    assert sample.key==history[0]['sample_keys'][i]
manifest=load_manifest(str(INPUT/'evaluation_manifest.json'))
assert len(manifest.entries)==1000
assert all((images/f'{e.image_id}.jpg').is_file() for e in manifest.entries)
selection=json.loads((INPUT/'recognition_selection.json').read_text())
assert len(selection['entries'])==200
print(json.dumps({'cpu_preflight':'passed','train_pool':len(pool),'holdout':len(held),
    'sample_presentations':6400,'textvqa_questions':1000,'recognition_crops':200,
    'historical_initial_hash':last['initial_hash']},indent=2))
