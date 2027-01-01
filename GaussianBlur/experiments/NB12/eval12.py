"""Resumable paired radius-2 OCR and fixed-ROI TextVQA evaluation."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
from PIL import Image

PROJECT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook12_h200')
INPUT,WORK=PROJECT/'input',PROJECT/'work'
sys.path[:0]=[str(PROJECT/'source'),str(PROJECT)]
from cam12 import CamEnhancer
from targets12 import N_CLASSES
from src import checkpoint as CK,qwen_wrap as Q,train_data as TD,train_llm as TL
from src.blur import blur_image
from src.config import get_config
from src.data_textocr import load_textocr
from src.enhancer import Enhancer
from src.manifest import load_manifest,manifest_hash
from src.metrics import vqa_accuracy

RADIUS=2.
BRANCHES=('b','c','d','e0','e','f','g','h','h0')
ARMS=('raw','a800','a_best')+tuple(x+'800' for x in BRANCHES)+tuple(x+'_best' for x in BRANCHES)
IMAGES=Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def append(path,row):
    with path.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False,default=float)+'\n');f.flush()
def latest(path,field):
    result={}
    if path.is_file():
        raw=path.read_bytes()
        if raw and raw[-1:]!=b'\n':
            cut=raw.rfind(b'\n')+1
            (path.parent/(path.name+'.interrupted_tail')).write_bytes(raw[cut:])
            with path.open('r+b') as f:f.truncate(cut)
            raw=raw[:cut]
        for line in raw.splitlines():
            x=json.loads(line);result[(x['arm'],x[field])]=x
    return result
def weights_hash(state):
    h=hashlib.sha256()
    for key,tensor in sorted(state['modules']['enhancer'].items()):
        h.update(key.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

cfg=get_config();cfg.paths.input_root,cfg.paths.work_root=str(INPUT),str(WORK)
assert TL.llm_config_hash(cfg)=='8f6e2cb52947fb61'
assert cfg.decoding.do_sample is False and cfg.decoding.num_beams==1
manifest=load_manifest(str(INPUT/'evaluation_manifest.json'))
assert len(manifest.entries)==1000 and all(e.blur_radius==2. for e in manifest.entries)
selection=json.loads((INPUT/'recognition_selection.json').read_text())
fixed=[(str(i),int(j)) for i,j in selection['entries']]
assert len(fixed)==200 and len({i for i,_ in fixed})==200
area=json.loads((INPUT/'nb06/train_manifest.json').read_text())['area_params']

prior=json.loads((INPUT/'nb09_run_lock.json').read_text())
for name in ('qwen_wrap.py','eval_runner.py','train_llm.py','train_data.py','blur.py','enhancer.py','metrics.py'):
    assert sha(PROJECT/'source/src'/name)==prior['source_hashes']['source/src/'+name]
for local,previous in (('evaluation_manifest.json','evaluation_manifest.json'),
    ('recognition_selection.json','recognition_selection.json'),
    ('nb06/train_manifest.json','train_manifest.json'),('nb06/no_psu_best.pt','no_psu_best.pt')):
    assert sha(INPUT/local)==prior['source_hashes']['input/'+previous]
assert manifest_hash(manifest)==prior['manifest_content_hash']

paths={'a800':INPUT/'nb06/no_psu_last.pt','a_best':INPUT/'nb06/no_psu_best.pt'}
for arm in BRANCHES:
    paths[arm+'800']=WORK/'checkpoints'/arm/'step_800.pt'
    paths[arm+'_best']=WORK/'checkpoints'/arm/'best.pt'
training_lock=json.loads((WORK/'training_run_lock.json').read_text())['run_hash']
states={}
for arm,path in paths.items():
    state=CK.load_ckpt(str(path),TL.llm_config_hash(cfg))
    assert 'psu' not in state['modules']
    if arm.endswith('800'):assert state['step']==800
    else:assert state['step'] in range(100,801,100)
    if arm not in ('a800','a_best'):
        branch=arm[:-3] if arm.endswith('800') else arm[:-5]
        assert state['run_hash']==training_lock and state['arm']==branch
    else:assert state['arm']=='no_psu'
    states[arm]=state
shas={arm:sha(path) for arm,path in paths.items()}
weight_shas={arm:weights_hash(state) for arm,state in states.items()}
lock={'source_hashes':{p.name:sha(p) for p in (PROJECT/'eval12.py',PROJECT/'cam12.py',
    PROJECT/'source/src/qwen_wrap.py',PROJECT/'source/src/train_llm.py',
    PROJECT/'source/src/train_data.py',PROJECT/'source/src/blur.py',PROJECT/'source/src/metrics.py')},
    'checkpoint_shas':shas,'weight_shas':weight_shas,
    'evaluation_manifest_sha256':sha(INPUT/'evaluation_manifest.json'),
    'recognition_selection_sha256':sha(INPUT/'recognition_selection.json'),
    'nb09_run_hash':prior['run_hash']}
lock_path=WORK/'evaluation_lock.json'
if lock_path.exists():assert json.loads(lock_path.read_text())==lock
else:lock_path.write_text(json.dumps(lock,indent=2))

vqa_path=WORK/'textvqa_predictions.jsonl';rec_path=WORK/'recognition_predictions.jsonl'
vqa_done=latest(vqa_path,'question_id');rec_done=latest(rec_path,'crop_key')
for path,field,target,done in ((INPUT/'nb09_textvqa_predictions.jsonl','question_id',vqa_path,vqa_done),
                               (INPUT/'nb09_recognition_predictions.jsonl','crop_key',rec_path,rec_done)):
    for line in path.read_text().splitlines():
        old=json.loads(line)
        if old['radius']!=RADIUS:continue
        arm='raw' if old['arm']=='raw' else 'a_best'
        key=(arm,old[field])
        if key not in done:
            row=dict(old,arm=arm,provenance='Notebook 09 verified reuse')
            append(target,row);done[key]=row
assert sum(k[0] in ('raw','a_best') for k in vqa_done)==2000
assert sum(k[0] in ('raw','a_best') for k in rec_done)==400

model,processor,info=Q.load_qwen(cfg,max_pixels=Q.GLOBAL_MAX_PIXELS,min_pixels=Q.MIN_PIXELS)
model.eval();assert all(not p.requires_grad for p in model.parameters())
visual,guard=Q.get_visual(model),info['guard']
counter=TL.make_counter(processor)
enhancers={'a':Enhancer(cfg).to('cuda:0').eval()}
for arm in BRANCHES:enhancers[arm]=CamEnhancer(cfg,arm,N_CLASSES).to('cuda:0').eval()
for net in enhancers.values():
    for p in net.parameters():p.requires_grad_(False)
active={}
def branch_for(arm):
    return 'a' if arm.startswith('a') else arm[:-3] if arm.endswith('800') else arm[:-5]
def activate(arm):
    branch=branch_for(arm)
    if active.get(branch)!=arm:
        enhancers[branch].load_state_dict(states[arm]['modules']['enhancer'],strict=True)
        active[branch]=arm
    net=enhancers[branch]
    # Auxiliary-only B/E0/E have the same output as their trained historical
    # base Enhancer. Omit their unused heads from real inference.
    return net.base if branch in ('b','e0','e') else net
def identical_source(arm):
    if not arm.endswith('_best'):return None
    other=arm[:-5]+'800'
    return other if weight_shas[arm]==weight_shas[other] else None
def vqa_inputs(entry):
    with Image.open(IMAGES/f'{entry.image_id}.jpg') as im:clean=im.convert('RGB')
    image=blur_image(clean,RADIUS)
    if entry.roi_fallback=='full_image':return image,image.copy()
    x1,y1,x2,y2=entry.roi_bbox_expanded
    assert 0<=x1<x2<=clean.width and 0<=y1<y2<=clean.height
    return image,image.crop((math.floor(x1),math.floor(y1),math.ceil(x2),math.ceil(y2)))

for index,entry in enumerate(manifest.entries):
    image,roi=vqa_inputs(entry)
    digest=hashlib.sha256(image.tobytes()+roi.tobytes()).hexdigest()
    qid=int(entry.question_id)
    for arm in ('raw','a_best'):
        old=vqa_done[(arm,qid)]
        assert old['image_id']==str(entry.image_id) and old['input_sha256']==digest
        assert old['vqa_acc']==vqa_accuracy(old['pred'],entry.answers)
    for arm in ARMS:
        if arm in ('raw','a_best'):continue
        key=(arm,qid)
        if key in vqa_done:
            assert vqa_done[key]['error'] is None and vqa_done[key]['input_sha256']==digest
            continue
        same=identical_source(arm)
        if same:
            row=dict(vqa_done[(same,qid)],arm=arm,provenance='identical model weights')
        else:
            net=activate(arm);start=time.monotonic()
            with Q.EnhancedROIHook(visual,net,1,cfg.vit_tap_levels) as hook:
                result=Q.generate_answer(model,processor,image,entry.question,cfg,roi,guard)
            assert hook.calls==1 and not result['vision_nonfinite'] and not result['nonfinite_scores']
            row={'radius':RADIUS,'arm':arm,'question_id':qid,'image_id':str(entry.image_id),
                 'input_sha256':digest,'error':None,**result,'pred':result['raw'].strip(),
                 'latency_s':time.monotonic()-start,'checkpoint_sha256':shas[arm]}
            row['vqa_acc']=vqa_accuracy(row['pred'],entry.answers)
        append(vqa_path,row);vqa_done[key]=row
    if (index+1)%25==0:print('NB12_VQA',index+1,flush=True)

rwords,_=load_textocr('val',ann_path=str(INPUT/'textocr_val.json'),return_sizes=True)
for index,(image_id,word_index) in enumerate(fixed):
    with Image.open(IMAGES/f'{image_id}.jpg') as im:clean=im.convert('RGB')
    blurred=blur_image(clean,RADIUS)
    render=TD.render_crop(clean,rwords[image_id],word_index,cfg,area['mu'],area['sigma'],
                          0,image_id,keep_full=False,blurred=blurred)
    sample=TL.attach_target(TL.make_llm_sample(render,cfg,with_clean=False,with_target=False),counter,cfg)
    for arm in ('raw','a_best'):
        old=rec_done[(arm,sample.key)]
        assert old['image_id']==image_id and old['target']==sample.target_text
        assert old['crop_box']==list(render.crop_box)
    for arm in ARMS:
        if arm in ('raw','a_best'):continue
        key=(arm,sample.key)
        if key in rec_done:
            assert rec_done[key]['target']==sample.target_text and rec_done[key]['error'] is None
            continue
        same=identical_source(arm)
        if same:
            row=dict(rec_done[(same,sample.key)],arm=arm,provenance='identical model weights')
        else:
            net=activate(arm);start=time.monotonic()
            pred=TL.generate_text(model,processor,sample.blur_crop,cfg,net,'cuda:0')
            row={'radius':RADIUS,'arm':arm,'crop_key':sample.key,'image_id':image_id,
                 'crop_box':list(render.crop_box),'target':sample.target_text,
                 'error':None,'pred':pred,'latency_s':time.monotonic()-start,
                 'checkpoint_sha256':shas[arm]}
        append(rec_path,row);rec_done[key]=row
    if (index+1)%25==0:print('NB12_OCR',index+1,flush=True)
assert len(vqa_done)==len(ARMS)*1000 and len(rec_done)==len(ARMS)*200
print('NB12_EVALUATION_COMPLETE',flush=True)
