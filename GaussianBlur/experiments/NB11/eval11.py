"""Resumable radius-2 TextVQA and OCR evaluation of A/B/C/D."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
from PIL import Image

PROJECT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook11_h200')
INPUT,WORK=PROJECT/'input',PROJECT/'work'
sys.path.insert(0,str(PROJECT/'source'))
from src import checkpoint as CK,qwen_wrap as Q,train_data as TD,train_llm as TL
from src.blur import blur_image
from src.config import get_config
from src.data_textocr import load_textocr
from src.enhancer import Enhancer
from src.manifest import load_manifest,manifest_hash
from src.metrics import vqa_accuracy

RADIUS=2.0
ARMS=('raw','a800','b800','c800','d800','a_best','b_best','c_best','d_best')
IMAGES=Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def append(path,row):
    with path.open('a',encoding='utf8') as f:
        f.write(json.dumps(row,ensure_ascii=False,default=float)+'\n');f.flush()
def latest(path,field):
    result={}
    if path.is_file():
        for line in path.read_text(encoding='utf8').splitlines():
            x=json.loads(line);result[(x['arm'],x[field])]=x
    return result

cfg=get_config();cfg.paths.input_root,cfg.paths.work_root=str(INPUT),str(WORK)
assert TL.llm_config_hash(cfg)=='8f6e2cb52947fb61'
assert cfg.decoding.do_sample is False and cfg.decoding.num_beams==1
manifest=load_manifest(str(INPUT/'evaluation_manifest.json'))
assert len(manifest.entries)==1000 and all(e.blur_radius==2. for e in manifest.entries)
selection=json.loads((INPUT/'recognition_selection.json').read_text())
fixed=[(str(i),int(j)) for i,j in selection['entries']]
assert len(fixed)==200 and len({i for i,_ in fixed})==200
area=json.loads((INPUT/'nb06/train_manifest.json').read_text())['area_params']

# Notebook 09 raw and A-best rows may be reused only with matching source hashes,
# exact manifest, checkpoint, and fresh per-question image+ROI digest checks.
prior=json.loads((INPUT/'nb09_run_lock.json').read_text())
for name in ('qwen_wrap.py','eval_runner.py','train_llm.py','train_data.py','blur.py','enhancer.py','metrics.py'):
    assert sha(PROJECT/'source/src'/name)==prior['source_hashes']['source/src/'+name]
for local,previous in (('evaluation_manifest.json','evaluation_manifest.json'),
    ('recognition_selection.json','recognition_selection.json'),
    ('nb06/train_manifest.json','train_manifest.json'),
    ('nb06/no_psu_best.pt','no_psu_best.pt')):
    assert sha(INPUT/local)==prior['source_hashes']['input/'+previous]
assert manifest_hash(manifest)==prior['manifest_content_hash']
states={}
paths={'a800':INPUT/'nb06/no_psu_last.pt','a_best':INPUT/'nb06/no_psu_best.pt'}
for arm in 'bcd':
    paths[arm+'800']=WORK/'checkpoints'/arm/'step_800.pt'
    paths[arm+'_best']=WORK/'checkpoints'/arm/'best.pt'
training_lock=json.loads((WORK/'training_run_lock.json').read_text())['run_hash']
for arm,path in paths.items():
    state=CK.load_ckpt(str(path),TL.llm_config_hash(cfg))
    assert 'psu' not in state['modules']
    if arm.endswith('800'):assert state['step']==800
    else:assert state['step'] in range(100,801,100)
    if arm[0] in 'bcd':
        assert state['run_hash']==training_lock and state['arm']==arm[0]
    else:assert state['arm']=='no_psu'
    states[arm]=state
shas={arm:sha(path) for arm,path in paths.items()}
lock={'source_hashes':{p.name:sha(p) for p in (PROJECT/'eval11.py',PROJECT/'source/src/qwen_wrap.py',
    PROJECT/'source/src/train_llm.py',PROJECT/'source/src/train_data.py',PROJECT/'source/src/blur.py',
    PROJECT/'source/src/metrics.py')},'checkpoint_shas':shas,
    'evaluation_manifest_sha256':sha(INPUT/'evaluation_manifest.json'),
    'recognition_selection_sha256':sha(INPUT/'recognition_selection.json'),
    'nb09_run_hash':prior['run_hash']}
lock_path=WORK/'evaluation_lock.json'
if lock_path.exists():assert json.loads(lock_path.read_text())==lock
else:lock_path.write_text(json.dumps(lock,indent=2))

vqa_path=WORK/'textvqa_predictions.jsonl';rec_path=WORK/'recognition_predictions.jsonl'
vqa_done=latest(vqa_path,'question_id');rec_done=latest(rec_path,'crop_key')
for line in (INPUT/'nb09_textvqa_predictions.jsonl').read_text().splitlines():
    x=json.loads(line)
    if x['radius']!=RADIUS:continue
    arm='raw' if x['arm']=='raw' else 'a_best'
    key=(arm,x['question_id'])
    if key not in vqa_done:
        y=dict(x,arm=arm,provenance='Notebook 09 verified reuse')
        append(vqa_path,y);vqa_done[key]=y
for line in (INPUT/'nb09_recognition_predictions.jsonl').read_text().splitlines():
    x=json.loads(line)
    if x['radius']!=RADIUS:continue
    arm='raw' if x['arm']=='raw' else 'a_best'
    key=(arm,x['crop_key'])
    if key not in rec_done:
        y=dict(x,arm=arm,provenance='Notebook 09 verified reuse')
        append(rec_path,y);rec_done[key]=y
assert len([k for k in vqa_done if k[0] in ('raw','a_best')])==2000
assert len([k for k in rec_done if k[0] in ('raw','a_best')])==400

model,processor,info=Q.load_qwen(cfg,max_pixels=Q.GLOBAL_MAX_PIXELS,min_pixels=Q.MIN_PIXELS)
model.eval();assert all(not p.requires_grad for p in model.parameters())
visual,guard=Q.get_visual(model),info['guard']
counter=TL.make_counter(processor)
enhancer=Enhancer(cfg).to('cuda:0').eval()
for p in enhancer.parameters():p.requires_grad_(False)
active=None
def activate(arm):
    global active
    if active!=arm:
        enhancer.load_state_dict(states[arm]['modules']['enhancer'],strict=True)
        active=arm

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
    for arm in ARMS[1:]:
        if arm=='a_best':continue
        key=(arm,qid)
        if key in vqa_done:
            assert vqa_done[key]['error'] is None and vqa_done[key]['input_sha256']==digest
            continue
        other=arm[0]+'800'
        if arm.endswith('_best') and shas[arm]==shas[other]:
            row=dict(vqa_done[(other,qid)],arm=arm,provenance='identical step800 checkpoint')
        else:
            activate(arm);start=time.monotonic()
            with Q.EnhancedROIHook(visual,enhancer,1,cfg.vit_tap_levels) as hook:
                result=Q.generate_answer(model,processor,image,entry.question,cfg,roi,guard)
            assert hook.calls==1 and not result['vision_nonfinite'] and not result['nonfinite_scores']
            row={'radius':RADIUS,'arm':arm,'question_id':qid,'image_id':str(entry.image_id),
                 'input_sha256':digest,'error':None,**result,'pred':result['raw'].strip(),
                 'latency_s':time.monotonic()-start,'checkpoint_sha256':shas[arm]}
            row['vqa_acc']=vqa_accuracy(row['pred'],entry.answers)
        append(vqa_path,row);vqa_done[key]=row
    if (index+1)%50==0:print('NB11_VQA',index+1,flush=True)

rwords,_=load_textocr('val',ann_path=str(INPUT/'textocr_val.json'),return_sizes=True)
geometry={}
for index,(image_id,word_index) in enumerate(fixed):
    with Image.open(IMAGES/f'{image_id}.jpg') as im:clean=im.convert('RGB')
    blurred=blur_image(clean,RADIUS)
    render=TD.render_crop(clean,rwords[image_id],word_index,cfg,area['mu'],area['sigma'],
                          0,image_id,keep_full=False,blurred=blurred)
    if image_id in geometry:assert geometry[image_id]==render.crop_box
    else:geometry[image_id]=render.crop_box
    sample=TL.attach_target(TL.make_llm_sample(render,cfg,with_clean=False,with_target=False),counter,cfg)
    for arm in ('raw','a_best'):
        old=rec_done[(arm,sample.key)]
        assert old['image_id']==image_id and old['target']==sample.target_text
        assert old['crop_box']==list(render.crop_box)
    for arm in ARMS[1:]:
        if arm=='a_best':continue
        key=(arm,sample.key)
        if key in rec_done:
            assert rec_done[key]['target']==sample.target_text and rec_done[key]['error'] is None
            continue
        other=arm[0]+'800'
        if arm.endswith('_best') and shas[arm]==shas[other]:
            row=dict(rec_done[(other,sample.key)],arm=arm,provenance='identical step800 checkpoint')
        else:
            activate(arm);start=time.monotonic()
            pred=TL.generate_text(model,processor,sample.blur_crop,cfg,enhancer,'cuda:0')
            row={'radius':RADIUS,'arm':arm,'crop_key':sample.key,'image_id':image_id,
                'crop_box':list(render.crop_box),'target':sample.target_text,
                'error':None,'pred':pred,'latency_s':time.monotonic()-start,
                'checkpoint_sha256':shas[arm]}
        append(rec_path,row);rec_done[key]=row
    if (index+1)%25==0:print('NB11_OCR',index+1,flush=True)
assert len(vqa_done)==len(ARMS)*1000 and len(rec_done)==len(ARMS)*200
feature_path=WORK/'feature_diagnostics.jsonl'
feature_done=latest(feature_path,'crop_key')
preprocess=Q.make_preprocess(processor)
for image_id,word_index in fixed[:20]:
    with Image.open(IMAGES/f'{image_id}.jpg') as im:clean=im.convert('RGB')
    blurred=blur_image(clean,RADIUS)
    render=TD.render_crop(clean,rwords[image_id],word_index,cfg,area['mu'],area['sigma'],
                          0,image_id,keep_full=False,blurred=blurred)
    pv,grid=preprocess(render.blur_crop)
    pvc,gridc=preprocess(render.clean_crop)
    assert grid==gridc
    features=Q.vision_features(visual,pv,torch.tensor([grid],device='cuda:0'))
    clean_features=Q.vision_features(visual,pvc,torch.tensor([grid],device='cuda:0'),want_levels=False)
    raw=features.post.float();reference=clean_features.post.float()
    for arm in ('a800','b800','c800','d800'):
        key=(arm,render.key)
        if key in feature_done:continue
        activate(arm)
        with torch.no_grad():
            enhanced=enhancer(features.levels,raw,features.merged_hw)
            delta=enhancer.alpha*enhancer.delta(features.levels,raw,features.merged_hw)
            residual=(enhanced-raw).norm(dim=1)/raw.norm(dim=1).clamp_min(1e-6)
            cap=delta.norm(dim=1)/raw.norm(dim=1).clamp_min(1e-6)
            cosine_raw=torch.nn.functional.cosine_similarity(raw,reference,dim=1)
            cosine_enh=torch.nn.functional.cosine_similarity(enhanced,reference,dim=1)
        row={'arm':arm,'crop_key':render.key,'image_id':image_id,
            'residual_ratio':float(residual.mean()),
            'cap_saturation_fraction':float((cap>=enhancer.max_rel-1e-6).float().mean()),
            'raw_clean_cosine':float(cosine_raw.mean()),
            'enhanced_clean_cosine':float(cosine_enh.mean())}
        append(feature_path,row);feature_done[key]=row
print('NB11_EVALUATION_COMPLETE',flush=True)
