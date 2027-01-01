"""Paired five-radius evaluation of historical fixed and new multi checkpoints."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
from PIL import Image

PROJECT = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook10_h200')
INPUT, WORK = PROJECT/'input', PROJECT/'work'
sys.path.insert(0, str(PROJECT/'source'))
from src import checkpoint as CK, eval_runner as ER, qwen_wrap as Q, train_data as TD, train_llm as TL
from src.blur import blur_image
from src.config import get_config
from src.data_textocr import load_textocr
from src.enhancer import Enhancer
from src.manifest import load_manifest, manifest_hash
from src.metrics import vqa_accuracy

RADII = (0., 1., 2., 3., 4.)
ARMS = ('raw', 'fixed_best', 'fixed800', 'multi800', 'multi_best')
IMAGES = Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def append(path, row):
    with path.open('a', encoding='utf8') as f:
        f.write(json.dumps(row, ensure_ascii=False, default=float)+'\n')
        f.flush()

def rows(path, key):
    result = {}
    if path.is_file():
        for line in path.read_text(encoding='utf8').splitlines():
            x = json.loads(line)
            result[(float(x['radius']), x['arm'], x[key])] = x
    return result

cfg = get_config()
cfg.paths.input_root, cfg.paths.work_root = str(INPUT), str(WORK)
assert TL.llm_config_hash(cfg) == '8f6e2cb52947fb61'
assert cfg.decoding.do_sample is False and cfg.decoding.num_beams == 1
assert cfg.enhancer.max_rel_update == .5 and cfg.vit_tap_levels == [7, 15, 23, 31]
manifest = load_manifest(str(INPUT/'evaluation_manifest.json'))
selection = json.loads((INPUT/'recognition_selection.json').read_text())
fixed = [(str(i), int(j)) for i,j in selection['entries']]
assert len(manifest.entries) == 1000 and len(fixed) == 200
assert len({int(e.question_id) for e in manifest.entries}) == 1000
assert len({i for i,_ in fixed}) == 200
assert all(e.blur_radius == 2. for e in manifest.entries)
area = json.loads((INPUT/'nb06/train_manifest.json').read_text())['area_params']

# Reuse Notebook 09 predictions only after all relevant input and implementation
# identities have been checked. The original rows are copied with provenance.
prior_lock = json.loads((INPUT/'nb09_run_lock.json').read_text())
prior_hashes = prior_lock['source_hashes']
for name in ('qwen_wrap.py','eval_runner.py','train_llm.py','train_data.py',
             'blur.py','enhancer.py','metrics.py'):
    assert sha(PROJECT/'source/src'/name) == prior_hashes['source/src/'+name], name
for local, old in (('evaluation_manifest.json','evaluation_manifest.json'),
                   ('recognition_selection.json','recognition_selection.json'),
                   ('nb06/train_manifest.json','train_manifest.json'),
                   ('nb06/no_psu_best.pt','no_psu_best.pt')):
    assert sha(INPUT/local) == prior_hashes['input/'+old], local
assert manifest_hash(manifest) == prior_lock['manifest_content_hash']
assert sha(INPUT/'nb06/no_psu_best.pt') == '57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54'
prior_vqa = rows(INPUT/'nb09_textvqa_predictions.jsonl','question_id')
prior_rec = rows(INPUT/'nb09_recognition_predictions.jsonl','crop_key')
assert len(prior_vqa) == 10000 and len(prior_rec) == 2000
assert all(x['error'] is None for x in prior_vqa.values())
assert all(x['error'] is None for x in prior_rec.values())
vqa_path, rec_path = WORK/'textvqa_predictions.jsonl', WORK/'recognition_predictions.jsonl'
vqa_done, rec_done = rows(vqa_path,'question_id'), rows(rec_path,'crop_key')
for (radius, arm, qid), x in prior_vqa.items():
    new_arm = 'fixed_best' if arm == 'enhanced' else 'raw'
    key = (radius,new_arm,qid)
    if key not in vqa_done:
        y = dict(x, arm=new_arm, provenance='Notebook 09 verified reuse')
        append(vqa_path,y); vqa_done[key] = y
for (radius, arm, crop_key), x in prior_rec.items():
    new_arm = 'fixed_best' if arm == 'enhanced' else 'raw'
    key = (radius,new_arm,crop_key)
    if key not in rec_done:
        y = dict(x, arm=new_arm, provenance='Notebook 09 verified reuse')
        append(rec_path,y); rec_done[key] = y

states = {}
for arm, path, expect in (
    ('fixed_best',INPUT/'nb06/no_psu_best.pt',300),
    ('fixed800',INPUT/'nb06/no_psu_last.pt',800),
    ('multi800',WORK/'checkpoints/multi/step_800.pt',800),
    ('multi_best',WORK/'checkpoints/multi/best.pt',None)):
    state = CK.load_ckpt(str(path), TL.llm_config_hash(cfg))
    if expect is None: assert state['step'] in range(100,801,100)
    else: assert state['step'] == expect
    assert 'psu' not in state['modules']
    if arm.startswith('multi'):
        assert state['arm'] == 'multi'
        assert state['run_hash'] == json.loads((WORK/'run_lock.json').read_text())['run_hash']
    else: assert state['arm'] == 'no_psu'
    states[arm] = state
checkpoint_shas = {arm: sha(path) for arm,path in (
    ('fixed_best',INPUT/'nb06/no_psu_best.pt'),('fixed800',INPUT/'nb06/no_psu_last.pt'),
    ('multi800',WORK/'checkpoints/multi/step_800.pt'),('multi_best',WORK/'checkpoints/multi/best.pt'))}
eval_lock = {'source_hashes': {p.name:sha(p) for p in (PROJECT/'eval10.py',PROJECT/'source/src/qwen_wrap.py',
    PROJECT/'source/src/eval_runner.py',PROJECT/'source/src/train_llm.py',PROJECT/'source/src/train_data.py',
    PROJECT/'source/src/blur.py',PROJECT/'source/src/metrics.py')},
    'manifest_sha256':sha(INPUT/'evaluation_manifest.json'),
    'recognition_selection_sha256':sha(INPUT/'recognition_selection.json'),
    'checkpoint_shas':checkpoint_shas,'nb09_run_hash':prior_lock['run_hash']}
lock_file = WORK/'evaluation_lock.json'
if lock_file.exists(): assert json.loads(lock_file.read_text()) == eval_lock
else: lock_file.write_text(json.dumps(eval_lock,indent=2))
print('EVAL10_PROVENANCE_OK',checkpoint_shas,flush=True)

model,processor,info = Q.load_qwen(cfg,max_pixels=Q.GLOBAL_MAX_PIXELS,min_pixels=Q.MIN_PIXELS)
model.eval(); assert all(not p.requires_grad for p in model.parameters())
visual,guard = Q.get_visual(model),info['guard']
counter = TL.make_counter(processor)
enhancer = Enhancer(cfg).to('cuda:0').eval()
for p in enhancer.parameters(): p.requires_grad_(False)
assert all(p.dtype == torch.float32 for p in enhancer.parameters())
active_arm = None
def activate(arm):
    global active_arm
    if active_arm != arm:
        enhancer.load_state_dict(states[arm]['modules']['enhancer'],strict=True)
        active_arm = arm

def vqa_inputs(entry, radius):
    path = IMAGES/f'{entry.image_id}.jpg'
    with Image.open(path) as im: clean = im.convert('RGB')
    global_image = clean if radius == 0 else blur_image(clean,radius)
    if entry.roi_fallback == 'full_image': return global_image,global_image.copy()
    x1,y1,x2,y2 = entry.roi_bbox_expanded
    assert 0 <= x1 < x2 <= clean.width and 0 <= y1 < y2 <= clean.height
    return global_image,global_image.crop((math.floor(x1),math.floor(y1),math.ceil(x2),math.ceil(y2)))

# Verify reused records against fresh image/ROI bytes at every question and radius.
for radius in RADII:
    for index,entry in enumerate(manifest.entries):
        global_image,roi = vqa_inputs(entry,radius)
        digest = hashlib.sha256(global_image.tobytes()+roi.tobytes()).hexdigest()
        qid = int(entry.question_id)
        for arm in ('raw','fixed_best'):
            old = vqa_done[(radius,arm,qid)]
            assert old['image_id'] == str(entry.image_id) and old['input_sha256'] == digest
            assert old['vqa_acc'] == vqa_accuracy(old['pred'],entry.answers)
        for arm in ('fixed800','multi800','multi_best'):
            key = (radius,arm,qid)
            if key in vqa_done:
                assert vqa_done[key]['input_sha256'] == digest and vqa_done[key]['error'] is None
                continue
            if arm == 'multi_best' and checkpoint_shas[arm] == checkpoint_shas['multi800']:
                source = vqa_done[(radius,'multi800',qid)]
                row = dict(source,arm=arm,provenance='identical multi800 checkpoint')
            else:
                activate(arm)
                start = time.monotonic()
                with Q.EnhancedROIHook(visual,enhancer,1,cfg.vit_tap_levels) as hook:
                    result = Q.generate_answer(model,processor,global_image,entry.question,cfg,roi,guard)
                assert hook.calls == 1 and not result['vision_nonfinite'] and not result['nonfinite_scores']
                row = {'radius':radius,'arm':arm,'question_id':qid,'image_id':str(entry.image_id),
                    'input_sha256':digest,'error':None,**result,'pred':result['raw'].strip(),
                    'latency_s':time.monotonic()-start,'checkpoint_sha256':checkpoint_shas[arm]}
                row['vqa_acc'] = vqa_accuracy(row['pred'],entry.answers)
            append(vqa_path,row);vqa_done[key]=row
        if (index+1)%50==0: print('VQA10',radius,index+1,flush=True)
    print('VQA10_RADIUS_DONE',radius,flush=True)

rwords,_ = load_textocr('val',ann_path=str(INPUT/'textocr_val.json'),return_sizes=True)
geometry = {}
for radius in RADII:
    for index,(image_id,word_index) in enumerate(fixed):
        with Image.open(IMAGES/f'{image_id}.jpg') as im: clean = im.convert('RGB')
        degraded = clean if radius == 0 else blur_image(clean,radius)
        render = TD.render_crop(clean,rwords[image_id],word_index,cfg,area['mu'],area['sigma'],
                                0,image_id,keep_full=False,blurred=degraded)
        if image_id in geometry: assert render.crop_box == geometry[image_id]
        else: geometry[image_id] = render.crop_box
        sample = TL.make_llm_sample(render,cfg,with_clean=False,with_target=False)
        TL.attach_target(sample,counter,cfg)
        for arm in ('raw','fixed_best'):
            old = rec_done[(radius,arm,sample.key)]
            assert old['image_id'] == image_id and old['crop_box'] == list(render.crop_box)
            assert old['target'] == sample.target_text
        for arm in ('fixed800','multi800','multi_best'):
            key = (radius,arm,sample.key)
            if key in rec_done:
                assert rec_done[key]['error'] is None and rec_done[key]['target'] == sample.target_text
                continue
            if arm == 'multi_best' and checkpoint_shas[arm] == checkpoint_shas['multi800']:
                row = dict(rec_done[(radius,'multi800',sample.key)],arm=arm,
                           provenance='identical multi800 checkpoint')
            else:
                activate(arm)
                start = time.monotonic()
                pred = TL.generate_text(model,processor,sample.blur_crop,cfg,enhancer,'cuda:0')
                row = {'radius':radius,'arm':arm,'crop_key':sample.key,'image_id':image_id,
                    'crop_box':list(render.crop_box),'target':sample.target_text,'error':None,
                    'pred':pred,'latency_s':time.monotonic()-start,
                    'checkpoint_sha256':checkpoint_shas[arm]}
            append(rec_path,row);rec_done[key]=row
        if (index+1)%50==0: print('OCR10',radius,index+1,flush=True)
    print('OCR10_RADIUS_DONE',radius,flush=True)
assert len(vqa_done)==len(RADII)*len(ARMS)*1000
assert len(rec_done)==len(RADII)*len(ARMS)*200
# Lightweight feature diagnostics on the same 20 locked OCR crops at each radius.
feature_file = WORK/'feature_diagnostics.jsonl'
feature_done = rows(feature_file,'crop_key')
preprocess = Q.make_preprocess(processor)
for radius in RADII:
    for image_id,word_index in fixed[:20]:
        with Image.open(IMAGES/f'{image_id}.jpg') as im: clean = im.convert('RGB')
        degraded = clean if radius == 0 else blur_image(clean,radius)
        render = TD.render_crop(clean,rwords[image_id],word_index,cfg,area['mu'],area['sigma'],
                                0,image_id,blurred=degraded)
        pv,grid = preprocess(render.blur_crop)
        features = Q.vision_features(visual,pv,torch.tensor([grid],device='cuda:0'))
        raw = features.post.float()
        for arm in ('fixed800','multi800','multi_best'):
            key = (radius,arm,render.key)
            if key in feature_done: continue
            activate(arm)
            with torch.no_grad():
                delta = enhancer.alpha*enhancer.delta(features.levels,raw,features.merged_hw)
                enhanced = enhancer(features.levels,raw,features.merged_hw)
                residual = (enhanced-raw).norm(dim=1)/raw.norm(dim=1).clamp_min(1e-6)
                cap_pre = delta.norm(dim=1)/raw.norm(dim=1).clamp_min(1e-6)
            row = {'radius':radius,'arm':arm,'crop_key':render.key,
                   'mean_residual_ratio':float(residual.mean()),
                   'cap_saturation_fraction':float((cap_pre>=enhancer.max_rel-1e-6).float().mean()),
                   'pre_lm_clamp_fraction':float((enhanced.abs()>Q.FP16_MAX).float().mean())}
            append(feature_file,row);feature_done[key]=row
print('NOTEBOOK10_EVALUATION_COMPLETE',flush=True)
