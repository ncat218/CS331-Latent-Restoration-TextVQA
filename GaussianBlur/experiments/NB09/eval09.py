"""Inference-only radius robustness evaluation; one H200 allocation, resumable."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageChops

PROJECT = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook09_h200')
INPUT = PROJECT / 'input'
WORK = PROJECT / 'work'
WORK.mkdir(parents=True, exist_ok=True)
assert str(WORK).startswith('/datastore/dungmt/textvqa/Danh/')
sys.path.insert(0, str(PROJECT / 'source'))
from src import checkpoint as CK, eval_runner as ER, eval03 as E3, qwen_wrap as Q, train_data as TD, train_llm as TL
from src.blur import blur_image
from src.config import get_config
from src.data_textocr import load_textocr
from src.enhancer import Enhancer
from src.manifest import load_manifest, manifest_hash
from src.metrics import vqa_accuracy

RADII = (0.0, 1.0, 2.0, 3.0, 4.0)
ARMS = ('raw', 'enhanced')
IMAGES = Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
EXPECTED_CKPT = '57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=float), encoding='utf8')


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False, default=float) + '\n')
        stream.flush()


cfg = get_config()
cfg.paths.input_root, cfg.paths.work_root = str(INPUT), str(WORK)
assert TL.llm_config_hash(cfg) == '8f6e2cb52947fb61'
assert cfg.blur_radius == 2.0 and cfg.enhancer.max_rel_update == .5
assert cfg.vit_tap_levels == [7, 15, 23, 31]
assert cfg.decoding.do_sample is False and cfg.decoding.num_beams == 1
assert torch.cuda.is_available()
print('GPU09', torch.cuda.get_device_name(0), 'torch', torch.__version__, flush=True)

checkpoint = INPUT / 'no_psu_best.pt'
assert sha(checkpoint) == EXPECTED_CKPT
state = CK.load_ckpt(str(checkpoint), TL.llm_config_hash(cfg))
assert state['step'] == 300 and state['arm'] == 'no_psu' and 'psu' not in state['modules']
manifest = load_manifest(str(INPUT / 'evaluation_manifest.json'))
assert len(manifest.entries) == 1000 and manifest.results_seen
assert all(e.blur_radius == 2.0 for e in manifest.entries)
selection = json.loads((INPUT / 'recognition_selection.json').read_text())
fixed = [(str(i), int(j)) for i, j in selection['entries']]
assert len(fixed) == 200 and len({i for i, _ in fixed}) == 200
area = json.loads((INPUT / 'train_manifest.json').read_text())['area_params']
config = json.loads((PROJECT / 'evaluation_config.json').read_text())
assert config['radii'] == list(RADII) and config['questions'] == 1000

provenance = {str(p.relative_to(PROJECT)): sha(p) for p in (
    PROJECT / 'eval09.py', PROJECT / 'source/src/qwen_wrap.py',
    PROJECT / 'source/src/eval_runner.py', PROJECT / 'source/src/train_llm.py',
    PROJECT / 'source/src/train_data.py', PROJECT / 'source/src/blur.py',
    PROJECT / 'source/src/enhancer.py', PROJECT / 'source/src/metrics.py',
    INPUT / 'evaluation_manifest.json', INPUT / 'recognition_selection.json',
    INPUT / 'train_manifest.json', checkpoint, PROJECT / 'evaluation_config.json')}
run_hash = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
lock = WORK / 'run_lock.json'
payload = {'run_hash': run_hash, 'source_hashes': provenance,
           'manifest_content_hash': manifest_hash(manifest)}
if lock.exists(): assert json.loads(lock.read_text()) == payload, 'Incompatible resume'
else: save_json(lock, payload)
save_json(WORK / 'checkpoint_metadata.json', {'sha256': EXPECTED_CKPT,
    'step': 300, 'arm': 'no_psu', 'config_hash': state['config_hash'],
    'enhancer_state_keys': len(state['modules']['enhancer'])})
save_json(WORK / 'evaluation_manifest.json', manifest.to_dict())

# CPU geometry/preprocessing checks before first inference.
image_paths = {}
roi_count = fallback_count = 0
for e in manifest.entries:
    path = IMAGES / f'{e.image_id}.jpg'
    assert path.is_file(), path
    image_paths[str(e.image_id)] = str(path)
    with Image.open(path) as im: width, height = im.size
    if e.roi_fallback == 'full_image': fallback_count += 1
    else:
        x1, y1, x2, y2 = e.roi_bbox_expanded
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, (e.question_id, e.roi_bbox_expanded)
        roi_count += 1
first = manifest.entries[0]
with Image.open(image_paths[str(first.image_id)]) as im: original = im.convert('RGB')
assert ImageChops.difference(original, original.copy()).getbbox() is None
assert ImageChops.difference(blur_image(original, 0), original).getbbox() is None
g2, roi2 = ER.config_inputs('C', first, image_paths[str(first.image_id)])
assert g2.size == original.size and g2.tobytes() == blur_image(original, 2.0).tobytes()
save_json(WORK / 'correctness_checks.json', {
    'checkpoint_sha256': EXPECTED_CKPT, 'frozen_model_pending_load': True,
    'radius0_unfiltered_rgb': True, 'radius0_gaussian_operator_identity': True,
    'radius2_full_image_matches_prior_operator': True, 'roi_real': roi_count,
    'roi_full_image_fallback': fallback_count, 'roi_geometry_valid': True,
    'source_hashes_locked': True, 'blur_before_crop': True,
    'manifest_content_hash': manifest_hash(manifest)})

model, processor, info = Q.load_qwen(cfg, max_pixels=Q.GLOBAL_MAX_PIXELS,
                                     min_pixels=Q.MIN_PIXELS)
model.eval()
assert all(not p.requires_grad for p in model.parameters())
enhancer = Enhancer(cfg).to('cuda:0').eval()
enhancer.load_state_dict(state['modules']['enhancer'], strict=True)
for p in enhancer.parameters(): p.requires_grad_(False)
assert all(p.dtype == torch.float32 for p in enhancer.parameters())
visual, guard = Q.get_visual(model), info['guard']
count = TL.make_counter(processor)
check = json.loads((WORK / 'correctness_checks.json').read_text())
check['frozen_model_pending_load'] = False
check['qwen_frozen'] = True
check['enhancer_frozen_inference'] = True
check['no_psu_module'] = True


def vqa_inputs(entry, radius):
    with Image.open(image_paths[str(entry.image_id)]) as im:
        clean = im.convert('RGB')
    global_image = clean if radius == 0 else blur_image(clean, radius)
    if entry.roi_fallback == 'full_image': return global_image, global_image.copy()
    x1, y1, x2, y2 = entry.roi_bbox_expanded
    box = (math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))
    assert box[2] > box[0] and box[3] > box[1]
    return global_image, global_image.crop(box)


# Radius 2 crop and resize semantics are byte identical to the prior runner.
g, roi = vqa_inputs(first, 2.0)
assert g.tobytes() == g2.tobytes() and roi.tobytes() == roi2.tobytes()
check['radius2_roi_matches_notebook07_runner'] = True
check['residual_scale'] = 1.0
check['residual_cap'] = enhancer.max_rel

# End-to-end hook invariant on one question in this same allocation.
with Q.EnhancedROIHook(visual, enhancer, 1, cfg.vit_tap_levels, keep_debug=True) as hook:
    sample_result = Q.generate_answer(model, processor, g, first.question, cfg, roi, guard)
assert hook.calls == 1 and not sample_result['vision_nonfinite']
before, after = hook.last['merged_before'], hook.last['merged_after']
s, e = hook.last['roi_slice']
assert torch.equal(before[:s], after[:s]) and torch.equal(before[e:], after[e:])
assert torch.isfinite(after).all()
check['global_tokens_unchanged'] = True
check['only_roi_features_replaced'] = True
check['first_question_id'] = int(first.question_id)
save_json(WORK / 'correctness_checks.json', check)
print('CORRECTNESS09_PASSED', roi_count, fallback_count, flush=True)


def latest_rows(path):
    latest = {}
    if path.is_file():
        for line in path.read_text(encoding='utf8').splitlines():
            try:
                obj = json.loads(line)
                latest[(float(obj['radius']), obj['arm'], obj.get('question_id', obj.get('crop_key')))] = obj
            except (ValueError, KeyError): pass
    return latest


vqa_path = WORK / 'textvqa_predictions.jsonl'
done = latest_rows(vqa_path)
for radius in RADII:
    for index, entry in enumerate(manifest.entries):
        todo = [arm for arm in ARMS if not ((radius, arm, int(entry.question_id)) in done and
                                            done[(radius, arm, int(entry.question_id))]['error'] is None)]
        if not todo: continue
        global_image, roi_image = vqa_inputs(entry, radius)
        if radius == 2.0 and index == 0:
            assert global_image.tobytes() == g2.tobytes() and roi_image.tobytes() == roi2.tobytes()
        input_digest = hashlib.sha256(global_image.tobytes() + roi_image.tobytes()).hexdigest()
        for arm in todo:
            started = time.monotonic()
            row = {'radius': radius, 'arm': arm, 'question_id': int(entry.question_id),
                   'image_id': str(entry.image_id), 'input_sha256': input_digest,
                   'error': None}
            try:
                if arm == 'raw':
                    result = Q.generate_answer(model, processor, global_image,
                                               entry.question, cfg, roi_image, guard)
                else:
                    with Q.EnhancedROIHook(visual, enhancer, 1, cfg.vit_tap_levels) as hook:
                        result = Q.generate_answer(model, processor, global_image,
                                                   entry.question, cfg, roi_image, guard)
                    assert hook.calls == 1
                assert not result['vision_nonfinite'] and not result['nonfinite_scores']
                row.update(result)
                row['pred'] = result['raw'].strip()
                row['vqa_acc'] = vqa_accuracy(row['pred'], entry.answers)
            except Exception as exc:
                row['error'] = f'{type(exc).__name__}: {exc}'
            row['latency_s'] = time.monotonic() - started
            append(vqa_path, row)
            done[(radius, arm, int(entry.question_id))] = row
            if row['error']: raise RuntimeError(f'VQA radius={radius} arm={arm} qid={entry.question_id}: {row["error"]}')
        if (index + 1) % 50 == 0:
            print('VQA09', radius, index + 1, '/1000', flush=True)
    print('VQA_RADIUS_DONE', radius, flush=True)

assert len([k for k in done if isinstance(k[2], int)]) == 10000

# Fixed TextOCR contextual crops: the same seed/geometry/targets at all radii.
rwords, _ = load_textocr('val', ann_path=str(INPUT / 'textocr_val.json'), return_sizes=True)
rpaths = {i: str(IMAGES / f'{i}.jpg') for i, _ in fixed}
assert all(Path(p).is_file() and i in rwords for i, p in rpaths.items())
rec_path = WORK / 'recognition_predictions.jsonl'
rec_done = latest_rows(rec_path)
geometry = {}
for radius in RADII:
    for index, (image_id, word_index) in enumerate(fixed):
        with Image.open(rpaths[image_id]) as im: clean = im.convert('RGB')
        blurred = clean if radius == 0 else blur_image(clean, radius)
        render = TD.render_crop(clean, rwords[image_id], word_index, cfg,
                                area['mu'], area['sigma'], 0, image_id,
                                keep_full=False, blurred=blurred)
        if image_id in geometry: assert render.crop_box == geometry[image_id]
        else: geometry[image_id] = render.crop_box
        if radius == 2.0 and index == 0:
            old = TD.TrainCropDataset(fixed, rwords, rpaths, cfg, None, area,
                                      'fixed', False, False, False).render(0)
            assert old.crop_box == render.crop_box and old.blur_crop.tobytes() == render.blur_crop.tobytes()
        sample = TL.make_llm_sample(render, cfg, with_clean=False, with_target=False)
        TL.attach_target(sample, count, cfg)
        for arm in ARMS:
            key = (radius, arm, sample.key)
            if key in rec_done and rec_done[key]['error'] is None: continue
            started = time.monotonic()
            row = {'radius': radius, 'arm': arm, 'crop_key': sample.key,
                   'image_id': image_id, 'crop_box': list(render.crop_box),
                   'target': sample.target_text, 'error': None}
            try:
                row['pred'] = TL.generate_text(model, processor, sample.blur_crop,
                                               cfg, enhancer if arm == 'enhanced' else None, 'cuda:0')
            except Exception as exc:
                row['error'] = f'{type(exc).__name__}: {exc}'
            row['latency_s'] = time.monotonic() - started
            append(rec_path, row)
            rec_done[key] = row
            if row['error']: raise RuntimeError(f'OCR radius={radius} arm={arm} {sample.key}: {row["error"]}')
        if (index + 1) % 50 == 0:
            print('OCR09', radius, index + 1, '/200', flush=True)
    print('OCR_RADIUS_DONE', radius, flush=True)

assert len([k for k in rec_done if isinstance(k[2], str)]) == 2000

# Lightweight fixed 20-crop diagnostic subset, same IDs at every radius.
feature_rows = []
preprocess = Q.make_preprocess(processor)
for radius in RADII:
    for image_id, word_index in fixed[:20]:
        with Image.open(rpaths[image_id]) as im: clean = im.convert('RGB')
        blurred = clean if radius == 0 else blur_image(clean, radius)
        render = TD.render_crop(clean, rwords[image_id], word_index, cfg,
                                area['mu'], area['sigma'], 0, image_id, blurred=blurred)
        pv, grid = preprocess(render.blur_crop)
        features = Q.vision_features(visual, pv, torch.tensor([grid], device='cuda:0'))
        with torch.no_grad():
            raw = features.post.float()
            delta = enhancer.alpha * enhancer.delta(features.levels, raw, features.merged_hw)
            enhanced = enhancer(features.levels, raw, features.merged_hw)
            ratios = (enhanced - raw).norm(dim=1) / raw.norm(dim=1).clamp_min(1e-6)
            cap_pre = delta.norm(dim=1) / raw.norm(dim=1).clamp_min(1e-6)
            cos = torch.nn.functional.cosine_similarity(raw, enhanced, dim=1)
        feature_rows.append({'radius': radius, 'crop_key': render.key,
            'residual_ratio': float(ratios.mean()),
            'cap_saturation_fraction': float((cap_pre >= enhancer.max_rel - 1e-6).float().mean()),
            'raw_enhanced_cosine': float(cos.mean()),
            'pre_lm_clamp_fraction': float((enhanced.abs() > Q.FP16_MAX).float().mean())})
save_json(WORK / 'feature_diagnostics.json', feature_rows)
print('NOTEBOOK09_INFERENCE_COMPLETE', flush=True)
