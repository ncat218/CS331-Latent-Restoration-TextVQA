"""GPU feature and latency diagnostics after Notebook 08 primary job completes."""
from pathlib import Path
import csv
import json
import sys
import time
import torch

PROJECT = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook08_h200')
RUN = PROJECT / 'runs/run_20261128_h200_v1'
INPUT, WORK = RUN / 'input', RUN / 'work'
assert (WORK / 'results/paired_comparison.json').is_file()
sys.path.insert(0, str(PROJECT / 'source'))
from src import checkpoint as CK, eval03 as E3, eval_runner as ER, qwen_wrap as Q, train_data as TD, train_llm as TL
from src.architecture08 import build_variant
from src.config import get_config
from src.data_textocr import load_textocr
from src.manifest import load_manifest

cfg = get_config()
cfg.paths.input_root, cfg.paths.work_root = str(INPUT), str(WORK)
model, processor, info = Q.load_qwen(cfg, max_pixels=Q.GLOBAL_MAX_PIXELS,
                                     min_pixels=Q.MIN_PIXELS)
model.eval()
assert all(not p.requires_grad for p in model.parameters())
visual = Q.get_visual(model)
selection = json.loads((INPUT / 'recognition_selection.json').read_text())
fixed = [(str(i), int(j)) for i, j in selection['entries'][:30]]
words, _ = load_textocr('val', ann_path=str(INPUT / 'textocr_val.json'), return_sizes=True)
images = Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
paths = {i: str(images / f'{i}.jpg') for i, _ in fixed}
area = json.loads((INPUT / 'nb06/train_manifest.json').read_text())['area_params']
base = TD.TrainCropDataset(fixed, words, paths, cfg, None, area, 'fixed', False, False, False)
samples = [TL.make_llm_sample(base.render(i), cfg, with_clean=True, with_target=False)
           for i in range(30)]
prep = Q.make_preprocess(processor)
rows = []
latency = []
pv, grid = prep(samples[0].blur_crop)
features = Q.vision_features(visual, pv, torch.tensor([grid], device='cuda:0'))
for arm in ('full', 'single_level', 'no_spatial'):
    state = CK.load_ckpt(str(WORK / 'checkpoints' / arm / 'step_800.pt'), TL.llm_config_hash(cfg))
    assert state['step'] == 800 and state['arm'] == arm
    enh = build_variant(cfg, arm, 'cuda:0')
    enh.load_state_dict(state['modules']['enhancer'], strict=True)
    enh.eval()
    data = E3.feature_diagnostics(visual, enh, samples, prep, 'cuda:0')
    for r in data['rows']:
        rows.append({'arm': arm, 'key': r['key'], 'residual_ratio': r['residual_ratio_mean'],
                     'residual_norm': r['residual_norm_mean'],
                     'raw_norm': r['input_norm_mean'], 'enhanced_norm': r['enhanced_norm_mean'],
                     'token_cap_fraction': r['token_cap_fraction'],
                     'clamp_fraction': r['clamp_fraction_pre_lm'],
                     'cos_enhanced_clean': r['cos_enhanced_clean'],
                     'rel_l2_enhanced_clean': r['rel_l2_enhanced_clean']})
    with torch.no_grad():
        for _ in range(10): enh(features.levels, features.post.float(), features.merged_hw)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(100): enh(features.levels, features.post.float(), features.merged_hw)
        end.record(); torch.cuda.synchronize()
    latency.append({'arm': arm, 'enhancer_only_ms': start.elapsed_time(end) / 100,
                    'total_model_parameters': sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in enh.parameters()),
                    'gpu_peak_gb_this_diagnostic': torch.cuda.max_memory_allocated() / 1e9})
    del enh
    torch.cuda.empty_cache()

out = WORK / 'results'
with (out / 'feature_diagnostics.csv').open('w', newline='', encoding='utf8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with (out / 'enhancer_latency.csv').open('w', newline='', encoding='utf8') as f:
    w = csv.DictWriter(f, fieldnames=list(latency[0])); w.writeheader(); w.writerows(latency)

# Runtime invariant on one locked TextVQA question: the enhanced hook changes only ROI tokens.
manifest = load_manifest(str(INPUT / 'nb06/evaluation_manifest.json'))
entry = manifest.entries[0]
global_image, roi = ER.config_inputs('C', entry, str(images / f'{entry.image_id}.jpg'))
state = CK.load_ckpt(str(WORK / 'checkpoints/full/step_800.pt'), TL.llm_config_hash(cfg))
enh = build_variant(cfg, 'full', 'cuda:0')
enh.load_state_dict(state['modules']['enhancer'], strict=True)
enh.eval()
with Q.EnhancedROIHook(visual, enh, 1, cfg.vit_tap_levels, keep_debug=True) as hook:
    Q.generate_answer(model, processor, global_image, entry.question, cfg, roi, info['guard'])
before, after = hook.last['merged_before'], hook.last['merged_after']
s, e = hook.last['roi_slice']
assert torch.equal(before[:s], after[:s]) and torch.equal(before[e:], after[e:])
assert torch.isfinite(after).all()
(WORK / 'inference_gate.json').write_text(json.dumps({'question_id': entry.question_id,
    'global_tokens_unchanged': True, 'roi_slice': [s, e], 'finite': True,
    'vision_guard': info['guard'].flags()}, indent=2, default=str))
print('DIAGNOSTICS08_COMPLETE', flush=True)
