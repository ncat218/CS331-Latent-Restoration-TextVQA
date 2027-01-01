"""Notebook 10: fresh full-Enhancer OCR training with fixed blur mixture."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageChops

PROJECT = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook10_h200')
INPUT, WORK = PROJECT / 'input', PROJECT / 'work'
WORK.mkdir(parents=True, exist_ok=True)
assert str(WORK).startswith('/datastore/dungmt/textvqa/Danh/')
sys.path.insert(0, str(PROJECT / 'source'))
from src import checkpoint as CK, eval_runner as ER, qwen_wrap as Q, train_data as TD, train_llm as TL
from src.blur import blur_image
from src.config import get_config
from src.data_textocr import load_textocr

IMAGES = Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
RADIUS_COUNTS = {0: 640, 1: 1280, 2: 2560, 3: 1280, 4: 640}
EXPECTED_CONFIG = '8f6e2cb52947fb61'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding='utf8')


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False, default=float) + '\n')
        stream.flush()


def state_hash(module):
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        h.update(name.encode()); h.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


cfg = get_config()
cfg.paths.input_root, cfg.paths.work_root = str(INPUT), str(WORK)
assert TL.llm_config_hash(cfg) == EXPECTED_CONFIG
assert cfg.vit_tap_levels == [7, 15, 23, 31]
assert cfg.llm_reader.lr == 2e-4 and cfg.llm_reader.warmup_steps == 50
assert cfg.llm_reader.grad_accum == 8 and cfg.llm_reader.batch_size == 1
assert cfg.enhancer.max_rel_update == .5 and cfg.blur_radius == 2.0
assert torch.cuda.is_available()
print('GPU10', torch.cuda.get_device_name(0), 'torch', torch.__version__, flush=True)

schedule = json.loads((INPUT / 'training_severity_schedule.json').read_text())
levels = schedule['radii']
assert len(levels) == 6400 and {r: levels.count(r) for r in range(5)} == RADIUS_COUNTS
assert schedule['seed'] == 1010 and schedule['probabilities'] == {'0': .1, '1': .2, '2': .4, '3': .2, '4': .1}
train_manifest = json.loads((INPUT / 'nb06/train_manifest.json').read_text())
hold_manifest = json.loads((INPUT / 'nb06/holdout_manifest.json').read_text())
pool = [(str(i), int(j)) for i, j in train_manifest['pool']]
hold_entries = [(str(i), int(j)) for i, j in hold_manifest['entries']]
assert len(hold_entries) == 150 and len({i for i, _ in hold_entries}) == 150
history = [json.loads(x) for x in (INPUT / 'nb06/train_log.jsonl').read_text().splitlines()]
assert len(history) == 800 and [x['step'] for x in history] == list(range(1, 801))
old_last = CK.load_ckpt(str(INPUT / 'nb06/no_psu_last.pt'), EXPECTED_CONFIG)
old_best = CK.load_ckpt(str(INPUT / 'nb06/no_psu_best.pt'), EXPECTED_CONFIG)
assert old_last['step'] == 800 and old_best['step'] == 300
assert old_last['arm'] == old_best['arm'] == 'no_psu'
assert old_last['initial_hash'] == old_best['initial_hash']
assert 'psu' not in old_last['modules'] and 'psu' not in old_best['modules']
assert [x['sample_keys'] for x in old_last['history']['train']] == [x['sample_keys'] for x in history]
write(WORK / 'reference_metadata.json', {'last_step': 800, 'best_step': 300,
    'initial_hash': old_last['initial_hash'], 'last_sha256': sha(INPUT / 'nb06/no_psu_last.pt'),
    'best_sha256': sha(INPUT / 'nb06/no_psu_best.pt')})

source_files = [PROJECT / 'train10.py', PROJECT / 'source/src/enhancer.py',
    PROJECT / 'source/src/qwen_wrap.py', PROJECT / 'source/src/train_llm.py',
    PROJECT / 'source/src/train_data.py', PROJECT / 'source/src/blur.py',
    INPUT / 'training_severity_schedule.json', INPUT / 'nb06/train_manifest.json',
    INPUT / 'nb06/holdout_manifest.json', INPUT / 'nb06/train_log.jsonl',
    INPUT / 'nb06/no_psu_last.pt', INPUT / 'nb06/no_psu_best.pt']
fingerprints = {str(p.relative_to(PROJECT)): sha(p) for p in source_files}
run_hash = hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()
lock = WORK / 'run_lock.json'
if lock.exists(): assert json.loads(lock.read_text()) == {'run_hash': run_hash, 'source_hashes': fingerprints}
else: write(lock, {'run_hash': run_hash, 'source_hashes': fingerprints})

words, sizes = load_textocr('train', ann_path=str(INPUT / 'textocr_train.json'), return_sizes=True)
paths = {i: str(IMAGES / f'{i}.jpg') for i in {i for i, _ in pool + hold_entries}}
assert all(Path(p).is_file() for p in paths.values())
area = train_manifest['area_params']
stream_base = TD.TrainCropDataset(pool, words, paths, cfg, None, area, 'stream', False, False, False)
hold_base = TD.TrainCropDataset(hold_entries, words, paths, cfg, None, area, 'fixed', False, False, False)
image_sha = {}


def sample_at(index, radius):
    render = stream_base.render(index, keep_full=True)
    full = render.clean_full
    assert full is not None
    degraded = full if radius == 0 else blur_image(full, radius)
    crop = Q.fit_roi_crop(degraded.crop(render.crop_box))
    assert crop.size == render.blur_crop.size == render.clean_crop.size
    if radius == 2 and index < 16:
        assert ImageChops.difference(crop, render.blur_crop).getbbox() is None
    if radius == 0 and index < 16:
        assert ImageChops.difference(crop, render.clean_crop).getbbox() is None
    varied = replace(render, blur_crop=crop, clean_full=None)
    sample = TL.make_llm_sample(varied, cfg, with_clean=False, with_target=True)
    if render.image_id not in image_sha: image_sha[render.image_id] = sha(paths[render.image_id])
    record = {'presentation_index': index, 'image_id': render.image_id,
        'word_index': render.word_idx, 'sample_key': sample.key,
        'crop_box': list(render.crop_box), 'target_text': None,
        'radius': radius, 'source_image_sha256': image_sha[render.image_id],
        'source_image_path': paths[render.image_id]}
    return sample, record


# Same sample-key order as Notebook 06; assigning severity uses its own RNG.
for i in range(8):
    sample, _ = sample_at(i, levels[i])
    assert sample.key == history[0]['sample_keys'][i]
print('DATA10_READY', len(pool), len(hold_entries), flush=True)

model, processor, info = Q.load_qwen(cfg, max_pixels=Q.GLOBAL_MAX_PIXELS,
                                     min_pixels=Q.MIN_PIXELS)
model.eval()
assert all(not p.requires_grad for p in model.parameters())
count = TL.make_counter(processor)
hold = [TL.attach_target(TL.make_llm_sample(hold_base.render(i), cfg,
                                           with_clean=True, with_target=False), count, cfg)
        for i in range(150)]

# Same-runtime step-0 reconstruction of historical A.
init_enh, init_psu = TL.build_trainables(cfg, 'cpu')
initial_hash = state_hash(init_enh)
assert initial_hash == old_last['initial_hash'], (initial_hash, old_last['initial_hash'])
assert torch.equal(init_enh.out.weight, torch.zeros_like(init_enh.out.weight))
assert torch.equal(init_enh.out.bias, torch.zeros_like(init_enh.out.bias))
write(WORK / 'initialization_audit.json', {'historical_initial_hash': old_last['initial_hash'],
    'multi_initial_hash': initial_hash, 'same_initialization': True,
    'torch': torch.__version__, 'optimizer': 'fresh AdamW',
    'zero_output_initialization': True, 'psu_used': False})
del init_enh, init_psu

# Gates on five severities, then reset trainable state/optimizer/RNG.
gate = {'radii': {}, 'qwen_frozen': True, 'blur_before_crop': True,
        'distribution_counts': RADIUS_COUNTS, 'sample_order_matched': True}
probe_enh, _ = TL.build_trainables(cfg, 'cuda:0')
probe_opt, probe_sched = TL.build_optimizer(cfg, probe_enh, None, 3, warmup=0, constant=True)
probe_scaler = TL.make_scaler(cfg, 'cuda:0')
probe_samples = []
for radius in range(5):
    s, row = sample_at(radius, radius)
    TL.attach_target(s, count, cfg)
    probe_samples.append(s)
    loss = TL.micro_loss(model, processor, probe_enh, None, s, cfg, 'cuda:0')
    grad = torch.autograd.grad(loss['ce'], probe_enh.out.weight, allow_unused=False)[0]
    assert math.isfinite(float(loss['ce'])) and torch.isfinite(grad).all() and grad.norm() > 0
    gate['radii'][str(radius)] = {'ocr_ce': float(loss['ce']), 'out_grad_norm': float(grad.norm()),
                                   'crop_box': row['crop_box'], 'target': s.target_text}
before = float(TL.micro_loss(model, processor, probe_enh, None, probe_samples[0], cfg, 'cuda:0')['ce'])
probe_steps = [TL.train_step(model, processor, probe_enh, None, probe_opt, probe_sched,
                             probe_scaler, probe_samples, cfg, 'cuda:0', count) for _ in range(3)]
after = float(TL.micro_loss(model, processor, probe_enh, None, probe_samples[0], cfg, 'cuda:0')['ce'])
assert all(x['skipped'] == 0 and x['n_nonfinite_loss'] == 0 for x in probe_steps)
assert after < before and state_hash(probe_enh) != initial_hash
gate['small_set_ce_before'] = before; gate['small_set_ce_after'] = after
gate['probe_reset_before_training'] = True
write(WORK / 'gate_state.json', gate)
del probe_enh, probe_opt, probe_sched, probe_scaler, probe_samples
torch.cuda.empty_cache()

enhancer, psu_unused = TL.build_trainables(cfg, 'cuda:0')
del psu_unused
assert state_hash(enhancer) == initial_hash
optimizer, scheduler = TL.build_optimizer(cfg, enhancer, None, 800)
scaler = TL.make_scaler(cfg, 'cuda:0')
assert len(optimizer.param_groups) == 1
assert {id(p) for group in optimizer.param_groups for p in group['params']} == {id(p) for p in enhancer.parameters()}
assert all(p.requires_grad for p in enhancer.parameters())
ckpt_dir = WORK / 'checkpoints/multi'
ckpt_dir.mkdir(parents=True, exist_ok=True)
last = ckpt_dir / 'last.pt'
step, best, train_rows, eval_rows, manifest_rows = 0, None, [], [], []
if last.is_file():
    saved = CK.load_ckpt(str(last), EXPECTED_CONFIG)
    assert saved['run_hash'] == run_hash and saved['arm'] == 'multi'
    TL.load_llm_state(saved, enhancer, None, optimizer, scheduler, scaler)
    step, best = int(saved['step']), float(saved['best_holdout_metric'])
    train_rows, eval_rows = saved['history']['train'], saved['history']['eval']
    manifest_rows = json.loads((WORK / 'train_manifest.json').read_text())['presentations']
    assert len(train_rows) == step and len(manifest_rows) == step*8
    print('RESUME10', step, flush=True)


def save_checkpoint(name):
    s = TL.make_llm_state(cfg, enhancer, None, optimizer, scheduler, scaler,
                          step, best, {'train': train_rows, 'eval': eval_rows})
    s.update(arm='multi', run_hash=run_hash, initial_hash=initial_hash,
             schedule_sha256=sha(INPUT / 'training_severity_schedule.json'), requested_updates=800)
    CK.save_ckpt(s, str(ckpt_dir / name))


if step == 0:
    save_checkpoint('step_0.pt')
    save_checkpoint('last.pt')

started = time.monotonic()
while step < 800:
    samples, records = zip(*(sample_at(step*8+i, levels[step*8+i]) for i in range(8)))
    keys = [s.key for s in samples]
    assert keys == history[step]['sample_keys'], f'Notebook 06 sample order mismatch at {step+1}'
    losses_by_radius = defaultdict(list)
    original_micro_loss = TL.micro_loss
    sample_radius = {id(s): levels[step*8+i] for i, s in enumerate(samples)}
    def measured_micro_loss(model_, processor_, enhancer_, psu_, sample_, cfg_, device_):
        result = original_micro_loss(model_, processor_, enhancer_, psu_, sample_, cfg_, device_)
        losses_by_radius[sample_radius[id(sample_)]].append(float(result['ce'].detach()))
        return result
    t0 = time.monotonic()
    retry = 0
    while True:
        losses_by_radius.clear()
        scheduler_before = scheduler.state_dict()
        lr_before = [g['lr'] for g in optimizer.param_groups]
        TL.micro_loss = measured_micro_loss
        try:
            stats = TL.train_step(model, processor, enhancer, None, optimizer,
                                  scheduler, scaler, samples, cfg, 'cuda:0', count)
        finally:
            TL.micro_loss = original_micro_loss
        if stats['n_nonfinite_loss']:
            raise RuntimeError(f'Nonfinite OCR CE at step {step+1}: {stats}')
        if not stats['skipped']: break
        scheduler.load_state_dict(scheduler_before)
        for group, value in zip(optimizer.param_groups, lr_before): group['lr'] = value
        retry += 1
        print('OVERFLOW_RETRY10', step+1, retry, stats['loss_scale'], scaler.get_scale(), flush=True)
        if retry >= 5 or scaler.get_scale() >= stats['loss_scale']:
            raise RuntimeError(f'Unrecoverable FP16 gradient overflow at step {step+1}: {stats}')
    assert stats['n_crops'] == 8 and math.isfinite(stats['grad_norm'])
    for record, sample in zip(records, samples):
        record['target_text'] = sample.target_text
        assert record['target_text']
    step += 1
    row = {'step': step, 'sample_keys': keys, 'radii': levels[(step-1)*8:step*8],
           'ce_by_radius': {str(k): float(np.mean(v)) for k, v in losses_by_radius.items()},
           'overflow_retries': retry, 'seconds': time.monotonic()-t0, **stats}
    train_rows.append(row)
    append(WORK / 'training_logs.jsonl', row)
    manifest_rows.extend(records)
    if step % 100 == 0:
        ev = TL.eval_reader(model, processor, hold, cfg, 'cuda:0', count, 'main', enhancer)
        cer = float(ev['cer_crop'])
        assert math.isfinite(cer)
        eval_row = {'step': step, 'cer_crop': cer, 'cer': ev['cer'],
                    'word_acc': ev['word_acc'], 'tf_loss': ev['tf_loss']}
        eval_rows.append(eval_row)
        append(WORK / 'holdout_metrics.jsonl', eval_row)
        if best is None or cer < best:
            best = cer
            save_checkpoint('best.pt')
        write(WORK / 'train_manifest.json', {'source_manifest_sha256': sha(INPUT / 'nb06/train_manifest.json'),
            'original_sample_log_sha256': sha(INPUT / 'nb06/train_log.jsonl'),
            'schedule_sha256': sha(INPUT / 'training_severity_schedule.json'),
            'preprocessing': 'src.blur.blur_image on original full RGB image before crop; fit_roi_crop unchanged',
            'presentations': manifest_rows})
        save_checkpoint(f'step_{step}.pt')
        save_checkpoint('last.pt')
    if step % 10 == 0:
        print('TRAIN10', step, 'CE', round(stats['ce'], 4),
              'elapsed_min', round((time.monotonic()-started)/60, 1), flush=True)

assert step == 800 and len(manifest_rows) == 6400
write(WORK / 'dataset_exposure_audit.json', {'presentations': 6400,
    'radius_counts': {str(r): levels.count(r) for r in range(5)},
    'unique_train_image_ids': len({r['image_id'] for r in manifest_rows}),
    'holdout_images': len({i for i, _ in hold_entries}),
    'train_holdout_overlap': len({r['image_id'] for r in manifest_rows} & {i for i, _ in hold_entries}),
    'nonfinite_loss_events': sum(x['n_nonfinite_loss'] for x in train_rows),
    'skipped_updates_counted': 0, 'overflow_retries': sum(x['overflow_retries'] for x in train_rows),
    'training_minutes': sum(x['seconds'] for x in train_rows)/60,
    'peak_gpu_gb': torch.cuda.max_memory_allocated()/1e9})
print('NOTEBOOK10_TRAINING_COMPLETE', flush=True)
