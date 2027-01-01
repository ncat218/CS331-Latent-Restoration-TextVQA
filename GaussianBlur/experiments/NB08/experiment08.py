"""Notebook 08 H200 execution. All writes stay under this experiment's Danh run."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

PROJECT = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook08_h200')
RUN = PROJECT / 'runs/run_20261128_h200_v1'
INPUT = RUN / 'input'
WORK = RUN / 'work'
assert str(WORK).startswith('/datastore/dungmt/textvqa/Danh/')
WORK.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJECT / 'source'))
sys.path.insert(0, str(PROJECT / 'helpers'))

from src import checkpoint as CK, eval_runner as ER, qwen_wrap as Q, train_data as TD, train_llm as TL
from src.architecture08 import build_variant
from src.config import get_config
from src.data_textocr import load_textocr
from src.manifest import load_manifest
import evaluator as EV

IMAGES = Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
DEVICE = 'cuda:0'
ARMS = ('full', 'single_level', 'no_spatial')
EXPECTED_CONFIG = '8f6e2cb52947fb61'
LEGACY_RUN_HASH = 'cff84b59cefc5396e14f08c157a51bc3029d5526e5eeeb48fb15403f825ed74e'
LEGACY_SCRIPT_SHA = '06f6297160e2224b5c2aa680e8cc3f8255cc4410148058426509997d36a63de7'


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding='utf8')


def append_jsonl(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf8') as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, default=float) + '\n')
        stream.flush()


cfg = get_config()
cfg.paths.input_root, cfg.paths.work_root = str(INPUT), str(WORK)
assert TL.llm_config_hash(cfg) == EXPECTED_CONFIG
assert cfg.vit_tap_levels == [7, 15, 23, 31]
assert cfg.enhancer.conv_kernel == 3 and cfg.enhancer.max_rel_update == 0.5
assert cfg.llm_reader.grad_accum == 8 and cfg.llm_reader.batch_size == 1
assert cfg.llm_reader.lr == 2e-4 and cfg.llm_reader.warmup_steps == 50
assert cfg.llm_reader.eval_every == 100 and cfg.blur_radius == 2.0
assert torch.cuda.is_available()
print('GPU', torch.cuda.get_device_name(0), 'torch', torch.__version__, flush=True)

files_to_hash = [PROJECT / 'experiment08.py', PROJECT / 'source/src/architecture08.py',
                 PROJECT / 'source/src/enhancer.py', PROJECT / 'source/src/train_llm.py',
                 PROJECT / 'source/src/qwen_wrap.py', PROJECT / 'helpers/evaluator.py',
                 INPUT / 'nb06/train_manifest.json', INPUT / 'nb06/holdout_manifest.json',
                 INPUT / 'nb06/no_psu_last.pt', INPUT / 'nb06/no_psu_best.pt',
                 INPUT / 'nb06/train_log.jsonl', INPUT / 'nb06/evaluation_manifest.json',
                 INPUT / 'recognition_selection.json']
hashes = {str(p.relative_to(PROJECT)) if p.is_relative_to(PROJECT) else str(p): sha(p)
          for p in files_to_hash}
run_hash = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
lock_path = WORK / 'run_lock.json'
if lock_path.exists():
    old_lock = json.loads(lock_path.read_text())
    if old_lock['run_hash'] == LEGACY_RUN_HASH:
        assert old_lock['source_hashes']['experiment08.py'] == LEGACY_SCRIPT_SHA
        for name, digest in old_lock['source_hashes'].items():
            if name != 'experiment08.py': assert hashes[name] == digest, name
        legacy_path = WORK / 'run_lock_v1.json'
        if legacy_path.exists(): assert json.loads(legacy_path.read_text()) == old_lock
        else: write_json(legacy_path, old_lock)
        write_json(lock_path, {'run_hash': run_hash, 'source_hashes': hashes,
                               'legacy_run_hash': LEGACY_RUN_HASH,
                               'migration': 'retry FP16 gradient overflow without counting invalid update'})
    else:
        assert old_lock['run_hash'] == run_hash and old_lock['source_hashes'] == hashes
else:
    write_json(lock_path, {'run_hash': run_hash, 'source_hashes': hashes})

full_last = CK.load_ckpt(str(INPUT / 'nb06/no_psu_last.pt'), EXPECTED_CONFIG)
full_best = CK.load_ckpt(str(INPUT / 'nb06/no_psu_best.pt'), EXPECTED_CONFIG)
assert full_last['step'] == 800 and full_best['step'] == 300
assert full_last['arm'] == full_best['arm'] == 'no_psu'
assert 'psu' not in full_last['modules'] and 'psu' not in full_best['modules']
assert full_last['initial_hash'] == full_best['initial_hash']
write_json(WORK / 'full_reference_metadata.json',
           {'last_step': 800, 'best_step': 300,
            'last_sha256': sha(INPUT / 'nb06/no_psu_last.pt'),
            'best_sha256': sha(INPUT / 'nb06/no_psu_best.pt'),
            'initial_hash': full_last['initial_hash'],
            'config_hash': EXPECTED_CONFIG,
            'source_train_llm_sha256': sha(PROJECT / 'source/src/train_llm.py')})

train_manifest = json.loads((INPUT / 'nb06/train_manifest.json').read_text())
hold_manifest = json.loads((INPUT / 'nb06/holdout_manifest.json').read_text())
pool = [(str(i), int(j)) for i, j in train_manifest['pool']]
hold_entries = [(str(i), int(j)) for i, j in hold_manifest['entries']]
split = json.loads((INPUT / 'split.json').read_text())
assert train_manifest['split_hash'] == hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
assert len(hold_entries) == 150 and len({i for i, _ in hold_entries}) == 150
assert not ({i for i, _ in pool} & {i for i, _ in hold_entries})
words, sizes = load_textocr('train', ann_path=str(INPUT / 'textocr_train.json'), return_sizes=True)
image_paths = {i: str(IMAGES / f'{i}.jpg') for i in {i for i, _ in pool + hold_entries}}
assert all(Path(p).is_file() for p in image_paths.values())
area = train_manifest['area_params']


def base(entries, mode):
    return TD.TrainCropDataset(entries, words, image_paths, cfg, None, area, mode,
                               False, False, False)


train_ds = TL.LLMCropDataset(base(pool, 'stream'), cfg, with_clean=False, with_target=True)
train_history = [json.loads(x) for x in (INPUT / 'nb06/train_log.jsonl').read_text().splitlines()]
assert len(train_history) == 800 and [x['step'] for x in train_history] == list(range(1, 801))
write_json(WORK / 'train_manifest.json', {'source': str(INPUT / 'nb06/train_manifest.json'),
                                         'source_sha256': sha(INPUT / 'nb06/train_manifest.json'),
                                         'sample_order_sha256': sha(INPUT / 'nb06/train_log.jsonl'),
                                         'updates': 800, 'effective_batch': 8})

model, processor, info = Q.load_qwen(cfg, max_pixels=Q.GLOBAL_MAX_PIXELS,
                                      min_pixels=Q.MIN_PIXELS)
model.eval()
assert all(not p.requires_grad for p in model.parameters())
guard = info['guard']
count = TL.make_counter(processor)
gate = {}
probe_samples = [train_ds[0], train_ds[1]]
for s in probe_samples: TL.attach_target(s, count, cfg)
for arm in ('single_level', 'no_spatial'):
    probe = build_variant(cfg, arm, DEVICE)
    assert all(p.dtype == torch.float32 for p in probe.parameters())
    initial = {k: v.detach().clone() for k, v in probe.state_dict().items()}
    opt, sched = TL.build_optimizer(cfg, probe, None, 3, warmup=0, constant=True)
    scaler = TL.make_scaler(cfg, DEVICE)
    with torch.no_grad():
        before = float(TL.micro_loss(model, processor, probe, None, probe_samples[0], cfg, DEVICE)['ce'])
        free_before = TL.generate_text(model, processor, probe_samples[0].blur_crop, cfg, probe, DEVICE)
    steps = [TL.train_step(model, processor, probe, None, opt, sched, scaler,
                           probe_samples, cfg, DEVICE, count) for _ in range(3)]
    with torch.no_grad():
        after = float(TL.micro_loss(model, processor, probe, None, probe_samples[0], cfg, DEVICE)['ce'])
        free_after = TL.generate_text(model, processor, probe_samples[0].blur_crop, cfg, probe, DEVICE)
    changed = any(not torch.equal(v, initial[k]) for k, v in probe.state_dict().items())
    gate[arm] = {'initial_ce': before, 'final_ce': after, 'weights_changed': changed,
                 'free_before': free_before, 'free_after': free_after,
                 'finite_updates': all(s['n_nonfinite_loss'] == 0 and s['skipped'] == 0 for s in steps)}
    assert changed and gate[arm]['finite_updates'] and math.isfinite(after)
    del probe, opt, sched, scaler
    torch.cuda.empty_cache()
write_json(WORK / 'gate_state.json', gate)
print('SMALL_SET_GATE', gate, flush=True)
hold_base = base(hold_entries, 'fixed')
hold = [TL.attach_target(TL.make_llm_sample(hold_base.render(i), cfg,
                                           with_clean=True, with_target=False), count, cfg)
        for i in range(150)]
print('DATA_READY', len(pool), len(hold), flush=True)


def checkpoint_state(arm, enhancer, optimizer, scheduler, scaler, step, best, history):
    state = TL.make_llm_state(cfg, enhancer, None, optimizer, scheduler, scaler,
                              step, best, history)
    state.update(arm=arm, run_hash=run_hash, requested_updates=800,
                 initial_hash=fresh_initial_hash)
    return state


def state_hash(module):
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


fresh_initial_hash = state_hash(build_variant(cfg, 'full', 'cpu'))
write_json(WORK / 'initialization_audit.json',
           {'historical_initial_hash': full_last['initial_hash'],
            'fresh_h200_full_initial_hash': fresh_initial_hash,
            'historical_torch': '2.11.0+cu130', 'current_torch': torch.__version__,
            'post_qwen_default_dtype': str(torch.get_default_dtype()),
            'post_qwen_enhancer_dtype': str(next(build_variant(cfg, 'full').parameters()).dtype),
            'decision': 'train all A/B/C fresh for same-runtime comparison; historical checkpoints for context only'})


def train_arm(arm):
    assert arm in ARMS
    enhancer = build_variant(cfg, arm, DEVICE)
    assert all(p.dtype == torch.float32 for p in enhancer.parameters())
    assert torch.equal(enhancer.out.weight, torch.zeros_like(enhancer.out.weight))
    assert torch.equal(enhancer.out.bias, torch.zeros_like(enhancer.out.bias))
    optimizer, scheduler = TL.build_optimizer(cfg, enhancer, None, 800)
    scaler = TL.make_scaler(cfg, DEVICE)
    assert len(optimizer.param_groups) == 1
    assert {id(p) for g in optimizer.param_groups for p in g['params']} == {id(p) for p in enhancer.parameters()}
    dest = WORK / 'checkpoints' / arm
    dest.mkdir(parents=True, exist_ok=True)
    last = dest / 'last.pt'
    if last.is_file():
        state = CK.load_ckpt(str(last), EXPECTED_CONFIG)
        assert state['arm'] == arm
        if state['run_hash'] == LEGACY_RUN_HASH:
            assert arm in ('full', 'single_level') and int(state['step']) == 800
            assert len(state['history']['train']) == 800
            assert all(r['skipped'] == 0 and r['n_nonfinite_loss'] == 0 for r in state['history']['train'])
        else:
            assert state['run_hash'] == run_hash
        TL.load_llm_state(state, enhancer, None, optimizer, scheduler, scaler)
        step, best, history = int(state['step']), state['best_holdout_metric'], state['history']
        print('RESUME', arm, step, flush=True)
    else:
        step, best, history = 0, None, {'train': [], 'eval': []}
        write_json(WORK / f'{arm}_initialization.json',
                   {'seed': cfg.seed, 'zero_residual_output': True,
                    'trainable_parameters': sum(p.numel() for p in enhancer.parameters()),
                    'fresh_full_initial_hash': fresh_initial_hash})
    started = time.monotonic()
    while step < 800:
        samples = [train_ds[i] for i in range(step * 8, step * 8 + 8)]
        keys = [s.key for s in samples]
        assert keys == train_history[step]['sample_keys'], f'sample order mismatch at {step+1}'
        t0 = time.monotonic()
        overflow_retries = 0
        while True:
            scheduler_before = scheduler.state_dict()
            lr_before = [g['lr'] for g in optimizer.param_groups]
            stat = TL.train_step(model, processor, enhancer, None, optimizer, scheduler,
                                 scaler, samples, cfg, DEVICE, count)
            if stat['n_nonfinite_loss']:
                raise RuntimeError(f'{arm} step {step+1}: nonfinite CE; no partial-batch update allowed: {stat}')
            if not stat['skipped']: break
            scheduler.load_state_dict(scheduler_before)
            for group, old_lr in zip(optimizer.param_groups, lr_before): group['lr'] = old_lr
            overflow_retries += 1
            print('OVERFLOW_RETRY', arm, step + 1, overflow_retries,
                  'old_loss_scale', stat['loss_scale'], 'new_loss_scale', scaler.get_scale(), flush=True)
            if overflow_retries >= 5 or scaler.get_scale() >= stat['loss_scale']:
                raise RuntimeError(f'{arm} step {step+1}: cannot recover FP16 overflow: {stat}')
        assert stat['n_crops'] == 8 and math.isfinite(stat['grad_norm'])
        step += 1
        row = {'arm': arm, 'step': step, 'sample_keys': keys,
               'overflow_retries': overflow_retries,
               'seconds': time.monotonic() - t0, **stat}
        history['train'].append(row)
        append_jsonl(WORK / 'logs' / arm / 'train.jsonl', row)
        if step % 100 == 0:
            ev = TL.eval_reader(model, processor, hold, cfg, DEVICE, count,
                                'main', enhancer)
            metric = float(ev['cer_crop'])
            assert math.isfinite(metric)
            erow = {'arm': arm, 'step': step, 'cer_crop': metric,
                    'cer': ev['cer'], 'word_acc': ev['word_acc'], 'tf_loss': ev['tf_loss']}
            history['eval'].append(erow)
            append_jsonl(WORK / 'logs' / arm / 'holdout.jsonl', erow)
            if best is None or metric < best:
                best = metric
                CK.save_ckpt(checkpoint_state(arm, enhancer, optimizer, scheduler,
                                               scaler, step, best, history), str(dest / 'best.pt'))
            CK.save_ckpt(checkpoint_state(arm, enhancer, optimizer, scheduler,
                                           scaler, step, best, history), str(dest / f'step_{step}.pt'))
            CK.save_ckpt(checkpoint_state(arm, enhancer, optimizer, scheduler,
                                           scaler, step, best, history), str(last))
        if step % 10 == 0:
            print('TRAIN', arm, step, 'CE', round(stat['ce'], 4),
                  'elapsed_min', round((time.monotonic() - started) / 60, 1), flush=True)
    del optimizer, scheduler, scaler, enhancer
    torch.cuda.empty_cache()


for arm in ARMS:
    train_arm(arm)


def load_enhancer(name, selection):
    module = build_variant(cfg, name, DEVICE)
    path = WORK / 'checkpoints' / name / ('step_800.pt' if selection == 'fixed' else 'best.pt')
    state = CK.load_ckpt(str(path), EXPECTED_CONFIG)
    assert int(state['step']) == 800 if selection == 'fixed' else int(state['step']) in range(100, 801, 100)
    assert state['arm'] == name
    if state['run_hash'] == LEGACY_RUN_HASH:
        assert name in ('full', 'single_level') and int(state['step']) in (100, 200, 300, 400, 500, 600, 700, 800)
    else:
        assert state['run_hash'] == run_hash
    module.load_state_dict(state['modules']['enhancer'], strict=True)
    module.eval()
    for p in module.parameters(): p.requires_grad_(False)
    return module, int(state['step']), sha(path)


selection = json.loads((INPUT / 'recognition_selection.json').read_text())
fixed = [(str(i), int(j)) for i, j in selection['entries']]
assert len(fixed) == 200 and len({i for i, _ in fixed}) == 200
rwords, _ = load_textocr('val', ann_path=str(INPUT / 'textocr_val.json'), return_sizes=True)
rpaths = {i: str(IMAGES / f'{i}.jpg') for i, _ in fixed}
assert all(Path(p).is_file() and i in rwords for i, p in rpaths.items())
rec_base = TD.TrainCropDataset(fixed, rwords, rpaths, cfg, None, area, 'fixed',
                                False, False, False)
rec = [TL.attach_target(TL.make_llm_sample(rec_base.render(i), cfg,
                                          with_clean=True, with_target=False), count, cfg)
       for i in range(200)]

eval_manifest = load_manifest(str(INPUT / 'nb06/evaluation_manifest.json'))
assert len(eval_manifest.entries) == 1000
eval_paths = {str(e.image_id): str(IMAGES / f'{e.image_id}.jpg') for e in eval_manifest.entries}
assert all(Path(p).is_file() for p in eval_paths.values())
write_json(WORK / 'evaluation_manifest.json',
           {'recognition_selection_sha256': sha(INPUT / 'recognition_selection.json'),
            'textvqa_manifest_sha256': sha(INPUT / 'nb06/evaluation_manifest.json'),
            'n_recognition': 200, 'n_textvqa': 1000,
            'retrospective': True})

from src.train_llm import bootstrap_crop_diff
results = {}
for selection_name in ('fixed', 'best'):
    enhancers = {}
    metadata = {}
    for name in ARMS:
        enhancers[name], step, ckpt_sha = load_enhancer(name, selection_name)
        metadata[name] = {'step': step, 'checkpoint_sha256': ckpt_sha}
    score = {}
    for name, mode, enhancer in [('raw', 'raw', None)] + [(n, 'main', enhancers[n]) for n in enhancers]:
        key = f'{selection_name}_{name}'
        path = WORK / 'results' / f'recognition_{key}.json'
        if path.exists():
            value = json.loads(path.read_text())
            assert value['keys'] == [s.key for s in rec]
        else:
            value = TL.eval_reader(model, processor, rec, cfg, DEVICE, count,
                                   mode, enhancer, verbose=True)
            value['keys'] = [s.key for s in rec]
            write_json(path, value)
        score[name] = value
    # Existing evaluator writes into a selection-specific directory to avoid cache mixing.
    vqa_work = WORK / selection_name
    preds = EV.textvqa(model, processor, eval_manifest, eval_paths, cfg, guard,
                       {'raw': None, **enhancers}, vqa_work)
    comparisons = {}
    for left, right in [('raw', 'full'), ('raw', 'single_level'), ('raw', 'no_spatial'),
                        ('single_level', 'full'), ('no_spatial', 'full'), ('no_spatial', 'single_level')]:
        key = f'{right}_minus_{left}'
        comparisons[key] = {
            'textvqa': EV.paired_vqa(preds[left], preds[right], eval_manifest.entries),
            'recognition_capped_cer': bootstrap_crop_diff(score[right]['crop_cer'],
                                                           score[left]['crop_cer'], n=4000, seed=1337)}
    results[selection_name] = {'metadata': metadata, 'comparisons': comparisons}
    for name in ARMS:
        print('RESULT', selection_name, name, 'step', metadata[name]['step'],
              'CER', score[name]['cer_crop'],
              'VQA', np.mean([r['vqa_acc'] for r in preds[name].values()]), flush=True)
    write_json(WORK / 'results' / f'{selection_name}_comparison.json', results[selection_name])
    del enhancers
    torch.cuda.empty_cache()

write_json(WORK / 'results/paired_comparison.json', results)
print('NOTEBOOK08_COMPLETE', flush=True)
