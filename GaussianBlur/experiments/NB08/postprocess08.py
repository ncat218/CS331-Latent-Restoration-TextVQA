"""CPU-only Notebook 08 tables, figures, report, and result archive."""
from pathlib import Path
import csv
import json
import math
import zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook08_h200')
WORK = PROJECT / 'runs/run_20261128_h200_v1/work'
OUT = WORK / 'results'
FIG = OUT / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
ARMS = ('full', 'single_level', 'no_spatial')
LABEL = {'full': 'A Full', 'single_level': 'B Single level', 'no_spatial': 'C No spatial'}
PARAMS = {'full': 12900353, 'single_level': 5003777, 'no_spatial': 12896257}


def readj(path): return json.loads(path.read_text())
def rows(path): return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def writecsv(path, records):
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader(); w.writerows(records)


paired = readj(OUT / 'paired_comparison.json')
rec_records = []
vqa_records = []
lat_records = []
training_records = []
for arm in ARMS:
    logs = [x for _, x in sorted({int(x['step']): x for x in rows(WORK / 'logs' / arm / 'train.jsonl')}.items())]
    hold = [x for _, x in sorted({int(x['step']): x for x in rows(WORK / 'logs' / arm / 'holdout.jsonl')}.items())]
    assert len(logs) == 800 and [x['step'] for x in logs] == list(range(1, 801))
    assert [x['step'] for x in hold] == list(range(100, 801, 100))
    training_records.append({'arm': arm, 'updates': 800,
                             'train_minutes': sum(x['seconds'] for x in logs) / 60,
                             'mean_step_seconds': np.mean([x['seconds'] for x in logs]),
                             'nonfinite_or_skipped': sum(x['skipped'] + x['n_nonfinite_loss'] for x in logs)})
for selection in ('fixed', 'best'):
    prediction_rows = rows(WORK / selection / 'results/textvqa_predictions.jsonl')
    predictions = {(x['arm'], int(x['question_id'])): x for x in prediction_rows}
    for arm in ('raw',) + ARMS:
        rec = readj(OUT / f'recognition_{selection}_{arm}.json')
        subset = [v for (a, _), v in predictions.items() if a == arm]
        assert len(subset) == 1000 and all(x['error'] is None for x in subset)
        rec_records.append({'selection': selection, 'arm': arm,
                            'checkpoint_step': '' if arm == 'raw' else paired[selection]['metadata'][arm]['step'],
                            'capped_macro_cer': rec['cer_crop'], 'corpus_cer': rec['cer'],
                            'uncapped_macro_cer': float(np.mean(np.asarray(rec['ed']) / np.maximum(np.asarray(rec['len']), 1))),
                            'word_accuracy': rec['word_acc'], 'teacher_forced_ce': rec['tf_loss']})
        vqa_records.append({'selection': selection, 'arm': arm,
                            'checkpoint_step': '' if arm == 'raw' else paired[selection]['metadata'][arm]['step'],
                            'n': 1000, 'soft_accuracy': np.mean([x['vqa_acc'] for x in subset])})
        lat_records.append({'selection': selection, 'arm': arm,
                            'mean_end_to_end_s': np.mean([x['latency_s'] for x in subset]),
                            'median_end_to_end_s': np.median([x['latency_s'] for x in subset])})

# Prespecified two primary component tests, with image-cluster sign-flip and Holm.
fixed_predictions = {(x['arm'], int(x['question_id'])): x for x in
                     rows(WORK / 'fixed/results/textvqa_predictions.jsonl')}
stat_tests = []
for simpler in ('single_level', 'no_spatial'):
    ids = sorted(q for arm, q in fixed_predictions if arm == 'full')
    group = {}
    for q in ids:
        a, b = fixed_predictions[('full', q)], fixed_predictions[(simpler, q)]
        assert a['image_id'] == b['image_id']
        group.setdefault(str(a['image_id']), []).append(a['vqa_acc'] - b['vqa_acc'])
    values = np.array([sum(v) for v in group.values()], dtype=float)
    observed = values.sum() / len(ids)
    rng = np.random.default_rng(1337)
    null = (rng.choice([-1, 1], size=(10000, len(values))) * values).sum(axis=1) / len(ids)
    p = float((1 + (np.abs(null) >= abs(observed)).sum()) / (len(null) + 1))
    stat_tests.append({'comparison': f'full_minus_{simpler}', 'delta': observed,
                       'p_unadjusted': p, 'n_images': len(group)})
ordered = sorted(stat_tests, key=lambda x: x['p_unadjusted'])
ordered[0]['p_holm'] = min(1.0, 2 * ordered[0]['p_unadjusted'])
ordered[1]['p_holm'] = max(ordered[0]['p_holm'], ordered[1]['p_unadjusted'])
(OUT / 'statistical_tests.json').write_text(json.dumps(stat_tests, indent=2))
writecsv(OUT / 'recognition_metrics.csv', rec_records)
writecsv(OUT / 'textvqa_metrics.csv', vqa_records)
writecsv(OUT / 'latency_comparison.csv', lat_records)
writecsv(OUT / 'parameter_comparison.csv',
         [{'arm': arm, 'trainable_parameters': PARAMS[arm],
           'enhancer_fp32_mb': PARAMS[arm] * 4 / 1e6,
           'step_800_checkpoint': str(WORK / 'checkpoints' / arm / 'step_800.pt'),
           'checkpoint_bytes': (WORK / 'checkpoints' / arm / 'step_800.pt').stat().st_size}
          for arm in ARMS])
writecsv(OUT / 'training_summary.csv', training_records)

for arm in ARMS:
    fig, ax = plt.subplots(figsize=(7, 2.8))
    text = ('Frozen Qwen ViT taps: ' + ('31' if arm == 'single_level' else '7, 15, 23, 31') +
            '\nLayerNorm + Linear → sum with post-merger projection\nGELU → depthwise ' +
            ('1×1 (token-wise)' if arm == 'no_spatial' else '3×3 (spatial)') +
            '\nLinear + GELU + zero-initialized Linear\nPer-token residual cap 0.5 → raw ROI tokens + delta')
    ax.text(.5, .5, text, ha='center', va='center', fontsize=11,
            bbox={'boxstyle': 'round,pad=.8', 'facecolor': '#e8f1fa'})
    ax.axis('off'); fig.tight_layout(); fig.savefig(FIG / f'architecture_{arm}.png', dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3))
ax.text(.5, .5, 'A: 4 taps + 3×3\nB: final tap + 3×3\nC: 4 taps + 1×1\n\nAll: same Qwen, OCR loss, residual cap, ROI protocol',
        ha='center', va='center', fontsize=12)
ax.axis('off'); fig.tight_layout(); fig.savefig(FIG / 'architecture_comparison.png', dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
for arm in ARMS:
    log = [x for _, x in sorted({int(x['step']): x for x in rows(WORK / 'logs' / arm / 'train.jsonl')}.items())]
    ax.plot([x['step'] for x in log], [x['ce'] for x in log], label=LABEL[arm], alpha=.7)
ax.set(xlabel='Optimizer update', ylabel='OCR CE', title='Training OCR CE')
ax.legend(); fig.tight_layout(); fig.savefig(FIG / 'training_ocr_ce.png', dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
for arm in ARMS:
    log = [x for _, x in sorted({int(x['step']): x for x in rows(WORK / 'logs' / arm / 'holdout.jsonl')}.items())]
    ax.plot([x['step'] for x in log], [x['cer_crop'] for x in log], marker='o', label=LABEL[arm])
ax.set(xlabel='Optimizer update', ylabel='Capped macro CER ↓', title='OCR holdout')
ax.legend(); fig.tight_layout(); fig.savefig(FIG / 'holdout_cer.png', dpi=160); plt.close(fig)

def bars(records, key, title, filename):
    fig, ax = plt.subplots(figsize=(8, 4))
    width = .35
    for j, selection in enumerate(('fixed', 'best')):
        subset = [x for x in records if x['selection'] == selection and x['arm'] in ARMS]
        ax.bar(np.arange(3) + j * width, [x[key] for x in subset], width, label=selection)
    ax.set_xticks(np.arange(3) + width / 2, [LABEL[a] for a in ARMS])
    ax.set_title(title); ax.legend(); fig.tight_layout(); fig.savefig(FIG / filename, dpi=160); plt.close(fig)

bars(rec_records, 'capped_macro_cer', 'Recognition: lower is better', 'recognition_comparison.png')
bars(vqa_records, 'soft_accuracy', 'TextVQA: higher is better', 'textvqa_accuracy.png')
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar([LABEL[a] for a in ARMS], [PARAMS[a] / 1e6 for a in ARMS])
ax.set(ylabel='Million trainable parameters', title='Enhancer size')
fig.tight_layout(); fig.savefig(FIG / 'trainable_parameters.png', dpi=160); plt.close(fig)
bars(lat_records, 'mean_end_to_end_s', 'Mean end-to-end inference seconds', 'inference_latency.png')

diagnostics = OUT / 'feature_diagnostics.csv'
if diagnostics.is_file():
    with diagnostics.open(encoding='utf8') as f: diag = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(8, 4))
    for arm in ARMS:
        vals = [float(x['residual_ratio']) for x in diag if x['arm'] == arm]
        ax.hist(vals, bins=20, alpha=.45, label=LABEL[arm])
    ax.set(xlabel='Residual / raw token norm', ylabel='Tokens', title='Residual diagnostics')
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / 'residual_diagnostics.png', dpi=160); plt.close(fig)

fixed = paired['fixed']['comparisons']
summary = [
    '# Notebook 08 final report',
    '',
    'Three architectures were trained fresh for 800 OCR-only updates each on the same H200 runtime, using the same ordered samples and independent optimizers. The fresh Full initialization after loading Qwen matched the historical Notebook 06 initialization hash. Historical trained weights were kept for provenance and were not loaded into these arms.',
    '',
    '## Fixed-step primary results',
    '',
    '| Architecture | Capped macro CER ↓ | TextVQA accuracy ↑ | Trainable parameters |',
    '|---|---:|---:|---:|',
]
for arm in ARMS:
    r = next(x for x in rec_records if x['selection'] == 'fixed' and x['arm'] == arm)
    v = next(x for x in vqa_records if x['selection'] == 'fixed' and x['arm'] == arm)
    summary.append(f"| {LABEL[arm]} | {r['capped_macro_cer']:.4f} | {v['soft_accuracy']:.2%} | {PARAMS[arm]:,} |")
summary += ['', '## Holdout-selected secondary results', '',
            '| Architecture | Selected step | Capped macro CER ↓ | TextVQA accuracy ↑ |',
            '|---|---:|---:|---:|']
for arm in ARMS:
    r = next(x for x in rec_records if x['selection'] == 'best' and x['arm'] == arm)
    v = next(x for x in vqa_records if x['selection'] == 'best' and x['arm'] == arm)
    summary.append(f"| {LABEL[arm]} | {r['checkpoint_step']} | {r['capped_macro_cer']:.4f} | {v['soft_accuracy']:.2%} |")
summary += ['', '## Paired comparisons', '']
for key in ('full_minus_single_level', 'full_minus_no_spatial'):
    c = fixed[key]
    v = c['textvqa']; o = c['recognition_capped_cer']
    summary.append(f"- {key}: VQA {v['delta_b_minus_a']*100:+.2f} pp, image-cluster CI95 [{v['ci95'][0]*100:+.2f}, {v['ci95'][1]*100:+.2f}] pp; capped CER {o['diff']:+.4f}, CI95 [{o['lo']:+.4f}, {o['hi']:+.4f}].")
summary += ['', 'Primary two-sided image-cluster sign-flip tests with Holm correction:']
for test in stat_tests:
    summary.append(f"- {test['comparison']}: raw p={test['p_unadjusted']:.4f}, Holm p={test['p_holm']:.4f}.")
full_latency = next(x['mean_end_to_end_s'] for x in lat_records
                    if x['selection'] == 'fixed' and x['arm'] == 'full')
eligible = []
for simpler in ('single_level', 'no_spatial'):
    comp = fixed[f'full_minus_{simpler}']
    vqa_lower_simpler_minus_full = -comp['textvqa']['ci95'][1]
    cer_upper_simpler_minus_full = -comp['recognition_capped_cer']['lo']
    simple_latency = next(x['mean_end_to_end_s'] for x in lat_records
                          if x['selection'] == 'fixed' and x['arm'] == simpler)
    passes = (vqa_lower_simpler_minus_full > -.01 and
              cer_upper_simpler_minus_full < .02 and
              simple_latency <= .98 * full_latency)
    summary.append(f'- Efficiency rule for {LABEL[simpler]}: {"passes" if passes else "does not pass"}; '
                   f'VQA lower bound {vqa_lower_simpler_minus_full*100:+.2f} pp, '
                   f'CER upper bound {cer_upper_simpler_minus_full:+.4f}, '
                   f'latency ratio {simple_latency/full_latency:.3f}.')
    if passes: eligible.append(simpler)
chosen = min(eligible, key=lambda a: PARAMS[a]) if eligible else 'full'
summary += ['', f'**Protocol-based provisional choice:** {LABEL[chosen]}. '
           'This retrospective single-seed choice needs independent confirmation.']
summary += ['', '## Interpretation', '',
            'These cohorts have been viewed in earlier notebooks. One training seed and retrospective evaluation do not establish generalization. A CI containing zero does not establish equivalence. The best-checkpoint secondary comparison uses potentially different steps and is reported separately in the CSV/JSON artifacts.',
            '', 'Historical Notebook 06 no-PSU/best.pt remains a separate prior result; it is not the Full matched-step arm in this experiment.',
            '', 'Checkpoint files are stored separately under `work/checkpoints/{arm}/` including step_800.pt, best.pt, last.pt and step_100..800.pt. The results ZIP omits large weight files but preserves their paths in parameter_comparison.csv.',
            '']
(WORK / 'final_report.md').write_text('\n'.join(summary), encoding='utf8')
with zipfile.ZipFile(WORK / 'notebook08_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in WORK.rglob('*'):
        if p.is_file() and 'checkpoints' not in p.parts and p.name != 'notebook08_results.zip':
            z.write(p, p.relative_to(WORK))
    for name in ('08_architecture_ablation.ipynb', 'architecture_audit.md',
                 'experiment_plan.md', 'source_audit.md', 'architecture_configs.json',
                 'training_config.json', 'experiment08.py', 'diagnostics08.py'):
        p = PROJECT / name
        if p.is_file(): z.write(p, name)
print('\n'.join(summary))
