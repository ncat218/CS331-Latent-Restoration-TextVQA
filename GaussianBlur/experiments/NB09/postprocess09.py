"""CPU-only metrics, cluster bootstrap, figures, qualitative gallery, final ZIP."""
from __future__ import annotations

from collections import defaultdict
import base64
import csv
from html import escape
import io
import json
import math
from pathlib import Path
import sys
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook09_h200')
INPUT, WORK = PROJECT / 'input', PROJECT / 'work'
FIG = WORK / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJECT / 'source'))
from src import train_llm as TL
from src.manifest import load_manifest

RADII = (0.0, 1.0, 2.0, 3.0, 4.0)
MANIFEST = load_manifest(str(INPUT / 'evaluation_manifest.json'))
ENTRIES = {int(e.question_id): e for e in MANIFEST.entries}


def latest(path, id_field):
    result = {}
    for line in path.read_text(encoding='utf8').splitlines():
        try:
            row = json.loads(line)
            result[(float(row['radius']), row['arm'], row[id_field])] = row
        except (ValueError, KeyError): pass
    return result


def csvout(path, rows):
    with path.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def jsonout(path, value): path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=float), encoding='utf8')


vqa = latest(WORK / 'textvqa_predictions.jsonl', 'question_id')
rec = latest(WORK / 'recognition_predictions.jsonl', 'crop_key')
assert len(vqa) == 10000 and len(rec) == 2000
assert all(r.get('error') is None for r in vqa.values())
assert all(r.get('error') is None for r in rec.values())
assert all(vqa[(radius, 'raw', q)]['input_sha256'] == vqa[(radius, 'enhanced', q)]['input_sha256']
           for radius in RADII for q in ENTRIES)

vqa_rows, ocr_rows, recovery_rows, comparisons = [], [], [], {}
score_by_radius = {}
for radius in RADII:
    ids = sorted(ENTRIES)
    a = np.array([vqa[(radius, 'raw', q)]['vqa_acc'] for q in ids], dtype=float)
    b = np.array([vqa[(radius, 'enhanced', q)]['vqa_acc'] for q in ids], dtype=float)
    d = b - a
    groups = defaultdict(list)
    for index, q in enumerate(ids): groups[str(ENTRIES[q].image_id)].append(index)
    clusters = list(groups.values())
    rng = np.random.default_rng(1337)
    boot = []
    for _ in range(4000):
        ix = [i for k in rng.integers(len(clusters), size=len(clusters)) for i in clusters[k]]
        boot.append(float(d[ix].mean()))
    ci = np.percentile(boot, [2.5, 97.5])
    values = np.array([sum(d[ix]) for ix in clusters])
    null = (np.random.default_rng(1337).choice([-1, 1], size=(10000, len(values))) * values).sum(axis=1) / len(ids)
    p = float((1 + (np.abs(null) >= abs(d.mean())).sum()) / (len(null) + 1))
    pair = {'radius': radius, 'n_questions': len(ids), 'n_images': len(clusters),
            'raw_accuracy': float(a.mean()), 'enhanced_accuracy': float(b.mean()),
            'delta': float(d.mean()), 'ci95': [float(x) for x in ci],
            'p_unadjusted': p, 'improved': int((d > 0).sum()),
            'worsened': int((d < 0).sum()), 'unchanged': int((d == 0).sum()),
            'changed_predictions': sum(vqa[(radius, 'raw', q)]['pred'] != vqa[(radius, 'enhanced', q)]['pred'] for q in ids)}
    comparisons[str(radius)] = pair
    score_by_radius[radius] = pair
    med_raw = float(np.median([vqa[(radius, 'raw', q)]['latency_s'] for q in ids]))
    med_enh = float(np.median([vqa[(radius, 'enhanced', q)]['latency_s'] for q in ids]))
    clamp_rate = float(np.mean([bool(vqa[(radius, 'enhanced', q)]['vision_clamped']) for q in ids]))
    vqa_rows.append({'radius': radius, 'n': 1000, 'raw_accuracy': pair['raw_accuracy'],
        'enhanced_accuracy': pair['enhanced_accuracy'], 'delta_pp': pair['delta']*100,
        'relative_gain_pct': pair['delta']/pair['raw_accuracy']*100 if pair['raw_accuracy'] else '',
        'ci95_lo_pp': ci[0]*100, 'ci95_hi_pp': ci[1]*100,
        'improved': pair['improved'], 'worsened': pair['worsened'],
        'unchanged': pair['unchanged'], 'changed_predictions': pair['changed_predictions'],
        'median_raw_latency_s': med_raw, 'median_enhanced_latency_s': med_enh,
        'vision_guard_clamp_fraction': clamp_rate})
    keys = sorted(k for r, arm, k in rec if r == radius and arm == 'raw')
    assert len(keys) == 200
    refs = [rec[(radius, 'raw', k)]['target'] for k in keys]
    assert refs == [rec[(radius, 'enhanced', k)]['target'] for k in keys]
    raw_score = TL.score_transcripts([rec[(radius, 'raw', k)]['pred'] for k in keys], refs)
    enh_score = TL.score_transcripts([rec[(radius, 'enhanced', k)]['pred'] for k in keys], refs)
    diff = TL.bootstrap_crop_diff(enh_score['crop_cer'], raw_score['crop_cer'], n=4000, seed=1337)
    pair['ocr'] = {'raw_capped_macro_cer': raw_score['cer_crop'],
                   'enhanced_capped_macro_cer': enh_score['cer_crop'],
                   'delta_enhanced_minus_raw': diff['diff'], 'ci95': [diff['lo'], diff['hi']]}
    ocr_rows.append({'radius': radius, 'n_crops': 200,
        'raw_capped_macro_cer': raw_score['cer_crop'], 'enhanced_capped_macro_cer': enh_score['cer_crop'],
        'raw_corpus_cer': raw_score['cer'], 'enhanced_corpus_cer': enh_score['cer'],
        'raw_word_accuracy': raw_score['word_acc'], 'enhanced_word_accuracy': enh_score['word_acc'],
        'cer_delta_enhanced_minus_raw': diff['diff'], 'ci95_lo': diff['lo'], 'ci95_hi': diff['hi']})

# Holm correction across five prespecified VQA tests.
ordered = sorted(comparisons.values(), key=lambda x: x['p_unadjusted'])
running = 0.0
for index, p in enumerate(ordered):
    running = max(running, min(1.0, (len(ordered)-index)*p['p_unadjusted']))
    p['p_holm'] = running
jsonout(WORK / 'paired_comparison.json', comparisons)
csvout(WORK / 'textvqa_metrics_by_radius.csv', vqa_rows)
csvout(WORK / 'recognition_metrics_by_radius.csv', ocr_rows)

clean_acc = score_by_radius[0.0]['raw_accuracy']
for radius in RADII[1:]:
    pair = score_by_radius[radius]
    gap = clean_acc - pair['raw_accuracy']
    gain = pair['delta']
    recovery_rows.append({'radius': radius, 'clean_reference': clean_acc,
        'raw_blur_accuracy': pair['raw_accuracy'], 'enhanced_accuracy': pair['enhanced_accuracy'],
        'performance_lost_pp': gap*100, 'gain_pp': gain*100,
        'gap_recovered_pct': gain/gap*100 if gap > 0 else ''})
csvout(WORK / 'performance_recovery.csv', recovery_rows)

feature = json.loads((WORK / 'feature_diagnostics.json').read_text())
csvout(WORK / 'feature_diagnostics.csv', feature)
historic = {}
for line in (INPUT / 'nb07_textvqa_predictions.jsonl').read_text(encoding='utf8').splitlines():
    row = json.loads(line)
    if row['arm'] in ('baseline', 'reference'):
        historic[(row['arm'], int(row['question_id']))] = row
historic_match = {}
for old_arm, new_arm in (('baseline', 'raw'), ('reference', 'enhanced')):
    if len([k for k in historic if k[0] == old_arm]) == 1000:
        historic_match[old_arm] = sum(historic[(old_arm, q)]['raw'].strip() == vqa[(2.0, new_arm, q)]['pred']
                                       for q in ENTRIES) / 1000
jsonout(WORK / 'radius2_reproducibility.json', historic_match)

# Figures.
r = np.array(RADII)
def figure(title, ylabel, name, series):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, vals in series:
        ax.plot(r, vals, marker='o', label=label)
    ax.set(xlabel='Gaussian blur radius (pixels)', ylabel=ylabel, title=title, xticks=r)
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(FIG / name, dpi=160); plt.close(fig)
figure('TextVQA accuracy across blur severity', 'Soft accuracy', 'textvqa_accuracy_vs_radius.png',
       [('Raw', [x['raw_accuracy'] for x in vqa_rows]),
        ('Enhanced', [x['enhanced_accuracy'] for x in vqa_rows])])
figure('OCR recognition across blur severity', 'Capped macro CER ↓', 'ocr_cer_vs_radius.png',
       [('Raw', [x['raw_capped_macro_cer'] for x in ocr_rows]),
        ('Enhanced', [x['enhanced_capped_macro_cer'] for x in ocr_rows])])
fig, ax = plt.subplots(figsize=(8, 4.5))
gain = np.array([x['delta_pp'] for x in vqa_rows])
err = np.array([[x['delta_pp']-x['ci95_lo_pp'] for x in vqa_rows],
                [x['ci95_hi_pp']-x['delta_pp'] for x in vqa_rows]])
ax.errorbar(r, gain, yerr=err, fmt='o-', capsize=4)
ax.axhline(0, color='gray', lw=1)
ax.set(xlabel='Gaussian blur radius (pixels)', ylabel='Enhanced − raw (percentage points)',
       title='TextVQA enhancement gain with paired 95% CI', xticks=r)
ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(FIG / 'textvqa_gain_ci.png', dpi=160); plt.close(fig)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot([x['radius'] for x in recovery_rows],
        [float(x['gap_recovered_pct']) if x['gap_recovered_pct'] != '' else np.nan for x in recovery_rows], marker='o')
ax.axhline(0, color='gray', lw=1)
ax.set(xlabel='Gaussian blur radius (pixels)', ylabel='Blur gap recovered (%)',
       title='Recovery relative to same-cohort clean baseline', xticks=r[1:])
ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(FIG / 'gap_recovered.png', dpi=160); plt.close(fig)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(r, [np.mean([x['residual_ratio'] for x in feature if x['radius'] == radius]) for radius in r], marker='o', label='Residual / input norm')
ax.plot(r, [np.mean([x['cap_saturation_fraction'] for x in feature if x['radius'] == radius]) for radius in r], marker='s', label='Cap fraction')
ax.set(xlabel='Gaussian blur radius (pixels)', ylabel='Fraction / ratio', title='Enhancer feature diagnostics', xticks=r)
ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(FIG / 'residual_vs_radius.png', dpi=160); plt.close(fig)

# Deterministic first three examples, same question/ROI at each severity; no restored RGB claim.
gallery = ['<!doctype html><meta charset="utf-8"><title>Notebook 09 fixed-ROI examples</title>',
           '<style>body{font:14px sans-serif;max-width:1200px;margin:auto}img{max-width:180px;max-height:130px}td{vertical-align:top;padding:8px;border:1px solid #ddd}table{border-collapse:collapse}</style>',
           '<h1>Fixed ROI across blur radii</h1><p>Displayed pixels are blurred inputs. The enhancer changes features only.</p>']
from src.blur import blur_image
for q in sorted(ENTRIES)[:3]:
    e = ENTRIES[q]
    gallery.append(f'<h2>Question {q}: {escape(e.question)}</h2><table><tr><th>Radius</th><th>Global input</th><th>Fixed ROI input</th><th>Raw answer</th><th>Enhanced answer</th></tr>')
    with Image.open('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images/' + str(e.image_id) + '.jpg') as im:
        clean = im.convert('RGB')
    for radius in RADII:
        img = clean if radius == 0 else blur_image(clean, radius)
        if e.roi_fallback == 'full_image': roi = img
        else:
            x1,y1,x2,y2=e.roi_bbox_expanded
            roi=img.crop((math.floor(x1),math.floor(y1),math.ceil(x2),math.ceil(y2)))
        def data_url(pil):
            p=pil.copy();p.thumbnail((180,130));buf=io.BytesIO();p.save(buf,format='JPEG',quality=75)
            return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
        gallery.append(f'<tr><td>{radius:g}</td><td><img src="{data_url(img)}"></td><td><img src="{data_url(roi)}"></td>'
                       f'<td>{escape(vqa[(radius,"raw",q)]["pred"])}</td><td>{escape(vqa[(radius,"enhanced",q)]["pred"])}</td></tr>')
    gallery.append('</table>')
(WORK / 'qualitative_examples.html').write_text('\n'.join(gallery), encoding='utf8')

best = max(vqa_rows, key=lambda x: x['delta_pp'])
clean = vqa_rows[0]
rec2 = next(x for x in recovery_rows if x['radius'] == 2.0)
def claim(row):
    if row['ci95_lo_pp'] > 0: return 'paired CI above zero'
    if row['ci95_hi_pp'] < 0: return 'paired CI below zero'
    return 'paired CI includes zero'
report = ['# Notebook 09 — Cross-severity Gaussian blur robustness', '',
          'Inference-only. The checkpoint is Notebook 06 `no_psu/best.pt` step 300, SHA-256 `'+json.loads((WORK/'checkpoint_metadata.json').read_text())['sha256']+'`. The same locked 1,000 TextVQA questions and 200 TextOCR crops are used at radii 0, 1, 2, 3, 4. ROI coordinates come from radius-2 grounding and never change.',
          '', '| Radius | Raw VQA | Enhanced VQA | Gain (pp) | 95% CI (pp) | Raw CER | Enhanced CER |',
          '|---:|---:|---:|---:|---:|---:|---:|']
for v, o in zip(vqa_rows, ocr_rows):
    report.append(f"| {v['radius']:g} | {v['raw_accuracy']:.2%} | {v['enhanced_accuracy']:.2%} | {v['delta_pp']:+.2f} | [{v['ci95_lo_pp']:+.2f}, {v['ci95_hi_pp']:+.2f}] | {o['raw_capped_macro_cer']:.4f} | {o['enhanced_capped_macro_cer']:.4f} |")
report += ['', '## Answers', '',
    f"- Unseen radii 1, 3, 4: "+ '; '.join(f"r={v['radius']:g} gain {v['delta_pp']:+.2f} pp ({claim(v)})" for v in vqa_rows if v['radius'] in (1,3,4))+'.',
    f"- Clean images: TextVQA {clean['delta_pp']:+.2f} pp ({claim(clean)}); OCR CER difference {ocr_rows[0]['cer_delta_enhanced_minus_raw']:+.4f}, CI95 [{ocr_rows[0]['ci95_lo']:+.4f}, {ocr_rows[0]['ci95_hi']:+.4f}].",
    f"- Largest observed TextVQA gain: radius {best['radius']:g}, {best['delta_pp']:+.2f} pp. This is descriptive, not a checkpoint/parameter selection.",
    f"- At radius 2, same-cohort raw clean accuracy {clean['raw_accuracy']:.2%}; blur gap {rec2['performance_lost_pp']:+.2f} pp; enhancement gain {rec2['gain_pp']:+.2f} pp; gap recovered {rec2['gap_recovered_pct'] if rec2['gap_recovered_pct'] != '' else 'undefined'}%.",
    '- VisionGuard clamp fraction by radius: '+', '.join(f"r={v['radius']:g}: {v['vision_guard_clamp_fraction']:.2%}" for v in vqa_rows)+'.',
    '- OCR and VQA curves are reported separately; OCR improvement alone does not prove transfer to question answering.',
    f'- Radius-2 exact-answer agreement with Notebook 07 outputs: {historic_match}.',
    '', '## Limits and decision', '',
    'Fixed ROIs isolate blur severity after grounding. This does not measure how ROI selection itself degrades at unseen blur levels. The TextVQA cohort was previously viewed; all findings are retrospective. This experiment has one checkpoint and no new training seed. It does not test motion blur, defocus blur, JPEG artifacts or real-world blur. A multi-degradation training or gating study would require an independent test and cannot be justified solely by these five retrospective points.',
    '', 'All paired VQA differences use image-cluster bootstrap. The five two-sided tests have Holm-adjusted p-values in `paired_comparison.json`; a CI including zero is not equivalence.', '']
(WORK / 'final_report.md').write_text('\n'.join(report), encoding='utf8')
with zipfile.ZipFile(WORK / 'notebook09_results.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in WORK.rglob('*'):
        if path.is_file() and path.name != 'notebook09_results.zip':
            archive.write(path, path.relative_to(WORK))
    for name in ('09_blur_robustness_evaluation.ipynb','evaluation_config.json','experiment_plan.md','eval09.py','postprocess09.py'):
        path=PROJECT/name
        if path.is_file():archive.write(path,name)
print('\n'.join(report), flush=True)
