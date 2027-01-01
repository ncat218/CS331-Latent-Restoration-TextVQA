"""CPU-only paired statistics, report and non-weight artifact package."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
import html
import math
import re
import sys
import zipfile

import numpy as np
from PIL import Image

PROJECT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook12_h200')
INPUT,WORK=PROJECT/'input',PROJECT/'work'
sys.path.insert(0,str(PROJECT/'source'))
from src import train_llm as TL
from src.manifest import load_manifest
from src.blur import blur_image

BRANCHES=('b','c','d','e0','e','f','g','h','h0')
ARMS=('raw','a800','a_best')+tuple(x+'800' for x in BRANCHES)+tuple(x+'_best' for x in BRANCHES)

def write_json(name,value):(WORK/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,default=float))
def write_csv(name,rows):
    with (WORK/name).open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def latest(path,key):
    result={}
    for line in path.read_text(encoding='utf8').splitlines():
        x=json.loads(line);result[(x['arm'],x[key])]=x
    return result

vqa=latest(WORK/'textvqa_predictions.jsonl','question_id')
rec=latest(WORK/'recognition_predictions.jsonl','crop_key')
assert len(vqa)==len(ARMS)*1000 and len(rec)==len(ARMS)*200
assert all(x['error'] is None for x in vqa.values()) and all(x['error'] is None for x in rec.values())
entries={int(e.question_id):e for e in load_manifest(str(INPUT/'evaluation_manifest.json')).entries}
ids=sorted(entries);assert len(ids)==1000
images=np.array([str(entries[q].image_id) for q in ids])
clusters=[np.flatnonzero(images==x) for x in sorted(set(images))]
scores={arm:np.array([vqa[(arm,q)]['vqa_acc'] for q in ids]) for arm in ARMS}
assert all(np.isfinite(s).all() for s in scores.values())
assert all(vqa[(arm,q)]['input_sha256']==vqa[('raw',q)]['input_sha256'] for arm in ARMS for q in ids)

def comparison(a,b,seed):
    d=scores[b]-scores[a]
    rng=np.random.default_rng(seed)
    sums=np.array([d[index].sum() for index in clusters]);sizes=np.array([len(index) for index in clusters])
    boot=np.empty(4000)
    for start in range(0,4000,200):
        draw=rng.integers(len(clusters),size=(min(200,4000-start),len(clusters)))
        boot[start:start+len(draw)]=sums[draw].sum(1)/sizes[draw].sum(1)
    ci=np.percentile(boot,[2.5,97.5])
    null=np.empty(10000)
    for start in range(0,10000,200):
        signs=rng.choice((-1,1),size=(min(200,10000-start),len(clusters)))
        null[start:start+len(signs)]=(signs*sums).sum(1)/sizes.sum()
    p=(1+np.count_nonzero(np.abs(null)>=abs(d.mean())))/10001
    return {'a':a,'b':b,'a_accuracy':float(scores[a].mean()),'b_accuracy':float(scores[b].mean()),
            'delta':float(d.mean()),'ci95':[float(ci[0]),float(ci[1])],
            'p_unadjusted':float(p),'n_questions':1000,'n_images':len(clusters),
            'improved':int((d>0).sum()),'worsened':int((d<0).sum()),'unchanged':int((d==0).sum())}

primary={'b_minus_a':('a800','b800'),'c_minus_b':('b800','c800'),
         'd_minus_c':('c800','d800'),'e_minus_a':('a800','e800'),
         'f_minus_e':('e800','f800'),'g_minus_f':('f800','g800'),
         'h_minus_g':('g800','h800'),'e_minus_e0':('e0800','e800'),
         'h_minus_h0':('h0800','h800')}
pairs={**primary}
for arm in ('a800',)+tuple(x+'800' for x in BRANCHES):pairs[arm+'_minus_raw']=('raw',arm)
for a,b in (('a_best','b_best'),('b_best','c_best'),('c_best','d_best'),
            ('a_best','e_best'),('e_best','f_best'),('f_best','g_best'),
            ('g_best','h_best')):pairs[b+'_minus_'+a]=(a,b)
results={name:comparison(a,b,11000+i) for i,(name,(a,b)) in enumerate(pairs.items())}
ranked=sorted((results[name] for name in primary),key=lambda x:x['p_unadjusted'])
running=0.
for index,row in enumerate(ranked):
    running=max(running,min(1.,(len(ranked)-index)*row['p_unadjusted']))
    row['p_holm_primary']=running

keys=sorted(key for arm,key in rec if arm=='raw');assert len(keys)==200
targets=[rec[('raw',k)]['target'] for k in keys]
assert all([rec[(arm,k)]['target'] for k in keys]==targets for arm in ARMS)
ocr={arm:TL.score_transcripts([rec[(arm,k)]['pred'] for k in keys],targets) for arm in ARMS}
rec_rows=[]
for arm in ARMS:
    x=ocr[arm]
    rec_rows.append({'arm':arm,'n_crops':200,'capped_macro_cer':x['cer_crop'],
                     'uncapped_macro_cer':float(np.mean(np.array(x['ed'])/np.maximum(x['len'],1))),
                     'corpus_cer':x['cer'],'word_accuracy':x['word_acc']})
for name,(a,b) in pairs.items():
    outcome=TL.bootstrap_crop_diff(ocr[b]['crop_cer'],ocr[a]['crop_cer'],n=4000,seed=13000+len(name))
    results[name]['ocr']={'delta_capped_cer':outcome['diff'],
                          'ci95':[outcome['lo'],outcome['hi']]}
write_json('paired_comparison.json',results)
write_csv('recognition_metrics.csv',rec_rows)
vqa_rows=[];latency=[]
for arm in ARMS:
    times=[vqa[(arm,q)]['latency_s'] for q in ids]
    vqa_rows.append({'arm':arm,'n_questions':1000,'soft_accuracy':float(scores[arm].mean()),
                     'median_latency_s':float(np.median(times))})
    latency.append({'arm':arm,'mean_s':float(np.mean(times)),'median_s':float(np.median(times)),
                    'provenance':'Notebook 09 earlier session' if arm in ('raw','a_best') else 'Notebook 12 current session'})
write_csv('textvqa_metrics.csv',vqa_rows)
write_csv('latency_metrics.csv',latency)

# Rules are based on question text only and must be frozen before inspecting
# outcomes. These coarse groups are descriptive and can overlap in meaning.
def question_group(question):
    q=question.lower()
    if re.search(r'\b(where|location|position|which side|top|bottom|left|right)\b',q):return 'position'
    if re.search(r'\b(above|below|next to|beside|between|behind|in front of|near)\b',q):return 'spatial_relation'
    if re.search(r'\b(how many|number|date|year|price|amount|digits?)\b',q):return 'number'
    if re.search(r'\b(what does|what is written|what word|what text|read|spell|say)\b',q):return 'text_transcription'
    return 'other_context'
groups={name:[q for q in ids if question_group(entries[q].question)==name] for name in
        ('position','spatial_relation','number','text_transcription','other_context')}
subgroup_rows=[]
for name,group_ids in groups.items():
    for arm in ('a800',)+tuple(x+'800' for x in BRANCHES):
        values=[vqa[(arm,q)]['vqa_acc'] for q in group_ids]
        subgroup_rows.append({'group':name,'arm':arm,'n_questions':len(values),
                              'soft_accuracy':float(np.mean(values)) if values else None})
write_csv('spatial_subgroups.csv',subgroup_rows)
write_json('spatial_group_rules.json',{'priority':['position','spatial_relation','number','text_transcription','other_context'],
    'rules':'Frozen keyword rules in postprocess12.py; disjoint first-match groups; descriptive only',
    'counts':{name:len(qids) for name,qids in groups.items()}})

# Fixed question-ID selection, independent of branch outcomes. Display the
# actual radius-2 ROI together with predictions; no hand-picked successes.
gallery=WORK/'qualitative_gallery'/'vqa_fixed'
gallery.mkdir(parents=True,exist_ok=True)
gallery_ids=ids[:12]
image_root=Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
page=['<!doctype html><meta charset="utf-8"><title>Notebook 12 fixed VQA gallery</title>',
      '<style>body{font:14px sans-serif;background:#181818;color:white}section{margin:2em 0;padding:1em;border:1px solid #666}img{max-width:500px;max-height:380px;margin-right:10px}table{border-collapse:collapse}td,th{border:1px solid #777;padding:5px}</style>',
      '<h1>Fixed TextVQA examples</h1><p>First 12 question IDs in the locked cohort; no outcome-based selection. All images use radius-2 blur and frozen ROIs.</p>']
for qid in gallery_ids:
    entry=entries[qid]
    with Image.open(image_root/f'{entry.image_id}.jpg') as im:
        blurred=blur_image(im.convert('RGB'),2.)
    if entry.roi_fallback=='full_image':roi=blurred.copy()
    else:
        x1,y1,x2,y2=entry.roi_bbox_expanded
        assert 0<=x1<x2<=blurred.width and 0<=y1<y2<=blurred.height
        roi=blurred.crop((math.floor(x1),math.floor(y1),math.ceil(x2),math.ceil(y2)))
    blurred.save(gallery/f'{qid}_full.jpg',quality=85)
    roi.save(gallery/f'{qid}_roi.jpg',quality=90)
    page.append(f'<section><h2>Question {qid}</h2><p>{html.escape(entry.question)}</p>')
    page.append(f'<p>Image {html.escape(str(entry.image_id))}; fallback {html.escape(str(entry.roi_fallback))}</p>')
    page.append(f'<img src="{qid}_full.jpg" alt="blurred full image"><img src="{qid}_roi.jpg" alt="blurred ROI">')
    page.append('<table><tr><th>Arm</th><th>Prediction</th><th>TextVQA soft score</th></tr>')
    for arm in ARMS:
        row=vqa[(arm,qid)]
        page.append(f'<tr><td>{html.escape(arm)}</td><td>{html.escape(row["pred"])}</td><td>{row["vqa_acc"]:.2f}</td></tr>')
    page.append('</table></section>')
(gallery/'index.html').write_text('\n'.join(page),encoding='utf8')
write_json('qualitative_gallery/vqa_fixed/selection.json',{'method':'first 12 sorted question IDs in locked evaluation cohort',
    'question_ids':gallery_ids,'blur_radius':2.,'outcome_based_selection':False})

cal=json.loads((WORK/'loss_calibration.json').read_text())
target_audit=json.loads((WORK/'glyph_target_audit.json').read_text())
parameter_path=WORK/'parameter_counts.csv'
parameters={}
if parameter_path.is_file():
    with parameter_path.open(newline='') as f:
        parameters={row['arm']:row for row in csv.DictReader(f)}
def evidence(name):
    row=results[name]
    delta=row['delta']*100;lo,hi=[v*100 for v in row['ci95']]
    oc=row['ocr']['delta_capped_cer']
    p=row.get('p_holm_primary')
    verdict=('positive after Holm correction' if lo>0 and p is not None and p<.05 else
             'negative after Holm correction' if hi<0 and p is not None and p<.05 else
             'inconclusive at the predeclared threshold')
    return f'{delta:+.2f} percentage points TextVQA (image-cluster CI95 [{lo:+.2f}, {hi:+.2f}]; Holm p={p:.4g}); OCR capped CER difference {oc:+.4f}. Result: {verdict}.'
report=['# Notebook 12 - CAM-inspired text-aware latent refinement','',
        'All new arms use the same historical 6,400 OCR sample presentations, radius-2 blur, frozen Qwen, 800 updates, and the same Full Enhancer initialization. The nine new configurations test word-polygon mask supervision, direct/context-preserving gating, synthetic glyph supervision, residual fusion, regular attention and deformable attention. E0 and H0 are controlled additional branches.','',
        '| Arm | TextVQA soft accuracy | OCR capped macro CER |',
        '|---|---:|---:|']
for arm in ARMS:
    report.append(f"| {arm} | {scores[arm].mean():.2%} | {ocr[arm]['cer_crop']:.4f} |")
report+=['','## Planned paired comparisons','']
for name in primary:
    x=results[name]
    report.append(f"- {name}: {x['delta']*100:+.2f} pp, CI95 [{x['ci95'][0]*100:+.2f}, {x['ci95'][1]*100:+.2f}] pp, Holm p={x['p_holm_primary']:.4f}; OCR capped CER difference {x['ocr']['delta_capped_cer']:+.4f}.")
report+=['','## Answers to the study questions','',
    '1. **Binary segmentation supervision (B versus A):** '+evidence('b_minus_a'),
    '2. **Direct residual gating (C versus B):** '+evidence('c_minus_b'),
    '3. **Context-preserving versus direct gating (D versus C):** '+evidence('d_minus_c'),
    '4. **Class-aware synthetic glyph supervision (E versus E0):** '+evidence('e_minus_e0')+
        ' Both target types are approximations; this is not a test against character-level ground truth.',
    '5. **Explicit glyph feature fusion (F versus E):** '+evidence('f_minus_e'),
    '6. **Regular cross-attention versus residual addition (G versus F):** '+evidence('g_minus_f'),
    '7. **Grouped deformable versus regular attention (H versus G):** '+evidence('h_minus_g'),
    '8. **Learned versus fixed zero offsets (H versus H0):** '+evidence('h_minus_h0'),
    '9. **Spatial and context questions:** Deterministic disjoint keyword groups and their sample counts appear in `spatial_subgroups.csv` and `spatial_group_rules.json`. These are descriptive and underpowered for a causal claim.',
    '10. **OCR to TextVQA transfer:** The pairwise lines above give both OCR capped CER and TextVQA effects on separate locked evaluation sets. A negative CER difference with a nonpositive or inconclusive TextVQA difference is an OCR gain without demonstrated answer transfer.',
    '11. **Parameter count and latency:** The table below separates training and actual inference parameters. Latency is median seconds per question; A-best and raw came from the earlier Notebook 09 session.',
    '', '| Arm | Trainable training parameters | Inference parameters | Median VQA latency (s) |',
    '|---|---:|---:|---:|']
for arm in ('a800',)+tuple(x+'800' for x in BRANCHES):
    short=arm[:-3] if arm!='a800' else 'a'
    p=parameters.get(short,{})
    train_count=p.get('training_parameters','pending parameter-count job')
    infer_count=p.get('inference_parameters','pending parameter-count job')
    times=[vqa[(arm,q)]['latency_s'] for q in ids]
    report.append(f'| {arm} | {train_count} | {infer_count} | {np.median(times):.3f} |')
report+=['','12. **Combining with Notebook 10 or 11:** This experiment trains and evaluates each component independently. A combined system has not been trained, so compatibility and added value remain hypotheses.',
    '13. **Unverified hypotheses:** Accurate character localization from word boxes, transfer beyond this fixed retrospective cohort and seed, stability under different blur severities, and benefit from combining with Notebook 10/11 are untested. Attention maps and sampling points show model mechanics, not causal explanations.','']
report+=['','## Interpretation and limits','',
    f"Training-only coefficients: {cal['weights']}. Synthetic glyph targets use DejaVu Sans, with {target_audit['n_samples']} audited training crops. They are approximate per-word renderings, not character-position ground truth.",
    'The word polygon mask uses strong positive supervision and weak uncertain exterior negatives. Mask precision and false positives are annotation-relative. E0 isolates binary versus class-aware synthetic glyph supervision; H0 isolates learned offsets against a fixed-offset deformable control.',
    'The previously viewed TextVQA cohort and one training seed limit generalization. Branches have different parameter counts. OCR gains alone do not establish transfer to VQA. Confidence intervals including zero do not establish equivalence. Raw and A-best latency come from Notebook 09 and are not same-session comparisons. No RGB restoration or external OCR is used at inference.','']
report.append('Numerical recovery: the original training job failed at D after 38 updates from an AMP nonfinite gradient. B/C were already complete. D restarted from its step-0 full checkpoint; the recovery script retries nonfinite AMP steps at a lower loss scale without advancing the optimizer step or sample index. See `recovery_audit.md` and `training_recovery_events.jsonl`. This intervention was made after observing the training failure.')
report.append('Spatial/question-type groups are assigned by frozen question-text keywords only; see `spatial_subgroups.csv`. They are small descriptive subgroups and cannot isolate a causal spatial-reasoning effect.')
report.append('Predetermined galleries: `qualitative_gallery/holdout_predictions/index.html` shows blurred OCR holdout crops, word/glyph targets, predictions, attention for a central query, and deformable sampling points. `qualitative_gallery/vqa_fixed/index.html` shows the first 12 locked question IDs, full image and ROI, all answers and soft scores. The two galleries use separate cohorts; sampling and attention images are descriptive.')
positive=[name for name in primary if results[name]['ci95'][0]>0 and results[name]['p_holm_primary']<.05]
report.append('Primary comparisons with a positive image-cluster CI and Holm p<0.05: '+(', '.join(positive) if positive else 'none')+'.')
(WORK/'final_report.md').write_text('\n'.join(report),encoding='utf8')

# The large checkpoint files are assembled into the final ZIP from the verified
# local archive after all outputs have been transferred. This lightweight ZIP
# is explicitly named partial so it cannot be confused with the final package.
archive=WORK/'notebook12_results_partial.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
    for path in WORK.rglob('*'):
        if path.is_file() and path!=archive and 'checkpoints' not in path.parts:
            z.write(path,path.relative_to(WORK))
    for name in ('12_cam_text_aware_latent_refinement.ipynb','paper_code_audit.md',
                 'source_audit.md','experiment_plan.md','recovery_audit.md'):
        path=PROJECT/name
        if path.is_file():z.write(path,name)
    for pattern in ('*.py','*.slurm'):
        for path in PROJECT.glob(pattern):
            if path.is_file():z.write(path,path.name)
    for path in (PROJECT/'source'/'src').rglob('*.py'):
        if path.is_file():z.write(path,path.relative_to(PROJECT))
print('\n'.join(report),flush=True)
print('NB12_POSTPROCESS_COMPLETE',archive,flush=True)
