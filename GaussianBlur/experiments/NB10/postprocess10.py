"""CPU-only paired statistics, plots, report and complete result archive."""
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

PROJECT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook10_h200')
INPUT,WORK=PROJECT/'input',PROJECT/'work'
FIG=WORK/'figures';FIG.mkdir(exist_ok=True)
sys.path.insert(0,str(PROJECT/'source'))
from src import train_llm as TL
from src.blur import blur_image
from src.manifest import load_manifest

RADII=(0.,1.,2.,3.,4.)
ARMS=('raw','fixed_best','fixed800','multi800','multi_best')
ENTRIES={int(x.question_id):x for x in load_manifest(str(INPUT/'evaluation_manifest.json')).entries}

def latest(path,field):
    result={}
    for line in path.read_text(encoding='utf8').splitlines():
        x=json.loads(line);result[(float(x['radius']),x['arm'],x[field])]=x
    return result

def write_json(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=float),encoding='utf8')
def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

vqa=latest(WORK/'textvqa_predictions.jsonl','question_id')
rec=latest(WORK/'recognition_predictions.jsonl','crop_key')
assert len(vqa)==25000 and len(rec)==5000
assert all(x['error'] is None for x in vqa.values())
assert all(x['error'] is None for x in rec.values())
ids=sorted(ENTRIES)
assert len(ids)==1000
image_ids=np.array([str(ENTRIES[q].image_id) for q in ids])
clusters=[np.flatnonzero(image_ids==image) for image in sorted(set(image_ids))]
assert sum(len(x) for x in clusters)==1000
score={arm:np.array([[vqa[(r,arm,q)]['vqa_acc'] for q in ids] for r in RADII],dtype=float) for arm in ARMS}
assert all(np.isfinite(x).all() for x in score.values())
assert all(vqa[(r,arm,q)]['input_sha256']==vqa[(r,'raw',q)]['input_sha256']
           for r in RADII for arm in ARMS for q in ids)

def cluster_inference(diff,seed=1337,nboot=4000,nperm=10000):
    """Input shape (radii, questions); resample/sign-flip entire image clusters."""
    rng=np.random.default_rng(seed)
    cluster_sums=np.array([diff[:,ix].sum() for ix in clusters])
    cluster_sizes=np.array([len(ix)*diff.shape[0] for ix in clusters])
    sample=rng.integers(len(clusters),size=(nboot,len(clusters)))
    boots=cluster_sums[sample].sum(axis=1)/cluster_sizes[sample].sum(axis=1)
    lo,hi=np.percentile(boots,[2.5,97.5])
    observed=float(diff.mean())
    null=(rng.choice((-1,1),size=(nperm,len(clusters)))*cluster_sums).sum(axis=1)/cluster_sizes.sum()
    p=float((1+np.count_nonzero(np.abs(null)>=abs(observed)))/(1+nperm))
    return {'delta':observed,'ci95':[float(lo),float(hi)],'p_unadjusted':p,
            'n_questions':len(ids),'n_images':len(clusters),'n_boot':nboot}

def counts(diff):
    return {'improved':int(np.count_nonzero(diff>0)),
            'worsened':int(np.count_nonzero(diff<0)),
            'unchanged':int(np.count_nonzero(diff==0))}

comparisons={}
for label,a,b in (('primary_matched','fixed800','multi800'),
                  ('secondary_best','fixed_best','multi_best')):
    group={}
    for k,r in enumerate(RADII):
        d=score[b][k]-score[a][k]
        pair=cluster_inference(d[None,:],seed=2020+k)
        pair.update(counts(d));pair['fixed_accuracy']=float(score[a][k].mean())
        pair['multi_accuracy']=float(score[b][k].mean())
        pair['changed_answers']=sum(vqa[(r,a,q)]['pred']!=vqa[(r,b,q)]['pred'] for q in ids)
        group[str(r)]=pair
    group['macro5']=cluster_inference(score[b]-score[a],seed=2030)
    group['macro4_outside_r2']=cluster_inference((score[b]-score[a])[[0,1,3,4]],seed=2031)
    # Two locked primary tests: radius 2 and five-radius macro average.
    if label=='primary_matched':
        tests=[group['2.0'],group['macro5']]
        ranked=sorted(tests,key=lambda x:x['p_unadjusted'])
        running=0.
        for index,pair in enumerate(ranked):
            running=max(running,min(1.,(len(ranked)-index)*pair['p_unadjusted']))
            pair['p_holm_primary']=running
    # Five descriptive per-radius comparisons have separate Holm correction.
    ranked=sorted((group[str(r)] for r in RADII),key=lambda x:x['p_unadjusted'])
    running=0.
    for index,pair in enumerate(ranked):
        running=max(running,min(1.,(len(ranked)-index)*pair['p_unadjusted']))
        pair['p_holm_radius_family']=running
    comparisons[label]=group

# Supplementary enhanced-minus-raw comparisons for each training/selection arm.
comparisons['vs_raw']={}
for arm in ('fixed800','multi800','fixed_best','multi_best'):
    group={}
    for k,r in enumerate(RADII):
        d=score[arm][k]-score['raw'][k]
        pair=cluster_inference(d[None,:],seed=3000+100*ARMS.index(arm)+k)
        pair.update(counts(d));group[str(r)]=pair
    ranked=sorted(group.values(),key=lambda x:x['p_unadjusted'])
    running=0.
    for index,pair in enumerate(ranked):
        running=max(running,min(1.,(len(ranked)-index)*pair['p_unadjusted']))
        pair['p_holm_radius_family']=running
    comparisons['vs_raw'][arm]=group

vqa_rows=[];rec_rows=[];recovery_rows=[]
for k,r in enumerate(RADII):
    row={'radius':r,'n_questions':1000,'n_images':len(clusters)}
    for arm in ARMS: row[arm+'_accuracy']=float(score[arm][k].mean())
    row['multi800_minus_fixed800_pp']=100*comparisons['primary_matched'][str(r)]['delta']
    row['multi_best_minus_fixed_best_pp']=100*comparisons['secondary_best'][str(r)]['delta']
    for arm in comparisons['vs_raw']:
        row[arm+'_minus_raw_pp']=100*comparisons['vs_raw'][arm][str(r)]['delta']
    vqa_rows.append(row)
    keys=sorted(key for radius,arm,key in rec if radius==r and arm=='raw')
    assert len(keys)==200
    targets=[rec[(r,'raw',key)]['target'] for key in keys]
    assert all([rec[(r,arm,key)]['target'] for key in keys]==targets for arm in ARMS)
    ocr={arm:TL.score_transcripts([rec[(r,arm,key)]['pred'] for key in keys],targets) for arm in ARMS}
    ocr_row={'radius':r,'n_crops':len(keys)}
    for arm in ARMS:
        ocr_row[arm+'_capped_macro_cer']=float(ocr[arm]['cer_crop'])
        ocr_row[arm+'_corpus_cer']=float(ocr[arm]['cer'])
        ocr_row[arm+'_word_accuracy']=float(ocr[arm]['word_acc'])
    for label,a,b in (('primary_matched','fixed800','multi800'),('secondary_best','fixed_best','multi_best')):
        pair=TL.bootstrap_crop_diff(ocr[b]['crop_cer'],ocr[a]['crop_cer'],n=4000,seed=2040+k)
        comparisons[label][str(r)]['ocr']={'delta_capped_cer':pair['diff'],
            'ci95':[pair['lo'],pair['hi']],**counts(np.array(ocr[a]['crop_cer'])-np.array(ocr[b]['crop_cer']))}
        ocr_row[label+'_delta_capped_cer']=pair['diff']
        ocr_row[label+'_ci95_lo']=pair['lo'];ocr_row[label+'_ci95_hi']=pair['hi']
    for arm in comparisons['vs_raw']:
        pair=TL.bootstrap_crop_diff(ocr[arm]['crop_cer'],ocr['raw']['crop_cer'],n=4000,seed=3500+k)
        comparisons['vs_raw'][arm][str(r)]['ocr']={'delta_capped_cer':pair['diff'],
            'ci95':[pair['lo'],pair['hi']],**counts(np.array(ocr['raw']['crop_cer'])-np.array(ocr[arm]['crop_cer']))}
    rec_rows.append(ocr_row)
    if r>0:
        clean=float(score['raw'][0].mean());raw=row['raw_accuracy'];gap=clean-raw
        item={'radius':r,'clean_reference':clean,'raw_blur_accuracy':raw,'blur_gap_pp':100*gap}
        for arm in ('fixed800','multi800','fixed_best','multi_best'):
            gain=row[arm+'_accuracy']-raw
            item[arm+'_gain_pp']=100*gain
            item[arm+'_gap_recovered_pct']=100*gain/gap if gap>0 else ''
        recovery_rows.append(item)

write_json(WORK/'paired_comparison.json',comparisons)
write_csv(WORK/'textvqa_metrics_by_radius.csv',vqa_rows)
write_csv(WORK/'recognition_metrics_by_radius.csv',rec_rows)
write_csv(WORK/'performance_recovery.csv',recovery_rows)
holdout=[json.loads(line) for line in (WORK/'holdout_metrics.jsonl').read_text().splitlines()]
write_csv(WORK/'holdout_metrics.csv',holdout)
features=[json.loads(line) for line in (WORK/'feature_diagnostics.jsonl').read_text().splitlines()]
assert len(features)==300
write_csv(WORK/'feature_diagnostics.csv',features)

def plot_lines(path,title,ylabel,series,x_values=None):
    x_values=RADII if x_values is None else x_values
    fig,ax=plt.subplots(figsize=(8,4.5))
    for name,values in series:
        assert len(x_values)==len(values),(name,len(x_values),len(values))
        ax.plot(x_values,values,marker='o',label=name)
    ax.set(xlabel='Gaussian blur radius',ylabel=ylabel,title=title,xticks=x_values)
    ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(FIG/path,dpi=160);plt.close(fig)

plot_lines('textvqa_accuracy_vs_radius.png','TextVQA on fixed ROIs','Soft accuracy',
    [(arm,[x[arm+'_accuracy'] for x in vqa_rows]) for arm in ('raw','fixed800','multi800')])
plot_lines('ocr_cer_vs_radius.png','OCR recognition','Capped macro CER',
    [(arm,[x[arm+'_capped_macro_cer'] for x in rec_rows]) for arm in ('raw','fixed800','multi800')])
plot_lines('performance_gap_recovered.png','Gap recovered relative to clean raw input','Recovered gap (%)',
    [(arm,[x[arm+'_gap_recovered_pct'] for x in recovery_rows]) for arm in ('fixed800','multi800')],
    x_values=[x['radius'] for x in recovery_rows])
fig,ax=plt.subplots(figsize=(8,4.5))
ci=[comparisons['primary_matched'][str(r)]['ci95'] for r in RADII]
delta=np.array([comparisons['primary_matched'][str(r)]['delta'] for r in RADII])*100
errors=np.array([[d-100*x[0] for d,x in zip(delta,ci)],
                 [100*x[1]-d for d,x in zip(delta,ci)]])
ax.errorbar(RADII,delta,yerr=errors,fmt='o-',capsize=4)
ax.axhline(0,color='gray',lw=1);ax.set(xlabel='Gaussian blur radius',
    ylabel='Multi800 minus Fixed800 (pp)',title='Matched-step TextVQA difference',xticks=RADII)
ax.grid(alpha=.25);fig.tight_layout();fig.savefig(FIG/'multi_minus_fixed_ci.png',dpi=160);plt.close(fig)
logs=[json.loads(x) for x in (WORK/'training_logs.jsonl').read_text().splitlines()]
logs={int(x['step']):x for x in logs};assert len(logs)==800
fig,ax=plt.subplots(figsize=(8,4.5));ax.plot(sorted(logs),[logs[k]['ce'] for k in sorted(logs)],lw=.8)
ax.set(xlabel='Optimizer update',ylabel='OCR CE',title='Multi-severity training CE');ax.grid(alpha=.25)
fig.tight_layout();fig.savefig(FIG/'training_ocr_ce.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.5))
for r in RADII:
    xs=[k for k in sorted(logs) if str(int(r)) in logs[k]['ce_by_radius']]
    ys=[logs[k]['ce_by_radius'][str(int(r))] for k in xs]
    ax.plot(xs,ys,lw=.7,alpha=.65,label=f'r={r:g}')
ax.set(xlabel='Optimizer update',ylabel='OCR CE in batch',title='Training CE by assigned radius')
ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(FIG/'training_ocr_ce_by_radius.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4));prob=[.1,.2,.4,.2,.1]
ax.bar(RADII,prob);ax.set(xlabel='Gaussian blur radius',ylabel='Fraction of 6,400 presentations',
    title='Locked training blur distribution',xticks=RADII);fig.tight_layout()
fig.savefig(FIG/'training_blur_distribution.png',dpi=160);plt.close(fig)

gallery=['<!doctype html><meta charset="utf-8"><title>Notebook 10 fixed ROI examples</title>',
 '<style>body{font:14px sans-serif;max-width:1200px;margin:auto}img{max-width:180px;max-height:130px}td{padding:8px;border:1px solid #ddd;vertical-align:top}table{border-collapse:collapse}</style>',
 '<h1>Same images and fixed ROIs across blur severities</h1><p>Displayed pixels are inputs. The Enhancer changes visual features, not RGB pixels.</p>']
def thumb(im):
    image=im.copy();image.thumbnail((180,130));buf=io.BytesIO();image.save(buf,format='JPEG',quality=75)
    return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
for q in ids[:3]:
    entry=ENTRIES[q]
    with Image.open('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images/'+str(entry.image_id)+'.jpg') as im:
        clean=im.convert('RGB')
    gallery.append(f'<h2>Question {q}: {escape(entry.question)}</h2><table><tr><th>Radius</th><th>Global</th><th>ROI</th><th>Raw</th><th>Fixed800</th><th>Multi800</th></tr>')
    for r in RADII:
        image=clean if r==0 else blur_image(clean,r)
        if entry.roi_fallback=='full_image':roi=image
        else:
            x1,y1,x2,y2=entry.roi_bbox_expanded
            roi=image.crop((math.floor(x1),math.floor(y1),math.ceil(x2),math.ceil(y2)))
        gallery.append(f'<tr><td>{r:g}</td><td><img src="{thumb(image)}"></td><td><img src="{thumb(roi)}"></td>'+''.join(
            f'<td>{escape(vqa[(r,arm,q)]["pred"])}</td>' for arm in ('raw','fixed800','multi800'))+'</tr>')
    gallery.append('</table>')
(WORK/'qualitative_examples.html').write_text('\n'.join(gallery),encoding='utf8')

# Architecture is identical; only training image degradation differs.
fig,ax=plt.subplots(figsize=(10,2.5));ax.axis('off')
ax.text(.02,.67,'Fixed: original image → GaussianBlur(2) → same crop → frozen Qwen → Full Enhancer → OCR CE',fontsize=10)
ax.text(.02,.27,'Multi: original image → GaussianBlur(r), r∈{0,1,2,3,4} → same crop → frozen Qwen → Full Enhancer → OCR CE',fontsize=10)
fig.tight_layout();fig.savefig(FIG/'training_pipeline.png',dpi=160);plt.close(fig)

primary=comparisons['primary_matched'];r2=primary['2.0'];macro=primary['macro5']
best=comparisons['secondary_best']['2.0']
ocr2=next(x for x in rec_rows if x['radius']==2.)
recovery2=next(x for x in recovery_rows if x['radius']==2.)
def interval(x):return f"[{x['ci95'][0]*100:+.2f}, {x['ci95'][1]*100:+.2f}]"
def support(x):return 'CI excludes zero' if x['ci95'][0]*x['ci95'][1]>0 else 'CI includes zero'
report=['# Notebook 10 — Multi-severity training','',
    'The only training change was Gaussian blur radius assignment. Full Enhancer, OCR-only loss, optimizer, 800 updates, batch size eight, sample order, ROI geometry and Qwen precision were held fixed. Notebook 06 historical no-PSU step 800 is the primary reference; both arms start from the same verified initialization hash.','',
    '| Radius | Raw VQA | Fixed800 | Multi800 | Multi−Fixed (pp) | 95% CI (pp) | Fixed OCR CER | Multi OCR CER |',
    '|---:|---:|---:|---:|---:|---:|---:|---:|']
for v,o in zip(vqa_rows,rec_rows):
    c=primary[str(v['radius'])]
    report.append(f"| {v['radius']:g} | {v['raw_accuracy']:.2%} | {v['fixed800_accuracy']:.2%} | {v['multi800_accuracy']:.2%} | {100*c['delta']:+.2f} | {interval(c)} | {o['fixed800_capped_macro_cer']:.4f} | {o['multi800_capped_macro_cer']:.4f} |")
report +=['','## Main findings','',
    f"- Radius 2: Multi800 − Fixed800 = {100*r2['delta']:+.2f} percentage points, CI95 {interval(r2)}, Holm-adjusted p={r2['p_holm_primary']:.4f}; {support(r2)}.",
    f"- Five-radius macro average: {100*macro['delta']:+.2f} pp, CI95 {interval(macro)}, Holm-adjusted p={macro['p_holm_primary']:.4f}; {support(macro)}.",
    f"- Four radii outside 2: {100*primary['macro4_outside_r2']['delta']:+.2f} pp, CI95 {interval(primary['macro4_outside_r2'])}.",
    f"- Radius-2 OCR: Fixed800 {ocr2['fixed800_capped_macro_cer']:.4f}, Multi800 {ocr2['multi800_capped_macro_cer']:.4f}; paired CER difference {ocr2['primary_matched_delta_capped_cer']:+.4f}, CI95 [{ocr2['primary_matched_ci95_lo']:+.4f}, {ocr2['primary_matched_ci95_hi']:+.4f}]. Lower is better.",
    f"- Clean radius 0: Fixed800 {vqa_rows[0]['fixed800_accuracy']:.2%}, Multi800 {vqa_rows[0]['multi800_accuracy']:.2%}; clean preservation must be judged from this direct comparison.",
    f"- Radius-2 blur gap recovered: Fixed800 {recovery2['fixed800_gap_recovered_pct']:.2f}%, Multi800 {recovery2['multi800_gap_recovered_pct']:.2f}%; difference {recovery2['multi800_gap_recovered_pct']-recovery2['fixed800_gap_recovered_pct']:+.2f} percentage points of the gap.",
    f"- Best-checkpoint practical comparison at radius 2: Multi best − NB06 best = {100*best['delta']:+.2f} pp, CI95 {interval(best)}. Selection used the same radius-2 OCR holdout, never TextVQA.",
    '', '## Interpretation and decision','']
if r2['ci95'][0]>0 and macro['ci95'][0]>0 and r2['p_holm_primary']<.05 and macro['p_holm_primary']<.05:
    decision='The two locked primary comparisons support multi-severity training on this cohort. Independent confirmation remains necessary before choosing it as the final method.'
elif r2['delta']<0 and macro['delta']>0:
    decision='The observed result trades radius-2 accuracy for average robustness. Keep Notebook 06 as the reference because radius 2 is the primary task.'
else:
    decision='The evidence does not establish a clear improvement on both locked primary outcomes. Keep Notebook 06 as the reference pending independent confirmation.'
report += [decision,'',
    'OCR and VQA results are distinct outcomes; a CER improvement alone does not prove better answer reasoning. Per-radius tests are secondary and their separate Holm correction appears in `paired_comparison.json`. A CI crossing zero does not establish equivalence. The same image is kept intact in the cluster bootstrap across questions and radii. The previously viewed TextVQA and OCR cohorts make this a retrospective comparison. One training seed cannot quantify seed-to-seed variation. Fixed ROIs from radius 2 isolate the enhancer and do not evaluate ROI-selector robustness. All five tested integer radii were present in multi-severity training. Inference architecture and parameter count are unchanged; training blur generation has extra CPU cost, with measured training time in `dataset_exposure_audit.json`.','']
(WORK/'final_report.md').write_text('\n'.join(report),encoding='utf8')

# Include all checkpoint weights; zip size is reported rather than silently omitting them.
archive_path=WORK/'notebook10_results.zip'
with zipfile.ZipFile(archive_path,'w',zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
    for path in WORK.rglob('*'):
        if path.is_file() and path!=archive_path:z.write(path,path.relative_to(WORK))
    for name in ('training_config.json','training_severity_schedule.json'):
        z.write(INPUT/name,name)
    for name in ('10_multi_severity_training.ipynb','train10.py','eval10.py',
                 'postprocess10.py','experiment_plan.md','source_audit.md'):
        path=PROJECT/name
        if path.is_file():z.write(path,name)
print('\n'.join(report),flush=True)
print('NOTEBOOK10_POSTPROCESS_COMPLETE',archive_path,archive_path.stat().st_size,flush=True)
