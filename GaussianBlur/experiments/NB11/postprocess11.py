"""CPU-only Notebook 11 statistics, figures, report and complete model archive."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image,ImageOps,ImageDraw

PROJECT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook11_h200')
INPUT,WORK=PROJECT/'input',PROJECT/'work';FIG=WORK/'figures';FIG.mkdir(exist_ok=True)
sys.path.insert(0,str(PROJECT/'source'))
from src import train_llm as TL
from src.manifest import load_manifest

ARMS=('raw','a800','b800','c800','d800','a_best','b_best','c_best','d_best')
ENTRIES={int(e.question_id):e for e in load_manifest(str(INPUT/'evaluation_manifest.json')).entries}

def write_json(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=float),encoding='utf8')
def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def latest(path,field):
    result={}
    for line in path.read_text(encoding='utf8').splitlines():
        x=json.loads(line);result[(x['arm'],x[field])]=x
    return result

vqa=latest(WORK/'textvqa_predictions.jsonl','question_id')
rec=latest(WORK/'recognition_predictions.jsonl','crop_key')
assert len(vqa)==9000 and len(rec)==1800
assert all(x['error'] is None for x in vqa.values())
assert all(x['error'] is None for x in rec.values())
ids=sorted(ENTRIES);assert len(ids)==1000
images=np.array([str(ENTRIES[q].image_id) for q in ids])
clusters=[np.flatnonzero(images==x) for x in sorted(set(images))]
scores={arm:np.array([vqa[(arm,q)]['vqa_acc'] for q in ids]) for arm in ARMS}
assert all(np.isfinite(x).all() for x in scores.values())
assert all(vqa[(arm,q)]['input_sha256']==vqa[('raw',q)]['input_sha256'] for arm in ARMS for q in ids)

def cluster_pair(a,b,seed):
    d=scores[b]-scores[a]
    rng=np.random.default_rng(seed)
    sums=np.array([d[ix].sum() for ix in clusters]);sizes=np.array([len(ix) for ix in clusters])
    draw=rng.integers(len(clusters),size=(4000,len(clusters)))
    boots=sums[draw].sum(1)/sizes[draw].sum(1)
    ci=np.percentile(boots,[2.5,97.5])
    null=(rng.choice((-1,1),size=(10000,len(clusters)))*sums).sum(1)/sizes.sum()
    p=(1+np.count_nonzero(np.abs(null)>=abs(d.mean())))/10001
    return {'a':a,'b':b,'a_accuracy':float(scores[a].mean()),'b_accuracy':float(scores[b].mean()),
        'delta':float(d.mean()),'ci95':[float(ci[0]),float(ci[1])],
        'p_unadjusted':float(p),'n_questions':1000,'n_images':len(clusters),
        'improved':int((d>0).sum()),'worsened':int((d<0).sum()),'unchanged':int((d==0).sum()),
        'changed_predictions':sum(vqa[(a,q)]['pred']!=vqa[(b,q)]['pred'] for q in ids)}

pairs={'b_minus_a':('a800','b800'),'c_minus_b':('b800','c800'),
       'd_minus_b':('b800','d800'),'c_minus_d':('d800','c800'),
       'c_minus_a':('a800','c800'),'d_minus_a':('a800','d800')}
for arm in ('a800','b800','c800','d800'):pairs[arm+'_minus_raw']=('raw',arm)
comparisons={name:cluster_pair(a,b,2000+i) for i,(name,(a,b)) in enumerate(pairs.items())}
primary=[comparisons[k] for k in ('b_minus_a','c_minus_b','d_minus_b','c_minus_d')]
ranked=sorted(primary,key=lambda x:x['p_unadjusted']);running=0.
for index,row in enumerate(ranked):
    running=max(running,min(1.,(len(ranked)-index)*row['p_unadjusted']))
    row['p_holm_primary']=running
for name,(a,b) in {'b_minus_a_best':('a_best','b_best'),
                   'c_minus_b_best':('b_best','c_best'),
                   'd_minus_b_best':('b_best','d_best'),
                   'c_minus_d_best':('d_best','c_best')}.items():
    comparisons[name]=cluster_pair(a,b,4000+len(comparisons))

keys=sorted(k for arm,k in rec if arm=='raw');assert len(keys)==200
targets=[rec[('raw',k)]['target'] for k in keys]
assert all([rec[(arm,k)]['target'] for k in keys]==targets for arm in ARMS)
ocr={arm:TL.score_transcripts([rec[(arm,k)]['pred'] for k in keys],targets) for arm in ARMS}
def edit_types(reference,prediction):
    """Unit-cost Levenshtein backtrace: insertion/deletion/substitution in prediction."""
    a,b=reference,prediction
    dp=[[0]*(len(b)+1) for _ in range(len(a)+1)]
    for i in range(len(a)+1):dp[i][0]=i
    for j in range(len(b)+1):dp[0][j]=j
    for i in range(1,len(a)+1):
        for j in range(1,len(b)+1):
            dp[i][j]=min(dp[i-1][j]+1,dp[i][j-1]+1,dp[i-1][j-1]+(a[i-1]!=b[j-1]))
    i,j=len(a),len(b);ins=delete=sub=0
    while i or j:
        if i and j and a[i-1]==b[j-1] and dp[i][j]==dp[i-1][j-1]:i-=1;j-=1
        elif i and j and dp[i][j]==dp[i-1][j-1]+1:sub+=1;i-=1;j-=1
        elif j and dp[i][j]==dp[i][j-1]+1:ins+=1;j-=1
        else:delete+=1;i-=1
    assert ins+delete+sub==dp[len(a)][len(b)]
    return ins,delete,sub
rec_rows=[]
for arm in ARMS:
    x=ocr[arm]
    operations=np.array([edit_types(target,rec[(arm,key)]['pred']) for key,target in zip(keys,targets)])
    rec_rows.append({'arm':arm,'n_crops':200,'capped_macro_cer':x['cer_crop'],
        'uncapped_macro_cer':float(np.mean(np.array(x['ed'])/np.maximum(x['len'],1))),
        'corpus_cer':x['cer'],'word_accuracy':x['word_acc'],
        'character_insertions':int(operations[:,0].sum()),
        'character_deletions':int(operations[:,1].sum()),
        'character_substitutions':int(operations[:,2].sum()),
        'exact_crop_accuracy':float(np.mean([a.strip()==b.strip() for a,b in zip(
            [rec[(arm,k)]['pred'] for k in keys],targets)]))})
for name,(a,b) in pairs.items():
    result=TL.bootstrap_crop_diff(ocr[b]['crop_cer'],ocr[a]['crop_cer'],n=4000,seed=5000+len(name))
    comparisons[name]['ocr']={'delta_capped_cer':result['diff'],
                               'ci95':[result['lo'],result['hi']],
                               'improved':int((np.array(ocr[b]['crop_cer'])<np.array(ocr[a]['crop_cer'])).sum()),
                               'worsened':int((np.array(ocr[b]['crop_cer'])>np.array(ocr[a]['crop_cer'])).sum())}
write_json(WORK/'paired_comparison.json',comparisons)
write_csv(WORK/'recognition_metrics.csv',rec_rows)
vqa_rows=[];latency=[]
for arm in ARMS:
    times=[vqa[(arm,q)]['latency_s'] for q in ids]
    vqa_rows.append({'arm':arm,'n_questions':1000,'soft_accuracy':float(scores[arm].mean()),
                     'median_latency_s':float(np.median(times))})
    latency.append({'arm':arm,'n':len(times),'mean_s':float(np.mean(times)),
                    'median_s':float(np.median(times)),
                    'provenance':'Notebook 09 prior session' if arm in ('raw','a_best') else 'Notebook 11 current session'})
write_csv(WORK/'textvqa_metrics.csv',vqa_rows)
write_csv(WORK/'latency_metrics.csv',latency)
features=[json.loads(x) for x in (WORK/'feature_diagnostics.jsonl').read_text().splitlines()]
assert len(features)==80
write_csv(WORK/'feature_diagnostics.csv',features)

def bar(path,title,ylabel,labels,values):
    fig,ax=plt.subplots(figsize=(8,4.5));ax.bar(labels,values)
    ax.set(title=title,ylabel=ylabel);ax.grid(axis='y',alpha=.25)
    fig.tight_layout();fig.savefig(FIG/path,dpi=160);plt.close(fig)
bar('textvqa_accuracy.png','TextVQA radius 2','Soft accuracy',
    ['Raw','A','B','C','D'],[float(scores[x].mean()) for x in ('raw','a800','b800','c800','d800')])
bar('ocr_cer.png','OCR recognition radius 2','Capped macro CER',
    ['Raw','A','B','C','D'],[ocr[x]['cer_crop'] for x in ('raw','a800','b800','c800','d800')])
fig,ax=plt.subplots(figsize=(8,4.5))
names=('b_minus_a','c_minus_b','d_minus_b','c_minus_d')
delta=[comparisons[k]['delta']*100 for k in names]
err=np.array([[delta[i]-comparisons[k]['ci95'][0]*100 for i,k in enumerate(names)],
              [comparisons[k]['ci95'][1]*100-delta[i] for i,k in enumerate(names)]])
ax.errorbar(names,delta,yerr=err,fmt='o',capsize=4)
ax.axhline(0,color='gray',lw=1);ax.set(ylabel='Paired accuracy difference (pp)',title='Primary comparisons with image-cluster CI')
ax.grid(alpha=.25);fig.tight_layout();fig.savefig(FIG/'paired_ci.png',dpi=160);plt.close(fig)

for arm in 'bcd':
    rows={}
    for line in (WORK/f'branch_{arm}_training_logs.jsonl').read_text().splitlines():
        x=json.loads(line);rows[x['step']]=x
    assert len(rows)==800
    fig,ax=plt.subplots(figsize=(8,4.5))
    for metric in ('ce','kd','vf','total'):
        ax.plot(sorted(rows),[rows[i][metric] for i in sorted(rows)],lw=.8,label=metric)
    ax.set(xlabel='Optimizer update',ylabel='Loss',title=f'Branch {arm.upper()} training losses')
    ax.grid(alpha=.25);ax.legend();fig.tight_layout()
    fig.savefig(FIG/f'branch_{arm}_losses.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for metric in ('ce','weighted_kd','weighted_vf'):
        ax.plot(sorted(rows),[rows[i][metric] for i in sorted(rows)],lw=.8,label=metric)
    ax.set(xlabel='Optimizer update',ylabel='Weighted loss contribution',
           title=f'Branch {arm.upper()} weighted objectives')
    ax.grid(alpha=.25);ax.legend();fig.tight_layout()
    fig.savefig(FIG/f'branch_{arm}_weighted_losses.png',dpi=160);plt.close(fig)
cal=json.loads((WORK/'loss_calibration.json').read_text())
bar('gradient_calibration.png','Initial weighted gradient ratios','Ratio to CE gradient',
    ['KD','Attention VF','Polygon VF'],[cal['weighted_ratios'][x] for x in
     ('kd_to_ce','attention_to_ce','polygon_to_ce')])

# Contact sheet uses only actual extracted masks and original input pixels.
gallery=WORK/'mask_comparison_gallery'
columns=('clean','blur','polygon','attention_middle','attention_late','attention_middle_late')
width,height=240,200
sheet=Image.new('RGB',(width*len(columns),height*4),'white')
draw=ImageDraw.Draw(sheet)
for row in range(4):
    for column,name in enumerate(columns):
        path=gallery/f'{row:02d}_{name}.png'
        assert path.is_file(),path
        with Image.open(path) as im:
            small=ImageOps.contain(im.convert('RGB'),(width-10,height-30))
        sheet.paste(small,(column*width+5,row*height+24))
        draw.text((column*width+5,row*height+5),f'{row:02d} {name}',fill='black')
sheet.save(FIG/'actual_mask_comparison.png')

def diagram(name,title,lines):
    fig,ax=plt.subplots(figsize=(12,2.5));ax.axis('off');ax.set_title(title)
    for index,line in enumerate(lines):ax.text(.02,.72-index*.32,line,fontsize=10,transform=ax.transAxes)
    fig.tight_layout();fig.savefig(FIG/name,dpi=160);plt.close(fig)
diagram('original_vs_adaptation.png','KD-LTR original and Notebook 11 adaptation',[
    'KD-LTR: HR recognizer teacher → character attention/logits → LR recognizer student',
    'Notebook 11: clean frozen Qwen teacher → OCR token logits + Qwen attention → blurred frozen Qwen + trainable Enhancer'])
diagram('teacher_student_pipeline.png','Teacher–student training',[
    'Clean ROI → frozen vision + LLM → detached teacher logits, post-merger tokens, attention',
    'Blur ROI → frozen vision → trainable Enhancer → frozen LLM → CE + KD + masked visual focus'])
diagram('attention_extraction.png','OCR prediction-query attention extraction',[
    'Causal target rows (excluding EOS for localization) × clean ROI image-token keys',
    'Selected decoder layers → mean heads → max valid OCR queries → normalized spatial mask'])
diagram('final_inference_pipeline.png','Inference has no teacher or mask',[
    'Blurred global image + question → existing fixed ROI policy → frozen Qwen vision',
    'Raw global tokens + Enhancer ROI tokens → frozen Qwen LLM → answer'])

attn=json.loads((WORK/'attention_mask_validation.json').read_text())
init=json.loads((WORK/'initialization_audit.json').read_text())
def formatted(name):
    x=comparisons[name]
    return f"{x['delta']*100:+.2f} pp, CI95 [{x['ci95'][0]*100:+.2f}, {x['ci95'][1]*100:+.2f}] pp"
report=['# Notebook 11 — KD-LTR-inspired distillation on frozen Qwen','',
    'Four configurations share the Full Enhancer, radius-2 blur, OCR sample order, 800 updates and the verified initial state. A is historical Notebook 06 no-PSU. B adds token-level KD, C adds Qwen teacher-attention Visual Focus, and D adds TextOCR polygon Visual Focus. All Qwen parameters remain frozen.','',
    '| System | TextVQA | OCR capped CER | Median VQA latency (s) |',
    '|---|---:|---:|---:|']
for arm in ('raw','a800','b800','c800','d800'):
    row=next(x for x in vqa_rows if x['arm']==arm)
    report.append(f"| {arm} | {row['soft_accuracy']:.2%} | {ocr[arm]['cer_crop']:.4f} | {row['median_latency_s']:.2f} |")
report+=['','## Paired findings','']
for name in names:
    x=comparisons[name]
    report.append(f"- {name}: {formatted(name)}; Holm-adjusted p={x['p_holm_primary']:.4f}; improved/worsened/unchanged {x['improved']}/{x['worsened']}/{x['unchanged']}; OCR CER difference {x['ocr']['delta_capped_cer']:+.4f}.")
report+=['',f"Selected attention rule: {attn['selected_rule']}; candidate diagnostics and eager/SDPA logit checks are in `attention_mask_validation.json`. Attention–polygon overlap is a localization diagnostic, not proof of correct reasoning.",
    f"Calibration weights: {cal['weights']}; strategy `{cal['strategy']}`. Weighted gradient ratios: {cal['weighted_ratios']}. The teacher was never used as a replacement OCR label.",
    '', '## Decision and limits','']
strong=[name for name in ('b_minus_a','c_minus_b','d_minus_b') if comparisons[name]['ci95'][0]>0 and comparisons[name]['p_holm_primary']<.05]
if strong:
    report.append('The supported improvements among the locked primary comparisons are: '+', '.join(strong)+'. Independent confirmation is still needed before replacing the Notebook 06 reference.')
else:
    report.append('No new branch has established a positive TextVQA difference under the locked primary comparisons. Keep Notebook 06 as the reference pending independent confirmation.')
report+=['The same fixed ROI and previously viewed 1,000-question cohort make this a retrospective enhancer comparison. One training seed cannot measure seed variation. OCR improvement alone does not establish VQA transfer. Confidence intervals containing zero do not establish equivalence. Raw and A-best latency rows came from Notebook 09 and are not a same-session latency benchmark against B/C/D. Auxiliary teacher, masks, and losses are absent at inference; trainable parameter count matches A. The original KD-LTR recognizer, attention mechanism, sequence distillation and loss coefficients were not reproduced.','']
(WORK/'final_report.md').write_text('\n'.join(report),encoding='utf8')

archive=WORK/'notebook11_results.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
    for path in WORK.rglob('*'):
        if path.is_file() and path!=archive:z.write(path,path.relative_to(WORK))
    for name in ('11_kdltr_attention_vs_polygon_distillation.ipynb','paper_code_audit.md',
                 'attention_extraction_audit.md','source_audit.md','experiment_plan.md',
                 'distill11.py','attention11.py','calibrate11.py','train11.py','eval11.py','postprocess11.py'):
        path=PROJECT/name
        if path.is_file():z.write(path,name)
print('\n'.join(report),flush=True)
print('NB11_POSTPROCESS_COMPLETE',archive,archive.stat().st_size,flush=True)
