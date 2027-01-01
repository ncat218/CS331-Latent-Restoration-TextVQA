"""CPU-only paired statistics and honest Notebook 13b result report."""
from __future__ import annotations
import csv,json,statistics
from pathlib import Path
import numpy as np
from common13b import P,I,preflight,write
from src import train_llm as TL
cfg,c,ref,train,val,schedule,geometry,manifest,run_hash=preflight()
def rows(path):return [json.loads(x) for x in path.read_text().splitlines()]
v={ (z['arm'],int(z['question_id'])):z for z in rows(P/'results/textvqa_predictions.jsonl')}
r={ (z['arm'],z['crop_key']):z for z in rows(P/'results/recognition_predictions.jsonl')}
assert len(v)==3000 and len(r)==600
arms=('baseline','film','control');ids=sorted(int(e.question_id) for e in manifest.entries);assert len(ids)==1000
scores={a:np.array([v[(a,q)]['vqa_acc'] for q in ids]) for a in arms}
for q in ids:
 assert len({v[(a,q)]['input_sha256'] for a in arms})==1
 assert len({tuple(v[(a,q)]['image_tokens_each']) for a in arms})==1
rng=np.random.default_rng(1313)
pairs={'film_minus_baseline':('baseline','film'),'control_minus_baseline':('baseline','control'),'film_minus_control':('control','film')}
comp={}
for name,(a,b) in pairs.items():
 d=scores[b]-scores[a];draw=rng.integers(0,len(d),size=(4000,len(d)));boot=d[draw].mean(axis=1);ci=np.percentile(boot,[2.5,97.5]);
 null=(rng.choice([-1,1],size=(10000,len(d)))*d).mean(axis=1);p=(1+sum(abs(null)>=abs(float(d.mean()))))/10001
 comp[name]={'a':a,'b':b,'delta':float(d.mean()),'ci95':ci.tolist(),'p_unadjusted':float(p),
  'improved':int((d>0).sum()),'worsened':int((d<0).sum()),'unchanged':int((d==0).sum()),
  'changed_answers':sum(v[(a,q)]['pred']!=v[(b,q)]['pred'] for q in ids)}
ranked=sorted(comp.values(),key=lambda z:z['p_unadjusted']);running=0
for i,z in enumerate(ranked):
 running=max(running,min(1.,(len(ranked)-i)*z['p_unadjusted']));z['p_holm']=running
keys=sorted(k for a,k in r if a=='baseline');assert len(keys)==200
targets=[r[('baseline',k)]['target'] for k in keys]
ocr={a:TL.score_transcripts([r[(a,k)]['pred'] for k in keys],targets) for a in arms}
ocr_rows=[];vqa_rows=[]
for a in arms:
 x=ocr[a];ocr_rows.append({'arm':a,'n_crops':200,'capped_macro_cer':x['cer_crop'],
  'corpus_cer':x['cer'],'word_accuracy':x['word_acc']})
 times=[v[(a,q)]['latency_s'] for q in ids]
 vqa_rows.append({'arm':a,'n_questions':1000,'soft_accuracy':float(scores[a].mean()),
  'mean_latency_s':float(np.mean(times)),'median_latency_s':float(np.median(times))})
for name,(a,b) in pairs.items():
 res=TL.bootstrap_crop_diff(ocr[b]['crop_cer'],ocr[a]['crop_cer'],n=4000,seed=1313+len(name))
 comp[name]['ocr']={'delta_capped_cer':res['diff'],'ci95':[res['lo'],res['hi']]}
for filename,data in [('textvqa_metrics.csv',vqa_rows),('recognition_metrics.csv',ocr_rows)]:
 with (P/'results'/filename).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
write(P/'results/paired_comparison.json',comp)
shuffle=rows(P/'results/question_shuffle.jsonl')
assert len(shuffle)==c['question_shuffle_n']
training={a:json.loads((P/'results'/(a+'_training_complete.json')).read_text()) for a in ('film','control')}
summary={'vqa':vqa_rows,'ocr':ocr_rows,'pairs':comp,'question_shuffle':{'n':len(shuffle),'changed':sum(not z['same_answer'] for z in shuffle)},'training':training,'evaluation_retrospective':True}
write(P/'results/summary.json',summary)
lines=['# Notebook 13b - VQA-only FiLM versus matched control','','Evaluation: Gaussian blur radius 2, 1,000 locked questions, 200 TextOCR crops. The 1,000-question cohort was viewed in prior notebooks; these are retrospective results.','',
 '| Arm | TextVQA soft accuracy | OCR capped macro CER | OCR word accuracy |', '|---|---:|---:|---:|']
for i,a in enumerate(arms):lines.append(f'| {a} | {vqa_rows[i]["soft_accuracy"]:.2%} | {ocr_rows[i]["capped_macro_cer"]:.4f} | {ocr_rows[i]["word_accuracy"]:.2%} |')
lines+=['','## Paired comparisons','']
for name,z in comp.items():
 lines.append(f'- {name}: {z["delta"]*100:+.2f} percentage points, 95% paired bootstrap CI [{z["ci95"][0]*100:+.2f}, {z["ci95"][1]*100:+.2f}], Holm p={z["p_holm"]:.4f}; improved/worsened/unchanged {z["improved"]}/{z["worsened"]}/{z["unchanged"]}. OCR CER difference {z["ocr"]["delta_capped_cer"]:+.4f}.')
lines+=['','## Conditioning and resources',f'- Question shuffle changed {summary["question_shuffle"]["changed"]}/{len(shuffle)} FiLM answers while image, ROI and LLM question stayed fixed. This diagnostic alone does not prove better answers.']
for a in ('film','control'):
 z=training[a];logs=rows(P/'logs'/(a+'_train.jsonl'))
 lines.append(f'- {a}: 2,102,272 trainable parameters; evaluated fixed checkpoint step 800 (validation-CE best step {z["best_step"]}); train {z["elapsed_seconds"]/3600:.2f} h; peak allocated GPU {max(t["gpu_peak_gb"] for t in logs):.2f} GB; last-step residual ratio {logs[-1]["residual_ratio"]:.3f}, cap fraction {logs[-1]["cap_fraction"]:.3f}.')
lines+=['','## Interpretation','','Both adapters were trained on the same eight question-bearing VQA samples per update, from the same NB06 step-300 checkpoint, with the same 800 updates and only equal-size conditioning generators trainable. The primary checkpoint is fixed at step 800. FiLM-versus-control compares question conditioning with image conditioning; because the input modalities differ, it is not a pure test of semantic question alignment. A CI containing zero does not prove equivalence. Differences from the untrained historical baseline also include 800 additional updates.','',
 'Training used VQA teacher-forced CE only. OCR was evaluated afterward to measure reading retention; no OCR sample, localization label, transcript, answer text or oracle ROI enters the adapter training or inference conditioning. ROI source is frozen Qwen grounding fallback, not Vision-RL2. One seed and the previously viewed evaluation cohort limit generalization claims. Validation CE and TextVQA soft accuracy are distinct outcomes.']
(P/'notebook13b_final_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('NB13B_POSTPROCESS_COMPLETE',flush=True)
