"""Notebook 16 paired analysis after all six 1000-question arms complete."""
from pathlib import Path
import csv,json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common16 import P,jsonwrite,preflight_data
from src.metrics import vqa_accuracy,normalize_answer
ARMS='ABCDEF'
COMPS=[('B-A','B','A'),('C-A','C','A'),('F-B','F','B'),('F-C','F','C'),('D-C','D','C'),('E-F','E','F')]
def rows(path):
 x=[json.loads(s) for s in path.read_text().splitlines() if s.strip()]
 assert len(x)==1000
 y={int(z['question_id']):z for z in x}
 assert len(y)==1000
 return y
def write_csv(path,fieldnames,data):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=fieldnames,extrasaction='ignore');w.writeheader();w.writerows(data)
def boot_ci(values,seed=1616,nboot=10000):
 rng=np.random.default_rng(seed);x=np.asarray(values,float);n=len(x)
 means=np.empty(nboot)
 for i in range(nboot):means[i]=x[rng.integers(0,n,n)].mean()
 return [float(np.quantile(means,.025)),float(np.quantile(means,.975))],means
def sign_p(values,seed=1616,nboot=10000):
 rng=np.random.default_rng(seed);x=np.asarray(values,float);observed=abs(x.mean());count=0
 for _ in range(nboot):
  d=(rng.integers(0,2,len(x))*2-1)*x
  count+=abs(d.mean())>=observed-1e-12
 return float((count+1)/(nboot+1))
def holm(ps):
 order=np.argsort(ps);out=[0.]*len(ps);prior=0.
 for i,j in enumerate(order):
  prior=min(1.,max(prior,(len(ps)-i)*ps[j]));out[j]=prior
 return out
def main():
 cfg,c,ref,train,dev,entries,geom=preflight_data()
 by={a:rows(P/'predictions'/(a+'.jsonl')) for a in ARMS}
 ids=[int(e['question_id']) for e in entries]
 assert len(ids)==len(set(ids))==1000
 assert len({e['image_id'] for e in entries})==1000
 lock=json.loads((P/'config/run_lock.json').read_text())['hash']
 for a in ARMS:
  assert set(by[a])==set(ids)
  for e in entries:
   z=by[a][int(e['question_id'])]
   assert z['image_id']==e['image_id'] and z['run_hash']==lock
   assert abs(z['soft_accuracy']-vqa_accuracy(z['prediction'],e['answers']))<1e-9
 per=[]
 for e in entries:
  q=int(e['question_id']);z={'question_id':q,'image_id':e['image_id'],'question':e['question'],
    'answers_json':json.dumps(e['answers'],ensure_ascii=False),'roi_fallback':e['roi_fallback']}
  for a in ARMS:
   r=by[a][q];z['pred_'+a]=r['prediction'];z['score_'+a]=r['soft_accuracy']
  per.append(z)
 write_csv(P/'metrics/per_question_results.csv',list(per[0]),per)
 scores={a:np.asarray([by[a][q]['soft_accuracy'] for q in ids],float) for a in ARMS}
 summary=[]
 for a in ARMS:
  records=[by[a][q] for q in ids]
  summary.append({'arm':a,'soft_accuracy':float(scores[a].mean()),'exact_match':float(np.mean([z['exact_match'] for z in records])),
   'mean_latency_s':float(np.mean([z['latency_s'] for z in records])),
   'peak_gpu_gb':max(z.get('peak_gpu_gb',float('nan')) for z in records),
   'mean_global_tokens':float(np.mean([z['image_tokens_each'][0] for z in records])),
   'mean_roi_tokens':float(np.mean([z['image_tokens_each'][1] for z in records])),'n':1000})
 write_csv(P/'metrics/accuracy_summary.csv',list(summary[0]),summary)
 comps=[];ps=[]
 for i,(name,a,b) in enumerate(COMPS):
  d=scores[a]-scores[b];ci,boots=boot_ci(d,1616+i)
  changed=sum(normalize_answer(by[a][q]['prediction'])!=normalize_answer(by[b][q]['prediction']) for q in ids)
  rec={'comparison':name,'mean_diff':float(d.mean()),'ci95_low':ci[0],'ci95_high':ci[1],
    'win':int((d>0).sum()),'loss':int((d<0).sum()),'tie':int((d==0).sum()),
    'answer_change_rate':changed/1000,'p_signflip':sign_p(d,1616+i)}
  comps.append(rec);ps.append(rec['p_signflip'])
 for rec,padj in zip(comps,holm(ps)):rec['p_holm']=padj
 write_csv(P/'metrics/paired_comparisons.csv',list(comps[0]),comps)
 interaction=(scores['F']-scores['B'])-(scores['C']-scores['A'])
 ici,iboot=boot_ci(interaction,1717)
 ip=sign_p(interaction,1717)
 jsonwrite(P/'metrics/interaction_effect.json',{'definition':'(F-B)-(C-A)','mean':float(interaction.mean()),
  'ci95':ici,'p_signflip':ip,'n_questions':1000,'n_images':1000,'bootstrap_draws':10000,
  'interpretation':'Paired historical-cohort interaction; no causal claim without interval support.'})
 fig,ax=plt.subplots(figsize=(8,4));ax.bar(list(ARMS),[x['soft_accuracy']*100 for x in summary])
 ax.set_ylabel('TextVQA soft accuracy (%)');ax.set_ylim(0,100);fig.tight_layout()
 fig.savefig(P/'figures/accuracy_comparison.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,4));ax.hist(iboot*100,bins=50);ax.axvline(0,color='red',ls='--')
 ax.set_xlabel('Interaction (percentage points)');ax.set_ylabel('Bootstrap draws');fig.tight_layout()
 fig.savefig(P/'figures/interaction_analysis.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,4))
 for a in ('raw','enhanced'):
  h=json.loads((P/'checkpoints'/('lora_'+a)/'history.json').read_text())
  ax.plot([x['step'] for x in h],[x['train_ce'] for x in h],label=a+' train',alpha=.5)
  dv=[x for x in h if 'dev_ce' in x]
  ax.plot([x['step'] for x in dv],[x['dev_ce'] for x in dv],marker='o',label=a+' dev')
 ax.set_xlabel('Optimizer step');ax.set_ylabel('Answer-token CE');ax.legend();fig.tight_layout()
 fig.savefig(P/'figures/training_curves.png',dpi=180);plt.close(fig)
 lines=['# Notebook 16 ? Enhancer ? LoRA','',f'Historical cohort: 1000 unique images and questions; Gaussian blur radius 2; original NB06 adaptive image preprocessing. Precision: {c["precision"]}.','',
 '## Main results','', '| Arm | Soft accuracy | Exact match | Mean latency (s) | Global/ROI tokens |','|---|---:|---:|---:|---:|']
 for z in summary:lines.append(f'| {z["arm"]} | {100*z["soft_accuracy"]:.2f}% | {100*z["exact_match"]:.2f}% | {z["mean_latency_s"]:.2f} | {z["mean_global_tokens"]:.1f}/{z["mean_roi_tokens"]:.1f} |')
 lines+=['','## Paired differences','', '| Comparison | Difference (pp) | 95% CI (pp) | Win/Loss/Tie | Holm p |','|---|---:|---:|---:|---:|']
 for z in comps:lines.append(f'| {z["comparison"]} | {100*z["mean_diff"]:+.2f} | [{100*z["ci95_low"]:+.2f}, {100*z["ci95_high"]:+.2f}] | {z["win"]}/{z["loss"]}/{z["tie"]} | {z["p_holm"]:.4f} |')
 lines+=['',f'Interaction (F?B)?(C?A): {100*interaction.mean():+.2f} pp; CI [{100*ici[0]:+.2f}, {100*ici[1]:+.2f}] pp; paired sign-flip p={ip:.4f}.','',
 '## Limits','','This historical validation cohort was used in earlier notebooks. The image-token count varies because the user selected original NB06 preprocessing. BF16 language weights required fresh A/B evaluation; previous FP16 predictions were not reused.','',
 'Clean-image generalization and answer-prior attribution require separate controls; they are not established by the six-arm blur experiment.']
 (P/'final_report.md').write_text('\n'.join(lines)+'\n')
 print('POSTPROCESS_COMPLETE',flush=True)
if __name__=='__main__':main()
