"""Paired, image-level NB16 confirmation and image-control summaries."""
import csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_confirmation_v1')
NB16=ROOT.parent/'notebook16_enhancer_lora_ablation'
sys.path.insert(0,str(NB16))
sys.path.insert(0,str(NB16/'source'))
from src.metrics import vqa_accuracy

def rows(path):
 out={}
 for line in path.read_text().splitlines():
  z=json.loads(line);q=int(z['question_id']);assert q not in out;out[q]=z
 return out

def ci(diff,seed=1616):
 rng=np.random.default_rng(seed);n=len(diff);out=[]
 for _ in range(100):
  ix=rng.integers(0,n,size=(100,n));out.extend(diff[ix].mean(axis=1).tolist())
 return [float(x) for x in np.percentile(out,[2.5,97.5])]

def writecsv(path,data):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)

def confirmation():
 m=json.loads((ROOT/'roi_manifest.json').read_text());n=len(m['entries'])
 by={a:rows(ROOT/'predictions'/f'confirm_{a}.jsonl') for a in 'ABCDEF'}
 ids=[z['question_id'] for z in m['entries']]
 assert len(ids)==len(set(ids))==n
 for a in by:assert set(by[a])==set(ids),(a,len(by[a]),n)
 for q in ids:
  assert len({by[a][q]['image_id'] for a in by})==1
  assert len({tuple(by[a][q]['image_tokens_each']) for a in by})==1
 sc={a:np.array([by[a][q]['soft_accuracy'] for q in ids],float) for a in by}
 summ=[{'arm':a,'n':n,'soft_accuracy':float(sc[a].mean()),
  'mean_latency_s':float(np.mean([by[a][q]['latency_s'] for q in ids]))} for a in by]
 writecsv(ROOT/'metrics/confirmation_accuracy.csv',summ)
 planned=[('B-A','B','A'),('C-A','C','A'),('F-B','F','B'),('F-C','F','C'),('D-C','D','C'),('E-F','E','F')]
 diffs=[]
 for i,(name,a,b) in enumerate(planned):
  d=sc[a]-sc[b];lo,hi=ci(d,1616+i)
  diffs.append({'comparison':name,'n':n,'delta':float(d.mean()),'ci95_low':lo,'ci95_high':hi,
   'improved':int((d>0).sum()),'worsened':int((d<0).sum()),'unchanged':int((d==0).sum())})
 writecsv(ROOT/'metrics/confirmation_paired.csv',diffs)
 interaction=(sc['F']-sc['B'])-(sc['C']-sc['A'])
 report={'cohort_size':n,'historical_cohort_size':1000,'cohort_status':'absent from on-disk inference-like artifacts, not certified globally unseen',
  'accuracy':summ,'paired':diffs,'interaction':{'delta':float(interaction.mean()),'ci95':ci(interaction,1716)}}
 (ROOT/'metrics/confirmation_statistics.json').write_text(json.dumps(report,indent=2)+'\n')
 return report

def controls():
 m=json.loads((ROOT/'image_control_manifest.json').read_text());entries=m['entries'];ids=[z['question_id'] for z in entries]
 assert len(ids)==200 and len(set(ids))==200
 original={a:rows(NB16/'predictions'/f'{a}.jsonl') for a in 'ABCDEF'}
 variants={v:{a:rows(ROOT/'predictions'/f'control_{v}_{a}.jsonl') for a in 'ABCDEF'} for v in ('gray','other_image')}
 for v in variants:
  for a in 'ABCDEF':assert set(variants[v][a])==set(ids)
 summary=[];paired=[]
 for v in variants:
  stability={a:np.array([variants[v][a][q]['prediction']==original[a][q]['prediction'] for q in ids],float) for a in 'ABCDEF'}
  gtmatch={a:np.array([vqa_accuracy(variants[v][a][q]['prediction'],original[a][q]['answers']) for q in ids],float) for a in 'ABCDEF'}
  for a in 'ABCDEF':
   summary.append({'variant':v,'arm':a,'n':200,'original_answer_stability':float(stability[a].mean()),
    'original_gt_match_under_control':float(gtmatch[a].mean())})
  for measure,vals in [('stability',stability),('original_gt_match',gtmatch)]:
   d=vals['F']-vals['B'];lo,hi=ci(d,1816 if v=='gray' else 1916)
   paired.append({'variant':v,'measure':measure,'comparison':'F-B','delta':float(d.mean()),'ci95_low':lo,'ci95_high':hi})
 writecsv(ROOT/'metrics/image_control_summary.csv',summary)
 writecsv(ROOT/'metrics/image_control_paired.csv',paired)
 result={'n':200,'sampling':'40 improved, 40 worsened, 40 score-tied answer changed, 80 unchanged, selected from historical F-B predictions',
  'control_interpretation':'gray/swapped GT match is diagnostic, not accuracy on valid QA pairs','summary':summary,'paired':paired}
 (ROOT/'metrics/image_control_statistics.json').write_text(json.dumps(result,indent=2)+'\n')
 return result

def main():
 conf=confirmation();ctrl=controls()
 lines=['# NB16 supplementary validation','',
  f"Confirmation cohort: {conf['cohort_size']} unique TextVQA val images absent from on-disk inference-like artifacts; external/manual exposure cannot be certified.",'',
  '## Confirmation, blur radius 2','',
  '| Arm | Accuracy |','|---|---:|']
 for z in conf['accuracy']:lines.append(f"| {z['arm']} | {100*z['soft_accuracy']:.2f}% |")
 lines+=['','| Contrast | Delta (pp) | 95% CI (pp) |','|---|---:|---:|']
 for z in conf['paired']:lines.append(f"| {z['comparison']} | {100*z['delta']:+.2f} | [{100*z['ci95_low']:+.2f}, {100*z['ci95_high']:+.2f}] |")
 i=conf['interaction'];lines+=['',f"Interaction (F-B)-(C-A): {100*i['delta']:+.2f} pp, CI [{100*i['ci95'][0]:+.2f}, {100*i['ci95'][1]:+.2f}] pp.",'',
  '## Image-content controls','',
  '200 historical questions selected by the original F-B answer/score changes. Gray replaces both images with flat RGB 128 at the same sizes; other-image replaces both with a deterministic different question image/ROI. These are invalid question-image pairs; original-GT matching and answer stability are diagnostics, not TextVQA accuracy.','',
  '| Image control | Measure | F-B delta (pp) | 95% CI (pp) |','|---|---|---:|---:|']
 for z in ctrl['paired']:lines.append(f"| {z['variant']} | {z['measure']} | {100*z['delta']:+.2f} | [{100*z['ci95_low']:+.2f}, {100*z['ci95_high']:+.2f}] |")
 lines+=['','These controls cannot by themselves prove whether a specific changed answer came from visual reading or a learned answer prior.','']
 (ROOT/'final_report.md').write_text('\n'.join(lines))
 print('SUPPLEMENT_COMPLETE',conf['cohort_size'],ctrl['n'])
if __name__=='__main__':main()
