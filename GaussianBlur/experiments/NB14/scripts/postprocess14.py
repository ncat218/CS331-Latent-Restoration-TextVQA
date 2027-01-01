"""Notebook 14 paired statistics, ROI coverage, transitions, and review gallery."""
from __future__ import annotations
import csv,html,json,math,random,statistics
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from common14 import P,I,IMAGES,preflight,write
from src import train_llm as TL
from src.data_textocr import load_textocr
cfg,c,ref,manifest,rh=preflight()
def rows(path):return [json.loads(x) for x in path.read_text().splitlines()]
def save_csv(path,data):
 assert data
 with path.open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
pred=rows(P/'results/predictions.jsonl');assert len(pred)==5000
v={(z['arm'],int(z['question_id'])):z for z in pred}
assert len(v)==5000 and all(z['run_hash']==rh for z in pred)
ids=[int(e.question_id) for e in manifest.entries];arms=c['primary_configs']
for q in ids:
 assert len({tuple(v[(a,q)]['image_tokens_each']) for a in arms})==1
 assert len({v[(a,q)]['image_id'] for a in arms})==1
scores={a:np.array([v[(a,q)]['soft_accuracy'] for q in ids],dtype=np.float64) for a in arms}
image_ids=[v[('O00',q)]['image_id'] for q in ids]
clusters={im:np.array([i for i,x in enumerate(image_ids) if x==im],dtype=int) for im in sorted(set(image_ids))}
clus=list(clusters);nclus=len(clus)
counts=np.array([len(clusters[x]) for x in clus])
rng=np.random.default_rng(c['bootstrap_seed']);draw=rng.integers(0,nclus,size=(c['bootstrap_draws'],nclus))
def summary(d):
 per=np.array([d[clusters[x]].sum() for x in clus]);boot=per[draw].sum(1)/counts[draw].sum(1)
 ci=np.quantile(boot,[.025,.975]);null=[]
 for start in range(0,10000,500):
  signs=rng.choice([-1.,1.],size=(500,nclus));null.extend((signs@per/counts.sum()).tolist())
 p=(1+sum(abs(x)>=abs(float(d.mean())) for x in null))/(len(null)+1)
 return {'delta':float(d.mean()),'ci95':ci.tolist(),'p_raw':p,'improved':int((d>0).sum()),'worsened':int((d<0).sum()),'unchanged':int((d==0).sum())},boot
contrasts={'R1_minus_O00':scores['R1']-scores['O00'],'O01_minus_O00':scores['O01']-scores['O00'],
 'O10_minus_O00':scores['O10']-scores['O00'],'O11_minus_O00':scores['O11']-scores['O00'],
 'O01_minus_R1':scores['O01']-scores['R1'],'O01_minus_O10':scores['O01']-scores['O10'],
 'interaction':scores['O11']-scores['O10']-scores['O01']+scores['O00']}
comp={};boots={}
for name,d in contrasts.items():comp[name],boots[name]=summary(d)
ranked=sorted(comp,key=lambda k:comp[k]['p_raw']);running=0
for i,k in enumerate(ranked):
 running=max(running,min(1,(len(ranked)-i)*comp[k]['p_raw']));comp[k]['p_holm']=running
write(P/'results/factorial_comparison.json',{'accuracy':{a:float(scores[a].mean()) for a in arms},'contrasts':comp,'bootstrap':'image-cluster paired 10000 draws, seed 1414','retrospective':True})
num=boots['R1_minus_O00'];den=boots['O01_minus_O00']
if comp['O01_minus_O00']['ci95'][0]>0:
 ratio=num/den
 eff={'stable_denominator':True,'point_ratio':float(comp['R1_minus_O00']['delta']/comp['O01_minus_O00']['delta']),
      'ci95':np.quantile(ratio,[.025,.975]).tolist(),'warning':'ratio of accuracy gaps, not percent recovered information'}
else:eff={'stable_denominator':False,'point_ratio':None,'ci95':None,'warning':'clean ROI headroom CI includes zero; recovery ratio not interpreted'}
write(P/'results/recovery_efficiency.json',eff)
trans=[];group=defaultdict(list)
for i,q in enumerate(ids):
 r,e,cl=(scores[a][i] for a in ('O00','R1','O01'))
 tags=[]
 if r<1 and cl>r and e>r:tags.append('raw_wrong_clean_and_enh_improve')
 if r<1 and cl>r and e<=r:tags.append('raw_wrong_clean_rescues_enh_misses')
 if r<1 and cl>r and e<r:tags.append('raw_wrong_clean_rescues_enh_worsens')
 if r>=1-1e-8 and e<r:tags.append('raw_correct_enh_regression')
 if cl<=r:tags.append('clean_roi_no_gain')
 if e>cl:tags.append('enh_better_than_clean_roi')
 if not tags:tags=['other']
 for t in tags:group[t].append(q)
 trans.append({'question_id':q,'image_id':image_ids[i],'raw_soft':r,'enh_soft':e,'clean_roi_soft':cl,
               'raw_pred':v[('O00',q)]['pred'],'enh_pred':v[('R1',q)]['pred'],'clean_roi_pred':v[('O01',q)]['pred'],
               'groups':'|'.join(tags)})
save_csv(P/'results/per_question_transitions.csv',trans)
write(P/'results/transition_groups.json',{'counts':{k:len(x) for k,x in group.items()},'question_ids':group})
features=rows(P/'results/feature_diagnostics.jsonl');assert len(features)==c['feature_subset_n']
feature_by_id={x['question_id']:x for x in features};assert len(feature_by_id)==len(features)
for z in features:
 q=z['question_id'];d=v[('R1',q)]['soft_accuracy']-v[('O00',q)]['soft_accuracy']
 z['vqa_transition']='improved' if d>0 else ('worsened' if d<0 else 'unchanged')
feature_fields=['blur_clean_cosine','enh_clean_cosine','blur_clean_rel_l2','enh_clean_rel_l2','residual_ratio','cap_fraction','delta_alignment_cosine','delta_projection_ratio','orthogonal_fraction','token_variance_blur','token_variance_enh']
stat={}
for label in ('improved','worsened','unchanged'):
 ss=[z for z in features if z['vqa_transition']==label]
 stat[label]={'n':len(ss),**{k:(float(np.mean([z[k] for z in ss])) if ss else None) for k in feature_fields}}
write(P/'results/feature_statistics.json',{'n':len(features),'by_outcome':stat,'descriptive_only':True})
# Geometry audit. TextOCR annotations describe text, not question relevance.
words,sizes=load_textocr('val',ann_path=str(I/'textocr_val.json'),return_sizes=True)
coverage=[]
for entry in manifest.entries:
 iid=entry.image_id;f=IMAGES/(iid+'.jpg')
 with Image.open(f) as im:W,H=im.size
 if iid not in sizes or sizes[iid]!=(W,H):
  status='missing_or_size_mismatch';ws=[]
 else:status='annotated';ws=words.get(iid,[])
 box=(0,0,W,H) if entry.roi_fallback=='full_image' else entry.roi_bbox_expanded
 x1,y1,x2,y2=box;roi_area=(x2-x1)*(y2-y1)
 full=partial=outside=0;retained=total=0.
 for word in ws:
  a,b,cc,d=word.xyxy;area=max(0,cc-a)*max(0,d-b)
  inter=max(0,min(cc,x2)-max(a,x1))*max(0,min(d,y2)-max(b,y1))
  total+=area;retained+=inter
  if inter<=0:outside+=1
  elif inter>=area-1e-5:full+=1
  else:partial+=1
 n=len(ws)
 coverage.append({'question_id':int(entry.question_id),'image_id':iid,'annotation_status':status,
  'n_boxes':n,'n_intersect':full+partial,'n_fully_inside':full,'n_partial':partial,'n_outside':outside,
  'box_intersection_fraction':(full+partial)/n if n else None,
  'text_area_retained_fraction':retained/total if total else None,
  'clipped_box_fraction':partial/n if n else None,'text_area_in_roi_over_roi_area':retained/roi_area if roi_area else None,
  'roi_fallback':entry.roi_fallback or ''})
save_csv(P/'results/roi_coverage.csv',coverage)
covered=[z for z in coverage if z['annotation_status']=='annotated' and z['n_boxes']>0]
write(P/'results/roi_coverage_summary.json',{'n_questions':len(coverage),'n_annotated_with_words':len(covered),
 'n_missing_or_size_mismatch':sum(z['annotation_status']!='annotated' for z in coverage),
 'n_no_words':sum(z['annotation_status']=='annotated' and z['n_boxes']==0 for z in coverage),
 'fraction_any_clipped_among_covered':sum(z['n_partial']>0 for z in covered)/len(covered) if covered else None,
 'mean_text_area_retained':float(np.mean([z['text_area_retained_fraction'] for z in covered])) if covered else None,
 'limitation':'text coverage is not answer ROI correctness'})
# General OCR is on separate crops, so no per-question OCR-VQA association.
ocr=rows(P/'results/general_ocr_predictions.jsonl');assert len(ocr)==600
om={(z['arm'],z['crop_key']):z for z in ocr};keys=sorted(k for a,k in om if a=='raw');assert len(keys)==200
refs=[om[('raw',k)]['target'] for k in keys]
ocr_metric={a:TL.score_transcripts([om[(a,k)]['pred'] for k in keys],refs) for a in ('raw','R1','clean_oracle')}
write(P/'results/general_ocr_metrics.json',{a:{k:x[k] for k in ('cer','cer_crop','word_acc','n')} for a,x in ocr_metric.items()})
write(P/'results/ocr_vqa_association.json',{'status':'not_feasible','reason':'The 200 general OCR crops and 1000 VQA questions are different cohorts; no verified answer-region text matches for same QA.'})
# Candidate failure tags only; no generated label is called human verified.
fails=[]
for z in trans:
 q=z['question_id'];tags=['F12_unknown']
 if z['enh_soft']<z['raw_soft']:tags.insert(0,'F10_candidate_enhancer_regression')
 fails.append({'question_id':q,'image_id':z['image_id'],'question':v[('O00',q)]['question'],
  'gt_answers':v[('O00',q)]['answers'],'raw_pred':z['raw_pred'],'enh_pred':z['enh_pred'],
  'clean_roi_pred':z['clean_roi_pred'],'raw_soft':z['raw_soft'],'enh_soft':z['enh_soft'],
  'clean_roi_soft':z['clean_roi_soft'],'roi_bbox':v[('O00',q)]['roi_bbox_expanded'],
  'tags':tags,'reviewer_status':'pending_human_verification','confidence':'unknown'})
write(P/'results/failure_taxonomy_candidates.json',fails)
# Fixed diagnostic gallery: up to 25 regressions and 25 clean-rescued misses, deterministic order.
gal=P/'results/failure_gallery';gal.mkdir(exist_ok=True)
chosen=(sorted(group['raw_correct_enh_regression'])[:25]+sorted(group['raw_wrong_clean_rescues_enh_misses'])[:25])
chosen=list(dict.fromkeys(chosen));htmlrows=[]
for q in chosen:
 z=next(x for x in fails if x['question_id']==q)
 with Image.open(IMAGES/(z['image_id']+'.jpg')) as im:im=im.convert('RGB')
 im.thumbnail((480,480));im.save(gal/(str(q)+'.jpg'),quality=80)
 htmlrows.append('<article><img src="'+str(q)+'.jpg"><p>QID '+str(q)+' | '+html.escape(z['question'])+'</p><p>Raw '+html.escape(z['raw_pred'])+' ('+str(z['raw_soft'])+'); enhanced '+html.escape(z['enh_pred'])+' ('+str(z['enh_soft'])+'); clean ROI '+html.escape(z['clean_roi_pred'])+' ('+str(z['clean_roi_soft'])+')</p><p>Human review: pending</p></article>')
(gal/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>NB14 diagnostic gallery</title><style>body{font:16px sans-serif;max-width:1000px;margin:auto}article{border-bottom:1px solid #aaa;padding:15px}img{max-width:480px}</style><h1>Notebook 14 candidate failure review</h1>'+''.join(htmlrows),encoding='utf8')
# Simple primary comparison figure.
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(8,4));names=list(arms);vals=[scores[a].mean()*100 for a in names]
ax.bar(names,vals,color=['#777','#2c7','#28c','#58a','#126']);ax.set_ylabel('TextVQA soft accuracy (%)');ax.set_ylim(min(vals)-1,max(vals)+1)
for i,x in enumerate(vals):ax.text(i,x+.04,f'{x:.2f}',ha='center')
fig.tight_layout();fig.savefig(P/'figures/factorial_accuracy.png',dpi=150);plt.close(fig)
# Reports: cautious hypothesis statuses and skipped phases.
status={k:'Inconclusive' for k in ['H1','H2','H3','H4','H5','H6','H7','H8','H9']}
if comp['O01_minus_O00']['ci95'][0]>0 and comp['O01_minus_O00']['delta']>=.01:status['H4']='Partially supported'
if comp['O10_minus_O00']['ci95'][0]>0 and comp['O10_minus_O00']['delta']>comp['O01_minus_O00']['delta']:status['H2']='Partially supported'
status['H3']='Not tested due to feasibility';status['H5']='Not tested due to feasibility';status['H6']='Not tested due to feasibility';status['H8']='Not tested due to feasibility'
write(P/'results/hypothesis_decision_matrix.json',{k:{'status':v,'limitations':'Oracle clean features and descriptive diagnostics do not isolate a single causal bottleneck.'} for k,v in status.items()})
lines=['# Notebook 14 final report','','All values below are retrospective diagnostics on the locked 1000-question cohort. Clean-image arms are ORACLE references, not deployable methods.','',
 '| Arm | Global | ROI | Soft accuracy |','|---|---|---|---:|']
for a,gg,rr in [('O00','blur','blur'),('R1','blur','NB06 enhanced blur'),('O01','blur','clean oracle'),('O10','clean oracle','blur'),('O11','clean oracle','clean oracle')]:
 lines.append(f'| {a} | {gg} | {rr} | {scores[a].mean():.2%} |')
lines+=['','## Primary paired comparisons','']
for name,z in comp.items():lines.append(f'- {name}: {z["delta"]*100:+.2f} pp, image-cluster CI95 [{z["ci95"][0]*100:+.2f}, {z["ci95"][1]*100:+.2f}] pp; Holm p={z["p_holm"]:.4f}; improved/worsened/unchanged {z["improved"]}/{z["worsened"]}/{z["unchanged"]}.')
lines+=['','## Recovery and failures',f'- Recovery efficiency: {eff["point_ratio"] if eff["stable_denominator"] else "not stable"}. {eff["warning"]}',
 f'- Clean ROI rescues but Enhancer misses: {len(group["raw_wrong_clean_rescues_enh_misses"])}; raw fully correct but Enhancer worsens: {len(group["raw_correct_enh_regression"])}. These groups overlap where definitions allow.',
 f'- ROI annotations available with words for {len(covered)}/1000 QA; mean annotated text area retained {float(np.mean([z["text_area_retained_fraction"] for z in covered])) if covered else float("nan"):.3f}. This does not establish answer relevance.',
 f'- General OCR capped CER raw/R1/clean: {ocr_metric["raw"]["cer_crop"]:.4f}/{ocr_metric["R1"]["cer_crop"]:.4f}/{ocr_metric["clean_oracle"]["cer_crop"]:.4f}; these 200 crops are separate from VQA QA.',
 '','## Feature-space diagnostic (200 fixed QA)','']
for label,z in stat.items():lines.append(f'- {label} (n={z["n"]}): residual ratio {z["residual_ratio"]}, clean-direction alignment {z["delta_alignment_cosine"]}, enhanced-to-clean relative L2 {z["enh_clean_rel_l2"]}. Descriptive, not causal.')
lines+=['','## Hypothesis decisions','']
for k,val in status.items():lines.append(f'- {k}: {val}. See factorial, feature and ROI artifacts; unsupported causal attribution remains open.')
lines+=['','## Skipped or conditional diagnostics','','Answer-region replacement, oracle ROI, answer-specific OCR, verified transcript oracle and residual token masking were skipped: no human-verified answer-region locations or transcripts were available. Layer-wise probing and extra interpolation were deferred to keep priority-0 inference complete. No AI labels were treated as ground truth.','',
 '## Next experiment','','Use human-verified answer-region labels on a preselected subset before testing oracle ROI or answer-relevant OCR. If factorial evidence points to a stable global or ROI gap, test that specific bottleneck with a new independent cohort and seed. This report does not propose a new architecture.']
(P/'notebook14_final_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
write(P/'results/completion.json',{'run_hash':rh,'factorial_complete':True,'feature_diagnostics_complete':True,'general_ocr_complete':True,'postprocess_complete':True,'annotation_dependent_skipped':True})
print('NB14_POSTPROCESS_COMPLETE',flush=True)
