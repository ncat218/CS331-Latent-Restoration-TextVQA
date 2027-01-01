"""Notebook 15 paired comparisons, crop coverage, galleries, and final report."""
from __future__ import annotations
import csv,html,json,math,re,statistics
from collections import defaultdict
import numpy as np
from PIL import Image,ImageDraw
from common15 import P,I,IMAGES,preflight,render,write
from src.data_textocr import load_textocr
cfg,c,ref,manifest,run_hash=preflight()
assert (P/'audit/inference_complete.json').is_file()
ARMS=json.loads((P/'audit/inference_complete.json').read_text())['arms']
def savecsv(path,rows):
 assert rows
 with path.open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
pred={}
for arm in ARMS:
 rows=[json.loads(x) for x in (P/'predictions'/(arm+'.jsonl')).read_text().splitlines()]
 assert len(rows)==1000 and all(z['run_hash']==run_hash and z['arm']==arm for z in rows)
 pred[arm]={int(z['question_id']):z for z in rows};assert len(pred[arm])==1000
ids=[int(e.question_id) for e in manifest.entries];assert len(ids)==1000
for q in ids:
 assert len({pred[a][q]['image_id'] for a in ARMS})==1
 assert len({pred[a][q]['question'] for a in ARMS})==1
 assert len({json.dumps(pred[a][q]['answers']) for a in ARMS})==1
scores={a:np.array([pred[a][q]['soft_accuracy'] for q in ids],dtype=float) for a in ARMS}
images=[pred['B1'][q]['image_id'] for q in ids]
clusters={im:np.array([i for i,x in enumerate(images) if x==im]) for im in sorted(set(images))}
keys=list(clusters);lens=np.array([len(clusters[k]) for k in keys]);rng=np.random.default_rng(c['bootstrap_seed'])
draw=rng.integers(0,len(keys),size=(c['bootstrap_draws'],len(keys)))
def contrast(a,b):
 d=scores[b]-scores[a];sums=np.array([d[clusters[k]].sum() for k in keys]);boot=sums[draw].sum(1)/lens[draw].sum(1)
 ci=np.percentile(boot,[2.5,97.5]);null=[]
 for st in range(0,10000,500):null.extend(((rng.choice([-1.,1.],size=(500,len(keys)))@sums)/lens.sum()).tolist())
 p=(1+sum(abs(x)>=abs(float(d.mean())) for x in null))/(len(null)+1)
 fulla=scores[a]>=1-1e-8;fullb=scores[b]>=1-1e-8
 return {'a':a,'b':b,'delta':float(d.mean()),'ci95':ci.tolist(),'p_raw':p,
  'wins':int((d>1e-9).sum()),'losses':int((d< -1e-9).sum()),'ties':int((abs(d)<=1e-9).sum()),
  'both_full_correct':int((fulla&fullb).sum()),'both_not_full_correct':int((~fulla&~fullb).sum()),
  'a_only_full_correct':int((fulla&~fullb).sum()),'b_only_full_correct':int((~fulla&fullb).sum()),
  'changed_answers':sum(pred[a][q]['pred']!=pred[b][q]['pred'] for q in ids),
  'changed_scores':int((abs(d)>1e-9).sum())},[ids[i] for i,x in enumerate(d) if x>1e-9],[ids[i] for i,x in enumerate(d) if x< -1e-9]
pairs={'B12_minus_B11':('B11','B12'),'B6_minus_B11':('B11','B6'),'B6_minus_B12':('B12','B6'),
 'B14_minus_B12':('B12','B14'),'B14_minus_B3':('B3','B14'),
 'C35_roi_minus_C20_roi':('B12','C35_ROI'),'C50_roi_minus_C20_roi':('B12','C50_ROI'),
 'C35_fusion_minus_C20_fusion':('B6','C35_FUSION'),'C50_fusion_minus_C20_fusion':('B6','C50_FUSION')}
assert list(pairs)==c['primary_comparisons']
comparison={};changed={}
for name,(a,b) in pairs.items():
 z,w,l=contrast(a,b);comparison[name]=z;changed[name]={'improved_qids':w,'worsened_qids':l}
rank=sorted(comparison,key=lambda k:comparison[k]['p_raw']);running=0
for i,k in enumerate(rank):
 running=max(running,min(1,(len(rank)-i)*comparison[k]['p_raw']));comparison[k]['p_holm']=running
acc=[{'arm':a,'accuracy':float(scores[a].mean()),'n':1000,'mean_latency_s':float(np.mean([pred[a][q]['latency_s'] for q in ids])),
      'actual_tokens':'+'.join(map(str,pred[a][ids[0]]['image_tokens_each']))} for a in ARMS]
savecsv(P/'metrics/accuracy_summary.csv',acc)
savecsv(P/'metrics/paired_comparisons.csv',[{'comparison':k,**z} for k,z in comparison.items()])
write(P/'metrics/bootstrap_ci.json',{'n_boot':c['bootstrap_draws'],'seed':c['bootstrap_seed'],'cluster':'image_id','comparisons':comparison})
write(P/'metrics/paired_question_ids.json',changed)
perq=[]
for q in ids:
 row={'question_id':q,'image_id':pred['B1'][q]['image_id'],'question':pred['B1'][q]['question'],'roi_fallback':pred['B1'][q]['roi_fallback'] or ''}
 for a in ARMS:row[a+'_score']=pred[a][q]['soft_accuracy'];row[a+'_pred']=pred[a][q]['pred']
 perq.append(row)
savecsv(P/'metrics/per_question_results.csv',perq)
# Annotation-relative geometry. Missing annotations remain missing, not assumed zero text.
words,sizes=load_textocr('val',ann_path=str(I/'textocr_val.json'),return_sizes=True)
geo=[]
for e in manifest.entries:
 clean,blur,crops=render(e);W,H=clean.size
 for ratio in (.20,.35,.50):
  box=crops[ratio]['bbox'];x1,y1,x2,y2=box
  eligible=e.image_id in sizes and sizes[e.image_id]==(W,H)
  ws=words.get(e.image_id,[]) if eligible else []
  full=part=outside=0;total=inside=0.
  for word in ws:
   a,b,cc,d=word.xyxy;area=max(0,cc-a)*max(0,d-b)
   inter=max(0,min(cc,x2)-max(a,x1))*max(0,min(d,y2)-max(b,y1))
   total+=area;inside+=inter
   if inter<=0:outside+=1
   elif inter>=area-1e-5:full+=1
   else:part+=1
  crop=crops[ratio]['blur'];scale=min(504/crop.width,448/crop.height)
  geo.append({'question_id':int(e.question_id),'image_id':e.image_id,'fallback':bool(e.roi_fallback),
   'padding':ratio,'annotation_available':eligible,'n_words':len(ws),'n_fully_inside':full,'n_partially_inside':part,
   'n_outside':outside,'text_area_retained':inside/total if total else None,
   'clipped_box_fraction':part/len(ws) if ws else None,'crop_width':crop.width,'crop_height':crop.height,
   'resize_scale_to_288':scale,'crop_area_fraction':((x2-x1)*(y2-y1))/(W*H)})
savecsv(P/'metrics/crop_geometry_statistics.csv',geo)
coverage={}
for ratio in (.20,.35,.50):
 subset=[z for z in geo if z['padding']==ratio and z['annotation_available'] and z['n_words']]
 coverage[str(ratio)]={'n_annotated':len(subset),'mean_text_area_retained':float(np.mean([z['text_area_retained'] for z in subset])),
  'fraction_any_clipped':float(np.mean([z['n_partially_inside']>0 for z in subset])),
  'mean_resize_scale':float(np.mean([z['resize_scale_to_288'] for z in subset]))}
write(P/'metrics/coverage_summary.json',coverage)
# Fallback and real ROI are separate descriptive cohorts.
subgroups={}
for label,qs in [('real_roi',[q for q in ids if not pred['B1'][q]['roi_fallback']]),
                  ('full_image_fallback',[q for q in ids if pred['B1'][q]['roi_fallback']])]:
 subgroups[label]={'n':len(qs),'accuracy':{a:float(np.mean([pred[a][q]['soft_accuracy'] for q in qs])) for a in ARMS}}
assert subgroups['full_image_fallback']['n']==20
write(P/'metrics/fallback_subgroups.json',subgroups)
# Question type: predeclared keyword heuristic only, overlapping labels; not ground truth.
def qtypes(question):
 s=question.lower();tags=[]
 if re.search(r'number|digit|how many|price|year|date|time|score|age',s):tags.append('number_candidate')
 if re.search(r'what (does|is|are).*say|read|spell|written|text|word|letter',s):tags.append('text_reading_candidate')
 if re.search(r'brand|name|company|person|city|country|street',s):tags.append('proper_name_candidate')
 if re.search(r'what (object|item|kind|type)|which object|identify',s):tags.append('object_candidate')
 if re.search(r'left|right|above|below|next to|behind|in front|where',s):tags.append('spatial_candidate')
 if re.search(r'why|which|related|about|context|advertis|sign',s):tags.append('context_candidate')
 return tags or ['unclassified']
types=defaultdict(list)
for q in ids:
 for tag in qtypes(pred['B1'][q]['question']):types[tag].append(q)
write(P/'metrics/question_type_heuristics.json',{'method':'keyword heuristic, overlapping, not ground truth','groups':{k:{'n':len(qs),'accuracy':{a:float(np.mean([pred[a][q]['soft_accuracy'] for q in qs])) for a in ARMS}} for k,qs in types.items()}})
# Deterministic gallery using both gains and regressions, with original bbox overlay.
select=[]
def pick(label,a,b,n=10):
 vals=sorted((pred[b][q]['soft_accuracy']-pred[a][q]['soft_accuracy'],q) for q in ids)
 order=reversed(vals) if label.endswith('gain') else iter(vals)
 got=[]
 for delta,q in order:
  if (delta>0 if label.endswith('gain') else delta<0) and q not in select:got.append((label,q));select.append(q)
  if len(got)>=n:break
 return got
examples=[]
examples+=pick('enhancer_gain','B6','B7')
examples+=pick('clean_roi_gain','B7','B8')
examples+=pick('crop35_gain','B6','C35_FUSION')
examples+=pick('crop50_loss','B6','C50_FUSION')
examples+=pick('crop35_loss','B6','C35_FUSION')
byid={int(e.question_id):e for e in manifest.entries};cards=[]
for label,q in examples:
 e=byid[q];clean,blur,crops=render(e)
 global_im=blur.copy();dr=ImageDraw.Draw(global_im)
 if e.roi_bbox_original:dr.rectangle(tuple(e.roi_bbox_original),outline=(255,0,0),width=4)
 images=[('global',global_im)]+[(f'crop{int(r*100)}',crops[r]['blur']) for r in (.20,.35,.50)]
 cells=[]
 for title,img in images:
  thumb=img.copy();thumb.thumbnail((360,280));name=f'{q}_{title}.jpg';thumb.save(P/'gallery'/name,quality=82)
  cells.append('<figure><img src="'+name+'"><figcaption>'+title+'</figcaption></figure>')
 details='; '.join(f'{a}: {pred[a][q]["pred"]} ({pred[a][q]["soft_accuracy"]:.2f})' for a in ('B6','B7','B8','C35_FUSION','C50_FUSION'))
 cards.append('<article><h3>'+html.escape(label)+' ? '+str(q)+'</h3><p>'+html.escape(e.question)+'</p><div class="images">'+''.join(cells)+'</div><p>'+html.escape(details)+'</p></article>')
(P/'gallery/roi_padding_comparison.html').write_text('<!doctype html><meta charset="utf-8"><title>NB15 crop gallery</title><style>body{font:16px sans-serif;max-width:1500px;margin:auto}article{border-bottom:1px solid #aaa;padding:12px}.images{display:flex;flex-wrap:wrap}figure{margin:6px}img{max-width:360px;max-height:280px}</style><h1>ROI padding and outcomes</h1><p>Selected by deterministic score contrasts; illustrative, not human verified.</p>'+''.join(cards),encoding='utf8')
(P/'gallery/error_analysis.html').write_text((P/'gallery/roi_padding_comparison.html').read_text(),encoding='utf8')
# Three figures, all observed values.
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
def bar(names,file,title):
 vals=[scores[a].mean()*100 for a in names];fig,ax=plt.subplots(figsize=(max(7,len(names)*1.2),4))
 ax.bar(names,vals);ax.set_ylabel('TextVQA soft accuracy (%)');ax.set_title(title);ax.set_ylim(min(vals)-2,max(vals)+2)
 for i,v in enumerate(vals):ax.text(i,v+.08,f'{v:.2f}',ha='center',fontsize=8)
 fig.tight_layout();fig.savefig(P/'figures'/file,dpi=160);plt.close(fig)
bar(['B11','B12','B6','B14','B7'],'global_roi_comparison.png','Matched 288-token branches and fusion')
bar(['B1','B3','B11','B12','B4','B14'],'token_budget_comparison.png','One-image token budget')
bar(['B12','C35_ROI','C50_ROI','B6','C35_FUSION','C50_FUSION'],'crop_geometry_comparison.png','Crop padding at 288 tokens per image')
# Final report avoids interpreting OCR text geometry as answer-relevant correctness.
A={a:float(scores[a].mean()) for a in ARMS}
lines=['# Notebook 15 ? ROI contribution and crop geometry','',
 'Historical 1,000-question radius-2 cohort. Frozen Qwen and frozen NB06 Enhancer. Fixed letterbox geometry gives exact 576 or 288 merged image tokens; this preprocessing differs from Notebook 01 and 14. Clean arms are oracle diagnostics.','',
 '| Arm | Soft accuracy | Image tokens |','|---|---:|---|']
for z in acc:lines.append(f'| {z["arm"]} | {z["accuracy"]:.2%} | {z["actual_tokens"]} |')
lines+=['','## Nine locked paired comparisons','']
for name,z in comparison.items():lines.append(f'- {name}: {100*z["delta"]:+.2f} pp, image-cluster CI95 [{100*z["ci95"][0]:+.2f}, {100*z["ci95"][1]:+.2f}], Holm p={z["p_holm"]:.4f}; win/loss/tie {z["wins"]}/{z["losses"]}/{z["ties"]}.')
lines+=['','## Direct answers','',
 f'1. Same-budget global blur 288 B11 {A["B11"]:.2%}, ROI blur 288 B12 {A["B12"]:.2%}; judge difference with B12_minus_B11 CI above.',
 f'2. ROI-only blur reaches {A["B12"]:.2%} at 288 and {A["B3"]:.2%} at 576 tokens; clean ROI-only oracle {A["B5"]:.2%}.',
 f'3. Blur fusion B6 {A["B6"]:.2%}; compare to both same-budget branches using the two fusion contrasts above. Adding ROI changes the inherited prompt by adding the ROI hint, so the image contribution is not isolated perfectly.',
 f'4. ROI-only enhanced B14 {A["B14"]:.2%} vs ROI-only blur B12 {A["B12"]:.2%}; B4 at 576 reaches {A["B4"]:.2%}.',
 f'5. Fusion enhanced B7 {A["B7"]:.2%} vs fusion raw B6 {A["B6"]:.2%}. Compare this descriptive gain with the ROI-only locked contrast; interaction is exploratory.',
 f'6. Crop 20/35/50 ROI-only: {A["B12"]:.2%}/{A["C35_ROI"]:.2%}/{A["C50_ROI"]:.2%}; fusion: {A["B6"]:.2%}/{A["C35_FUSION"]:.2%}/{A["C50_FUSION"]:.2%}. Use paired CIs, not rank alone.',
 f'7. TextOCR annotation-relative area retained at 20/35/50: {coverage["0.2"]["mean_text_area_retained"]:.3f}/{coverage["0.35"]["mean_text_area_retained"]:.3f}/{coverage["0.5"]["mean_text_area_retained"]:.3f}. This measures text coverage, not correct answer evidence; larger crop also changes text scale after resizing.',
 '8?9. Keyword question groups are in `metrics/question_type_heuristics.json`. They are overlapping heuristic candidates, not verified question types; full paired question IDs are in `metrics/paired_question_ids.json`.',
 f'10. Matched-fusion remaining clean-ROI gap B8?B7: {(A["B8"]-A["B7"])*100:+.2f} pp (descriptive oracle gap).',
 '11?12. Direction for Notebook 16 should follow the locked paired CIs and a new independent cohort. This historical diagnostic cannot alone justify a new architecture.','',
 '## Quality and limits','',
 f'All 18 arms have 1,000 predictions; 980 real ROIs and 20 full-image fallbacks were retained. Fallback subgroup results are separate in `metrics/fallback_subgroups.json`. Qwen weights were sampled unchanged; trainable parameters were zero. No answer, OCR transcript or annotation entered inference. The inherited single-image and fusion prompts differ by a fixed ROI hint. Gray letterbox may affect accuracy and is not the old pipeline. No human-verified answer-region labels exist; character clipping statistics are annotation-relative only. Repeated historical evaluation and one checkpoint limit generalization.']
(P/'final_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
write(P/'metrics/completion.json',{'run_hash':run_hash,'n_arms':len(ARMS),'n_questions':1000,'paired_complete':True,'gallery_complete':True,'historical_cohort':True})
print('NB15_POSTPROCESS_COMPLETE',flush=True)
