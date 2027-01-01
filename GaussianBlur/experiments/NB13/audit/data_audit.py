import json, csv, re, unicodedata, collections, pathlib, statistics
BASE=pathlib.Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook13_h200')
R=pathlib.Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook07_h200/runs/run_20261128_h200_v1/work/nb07_no_psu_roi_v2')
T=json.load(open('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/TextVQA_0.5.1_train.json'))['data']
O=json.load(open('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textocr_0_1_train_json/TextOCR_0.1_train.json'))
V=json.load(open(R/'vqa_train_manifest.json'))['entries']
G={int(z['question_id']):z for z in json.load(open(R/'training_roi_manifest.json'))['geometry']}
E=json.load(open(R/'evaluation_manifest.json'))['entries']
def norm(s,loose=False):
 s=unicodedata.normalize('NFKC',str(s)).casefold().strip()
 if loose: s=re.sub(r'[^\w\s]','',s)
 return ' '.join(s.split())
def box(a):
 p=a['points']; return (min(p[0::2]),min(p[1::2]),max(p[0::2]),max(p[1::2]))
def relation(b,r):
 x1,y1,x2,y2=b; X1,Y1,X2,Y2=r
 inter=max(0,min(x2,X2)-max(x1,X1))*max(0,min(y2,Y2)-max(y1,Y1))
 ar=max(0,x2-x1)*max(0,y2-y1)
 return 'outside' if inter==0 else 'inside' if inter>=ar-1e-6 else 'clipped'
def audit(samples,roi=False):
 rows=[]
 for s in samples:
  iid=s['image_id']; ans=s.get('target') or collections.Counter(norm(a) for a in s['answers']).most_common(1)[0][0]
  raw=O['imgToAnns'].get(iid,[])
  anns=[O['anns'][a] for a in raw if O['anns'][a]['utf8_string'] not in ('.','')]
  matches=[a for a in anns if norm(a['utf8_string'])==norm(ans)]
  relaxed=[a for a in anns if norm(a['utf8_string'],True)==norm(ans,True)] if not matches else []
  partial=[a for a in anns if norm(a['utf8_string']) and len(norm(a['utf8_string']))>=2 and (norm(a['utf8_string']) in norm(ans).split() or norm(ans) in norm(a['utf8_string']).split())] if not matches else []
  qid=int(s['question_id']); g=G.get(qid) if roi else None
  rel=[relation(box(a),g['bbox_expanded_xyxy']) for a in matches] if g else []
  rows.append({'question_id':qid,'image_id':iid,'answer_raw':ans,'answer_norm':norm(ans),'has_textocr':iid in O['imgs'],'n_text_boxes':len(anns),'n_exact':len(matches),'n_relaxed_only':len(relaxed),'n_partial_only':len(partial),'multiword':len(norm(ans).split())>1,'numeric':bool(re.search(r'\d',str(ans))),'punctuation':bool(re.search(r'[^\w\s]',str(ans))),'roi_available':g is not None,'roi_fallback':bool(g and g.get('fallback')),'n_answer_inside_roi':rel.count('inside'),'n_answer_clipped_roi':rel.count('clipped'),'n_answer_outside_roi':rel.count('outside'),'usable_unique_exact_inside':len(matches)==1 and rel==['inside'] and not bool(g and g.get('fallback'))})
 return rows
rows=audit(V,True); full=audit(T)
def summary(rows):
 n=len(rows); c=lambda k:sum(bool(z[k]) for z in rows)
 return {'n':n,'unique_images':len({z['image_id'] for z in rows}),'textocr_images':c('has_textocr'),'exact_any':sum(z['n_exact']>0 for z in rows),'exact_unique':sum(z['n_exact']==1 for z in rows),'exact_multiple':sum(z['n_exact']>1 for z in rows),'relaxed_only':sum(z['n_exact']==0 and z['n_relaxed_only']>0 for z in rows),'partial_only':sum(z['n_exact']==0 and z['n_partial_only']>0 for z in rows),'unmatched':sum(z['n_exact']==z['n_relaxed_only']==z['n_partial_only']==0 for z in rows),'multiword':c('multiword'),'numeric':c('numeric'),'punctuation':c('punctuation'),'roi_available':c('roi_available'),'roi_fallback':c('roi_fallback'),'exact_inside_any':sum(z['n_answer_inside_roi']>0 for z in rows),'exact_clipped_any':sum(z['n_answer_clipped_roi']>0 for z in rows),'exact_outside_any':sum(z['n_answer_outside_roi']>0 for z in rows),'usable_unique_exact_inside':c('usable_unique_exact_inside')}
out={'dataset_counts':{'textvqa_train_qa':len(T),'textvqa_train_images':len({z['image_id'] for z in T}),'textocr_train_images':len(O['imgs']),'textocr_train_anns':len(O['anns'])},'all_train':summary(full),'roi_train_1200':summary(rows),'leakage':{'roi_train_vs_eval_qid':len({z['question_id'] for z in V}&{z['question_id'] for z in E}),'roi_train_vs_eval_image':len({z['image_id'] for z in V}&{z['image_id'] for z in E}),'all_train_vs_eval_image':len({z['image_id'] for z in T}&{z['image_id'] for z in E}),'eval_manifest_results_seen':json.load(open(R/'evaluation_manifest.json'))['results_seen']}}
(BASE/'audit'/'data_feasibility_counts.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
with open(BASE/'audit'/'roi_train_answer_matching.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(json.dumps(out,indent=2))
