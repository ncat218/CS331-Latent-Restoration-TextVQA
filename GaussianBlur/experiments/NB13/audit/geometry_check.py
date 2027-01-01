import json,csv,pathlib,math,sys
from PIL import Image,ImageDraw,ImageFont
B=pathlib.Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook13_h200')
R=pathlib.Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook07_h200/runs/run_20261128_h200_v1/work/nb07_no_psu_roi_v2')
S=pathlib.Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook12_h200/source')
sys.path.insert(0,str(S.parent)); from source.src.roi_gen import smart_resize
G={int(z['question_id']):z for z in json.load(open(R/'training_roi_manifest.json'))['geometry']}
V={int(z['question_id']):z for z in json.load(open(R/'vqa_train_manifest.json'))['entries']}
O=json.load(open('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textocr_0_1_train_json/TextOCR_0.1_train.json'))
rows=list(csv.DictReader(open(B/'audit'/'roi_train_answer_matching.csv')))
checks={'n':len(G),'qid_image_mismatch':0,'bbox_invalid':0,'expanded_invalid':0,'source_count':{},'fallback_count':0,'example_grid_sizes':[]}
for q,g in G.items():
 s=V.get(q)
 if s is None or s['image_id']!=g['image_id']:checks['qid_image_mismatch']+=1
 w,h=g['image_size_wh']
 for key,out in [('bbox_original_xyxy','bbox_invalid'),('bbox_expanded_xyxy','expanded_invalid')]:
  x1,y1,x2,y2=g[key]
  if not (0<=x1<x2<=w and 0<=y1<y2<=h):checks[out]+=1
 checks['source_count'][g['source']]=checks['source_count'].get(g['source'],0)+1
 checks['fallback_count']+=bool(g.get('fallback'))
 if len(checks['example_grid_sizes'])<5:
  a=g['bbox_expanded_xyxy']; hh,ww=smart_resize(max(1,round(a[3])-round(a[1])),max(1,round(a[2])-round(a[0])),28,256*28*28,512*28*28)
  checks['example_grid_sizes'].append([q,hh//28,ww//28,(hh//28)*(ww//28)])
(B/'audit'/'roi_geometry_validation.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(checks,indent=2))
