import json,csv,pathlib,sys,unicodedata
from PIL import Image,ImageDraw
B=pathlib.Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook13_h200');R=pathlib.Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook07_h200/runs/run_20261128_h200_v1/work/nb07_no_psu_roi_v2')
S=pathlib.Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook12_h200');sys.path.insert(0,str(S));from source.src.roi_gen import smart_resize
G={int(z['question_id']):z for z in json.load(open(R/'training_roi_manifest.json'))['geometry']};V={int(z['question_id']):z for z in json.load(open(R/'vqa_train_manifest.json'))['entries']};O=json.load(open('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textocr_0_1_train_json/TextOCR_0.1_train.json'))
rows=list(csv.DictReader(open(B/'audit'/'roi_train_answer_matching.csv')))
cat={'inside':lambda z:int(z['n_answer_inside_roi'])==1 and int(z['n_exact'])==1,'clipped':lambda z:int(z['n_answer_clipped_roi'])>0,'outside':lambda z:int(z['n_answer_outside_roi'])>0 and int(z['n_answer_inside_roi'])==0,'multiple':lambda z:int(z['n_exact'])>1,'unmatched':lambda z:int(z['n_exact'])==0}
selected={k:next((z for z in rows if pred(z) and not G[int(z['question_id'])].get('fallback')),None) for k,pred in cat.items()}
canvas=Image.new('RGB',(1800,5*370),'white');d=ImageDraw.Draw(canvas);meta=[]
for i,(label,z) in enumerate(selected.items()):
 if z is None: continue
 q=int(z['question_id']);g=G[q];s=V[q];iid=s['image_id'];p=pathlib.Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')/(iid+'.jpg')
 if not p.exists():meta.append({'category':label,'qid':q,'missing_image':str(p)});continue
 im=Image.open(p).convert('RGB');W,H=im.size;r=g['bbox_expanded_xyxy'];crop_box=tuple(round(v) for v in r);crop=im.crop(crop_box);ch,cw=smart_resize(crop.height,crop.width,28,256*28*28,512*28*28);crop=crop.resize((cw,ch),Image.Resampling.BICUBIC);mask=set()
 ann=[O['anns'][a] for a in O['imgToAnns'].get(iid,[]) if unicodedata.normalize('NFKC',O['anns'][a]['utf8_string']).casefold().strip()==unicodedata.normalize('NFKC',s['target']).casefold().strip()]
 org=im.copy();od=ImageDraw.Draw(org);od.rectangle(r,outline='blue',width=5)
 for a in ann:od.polygon(list(zip(a['points'][0::2],a['points'][1::2])),outline='red',width=4)
 cd=ImageDraw.Draw(crop)
 for a in ann:
  pp=[((a['points'][j]-crop_box[0])*cw/(crop_box[2]-crop_box[0]),(a['points'][j+1]-crop_box[1])*ch/(crop_box[3]-crop_box[1])) for j in range(0,8,2)];cd.polygon(pp,outline='red',width=3)
  x1=min(v[0] for v in pp);x2=max(v[0] for v in pp);y1=min(v[1] for v in pp);y2=max(v[1] for v in pp)
  for rr in range(ch//28):
   for cc in range(cw//28):
    if min(x2,(cc+1)*28)>max(x1,cc*28) and min(y2,(rr+1)*28)>max(y1,rr*28):mask.add((rr,cc))
 for rr,cc in mask:cd.rectangle((cc*28,rr*28,(cc+1)*28-1,(rr+1)*28-1),outline='magenta',width=2)
 for xx in range(0,cw,28):cd.line((xx,0,xx,ch),fill=(130,130,130),width=1)
 for yy in range(0,ch,28):cd.line((0,yy,cw,yy),fill=(130,130,130),width=1)
 org.thumbnail((800,320));crop.thumbnail((800,320));y=i*370;d.text((10,y+5),f'{label}: qid {q}; answer={s["target"]}; {s["question"][:80]}',fill='black');canvas.paste(org,(10,y+35));canvas.paste(crop,(900,y+35));meta.append({'category':label,'qid':q,'image_id':iid,'answer':s['target'],'roi':r,'resized_wh':[cw,ch],'token_hw':[ch//28,cw//28],'answer_token_count':len(mask),'n_exact_boxes':len(ann)})
canvas.save(B/'audit'/'polygon_token_mapping_gallery.png');(B/'audit'/'polygon_token_mapping_examples.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False));print(json.dumps(meta,indent=2,ensure_ascii=False))
