from pathlib import Path
import json,hashlib,random,collections
P=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_enhancer_lora_ablation')
I=P/'input'
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for c in iter(lambda:f.read(1<<20),b''):h.update(c)
 return h.hexdigest()
v=json.loads((I/'vqa_train_manifest.json').read_text())['entries']
g=json.loads((I/'training_roi_manifest.json').read_text())
e=json.loads((I/'evaluation_manifest.json').read_text())['entries']
geom={int(z['question_id']):z for z in g['geometry']}
assert len(v)==len(geom)==1200 and len(e)==1000
assert len({z['question_id'] for z in v})==1200
assert len({z['image_id'] for z in v})==1200
assert len({z['question_id'] for z in e})==1000
assert not ({z['question_id'] for z in v}&{z['question_id'] for z in e})
assert not ({z['image_id'] for z in v}&{z['image_id'] for z in e})
assert sha(I/'vqa_train_manifest.json')==g['vqa_manifest_sha256']
assert sha(I/'no_psu_best.pt')==g['reference_sha256']
for z in v:
 q=int(z['question_id']);x=geom[q]
 assert z['image_id']==x['image_id']
 assert len(z['answers'])==10 and z['target'] in z['answers']
 W,H=x['image_size_wh'];a,b,c,d=x['bbox_expanded_xyxy']
 assert 0<=a<c<=W and 0<=b<d<=H
 assert (Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')/(z['image_id']+'.jpg')).is_file()
ids=sorted(v,key=lambda z:int(z['question_id']));random.Random(1616).shuffle(ids)
dev=ids[:100];train=ids[100:]
assert not ({z['image_id'] for z in dev}&{z['image_id'] for z in train})
def j(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
j(P/'config/data_split.json',{'seed':1616,'train_question_ids':[z['question_id'] for z in train],'dev_question_ids':[z['question_id'] for z in dev],'train_image_ids':[z['image_id'] for z in train],'dev_image_ids':[z['image_id'] for z in dev],'historical_eval_question_ids':[z['question_id'] for z in e]})
j(P/'audit/data_integrity.json',{'n_train':len(train),'n_dev':len(dev),'n_historical_eval':len(e),'train_dev_image_overlap':0,'train_eval_image_overlap':0,'train_eval_question_overlap':0,'roi_entries':len(geom),'roi_full_image_fallback':sum(x['fallback']=='full_image' for x in geom.values()),'answer_count_each':10,'vqa_manifest_sha256':sha(I/'vqa_train_manifest.json'),'roi_manifest_sha256':sha(I/'training_roi_manifest.json'),'eval_manifest_sha256':sha(I/'evaluation_manifest.json'),'checkpoint_sha256':sha(I/'no_psu_best.pt')})
print('DATA_AUDIT_OK',len(train),len(dev),len(e),flush=True)
