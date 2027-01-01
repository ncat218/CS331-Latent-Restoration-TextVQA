"""Lock a local-inference-unseen TextVQA val cohort; never claim global novelty."""
import hashlib,json,re
from collections import defaultdict
from pathlib import Path
ROOT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1')
OUT=ROOT/'notebook16_confirmation_v1'
VAL=Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/TextVQA_0.5.1_val.json')
IMAGES=Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
HEX=re.compile(rb'\b[0-9a-f]{16}\b')

def main():
 val=json.loads(VAL.read_text())['data'];by_image=defaultdict(list)
 for z in val:by_image[str(z['image_id'])].append(z)
 assert len(val)==5000 and len(by_image)==3166
 ids=set(by_image);seen=set();sources=[];files_scanned=0
 for p in sorted(ROOT.rglob('*')):
  if not p.is_file() or p.suffix.lower() not in {'.json','.jsonl','.csv'}:continue
  if OUT in p.parents:continue
  rel=str(p.relative_to(ROOT)).lower()
  if not any(x in rel for x in ('/predictions/','/results/')):continue
  if any(x in rel for x in ('textocr_', 'textvqa_0.5.1_val','textvqa_0.5.1_train')):continue
  found=set();files_scanned+=1
  with p.open('rb') as f:
   for line in f:
    found.update(x.decode() for x in HEX.findall(line) if x.decode() in ids)
  if found:
   seen.update(found);sources.append({'path':str(p.relative_to(ROOT)),'n_val_images':len(found),'bytes':p.stat().st_size})
 candidates=sorted(i for i in ids-seen if (IMAGES/(i+'.jpg')).is_file())
 entries=[]
 for iid in candidates:
  qa=min(by_image[iid],key=lambda z:int(z['question_id']))
  entries.append({'question_id':int(qa['question_id']),'image_id':iid,'question':qa['question'],
   'answers':qa['answers'],'image_width':qa['image_width'],'image_height':qa['image_height']})
 assert 0<len(entries)<=1000 and len(entries)==len({z['image_id'] for z in entries})==len({z['question_id'] for z in entries})
 assert all(len(z['answers'])==10 for z in entries)
 manifest={'selection_rule':'all available val image IDs absent from on-disk inference-like /predictions/ and /results/ files; lowest question_id per image; sorted by image_id',
  'exposure_scope':'local inference-like artifacts only; historical metadata enumeration and external Kaggle/manual exposure cannot be ruled out',
  'val_source':str(VAL),'val_source_sha256':hashlib.sha256(VAL.read_bytes()).hexdigest(),'entries':entries}
 out=OUT/'cohort_manifest.json';out.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
 audit={'val_questions':len(val),'val_images':len(ids),'inference_like_files_scanned':files_scanned,
  'val_images_referenced_in_inference_like_artifacts':len(seen),'remaining_val_images_with_files':len(candidates),
  'cohort_size':len(entries),'target_1000_feasible':len(candidates)>=1000,
  'cohort_manifest_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'sources':sources,
  'certified_globally_unseen':False,'reason':'Prior Kaggle/manual exposure is unobservable; some images were enumerated in earlier metadata files.'}
 (OUT/'audit/exposure_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 print({k:audit[k] for k in ('inference_like_files_scanned','val_images_referenced_in_inference_like_artifacts','remaining_val_images_with_files','cohort_size','target_1000_feasible')})
if __name__=='__main__':main()
