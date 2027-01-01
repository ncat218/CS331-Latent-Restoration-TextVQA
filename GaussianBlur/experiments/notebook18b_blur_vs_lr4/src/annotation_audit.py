from __future__ import annotations
import json,sys
from pathlib import Path
from collections import defaultdict
ROOT=Path("/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook18b_blur_vs_lr4")
ANN=Path("/datastore/dungmt/textvqa/data/benchmark_v1/raw/textocr_0_1_train_json/TextOCR_0.1_train.json")
blob=json.loads(ANN.read_text())
by_image=defaultdict(list)
for aid,a in blob["anns"].items():
 if a.get("utf8_string")==".":
  continue
 by_image[str(a["image_id"])].append((str(aid),str(a.get("utf8_string",""))))
summary={}
for name in ("matched_train_manifest.jsonl","matched_dev_manifest.jsonl"):
 p=ROOT/"data"/name
 rows=[]
 with p.open() as f:
  for line in f:
   r=json.loads(line)
   iid=str(r["image_id"]); j=int(r["word_index"])
   assert iid in by_image and 0<=j<len(by_image[iid]),(iid,j)
   aid,txt=by_image[iid][j]
   r["seed_annotation_id"]=aid
   r["seed_transcript"]=txt
   rows.append(r)
 tmp=p.with_suffix(".jsonl.tmp")
 with tmp.open("w") as f:
  for r in rows:f.write(json.dumps(r,ensure_ascii=False)+"\n")
 tmp.replace(p)
 summary[name]={"rows":len(rows),"annotation_ids":len(set(r["seed_annotation_id"] for r in rows)),"images":len(set(r["image_id"] for r in rows))}
(ROOT/"audit/annotation_identity_audit.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2),flush=True)
