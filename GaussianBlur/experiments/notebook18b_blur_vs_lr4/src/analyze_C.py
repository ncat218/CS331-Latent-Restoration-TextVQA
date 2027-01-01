from __future__ import annotations
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path("/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook18b_blur_vs_lr4")
def read(path):
 d=defaultdict(dict)
 for line in path.read_text().splitlines():
  r=json.loads(line);d[int(r["question_id"])][r["arm"]]=r
 return d
a=read(ROOT/"runs/eval_A/predictions.jsonl")
c=read(ROOT/"runs/eval_C/predictions.jsonl")
qids=sorted(set(a)&set(c))
assert len(qids)==1000,len(qids)
names=("A0","A1","A2","A3","C1","C2","C3","C4","D2","D4")
for q in qids:
 assert all(k in a[q] for k in names[:4]) and all(k in c[q] for k in names[4:])
 assert len({r["image_id"] for r in list(a[q].values())+list(c[q].values())})==1
arr={k:np.array([(a if k.startswith("A") else c)[q][k]["score"] for q in qids]) for k in names}
rng=np.random.default_rng(18061)
ix=rng.integers(0,len(qids),size=(10000,len(qids)))
def ci(x):
 b=x[ix].mean(1);return [float(np.quantile(b,.025)),float(np.quantile(b,.975))]
comp={}
for label,enh,raw in (("NB06_blur","A2","A0"),("NB06_lr4","A3","A1"),("B1_blur","C1","A0"),("B1_lr4","C2","A1"),("B2_blur","C3","A0"),("B2_lr4","C4","A1")):
 g=arr[enh]-arr[raw]
 comp[label]={"mean":float(g.mean()),"ci95":ci(g),"improved":int((g>0).sum()),"worsened":int((g<0).sum()),"unchanged":int((g==0).sum())}
for label,lr,blur in (("NB06","A3","A2"),("B1","C2","C1"),("B2","C4","C3")):
 gb=arr[blur]-arr["A0"];gl=arr[lr]-arr["A1"]
 comp["delta_gain_"+label]={"mean":float((gl-gb).mean()),"ci95":ci(gl-gb)}
oracle={}
for deg,raw,enh,orc in (("Blur","A0","C1","D2"),("LR4","A1","C4","D4")):
 gap=arr[orc].mean()-arr[raw].mean()
 gain=arr[enh].mean()-arr[raw].mean()
 oracle[deg]={"raw_accuracy":float(arr[raw].mean()),"clean_roi_oracle_accuracy":float(arr[orc].mean()),"enhanced_accuracy":float(arr[enh].mean()),"oracle_gap":float(gap),"gap_recovery_percent":float(100*gain/gap) if gap>0 else None}
out={"n_questions":1000,"n_images":1000,"bootstrap":"paired image cluster, 10000 draws, seed 18061","accuracy":{k:float(v.mean()) for k,v in arr.items()},"comparisons":comp,"oracle":oracle}
(ROOT/"paired_statistics_full.json").write_text(json.dumps(out,indent=2)+"\n")
with (ROOT/"cross_degradation_matrix.csv").open("w",newline="") as f:
 w=csv.writer(f);w.writerow(["training","evaluation","accuracy","gain_vs_same_degradation_raw","gain_ci95_low","gain_ci95_high"])
 for tr,deg,arm,raw,label in (("Blur","Blur","C1","A0","B1_blur"),("Blur","LR4","C2","A1","B1_lr4"),("LR4","Blur","C3","A0","B2_blur"),("LR4","LR4","C4","A1","B2_lr4")):
  x=comp[label];w.writerow([tr,deg,float(arr[arm].mean()),x["mean"],*x["ci95"]])
with (ROOT/"oracle_results.csv").open("w",newline="") as f:
 w=csv.writer(f);w.writerow(["degradation","raw_accuracy","clean_roi_oracle_accuracy","enhanced_accuracy","oracle_gap","gap_recovery_percent"])
 for deg,v in oracle.items():w.writerow([deg,*[v[k] for k in ("raw_accuracy","clean_roi_oracle_accuracy","enhanced_accuracy","oracle_gap","gap_recovery_percent")]])
with (ROOT/"textvqa_results.csv").open("w",newline="") as f:
 w=csv.writer(f);w.writerow(["arm","accuracy","n_questions","n_images"])
 for arm,v in arr.items():w.writerow([arm,float(v.mean()),1000,1000])
print(json.dumps(out,indent=2))
