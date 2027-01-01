from __future__ import annotations
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path("/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook18b_blur_vs_lr4")
p=ROOT/"runs/eval_A/predictions.jsonl"
rows=[json.loads(x) for x in p.read_text().splitlines()]
by=defaultdict(dict)
for r in rows:by[int(r["question_id"])][r["arm"]]=r
complete={q:v for q,v in by.items() if all(a in v for a in ("A0","A1","A2","A3"))}
assert len(complete)==1000,("Full evaluation not complete",len(complete))
qids=sorted(complete)
assert len({complete[q]["A0"]["image_id"] for q in qids})==1000
for q in qids:
 v=complete[q]
 assert len({v[a]["image_id"] for a in v})==1
 assert v["A0"]["tokens"]==v["A2"]["tokens"]
 assert v["A1"]["tokens"]==v["A3"]["tokens"]
score={a:np.array([complete[q][a]["score"] for q in qids],dtype=float) for a in ("A0","A1","A2","A3")}
gain_b=score["A2"]-score["A0"]
gain_l=score["A3"]-score["A1"]
delta=gain_l-gain_b
rng=np.random.default_rng(1806)
indices=rng.integers(0,len(qids),size=(10000,len(qids)))
def ci(x):
 samples=x[indices].mean(1)
 return [float(np.quantile(samples,.025)),float(np.quantile(samples,.975))]
out={"n_questions":len(qids),"n_images":len(qids),"seed":1806,"n_boot":10000,
 "accuracy":{a:float(x.mean()) for a,x in score.items()},
 "gain_blur":{"mean":float(gain_b.mean()),"ci95":ci(gain_b),"improved":int((gain_b>0).sum()),"worsened":int((gain_b<0).sum()),"unchanged":int((gain_b==0).sum())},
 "gain_lr4":{"mean":float(gain_l.mean()),"ci95":ci(gain_l),"improved":int((gain_l>0).sum()),"worsened":int((gain_l<0).sum()),"unchanged":int((gain_l==0).sum())},
 "delta_gain_lr4_minus_blur":{"mean":float(delta.mean()),"ci95":ci(delta)},
 "unit":"accuracy fraction; multiply by 100 for percentage points"}
(ROOT/"paired_statistics.json").write_text(json.dumps(out,indent=2)+"\n")
with (ROOT/"textvqa_results.csv").open("w",newline="") as f:
 w=csv.writer(f);w.writerow(["arm","checkpoint","degradation","n_questions","n_images","accuracy"])
 for a,degr,ck in (("A0","Blur","none"),("A1","LR4","none"),("A2","Blur","NB06 no_psu best step300"),("A3","LR4","NB06 no_psu best step300")):
  w.writerow([a,ck,degr,1000,1000,float(score[a].mean())])
with (ROOT/"efficiency_comparison.csv").open("w",newline="") as f:
 w=csv.writer(f);w.writerow(["arm","latency_mean_s","visual_tokens_global_mean","visual_tokens_roi_mean","visual_tokens_total_mean"])
 for a in ("A0","A1","A2","A3"):
  rec=[complete[q][a] for q in qids]
  w.writerow([a,float(np.mean([r["latency_s"] for r in rec])),float(np.mean([r["tokens"][0] for r in rec])),float(np.mean([r["tokens"][1] for r in rec])),float(np.mean([sum(r["tokens"]) for r in rec]))])
print(json.dumps(out,indent=2))
