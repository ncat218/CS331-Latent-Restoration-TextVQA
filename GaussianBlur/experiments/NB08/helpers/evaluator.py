"""Paired recognition/TextVQA evaluation using existing project helpers."""
from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def edit_counts(reference, prediction):
    """Minimum Levenshtein alignment with deterministic tie breaking."""
    n,m=len(reference),len(prediction)
    d=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1):d[i][0]=i
    for j in range(m+1):d[0][j]=j
    for i in range(1,n+1):
        for j in range(1,m+1):
            d[i][j]=min(d[i-1][j-1]+(reference[i-1]!=prediction[j-1]),d[i-1][j]+1,d[i][j-1]+1)
    sub=delete=insert=0;i=n;j=m
    while i or j:
        if i and j and d[i][j]==d[i-1][j-1]+(reference[i-1]!=prediction[j-1]):
            sub+=reference[i-1]!=prediction[j-1];i-=1;j-=1
        elif i and d[i][j]==d[i-1][j]+1:
            delete+=1;i-=1
        else:
            insert+=1;j-=1
    return sub,delete,insert


def recognition(model, processor, samples, cfg, enhancer_a, enhancer_b, work, count):
    from src import train_llm as TL
    from src.train_llm import bootstrap_crop_diff
    out = {}
    for name, mode, enhancer in (("raw", "raw", None), ("clean", "clean", None),
                                 ("original_psu", "main", enhancer_a), ("no_psu", "main", enhancer_b)):
        path = Path(work,"results",f"recognition_{name}.json")
        if path.exists():
            score = json.loads(path.read_text(encoding="utf8"))
            assert score["keys"] == [s.key for s in samples]
        else:
            score = TL.eval_reader(model,processor,samples,cfg,"cuda:0",count,mode,enhancer,verbose=True)
            score["keys"] = [s.key for s in samples]
            detail=[]
            for sample,pred in zip(samples,score["preds"]):
                target=sample.target_text
                sub,delete,insert=edit_counts(target,pred)
                detail.append({"key":sample.key,"substitutions":sub,"deletions":delete,"insertions":insert,
                               "reference_length":len(target),"prediction_length":len(pred),
                               "number_target":bool(re.search(r"\d",target)),
                               "number_exact":re.findall(r"\d+",target)==re.findall(r"\d+",pred)})
            score["character_detail"]=detail
            length=max(sum(x["reference_length"] for x in detail),1)
            score["character_accuracy"]=max(0.0,1.0-score["cer"])
            score["substitution_rate"]=sum(x["substitutions"] for x in detail)/length
            score["deletion_rate"]=sum(x["deletions"] for x in detail)/length
            score["insertion_rate"]=sum(x["insertions"] for x in detail)/length
            number_rows=[x for x in detail if x["number_target"]]
            score["number_exact_accuracy"]=sum(x["number_exact"] for x in number_rows)/len(number_rows) if number_rows else None
            score["mean_prediction_length"]=float(np.mean([x["prediction_length"] for x in detail]))
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(score,ensure_ascii=False,default=float),encoding="utf8")
        out[name] = score
    a,b=out["original_psu"],out["no_psu"]
    comparison = bootstrap_crop_diff(a["crop_cer"],b["crop_cer"],n=4000,seed=1337)
    comparison.update(metric="capped macro CER: PSU minus No PSU",
                      improved=int(sum(x<y for x,y in zip(a["crop_cer"],b["crop_cer"]))),
                      worsened=int(sum(x>y for x,y in zip(a["crop_cer"],b["crop_cer"]))),
                      unchanged=int(sum(x==y for x,y in zip(a["crop_cer"],b["crop_cer"]))))
    return out,comparison


def textvqa(model,processor,manifest,image_paths,cfg,guard,enhancers,work):
    from src import qwen_wrap as Q, eval_runner as ER
    from src.metrics import vqa_accuracy
    visual=Q.get_visual(model)
    destination=Path(work,"results","textvqa_predictions.jsonl")
    destination.parent.mkdir(parents=True,exist_ok=True)
    done={}
    if destination.exists():
        for line in destination.read_text(encoding="utf8").splitlines():
            try:
                r=json.loads(line);done[(r["arm"],int(r["question_id"]))]=r
            except (KeyError,ValueError): pass
    entries=list(manifest.entries)
    with open(destination,"a",encoding="utf8") as f:
        for arm,enh in enhancers.items():
            for i,e in enumerate(entries):
                key=(arm,int(e.question_id))
                if key in done and done[key].get("error") is None: continue
                t0=time.monotonic()
                row={"arm":arm,"question_id":int(e.question_id),"image_id":str(e.image_id),"error":None}
                try:
                    global_image,roi=ER.config_inputs("C",e,image_paths[str(e.image_id)])
                    if enh is None:
                        result=Q.generate_answer(model,processor,global_image,e.question,cfg,roi,guard)
                    else:
                        with Q.EnhancedROIHook(visual,enh,1,cfg.vit_tap_levels) as hook:
                            result=Q.generate_answer(model,processor,global_image,e.question,cfg,roi,guard)
                        assert hook.calls==1
                    assert not result.get("vision_nonfinite") and not result.get("nonfinite_scores")
                    row.update(result)
                    row["pred"]=result["raw"].strip()
                    row["vqa_acc"]=vqa_accuracy(row["pred"],e.answers)
                except Exception as exc:
                    row["error"]=f"{type(exc).__name__}: {exc}"
                row["latency_s"]=time.monotonic()-t0
                f.write(json.dumps(row,ensure_ascii=False)+"\n");f.flush()
                done[key]=row
                if row["error"]: raise RuntimeError(f"{arm} q{e.question_id}: {row['error']}")
                if (i+1)%50==0: print("TextVQA",arm,i+1,"/",len(entries),flush=True)
    assert all((arm,int(e.question_id)) in done for arm in enhancers for e in entries)
    return {arm:{int(e.question_id):done[(arm,int(e.question_id))] for e in entries} for arm in enhancers}


def paired_vqa(a,b,entries,n_boot=4000,seed=1337):
    ids=[int(e.question_id) for e in entries]
    assert set(a)==set(b)==set(ids)
    av=np.array([a[q]["vqa_acc"] for q in ids],dtype=float)
    bv=np.array([b[q]["vqa_acc"] for q in ids],dtype=float)
    d=bv-av
    groups=defaultdict(list)
    for k,e in enumerate(entries):groups[str(e.image_id)].append(k)
    clusters=list(groups.values())
    rng=np.random.default_rng(seed)
    boots=[]
    for _ in range(n_boot):
        idx=[j for k in rng.integers(len(clusters),size=len(clusters)) for j in clusters[k]]
        boots.append(float(d[idx].mean()))
    return {"n_questions":len(ids),"n_images":len(clusters),"accuracy_a":float(av.mean()),
            "accuracy_b":float(bv.mean()),"delta_b_minus_a":float(d.mean()),
            "ci95":[float(x) for x in np.percentile(boots,[2.5,97.5])],
            "improved":int((d>1e-9).sum()),"worsened":int((d< -1e-9).sum()),
            "unchanged":int((abs(d)<=1e-9).sum()),
            "changed_answers":int(sum(a[q]["pred"]!=b[q]["pred"] for q in ids))}
