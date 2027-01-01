from __future__ import annotations
import hashlib,json,os,sys
from collections import Counter
from pathlib import Path
import PIL

ROOT=Path("/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook18b_blur_vs_lr4")
BASE=Path("/datastore/dungmt/textvqa/data/benchmark_v1/raw")
TUAN=Path("/datastore/dungmt/textvqa/Tuan/qlrg-ocr-supervision-0c4d81a")
NB06=Path("/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook07_h200/input_artifacts/nb06/best.pt")
sys.path.insert(0,str(ROOT))
from src import config as CFG,train_data as TD
def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(4<<20),b""):h.update(b)
 return h.hexdigest()
def out(path,data):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")
def jsonl(path,rows):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open("w") as f:
  for x in rows:f.write(json.dumps(x,ensure_ascii=False)+"\n")
def source_path(iid,split="train"):
 return BASE/"textvqa_clean"/"TextVQA"/(split+"_images")/(iid+".jpg")
train=json.loads((ROOT/"data/train_manifest.json").read_text())
hold=json.loads((ROOT/"data/holdout_manifest.json").read_text())
ev=json.loads((ROOT/"data/evaluation_manifest.json").read_text())
pool=[(str(i),int(j)) for i,j in train["pool"]]
hold_entries=[(str(i),int(j)) for i,j in hold["entries"]]
eval_rows=ev["entries"]
train_ids=set(i for i,j in pool)
hold_ids=set(i for i,j in hold_entries)
eval_ids=set(str(x["image_id"]) for x in eval_rows)
assert not(train_ids & hold_ids or train_ids & eval_ids or hold_ids & eval_ids)
assert len({int(x["question_id"]) for x in eval_rows})==len(eval_rows)
missing_train=sorted(i for i in train_ids if not source_path(i).is_file())
missing_hold=sorted(i for i in hold_ids if not source_path(i).is_file())
missing_eval=sorted(i for i in eval_ids if not source_path(i,"val").is_file())
if missing_eval:
 missing_eval=sorted(i for i in eval_ids if not source_path(i,"train").is_file() and not source_path(i,"val").is_file())
tuan_source=TUAN/"qlrg/data.py"
src=tuan_source.read_text()
assert "rgb-raw-orientation-pillow11.3.0-bicubic-floor-div4-up-original-v1" in src
assert "width // 4" in src and "height // 4" in src and "Image.Resampling.BICUBIC" in src
assert PIL.__version__=="11.3.0",PIL.__version__
assert sha(NB06)=="57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54"
cfg=CFG.get_config()
assert cfg.seed==1337 and cfg.blur_radius==2.0 and cfg.llm_reader.grad_accum==8
assert cfg.llm_reader.eval_every==100 and cfg.llm_reader.ckpt_every==50
entries=pool
ds=TD.TrainCropDataset(entries,{}, {},cfg,None,train["area_params"],"stream",False,False,False)
seq=[]
for n in range(6400):
 (iid,j),variant=ds._entry(n,0)
 seq.append({"exposure":n,"optimizer_step":n//8+1,"image_id":iid,"word_index":j,"variant":variant,"source_clean":str(source_path(iid))})
eval_manifest=[]
for x in eval_rows:
 iid=str(x["image_id"])
 p=source_path(iid,"val")
 if not p.is_file():p=source_path(iid,"train")
 eval_manifest.append({"question_id":int(x["question_id"]),"image_id":iid,"question":x["question"],"answers":x["answers"],"source_clean":str(p),"roi_bbox_original":x.get("roi_bbox_original"),"roi_bbox_expanded":x.get("roi_bbox_expanded"),"roi_source":x.get("roi_source"),"roi_fallback":x.get("roi_fallback")})
dev_manifest=[{"image_id":iid,"word_index":j,"source_clean":str(source_path(iid))} for iid,j in hold_entries]
jsonl(ROOT/"data/matched_train_manifest.jsonl",seq)
jsonl(ROOT/"data/matched_dev_manifest.jsonl",dev_manifest)
jsonl(ROOT/"data/matched_eval_manifest.jsonl",eval_manifest)
excluded=[{"image_id":i,"reason":"missing_clean_image","split":"train"} for i in missing_train]+[{"image_id":i,"reason":"missing_clean_image","split":"dev"} for i in missing_hold]+[{"image_id":i,"reason":"missing_clean_image","split":"eval"} for i in missing_eval]
jsonl(ROOT/"data/excluded_samples.jsonl",excluded)
stats={"train_pool_positions":len(pool),"train_unique_images":len(train_ids),"planned_exposures":len(seq),"exposure_unique_images":len(set(x["image_id"] for x in seq)),"exposure_unique_seed_positions":len(set((x["image_id"],x["word_index"]) for x in seq)),"dev_crops":len(dev_manifest),"dev_images":len(hold_ids),"eval_questions":len(eval_manifest),"eval_images":len(eval_ids),"missing_train_images":len(missing_train),"missing_dev_images":len(missing_hold),"missing_eval_images":len(missing_eval),"train_dev_overlap":len(train_ids&hold_ids),"train_eval_overlap":len(train_ids&eval_ids),"dev_eval_overlap":len(hold_ids&eval_ids),"pillow_version":PIL.__version__,"tuan_source_sha256":sha(tuan_source),"nb06_checkpoint_sha256":sha(NB06),"nb06_train_manifest_sha256":sha(ROOT/"data/train_manifest.json"),"nb06_eval_manifest_sha256":sha(ROOT/"data/evaluation_manifest.json")}
out(ROOT/"data/dataset_matching_audit.json",stats)
out(ROOT/"audit/lr4_generation_protocol.json",{"source":str(tuan_source),"source_sha256":sha(tuan_source),"protocol":"rgb-raw-orientation-pillow11.3.0-bicubic-floor-div4-up-original-v1","pillow":PIL.__version__,"resize_1":"RGB clean to (max(1,W//4),max(1,H//4)) BICUBIC","resize_2":"upscale to original W,H BICUBIC","noise":False,"extra_blur":False,"compression":False,"storage":"generated on the fly from clean source"})
out(ROOT/"audit/blur_training_protocol.json",{"source":"NB06 no-PSU train source and manifests","blur_radius":cfg.blur_radius,"blur_order":"whole clean image before ROI crop","optimizer_updates":800,"effective_batch":8,"sample_exposures":6400,"seed":cfg.seed,"learning_rate":cfg.llm_reader.lr,"weight_decay":cfg.llm_reader.weight_decay,"warmup_steps":cfg.llm_reader.warmup_steps,"grad_clip":cfg.llm_reader.grad_clip,"eval_every":cfg.llm_reader.eval_every,"checkpoint_every":cfg.llm_reader.ckpt_every,"checkpoint_selection":hold["selection_metric"],"checkpoint_step":300,"checkpoint_sha256":sha(NB06),"pool_positions":len(pool),"pool_images":len(train_ids),"dev_crops":len(hold_entries),"qa_training":0})
out(ROOT/"audit/dataset_overlap_report.json",{"train_dev":0,"train_eval":0,"dev_eval":0,"matched_source_images":True,"matched_sample_keys":True,"matched_labels":"same OCR annotations by construction; annotation IDs to be verified from TextOCR JSON"})
(ROOT/"audit/lr4_dataset_audit.md").write_text("# LR4 dataset audit\n\nTuan's qlrg/data.py generates LR4 on the fly from the clean TextVQA JPG. It does not store a separate LR4 image dataset. The matched experiment uses the same source JPGs and the exact bicubic_control function.\n\n"+json.dumps(stats,indent=2)+"\n")
print(json.dumps(stats,indent=2),flush=True)
if excluded:raise RuntimeError("Missing clean images; review exclusions before GPU")
