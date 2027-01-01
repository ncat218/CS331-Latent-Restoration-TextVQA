from __future__ import annotations
import hashlib,json,math,os,sys,time
from pathlib import Path
from PIL import Image
import torch
ROOT=Path("/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook18b_blur_vs_lr4")
TUAN=Path("/datastore/dungmt/textvqa/Tuan/qlrg-ocr-supervision-0c4d81a")
MODEL=Path("/datastore/dungmt/textvqa/data/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3")
NB06=Path("/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook07_h200/input_artifacts/nb06/best.pt")
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(TUAN))
from src import blur as BL,config as CFG,metrics as MT,qwen_wrap as Q,train_llm as TL
from qlrg.data import bicubic_control,verify_pillow,load_clean
verify_pillow()
def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(4<<20),b""):h.update(b)
 return h.hexdigest()
assert sha(NB06)=="57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54"
assert sha(TUAN/"qlrg/data.py")=="7948f7c5ea344f893b3f762fd033966f6b6d306bb8a77857159f1adba511e4d8"
cfg=CFG.get_config();assert cfg.blur_radius==2.0
model,processor,info=Q.load_qwen(cfg,model_id=str(MODEL),max_pixels=Q.GLOBAL_MAX_PIXELS,min_pixels=Q.MIN_PIXELS)
model.eval();assert all(not p.requires_grad for p in model.parameters())
enh,_=TL.build_trainables(cfg,"cuda:0")
state=torch.load(NB06,map_location="cpu",weights_only=False)
assert state["step"]==300 and state["arm"]=="no_psu"
enh.load_state_dict(state["modules"]["enhancer"],strict=True);enh.eval()
assert all(p.requires_grad for p in enh.parameters())
rows=[json.loads(x) for x in (ROOT/"data/matched_eval_manifest.jsonl").read_text().splitlines()]
assert len(rows)==1000 and len({x["question_id"] for x in rows})==1000
run=ROOT/"runs/eval_A";run.mkdir(parents=True,exist_ok=True)
guard={"checkpoint_sha256":sha(NB06),"eval_manifest_sha256":sha(ROOT/"data/matched_eval_manifest.jsonl"),"source_qwen_sha256":sha(ROOT/"src/qwen_wrap.py"),"source_metrics_sha256":sha(ROOT/"src/metrics.py"),"tuan_lr4_source_sha256":sha(TUAN/"qlrg/data.py"),"generation":"greedy NB06 config; global plus ROI for all four arms"}
gp=run/"run_guard.json"
if gp.exists():assert json.loads(gp.read_text())==guard
else:gp.write_text(json.dumps(guard,indent=2)+"\n")
out=run/"predictions.jsonl"
done={}
if out.exists():
 for line in out.read_text().splitlines():
  x=json.loads(line);done[(x["question_id"],x["arm"])]=x
limit=int(os.environ.get("NB18B_EVAL_LIMIT","1000"))
for i,r in enumerate(rows[:limit]):
 iid=r["image_id"];qid=r["question_id"]
 if all((qid,a) in done for a in ("A0","A1","A2","A3")):continue
 clean,orientation,digest=load_clean(r["source_clean"])
 blur=BL.blur_image(clean,2.0)
 lr4=bicubic_control(clean)
 assert clean.size==blur.size==lr4.size
 if r["roi_fallback"]=="full_image":box=(0,0,*clean.size)
 else:
  b=r["roi_bbox_expanded"]
  box=(int(math.floor(b[0])),int(math.floor(b[1])),int(math.ceil(b[2])),int(math.ceil(b[3])))
  assert 0<=box[0]<box[2]<=clean.width and 0<=box[1]<box[3]<=clean.height,(qid,box,clean.size)
 for arm,image,which in (("A0",blur,None),("A1",lr4,None),("A2",blur,enh),("A3",lr4,enh)):
  if (qid,arm) in done:continue
  roi=image.crop(box)
  t=time.monotonic()
  if which is None:
   res=Q.generate_answer(model,processor,image,r["question"],cfg,roi_image=roi,guard=info["guard"])
  else:
   with Q.EnhancedROIHook(Q.get_visual(model),which,1):
    res=Q.generate_answer(model,processor,image,r["question"],cfg,roi_image=roi,guard=info["guard"])
  pred=res["raw"].strip()
  rec={"question_id":qid,"image_id":iid,"arm":arm,"prediction":pred,"score":MT.vqa_accuracy(pred,r["answers"]),"tokens":res["image_tokens_each"],"latency_s":time.monotonic()-t,"roi_box_xyxy":box,"image_wh":clean.size,"source_clean_sha256":digest,"orientation":orientation,"nonfinite":res.get("nonfinite_scores",False)}
  assert not rec["nonfinite"],(qid,arm)
  with out.open("a") as f:f.write(json.dumps(rec,ensure_ascii=False)+"\n")
  done[(qid,arm)]=rec
 raw=done[(qid,"A0")];enhb=done[(qid,"A2")]
 rawl=done[(qid,"A1")];enhl=done[(qid,"A3")]
 assert raw["tokens"]==enhb["tokens"] and rawl["tokens"]==enhl["tokens"],qid
 if (i+1)%25==0:print("EVAL",i+1,"of",limit,"A0/A1/A2/A3",flush=True)
print("COMPLETE",len(done),"rows",flush=True)
