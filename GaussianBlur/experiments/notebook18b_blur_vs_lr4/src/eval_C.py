from __future__ import annotations
import hashlib,json,math,sys,time
from pathlib import Path
from PIL import Image
import torch
ROOT=Path("/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook18b_blur_vs_lr4")
TUAN=Path("/datastore/dungmt/textvqa/Tuan/qlrg-ocr-supervision-0c4d81a")
MODEL=Path("/datastore/dungmt/textvqa/data/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3")
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(TUAN))
from src import blur as BL,config as CFG,metrics as MT,qwen_wrap as Q,train_llm as TL
from qlrg.data import bicubic_control,verify_pillow,load_clean
verify_pillow()
def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(4<<20),b""):h.update(b)
 return h.hexdigest()
cfg=CFG.get_config()
ckpts={}
for arm in ("B1_blur","B2_lr4"):
 run=ROOT/"runs"/(arm+"_v3")
 status=json.loads((run/"training_status.json").read_text())
 assert status["complete"] and status["step"]==800,(arm,status)
 p=run/"checkpoints/no_psu/best.pt"
 assert p.is_file()
 ckpts[arm]=p
model,processor,info=Q.load_qwen(cfg,model_id=str(MODEL),max_pixels=Q.GLOBAL_MAX_PIXELS,min_pixels=Q.MIN_PIXELS)
model.eval();assert all(not p.requires_grad for p in model.parameters())
enhancers={}
for arm,p in ckpts.items():
 e,_=TL.build_trainables(cfg,"cuda:0")
 state=torch.load(p,map_location="cpu",weights_only=False)
 assert state["arm"]=="no_psu" and 1<=state["step"]<=800
 e.load_state_dict(state["modules"]["enhancer"],strict=True);e.eval()
 enhancers[arm]=e
 print("CKPT",arm,state["step"],sha(p),flush=True)
rows=[json.loads(x) for x in (ROOT/"data/matched_eval_manifest.jsonl").read_text().splitlines()]
assert len(rows)==1000
run=ROOT/"runs/eval_C";run.mkdir(parents=True,exist_ok=True)
guard={"eval_manifest_sha256":sha(ROOT/"data/matched_eval_manifest.jsonl"),"source_qwen_sha256":sha(ROOT/"src/qwen_wrap.py"),"source_metrics_sha256":sha(ROOT/"src/metrics.py"),"tuan_lr4_source_sha256":sha(TUAN/"qlrg/data.py"),"ckpt_sha256":{a:sha(p) for a,p in ckpts.items()}}
gp=run/"run_guard.json"
if gp.exists():assert json.loads(gp.read_text())==guard
else:gp.write_text(json.dumps(guard,indent=2)+"\n")
out=run/"predictions.jsonl"
done={}
if out.exists():
 for line in out.read_text().splitlines():
  x=json.loads(line);done[(x["question_id"],x["arm"])]=x
arms=("C1","C2","C3","C4","D2","D4")
for i,r in enumerate(rows):
 iid=r["image_id"];qid=r["question_id"]
 if all((qid,a) in done for a in arms):continue
 clean,orientation,digest=load_clean(r["source_clean"])
 blur=BL.blur_image(clean,2.0);lr4=bicubic_control(clean)
 assert clean.size==blur.size==lr4.size
 if r["roi_fallback"]=="full_image":box=(0,0,*clean.size)
 else:
  b=r["roi_bbox_expanded"]
  box=(int(math.floor(b[0])),int(math.floor(b[1])),int(math.ceil(b[2])),int(math.ceil(b[3])))
  assert 0<=box[0]<box[2]<=clean.width and 0<=box[1]<box[3]<=clean.height
 spec=(("C1",blur,blur,enhancers["B1_blur"]),("C2",lr4,lr4,enhancers["B1_blur"]),("C3",blur,blur,enhancers["B2_lr4"]),("C4",lr4,lr4,enhancers["B2_lr4"]),("D2",blur,clean,None),("D4",lr4,clean,None))
 for arm,global_image,roi_source,enh in spec:
  if (qid,arm) in done:continue
  t=time.monotonic()
  if enh is None:
   res=Q.generate_answer(model,processor,global_image,r["question"],cfg,roi_image=roi_source.crop(box),guard=info["guard"])
  else:
   with Q.EnhancedROIHook(Q.get_visual(model),enh,1):
    res=Q.generate_answer(model,processor,global_image,r["question"],cfg,roi_image=roi_source.crop(box),guard=info["guard"])
  pred=res["raw"].strip()
  rec={"question_id":qid,"image_id":iid,"arm":arm,"prediction":pred,"score":MT.vqa_accuracy(pred,r["answers"]),"tokens":res["image_tokens_each"],"latency_s":time.monotonic()-t,"roi_box_xyxy":box,"image_wh":clean.size,"source_clean_sha256":digest,"nonfinite":res.get("nonfinite_scores",False)}
  assert not rec["nonfinite"],(qid,arm)
  with out.open("a") as f:f.write(json.dumps(rec,ensure_ascii=False)+"\n")
  done[(qid,arm)]=rec
 assert done[(qid,"C1")]["tokens"]==done[(qid,"C3")]["tokens"]==done[(qid,"D2")]["tokens"]
 assert done[(qid,"C2")]["tokens"]==done[(qid,"C4")]["tokens"]==done[(qid,"D4")]["tokens"]
 if (i+1)%25==0:print("EVAL",i+1,"of",len(rows),flush=True)
print("COMPLETE",len(done),"rows",flush=True)
