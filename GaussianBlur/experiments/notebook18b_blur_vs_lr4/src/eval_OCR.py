from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
from PIL import Image
import torch
ROOT=Path("/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook18b_blur_vs_lr4")
DATA=Path("/datastore/dungmt/textvqa/data/benchmark_v1/raw")
TUAN=Path("/datastore/dungmt/textvqa/Tuan/qlrg-ocr-supervision-0c4d81a")
MODEL=Path("/datastore/dungmt/textvqa/data/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3")
NB06=Path("/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook07_h200/input_artifacts/nb06/best.pt")
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(TUAN))
from src import config as CFG,data_textocr as DTO,train_data as TD,train_llm as TL,qwen_wrap as Q
from qlrg.data import bicubic_control,verify_pillow
verify_pillow()
def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(4<<20),b""):h.update(b)
 return h.hexdigest()
cfg=CFG.get_config()
sel=json.loads((ROOT/"data/recognition_selection.json").read_text())
entries=[(str(i),int(j)) for i,j in sel["entries"]]
assert len(entries)==200 and len({i for i,j in entries})==200
evalids={json.loads(x)["image_id"] for x in (ROOT/"data/matched_eval_manifest.jsonl").read_text().splitlines()}
trainids={json.loads(x)["image_id"] for x in (ROOT/"data/matched_train_manifest.jsonl").read_text().splitlines()}
assert not(set(i for i,j in entries)&(evalids|trainids))
words,_=DTO.load_textocr("val",ann_path=str(DATA/"textocr_0_1_val_json/TextOCR_0.1_val.json"),return_sizes=True)
ap=json.loads((ROOT/"data/train_manifest.json").read_text())["area_params"]
model,processor,info=Q.load_qwen(cfg,model_id=str(MODEL),max_pixels=Q.GLOBAL_MAX_PIXELS,min_pixels=Q.MIN_PIXELS)
model.eval();assert all(not p.requires_grad for p in model.parameters())
count=TL.make_counter(processor)
enhancers={}
for name,p in {"NB06":NB06,"B1":ROOT/"runs/B1_blur_v3/checkpoints/no_psu/best.pt","B2":ROOT/"runs/B2_lr4_v3/checkpoints/no_psu/best.pt"}.items():
 assert p.is_file(),p
 state=torch.load(p,map_location="cpu",weights_only=False)
 assert state["arm"]=="no_psu"
 enh,_=TL.build_trainables(cfg,"cuda:0")
 enh.load_state_dict(state["modules"]["enhancer"],strict=True);enh.eval()
 enhancers[name]=enh
 print("CKPT",name,state["step"],sha(p),flush=True)
samples={"Blur":[],"LR4":[]}
for i,(iid,j) in enumerate(entries):
 p=DATA/"textvqa_clean/TextVQA/train_images"/(iid+".jpg")
 with Image.open(p) as im:clean=im.convert("RGB")
 lr4=bicubic_control(clean)
 for deg in ("Blur","LR4"):
  render=TD.render_crop(clean,words[iid],j,cfg,ap["mu"],ap["sigma"],0,iid,blurred=None if deg=="Blur" else lr4)
  sample=TL.attach_target(TL.make_llm_sample(render,cfg,with_clean=True,with_target=False),count,cfg)
  samples[deg].append(sample)
 assert samples["Blur"][-1].crop_box==samples["LR4"][-1].crop_box
 assert samples["Blur"][-1].target_text==samples["LR4"][-1].target_text
 if (i+1)%50==0:print("PREP",i+1,flush=True)
run=ROOT/"runs/eval_OCR";run.mkdir(parents=True,exist_ok=True)
guard={"selection_sha256":sha(ROOT/"data/recognition_selection.json"),"checkpoint_sha256":{n:sha(p) for n,p in {"NB06":NB06,"B1":ROOT/"runs/B1_blur_v3/checkpoints/no_psu/best.pt","B2":ROOT/"runs/B2_lr4_v3/checkpoints/no_psu/best.pt"}.items()},"tuan_lr4_source_sha256":sha(TUAN/"qlrg/data.py")}
gp=run/"run_guard.json"
if gp.exists():assert json.loads(gp.read_text())==guard
else:gp.write_text(json.dumps(guard,indent=2)+"\n")
systems=[("raw_blur","Blur",None),("raw_lr4","LR4",None),("nb06_blur","Blur","NB06"),("nb06_lr4","LR4","NB06"),("b1_blur","Blur","B1"),("b1_lr4","LR4","B1"),("b2_blur","Blur","B2"),("b2_lr4","LR4","B2"),("clean","Blur","clean")]
for name,deg,e in systems:
 path=run/(name+".json")
 if path.is_file():continue
 mode="clean" if e=="clean" else "raw" if e is None else "main"
 score=TL.eval_reader(model,processor,samples[deg],cfg,"cuda:0",count,mode,enhancers.get(e),verbose=True)
 path.write_text(json.dumps(score,default=float)+"\n")
 print("OCR",name,"cer_crop",score["cer_crop"],"word_acc",score["word_acc"],flush=True)
print("COMPLETE",len(systems),flush=True)
