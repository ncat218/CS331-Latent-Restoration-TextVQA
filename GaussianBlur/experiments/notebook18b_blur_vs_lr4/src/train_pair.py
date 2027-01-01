from __future__ import annotations
import hashlib,json,os,sys,time
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import DataLoader
ROOT=Path("/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook18b_blur_vs_lr4")
DATA=Path("/datastore/dungmt/textvqa/data/benchmark_v1/raw")
MODEL=Path("/datastore/dungmt/textvqa/data/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3")
TUAN=Path("/datastore/dungmt/textvqa/Tuan/qlrg-ocr-supervision-0c4d81a")
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(TUAN))
from src import config as CFG,data_textocr as DTO,train_data as TD,train_llm as TL,qwen_wrap as Q,checkpoint as CK,trainer18b as TR
from qlrg.data import bicubic_control,verify_pillow
def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(4<<20),b""):h.update(b)
 return h.hexdigest()
arm=os.environ.get("NB18B_ARM")
assert arm in ("B1_blur","B2_lr4"),arm
verify_pillow()
assert sha(TUAN/"qlrg/data.py")=="7948f7c5ea344f893b3f762fd033966f6b6d306bb8a77857159f1adba511e4d8"
stats=json.loads((ROOT/"data/dataset_matching_audit.json").read_text())
assert stats["missing_train_images"]==stats["missing_dev_images"]==stats["missing_eval_images"]==0
assert stats["planned_exposures"]==6400 and stats["train_dev_overlap"]==stats["train_eval_overlap"]==stats["dev_eval_overlap"]==0
cfg=CFG.get_config()
assert cfg.seed==1337 and cfg.blur_radius==2.0 and cfg.llm_reader.grad_accum==8
assert cfg.llm_reader.eval_every==100 and cfg.llm_reader.ckpt_every==50
assert cfg.llm_reader.lr==2e-4 and cfg.llm_reader.warmup_steps==50
pool=json.loads((ROOT/"data/train_manifest.json").read_text())
hold=json.loads((ROOT/"data/holdout_manifest.json").read_text())
train_entries=[(str(i),int(j)) for i,j in pool["pool"]]
dev_entries=[(str(i),int(j)) for i,j in hold["entries"]]
ids=set(i for i,j in train_entries+dev_entries)
paths={i:str(DATA/"textvqa_clean/TextVQA/train_images"/(i+".jpg")) for i in ids}
assert all(Path(p).is_file() for p in paths.values())
words,_=DTO.load_textocr("train",ann_path=str(DATA/"textocr_0_1_train_json/TextOCR_0.1_train.json"),return_sizes=True)
class LR4Dataset(TD.TrainCropDataset):
 def render(self,n,keep_full=False):
  last=None
  for attempt in range(8):
   (iid,j),variant=self._entry(n,attempt)
   with Image.open(self.paths[iid]) as im:clean=im.convert("RGB")
   lr4=bicubic_control(clean)
   assert lr4.size==clean.size
   try:
    return TD.render_crop(clean,self.words[iid],j,self.cfg,self.ap["mu"],self.ap["sigma"],variant,iid,keep_full,blurred=lr4)
   except TD.NoWordsError as e:last=e
  raise last
def base(entries,mode):
 cls=TD.TrainCropDataset if arm=="B1_blur" else LR4Dataset
 return cls(entries,words,paths,cfg,None,pool["area_params"],mode,False,False,False)
train=TL.LLMCropDataset(base(train_entries,"stream"),cfg,with_clean=False,with_target=True)
def loader(ds,start,total):
 nw=cfg.llm_reader.num_workers
 return DataLoader(ds,batch_size=1,sampler=range(start*8,total*8),num_workers=nw,collate_fn=TD.collate_list,prefetch_factor=4 if nw else None)
work=ROOT/"runs"/(arm+"_v3")
work.mkdir(parents=True,exist_ok=True)
guard={"arm":arm,"source_train_llm_sha256":sha(ROOT/"src/train_llm.py"),"source_train_data_sha256":sha(ROOT/"src/train_data.py"),"source_trainer_sha256":sha(ROOT/"src/trainer_nb06.py"),"tuan_lr4_source_sha256":sha(TUAN/"qlrg/data.py"),"train_manifest_sha256":sha(ROOT/"data/matched_train_manifest.jsonl"),"dev_manifest_sha256":sha(ROOT/"data/matched_dev_manifest.jsonl"),"nb06_checkpoint_reference_sha256":stats["nb06_checkpoint_sha256"],"optimizer_updates":800,"effective_batch":8,"degradation":"Gaussian r2" if arm=="B1_blur" else "Tuan LR4 bicubic floor-div4 up-original"}
guard["source_hashes"]={n:sha(ROOT/n) for n in ("src/config.py","src/enhancer.py","src/qwen_wrap.py","src/train_llm.py","src/train_data.py","src/data_textocr.py","src/checkpoint.py","src/trainer_nb06.py","src/trainer18b.py","src/train_pair.py")}
gp=work/"run_guard.json"
if gp.exists():assert json.loads(gp.read_text())==guard,"Run provenance changed; refuse resume"
else:gp.write_text(json.dumps(guard,indent=2)+"\n")
init_a,psu_a=TL.build_trainables(cfg,"cpu")
init_hash=TR.state_hash(init_a)
assert init_hash==TR.state_hash(TL.build_trainables(cfg,"cpu")[0])
del init_a,psu_a
initial_rng=CK.capture_rng()
(work/"initial_state_hash.txt").write_text(init_hash+"\n")
print("ARM",arm,"INITIAL",init_hash,"TRAIN",len(train_entries),"DEV",len(dev_entries),flush=True)
model,processor,info=Q.load_qwen(cfg,model_id=str(MODEL),max_pixels=Q.GLOBAL_MAX_PIXELS,min_pixels=Q.MIN_PIXELS)
model.eval();assert all(not p.requires_grad for p in model.parameters())
count=TL.make_counter(processor)
dev_ds=base(dev_entries,"fixed")
holdout=[TL.attach_target(TL.make_llm_sample(dev_ds.render(i),cfg,with_clean=True,with_target=False),count,cfg) for i in range(len(dev_entries))]
assert len({s.image_id for s in holdout})==150
probe_enh,_=TL.build_trainables(cfg,"cuda:0")
assert TR.state_hash(probe_enh)==init_hash
del probe_enh
torch.cuda.empty_cache()
if os.environ.get("NB18B_PREFLIGHT")=="1":
 sample=TL.attach_target(train[0],count,cfg)
 assert sample.key and sample.target_text and sample.blur_crop.size[0]>0
 probe,_=TL.build_trainables(cfg,"cuda:0")
 loss=TL.micro_loss(model,processor,probe,None,sample,cfg,"cuda:0")
 assert torch.isfinite(loss["total"]).item()
 loss["total"].backward()
 grads=[p.grad for p in probe.parameters() if p.grad is not None]
 assert grads and all(torch.isfinite(g).all().item() for g in grads)
 print("PREFLIGHT",arm,sample.key,sample.target_text[:80],sample.crop_box,sample.blur_crop.size,"loss",float(loss["total"].detach()),"peak_gb",torch.cuda.max_memory_allocated()/1e9,flush=True)
 raise SystemExit(0)
empty=work/"empty_resume_inputs";empty.mkdir(exist_ok=True)
result=TR.train_arm("no_psu",model,processor,cfg,train,loader,holdout,count,work,str(empty),initial_rng,init_hash,total=800,max_wall_s=70*3600)
(work/"training_status.json").write_text(json.dumps(result,indent=2)+"\n")
print("RESULT",result,flush=True)
