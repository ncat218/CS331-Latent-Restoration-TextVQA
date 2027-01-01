"""Shared locked Notebook 16 data, model, and NB06 feature path."""
from __future__ import annotations
from pathlib import Path
import sys,json,hashlib,random,math
import torch
import torch.nn.functional as F
from PIL import Image
P=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_enhancer_lora_ablation')
sys.path[:0]=[str(P/'vendor'),str(P/'source')]
from src.config import get_config
from src import qwen_wrap as Q,train_llm as TL,checkpoint as CK,joint07 as J
from src.enhancer import Enhancer
from peft import LoraConfig,get_peft_model,TaskType
MODEL_PATH=Path('/datastore/dungmt/textvqa/data/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3')
IMAGES=Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def config():return json.loads((P/'config/experiment_config.json').read_text())
def jsonwrite(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_suffix(path.suffix+'.tmp')
 temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=float)+'\n')
 temp.replace(path)
def preflight_data():
 c=config();cfg=get_config()
 cfg.paths.input_root=str(P/'input');cfg.paths.work_root=str(P/'work')
 assert TL.llm_config_hash(cfg)=='8f6e2cb52947fb61'
 assert sha(P/'input/no_psu_best.pt')==c['checkpoint_sha256']
 ref=CK.load_ckpt(str(P/'input/no_psu_best.pt'),TL.llm_config_hash(cfg))
 assert ref['step']==300 and ref['arm']=='no_psu' and set(ref['modules'])=={'enhancer'}
 v=json.loads((P/'input/vqa_train_manifest.json').read_text())['entries']
 g=json.loads((P/'input/training_roi_manifest.json').read_text())
 geom={int(x['question_id']):x for x in g['geometry']}
 e=json.loads((P/'input/evaluation_manifest.json').read_text())['entries']
 split=json.loads((P/'config/data_split.json').read_text())
 by_q={int(x['question_id']):x for x in v}
 train=[by_q[int(q)] for q in split['train_question_ids']]
 dev=[by_q[int(q)] for q in split['dev_question_ids']]
 assert len(train)==1100 and len(dev)==100 and len(e)==1000
 assert len(geom)==1200
 assert {x['image_id'] for x in train}.isdisjoint({x['image_id'] for x in dev})
 assert {x['image_id'] for x in v}.isdisjoint({x['image_id'] for x in e})
 for x in v:
  assert J.choose_answer(x['answers'])==x['target']
  r=geom[int(x['question_id'])]
  assert x['image_id']==r['image_id']
 assert all(float(x['blur_radius'])==2.0 for x in e)
 return cfg,c,ref,train,dev,e,geom

def sample(z,geom):
 r=geom[int(z['question_id'])]
 return J.VQATrainSample(question_id=int(z['question_id']),image_id=z['image_id'],question=z['question'],
  answers=list(z['answers']),target=z['target'],image_path=str(IMAGES/(z['image_id']+'.jpg')),
  roi_bbox_expanded=tuple(r['bbox_expanded_xyxy']),blur_radius=2.0,roi_fallback=r['fallback'])

def render_train(z,geom):
 s=sample(z,geom)
 global_blur,roi_blur,_=J.render_vqa(s)
 roi_blur=Q.fit_roi_crop(roi_blur)
 return global_blur,roi_blur

def build_train_inputs(processor,z,geom,cfg,device):
 global_blur,roi_blur=render_train(z,geom)
 instruction=Q.build_messages(global_blur,z['question'],roi_blur,cfg.prompt_template)[0]['content'][-1]['text']
 inp,n_prompt=TL.build_inputs(processor,[global_blur,roi_blur],instruction,z['target'],device)
 tokens=Q.n_tokens_from_grid(inp['image_grid_thw'])
 assert len(tokens)==2 and all(256<=t<=1024 for t in tokens),tokens
 rows,tgt=TL.target_rows(inp,n_prompt)
 assert tgt.numel()>0
 return inp,rows,tgt,tokens

def model_load(cfg,seed=1616):
 assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
 model,processor,info=Q.load_qwen(cfg,model_id=str(MODEL_PATH),vision_dtype='fp32',lm_dtype='bf16')
 visual=Q.get_visual(model)
 targets=[n for n,m in model.named_modules() if n.startswith('model.language_model.layers.') and n.split('.')[-1] in ('q_proj','k_proj','v_proj','o_proj') and isinstance(m,torch.nn.Linear)]
 assert len(targets)==144
 torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 lc=LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=targets,bias='none',task_type=TaskType.CAUSAL_LM)
 peft=get_peft_model(model,lc)
 train=[n for n,p in peft.named_parameters() if p.requires_grad]
 assert len(train)==288 and all(('lora_A' in n or 'lora_B' in n) and 'visual' not in n for n in train)
 return peft,processor,visual,info,targets

def enhancer_load(cfg,ref):
 enh=Enhancer(cfg).to('cuda:0').eval()
 enh.load_state_dict(ref['modules']['enhancer'],strict=True)
 for p in enh.parameters():p.requires_grad_(False)
 assert not any(p.requires_grad for p in enh.parameters())
 return enh

def loss(model,visual,processor,enh,z,geom,cfg,mode,debug=False):
 assert mode in ('raw','enhanced')
 inp,rows,tgt,tokens=build_train_inputs(processor,z,geom,cfg,'cuda:0')
 if mode=='enhanced':
  with Q.EnhancedROIHook(visual,enh,1,cfg.vit_tap_levels,keep_debug=debug) as hook:
   out=model(**inp,use_cache=False,logits_to_keep=rows)
  assert hook.calls==1 and hook.last is not None
  if debug:
   a=hook.last;lo,hi=a['roi_slice']
   assert torch.equal(a['merged_before'][:lo],a['merged_after'][:lo])
   assert not torch.equal(a['merged_before'][lo:hi],a['merged_after'][lo:hi])
 else:
  out=model(**inp,use_cache=False,logits_to_keep=rows)
 logits=out.logits[0]
 if logits.shape[0]!=len(rows):logits=logits[rows]
 assert logits.shape[0]==tgt.numel()
 ce=F.cross_entropy(logits.float(),tgt)
 assert torch.isfinite(ce)
 return ce,tokens

def locked_schedule(train,steps=800,micro=8,seed=1616):
 ids=sorted(int(x['question_id']) for x in train)
 out=[];epoch=0
 while len(out)<steps*micro:
  order=list(ids);random.Random(seed+epoch+1).shuffle(order)
  out.extend(order);epoch+=1
 return out[:steps*micro]
