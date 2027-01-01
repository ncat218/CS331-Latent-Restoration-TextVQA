from pathlib import Path
import json,sys,torch
P=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_enhancer_lora_ablation')
sys.path[:0]=[str(P/'vendor'),str(P/'source')]
from src.config import get_config
from src import qwen_wrap as Q
from peft import LoraConfig,get_peft_model,TaskType
cfg=get_config()
model_path='/datastore/dungmt/textvqa/data/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3'
assert torch.cuda.is_available()
print('GPU',torch.cuda.get_device_name(),torch.cuda.get_device_properties(0).total_memory/2**30,flush=True)
model,processor,info=Q.load_qwen(cfg,model_id=model_path,vision_dtype='fp32',lm_dtype='fp16')
print('ALL_Q_PROJ',[n for n,m in model.named_modules() if n.endswith('q_proj')][:40],flush=True)
targets=[n for n,m in model.named_modules() if 'layers.' in n and n.split('.')[-1] in ('q_proj','k_proj','v_proj','o_proj') and isinstance(m,torch.nn.Linear) and 'visual' not in n]
assert len(targets)==144,len(targets)
print('TARGETS',len(targets),targets[:4],targets[-4:],flush=True)
lc=LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=targets,bias='none',task_type=TaskType.CAUSAL_LM)
model=get_peft_model(model,lc)
train=[(n,p.numel()) for n,p in model.named_parameters() if p.requires_grad]
assert len(train)==288,len(train)
assert all(('lora_A' in n or 'lora_B' in n) and 'visual' not in n for n,_ in train)
total=sum(p.numel() for p in model.parameters());ntrain=sum(x[1] for x in train)
report={'model_path':model_path,'targets':targets,'n_target_modules':len(targets),'n_decoder_layers':36,'total_parameters':total,'trainable_parameters':ntrain,'trainable_fraction':ntrain/total,'trainable_names':[x[0] for x in train],'peft_version':__import__('peft').__version__,'torch_version':torch.__version__,'bf16_supported':torch.cuda.is_bf16_supported(),'peak_allocated_gb':torch.cuda.max_memory_allocated()/2**30}
(P/'audit/model_architecture_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print('ARCHITECTURE_PREFLIGHT_OK',ntrain,ntrain/total,report['peak_allocated_gb'],flush=True)
