"""Count actual trainable and inference parameters for locked Notebook 12 arms."""
import csv
import sys
from pathlib import Path

PROJECT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook12_h200')
sys.path[:0]=[str(PROJECT/'source'),str(PROJECT)]
from src.config import get_config
from src.enhancer import Enhancer
from cam12 import CamEnhancer
from targets12 import N_CLASSES

cfg=get_config()
def count(module):return sum(p.numel() for p in module.parameters() if p.requires_grad)
rows=[]
base=Enhancer(cfg)
rows.append({'arm':'a','base_parameters':count(base),'binary_head_parameters':0,
             'glyph_branch_parameters':0,'fusion_parameters':0,
             'training_parameters':count(base),'inference_parameters':count(base)})
for arm in ('b','c','d','e0','e','f','g','h','h0'):
    net=CamEnhancer(cfg,arm,N_CLASSES)
    b=count(net.base);m=count(net.binary) if net.binary else 0
    g=count(net.glyph) if net.glyph else 0
    fusion=sum(count(x) for x in (net.fusion_out,net.regular_attn,net.deform) if x is not None)
    infer=b if arm in ('b','e0','e') else b+m+g+fusion
    rows.append({'arm':arm,'base_parameters':b,'binary_head_parameters':m,
                 'glyph_branch_parameters':g,'fusion_parameters':fusion,
                 'training_parameters':b+m+g+fusion,'inference_parameters':infer})
with (PROJECT/'work/parameter_counts.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print(rows)
