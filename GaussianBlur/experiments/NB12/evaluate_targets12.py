"""Holdout mask/glyph diagnostics, separate from checkpoint selection."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from PIL import ImageDraw

PROJECT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook12_h200')
INPUT,WORK=PROJECT/'input',PROJECT/'work'
sys.path[:0]=[str(PROJECT/'source'),str(PROJECT)]
from cam12 import CamEnhancer,positional_grid
from losses12 import mask_metrics
from targets12 import N_CLASSES,binary_target,glyph_target,matched_words
from context12 import FONT,IMAGE_ROOT
from src import checkpoint as CK,qwen_wrap as Q,train_data as TD,train_llm as TL
from src.config import get_config
from src.data_textocr import load_textocr

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

cfg=get_config();cfg.paths.input_root,cfg.paths.work_root=str(INPUT),str(WORK)
manifest=json.loads((INPUT/'nb06/train_manifest.json').read_text())
held=json.loads((INPUT/'nb06/holdout_manifest.json').read_text())
words,_=load_textocr('train',ann_path=str(INPUT/'textocr_train.json'),return_sizes=True)
entries=[(str(i),int(j)) for i,j in held['entries']]
paths={i:str(IMAGE_ROOT/f'{i}.jpg') for i,_ in entries}
dataset=TD.TrainCropDataset(entries,words,paths,cfg,None,manifest['area_params'],'fixed',False,False,False)
model,processor,info=Q.load_qwen(cfg,max_pixels=Q.GLOBAL_MAX_PIXELS,min_pixels=Q.MIN_PIXELS)
model.eval();assert all(not p.requires_grad for p in model.parameters())
visual=Q.get_visual(model)
preprocess=Q.make_preprocess(processor)
arms=('b','c','d','e0','e','f','g','h','h0')
nets={}
for arm in arms:
    net=CamEnhancer(cfg,arm,N_CLASSES).to('cuda:0').eval()
    state=CK.load_ckpt(str(WORK/'checkpoints'/arm/'step_800.pt'),TL.llm_config_hash(cfg))
    assert state['step']==800 and state['arm']==arm
    net.load_state_dict(state['modules']['enhancer'],strict=True)
    for p in net.parameters():p.requires_grad_(False)
    nets[arm]=net

mask_rows=[];glyph_rows=[]
gallery=WORK/'qualitative_gallery'/'holdout_predictions'
gallery.mkdir(parents=True,exist_ok=True)
gallery_rows=[]

def save_map(path,array,size):
    data=np.asarray(array,dtype=np.float32)
    image=Image.fromarray(np.uint8(np.clip(data,0,1)*255),'L')
    image.resize(size,Image.Resampling.NEAREST).save(path)

def central_attention(net,hw):
    """Average-head attention for the centre query, using trained MHA weights."""
    h,w=hw
    z=net.last['shared'];canonical=net.last['canonical']
    pos=positional_grid(h,w,z.shape[-1],z.device,z.dtype)
    query=(canonical+pos)[None][:,[(h//2)*w+w//2]]
    if net.arm=='g':
        key=(z+pos)[None];value=z[None];shape=(h,w)
        _,weights=net.regular_attn(query,key,value,need_weights=True)
    else:
        grid=net.deform.last_grid
        groups=net.deform.groups
        kh,kw=grid.shape[2:4]
        rec=z.T.reshape(1,z.shape[-1],h,w)
        sampled=F.grid_sample(rec.reshape(groups,z.shape[-1]//groups,h,w),
                              grid.reshape(groups,kh,kw,2),mode='bilinear',
                              padding_mode='zeros',align_corners=False)
        sampled=sampled.reshape(1,z.shape[-1],kh*kw).transpose(1,2)
        sample_pos=F.grid_sample(pos.T.reshape(1,z.shape[-1],h,w),grid.mean(1),
                                 align_corners=False).reshape(1,z.shape[-1],kh*kw).transpose(1,2)
        _,weights=net.deform.attn(query,sampled+sample_pos,sampled,need_weights=True)
        shape=(kh,kw)
    data=weights[0,0].float().reshape(shape).cpu().numpy()
    return data/max(float(data.max()),1e-12)

with torch.no_grad():
    for index in range(150):
        render=dataset.render(index)
        sample=TL.make_llm_sample(render,cfg,with_clean=False,with_target=False)
        eligible=matched_words(words[sample.image_id],sample)
        binary,weight,bin_info=binary_target(eligible,sample)
        glyph,valid,glyph_info=glyph_target(eligible,sample,FONT)
        pv,grid=preprocess(sample.blur_crop)
        feat=Q.vision_features(visual,pv,torch.tensor([grid],device='cuda:0'))
        assert feat.merged_hw==sample.merged_hw
        post=feat.post.float()
        if index<12:
            prefix=f'{index:02d}'
            sample.blur_crop.save(gallery/f'{prefix}_blur.png')
            save_map(gallery/f'{prefix}_word_target.png',binary,sample.blur_crop.size)
            save_map(gallery/f'{prefix}_glyph_target.png',glyph[1:].sum(0),sample.blur_crop.size)
            gallery_rows.append({'index':index,'sample_key':sample.key,'image_id':sample.image_id,
                                 'crop_box':list(sample.crop_box),'merged_hw':list(sample.merged_hw),
                                 'supported_words':glyph_info['supported_words']})
        for arm,net in nets.items():
            _=net(feat.levels,post,feat.merged_hw)
            if arm in ('b','c','d'):
                logits=net.last['binary_logits'].detach().float().cpu().reshape(sample.merged_hw)
                metrics=mask_metrics(logits,torch.from_numpy(binary),torch.from_numpy(weight))
                mask_rows.append({'arm':arm,'sample_key':sample.key,'image_id':sample.image_id,
                    **metrics,'positive_cells':bin_info['positive_cells'],
                    'uncertain_background_cells':bin_info['weak_negative_cells']})
                if index<12:
                    save_map(gallery/f'{index:02d}_{arm}_mask.png',logits.sigmoid().numpy(),sample.blur_crop.size)
            else:
                logits=net.last['glyph_logits'].detach().float().cpu()
                target=torch.from_numpy(glyph)
                support=torch.from_numpy(valid)
                if not support.any():continue
                probabilities=logits.softmax(0)
                if index<12:
                    save_map(gallery/f'{index:02d}_{arm}_glyph.png',
                             probabilities[1:].sum(0).numpy(),sample.blur_crop.size)
                    if arm in ('g','h','h0'):
                        save_map(gallery/f'{index:02d}_{arm}_attention.png',
                                 central_attention(net,sample.merged_hw),sample.blur_crop.size)
                    if arm in ('h','h0'):
                        # The yellow points are actual post-offset sampling
                        # locations. They are a diagnostic, not text boxes.
                        image=sample.blur_crop.copy()
                        draw=ImageDraw.Draw(image)
                        grids=net.deform.last_grid.detach().float().cpu().numpy()[0]
                        for group,points in enumerate(grids):
                            colour=('yellow','cyan','magenta','lime')[group]
                            for gx,gy in points.reshape(-1,2):
                                x=(float(gx)+1)*image.width/2
                                y=(float(gy)+1)*image.height/2
                                draw.ellipse((x-1,y-1,x+1,y+1),fill=colour)
                        image.save(gallery/f'{index:02d}_{arm}_sampling.png')
                truth_fg=target[1:].sum(0)>.5
                pred_fg=probabilities[1:].sum(0)>.5
                intersection=(truth_fg&pred_fg&support).sum().item()
                denominator=((truth_fg&support).sum()+(pred_fg&support).sum()).item()
                truth_label=target.argmax(0)
                pred_label=probabilities.argmax(0)
                glyph_rows.append({'arm':arm,'sample_key':sample.key,'image_id':sample.image_id,
                    'synthetic_foreground_dice':2*intersection/max(denominator,1),
                    'synthetic_category_accuracy':None if arm=='e0' else float((truth_label[support]==pred_label[support]).float().mean()),
                    'synthetic_ce':None if arm=='e0' else float((-(target*logits.log_softmax(0)).sum(0)[support]).mean()),
                    'supported_words':glyph_info['supported_words'],
                    'unsupported_char_count':sum(glyph_info['unsupported'].values())})
        if (index+1)%25==0:print('NB12_TARGET_EVAL',index+1,flush=True)
write_csv(WORK/'mask_metrics.csv',mask_rows)
write_csv(WORK/'glyph_metrics.csv',glyph_rows)
(gallery/'manifest.json').write_text(json.dumps({'selection':'first 12 frozen Notebook 06 OCR holdout entries',
    'rows':gallery_rows,'maps':'predicted binary and glyph foreground are model probabilities; glyph target is approximate',
    'sampling':'grouped deformable x/y locations on blurred ROI; colours distinguish groups'},indent=2))
html=['<!doctype html><meta charset="utf-8"><title>Notebook 12 holdout gallery</title>',
      '<style>body{font:14px sans-serif;background:#181818;color:white}section{margin:2em 0}img{max-width:320px;max-height:230px;image-rendering:pixelated}figure{display:inline-block;margin:6px}figcaption{max-width:320px}</style>',
      '<h1>Notebook 12: frozen holdout feature diagnostics</h1>',
      '<p>Glyph targets approximate character positions from word boxes. Sampling points are geometric diagnostics. OCR and VQA scores are reported separately.</p>']
for row in gallery_rows:
    prefix=f"{row['index']:02d}"
    html.append(f"<section><h2>{prefix}: {row['sample_key']}</h2>")
    for suffix,label in [('blur','Blurred ROI'),('word_target','TextOCR word coverage'),
        ('b_mask','B binary mask'),('c_mask','C binary mask'),('d_mask','D binary mask'),
        ('glyph_target','Approximate synthetic glyph target'),('e0_glyph','E0 foreground'),
        ('e_glyph','E foreground'),('f_glyph','F foreground'),('g_glyph','G foreground'),
        ('h_glyph','H foreground'),('h0_glyph','H0 foreground'),
        ('g_attention','G attention to centre query'),('h_attention','H attention to centre query'),
        ('h0_attention','H0 attention to centre query'),
        ('h_sampling','H sampling locations'),('h0_sampling','H0 sampling locations')]:
        html.append(f'<figure><img src="{prefix}_{suffix}.png"><figcaption>{label}</figcaption></figure>')
    html.append('</section>')
(gallery/'index.html').write_text('\n'.join(html),encoding='utf8')
print('NB12_TARGET_EVAL_COMPLETE',len(mask_rows),len(glyph_rows),flush=True)
