"""CPU audit of original polygons, sample order, and 12 visualized token masks."""
from pathlib import Path
import hashlib
import json
import sys
from collections import Counter

import numpy as np
from PIL import Image,ImageDraw

PROJECT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook11_h200')
INPUT,WORK=PROJECT/'input',PROJECT/'work'
WORK.mkdir(exist_ok=True)
sys.path.insert(0,str(PROJECT/'source'));sys.path.insert(0,str(PROJECT))
from distill11 import polygon_token_mask,supervised_polygons
from src import checkpoint as CK,qwen_wrap as Q,train_data as TD,train_llm as TL
from src.config import get_config
from src.data_textocr import load_textocr

cfg=get_config();assert TL.llm_config_hash(cfg)=='8f6e2cb52947fb61'
train=json.loads((INPUT/'nb06/train_manifest.json').read_text())
hold=json.loads((INPUT/'nb06/holdout_manifest.json').read_text())
history=[json.loads(x) for x in (INPUT/'nb06/train_log.jsonl').read_text().splitlines()]
assert len(history)==800 and len(hold['entries'])==150
old=CK.load_ckpt(str(INPUT/'nb06/no_psu_last.pt'),TL.llm_config_hash(cfg))
assert old['step']==800 and old['arm']=='no_psu' and 'psu' not in old['modules']
assert [x['sample_keys'] for x in old['history']['train']]==[x['sample_keys'] for x in history]
words,_=load_textocr('train',ann_path=str(INPUT/'textocr_train.json'),return_sizes=True)
pool=[(str(i),int(j)) for i,j in train['pool']]
image_root=Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
paths={i:str(image_root/f'{i}.jpg') for i,_ in pool}
base=TD.TrainCropDataset(pool,words,paths,cfg,None,train['area_params'],'stream',False,False,False)
gallery=WORK/'mask_gallery';gallery.mkdir(exist_ok=True)
checks=[];shown=0
for index in range(80):
    render=base.render(index,keep_full=True)
    sample=TL.make_llm_sample(render,cfg,with_clean=True,with_target=False)
    assert sample.key==history[index//8]['sample_keys'][index%8]
    assert sample.blur_crop.size==sample.clean_crop.size
    eligible=supervised_polygons(words[render.image_id],sample)
    m,info=polygon_token_mask(eligible,render.crop_box,
                              sample.blur_crop.size,sample.merged_hw)
    assert m.size==sample.merged_hw[0]*sample.merged_hw[1]
    if info['nonzero_tokens']<2:continue
    source=render.clean_full.crop(render.crop_box)
    annotated=source.copy();draw=ImageDraw.Draw(annotated)
    for w in words[render.image_id]:
        p=w.polygon_points
        if len(p)>=6 and len(p)%2==0:
            draw.line([(p[j]-render.crop_box[0],p[j+1]-render.crop_box[1])
                       for j in range(0,len(p),2)]+[(p[0]-render.crop_box[0],p[1]-render.crop_box[1])],
                      fill='red',width=2)
    heat=Image.fromarray(np.uint8(m.reshape(sample.merged_hw)*255),'L').resize(sample.clean_crop.size,Image.Resampling.NEAREST)
    sample.clean_crop.save(gallery/f'{shown:02d}_clean.png')
    annotated.save(gallery/f'{shown:02d}_polygon.png')
    heat.save(gallery/f'{shown:02d}_mask.png')
    checks.append({'presentation_index':index,'image_id':render.image_id,'crop_box':render.crop_box,
                   'fitted_size':sample.clean_crop.size,'merged_hw':sample.merged_hw,**info})
    shown+=1
    if shown==12:break
assert shown==12,'Need 12 nonempty representative masks'
result={'gallery_count':shown,'samples':checks,'mask_order':'post-merger row-major',
        'source':'TextOCR original-image polygons; ROI crop offset, resize, box-area pooling',
        'no_padding_in_fit_roi_crop':True,'initial_hash_historical':old['initial_hash']}
(WORK/'mask_validation.json').write_text(json.dumps(result,indent=2))
print('NB11_CPU_PREFLIGHT_OK',shown,'median_coverage',float(np.median([x['text_token_coverage'] for x in checks])))
