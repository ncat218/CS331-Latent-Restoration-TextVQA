"""CPU-only historical-sample, polygon and synthetic glyph feasibility audit."""
from pathlib import Path
from collections import Counter
import json
import sys

import numpy as np
from PIL import Image

PROJECT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook12_h200')
INPUT,WORK=PROJECT/'input',PROJECT/'work'
sys.path[:0]=[str(PROJECT/'source'),str(PROJECT)]
from src import train_data as TD,train_llm as TL
from src.config import get_config
from src.data_textocr import load_textocr
from targets12 import ALPHABET,N_CLASSES,binary_target,font_identity,glyph_target,matched_words

FONT=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
assert FONT.is_file()
cfg=get_config();cfg.paths.input_root,cfg.paths.work_root=str(INPUT),str(WORK)
train=json.loads((INPUT/'nb06/train_manifest.json').read_text())
history=[json.loads(x) for x in (INPUT/'nb06/train_log.jsonl').read_text().splitlines()]
assert len(history)==800
words,_=load_textocr('train',ann_path=str(INPUT/'textocr_train.json'),return_sizes=True)
pool=[(str(i),int(j)) for i,j in train['pool']]
image_root=Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
paths={i:str(image_root/f'{i}.jpg') for i,_ in pool}
base=TD.TrainCropDataset(pool,words,paths,cfg,None,train['area_params'],'stream',False,False,False)
gallery=WORK/'qualitative_gallery/preflight';gallery.mkdir(parents=True,exist_ok=True)
rows=[];unsupported=Counter();shown=0
for index in range(256):
    render=base.render(index)
    sample=TL.make_llm_sample(render,cfg,with_clean=False,with_target=False)
    assert sample.key==history[index//8]['sample_keys'][index%8]
    selected=matched_words(words[sample.image_id],sample)
    binary,weight,bi=binary_target(selected,sample)
    glyph,glyph_valid,gi=glyph_target(selected,sample,FONT)
    assert binary.shape==weight.shape==sample.merged_hw
    assert glyph.shape==(N_CLASSES,2*sample.merged_hw[0],2*sample.merged_hw[1])
    assert np.isfinite(glyph).all() and np.isfinite(binary).all()
    assert glyph.min()>=0 and glyph.max()<=1 and binary.min()>=0 and binary.max()<=1
    unsupported.update(gi['unsupported'])
    row={'index':index,'key':sample.key,'image_id':sample.image_id,'crop_box':sample.crop_box,
         'hw':sample.merged_hw,**bi,**gi,'positive_binary':float(binary.mean()),
         'glyph_nonzero_classes':int((glyph[1:].sum((1,2))>0).sum())}
    rows.append(row)
    if shown<12 and bi['positive_cells']>1 and gi['supported_words']>0:
        h,w=sample.merged_hw
        sample.blur_crop.save(gallery/f'{shown:02d}_blur.png')
        Image.fromarray(np.uint8(np.clip(binary,0,1)*255)).resize(sample.blur_crop.size,Image.Resampling.NEAREST).save(gallery/f'{shown:02d}_word_coverage.png')
        Image.fromarray(np.uint8(np.clip(glyph[1:].sum(0),0,1)*255)).resize(sample.blur_crop.size,Image.Resampling.NEAREST).save(gallery/f'{shown:02d}_glyph_foreground.png')
        shown+=1
assert shown==12
identity=font_identity(FONT)
(WORK/'glyph_vocabulary.json').write_text(json.dumps({'font':identity,'character_count':len(ALPHABET),
    'background_class':0,'unsupported_policy':'ignore affected word in glyph loss; retain OCR CE',
    'case_sensitive':True,'source':'training-only fixed character categories'},indent=2))
(WORK/'glyph_target_audit.json').write_text(json.dumps({'strategy':'G1 approximate spatial word-position rendering',
    'font':identity,'n_samples':len(rows),'gallery_count':shown,'unsupported_characters':dict(unsupported),
    'median_supported_words':float(np.median([x['supported_words'] for x in rows])),
    'median_foreground_mass':float(np.median([x['foreground_mass'] for x in rows])),
    'rows':rows},indent=2,default=float))
(WORK/'mask_geometry_audit.json').write_text(json.dumps({'target':'TextOCR matched word polygon coverage',
    'valid_policy':'matched polygon cells weight 1; uncertain exterior weak-negative weight 0.1, not a trusted background label',
    'n_samples':len(rows),'median_positive_cells':float(np.median([x['positive_cells'] for x in rows])),
    'binary_empty':sum(x['matched_polygons']==0 for x in rows),
    'row_major_post_merger':True},indent=2))
print('NB12_CPU_PREFLIGHT_OK',len(rows),'gallery',shown,'unsupported',sum(unsupported.values()))
