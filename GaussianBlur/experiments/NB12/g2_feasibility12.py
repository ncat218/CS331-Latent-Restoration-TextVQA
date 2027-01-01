"""Training-only G2 canonical sequence feasibility; no spatial alignment claim."""
from pathlib import Path
from collections import Counter
import json
import sys

import numpy as np
from PIL import Image,ImageDraw,ImageFont

PROJECT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook12_h200')
INPUT,WORK=PROJECT/'input',PROJECT/'work'
sys.path[:0]=[str(PROJECT/'source'),str(PROJECT)]
from src import train_data as TD,train_llm as TL
from src.config import get_config
from src.data_textocr import load_textocr
from targets12 import CHAR_TO_ID,matched_words

FONT=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
cfg=get_config();cfg.paths.input_root,cfg.paths.work_root=str(INPUT),str(WORK)
manifest=json.loads((INPUT/'nb06/train_manifest.json').read_text())
history=[json.loads(x) for x in (INPUT/'nb06/train_log.jsonl').read_text().splitlines()]
words,_=load_textocr('train',ann_path=str(INPUT/'textocr_train.json'),return_sizes=True)
pool=[(str(i),int(j)) for i,j in manifest['pool']]
image_root=Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
paths={i:str(image_root/f'{i}.jpg') for i,_ in pool}
base=TD.TrainCropDataset(pool,words,paths,cfg,None,manifest['area_params'],'stream',False,False,False)
gallery=WORK/'qualitative_gallery/g2_feasibility';gallery.mkdir(parents=True,exist_ok=True)
rows=[];unsupported=Counter()
for index in range(80):
    render=base.render(index)
    sample=TL.make_llm_sample(render,cfg,with_clean=False,with_target=False)
    assert sample.key==history[index//8]['sample_keys'][index%8]
    selected=matched_words(words[sample.image_id],sample)
    texts=[w.utf8_string.strip() for w in selected]
    supported=[]
    for text in texts:
        missing=[ch for ch in text if ch not in CHAR_TO_ID and not ch.isspace()]
        if missing:unsupported.update(missing)
        elif text:supported.append(text)
    h,w=sample.merged_hw;canvas=Image.new('L',(w*2,h*2));draw=ImageDraw.Draw(canvas)
    font_size=max(4,min(12,int(h*2/max(len(supported),1))))
    font=ImageFont.truetype(str(FONT),font_size)
    x=y=0;rendered=0;overflow=0
    for text in supported:
        span=font.getlength(text)
        if x+span>w*2:
            x=0;y+=font_size+1
        if y+font_size>h*2:overflow+=1;continue
        draw.text((x,y),text,font=font,fill=255)
        x+=span+font.getlength(' ')
        rendered+=1
    array=np.asarray(canvas)
    rows.append({'index':index,'sample_key':sample.key,'grid':[h,w],
                 'n_supported_words':len(supported),'n_rendered_words':rendered,
                 'n_overflow_words':overflow,'foreground_pixels':int((array>0).sum()),
                 'font_size':font_size})
    if index<12:
        canvas.resize(sample.blur_crop.size,Image.Resampling.NEAREST).save(gallery/f'{index:02d}_canonical_sequence.png')
        sample.blur_crop.save(gallery/f'{index:02d}_blur.png')
result={'strategy':'G2 deterministic reading-order canonical sequence, no original ROI spatial alignment',
        'n_samples':len(rows),'overflow_rate':sum(x['n_overflow_words']>0 for x in rows)/len(rows),
        'median_rendered_words':float(np.median([x['n_rendered_words'] for x in rows])),
        'median_foreground_pixels':float(np.median([x['foreground_pixels'] for x in rows])),
        'unsupported_characters':dict(unsupported),'rows':rows,
        'main_training_decision':'G1 retained for spatial F/G/H comparison; G2 is technically renderable but not position aligned and receives no fused downstream branch in this matrix'}
(WORK/'g2_target_audit.json').write_text(json.dumps(result,indent=2))
print('NB12_G2_FEASIBILITY_COMPLETE',result['overflow_rate'],flush=True)
