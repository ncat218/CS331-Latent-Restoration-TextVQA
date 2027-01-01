"""Create small CPU-only visual check of the locked training crop at five radii."""
from pathlib import Path
import base64
from html import escape
import io
import json
import sys

from PIL import Image

PROJECT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook10_h200')
INPUT,WORK=PROJECT/'input',PROJECT/'work'
sys.path.insert(0,str(PROJECT/'source'))
from src import qwen_wrap as Q, train_data as TD, train_llm as TL
from src.blur import blur_image
from src.config import get_config
from src.data_textocr import load_textocr

cfg=get_config();train=json.loads((INPUT/'nb06/train_manifest.json').read_text())
pool=[(str(i),int(j)) for i,j in train['pool']]
words,_=load_textocr('train',ann_path=str(INPUT/'textocr_train.json'),return_sizes=True)
root=Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
paths={i:str(root/f'{i}.jpg') for i,_ in pool}
base=TD.TrainCropDataset(pool,words,paths,cfg,None,train['area_params'],'stream',False,False,False)
def data_url(im):
    copy=im.copy();copy.thumbnail((250,180));buf=io.BytesIO();copy.save(buf,format='JPEG',quality=78)
    return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()
html=['<!doctype html><meta charset="utf-8"><title>Notebook 10 training geometry</title>',
      '<style>body{font:14px sans-serif;max-width:1400px;margin:auto}img{max-width:250px;max-height:180px}td{padding:7px;border:1px solid #ddd;vertical-align:top}table{border-collapse:collapse}</style>',
      '<h1>Training blur before fixed contextual crop</h1>']
for index in (0,1,2):
    render=base.render(index,keep_full=True)
    target=TL.make_llm_sample(render,cfg,with_target=True)
    html.append(f'<h2>{escape(render.image_id)} — {escape(target.key)}</h2><p>ROI {render.crop_box}; target words: {escape(" ".join(w.text for w in render.words))}</p>')
    html.append('<table><tr>'+''.join(f'<th>radius {r}</th>' for r in range(5))+'</tr><tr>')
    for radius in range(5):
        original=render.clean_full
        degraded=original if radius==0 else blur_image(original,radius)
        crop=Q.fit_roi_crop(degraded.crop(render.crop_box))
        html.append(f'<td><img src="{data_url(crop)}"></td>')
    html.append('</tr></table>')
(WORK/'training_examples.html').write_text('\n'.join(html),encoding='utf8')
print('TRAINING_EXAMPLES_READY',WORK/'training_examples.html')
