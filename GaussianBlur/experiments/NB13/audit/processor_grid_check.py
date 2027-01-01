import json,pathlib,sys,os
from PIL import Image
from transformers import AutoProcessor
B=pathlib.Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook13_h200');R=pathlib.Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook07_h200/runs/run_20261128_h200_v1/work/nb07_no_psu_roi_v2');S=pathlib.Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook12_h200');sys.path.insert(0,str(S))
from source.src.qwen_wrap import fit_roi_crop,build_messages
G={int(z['question_id']):z for z in json.load(open(R/'training_roi_manifest.json'))['geometry']};V={int(z['question_id']):z for z in json.load(open(R/'vqa_train_manifest.json'))['entries']}
M='/datastore/dungmt/textvqa/data/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3'
p=AutoProcessor.from_pretrained(M,local_files_only=True,min_pixels=256*28*28,max_pixels=1024*28*28)
out=[]
for e in json.load(open(B/'audit'/'polygon_token_mapping_examples.json')):
 q=e['qid'];g=G[q];s=V[q];im=Image.open('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images/'+s['image_id']+'.jpg').convert('RGB');roi=fit_roi_crop(im.crop(tuple(g['bbox_expanded_xyxy'])));msg=build_messages(im,s['question'],roi);text=p.apply_chat_template(msg,tokenize=False,add_generation_prompt=True);enc=p(text=[text],images=[im,roi],return_tensors='pt');grid=enc['image_grid_thw'].tolist();actual=[int(grid[1][1])//2,int(grid[1][2])//2];pred=e['token_hw'];out.append({'qid':q,'roi_image_wh':roi.size,'grid_thw':grid,'roi_hw_actual':actual,'gallery_hw_pred':pred,'equal':actual==pred,'image_tokens':sum(int(t*h*w//4) for t,h,w in grid)})
(B/'audit'/'processor_grid_validation.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
