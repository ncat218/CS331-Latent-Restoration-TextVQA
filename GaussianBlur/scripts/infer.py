"""Portable global + ROI evaluation with the historical NB14 reader and no-PSU module."""
from pathlib import Path
import sys,json,argparse
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.configuration import read_paths,checkpoint
def main():
    p=argparse.ArgumentParser();p.add_argument('--paths');p.add_argument('--image',required=True);p.add_argument('--question',required=True)
    p.add_argument('--box',nargs=4,type=int,help='Original-image xyxy ROI before 20 percent expansion')
    p.add_argument('--output');a=p.parse_args();paths=read_paths(a.paths)
    sys.path.insert(0,str(ROOT/'GaussianBlur/experiments/NB14/source'))
    import torch
    from PIL import Image
    from src.config import get_config
    from src import qwen_wrap as Q
    from src.enhancer import Enhancer
    from src.blur import blur_image
    from src.roi import expand_bbox
    cfg=get_config()
    model_path=Path(paths['hf_hub'])/'models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3'
    m,processor,info=Q.load_qwen(cfg,model_id=str(model_path),max_pixels=Q.GLOBAL_MAX_PIXELS,min_pixels=Q.MIN_PIXELS)
    e=Enhancer(cfg).to('cuda').eval()
    st=torch.load(checkpoint(paths,'B_NB06'),map_location='cpu',weights_only=False)
    assert st['arm']=='no_psu' and st['step']==300
    e.load_state_dict(st['modules']['enhancer'],strict=True);e.requires_grad_(False)
    im=blur_image(Image.open(a.image).convert('RGB'),2)
    if a.box is None:raise ValueError('Provide a verified bbox or use the shared live-grounding demo. A manual bbox is not a selector benchmark.')
    box=expand_bbox(a.box,im.size,.2);roi=im.crop(tuple(map(int,box)))
    rows=[]
    with torch.inference_mode():
        rows.append(dict(arm='global_roi',**Q.generate_answer(m,processor,im,a.question,cfg,roi_image=roi,guard=info['guard'])))
        with Q.EnhancedROIHook(Q.get_visual(m),e,roi_index=1):
            rows.append(dict(arm='global_roi_enhanced',**Q.generate_answer(m,processor,im,a.question,cfg,roi_image=roi,guard=info['guard'])))
    assert all(not v.requires_grad for v in m.parameters())
    result=dict(question=a.question,box=box,rows=rows,scope='manual ROI inference; use archived manifests for benchmark reproduction')
    print(json.dumps(result,ensure_ascii=False,indent=2,default=str))
    if a.output:Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str),encoding='utf8')
if __name__=='__main__':main()
