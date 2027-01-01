"""Portable single-image inference, using the archived main Qwen/S1 modules."""
from pathlib import Path
import sys,json,argparse
from contextlib import nullcontext
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.configuration import read_paths,checkpoint
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--paths');ap.add_argument('--image',required=True);ap.add_argument('--question',required=True)
    ap.add_argument('--arm',choices=['A0','S1a','S1b','A1','A2'],default='S1b')
    ap.add_argument('--condition',choices=['CLEAN','LR4','BLUR'],default='LR4');ap.add_argument('--output')
    args=ap.parse_args();paths=read_paths(args.paths)
    source=ROOT/'LR4/src/snapshots/Q-LRG-Robust-Scene-Text-VQA'
    sys.path.insert(0,str(source))
    import torch
    from PIL import Image,ImageFilter
    from qlrg.qwen_wrapper import Qwen
    from qlrg.s1_run import make_adapter
    from qlrg.grid_alignment import image_grid
    config=json.loads((ROOT/'LR4/configs/model_qwen.json').read_text())
    recipe=json.loads((ROOT/'LR4/configs/s1b_11305.json').read_text())
    m=Qwen(config,paths['hf_hub']);net=make_adapter(m,args.arm,recipe)
    if net is not None:
        state=torch.load(checkpoint(paths,'A_'+args.arm),map_location='cpu',weights_only=True)
        assert state['arm']==args.arm
        net.load_state_dict(state['adapter'],strict=True);net.eval().requires_grad_(False)
    im=Image.open(args.image).convert('RGB')
    if args.condition=='LR4':
        size=im.size;im=im.resize((max(1,size[0]//4),max(1,size[1]//4)),Image.Resampling.BICUBIC).resize(size,Image.Resampling.BICUBIC)
    elif args.condition=='BLUR':im=im.filter(ImageFilter.GaussianBlur(2))
    with torch.inference_mode():
        b=m.prepare(im,args.question);f=m.encode(b)
        if args.arm not in ['A0','A2']:f=net(f,image_grid(b['image_grid_thw'][0].tolist()))[0].to(m.dtype)
        with net.attached() if args.arm=='A2' else nullcontext():out=m.generate(b,f)
    assert not any(p.requires_grad for p in m.model.parameters())
    result=dict(arm=args.arm,condition=args.condition,question=args.question,visual_tokens=len(f),**out)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if args.output:Path(args.output).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':main()
