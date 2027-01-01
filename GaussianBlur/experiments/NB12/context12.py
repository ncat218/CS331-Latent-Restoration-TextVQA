"""Frozen Notebook 06 historical cohort, sample order, and Qwen setup."""
from pathlib import Path
import json
import sys

PROJECT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook12_h200')
INPUT,WORK=PROJECT/'input',PROJECT/'work'
sys.path[:0]=[str(PROJECT/'source'),str(PROJECT)]
from src import checkpoint as CK,qwen_wrap as Q,train_data as TD,train_llm as TL
from src.config import get_config
from src.data_textocr import load_textocr

FONT=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
IMAGE_ROOT=Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')

def load_context(load_model=True):
    cfg=get_config();cfg.paths.input_root,cfg.paths.work_root=str(INPUT),str(WORK)
    assert TL.llm_config_hash(cfg)=='8f6e2cb52947fb61'
    ref=CK.load_ckpt(str(INPUT/'nb06/no_psu_last.pt'),TL.llm_config_hash(cfg))
    assert ref['step']==800 and ref['arm']=='no_psu' and 'psu' not in ref['modules']
    train=json.loads((INPUT/'nb06/train_manifest.json').read_text())
    hold=json.loads((INPUT/'nb06/holdout_manifest.json').read_text())
    history=[json.loads(x) for x in (INPUT/'nb06/train_log.jsonl').read_text().splitlines()]
    assert len(history)==800 and len(hold['entries'])==150
    words,_=load_textocr('train',ann_path=str(INPUT/'textocr_train.json'),return_sizes=True)
    pool=[(str(i),int(j)) for i,j in train['pool']]
    held=[(str(i),int(j)) for i,j in hold['entries']]
    paths={i:str(IMAGE_ROOT/f'{i}.jpg') for i,_ in pool+held}
    assert all(Path(p).is_file() for p in paths.values())
    base=TD.TrainCropDataset(pool,words,paths,cfg,None,train['area_params'],'stream',False,False,False)
    hold_base=TD.TrainCropDataset(held,words,paths,cfg,None,train['area_params'],'fixed',False,False,False)
    if not load_model:
        return locals()
    model,processor,info=Q.load_qwen(cfg,max_pixels=Q.GLOBAL_MAX_PIXELS,min_pixels=Q.MIN_PIXELS)
    model.eval();assert all(not p.requires_grad for p in model.parameters())
    counter=TL.make_counter(processor)
    hold_samples=[TL.attach_target(TL.make_llm_sample(hold_base.render(i),cfg,with_clean=False,with_target=False),counter,cfg)
                  for i in range(150)]
    return locals()

def sample_at(ctx,index):
    cfg=ctx['cfg']
    sample=TL.attach_target(TL.make_llm_sample(ctx['base'].render(index),cfg,with_clean=False,with_target=False),
                            ctx['counter'],cfg)
    assert sample.key==ctx['history'][index//8]['sample_keys'][index%8]
    return sample
