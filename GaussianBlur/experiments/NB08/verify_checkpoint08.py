"""Verify a saved step-100 checkpoint can be loaded without a GPU."""
from pathlib import Path
import sys

project = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook08_h200')
sys.path.insert(0, str(project / 'source'))
from src import checkpoint as CK, train_llm as TL
from src.architecture08 import build_variant
from src.config import get_config

cfg = get_config()
path = project / 'runs/run_20261128_h200_v1/work/checkpoints/full/step_100.pt'
state = CK.load_ckpt(str(path), TL.llm_config_hash(cfg))
model = build_variant(cfg, 'full')
model.load_state_dict(state['modules']['enhancer'], strict=True)
assert state['arm'] == 'full' and state['step'] == 100
assert state['run_hash'] and state['optimizers']['main'] and state['scheduler']['main']
print('STEP100_CHECKPOINT_LOAD_OK', state['step'], state['arm'])
