"""Remove optional intermediate checkpoints after a newer valid checkpoint exists.

The locked training code and required step 0/300/800, best, last files are untouched.
"""
from pathlib import Path
import argparse
import sys
import time

PROJECT = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook11_h200')
assert PROJECT.resolve().is_relative_to(Path('/datastore/dungmt/textvqa/Danh'))
sys.path.insert(0, str(PROJECT/'source'))
from src import checkpoint as CK, train_llm as TL
from src.config import get_config

OPTIONAL = (100, 200, 400, 500, 600, 700)

def sweep():
    cfg = get_config()
    for arm in 'bcd':
        directory = PROJECT/'work/checkpoints'/arm
        for step in OPTIONAL:
            old = directory/f'step_{step}.pt'
            newer = directory/f'step_{step+100}.pt'
            if not old.is_file() or not newer.is_file():
                continue
            state = CK.load_ckpt(str(newer), TL.llm_config_hash(cfg))
            assert state['arm'] == arm and state['step'] == step+100
            old.unlink()
            print('NB11_REMOVED_OPTIONAL_CHECKPOINT', arm, step,
                  'newer_verified', step+100, flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    if args.watch:
        while True:
            sweep()
            time.sleep(15)
    else:
        sweep()
