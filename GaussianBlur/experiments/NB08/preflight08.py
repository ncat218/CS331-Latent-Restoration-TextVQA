"""CPU-only preflight; no model inference or training on the login node."""
from pathlib import Path
import hashlib
import json
import sys
import torch

project = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook08_h200')
run = project / 'runs/run_20261128_h200_v1'
inp = run / 'input'
sys.path.insert(0, str(project / 'source'))
from src import checkpoint as CK, train_llm as TL, train_data as TD
from src.architecture08 import build_variant
from src.config import get_config
from src.data_textocr import load_textocr
from src.manifest import load_manifest

cfg = get_config()
assert TL.llm_config_hash(cfg) == '8f6e2cb52947fb61'
state = CK.load_ckpt(str(inp / 'nb06/no_psu_last.pt'), TL.llm_config_hash(cfg))
assert state['step'] == 800 and state['arm'] == 'no_psu'
train = json.loads((inp / 'nb06/train_manifest.json').read_text())
hold = json.loads((inp / 'nb06/holdout_manifest.json').read_text())
history = [json.loads(x) for x in (inp / 'nb06/train_log.jsonl').read_text().splitlines()]
assert len(history) == 800 and len(hold['entries']) == 150
images = Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
pool = [(str(i), int(j)) for i, j in train['pool']]
assert all((images / f'{i}.jpg').is_file() for i, _ in pool)
words, sizes = load_textocr('train', ann_path=str(inp / 'textocr_train.json'), return_sizes=True)
paths = {i: str(images / f'{i}.jpg') for i, _ in pool}
base = TD.TrainCropDataset(pool, words, paths, cfg, None, train['area_params'],
                           'stream', False, False, False)
ds = TL.LLMCropDataset(base, cfg, with_clean=False, with_target=True)
assert [ds[i].key for i in range(8)] == history[0]['sample_keys']
selection = json.loads((inp / 'recognition_selection.json').read_text())
eval_manifest = load_manifest(str(inp / 'nb06/evaluation_manifest.json'))
assert len(selection['entries']) == 200 and len(eval_manifest.entries) == 1000
assert (inp / 'nb06/evaluation_manifest.json').read_bytes() == (inp / 'nb04_evaluation_manifest.json').read_bytes()

def hash_state(model):
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode()); h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()

fresh = hash_state(build_variant(cfg, 'full'))
print(json.dumps({'torch': torch.__version__, 'historical_initial_hash': state['initial_hash'],
                  'fresh_initial_hash': fresh, 'train_pool': len(pool),
                  'holdout': len(hold['entries']), 'recognition': len(selection['entries']),
                  'textvqa': len(eval_manifest.entries), 'sample_order_first_batch': 'match'}, indent=2))
assert fresh != state['initial_hash']
