from pathlib import Path
import os,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
def read_paths(path=None):
    p=Path(path or os.environ.get('CS331_PATHS',ROOT/'configs/paths.local.json'))
    if not p.is_file():raise FileNotFoundError('Copy configs/paths.example.json to configs/paths.local.json and set your local paths')
    raw=json.loads(p.read_text(encoding='utf-8-sig'))
    def expand(x):
        if isinstance(x,str):return os.path.expandvars(os.path.expanduser(x))
        if isinstance(x,dict):return {k:expand(v) for k,v in x.items()}
        return x
    return expand(raw)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def checkpoint(paths,key):
    p=Path(paths['checkpoints'][key])
    if not p.is_file():raise FileNotFoundError(str(p))
    manifest=json.loads((ROOT/'docs/CHECKPOINT_MANIFEST.json').read_text())
    item=next((x for x in manifest if x['id']==key),None)
    if item and item.get('sha256') and sha(p)!=item['sha256']:raise ValueError('Checkpoint checksum mismatch '+key)
    return p
