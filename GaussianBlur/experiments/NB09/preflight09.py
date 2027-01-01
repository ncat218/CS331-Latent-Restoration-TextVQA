"""CPU-only input/ROI audit before the GPU submission."""
from pathlib import Path
import hashlib
import json
import sys
from PIL import Image

project = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook09_h200')
inp = project / 'input'
sys.path.insert(0, str(project / 'source'))
from src import checkpoint as CK, train_llm as TL
from src.config import get_config
from src.manifest import load_manifest, manifest_hash

cfg = get_config()
checkpoint = inp / 'no_psu_best.pt'
h = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
assert h == '57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54'
state = CK.load_ckpt(str(checkpoint), TL.llm_config_hash(cfg))
assert state['step'] == 300 and state['arm'] == 'no_psu' and 'psu' not in state['modules']
manifest = load_manifest(str(inp / 'evaluation_manifest.json'))
assert len(manifest.entries) == 1000
selection = json.loads((inp / 'recognition_selection.json').read_text())
assert len(selection['entries']) == 200
images = Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
fallback = 0
for e in manifest.entries:
    path = images / f'{e.image_id}.jpg'
    assert path.is_file(), path
    with Image.open(path) as im: width, height = im.size
    if e.roi_fallback == 'full_image': fallback += 1
    else:
        x1,y1,x2,y2=e.roi_bbox_expanded
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, e.question_id
for image_id, _ in selection['entries']:
    assert (images / f'{image_id}.jpg').is_file(), image_id
report = {'checkpoint_step': state['step'], 'checkpoint_sha256': h,
          'manifest_content_hash': manifest_hash(manifest),
          'textvqa_questions': len(manifest.entries), 'recognition_crops': len(selection['entries']),
          'full_image_fallbacks': fallback, 'geometry_valid': True}
(project / 'preflight09.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
