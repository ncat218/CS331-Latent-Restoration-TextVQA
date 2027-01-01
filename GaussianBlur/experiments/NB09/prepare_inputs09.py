"""Create a new read-only input view using existing Danh artifacts."""
from pathlib import Path
import hashlib
import shutil

project = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook09_h200')
old07 = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook07_h200')
old08 = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook08_h200')
work07 = old07 / 'runs/run_20261128_h200_v1/work/nb07_no_psu_roi_v2'
input07 = old07 / 'runs/run_20261128_h200_v1/input'
input08 = old08 / 'runs/run_20261128_h200_v1/input'
assert str(project).startswith('/datastore/dungmt/textvqa/Danh/')
source = project / 'source/src'
if not source.exists():
    shutil.copytree(old07 / 'source/src', source, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
for origin, name in (
    (work07 / 'evaluation_manifest.json', 'evaluation_manifest.json'),
    (input07 / 'notebooks/nb03/recognition_selection.json', 'recognition_selection.json'),
    (input08 / 'nb06/train_manifest.json', 'train_manifest.json'),
    (input08 / 'notebooks/nb06/checkpoints/no_psu/best.pt', 'no_psu_best.pt'),
    (input07 / 'datasets/textocr/TextOCR_0.1_val.json', 'textocr_val.json'),
    (work07 / 'results/textvqa_predictions.jsonl', 'nb07_textvqa_predictions.jsonl'),
):
    if not origin.exists() and name == 'no_psu_best.pt':
        origin = input08 / 'nb06/no_psu_best.pt'
    assert origin.is_file(), origin
    dest = project / 'input' / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink(): assert dest.resolve() == origin.resolve()
    else:
        assert not dest.exists(), dest
        dest.symlink_to(origin)
expected = '57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54'
h = hashlib.sha256((project / 'input/no_psu_best.pt').read_bytes()).hexdigest()
assert h == expected, h
assert (project / 'input/evaluation_manifest.json').read_bytes() == (input08 / 'nb06/evaluation_manifest.json').read_bytes()
print('INPUT09_READY', h)
