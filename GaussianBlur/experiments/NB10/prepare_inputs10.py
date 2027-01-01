"""Link immutable Notebook 06 and 09 artifacts into the new Danh project."""
from pathlib import Path
import hashlib
import shutil

project = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook10_h200')
old07 = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook07_h200')
old08 = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook08_h200')
old09 = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook09_h200')
assert str(project).startswith('/datastore/dungmt/textvqa/Danh/')
source = project / 'source/src'
if not source.exists(): shutil.copytree(old07 / 'source/src', source, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
mapping = {
    'nb06/no_psu_last.pt': old08 / 'runs/run_20261128_h200_v1/input/nb06/no_psu_last.pt',
    'nb06/no_psu_best.pt': old08 / 'runs/run_20261128_h200_v1/input/nb06/no_psu_best.pt',
    'nb06/train_manifest.json': old08 / 'runs/run_20261128_h200_v1/input/nb06/train_manifest.json',
    'nb06/holdout_manifest.json': old08 / 'runs/run_20261128_h200_v1/input/nb06/holdout_manifest.json',
    'nb06/train_log.jsonl': old08 / 'runs/run_20261128_h200_v1/input/nb06/train_log.jsonl',
    'textocr_train.json': old07 / 'runs/run_20261128_h200_v1/input/datasets/textocr/TextOCR_0.1_train.json',
    'textocr_val.json': old07 / 'runs/run_20261128_h200_v1/input/datasets/textocr/TextOCR_0.1_val.json',
    'evaluation_manifest.json': old09 / 'input/evaluation_manifest.json',
    'recognition_selection.json': old09 / 'input/recognition_selection.json',
    'nb09_run_lock.json': old09 / 'work/run_lock.json',
    'nb09_textvqa_predictions.jsonl': old09 / 'work/textvqa_predictions.jsonl',
    'nb09_recognition_predictions.jsonl': old09 / 'work/recognition_predictions.jsonl',
}
for name, origin in mapping.items():
    assert origin.is_file(), origin
    dest = project / 'input' / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink(): assert dest.resolve() == origin.resolve()
    else:
        assert not dest.exists(), dest
        dest.symlink_to(origin)
assert hashlib.sha256((project/'input/nb06/no_psu_best.pt').read_bytes()).hexdigest() == '57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54'
assert (project/'input/evaluation_manifest.json').read_bytes() == (old08/'runs/run_20261128_h200_v1/input/nb06/evaluation_manifest.json').read_bytes()
print('INPUT10_READY')
