"""Create a fresh Danh project with read-only NB06/09 references only."""
from pathlib import Path
import hashlib
import shutil

project=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook12_h200')
old07=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook07_h200')
old08=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook08_h200')
old09=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook09_h200')
assert project.resolve().is_relative_to(Path('/datastore/dungmt/textvqa/Danh'))
source=project/'source/src'
if not source.exists():shutil.copytree(old07/'source/src',source,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
mapping={
 'nb06/no_psu_last.pt':old08/'runs/run_20261128_h200_v1/input/nb06/no_psu_last.pt',
 'nb06/no_psu_best.pt':old08/'runs/run_20261128_h200_v1/input/nb06/no_psu_best.pt',
 'nb06/train_manifest.json':old08/'runs/run_20261128_h200_v1/input/nb06/train_manifest.json',
 'nb06/holdout_manifest.json':old08/'runs/run_20261128_h200_v1/input/nb06/holdout_manifest.json',
 'nb06/train_log.jsonl':old08/'runs/run_20261128_h200_v1/input/nb06/train_log.jsonl',
 'textocr_train.json':old07/'runs/run_20261128_h200_v1/input/datasets/textocr/TextOCR_0.1_train.json',
 'textocr_val.json':old07/'runs/run_20261128_h200_v1/input/datasets/textocr/TextOCR_0.1_val.json',
 'evaluation_manifest.json':old09/'input/evaluation_manifest.json',
 'recognition_selection.json':old09/'input/recognition_selection.json',
 'nb09_run_lock.json':old09/'work/run_lock.json',
 'nb09_textvqa_predictions.jsonl':old09/'work/textvqa_predictions.jsonl',
 'nb09_recognition_predictions.jsonl':old09/'work/recognition_predictions.jsonl',
}
for name,origin in mapping.items():
    assert origin.is_file(),origin
    destination=project/'input'/name
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.is_symlink():assert destination.resolve()==origin.resolve()
    else:
        assert not destination.exists(),destination
        destination.symlink_to(origin)
assert hashlib.sha256((project/'input/nb06/no_psu_best.pt').read_bytes()).hexdigest()=='57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54'
(project/'work').mkdir(exist_ok=True)
(project/'logs').mkdir(exist_ok=True)
print('NB12_INPUTS_READY')
