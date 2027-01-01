"""Read-only dataset links in this experiment's Danh input directory."""
from pathlib import Path

project = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook08_h200')
run = project / 'runs/run_20261128_h200_v1'
old = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook07_h200/runs/run_20261128_h200_v1/input')
input_dir = run / 'input'
assert str(project).startswith('/datastore/dungmt/textvqa/Danh/')
for target, dest in (
    (old / 'datasets/textocr/TextOCR_0.1_train.json', input_dir / 'textocr_train.json'),
    (old / 'datasets/textocr/TextOCR_0.1_val.json', input_dir / 'textocr_val.json'),
    (old / 'datasets/textvqa/TextVQA_0.5.1_val.json', input_dir / 'textvqa_val.json'),
):
    assert target.is_file(), target
    if dest.is_symlink(): assert dest.resolve() == target.resolve()
    else:
        assert not dest.exists(), dest
        dest.symlink_to(target)
print('INPUT_LINKS_READY')
