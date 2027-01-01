"""Translate the locked Kaggle Notebook 07 into a self-contained H200 job notebook."""
from pathlib import Path

import nbformat


LOCAL_ROOT = Path(__file__).resolve().parents[2]
SERVER_PROJECT = Path("/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook07_h200")
RUN_DIR = SERVER_PROJECT / "runs/run_20261128_h200_v1"
SERVER_INPUT = RUN_DIR / "input"
SERVER_WORKING = RUN_DIR / "work"
SERVER_IMAGES = Path("/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images")
SOURCE = LOCAL_ROOT / "output/nb07/07_joint_ocr_vqa_training_no_psu_roi_v2.ipynb"
DEST = LOCAL_ROOT / "output/nb07_h200/07_joint_ocr_vqa_training_h200.ipynb"


def replace_once(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


book = nbformat.read(SOURCE, as_version=4)
book.cells[0].source = """# Notebook 07 — H200 server job

This is the locked no-PSU Notebook 07 executed under Slurm in the `Danh` workspace. It uses the same Notebook 06 no-PSU reference, fixed TextOCR/TextVQA selections, ROI generator, losses, 300 updates per arm and evaluation cohort. The first server run generates and audits all 1,200 ROIs in a new run directory. A repeated job uses its own cache/checkpoints only when all provenance and run hashes match. All output remains under `Danh`."""

for cell in book.cells:
    if cell.cell_type == "code":
        cell.source = cell.source.replace("/kaggle/input", str(SERVER_INPUT))
        cell.source = cell.source.replace("/kaggle/working", str(SERVER_WORKING))

setup = next(c for c in book.cells if c.cell_type == "code" and "WORK=Path(" in c.source)
setup.source += f"\nSERVER_IMAGES={str(SERVER_IMAGES)!r}\n"

source = next(c for c in book.cells if c.cell_type == "code" and "cfg=get_config()" in c.source)
source.source = replace_once(source.source, "cfg=get_config()",
                             f"cfg=get_config()\ncfg.paths.input_root={str(SERVER_INPUT)!r}\n"
                             f"cfg.paths.work_root={str(SERVER_WORKING)!r}\n"
                             "assert Path(SERVER_IMAGES).is_dir()")

policy = next(c for c in book.cells if c.cell_type == "code" and "REF_SOURCE='completed_notebook06'" in c.source)
policy.source = replace_once(
    policy.source,
    "and (root/'checkpoints'/'original_psu'/'best.pt').is_file() and (root/'checkpoints'/'no_psu'/'best.pt').is_file():",
    "and (root/'checkpoints'/'no_psu'/'best.pt').is_file():",
)

ocr_data = next(c for c in book.cells if c.cell_type == "code" and "image_paths=ER.find_image_paths(train_ids" in c.source)
ocr_data.source = replace_once(ocr_data.source,
                               f"image_paths=ER.find_image_paths(train_ids,'{SERVER_INPUT}')",
                               "image_paths=ER.find_image_paths(train_ids,SERVER_IMAGES)")

roi = next(c for c in book.cells if c.cell_type == "code" and "result=RG.generate_rois(ordered" in c.source)
old = ("prior_roots=[p.parent.parent for p in files('provenance.json') "
       "if p.parent.name=='roi_cache_v2' and p.parent.parent.name=='nb07_no_psu_roi_v2']")
roi.source = replace_once(roi.source, old,
                          "prior_roots=[WORK] if provenance_path.is_file() else []")

training = next(c for c in book.cells if c.cell_type == "code" and "JT.train_arm(" in c.source)
start, end = training.source.index("# Only the same isolated experiment"), training.source.index("MAX_SESSION_SECONDS=")
training.source = (training.source[:start] +
                   "# The trainer resumes only this run's own last.pt after the full run hash check.\n" +
                   training.source[end:])
training.source = training.source.replace("MAX_SESSION_SECONDS=4*3600", "MAX_SESSION_SECONDS=10*3600")

rec = next(c for c in book.cells if c.cell_type == "code" and "rec_paths=ER.find_image_paths(" in c.source)
rec.source = replace_once(rec.source,
                          f"rec_paths=ER.find_image_paths([i for i,_ in fixed],'{SERVER_INPUT}')",
                          "rec_paths=ER.find_image_paths([i for i,_ in fixed],SERVER_IMAGES)")
evaluation = next(c for c in book.cells if c.cell_type == "code" and "eval_paths=ER.find_image_paths(" in c.source)
evaluation.source = replace_once(
    evaluation.source,
    f"eval_paths=ER.find_image_paths([str(e.image_id) for e in EVAL.entries],'{SERVER_INPUT}')",
    "eval_paths=ER.find_image_paths([str(e.image_id) for e in EVAL.entries],SERVER_IMAGES)",
)

for cell in book.cells:
    if cell.cell_type == "code":
        compile(cell.source, "<Notebook 07 H200 cell>", "exec")
nbformat.validate(book)
DEST.parent.mkdir(parents=True, exist_ok=True)
nbformat.write(book, DEST)
print(DEST)
