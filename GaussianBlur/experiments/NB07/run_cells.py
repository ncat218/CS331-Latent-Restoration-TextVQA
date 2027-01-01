"""Execute a locked notebook cell by cell with durable console logging."""
import os
from pathlib import Path
import sys
import traceback

import nbformat


project = Path(__file__).resolve().parent
run = project / "runs/run_20261128_h200_v1"
notebook = project / "07_joint_ocr_vqa_training_h200.ipynb"
assert str(run).startswith("/datastore/dungmt/textvqa/Danh/")
assert notebook.is_file() and (run / "input_manifest.json").is_file()
book = nbformat.read(notebook, as_version=4)
nbformat.validate(book)
namespace = {"__name__": "__main__"}
for index, cell in enumerate(book.cells):
    if cell.cell_type != "code":
        continue
    print(f"CELL_START {index} {cell.source.splitlines()[0][:110]}", flush=True)
    try:
        exec(compile(cell.source, f"{notebook}:cell{index}", "exec"), namespace)
    except BaseException:
        traceback.print_exc()
        print(f"CELL_FAILED {index}", flush=True)
        raise
    print(f"CELL_DONE {index}", flush=True)
print("NOTEBOOK07_COMPLETE", flush=True)
