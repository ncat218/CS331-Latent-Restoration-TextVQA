"""Execute the locked Notebook 09 code cells under Slurm."""
from pathlib import Path
import traceback
import nbformat

project = Path(__file__).resolve().parent
book = nbformat.read(project / '09_blur_robustness_evaluation.ipynb', as_version=4)
nbformat.validate(book)
scope = {'__name__': '__main__'}
for i, cell in enumerate(book.cells):
    if cell.cell_type != 'code': continue
    print('CELL_START', i, flush=True)
    try: exec(compile(cell.source, f'notebook09:cell{i}', 'exec'), scope)
    except BaseException:
        traceback.print_exc(); print('CELL_FAILED', i, flush=True); raise
    print('CELL_DONE', i, flush=True)
