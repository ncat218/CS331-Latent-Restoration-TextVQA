"""Execute Notebook 08 cells with durable stdout under Slurm."""
from pathlib import Path
import traceback
import nbformat

project = Path(__file__).resolve().parent
book = nbformat.read(project / '08_architecture_ablation.ipynb', as_version=4)
nbformat.validate(book)
scope = {'__name__': '__main__'}
for index, cell in enumerate(book.cells):
    if cell.cell_type != 'code': continue
    print('CELL_START', index, flush=True)
    try: exec(compile(cell.source, f'notebook08:cell{index}', 'exec'), scope)
    except BaseException:
        traceback.print_exc()
        print('CELL_FAILED', index, flush=True)
        raise
    print('CELL_DONE', index, flush=True)
