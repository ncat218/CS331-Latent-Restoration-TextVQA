"""Execute Notebook 10 with cell-level progress logging."""
from pathlib import Path
import traceback
import nbformat

project = Path(__file__).resolve().parent
book = nbformat.read(project/'10_multi_severity_training.ipynb',as_version=4)
nbformat.validate(book)
scope={'__name__':'__main__'}
for index,cell in enumerate(book.cells):
    if cell.cell_type!='code':continue
    print('CELL_START',index,flush=True)
    try:exec(compile(cell.source,f'notebook10:cell{index}','exec'),scope)
    except BaseException:
        traceback.print_exc();print('CELL_FAILED',index,flush=True);raise
    print('CELL_DONE',index,flush=True)
