"""Create executable H200 Notebook 11 wrapper; Slurm uses isolated Python processes."""
from pathlib import Path
import nbformat

root=Path(__file__).resolve().parents[2]
out=root/'output/nb11';out.mkdir(parents=True,exist_ok=True)
project='/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook11_h200'
book=nbformat.v4.new_notebook(cells=[
    nbformat.v4.new_markdown_cell('# Notebook 11 — KD-LTR-inspired attention versus polygon distillation\n\n'
        'A: historical OCR-only. B: OCR+token KD. C: B+Qwen teacher-attention Visual Focus. '
        'D: B+TextOCR polygon Visual Focus. This H200 wrapper calls isolated Python processes.'),
    nbformat.v4.new_code_cell(f"from pathlib import Path\nimport subprocess,sys\nPROJECT=Path({project!r})\n"
        "assert (PROJECT/'input/nb06/no_psu_last.pt').is_file()\n"
        "assert (PROJECT/'input/textocr_train.json').is_file()\n"
        "print('Inputs ready')"),
    nbformat.v4.new_markdown_cell('## CPU source and mask geometry preflight'),
    nbformat.v4.new_code_cell("subprocess.run([sys.executable,str(PROJECT/'preflight11.py')],check=True)"),
    nbformat.v4.new_markdown_cell('## Teacher attention, quality, mask diagnostics and fixed loss calibration\n\n'
        'Must pass before main training. Uses actual Qwen eager attention and compares teacher logits to SDPA.'),
    nbformat.v4.new_code_cell("subprocess.run([sys.executable,str(PROJECT/'calibrate11.py')],check=True)"),
    nbformat.v4.new_markdown_cell('## Three resumable 800-update branches'),
    nbformat.v4.new_code_cell("subprocess.run([sys.executable,str(PROJECT/'train11.py')],check=True)"),
    nbformat.v4.new_markdown_cell('## Paired radius-2 OCR and TextVQA evaluation'),
    nbformat.v4.new_code_cell("subprocess.run([sys.executable,str(PROJECT/'eval11.py')],check=True)"),
    nbformat.v4.new_markdown_cell('## Statistics, figures, report and checkpoint archive'),
    nbformat.v4.new_code_cell("subprocess.run([sys.executable,str(PROJECT/'postprocess11.py')],check=True)"),
],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
for cell in book.cells:
    if cell.cell_type=='code':compile(cell.source,'<Notebook11>','exec')
nbformat.validate(book)
nbformat.write(book,out/'11_kdltr_attention_vs_polygon_distillation.ipynb')
print(out/'11_kdltr_attention_vs_polygon_distillation.ipynb')
