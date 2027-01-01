"""Build the H200 execution notebook and locked evaluation configuration."""
from pathlib import Path
import json
import nbformat

root = Path(__file__).resolve().parents[2]
out = root / 'output/nb09'
out.mkdir(parents=True, exist_ok=True)
config = {'radii': [0.0, 1.0, 2.0, 3.0, 4.0], 'questions': 1000,
          'recognition_crops': 200, 'systems': ['raw', 'enhanced'],
          'checkpoint': 'Notebook 06 no_psu/best.pt, step 300',
          'checkpoint_sha256': '57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54',
          'roi_policy': 'fixed coordinates generated at radius 2',
          'blur': 'PIL.ImageFilter.GaussianBlur(radius=r) on full image before crop; r=0 uses unfiltered RGB image',
          'training': False, 'evaluation': 'retrospective locked Notebook 07 cohort'}
(out / 'evaluation_config.json').write_text(json.dumps(config, indent=2))
project = '/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook09_h200'
book = nbformat.v4.new_notebook(cells=[
    nbformat.v4.new_markdown_cell('# Notebook 09 — Cross-severity Gaussian blur robustness\n\n'
        'Inference-only evaluation of the Notebook 06 no-PSU checkpoint. The same 1,000 TextVQA questions, '
        '200 recognition crops, and fixed radius-2 ROI coordinates are used for every radius.'),
    nbformat.v4.new_code_cell(f"from pathlib import Path\nPROJECT=Path({project!r})\n"
        "assert (PROJECT/'input/evaluation_manifest.json').is_file()\n"
        "assert (PROJECT/'input/no_psu_best.pt').is_file()\n"
        "print('Notebook 09 inputs present')"),
    nbformat.v4.new_markdown_cell('## Correctness checks, inference, diagnostics and reporting\n\n'
        'Run under one Slurm H200 allocation. Predictions flush after every sample and resume only if the run hash matches.'),
    nbformat.v4.new_code_cell("import runpy\nrunpy.run_path(str(PROJECT/'eval09.py'),run_name='__main__')"),
], metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
for cell in book.cells:
    if cell.cell_type == 'code': compile(cell.source, '<Notebook09>', 'exec')
nbformat.validate(book)
nbformat.write(book, out / '09_blur_robustness_evaluation.ipynb')
print(out / '09_blur_robustness_evaluation.ipynb')
