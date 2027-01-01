"""Create the locked schedule, config and H200 Notebook 10 wrapper."""
from pathlib import Path
import json
import numpy as np
import nbformat

root = Path(__file__).resolve().parents[2]
out = root / 'output/nb10'
out.mkdir(parents=True, exist_ok=True)
radii = [0]*640 + [1]*1280 + [2]*2560 + [3]*1280 + [4]*640
np.random.default_rng(1010).shuffle(radii)
schedule = {'seed': 1010, 'probabilities': {'0': .1, '1': .2, '2': .4, '3': .2, '4': .1},
            'counts': {'0': 640, '1': 1280, '2': 2560, '3': 1280, '4': 640},
            'radii': radii}
assert len(radii) == 6400
(out / 'training_severity_schedule.json').write_text(json.dumps(schedule, separators=(',', ':')))
config = {'architecture': 'Full Enhancer', 'seed': 1337,
          'severity_seed': 1010, 'updates': 800, 'effective_batch': 8,
          'optimizer': 'AdamW', 'lr': 2e-4, 'weight_decay': .01,
          'warmup_steps': 50, 'grad_clip': 1.0, 'ocr_weight': 1.0,
          'psu_weight': 0.0, 'vqa_weight': 0.0, 'residual_scale': 1.0,
          'residual_cap': .5, 'vision_dtype': 'fp32', 'lm_dtype': 'fp16',
          'selection': 'minimum radius-2 holdout capped macro CER every 100 steps',
          'primary': 'multi step 800 vs Notebook 06 no-PSU last step 800',
          'secondary': 'multi best vs Notebook 06 no-PSU best step 300',
          'evaluation_radii': [0, 1, 2, 3, 4],
          'vqa_cohort': 'Notebook 09 fixed-ROI 1000 questions',
          'recognition_cohort': 'Notebook 09 locked 200 crops'}
(out / 'training_config.json').write_text(json.dumps(config, indent=2))
project = '/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook10_h200'
book = nbformat.v4.new_notebook(cells=[
    nbformat.v4.new_markdown_cell('# Notebook 10 — Multi-severity training\n\n'
        'Full Enhancer trained from matched initialization on a locked Gaussian blur mixture. '
        'All weights and outputs remain in the new Danh experiment directory.'),
    nbformat.v4.new_code_cell(f"from pathlib import Path\nPROJECT=Path({project!r})\n"
        "assert (PROJECT/'input/training_severity_schedule.json').is_file()\n"
        "assert (PROJECT/'input/nb06/no_psu_last.pt').is_file()\n"
        "print('Notebook 10 inputs ready')"),
    nbformat.v4.new_markdown_cell('## Correctness gates and OCR-only training\n\n'
        'The runner validates the exact severity distribution and Notebook 06 sample order, '
        'tests gradient flow at all five radii, resets the probe, then trains for 800 valid updates.'),
    nbformat.v4.new_code_cell("import runpy\nrunpy.run_path(str(PROJECT/'train10.py'),run_name='__main__')"),
    nbformat.v4.new_markdown_cell('## Paired robustness evaluation\n\n'
        'The same 200 OCR crops and 1,000 fixed-ROI TextVQA questions are evaluated at each radius.'),
    nbformat.v4.new_code_cell("runpy.run_path(str(PROJECT/'eval10.py'),run_name='__main__')"),
    nbformat.v4.new_markdown_cell('## Statistical analysis and complete artifact export'),
    nbformat.v4.new_code_cell("runpy.run_path(str(PROJECT/'postprocess10.py'),run_name='__main__')"),
], metadata={'kernelspec': {'display_name':'Python 3','language':'python','name':'python3'}})
for c in book.cells:
    if c.cell_type == 'code': compile(c.source, '<Notebook10>', 'exec')
nbformat.validate(book)
nbformat.write(book, out / '10_multi_severity_training.ipynb')
print(out / '10_multi_severity_training.ipynb')
