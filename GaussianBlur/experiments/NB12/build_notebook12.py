"""Notebook 12 as a reproducible H200 orchestration document."""
from pathlib import Path
import nbformat

ROOT=Path(__file__).parents[2]
OUT=ROOT/'output/nb12/12_cam_text_aware_latent_refinement.ipynb'
project='/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook12_h200'
cells=[
 nbformat.v4.new_markdown_cell('# Notebook 12 - CAM-inspired text-aware latent refinement\n\n'
     'A/B/C/D/E0/E/F/G/H/H0 are locked before retrospective TextVQA evaluation. '
     'The notebook uses a new Danh directory and historical Notebook 06/09 inputs. '
     'Read `paper_code_audit.md`, `source_audit.md` and `experiment_plan.md` before execution.'),
 nbformat.v4.new_code_cell(f"from pathlib import Path\nPROJECT=Path('{project}')\nassert PROJECT.is_dir()\nprint(PROJECT)"),
 nbformat.v4.new_markdown_cell('## 1. Source and dataset preflight\n\n'
     'The CPU preflight checks 256 historical crops, TextOCR polygon geometry, synthetic glyphs and actual galleries. '
     'Run as a Slurm CPU job using `preflight12.slurm`; no heavy work on the login node.'),
 nbformat.v4.new_code_cell("import json\nfor name in ('mask_geometry_audit.json','glyph_target_audit.json','glyph_vocabulary.json'):\n    p=PROJECT/'work'/name\n    assert p.is_file()\n    print(name, p.stat().st_size)"),
 nbformat.v4.new_markdown_cell('## 2. Gradient calibration and correctness gates\n\n'
     'The GPU calibration uses training crops only and discards a two-step warm-up copy. '
     'B/C/D share one binary coefficient; E0/E/F/G/H/H0 share one glyph coefficient. '
     'Run `calibrate12.slurm` on an isolated H200 MIG.'),
 nbformat.v4.new_code_cell("cal=json.loads((PROJECT/'work/loss_calibration.json').read_text())\n"
     "gates=json.loads((PROJECT/'work/correctness_checks.json').read_text())\n"
     "assert all(v['shared_aux_gradient_nonzero'] for v in gates.values())\nprint(cal['weights'])"),
 nbformat.v4.new_markdown_cell('## 3. Matched branch training\n\n'
     'Run `train12.slurm` on H200. The script verifies the historical initialization and sample order, '
     'then trains each branch for 800 optimizer updates. `last.pt` has optimizer/RNG for exact resume; '
     'each 100-step milestone and best checkpoint contains model weights. '
     'The optional milestone files are SHA-verified and archived locally before server removal.'),
 nbformat.v4.new_code_cell("arms=('b','c','d','e0','e','f','g','h','h0')\n"
     "for arm in arms:\n    p=PROJECT/'work/checkpoints'/arm/'step_800.pt'\n    print(arm,p.is_file())"),
 nbformat.v4.new_markdown_cell('## 4. Frozen inference and paired evaluation\n\n'
     'Use the exact historical 1,000 fixed-ROI TextVQA questions and 200 OCR crops at radius 2. '
     'No polygon or glyph target is passed to Qwen. `eval12.py` resumes by question and crop ID; '
     '`evaluate_targets12.py` reports holdout mask/glyph diagnostics separately. '
     'The fixed holdout gallery shows model-predicted masks, central-query attention and deformable sampling locations; '
     'the fixed TextVQA gallery shows the first 12 locked question IDs, images, ROIs and predictions.'),
 nbformat.v4.new_code_cell("for name in ('textvqa_predictions.jsonl','recognition_predictions.jsonl',"
     "'mask_metrics.csv','glyph_metrics.csv'):\n    p=PROJECT/'work'/name\n    print(name,p.is_file())"),
 nbformat.v4.new_markdown_cell('## 5. Statistics and export\n\n'
     'The postprocessor computes image-cluster paired confidence intervals and Holm correction for '
     'the locked comparison family. The final full ZIP is assembled only after all trained weights '
     'and locally archived milestones have been transferred and verified.'),
 nbformat.v4.new_code_cell("report=PROJECT/'work/final_report.md'\n"
     "print(report.read_text() if report.exists() else 'Evaluation pending')"),
 nbformat.v4.new_code_cell("for name in ('qualitative_gallery/holdout_predictions/index.html',"
     "'qualitative_gallery/vqa_fixed/index.html'):\n"
     "    path=PROJECT/'work'/name\n    print(name, path.is_file())"),
]
nb=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
    'language_info':{'name':'python'},'experiment':'Notebook 12 CAM-inspired latent refinement'})
OUT.parent.mkdir(parents=True,exist_ok=True)
nbformat.validate(nb)
nbformat.write(nb,OUT)
print(OUT)
