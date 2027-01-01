# Notebook 09 H200 run

Independent of Notebook 08. Source comes from the completed Notebook 07 server copy; the reference is Notebook 06 `no_psu/best.pt` step 300, SHA-256 `57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54`. The locked 1,000-question ROI manifest exactly matches Notebook 07's file. The 200 recognition crop IDs match Notebook 07's selection.

CPU preflight passed: all image files and ROI boxes exist, 980 real ROIs and 20 full-image fallbacks. GPU correctness gate passed in first allocation `195255`: radius 2 inputs matched the old runner, Qwen was frozen, global visual tokens stayed unchanged and only ROI tokens were enhanced. That allocation was stopped after 89 predictions so the reporting code could be attached to the same Slurm script. Main job `195276` resumes those records by `(radius, arm, question_id)`, performs all remaining inference and calls CPU postprocessing before exiting. Notebook 08 job `195088` runs independently on another H200 MIG allocation.

Server project: `/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook09_h200`.

Monitor from Windows PowerShell:

```powershell
ssh uit 'tail -f /datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook09_h200/logs/nb09-blur-195276.out'
```

Results, figures and ZIP will appear under the server project's `work/` directory. A completed run ends with `NOTEBOOK09_INFERENCE_COMPLETE`, `CELL_DONE 3`, final report text, and a zero Slurm exit code. The evaluation is retrospective and fixes ROIs from radius 2, so it measures feature-enhancer robustness after ROI selection rather than ROI-grounder robustness.
