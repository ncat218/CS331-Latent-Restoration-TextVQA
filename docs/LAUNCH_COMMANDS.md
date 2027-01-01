# Launch commands and their scope

Run from the repository root with the reader environment activated and configs/paths.local.json filled. All commands below are manual instructions; none was used to submit a GPU job during export.

```bash
python LR4/scripts/infer.py --image /external/example.jpg --question "What is the name?" --arm S1b --condition LR4
python LR4/scripts/infer.py --image /external/example.jpg --question "What is the name?" --arm A0 --condition LR4
python LR4/scripts/train.py --run-dir /external/runs/s1b-lr4 --domain LR4
python GaussianBlur/scripts/infer.py --image /external/example.jpg --question "What is the name?" --box 10 20 400 300
python demo/start.py --check
python demo/start.py --host 127.0.0.1 --port 7860
```

Inference helper outputs are qualitative, not the original tables. For evaluation use the exact study source and binding linked in EXPERIMENT_INDEX.md. Workflow A's official evaluation source is LR4/src/snapshots/final-tooling-xszFH1L0; fusion is qlrg-s1-crop-81bcfd0; VR/SR is qlrg-restore2/r2. Workflow B evaluations remain in NB14, NB15 and notebook18b. Their original command lines, job scripts and source are archived next to their metadata. Copy to a working directory, update only asset/output paths, and retain the original config. Binding/source guards may require a new explicit binding for a relocated run; do not bypass them and claim it is the original run.

PyTorch/CUDA, model snapshots, trained checkpoints and data must be installed separately. Reader and Vision-RL² selector environments are separate. Instructions for obtaining/checking weights are in CHECKPOINT_MANIFEST.md.
