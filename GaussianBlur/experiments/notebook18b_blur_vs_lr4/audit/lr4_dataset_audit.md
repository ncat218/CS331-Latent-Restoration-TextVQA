# LR4 dataset audit

Tuan's qlrg/data.py generates LR4 on the fly from the clean TextVQA JPG. It does not store a separate LR4 image dataset. The matched experiment uses the same source JPGs and the exact bicubic_control function.

{
  "train_pool_positions": 553112,
  "train_unique_images": 19354,
  "planned_exposures": 6400,
  "exposure_unique_images": 6400,
  "exposure_unique_seed_positions": 6400,
  "dev_crops": 150,
  "dev_images": 150,
  "eval_questions": 1000,
  "eval_images": 1000,
  "missing_train_images": 0,
  "missing_dev_images": 0,
  "missing_eval_images": 0,
  "train_dev_overlap": 0,
  "train_eval_overlap": 0,
  "dev_eval_overlap": 0,
  "pillow_version": "11.3.0",
  "tuan_source_sha256": "7948f7c5ea344f893b3f762fd033966f6b6d306bb8a77857159f1adba511e4d8",
  "nb06_checkpoint_sha256": "57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54",
  "nb06_train_manifest_sha256": "e4e032f6639424a6cdb6b8ccd2782caa4975af987a0edece18545f7e7ad45691",
  "nb06_eval_manifest_sha256": "04e2e6500a7dae826377bcb1a4797cd08981a1fe13a6a50dc4322ae0dce1bfb0"
}
