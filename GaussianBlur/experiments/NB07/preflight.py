"""CPU-only audit of the exact Notebook 07 server inputs before Slurm submission."""
from pathlib import Path
import json
import sys


project = Path(__file__).resolve().parent
run = project / "runs/run_20261128_h200_v1"
input_root = run / "input"
sys.path.insert(0, str(input_root / "datasets/vqa-src"))
from src import checkpoint as CK, data_textvqa as DV, train_llm as TL
from src.config import get_config

cfg = get_config()
assert TL.llm_config_hash(cfg) == "8f6e2cb52947fb61"
ref = input_root / "notebooks/nb06/checkpoints/no_psu/best.pt"
state = CK.load_ckpt(str(ref), TL.llm_config_hash(cfg))
assert state["arm"] == "no_psu" and state["step"] == 300 and "psu" not in state["modules"]
images = Path("/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images")
selection = json.loads((input_root / "notebooks/nb03/recognition_selection.json").read_text())
rec_ids = [str(entry[0]) for entry in selection["entries"]]
missing_rec = [image_id for image_id in rec_ids if not (images / f"{image_id}.jpg").is_file()]
split = json.loads((input_root / "notebooks/nb00/split.json").read_text())
train_ids = [str(image_id) for image_id in split["train"]]
present_train = sum((images / f"{image_id}.jpg").is_file() for image_id in train_ids)
cohort = json.loads((input_root / "notebooks/nb04/independent_cohort_manifest.json").read_text())
missing_eval = [e["image_id"] for e in cohort["entries"] if not (images / f'{e["image_id"]}.jpg').is_file()]
train_samples = DV.load_textvqa("train", root=str(input_root))
val_samples = DV.load_textvqa("val", root=str(input_root))
report = {"reference_step": state["step"], "reference_arm": state["arm"],
          "ocr_train_ids": len(train_ids), "ocr_train_images_present": present_train,
          "recognition_crops": len(rec_ids), "recognition_images_missing": missing_rec[:10],
          "evaluation_questions": len(cohort["entries"]), "evaluation_images_missing": missing_eval[:10],
          "textvqa_train_questions": len(train_samples), "textvqa_val_questions": len(val_samples)}
(run / "cpu_preflight.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
assert present_train >= 5000, "Insufficient TextOCR train images for locked split"
assert len(rec_ids) == 200 and not missing_rec
assert len(cohort["entries"]) == 1000 and not missing_eval
assert len(train_samples) >= 1200 and len(val_samples) >= 1000
