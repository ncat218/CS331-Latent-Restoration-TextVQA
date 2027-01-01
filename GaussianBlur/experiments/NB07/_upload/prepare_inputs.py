"""Create a read-only input view inside Danh for the H200 Notebook 07 job."""
from pathlib import Path
import hashlib
import json
import shutil


PROJECT = Path("/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook07_h200")
RUN = PROJECT / "runs/run_20261128_h200_v1"
DATA = Path("/datastore/dungmt/textvqa/data/benchmark_v1/raw")
SOURCE = PROJECT / "source/src"
ART = PROJECT / "input_artifacts"
INPUT = RUN / "input"
EXPECTED_REF = "57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def link(target, dest):
    assert target.exists(), target
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink():
        assert dest.resolve() == target.resolve(), dest
    elif dest.exists():
        assert sha(dest) == sha(target), dest
    else:
        dest.symlink_to(target)


assert str(PROJECT).startswith("/datastore/dungmt/textvqa/Danh/")
assert SOURCE.is_dir()
assert sha(ART / "nb06/best.pt") == EXPECTED_REF
src_dest = INPUT / "datasets/vqa-src/src"
if src_dest.exists():
    for path in SOURCE.glob("*.py"):
        assert sha(src_dest / path.name) == sha(path), path
else:
    shutil.copytree(SOURCE, src_dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

for split in ("train", "val"):
    link(DATA / f"textocr_0_1_{split}_json/TextOCR_0.1_{split}.json",
         INPUT / f"datasets/textocr/TextOCR_0.1_{split}.json")
    link(DATA / f"textvqa_clean/TextVQA/TextVQA_0.5.1_{split}.json",
         INPUT / f"datasets/textvqa/TextVQA_0.5.1_{split}.json")
link(DATA / "textvqa_clean/TextVQA/train_images", INPUT / "datasets/textvqa/train_images")
for name, rel in {
    "split.json": "nb00/split.json",
    "independent_cohort_manifest.json": "nb04/independent_cohort_manifest.json",
    "recognition_selection.json": "nb03/recognition_selection.json",
}.items():
    link(ART / name, INPUT / "notebooks" / rel)
for rel in ("results/paired_comparison.json", "results/recognition_pair.json",
            "checkpoints/no_psu/best.pt"):
    link(ART / "nb06" / Path(rel).name if rel.startswith("results/") else ART / "nb06/best.pt",
         INPUT / "notebooks/nb06" / rel)

manifest = {"reference_sha256": EXPECTED_REF,
            "source_hashes": {p.name: sha(p) for p in SOURCE.glob("*.py")},
            "input_artifacts": {p.name: sha(p) for p in ART.glob("*.json")},
            "input_root": str(INPUT)}
(RUN / "input_manifest.json").write_text(json.dumps(manifest, indent=2))
print("INPUT_READY", INPUT)
