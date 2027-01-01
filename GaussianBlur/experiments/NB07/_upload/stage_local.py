"""Extract only required Notebook 06 and locked-selection artifacts for upload."""
from pathlib import Path
import hashlib
import json
import shutil
import tarfile
import zipfile


root = Path(__file__).resolve().parents[2]
stage = root / "output/nb07_h200/staging"
stage.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(root / "output/notebook06_results.zip") as archive:
    for member, dest in (
        ("checkpoints/no_psu/best.pt", "nb06/best.pt"),
        ("results/paired_comparison.json", "nb06/paired_comparison.json"),
        ("results/recognition_pair.json", "nb06/recognition_pair.json"),
    ):
        path = stage / dest
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(archive.read(member))
reference_hash = hashlib.sha256((stage / "nb06/best.pt").read_bytes()).hexdigest()
assert reference_hash == "57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54"
for source, name in (
    ("output/nb00_v3/split.json", "split.json"),
    ("output/nb04/independent_cohort_manifest.json", "independent_cohort_manifest.json"),
    ("output/notebook03_results/nb03/recognition_selection.json", "recognition_selection.json"),
):
    shutil.copy2(root / source, stage / name)
with tarfile.open(stage / "source.tar.gz", "w:gz") as archive:
    for path in sorted((root / "kaggle/src").glob("*.py")):
        archive.add(path, arcname=f"src/{path.name}")
print(json.dumps({p.name: p.stat().st_size for p in stage.rglob("*") if p.is_file()}, indent=2))
