"""Smoke test: chạy các cell THẬT của 01_baseline_evaluation.ipynb trên ổ đĩa giả (manifest thật nb00_v3, ~10 mẫu,
ảnh trắng đúng kích thước từ bbox, model giả). Không GPU, không ghi vào /kaggle thật."""
import ast
import contextlib
import io
import json
import os
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import qwen_wrap  # noqa: E402
from src.config import get_config  # noqa: E402
from src.manifest import Manifest, load_manifest, save_manifest  # noqa: E402
from test_task_3 import FakeModel, FakeProcessor  # noqa: E402

NB_PATH = os.path.join(ROOT, "01_baseline_evaluation.ipynb")
REAL_MANIFEST = os.path.join(os.path.dirname(ROOT), "output", "nb00_v3", "manifest.json")
needs_real = pytest.mark.skipif(not os.path.isfile(REAL_MANIFEST), reason="không có manifest thật nb00_v3")
ORDER = ["c01", "c03", "c05", "c07", "c09", "c11", "c13", "c15", "c17", "c19", "c21", "c24"]


def test_notebook_valid_and_cells_parse():
    import nbformat
    nb = nbformat.read(NB_PATH, as_version=4)
    nbformat.validate(nb)
    ids = [c["id"] for c in nb.cells]
    assert len(ids) == len(set(ids)) and set(ORDER) <= set(ids)
    for c in nb.cells:
        if c.cell_type == "code":
            ast.parse(c.source)
    src = {c["id"]: c.source for c in nb.cells}
    assert src["c07"].count("mark_results_seen") == 1 and ids.index("c07") < ids.index("c13")  # khoá TRƯỚC khi sinh
    assert "H200" in "".join(c.source for c in nb.cells if c.cell_type == "markdown")


class _SmokeProcessor(FakeProcessor):
    def batch_decode(self, ids, skip_special_tokens=True):
        return ["cat" if len(self.calls[-1][1]) >= 2 else "dog"]  # chỉ Config_C (2 ảnh) đoán đúng


class _SmokeModel(FakeModel):
    def parameters(self):
        return iter(())


@needs_real
def test_run_notebook_cells_end_to_end(tmp_path, monkeypatch):
    import nbformat
    real = load_manifest(REAL_MANIFEST)
    assert len(real.entries) == 1000
    pick = [e for e in real.entries if e.roi_fallback is None][:8] + [e for e in real.entries if e.roi_fallback][:2]
    imgs = tmp_path / "kaggle" / "input" / "datasets" / "u" / "textocr" / "train_val_images" / "train_images"
    imgs.mkdir(parents=True)
    for e in pick:
        e.answers = ["cat"] * 10
        W, H = (int(max(e.roi_bbox_expanded[2], e.roi_bbox_original[2])) + 25,
                int(max(e.roi_bbox_expanded[3], e.roi_bbox_original[3])) + 25)
        if e.roi_fallback:  # full_image: bbox = toàn ảnh
            W, H = int(round(e.roi_bbox_original[2])), int(round(e.roi_bbox_original[3]))
        Image.new("RGB", (W, H), (240, 240, 240)).save(imgs / f"{e.image_id}.jpg")
    prev = tmp_path / "kaggle" / "input" / "notebooks" / "u" / "nb00-output"
    prev.mkdir(parents=True)
    small = Manifest(seed=real.seed, size=len(pick), created_at="t", entries=pick)
    save_manifest(small, str(prev / "manifest.json"))
    (prev / "cohort_question_ids.json").write_text(json.dumps({"seed": 1, "question_ids": [e.question_id for e in pick]}))
    work = tmp_path / "kaggle" / "working"
    work.mkdir()
    inp = tmp_path / "kaggle" / "input"

    proc = _SmokeProcessor()
    monkeypatch.setattr(qwen_wrap, "load_qwen", lambda cfg, **kw: (
        _SmokeModel(), proc, {"vision_param_dtypes": ["fp32"], "lm_param_dtypes": ["fp16"], "vram": {},
                              "guard": qwen_wrap.VisionGuard()}))
    monkeypatch.chdir(ROOT)
    cfg = get_config()
    cfg.paths.work_root, cfg.paths.input_root = str(work), str(inp)
    nb = nbformat.read(NB_PATH, as_version=4)
    src = {c["id"]: c.source for c in nb.cells}
    ns = {"__name__": "nb01_test", "WORK_ROOT": str(work)}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        for cid in ORDER:
            exec(compile(src[cid], f"<cell {cid}>", "exec"), ns)
            if cid == "c01":
                ns["get_config"] = lambda: cfg
    text = out.getvalue()

    for c in "ABC":
        lines = (work / f"preds_{c}.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 10
        r = json.loads(lines[0])
        assert {"question_id", "pred", "raw", "vqa_acc", "n_image_tokens", "latency_s", "nonfinite", "error"} <= set(r)
    assert ns["manifest"].results_seen and load_manifest(str(work / "manifest.json")).results_seen
    res = json.loads((work / "baseline_results.json").read_text(encoding="utf-8"))
    assert res["subsets"]["all"]["n"] == 10 and res["subsets"]["real_roi"]["n"] == 8
    assert res["subsets"]["all"]["accuracy"] == {"A": 0.0, "B": 0.0, "C": 100.0}
    assert res["subsets"]["all"]["exp2_C_minus_B"]["improved"] == 10
    assert (work / "baseline_results.csv").is_file() and (work / "error_analysis.csv").is_file()
    assert list(work.glob("fig01_qualitative_*.png")) and (work / "fig01_baseline_bar.png").is_file()
    names = set(zipfile.ZipFile(work / "notebook01_results.zip").namelist())
    assert {"preds_A.jsonl", "preds_B.jsonl", "preds_C.jsonl", "baseline_results.json", "baseline_results.csv",
            "notebook01_run_info.json", "manifest.json"} <= names
    assert "Manifest ĐÃ KHOÁ" in text
    assert "non-finite generations: 0" in text
    assert "!!! CÓ VẤN ĐỀ" in text  # fake model không chạy hook vision -> vision_unmeasured phải lộ ra
    # Config C nhận 2 ảnh, A/B một ảnh
    assert sorted({len(c[1]) for c in proc.calls}) == [1, 2]
    for sub in ("working", "input", "_helpers"):  # không ghi vào /kaggle (= E:\kaggle trên máy này) thật
        assert not os.path.exists(os.path.abspath("/kaggle/" + sub)), sub

    # resume: chạy lại c13 không sinh thêm dự đoán
    n_calls = len(proc.calls)
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src["c13"], "<cell c13 again>", "exec"), ns)
    assert len(proc.calls) == n_calls
