"""Hồi quy task 1.25: file fallback do chính pipeline sinh ra bị nhận nhầm là ROI Vision-RL2 nên rerun bị bỏ qua.

Dùng dữ liệu thật của lần chạy Kaggle đầu (output/nb00: 887 ROI, 113 lỗi, cohort 1000 id) dựng thành "ổ đĩa giả"
(``/kaggle/input`` giả chứa output phiên trước, ``/kaggle/working`` giả) và CHẠY CÁC CELL THẬT của notebook 00
với grounder giả (không GPU). Test tự skip nếu không có output thật; test đơn vị phía dưới không cần.
"""
import contextlib
import io
import json
import math
import os
import sys
import zipfile
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import data_audit, data_textvqa, manifest as man, roi_gen  # noqa: E402
from src.config import get_config  # noqa: E402

REAL = os.path.join(os.path.dirname(ROOT), "output", "nb00")
NB_PATH = os.path.join(ROOT, "00_setup_and_data_audit.ipynb")
PREV = ("roi_artifact_fallback_qwen3b.json", "roi_failures_fallback_qwen3b.json", "cohort_question_ids.json")
N_REFUSE = 5


# ------------------------------------------------------------------ dữ liệu thật + đĩa giả
def _real(name):
    with open(os.path.join(REAL, name), encoding="utf-8") as f:
        return json.load(f)


def _have_real():
    return all(os.path.isfile(os.path.join(REAL, n)) for n in PREV)


needs_real = pytest.mark.skipif(not _have_real(), reason="không có output thật của lần chạy Kaggle đầu")


@pytest.fixture(scope="module")
def disk(tmp_path_factory):
    """Đĩa giả dùng chung (chỉ đọc): input có dataset TextOCR giả + output phiên trước đính kèm."""
    if not _have_real():
        pytest.skip("không có output thật")
    base = tmp_path_factory.mktemp("kaggle")
    inp, work_src = base / "input", base / "work_src"
    cohort = sorted(_real("cohort_question_ids.json")["question_ids"])
    art, fail = _real("roi_artifact_fallback_qwen3b.json"), _real("roi_failures_fallback_qwen3b.json")
    imgdir = inp / "datasets" / "robikscube" / "textocr-text-extraction-from-images-dataset" / "train_val_images" / "train_images"
    imgdir.mkdir(parents=True)
    rows = []
    for q in cohort:
        w, h = 640, 480
        if str(q) in art:
            x2, y2 = art[str(q)]["bbox"][2:]
            w, h = max(w, math.ceil(x2) + 20), max(h, math.ceil(y2) + 20)
        Image.new("RGB", (w, h), (120, 130, 140)).save(imgdir / f"img{q}.jpg", quality=50)
        rows.append({"question_id": q, "image_id": f"img{q}", "question": f"what is written on item {q}?",
                     "answers": ["a"] * 10, "image_width": w, "image_height": h})
    extra = [{"question_id": 900000 + i, "image_id": f"img{cohort[i]}", "question": f"extra {900000 + i}?",
              "answers": ["a"] * 10} for i in range(200)]   # val lớn hơn cohort: chọn theo seed sẽ KHÁC cohort đã lưu
    work_src.mkdir()
    (work_src / "TextVQA_0.5.1_val.json").write_text(json.dumps({"data": rows + extra}))
    (work_src / "TextVQA_0.5.1_train.json").write_text(json.dumps({"data": []}))
    prev = inp / "notebooks" / "someuser" / "nb00-output"     # layout Kaggle mới cho output notebook được attach
    prev.mkdir(parents=True)
    for n in PREV:
        (prev / n).write_bytes(open(os.path.join(REAL, n), "rb").read())
    (prev / "manifest.json").write_bytes(open(os.path.join(REAL, "manifest.json"), "rb").read())
    return SimpleNamespace(base=base, input=inp, work_src=work_src, cohort=cohort, art=art, fail=fail, rows=rows)


class FakeGrounder:
    info = {"vram": "fake"}

    def __init__(self, refuse):
        self.refuse, self.calls = set(refuse), []

    def __call__(self, image, question):
        qid = int(question.split()[-1].rstrip("?"))
        self.calls.append(qid)
        if qid in self.refuse:
            return "There are none.", image.size, {"nonfinite_scores": False}
        return '[{"bbox_2d": [10, 10, 200, 100]}]', image.size, {"nonfinite_scores": False, "vision_nonfinite": False}


def _run_notebook(disk, tmp_path, monkeypatch, cuda=True, cell_ids=None, with_prev=True):
    """Chạy các cell thật của notebook trên đĩa giả; trả (namespace, stdout, grounder, work_dir)."""
    import nbformat

    work = tmp_path / "work"
    work.mkdir()
    for f in disk.work_src.iterdir():
        (work / f.name).write_bytes(f.read_bytes())
    inp = disk.input
    if not with_prev:
        inp = tmp_path / "input_noprev"
        os.makedirs(inp / "datasets", exist_ok=True)
        import shutil
        shutil.copytree(disk.input / "datasets", inp / "datasets", dirs_exist_ok=True)
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(data_textvqa, "DEFAULT_ROOT", str(inp))
    monkeypatch.setattr(data_textvqa, "DEFAULT_WORK_ROOT", str(work))
    monkeypatch.setenv("VIZ_WORK", str(work))
    monkeypatch.setenv("VIZ_INPUT", str(inp))
    refuse = [int(k) for k in sorted(disk.fail, key=int)[:N_REFUSE]]
    fake = FakeGrounder(refuse)
    monkeypatch.setattr(roi_gen, "load_qwen_grounder", lambda cfg, **kw: fake)
    cfg = get_config()
    cfg.paths.work_root, cfg.paths.input_root = str(work), str(inp)
    nb = nbformat.read(NB_PATH, as_version=4)
    src = {c["id"]: c.source for c in nb.cells}
    ns = {"__name__": "nb00_test", "WORK_ROOT": str(work), "INPUT_ROOT": str(inp)}
    out = io.StringIO()
    order = cell_ids or ["c01", "c03", "c05c", "c07", "c12c", "c12e", "c12g", "c14", "c20", "c22", "c24"]
    with contextlib.redirect_stdout(out):
        for cid in order:
            if cid == "c03":
                ns["get_config"] = lambda: cfg
            exec(compile(src[cid], f"<cell {cid}>", "exec"), ns)
            if cid == "c03":
                ns["RUN"]["cuda"] = cuda
                ns["WORDS"] = None
            if cid == "c01":
                ns["get_config"] = lambda: cfg
                assert ns["HELPERS_OK"], out.getvalue()[-500:]
    return ns, out.getvalue(), fake, work


# ------------------------------------------------------------------ kịch bản chính: Run All với output phiên trước
@needs_real
def test_run_all_with_previous_output_resumes_reruns_and_builds_1000_manifest(disk, tmp_path, monkeypatch):
    ns, text, fake, work = _run_notebook(disk, tmp_path, monkeypatch)
    failed_ids = {int(k) for k in disk.fail}

    # (1) file của chính pipeline KHÔNG bị nhận là Vision-RL2; lý do được in
    assert ns["ROI_FILES"] == [] and ns["RUN"]["roi_files"] == 0
    assert "ROI Vision-RL2 được chọn: 0 file" in text and "[RESUME]" in text
    assert ns["LEGACY"]["resume_files"]["roi_artifact_fallback_qwen3b.json"]
    # (2) COHORT_IDS được đặt, đúng bằng cohort đã lưu (dù chọn theo seed trên val lớn hơn sẽ khác)
    assert ns["COHORT_IDS"] == disk.cohort
    assert ns["COHORT_INFO"]["source"].endswith("cohort_question_ids.json") and not ns["COHORT_INFO"]["seed_selection_matches"]
    assert "Resume từ phiên trước" in text
    # (3) rerun được gọi, CHỈ cho 113 id lỗi; 887 ROI cũ không bị đụng
    assert set(fake.calls) == failed_ids and len(fake.calls) == 113
    art = json.load(open(work / "roi_artifact_fallback_qwen3b.json", encoding="utf-8"))
    assert len(art) == 887 + 113 - N_REFUSE
    assert all(art[k]["bbox"] == v["bbox"] for k, v in disk.art.items())
    assert (work / "roi_failures_fallback_qwen3b.before_rerun.json").is_file()
    assert len(json.load(open(work / "roi_failures_fallback_qwen3b.before_rerun.json", encoding="utf-8"))) == 113
    # (4) quy tắc toàn ảnh + ROI cuối
    assert len(ns["FINAL_ROI"]) == 1000 and ns["RUN"]["roi_full_image"] == N_REFUSE and ns["RUN"]["roi_pending"] == 0
    assert "Tóm tắt trước/sau" in text            # cell before/after vẫn chạy
    # (5) manifest 1000 entry, cohort giống hệt, roi_source đúng
    assert (work / "manifest.json").is_file(), text[-1500:]
    m = man.load_manifest(str(work / "manifest.json"))
    assert len(m.entries) == 1000 and not m.excluded
    assert sorted(e.question_id for e in m.entries) == disk.cohort
    assert {e.roi_source for e in m.entries} == {"fallback_qwen3b_grounding"}
    assert sum(e.roi_fallback == "full_image" for e in m.entries) == N_REFUSE
    assert "ASSERT OK" in text and "ROI missing" not in text
    # (6) cell trực quan hoá inline vẫn chạy trên kết quả này
    assert ns["ROI_VIZ"] is not None and ns["ROI_VIZ"]["n_real"] == 1000 - N_REFUSE
    # (7) todo không báo sai textvqa_train; không còn báo "Chưa có ROI"
    summary = json.load(open(work / "notebook00_summary.json", encoding="utf-8"))
    assert not any("textvqa_train" in t for t in summary["todo"])
    assert not any(t.startswith("Chưa có ROI") for t in summary["todo"])
    assert summary["run"]["roi_final"] == 1000
    # (8) zip chứa đủ các file ROI
    names = set(zipfile.ZipFile(work / "notebook00_results.zip").namelist())
    assert {"roi_artifact_fallback_qwen3b.json", "roi_failures_fallback_qwen3b.json",
            "roi_failures_fallback_qwen3b.before_rerun.json", "roi_final_fallback_qwen3b.json",
            "cohort_question_ids.json", "manifest.json"} <= names


@needs_real
def test_second_run_is_idempotent_no_new_grounder_calls(disk, tmp_path, monkeypatch):
    """Chạy lại với output của lần Run All trên attach làm input: không gọi lại model."""
    first = tmp_path / "first"
    first.mkdir()
    ns, _t, fake, work = _run_notebook(disk, first, monkeypatch)
    assert len(fake.calls) == 113
    inp2 = tmp_path / "input2"
    (inp2 / "datasets").mkdir(parents=True)
    import shutil
    shutil.copytree(disk.input / "datasets", inp2 / "datasets", dirs_exist_ok=True)
    prev = inp2 / "notebooks" / "u" / "run1"
    prev.mkdir(parents=True)
    for f in work.iterdir():
        if f.is_file() and f.suffix == ".json" and not f.name.startswith("TextVQA"):
            shutil.copy(f, prev / f.name)
    disk2 = SimpleNamespace(**{**vars(disk), "input": inp2})
    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    ns2, text2, fake2, work2 = _run_notebook(disk2, tmp2, monkeypatch, cell_ids=["c01", "c03", "c05c", "c07", "c12c", "c12e", "c14"])
    assert fake2.calls == []
    assert len(ns2["FINAL_ROI"]) == 1000 and ns2["MANIFEST"] is not None and len(ns2["MANIFEST"].entries) == 1000


# ------------------------------------------------------------------ guard "ROI missing"
@needs_real
def test_roi_missing_guard_fires_when_rerun_did_not_run(disk, tmp_path, monkeypatch):
    ns, text, fake, work = _run_notebook(disk, tmp_path, monkeypatch, cuda=False,
                                         cell_ids=["c01", "c03", "c05c", "c07", "c12c", "c12e", "c14"])
    assert fake.calls == []                           # không GPU: không rerun
    assert ns["COHORT_IDS"] == disk.cohort            # nhưng cohort vẫn được đặt
    assert ns["MANIFEST"] is None and not (work / "manifest.json").exists()
    assert "Manifest sắp LOẠI 113 question_id với lý do 'ROI missing'" in text
    assert "rerun ROI (cell 6c) CHƯA CHẠY" in text
    assert "CẢNH BÁO: còn 113 id CHƯA có ROI" in text


@needs_real
def test_without_previous_output_cohort_is_chosen_by_seed(disk, tmp_path, monkeypatch):
    ns, text, fake, work = _run_notebook(disk, tmp_path, monkeypatch, cuda=False, with_prev=False,
                                         cell_ids=["c01", "c03", "c05c", "c07", "c12c"])
    assert ns["COHORT_INFO"]["source"] == "seed" and len(ns["COHORT_IDS"]) == 1000
    assert ns["COHORT_IDS"] == man.select_question_ids([r["question_id"] for r in disk.rows] + list(range(900000, 900200)), 1337, 1000)
    assert json.load(open(work / "cohort_question_ids.json"))["question_ids"] == ns["COHORT_IDS"]


# ------------------------------------------------------------------ đơn vị: data_audit
def _touch(p, text="{}"):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)
    return str(p)


def test_pipeline_files_under_fake_kaggle_input_are_not_vision_rl2(tmp_path):
    inp = tmp_path / "kaggle" / "input"
    names = ["roi_artifact_fallback_qwen3b.json", "roi_failures_fallback_qwen3b.json", "roi_final_fallback_qwen3b.json",
             "roi_failures_fallback_qwen3b.before_rerun.json", "manifest.json", "cohort_question_ids.json",
             "roi_artifact_fallback_qwen3b_v2.json"]
    for n in names:
        _touch(inp / "notebooks" / "me" / "nb00-output" / n)
    rep = data_audit.find_legacy_artifacts(str(inp))
    assert rep["roi_artifacts"] == []
    assert all(d["decision"] == "resume_source" for d in rep["roi_decisions"])
    assert len(rep["resume_files"]["roi_artifact_fallback_qwen3b.json"]) == 1
    assert any(i["item"].startswith("ROI artifacts Vision-RL2")
               for i in data_audit.upload_checklist({"scan": {"datasets": {}}, "legacy": rep}))


def test_explicit_vision_rl2_markers_are_selected_with_reason(tmp_path):
    inp = tmp_path / "input"
    a = _touch(inp / "vision-rl2-rois" / "rois.json")
    b = _touch(inp / "x" / "VisionRL2_roi.jsonl")
    _touch(inp / "x" / "my_roi_notes.json")                       # có 'roi' nhưng không có dấu hiệu
    _touch(inp / "vision-rl2-rois" / "manifest.json")             # file pipeline nằm trong thư mục Vision-RL2
    rep = data_audit.find_legacy_artifacts(str(inp))
    assert sorted(rep["roi_artifacts"]) == sorted([a, b])
    lines = "\n".join(data_audit.describe_roi_decisions(rep))
    assert "chứa dấu hiệu tường minh" in lines and "[BỎ QUA]" in lines and "my_roi_notes.json" in lines
    assert any(d["decision"] == "resume_source" and d["path"].endswith("manifest.json") for d in rep["roi_decisions"])


def test_reconcile_textvqa_train_only_with_both_evidences():
    scan = {"found": True, "datasets": {"textvqa_train": [], "textocr": [{"name": "o"}], "str": [], "synthetic_degraded_crops": []},
            "missing": ["textvqa_train", "str", "synthetic_degraded_crops"], "message": "x"}
    s = data_audit.reconcile_textvqa_train(json.loads(json.dumps(scan)), ["val"], True)       # thiếu train JSON
    assert "textvqa_train" in s["missing"]
    s = data_audit.reconcile_textvqa_train(json.loads(json.dumps(scan)), ["train", "val"], False)  # thiếu ảnh
    assert "textvqa_train" in s["missing"]
    s = data_audit.reconcile_textvqa_train(json.loads(json.dumps(scan)), ["train", "val"], True)
    assert "textvqa_train" not in s["missing"] and s["datasets"]["textvqa_train"][0]["inferred"]
    items = {i["item"] for i in data_audit.upload_checklist({"scan": s, "legacy": {}})}
    assert not any(i.startswith("TextVQA train") for i in items)


def test_scan_finds_images_in_wrapped_dataset_dir(tmp_path):
    inp, work = tmp_path / "input", tmp_path / "work"
    d = inp / "datasets" / "robikscube" / "textocr-text-extraction-from-images-dataset" / "archive"
    os.makedirs(d / "train_val_images" / "train_images")
    Image.new("RGB", (4, 4)).save(d / "train_val_images" / "train_images" / "a.jpg")
    work.mkdir()
    (work / "TextVQA_0.5.1_val.json").write_text("{}")
    rep = data_audit.scan_inputs(str(inp), str(work))
    assert "textvqa_train" not in rep["missing"] and "textocr" not in rep["missing"]


# ------------------------------------------------------------------ đơn vị: cohort, resume, guard
def test_resolve_cohort_prefers_saved_and_rejects_conflicts(tmp_path):
    val = list(range(100, 400))
    work, inp = tmp_path / "w", tmp_path / "i"
    saved = [105, 110, 250, 399]
    _touch(inp / "nb" / "cohort_question_ids.json", json.dumps({"seed": 1, "question_ids": saved}))
    msgs = []
    r = man.resolve_cohort_ids(val, 1337, 4, 2, str(work), str(inp), log=msgs.append)
    assert r["ids"] == saved and not r["seed_selection_matches"] and any("CẢNH BÁO" in m for m in msgs)
    assert json.load(open(work / "cohort_question_ids.json"))["question_ids"] == saved
    _touch(inp / "nb2" / "cohort_question_ids.json", json.dumps({"seed": 1, "question_ids": [105, 110, 250, 398]}))
    with pytest.raises(man.CohortError):
        man.resolve_cohort_ids(val, 1337, 4, 2, str(work), str(inp), log=msgs.append)
    _touch(inp / "nb2" / "cohort_question_ids.json", json.dumps({"seed": 1, "question_ids": saved}))
    with pytest.raises(man.CohortError):      # id ngoài val
        man.resolve_cohort_ids(val[:100], 1337, 4, 2, str(tmp_path / "w2"), str(inp), log=msgs.append)


def test_restore_resume_files_never_overwrites_work_and_picks_fullest(tmp_path):
    inp, work = tmp_path / "in", tmp_path / "work"
    _touch(inp / "a" / "roi_artifact_fallback_qwen3b.json", json.dumps({"1": {}}))
    _touch(inp / "b" / "roi_artifact_fallback_qwen3b.json", json.dumps({"1": {}, "2": {}, "3": {}}))
    _touch(work / "roi_failures_fallback_qwen3b.json", json.dumps({"9": {}}))
    _touch(inp / "a" / "roi_failures_fallback_qwen3b.json", json.dumps({"1": {}, "2": {}}))
    r = roi_gen.restore_resume_files(str(inp), str(work), log=lambda *_: None)
    assert r["roi_artifact_fallback_qwen3b.json"]["n"] == 3 and r["roi_artifact_fallback_qwen3b.json"]["action"] == "copied"
    assert r["roi_failures_fallback_qwen3b.json"]["action"] == "kept_work"
    assert json.load(open(work / "roi_failures_fallback_qwen3b.json")) == {"9": {}}
    assert r["roi_final_fallback_qwen3b.json"]["action"] == "absent"


def test_roi_missing_guard_logic():
    m = man.Manifest(seed=1, size=3, created_at="t", excluded=[{"id": 5, "reason": "ROI missing"}, {"id": 6, "reason": "image file missing"}])
    assert man.roi_missing_guard(m, using_vision_rl2=True) is None
    assert "ROI missing" in man.roi_missing_guard(m, using_vision_rl2=False)
    m.excluded = [{"id": 6, "reason": "image file missing"}]
    assert man.roi_missing_guard(m, using_vision_rl2=False) is None


def test_zip_cell_takes_resume_files_from_input_when_missing_in_work(tmp_path):
    import nbformat

    inp, work = tmp_path / "input", tmp_path / "work"
    work.mkdir()
    for n in ("roi_artifact_fallback_qwen3b.json", "roi_failures_fallback_qwen3b.json", "cohort_question_ids.json"):
        _touch(inp / "notebooks" / "u" / "o" / n, '{"question_ids": [1]}')
    nb = nbformat.read(NB_PATH, as_version=4)
    code = {c["id"]: c.source for c in nb.cells}["c24"]
    ns = {"WORK_ROOT": str(work), "INPUT_ROOT": str(inp)}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(code, "<c24>", "exec"), ns)
    names = set(zipfile.ZipFile(work / "notebook00_results.zip").namelist())
    assert {"roi_artifact_fallback_qwen3b.json", "roi_failures_fallback_qwen3b.json", "cohort_question_ids.json"} <= names


def test_notebook_still_valid_and_rerun_cell_file_in_sync():
    import ast
    import nbformat

    nb = nbformat.read(NB_PATH, as_version=4)
    nbformat.validate(nb)
    for c in nb.cells:
        if c.cell_type == "code":
            ast.parse(c.source)
    cells = {c["id"]: c.source for c in nb.cells}
    assert cells["c12e"].strip() == open(os.path.join(ROOT, "cells", "rerun_roi_cell.py"), encoding="utf-8").read().strip()
    assert "roi_gen.restore_resume_files" in cells["c12e"] and "resolve_cohort_ids" in cells["c12c"]


def test_build_manifest_uses_explicit_cohort_ids(tmp_path):
    samples = []
    for q in range(10, 30):
        p = tmp_path / f"{q}.jpg"
        Image.new("RGB", (100, 80)).save(p)
        samples.append(SimpleNamespace(question_id=q, image_path=str(p), question="q", image_id=f"i{q}",
                                       answers=["a"] * 10, width=100, height=80))
    lookup = {q: {"bbox": [5, 5, 50, 50], "source": roi_gen.ROI_SOURCE} for q in range(10, 30)}
    cohort = [11, 13, 17, 19]
    m = man.build_manifest(1, 4, samples=samples, roi_lookup=lookup, cohort_ids=cohort)
    assert [e.question_id for e in m.entries] == cohort
    with pytest.raises(ValueError):
        man.build_manifest(1, 5, samples=samples, roi_lookup=lookup, cohort_ids=cohort)
