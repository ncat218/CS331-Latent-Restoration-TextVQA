"""Smoke/unit tests cho task 1.24 (fake model, không GPU, không model thật)."""
import ast
import json
import os
import runpy
import sys
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import data_audit, roi_gen, roi_report  # noqa: E402
from src.config import get_config  # noqa: E402
from src.manifest import (ManifestEntry, assert_same_cohort, build_manifest, entries_with_real_roi,  # noqa: E402
                          load_manifest, manifest_hash, save_manifest)

REAL = os.path.join(os.path.dirname(ROOT), "output", "nb00")


def _cfg(tmp_path):
    cfg = get_config()
    cfg.paths.work_root = str(tmp_path / "work")
    cfg.paths.input_root = str(tmp_path / "input")
    os.makedirs(cfg.paths.work_root, exist_ok=True)
    return cfg


def _img(path, wh=(120, 80), color=(200, 30, 30)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", wh, color).save(path)
    return path


def _q(qid, path, text="what?"):
    return SimpleNamespace(question_id=qid, image_path=path, question=text, image_id=f"im{qid}",
                           answers=["a"] * 10, width=120, height=80)


# ---------------------------------------------------------------- phân loại lỗi
def test_classify_failure_on_real_kaggle_output():
    p = os.path.join(REAL, "roi_failures_fallback_qwen3b.json")
    if not os.path.isfile(p):
        pytest.skip("không có output thật")
    f = json.load(open(p, encoding="utf-8"))
    kinds = {}
    for v in f.values():
        kinds[roi_gen.classify_failure(v)] = kinds.get(roi_gen.classify_failure(v), 0) + 1
    assert kinds == {"degenerate": 94, "refusal": 19}


def test_real_failures_are_not_given_full_image_before_rerun():
    """Mẫu lỗi cũ (chưa chạy lại sau khi sửa) phải ở 'pending', không bị gán toàn ảnh."""
    pa, pf, pc = (os.path.join(REAL, n) for n in
                  ("roi_artifact_fallback_qwen3b.json", "roi_failures_fallback_qwen3b.json", "cohort_question_ids.json"))
    if not all(os.path.isfile(p) for p in (pa, pf, pc)):
        pytest.skip("không có output thật")
    cohort = json.load(open(pc))["question_ids"]
    res = roi_gen.build_final_roi_lookup(cohort, json.load(open(pa)), json.load(open(pf, encoding="utf-8")),
                                         lambda q: (100, 100))
    assert res["n_real"] == 887 and res["n_full_image"] == 0 and len(res["pending"]) == 113


# ---------------------------------------------------------------- generate_rois + fallback
def test_rerun_keeps_existing_roi_and_flags_diag(tmp_path):
    cfg = _cfg(tmp_path)
    ps = [_img(str(tmp_path / f"i{i}.jpg")) for i in range(4)]
    qs = [_q(i, ps[i]) for i in range(4)]
    art = {"0": {"bbox": [1, 1, 50, 50], "source": roi_gen.ROI_SOURCE}}
    fail = {"1": {"reason": "không parse được bbox từ output của model", "raw": "!" * 64},
            "2": {"reason": "không parse được bbox từ output của model", "raw": "There are none."},
            "3": {"reason": "không parse được bbox từ output của model", "raw": "!" * 64}}
    rp, fp = str(tmp_path / "roi.json"), str(tmp_path / "fail.json")
    json.dump(art, open(rp, "w"))
    json.dump(fail, open(fp, "w", encoding="utf-8"))
    calls = []

    def fake(img, question):
        calls.append(question)
        n = len(calls)
        if n == 1:
            return '[{"bbox_2d": [10, 10, 60, 40]}]', (120, 80), {"nonfinite_scores": False, "vision_nonfinite": False}
        if n == 2:
            return "There are none.", (120, 80), {"nonfinite_scores": False}
        return "!" * 64, (120, 80), {"nonfinite_scores": True}

    res = roi_gen.generate_rois(qs[1:], fake, cfg, roi_path=rp, failures_path=fp, retry_failed=True, verbose=False)
    assert len(calls) == 3                                   # id 0 (đã có ROI) không bị đụng tới
    assert res["artifact"]["0"] == art["0"]
    assert res["artifact"]["1"]["bbox"] == [10.0, 10.0, 60.0, 40.0]
    assert res["artifact"]["1"]["diag"]["pipeline"] == roi_gen.PIPELINE_TAG
    assert "1" not in res["failures"]
    assert res["failures"]["2"]["kind"] == "refusal"
    assert res["failures"]["3"]["kind"] == "degenerate" and res["failures"]["3"]["diag"]["nonfinite_scores"]

    sizes = {i: (120, 80) for i in range(4)}
    final = roi_gen.build_final_roi_lookup([0, 1, 2, 3], res["artifact"], res["failures"], sizes.get)
    assert final["n_real"] == 2 and final["n_full_image"] == 2 and not final["pending"]
    assert final["lookup"][2]["bbox"] == [0.0, 0.0, 120.0, 80.0]
    assert final["lookup"][2]["roi_fallback"] == "full_image"
    assert "roi_fallback" not in final["lookup"][1]


def test_exception_and_untagged_failures_are_pending():
    fails = {"1": {"reason": "OutOfMemoryError: x", "raw": "", "kind": "exception", "diag": {"pipeline": roi_gen.PIPELINE_TAG}},
             "2": {"reason": "không parse được bbox", "raw": "There are none."}}
    r = roi_gen.build_final_roi_lookup([1, 2], {}, fails, lambda q: (10, 10))
    assert set(r["pending"]) == {1, 2} and not r["lookup"]


# ---------------------------------------------------------------- manifest
def test_manifest_full_image_flag_roundtrip_and_cohort_assert(tmp_path):
    cfg = _cfg(tmp_path)
    samples = [_q(i, _img(str(tmp_path / f"m{i}.jpg"))) for i in range(10)]
    lookup = {i: {"bbox": [5, 5, 60, 40], "source": roi_gen.ROI_SOURCE} for i in range(10)}
    for s in samples:
        s.question_id = s.question_id + 100
    lookup = {k + 100: v for k, v in lookup.items()}
    ids = sorted(lookup)
    lookup[ids[0]] = {"bbox": [0.0, 0.0, 120.0, 80.0], "source": roi_gen.ROI_SOURCE, "roi_fallback": "full_image"}
    m = build_manifest(1, 10, samples=samples, roi_lookup=lookup)
    assert len(m.entries) == 10 and len(entries_with_real_roi(m)) == 9
    assert m.entries[0].roi_fallback == "full_image" and m.entries[1].roi_fallback is None
    assert_same_cohort(m, ids)
    with pytest.raises(AssertionError):
        assert_same_cohort(m, ids[:-1] + [999])
    p = str(tmp_path / "m.json")
    save_manifest(m, p)
    assert manifest_hash(load_manifest(p)) == manifest_hash(m)
    bad = dict(lookup)
    bad[ids[1]] = {**bad[ids[1]], "roi_fallback": "weird"}
    assert len(build_manifest(1, 10, samples=samples, roi_lookup=bad).excluded) == 1


def test_old_manifest_json_still_loads_with_matching_hash():
    p = os.path.join(REAL, "manifest.json")
    if not os.path.isfile(p):
        pytest.skip("không có output thật")
    m = load_manifest(p)                                   # raise nếu hash không khớp
    assert len(m.entries) == 887 and all(e.roi_fallback is None for e in m.entries)


# ---------------------------------------------------------------- data audit
def test_scan_inputs_new_kaggle_layout_and_working_textvqa_json(tmp_path):
    inp, work = tmp_path / "input", tmp_path / "work"
    base = inp / "datasets" / "robikscube" / "textocr-text-extraction-from-images-dataset"
    _img(str(base / "train_val_images" / "train_images" / "a.jpg"))
    (base / "TextOCR_0.1_train.json").write_text("{}")
    work.mkdir()
    (work / "TextVQA_0.5.1_val.json").write_text("{}")
    rep = data_audit.scan_inputs(str(inp), str(work))
    assert rep["datasets"]["textocr"] and "textocr" not in rep["missing"]
    assert rep["datasets"]["textvqa_train"] and "textvqa_train" not in rep["missing"]
    assert "datasets" not in rep["other"]
    items = {i["item"] for i in data_audit.upload_checklist({"scan": rep, "legacy": {}})}
    assert not any(i.startswith("TextOCR") or i.startswith("TextVQA train") for i in items)
    # không có JSON TextVQA ở working -> vẫn báo thiếu (không báo đủ giả)
    assert "textvqa_train" in data_audit.scan_inputs(str(inp), str(tmp_path / "none"))["missing"]


def test_scan_inputs_old_layout_still_works(tmp_path):
    (tmp_path / "textocr-dataset").mkdir()
    rep = data_audit.scan_inputs(str(tmp_path))
    assert rep["datasets"]["textocr"] and "textvqa_train" in rep["missing"]


# ---------------------------------------------------------------- qwen_wrap
def test_vision_guard_casts_fp16_clamps_and_flags():
    torch = pytest.importorskip("torch")
    from src.qwen_wrap import FP16_MAX, VisionGuard, get_visual

    g = VisionGuard(torch.float16)
    out = g(None, (), torch.tensor([1.0, 7e4, -7e4]))
    assert out.dtype == torch.float16 and torch.isfinite(out).all()
    assert g.clamped and not g.nonfinite and g.max_abs > FP16_MAX
    g.reset()
    out = g(None, (), torch.tensor([1.0, float("nan")]))
    assert g.nonfinite and not g.clamped and out.dtype == torch.float16
    inner = SimpleNamespace(visual="V")
    assert get_visual(SimpleNamespace(model=inner)) == "V" and get_visual(SimpleNamespace(visual="W")) == "W"


def test_guard_hook_works_as_forward_hook_with_fp32_module():
    torch = pytest.importorskip("torch")
    from src.qwen_wrap import VisionGuard

    lin = torch.nn.Linear(4, 4).float()
    guard = VisionGuard(torch.float16)
    lin.register_forward_hook(guard)
    y = lin(torch.ones(2, 4))
    assert y.dtype == torch.float16 and guard.calls == 1


# ---------------------------------------------------------------- report + viz cell + notebook
def test_roi_report_runs_headless(tmp_path):
    cfg = _cfg(tmp_path)
    qs = [_q(i, _img(str(tmp_path / f"r{i}.jpg"))) for i in range(3)]
    before = {str(i): {"reason": "x", "raw": "!" * 64} for i in range(3)}
    art = {"0": {"bbox": [5, 5, 50, 50], "source": roi_gen.ROI_SOURCE, "diag": {"nonfinite_scores": False}}}
    fail = {"1": {"reason": "r", "raw": "There are none.", "kind": "refusal"}}
    final = {0: {"bbox": art["0"]["bbox"]}, 1: {"bbox": [0, 0, 120, 80], "roi_fallback": "full_image"}}
    s = roi_report.summarize_rerun([0, 1, 2], before, art, fail, final)
    assert s["by_original_kind"]["degenerate"] == {"roi_that_moi": 1, "toan_anh": 1, "chua_co_roi": 1}
    assert roi_report.show_rerun_before_after(cfg, qs, before, art, fail, final, show=False) is not None


def test_visualization_cell_end_to_end_on_fake_disk(tmp_path, monkeypatch):
    work, inp = tmp_path / "work", tmp_path / "input"
    imgdir = inp / "datasets" / "o" / "s" / "train_val_images" / "train_images"
    rows, art, fail_before, final = [], {}, {}, {}
    cohort = list(range(1000, 1030))
    for q in cohort:
        iid = f"img{q}"
        _img(str(imgdir / f"{iid}.jpg"), (160, 100))
        rows.append({"question_id": q, "image_id": iid, "question": f"q {q}?", "answers": ["x"] * 9 + ["y"],
                     "image_width": 160, "image_height": 100})
    for q in cohort[:24]:
        art[str(q)] = {"bbox": [20, 20, 90, 60], "source": roi_gen.ROI_SOURCE}
    for q in cohort[24:27]:
        fail_before[str(q)] = {"reason": "r", "raw": "!" * 64}
        final[str(q)] = {"bbox": [0, 0, 160, 100], "roi_fallback": "full_image", "source": roi_gen.ROI_SOURCE}
    for q in cohort[27:]:
        fail_before[str(q)] = {"reason": "r", "raw": "There are none."}
    final.update({k: v for k, v in art.items()})
    work.mkdir()
    (work / "TextVQA_0.5.1_val.json").write_text(json.dumps({"data": rows}))
    (work / "roi_artifact_fallback_qwen3b.json").write_text(json.dumps(art))
    (work / "roi_failures_fallback_qwen3b.json").write_text(json.dumps({k: v for k, v in fail_before.items() if v["raw"][0] == "T"}))
    (work / "roi_failures_fallback_qwen3b.before_rerun.json").write_text(json.dumps(fail_before))
    (work / "roi_final_fallback_qwen3b.json").write_text(json.dumps(final))
    (work / "cohort_question_ids.json").write_text(json.dumps({"seed": 1, "question_ids": cohort}))
    ocr = {"imgs": {f"img{q}": {"width": 160, "height": 100} for q in cohort[:10]},
           "anns": {str(i): {"image_id": f"img{1000 + i}", "bbox": [30, 30, 20, 10], "utf8_string": "w"} for i in range(10)}}
    (inp / "datasets" / "o" / "s" / "TextOCR_0.1_train.json").write_text(json.dumps(ocr))
    monkeypatch.setenv("VIZ_WORK", str(work))
    monkeypatch.setenv("VIZ_INPUT", str(inp))
    g = runpy.run_path(os.path.join(ROOT, "cells", "roi_visualize_cell.py"))
    out = g["ROI_VIZ"]
    assert out["n_real"] == 24 and out["n_shown"] == 20 and len(out["areas"]) == 24


def test_viz_cell_without_textocr_or_final_is_graceful(tmp_path, monkeypatch, capsys):
    work, inp = tmp_path / "work", tmp_path / "input"
    imgdir = inp / "train_images"
    _img(str(imgdir / "a.jpg"))
    work.mkdir()
    (work / "TextVQA_0.5.1_val.json").write_text(json.dumps([{"question_id": 1, "image_id": "a", "question": "q", "answers": ["x"]}]))
    (work / "roi_artifact_fallback_qwen3b.json").write_text(json.dumps({"1": {"bbox": [1, 1, 30, 30], "source": "s"}}))
    monkeypatch.setenv("VIZ_WORK", str(work))
    monkeypatch.setenv("VIZ_INPUT", str(inp))
    g = runpy.run_path(os.path.join(ROOT, "cells", "roi_visualize_cell.py"))
    assert g["ROI_VIZ"]["n_real"] == 1
    assert "TextOCR" in capsys.readouterr().out


def test_notebook_valid_and_all_code_cells_parse():
    import nbformat

    nb = nbformat.read(os.path.join(ROOT, "00_setup_and_data_audit.ipynb"), as_version=4)
    nbformat.validate(nb)
    ids = [c["id"] for c in nb.cells]
    assert len(ids) == len(set(ids))
    for c in nb.cells:
        if c.cell_type == "code":
            ast.parse(c.source)
    order = ids.index
    assert order("c12c") < order("c12e") < order("c12g") < order("c13")
    viz = [c for c in nb.cells if c["id"] == "c12g"][0].source
    assert viz == open(os.path.join(ROOT, "cells", "roi_visualize_cell.py"), encoding="utf-8").read()
