import json
import os
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import roi_gen  # noqa: E402
from src.data_fetch import (DataFetchError, check_textocr, check_textvqa_images,  # noqa: E402
                            fetch_textvqa_annotations, fetch_textvqa_images)
from src.manifest import FALLBACK_QWEN3B_SOURCE, build_manifest, select_question_ids  # noqa: E402


def _fake_download(url, dest):
    with open(dest, "w", encoding="utf-8") as f:
        json.dump({"data": [{"question_id": 1, "image_id": "a", "question": "q", "answers": ["x"] * 10}]}, f)


def test_fetch_offline_raises_with_file_names(tmp_path):
    with pytest.raises(DataFetchError) as ei:
        fetch_textvqa_annotations(str(tmp_path / "w"), str(tmp_path / "in"), internet_check=lambda: False)
    assert "TextVQA_0.5.1_val.json" in str(ei.value) and "Internet" in str(ei.value)


def test_fetch_downloads_then_reuses(tmp_path):
    w = str(tmp_path / "w")
    calls = []

    def dl(url, dest):
        calls.append(url)
        _fake_download(url, dest)

    p = fetch_textvqa_annotations(w, str(tmp_path / "in"), internet_check=lambda: True, downloader=dl)
    assert set(p) == {"val", "train"} and len(calls) == 2
    assert all(os.path.dirname(v) == w for v in p.values())
    fetch_textvqa_annotations(w, str(tmp_path / "in"), internet_check=lambda: False, downloader=dl)
    assert len(calls) == 2  # tái sử dụng, không tải lại


def test_fetch_rejects_corrupt_download(tmp_path):
    def bad(url, dest):
        open(dest, "w").write("not json")

    with pytest.raises(DataFetchError):
        fetch_textvqa_annotations(str(tmp_path / "w"), str(tmp_path / "in"), splits=("val",),
                                  internet_check=lambda: True, downloader=bad)


def test_images_refused_when_disk_small(tmp_path):
    with pytest.raises(DataFetchError) as ei:
        fetch_textvqa_images(str(tmp_path), internet_check=lambda: True, free_gb_fn=lambda p: 3.0,
                             downloader=lambda u, d: pytest.fail("must not download"))
    assert "GB" in str(ei.value)


def test_check_textocr_reports_what_exists(tmp_path):
    d = tmp_path / "archive" / "train_val_images" / "train_images"
    d.mkdir(parents=True)
    (d / "a.jpg").write_bytes(b"x")
    (tmp_path / "archive" / "TextOCR_0.1_train.json").write_text("{}")
    rep = check_textocr(str(tmp_path))
    assert rep["found_train_json"] and rep["n_images_total"] == 1
    assert check_textocr(str(tmp_path / "none"))["json_files"] == []


def test_check_textvqa_images(tmp_path):
    imgs = tmp_path / "train_val_images" / "train_images"
    imgs.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(imgs / "a.jpg")
    vj = tmp_path / "TextVQA_0.5.1_val.json"
    vj.write_text(json.dumps({"data": [{"image_id": "a"}, {"image_id": "b"}]}))
    rep = check_textvqa_images(str(vj), str(tmp_path))
    assert rep["n_present"] == 1 and rep["n_missing"] == 1 and not rep["all_present"]


@pytest.mark.parametrize("text,expected", [
    ('[{"bbox_2d": [10, 20, 110, 220]}]', [10, 20, 110, 220]),
    ('```json\n[{"bbox_2d": [1, 2, 3, 4]}]\n```', [1, 2, 3, 4]),
    ('bbox_2d: [5, 6, 7, 8] trailing', [5, 6, 7, 8]),
    ('(1,2),(30,40)', [1, 2, 30, 40]),
    ('region is [1.5, 2, 3, 4.25]', [1.5, 2, 3, 4.25]),
])
def test_parse_bbox(text, expected):
    assert roi_gen.parse_bbox(text) == expected


def test_parse_bbox_none():
    assert roi_gen.parse_bbox("no box here") is None
    assert roi_gen.parse_bbox("") is None and roi_gen.parse_bbox(None) is None


def test_to_original_pixels_scales_back():
    assert roi_gen.to_original_pixels([10, 10, 50, 20], (100, 50), (200, 100)) == [20, 20, 100, 40]


def _cfg(tmp_path):
    return SimpleNamespace(blur_radius=2.0, paths=SimpleNamespace(work_root=str(tmp_path / "work")))


def _questions(tmp_path, n=4):
    qs = []
    for i in range(n):
        p = tmp_path / f"{i}.jpg"
        Image.new("RGB", (200, 100), (i * 20, 50, 50)).save(p)
        qs.append(SimpleNamespace(question_id=100 + i, image_path=str(p), question="what?"))
    return qs


def test_generate_rois_resume_and_failures(tmp_path):
    cfg, qs = _cfg(tmp_path), _questions(tmp_path)
    seen = []

    def model(img, q):
        seen.append(img.size)
        # model "thấy" ảnh resize 100x50 (một nửa ảnh gốc)
        if len(seen) == 2:
            return "garbage", (100, 50)
        return '[{"bbox_2d": [10, 10, 50, 25]}]', (100, 50)

    r = roi_gen.generate_rois(qs, model, cfg, verbose=False)
    assert r["n_new"] == 3 and r["n_failed_new"] == 1
    art = roi_gen.load_roi_artifact(r["roi_path"])
    assert {k: art[100][k] for k in ("bbox", "source")} == {"bbox": [20.0, 20.0, 100.0, 50.0], "source": FALLBACK_QWEN3B_SOURCE}
    assert len(art) == 3 and len(r["failures"]) == 1  # lỗi được ghi, không thay thế
    # resume: chỉ id đã có bị bỏ qua; id lỗi cũng bỏ qua trừ khi retry_failed
    n_calls = len(seen)
    r2 = roi_gen.generate_rois(qs, model, cfg, verbose=False)
    assert r2["n_new"] == 0 and len(seen) == n_calls
    r3 = roi_gen.generate_rois(qs, lambda i, q: ('[{"bbox_2d": [0, 0, 20, 20]}]', (100, 50)), cfg,
                               retry_failed=True, verbose=False)
    assert r3["n_new"] == 1 and len(roi_gen.load_roi_artifact(r["roi_path"])) == 4


def test_manifest_accepts_fallback_source_and_blur_input(tmp_path):
    qs = _questions(tmp_path, 3)
    samples = [SimpleNamespace(question_id=q.question_id, image_id=str(i), question="q", answers=["a"] * 10,
                               image_path=q.image_path, width=200, height=100) for i, q in enumerate(qs)]
    lookup = {s.question_id: {"bbox": [10, 10, 60, 40], "source": FALLBACK_QWEN3B_SOURCE} for s in samples}
    m = build_manifest(1, 3, samples=samples, roi_lookup=lookup)
    assert len(m.entries) == 3 and {e.roi_source for e in m.entries} == {FALLBACK_QWEN3B_SOURCE}
    lookup[samples[0].question_id]["source"] = "bogus"
    m2 = build_manifest(1, 3, samples=samples, roi_lookup=lookup)
    assert len(m2.entries) == 2 and "invalid roi_source" in m2.excluded[0]["reason"]
    # chọn cohort không phụ thuộc ROI
    assert select_question_ids([s.question_id for s in samples], 1, 2) == select_question_ids(
        [s.question_id for s in samples], 1, 2)
