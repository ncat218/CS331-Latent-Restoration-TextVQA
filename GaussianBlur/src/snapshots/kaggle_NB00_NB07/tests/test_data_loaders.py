import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data_textocr import detect_bbox_format, load_textocr  # noqa: E402
from src.data_textvqa import DataNotFoundError, load_answers, load_textvqa  # noqa: E402


def _make(tmp_path):
    d = tmp_path / "textvqa"
    img = d / "train_val_images" / "train_images"
    img.mkdir(parents=True)
    (img / "abc.jpg").write_bytes(b"x")
    rows = [{"question_id": 7, "image_id": "abc", "question": "q?", "answers": ["a"] * 10,
             "image_width": 100, "image_height": 50}]
    (d / "TextVQA_0.5.1_val.json").write_text(json.dumps({"data": rows}))
    o = tmp_path / "ocr"
    o.mkdir()
    ocr = {"imgs": {"abc": {"id": "abc", "width": 100, "height": 50}},
           "anns": {"1": {"image_id": "abc", "bbox": [10, 5, 30, 10], "utf8_string": "hi", "points": [1, 2, 3, 4]},
                    "2": {"image_id": "abc", "bbox": [0, 0, 5, 5], "utf8_string": "."}}}
    (o / "TextOCR_0.1_val.json").write_text(json.dumps(ocr))
    return tmp_path


def test_textvqa_discovery_and_answers(tmp_path):
    root = str(_make(tmp_path))
    s = load_textvqa("val", root=root)
    assert len(s) == 1 and s[0].image_path.endswith("abc.jpg")
    assert load_answers(7) == ["a"] * 10


def test_textvqa_missing(tmp_path):
    with pytest.raises(DataNotFoundError, match="TextVQA_"):
        load_textvqa("val", root=str(tmp_path))
    with pytest.raises(DataNotFoundError):
        load_textvqa("val", root=str(tmp_path / "nope"))


def test_textocr_filters_and_format(tmp_path):
    root = str(_make(tmp_path))
    words, sizes = load_textocr("val", root=root, return_sizes=True)
    assert [w.utf8_string for w in words["abc"]] == ["hi"]
    assert words["abc"][0].polygon_points == [1, 2, 3, 4]
    assert sizes["abc"] == (100, 50)
    assert detect_bbox_format([[60, 10, 30, 20]], [sizes["abc"]])["format"] == "xywh"
    assert detect_bbox_format([[10, 10, 60, 40]], [(100, 50)])["format"] == "ambiguous"
    assert detect_bbox_format([[60, 10, 90, 40]], [(100, 50)])["format"] == "xyxy"


def test_textocr_missing(tmp_path):
    with pytest.raises(DataNotFoundError, match="TextOCR"):
        load_textocr("val", root=str(tmp_path))
