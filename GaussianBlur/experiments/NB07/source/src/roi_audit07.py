"""Immutable ROI provenance and pixel-geometry checks for Notebook 07."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image

from .roi import expand_bbox


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf8")).hexdigest()


def _bounded(box, width, height):
    if len(box) != 4:
        return False
    x1, y1, x2, y2 = [float(v) for v in box]
    return 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height


def audit_roi_geometry(samples, entries, raw_artifact, failures, expand_ratio):
    """Check every question/image mapping and original/expanded pixel bbox."""
    by_qid = {int(s.question_id): s for s in samples}
    assert len(by_qid) == len(samples), "Duplicate question_id in selected samples"
    entries_by_id = {int(e.question_id): e for e in entries}
    assert set(entries_by_id) == set(by_qid), "ROI manifest question IDs differ from selected samples"
    raw_ids, fail_ids = set(raw_artifact), set(failures)
    expected_ids = {str(qid) for qid in by_qid}
    assert raw_ids.isdisjoint(fail_ids), "Question appears in both success and failure cache"
    assert raw_ids | fail_ids == expected_ids, "Cache does not cover exactly the selected questions"
    rows = []
    for qid in sorted(by_qid):
        sample, entry = by_qid[qid], entries_by_id[qid]
        assert str(entry.image_id) == str(sample.image_id), f"q{qid}: image_id changed"
        assert Path(sample.image_path).stem == str(sample.image_id), f"q{qid}: image filename mismatch"
        with Image.open(sample.image_path) as im:
            width, height = im.size
        original, expanded = list(entry.roi_bbox_original), list(entry.roi_bbox_expanded)
        assert _bounded(original, width, height), f"q{qid}: original bbox outside image"
        assert _bounded(expanded, width, height), f"q{qid}: expanded bbox outside image"
        expected = expand_bbox(original, (width, height), expand_ratio)
        assert all(abs(float(a) - float(b)) < 1e-4 for a, b in zip(expanded, expected)), \
            f"q{qid}: expansion/padding mismatch"
        if str(qid) in raw_artifact:
            assert entry.roi_fallback is None, f"q{qid}: successful ROI marked fallback"
            assert entry.roi_source == raw_artifact[str(qid)]["source"], f"q{qid}: ROI source changed"
            assert all(abs(float(a) - float(b)) < 1e-4 for a, b in
                       zip(original, raw_artifact[str(qid)]["bbox"])), f"q{qid}: raw ROI mismatch"
        else:
            assert entry.roi_fallback == "full_image", f"q{qid}: failure lacks full-image fallback"
            assert original == [0.0, 0.0, float(width), float(height)], f"q{qid}: fallback bbox mismatch"
        rows.append({"question_id": qid, "image_id": str(sample.image_id),
                     "image_sha256": sha256_file(sample.image_path),
                     "image_size_wh": [width, height],
                     "bbox_original_xyxy": original, "bbox_expanded_xyxy": expanded,
                     "fallback": entry.roi_fallback, "source": entry.roi_source})
    return rows
