"""Tiện ích ROI: validate, mở rộng bbox, ánh xạ bbox -> token, crop từ ảnh blur.

Quy ước bbox: [x1, y1, x2, y2] (pixel, x2/y2 là biên phải/dưới, không bao gồm).
Convention: bbox = [x1, y1, x2, y2] in pixels of the image it refers to.
"""
import math
from typing import List, Optional, Sequence, Tuple

from PIL import Image


def validate_bbox(bbox: Optional[Sequence[float]], img_wh: Tuple[int, int]) -> Optional[str]:
    """Trả về lý do (str) nếu bbox thiếu/không hợp lệ, hoặc None nếu hợp lệ.

    Return a reason string when the bbox is missing/invalid, else None.
    Hợp lệ: 4 số hữu hạn, x2 > x1, y2 > y1, và giao với ảnh một diện tích dương.
    """
    if bbox is None:
        return "bbox missing (None)"
    try:
        if len(bbox) != 4:
            return f"bbox must have 4 values, got {len(bbox)}"
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return f"bbox not numeric: {bbox!r}"
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return "bbox contains NaN/inf"
    if x2 <= x1 or y2 <= y1:
        return f"bbox has non-positive size: {[x1, y1, x2, y2]}"
    w, h = img_wh
    if w <= 0 or h <= 0:
        return f"invalid image size: {img_wh}"
    if min(x2, w) <= max(x1, 0) or min(y2, h) <= max(y1, 0):
        return f"bbox lies outside image {img_wh}: {[x1, y1, x2, y2]}"
    return None


def expand_bbox(bbox: Sequence[float], img_wh: Tuple[int, int], ratio: float = 0.2) -> List[float]:
    """Mở rộng bbox `ratio` * (w hoặc h) mỗi phía rồi clip vào [0,W]x[0,H].

    Expand ~20% each side then clip to image bounds. Raises ValueError if invalid.
    """
    reason = validate_bbox(bbox, img_wh)
    if reason is not None:
        raise ValueError(reason)
    x1, y1, x2, y2 = (float(v) for v in bbox)
    w, h = img_wh
    dx, dy = (x2 - x1) * ratio, (y2 - y1) * ratio
    return [
        max(0.0, x1 - dx),
        max(0.0, y1 - dy),
        min(float(w), x2 + dx),
        min(float(h), y2 + dy),
    ]


def bbox_to_token_indices(
    bbox: Sequence[float], grid_hw: Tuple[int, int], patch: int = 14, merge: int = 2
) -> List[int]:
    """Chỉ số token row-major trên lưới merged mà bbox giao với (diện tích > 0).

    grid_hw = (grid_h, grid_w) là lưới PATCH của Qwen (trước Merger, như grid_thw).
    Lưới merged có (grid_h // merge) x (grid_w // merge) token; mỗi token ứng với
    ô (patch*merge)^2 = 28x28 px của ảnh ĐÃ resize. bbox phải ở toạ độ ảnh đã resize.
    Index = row * merged_w + col. Trả về [] nếu bbox không giao lưới.
    """
    grid_h, grid_w = grid_hw
    mh, mw = grid_h // merge, grid_w // merge
    cell = patch * merge
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if x2 <= x1 or y2 <= y1 or mh <= 0 or mw <= 0:
        return []
    c0, c1 = max(0, math.floor(x1 / cell)), min(mw - 1, math.ceil(x2 / cell) - 1)
    r0, r1 = max(0, math.floor(y1 / cell)), min(mh - 1, math.ceil(y2 / cell) - 1)
    return [r * mw + c for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]


def crop_roi_from_blurred(
    blurred_img: Image.Image, bbox: Sequence[float], ratio: float = 0.2
) -> Image.Image:
    """Crop ROI (đã mở rộng + clip) từ ảnh ĐÃ BLUR, không bao giờ từ ảnh clean.

    Crop the expanded ROI from the already-blurred image so the ROI crop carries
    the same degradation as the global image (Requirement 4.4).
    """
    return blurred_img.crop(expanded_int_box(bbox, blurred_img.size, ratio))


def expanded_int_box(bbox: Sequence[float], img_wh: Tuple[int, int], ratio: float = 0.2) -> Tuple[int, int, int, int]:
    """Hộp crop nguyên (floor/ceil) của bbox đã mở rộng + clip; dùng chung cho crop blur và crop clean."""
    x1, y1, x2, y2 = expand_bbox(bbox, img_wh, ratio)
    return (int(math.floor(x1)), int(math.floor(y1)), int(math.ceil(x2)), int(math.ceil(y2)))
