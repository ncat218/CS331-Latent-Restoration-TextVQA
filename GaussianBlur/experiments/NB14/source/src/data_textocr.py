"""TextOCR loader (word boxes per image) + bbox format detection.

TextOCR annotation JSON: ``{"imgs": {id: {width,height,...}}, "anns": {ann_id: {image_id,
bbox:[x,y,w,h], utf8_string, points:[x0,y0,...]}}, "imgToAnns": {...}}``.
The ``bbox`` is stored as [x, y, w, h]; ``detect_bbox_format`` verifies this on real data.
Illegible words (utf8_string == ".") are filtered out. No data is ever fabricated.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .data_textvqa import DataNotFoundError

DEFAULT_ROOT = "/kaggle/input"

# TextVQA split name -> TextOCR file split (TextVQA val images come from OpenImages train set)
_SPLIT_ALIASES = {"train": "train", "val": "val", "test": "test"}


@dataclass
class WordBox:
    image_id: str
    bbox: List[float]  # [x, y, w, h]
    utf8_string: str
    polygon_points: List[float] = field(default_factory=list)  # flat [x0,y0,x1,y1,...] or []

    @property
    def xyxy(self) -> List[float]:
        x, y, w, h = self.bbox
        return [x, y, x + w, y + h]


def find_textocr_file(split: str, root: Optional[str] = None) -> str:
    root = root or os.environ.get("TEXTOCR_ROOT") or DEFAULT_ROOT
    if not os.path.isdir(root):
        raise DataNotFoundError(f"TextOCR: input root '{root}' does not exist.")
    sp = _SPLIT_ALIASES.get(split, split)
    hits = []
    for dp, _dn, fns in os.walk(root):
        for fn in fns:
            low = fn.lower()
            if "textocr" in low and low.endswith(f"_{sp}.json"):
                hits.append(os.path.join(dp, fn))
    if not hits:
        raise DataNotFoundError(
            f"TextOCR: annotation file 'TextOCR_*_{sp}.json' not found under '{root}'."
        )
    return sorted(hits)[0]


def parse_textocr(blob: dict, drop_illegible: bool = True) -> Tuple[Dict[str, List[WordBox]], Dict[str, Tuple[int, int]]]:
    """Parse a TextOCR dict. Returns (words per image_id, image sizes (w,h))."""
    if "anns" not in blob:
        raise ValueError("TextOCR: annotation JSON has no 'anns' key.")
    sizes: Dict[str, Tuple[int, int]] = {}
    for iid, meta in (blob.get("imgs") or {}).items():
        if "width" in meta and "height" in meta:
            sizes[str(meta.get("id", iid))] = (int(meta["width"]), int(meta["height"]))
    out: Dict[str, List[WordBox]] = {}
    for ann in blob["anns"].values():
        txt = ann.get("utf8_string", "")
        if drop_illegible and txt == ".":
            continue
        iid = str(ann["image_id"])
        out.setdefault(iid, []).append(
            WordBox(
                image_id=iid,
                bbox=[float(v) for v in ann["bbox"]],
                utf8_string=txt,
                polygon_points=[float(v) for v in (ann.get("points") or [])],
            )
        )
    return out, sizes


def load_textocr(
    split: str,
    root: Optional[str] = None,
    ann_path: Optional[str] = None,
    return_sizes: bool = False,
):
    """Load TextOCR words: ``dict[image_id, list[WordBox]]`` (labels '.' removed).
    With ``return_sizes=True`` returns ``(words, sizes)``."""
    ann_path = ann_path or find_textocr_file(split, root)
    with open(ann_path, "r", encoding="utf-8") as f:
        blob = json.load(f)
    words, sizes = parse_textocr(blob)
    return (words, sizes) if return_sizes else words


def detect_bbox_format(
    boxes: Iterable[Sequence[float]],
    img_sizes: Iterable[Tuple[int, int]],
    min_valid_ratio: float = 0.9,
) -> dict:
    """Decide whether raw boxes are [x,y,w,h] or [x1,y1,x2,y2] by image-bounds check.

    ``boxes`` and ``img_sizes`` (W,H) are parallel iterables. A box is valid as XYWH if
    x,y>=0, w,h>0 and x+w<=W, y+h<=H; valid as XYXY if x1,y1>=0, x2>x1, y2>y1, x2<=W, y2<=H.
    A tolerance of 1px is allowed. Returns counts and a verdict in
    {"xywh","xyxy","ambiguous","unknown"}; "unknown" if no boxes were given.
    """
    tol = 1.0
    n = n_xywh = n_xyxy = 0
    for b, (W, H) in zip(boxes, img_sizes):
        a, c, d, e = [float(v) for v in b]
        n += 1
        if a >= -tol and c >= -tol and d > 0 and e > 0 and a + d <= W + tol and c + e <= H + tol:
            n_xywh += 1
        if a >= -tol and c >= -tol and d > a and e > c and d <= W + tol and e <= H + tol:
            n_xyxy += 1
    if n == 0:
        return {"n": 0, "xywh_valid": 0, "xyxy_valid": 0, "format": "unknown",
                "message": "No boxes provided; cannot detect bbox format."}
    r_wh, r_xy = n_xywh / n, n_xyxy / n
    if r_wh >= min_valid_ratio and r_wh > r_xy:
        fmt = "xywh"
    elif r_xy >= min_valid_ratio and r_xy > r_wh:
        fmt = "xyxy"
    else:
        fmt = "ambiguous"
    return {"n": n, "xywh_valid": n_xywh, "xyxy_valid": n_xyxy,
            "xywh_ratio": r_wh, "xyxy_ratio": r_xy, "format": fmt}


def detect_bbox_format_from_words(
    words: Dict[str, List[WordBox]], sizes: Dict[str, Tuple[int, int]], max_boxes: int = 5000
) -> dict:
    """Convenience wrapper over loaded TextOCR data (skips images with unknown size)."""
    bs, ss = [], []
    for iid, ws in words.items():
        if iid not in sizes:
            continue
        for w in ws:
            bs.append(w.bbox)
            ss.append(sizes[iid])
            if len(bs) >= max_boxes:
                return detect_bbox_format(bs, ss)
    return detect_bbox_format(bs, ss)
