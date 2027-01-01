"""ROI transcript supervision and word-to-feature alignment.

Supervision comes ONLY from TextOCR word labels inside the ROI (never from VQA answers),
and always uses ALL valid words of the ROI (never a single random word).

Conventions: ROI bbox is [x1, y1, x2, y2] (see roi.py); ``WordBox.bbox`` is [x, y, w, h]
and ``WordBox.xyxy`` gives [x1, y1, x2, y2].
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .charset import encode, is_illegible
from .data_textocr import WordBox


def _is_valid_word(w: WordBox) -> bool:
    """Valid = finite positive-size bbox, legible label, at least one encodable char."""
    try:
        x1, y1, x2, y2 = (float(v) for v in w.xyxy)
    except (TypeError, ValueError):
        return False
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        return False
    text = (w.utf8_string or "").strip()
    if not text or is_illegible(text):
        return False
    return len(encode(text)) > 0


def _inside_fraction(xyxy: Sequence[float], roi: Sequence[float]) -> float:
    x1, y1, x2, y2 = xyxy
    rx1, ry1, rx2, ry2 = roi
    iw = min(x2, rx2) - max(x1, rx1)
    ih = min(y2, ry2) - max(y1, ry1)
    if iw <= 0 or ih <= 0:
        return 0.0
    return (iw * ih) / ((x2 - x1) * (y2 - y1))


def words_in_roi(
    wordboxes: Sequence[WordBox], roi_bbox: Sequence[float], min_inside: float = 0.5
) -> List[WordBox]:
    """All valid WordBoxes inside the ROI ([x1,y1,x2,y2]).

    A word counts as inside when at least ``min_inside`` of its area lies in the ROI
    (default 0.5; use 1.0 for strict containment). Invalid/illegible words are skipped.
    Input order is preserved.
    """
    if roi_bbox is None or len(roi_bbox) != 4:
        return []
    roi = [float(v) for v in roi_bbox]
    if roi[2] <= roi[0] or roi[3] <= roi[1]:
        return []
    thr = max(min_inside, 1e-12)
    return [w for w in wordboxes if _is_valid_word(w) and _inside_fraction(w.xyxy, roi) >= thr]


def _group_lines(words: Sequence[WordBox]) -> List[List[WordBox]]:
    # Deterministic: sort by (center_y, x1, text) then greedily group by vertical overlap.
    def cy(w):
        b = w.xyxy
        return (b[1] + b[3]) / 2.0

    items = sorted(words, key=lambda w: (cy(w), w.xyxy[0], w.utf8_string))
    lines: List[List[WordBox]] = []
    line_ymin = line_ymax = 0.0
    for w in items:
        b = w.xyxy
        c = cy(w)
        if lines and line_ymin <= c <= line_ymax:
            lines[-1].append(w)
            line_ymin = min(line_ymin, b[1])
            line_ymax = max(line_ymax, b[3])
        else:
            lines.append([w])
            line_ymin, line_ymax = b[1], b[3]
    return lines


def order_reading(words: Sequence[WordBox]) -> List[WordBox]:
    """Deterministic reading order: lines top->bottom, words left->right within a line.

    A word joins the current line when its vertical center falls within the line's
    y-range. Ties are broken by x1 then text, so the result is independent of input order.
    """
    out: List[WordBox] = []
    for line in _group_lines(words):
        out.extend(sorted(line, key=lambda w: (w.xyxy[0], w.xyxy[1], w.utf8_string)))
    return out


def build_roi_transcript(
    wordboxes: Sequence[WordBox], roi_bbox: Sequence[float], min_inside: float = 0.5
) -> str:
    """Target string for an ROI: all valid words in reading order joined by single spaces.

    Word text is stripped; out-of-charset characters are handled later by ``charset.encode``.
    Returns "" when the ROI has no valid word.
    """
    ordered = order_reading(words_in_roi(wordboxes, roi_bbox, min_inside))
    return " ".join((w.utf8_string or "").strip() for w in ordered)


def supervision_density(
    wordboxes: Sequence[WordBox], roi_bbox: Sequence[float], min_inside: float = 0.5
) -> Dict[str, int]:
    """Supervision amount for one ROI: ``{"num_words", "num_chars"}``.

    ``num_chars`` counts encodable characters of the words (spaces between words excluded).
    """
    words = words_in_roi(wordboxes, roi_bbox, min_inside)
    return {
        "num_words": len(words),
        "num_chars": sum(len(encode((w.utf8_string or "").strip())) for w in words),
    }


@dataclass
class AlignmentResult:
    ok: bool
    token_indices: List[int] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)


def check_alignment(
    wordbox: WordBox, grid_hw: Tuple[int, int], patch: int = 14, merge: int = 2
) -> AlignmentResult:
    """Verify tokens from ``bbox_to_token_indices`` for this word.

    ``grid_hw`` is the patch grid (grid_h, grid_w) before the Merger; the word bbox must be
    in resized-image pixel coordinates. Checks: tokens exist, all are inside the merged grid,
    no duplicates, and each token's 28x28 cell overlaps the bbox with positive area.
    """
    from .roi import bbox_to_token_indices

    reasons: List[str] = []
    grid_h, grid_w = grid_hw
    mh, mw = grid_h // merge, grid_w // merge
    cell = patch * merge
    x1, y1, x2, y2 = (float(v) for v in wordbox.xyxy)
    idx = bbox_to_token_indices([x1, y1, x2, y2], grid_hw, patch, merge)
    if not idx:
        reasons.append("no tokens returned for bbox")
    if len(set(idx)) != len(idx):
        reasons.append("duplicate token indices")
    for i in idx:
        if not (0 <= i < mh * mw):
            reasons.append(f"token {i} outside grid of {mh * mw} tokens")
            continue
        r, c = divmod(i, mw)
        iw = min(x2, (c + 1) * cell) - max(x1, c * cell)
        ih = min(y2, (r + 1) * cell) - max(y1, r * cell)
        if iw <= 0 or ih <= 0:
            reasons.append(f"token {i} (row {r}, col {c}) has no positive-area overlap with bbox")
    return AlignmentResult(ok=not reasons, token_indices=list(idx), reasons=reasons)
