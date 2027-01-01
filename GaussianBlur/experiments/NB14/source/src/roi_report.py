"""Hiển thị inline kết quả rerun ROI (trước/sau) và tóm tắt theo loại lỗi (task 1.24).

Không phụ thuộc GPU. Ảnh được blur bằng ``blur_image`` như lúc sinh ROI.
"""
from __future__ import annotations

import collections
import textwrap
from typing import Any, Dict, Optional, Sequence

from .blur import blur_image
from .roi import expand_bbox, validate_bbox
from .roi_gen import classify_failure


def summarize_rerun(
    rerun_ids: Sequence[int],
    before: Dict[str, Dict[str, Any]],
    artifact: Dict[str, Dict[str, Any]],
    failures_after: Dict[str, Dict[str, Any]],
    final_lookup: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """Đếm kết quả cho các id được rerun: ROI thật mới / toàn ảnh / chưa có ROI, và
    số mẫu vẫn còn NaN/inf (cờ ``diag``) theo từng loại lỗi gốc."""
    by_kind: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    n_nonfinite = 0
    for q in rerun_ids:
        k = str(int(q))
        kind0 = classify_failure(before.get(k, {}))
        if k in artifact:
            outcome = "roi_that_moi"
        elif int(q) in final_lookup and final_lookup[int(q)].get("roi_fallback") == "full_image":
            outcome = "toan_anh"
        else:
            outcome = "chua_co_roi"
        by_kind[kind0][outcome] += 1
        d = (artifact.get(k) or failures_after.get(k) or {}).get("diag") or {}
        if d.get("nonfinite_scores") or d.get("vision_nonfinite"):
            n_nonfinite += 1
    return {"n": len(rerun_ids), "by_original_kind": {k: dict(v) for k, v in by_kind.items()},
            "n_still_nonfinite": n_nonfinite}


def show_rerun_before_after(
    cfg: Any,
    rerun_samples: Sequence[Any],
    before: Dict[str, Dict[str, Any]],
    artifact: Dict[str, Dict[str, Any]],
    failures_after: Dict[str, Dict[str, Any]],
    final_lookup: Dict[int, Dict[str, Any]],
    max_show: int = 12,
    per_row: int = 3,
    show: bool = True,
) -> Optional[Any]:
    """In bảng trước/sau và vẽ inline ảnh blur + ROI mới (hoặc ghi chú) cho tối đa ``max_show`` id rerun.

    ``rerun_samples``: đối tượng có question_id, image_path, question. Trả figure cuối (hoặc None)."""
    import matplotlib.pyplot as plt
    from PIL import Image

    print(f"{'qid':>7} | {'TRƯỚC (raw)':<26} | SAU")
    for s in list(rerun_samples)[:max(max_show * 3, 30)]:
        k = str(int(s.question_id))
        raw0 = (before.get(k, {}).get("raw") or "")[:24]
        if k in artifact:
            after = f"ROI thật {artifact[k]['bbox']}"
        elif int(s.question_id) in final_lookup and final_lookup[int(s.question_id)].get("roi_fallback") == "full_image":
            after = "TOÀN ẢNH (model vẫn lỗi: " + (failures_after.get(k, {}).get("raw") or "")[:20] + ")"
        else:
            after = "chưa có ROI: " + (failures_after.get(k, {}).get("reason") or "")[:50]
        print(f"{s.question_id:>7} | {raw0!r:<26} | {after}")
    shown = list(rerun_samples)[:max_show]
    fig = None
    for i in range(0, len(shown), per_row):
        chunk = shown[i:i + per_row]
        fig, axes = plt.subplots(1, len(chunk), figsize=(6 * len(chunk), 4.6), squeeze=False)
        for ax, s in zip(axes[0], chunk):
            k = str(int(s.question_id))
            with Image.open(s.image_path) as im:
                img = blur_image(im, cfg.blur_radius)
            ax.imshow(img)
            ax.axis("off")
            info = artifact.get(k) or final_lookup.get(int(s.question_id))
            tag = "ROI mới"
            if info is not None and info.get("roi_fallback") == "full_image":
                tag = "TOÀN ẢNH"
            elif info is None:
                tag = "chưa có ROI"
            if info is not None and tag == "ROI mới" and validate_bbox(info["bbox"], img.size) is None:
                for box, col in ((expand_bbox(info["bbox"], img.size, cfg.roi_expand_ratio), "blue"), (info["bbox"], "red")):
                    ax.add_patch(plt.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1],
                                               fill=False, edgecolor=col, linewidth=2))
            raw0 = (before.get(k, {}).get("raw") or "")[:18]
            ax.set_title(textwrap.fill(f"q{s.question_id}: {s.question}", 50) + f"\ntrước: {raw0!r} -> sau: {tag}",
                         fontsize=8, loc="left")
        fig.tight_layout()
        if show:
            plt.show()
    return fig
