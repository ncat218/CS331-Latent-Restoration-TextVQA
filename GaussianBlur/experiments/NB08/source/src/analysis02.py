"""Phân tích sau huấn luyện (notebook 02): bootstrap CI theo từ, phân rã theo chiều cao/độ dài từ, chẩn đoán không gian đặc trưng.
Chỉ tính toán (không vẽ); không có loss, không cập nhật trọng số."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .metrics import _levenshtein

MODELS = ("main", "raw", "clean")


def _ed(recs, key) -> np.ndarray:
    return np.asarray([_levenshtein(r[f"pred_{key}"], r["text"]) for r in recs], dtype=np.float64)


def bootstrap_cer_diff(recs: Sequence[Dict[str, Any]], a: str = "main", b: str = "raw", n: int = 2000, seed: int = 0,
                       chunk: int = 200) -> Dict[str, float]:
    """CER(a) − CER(b) (CER cấp corpus) và CI 95% bootstrap, ghép cặp theo TỪ (cùng chỉ số từ cho cả hai mô hình).
    Các từ trong cùng crop không độc lập, nên CI này hơi quá hẹp (xem ghi chú trong notebook)."""
    ea, eb = _ed(recs, a), _ed(recs, b)
    ln = np.asarray([len(r["text"]) for r in recs], dtype=np.float64)
    N = len(recs)
    point = (ea.sum() - eb.sum()) / ln.sum()
    rng = np.random.default_rng(seed)
    d = np.empty(n)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        idx = rng.integers(0, N, size=(e - s, N))
        d[s:e] = (ea[idx].sum(1) - eb[idx].sum(1)) / ln[idx].sum(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": float(point), "lo": float(lo), "hi": float(hi), "n_words": N, "n_boot": n,
            "p_main_better": float((d < 0).mean())}


def breakdown_by(recs: Sequence[Dict[str, Any]], value: Callable[[Dict[str, Any]], float], edges: Sequence[float]) -> List[Dict[str, Any]]:
    """CER cấp corpus từng mô hình theo nhóm của ``value(rec)`` chia theo ``edges`` (nửa mở [lo, hi); nhóm cuối mở)."""
    rows = []
    vals = np.asarray([value(r) for r in recs], dtype=np.float64)
    ed = {k: _ed(recs, k) for k in MODELS if recs and recs[0].get(f"pred_{k}") is not None}
    ln = np.asarray([len(r["text"]) for r in recs], dtype=np.float64)
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else np.inf
        m = (vals >= lo) & (vals < hi)
        if not m.any():
            continue
        lab = f"{lo:g}-{hi - 1e-9:.0f}" if np.isfinite(hi) and hi - lo > 1 else (f"{lo:g}" if np.isfinite(hi) else f"{lo:g}+")
        rows.append({"bin": lab, "n": int(m.sum()), **{k: float(e[m].sum() / ln[m].sum()) for k, e in ed.items()}})
    return rows


def feature_diagnostic(models, items, cfg, device) -> Dict[str, np.ndarray]:
    """Chỉ phân tích: trên các ô token thuộc từ, so token mờ-thô và token mờ-đã-enhance với token của crop CLEAN.
    Trả cos/rel-L2 từng ô. (Enhancer không được huấn luyện để khớp token clean, nên đây là chẩn đoán, không phải mục tiêu.)"""
    import torch
    import torch.nn.functional as F
    from .enhancer import word_cell_span

    cos_raw, rel_raw, cos_enh, rel_enh = [], [], [], []
    models["enhancer"].eval()
    with torch.no_grad():
        for it in items:
            if it.post_clean is None:
                continue
            f, pc = it.feats.to(device), it.post_clean.to(device)
            mh, mw = f.merged_hw
            cells = set()
            for w in it.sample.words:
                r0, r1, c0, c1 = word_cell_span(w.box, (mh, mw))
                cells.update(r * mw + c for r in range(r0, r1 + 1) for c in range(c0, c1 + 1))
            idx = torch.tensor(sorted(cells), device=device)
            enh = models["enhancer"](f.levels, f.post, f.merged_hw)
            for x, cs, rl in ((f.post, cos_raw, rel_raw), (enh, cos_enh, rel_enh)):
                cs.append(F.cosine_similarity(x[idx], pc[idx], dim=1).cpu())
                rl.append(((x[idx] - pc[idx]).norm(dim=1) / pc[idx].norm(dim=1).clamp_min(1e-6)).cpu())
    models["enhancer"].train()
    cat = lambda l: torch.cat(l).numpy() if l else np.zeros(0)  # noqa: E731
    return {"cos_raw": cat(cos_raw), "rel_raw": cat(rel_raw), "cos_enh": cat(cos_enh), "rel_enh": cat(rel_enh)}
