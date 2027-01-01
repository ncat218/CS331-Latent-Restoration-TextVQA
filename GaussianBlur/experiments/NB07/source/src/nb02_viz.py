"""Hàm vẽ cho notebook 02 (matplotlib, vẽ inline; lưu PNG nếu có ``save``). Không có logic huấn luyện ở đây."""
from __future__ import annotations

import textwrap
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .charset import decode

CELL = 28
COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6", "#bcf60c", "#008080", "#9a6324"]


def _plt():
    import matplotlib
    import matplotlib.pyplot as plt
    return plt


def _finish(fig, save):
    plt = _plt()
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=90)
    plt.show()


def draw_gate1b_sample(r, save: Optional[str] = None):
    """Một crop huấn luyện: ảnh clean + hộp crop, crop blur, crop clean, hộp từ, ô token gán cho từng từ, nhãn mã hoá/giải mã."""
    from matplotlib.patches import Rectangle
    from .enhancer import word_cell_span

    plt = _plt()
    fig, ax = plt.subplots(1, 6, figsize=(24, 4.6), gridspec_kw={"width_ratios": [1.3, 1, 1, 1, 1, 1.3]})
    ax[0].imshow(r.clean_full)
    x1, y1, x2, y2 = r.crop_box
    ax[0].add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="red", lw=2))
    ax[0].set_title(f"ảnh clean + hộp crop (đỏ)\n{r.clean_full.size[0]}x{r.clean_full.size[1]}, crop {x2 - x1}x{y2 - y1}", fontsize=8)
    ax[1].imshow(r.blur_crop); ax[1].set_title(f"crop từ ảnh BLUR (sau fit_roi_crop)\n{r.blur_crop.size}, {r.merged_hw[0] * r.merged_hw[1]} token", fontsize=8)
    ax[2].imshow(r.clean_crop); ax[2].set_title("crop CLEAN cùng hộp (đích PSU / probe_clean)", fontsize=8)
    ax[3].imshow(r.blur_crop)
    ax[4].imshow(r.blur_crop)
    mh, mw = r.merged_hw
    for i in range(mw + 1):
        ax[4].axvline(i * CELL, color="white", lw=0.3, alpha=0.6)
    for i in range(mh + 1):
        ax[4].axhline(i * CELL, color="white", lw=0.3, alpha=0.6)
    lines = []
    for j, w in enumerate(r.words):
        col = COLORS[j % len(COLORS)]
        bx1, by1, bx2, by2 = w.box
        ax[3].add_patch(Rectangle((bx1, by1), bx2 - bx1, by2 - by1, fill=False, ec=col, lw=2))
        ax[3].text(bx1, by1 - 2, w.text, color=col, fontsize=7)
        r0, r1, c0, c1 = word_cell_span(w.box, (mh, mw))
        ax[4].add_patch(Rectangle((c0 * CELL, r0 * CELL), (c1 - c0 + 1) * CELL, (r1 - r0 + 1) * CELL, fc=col, alpha=0.35, ec=col, lw=1.5))
        lines.append(f"{j}: {w.text!r}  ids={w.ids[:8]}{'…' if len(w.ids) > 8 else ''}  decode={decode(w.ids)!r}  ô {r1 - r0 + 1}x{c1 - c0 + 1}")
    ax[3].set_title(f"hộp từ trong crop ({len(r.words)} từ)", fontsize=8)
    ax[4].set_title(f"lưới token {mh}x{mw}; ô gán cho từng từ", fontsize=8)
    ax[5].axis("off")
    ax[5].text(0, 1, "\n".join(textwrap.fill(l, 52) for l in lines[:12]) + (f"\n… (+{len(lines) - 12})" if len(lines) > 12 else ""),
               va="top", fontsize=7, family="monospace")
    for a in ax[:5]:
        a.axis("off")
    fig.suptitle(f"{r.key}  | bỏ: {r.skipped}", fontsize=9)
    _finish(fig, save)


def plot_domain_match(train_areas, eval_areas, train_tok, eval_tok, save: Optional[str] = None):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    bins = np.geomspace(max(min(np.min(train_areas), np.min(eval_areas)), 100), max(np.max(train_areas), np.max(eval_areas)), 40)
    for a, lab in ((train_areas, "train (contextual crop)"), (eval_areas, "eval (ROI manifest)")):
        ax[0].hist(a, bins=bins, alpha=0.5, label=f"{lab}: median {np.median(a):,.0f}, p90 {np.percentile(a, 90):,.0f}", density=True)
    ax[0].set_xscale("log"); ax[0].set_xlabel("diện tích crop (pixel ảnh gốc)"); ax[0].legend(fontsize=7); ax[0].set_title("diện tích crop")
    tb = np.arange(250, 520, 8)
    for a, lab in ((train_tok, "train"), (eval_tok, "eval")):
        ax[1].hist(a, bins=tb, alpha=0.5, label=f"{lab}: median {np.median(a):.0f}, p90 {np.percentile(a, 90):.0f}", density=True)
    ax[1].set_xlabel("số token ROI sau fit_roi_crop"); ax[1].legend(fontsize=7); ax[1].set_title("số token ROI")
    _finish(fig, save)


def plot_gate3(res: Dict[str, Any], save: Optional[str] = None):
    plt = _plt()
    h, ev = res["history"], res["evals"]
    st = [x["step"] for x in h]
    fig, ax = plt.subplots(2, 3, figsize=(16, 7))
    for k, c in (("rec", "C0"), ("raw", "C1"), ("clean", "C2")):
        if k in h[0]:
            ax[0, 0].plot(st, [x[k] for x in h], c, label={"rec": "main (CTC)", "raw": "probe_raw", "clean": "probe_clean"}[k])
    ax[0, 0].set_yscale("log"); ax[0, 0].set_title("CTC loss (train)"); ax[0, 0].legend(); ax[0, 0].set_xlabel("step")
    es = [e["step"] for e in ev]
    for k, c in (("main", "C0"), ("raw", "C1"), ("clean", "C2")):
        if k in ev[0]:
            ax[0, 1].plot(es, [e[k]["cer"] for e in ev], c + "-o", label=k)
            ax[0, 2].plot(es, [e[k]["word_acc"] for e in ev], c + "-o", label=k)
    ax[0, 1].set_title("CER trên tập overfit (greedy)"); ax[0, 2].set_title("word accuracy trên tập overfit"); ax[0, 1].legend()
    ax[1, 0].plot(st, [x["grad_norm_main"] for x in h]); ax[1, 0].set_yscale("log"); ax[1, 0].set_title("grad norm (main, trước clip)")
    ax[1, 1].plot(st, [x["alpha"] for x in h]); ax[1, 1].set_title("α (cổng residual)")
    ax[1, 2].plot(st, [x["ident_med"] for x in h], label="median theo token"); ax[1, 2].plot(st, [x["ident_glob"] for x in h], label="toàn tensor")
    ax[1, 2].set_yscale("log"); ax[1, 2].set_title("‖out−in‖/‖in‖ (identity ratio)"); ax[1, 2].legend()
    _finish(fig, save)


def plot_training(history: Dict[str, Any], save: Optional[str] = None):
    plt = _plt()
    tr, ev = history["train"], history["eval"]
    st = np.asarray([x["step"] for x in tr])

    def sm(v, k=20):
        v = np.asarray(v, float)
        return np.convolve(v, np.ones(k) / k, mode="valid") if len(v) >= k else v

    fig, ax = plt.subplots(2, 3, figsize=(17, 8))
    for k, lab in (("rec", "L_rec (main)"), ("sr", "L_sr (PSU, L1)"), ("main", "L tổng = rec + λ·sr")):
        v = sm([x[k] for x in tr]); ax[0, 0].plot(st[-len(v):], v, label=lab)
    ax[0, 0].set_yscale("log"); ax[0, 0].legend(); ax[0, 0].set_title("loss train (trung bình trượt)")
    for k in ("raw", "clean"):
        if k in tr[0]:
            v = sm([x[k] for x in tr]); ax[0, 1].plot(st[-len(v):], v, label=f"probe_{k}")
    v = sm([x["rec"] for x in tr]); ax[0, 1].plot(st[-len(v):], v, label="main")
    ax[0, 1].set_yscale("log"); ax[0, 1].legend(); ax[0, 1].set_title("CTC loss train: main vs probe")
    if ev:
        es = [e["step"] for e in ev]
        for k in ("main", "raw", "clean"):
            if k in ev[0]:
                ax[0, 2].plot(es, [e[k]["cer"] for e in ev], "-o", label=k)
                ax[1, 0].plot(es, [e[k]["word_acc"] for e in ev], "-o", label=k)
        ax[0, 2].set_title("CER holdout"); ax[0, 2].legend(); ax[1, 0].set_title("word accuracy holdout (phân biệt hoa/thường)"); ax[1, 0].legend()
    ax[1, 1].plot(st, [x["alpha"] for x in tr], label="α"); ax[1, 1].plot(st, [x["ident_med"] for x in tr], label="identity ratio (median)")
    ax[1, 1].legend(); ax[1, 1].set_title("α và ‖out−in‖/‖in‖")
    ax[1, 2].plot(st, [x["grad_norm_main"] for x in tr], label="main")
    for k in ("head_raw", "head_clean"):
        if f"grad_norm_{k}" in tr[0]:
            ax[1, 2].plot(st, [x[f"grad_norm_{k}"] for x in tr], label=k)
    ax[1, 2].set_yscale("log"); ax[1, 2].legend(); ax[1, 2].set_title("grad norm (trước clip)")
    for a in ax.flat:
        a.set_xlabel("step")
    _finish(fig, save)


def plot_breakdown(rows_a: List[Dict], rows_b: List[Dict], title_a: str, title_b: str, save: Optional[str] = None):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for a, rows, t in ((ax[0], rows_a, title_a), (ax[1], rows_b, title_b)):
        keys = [k for k in ("main", "raw", "clean") if rows and k in rows[0]]
        x = np.arange(len(rows))
        for i, k in enumerate(keys):
            a.bar(x + (i - (len(keys) - 1) / 2) * 0.27, [r[k] for r in rows], 0.27, label=k)
        a.set_xticks(x); a.set_xticklabels([f"{r['bin']}\n(n={r['n']})" for r in rows], fontsize=8)
        a.set_ylabel("CER"); a.set_title(t); a.legend()
    _finish(fig, save)


def plot_feature_diag(d: Dict[str, np.ndarray], save: Optional[str] = None):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    ax[0].hist(d["cos_raw"], bins=40, alpha=0.5, label=f"mờ thô vs clean (mean {d['cos_raw'].mean():.3f})")
    ax[0].hist(d["cos_enh"], bins=40, alpha=0.5, label=f"mờ+Enhancer vs clean (mean {d['cos_enh'].mean():.3f})")
    ax[0].set_title("cosine similarity trên ô token của từ"); ax[0].legend(fontsize=8)
    hi = float(np.percentile(np.concatenate([d["rel_raw"], d["rel_enh"]]), 99))
    b = np.linspace(0, hi, 40)
    ax[1].hist(d["rel_raw"], bins=b, alpha=0.5, label=f"mờ thô (median {np.median(d['rel_raw']):.3f})")
    ax[1].hist(d["rel_enh"], bins=b, alpha=0.5, label=f"mờ+Enhancer (median {np.median(d['rel_enh']):.3f})")
    ax[1].set_title("relative L2 ‖x − clean‖/‖clean‖"); ax[1].legend(fontsize=8)
    _finish(fig, save)


def draw_qualitative(rows: Sequence[Dict[str, Any]], save: Optional[str] = None, title: str = "", ncols: int = 4):
    """``rows``: dict(blur, clean, sr (HxWx3 float|None), label, pred_main, pred_raw, pred_clean) mỗi từ; vùng đã cắt theo hộp từ."""
    plt = _plt()
    n = len(rows)
    nr = int(np.ceil(n / ncols))
    fig, ax = plt.subplots(nr, ncols * 3, figsize=(ncols * 6.2, 3.2 * nr), squeeze=False)
    for a in ax.flat:
        a.axis("off")
    for i, r in enumerate(rows):
        rr, cc = divmod(i, ncols)
        for j, (k, t) in enumerate((("blur", "blur"), ("clean", "clean"), ("sr", "PSU"))):
            a = ax[rr, cc * 3 + j]
            if r.get(k) is not None:
                a.imshow(r[k])
            a.set_title(t, fontsize=7)
        ok = lambda p: "✓" if p == r["label"] else "✗"  # noqa: E731
        txt = f"GT: {r['label']}\nmain {ok(r['pred_main'])} {r['pred_main']}\nraw {ok(r['pred_raw'])} {r['pred_raw']}\nclean {ok(r['pred_clean'])} {r['pred_clean']}"
        ax[rr, cc * 3].text(0.0, -0.08, txt, transform=ax[rr, cc * 3].transAxes, fontsize=7, va="top")
    fig.suptitle(title, fontsize=10)
    _finish(fig, save)
