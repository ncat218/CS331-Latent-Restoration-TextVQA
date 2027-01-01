"""Hàm vẽ cho notebook 02b (matplotlib inline; lưu PNG nếu có ``save``). Không có logic huấn luyện."""
from __future__ import annotations

import textwrap
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6", "#9a6324"]


def _plt():
    import matplotlib.pyplot as plt
    return plt


def _finish(fig, save):
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=90)
    _plt().show()


def _wrap(s: str, w: int = 60) -> str:
    return textwrap.fill(s if s else "(rỗng)", w)


def draw_data_check(samples: Sequence[Any], save: Optional[str] = None):
    """Mỗi hàng một crop: ảnh blur + hộp từ, ảnh clean, và chữ: transcript đích, số token Qwen, cờ cắt."""
    from matplotlib.patches import Rectangle
    plt = _plt()
    n = len(samples)
    fig, ax = plt.subplots(n, 3, figsize=(15, 2.6 * n), gridspec_kw={"width_ratios": [1.2, 1.2, 1.6]})
    ax = np.atleast_2d(ax)
    for i, s in enumerate(samples):
        ax[i, 0].imshow(s.blur_crop)
        for j, w in enumerate(s.words):
            x1, y1, x2, y2 = w.box
            ax[i, 0].add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=COLORS[j % len(COLORS)], lw=1.5))
        ax[i, 1].imshow(s.clean_crop if s.clean_crop is not None else s.blur_crop)
        ax[i, 0].set_title(f"blur + hộp từ ({len(s.words)} từ)", fontsize=8)
        ax[i, 1].set_title("clean (cùng hộp)", fontsize=8)
        ax[i, 2].axis("off")
        ax[i, 2].text(0, 1, f"{s.key}\nđích: {_wrap(s.target_text, 55)}\n{s.n_target_tokens} token Qwen | bị cắt: {s.truncated} | "
                            f"từ giữ {s.n_words_kept}/{len(s.words)} | bỏ: {s.skipped}", va="top", fontsize=8, family="monospace")
        ax[i, 0].axis("off"); ax[i, 1].axis("off")
    _finish(fig, save)


def plot_gate3b(res: Dict[str, Any], save: Optional[str] = None):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
    c = res["curve"]
    ax[0].plot([x["step"] for x in c], [x["tf_loss"] for x in c], "o-", label="CE main trên 16 crop")
    ax[0].axhline(res["curve"][0]["tf_loss"] * 0.5, color="gray", ls="--", label="0.5 x ban đầu")
    ax[0].set_xlabel("step"); ax[0].set_ylabel("CE"); ax[0].legend(); ax[0].set_title("Gate_3b: overfit 16 crop")
    ax[1].bar(["raw", "main"], [res["cer"]["raw"], res["cer"]["main"]], color=["C1", "C0"])
    ax[1].set_title("CER trên 16 crop (train)"); ax[1].set_ylabel("CER")
    _finish(fig, save)


def plot_training(history: Dict[str, Any], save: Optional[str] = None):
    plt = _plt()
    tr = history["train"]
    if not tr:
        print("(chưa có step nào)")
        return
    s = [t["step"] for t in tr]
    g = lambda k: np.asarray([t.get(k, np.nan) for t in tr], dtype=float)
    fig, ax = plt.subplots(2, 3, figsize=(16, 7))
    ax[0, 0].plot(s, g("ce"), label="CE (token đích)"); ax[0, 0].plot(s, g("total"), label="tổng = CE + λ·L1", alpha=.6)
    ax[0, 0].set_title("loss chính"); ax[0, 0].legend()
    ax[0, 1].plot(s, g("sr"), color="C2"); ax[0, 1].set_title("L_sr (L1 PSU)")
    ax[0, 2].plot(s, g("grad_norm")); ax[0, 2].set_yscale("log"); ax[0, 2].set_title("grad norm (Enhancer+PSU, trước clip)")
    ax[1, 0].plot(s, np.cumsum(g("skipped")), label="bước bị bỏ (inf/nan), cộng dồn"); ax[1, 0].set_title("GradScaler"); ax[1, 0].legend()
    ax2 = ax[1, 0].twinx(); ax2.plot(s, g("loss_scale"), color="C3", alpha=.5); ax2.set_yscale("log"); ax2.set_ylabel("loss scale")
    ax[1, 1].plot(s, g("alpha")); ax[1, 1].set_title("α (cổng Enhancer)")
    ax[1, 2].plot(s, g("ident_med")); ax[1, 2].axhline(0.5, color="gray", ls="--", label="trần 0.5"); ax[1, 2].legend()
    ax[1, 2].set_title("median ‖out−in‖/‖in‖")
    for a in ax.flat:
        a.set_xlabel("step")
    _finish(fig, save)


def plot_eval(history: Dict[str, Any], raw: Dict[str, Any], clean: Dict[str, Any], save: Optional[str] = None):
    plt = _plt()
    ev = history["eval"]
    fig, ax = plt.subplots(1, 4, figsize=(20, 3.8))
    s = [e["step"] for e in ev]
    for a, key, title in ((ax[0], "cer_crop", "cer_crop holdout (CHÍNH, thấp hơn tốt hơn)"), (ax[1], "cer", "CER corpus (phụ)"),
                          (ax[2], "word_acc", "word accuracy holdout (phụ)"), (ax[3], "tf_loss", "CE teacher-forced holdout")):
        a.plot(s, [e[key] for e in ev], "o-", label="main (Enhancer)")
        a.axhline(raw[key], color="C1", ls="--", label="raw (Qwen đọc crop mờ)")
        a.axhline(clean[key], color="C2", ls="--", label="clean (Qwen đọc crop clean)")
        a.set_title(title); a.set_xlabel("step"); a.legend(fontsize=7)
    _finish(fig, save)


def plot_breakdown(rows: List[Dict[str, Any]], title: str, save: Optional[str] = None, ylabel: str = "cer_crop"):
    plt = _plt()
    if not rows:
        print("(không có dữ liệu)")
        return
    fig, ax = plt.subplots(figsize=(7, 3.5))
    x = np.arange(len(rows))
    for k, (name, col) in enumerate((("raw", "C1"), ("main", "C0"), ("clean", "C2"))):
        ax.bar(x + (k - 1) * 0.27, [r[name] for r in rows], 0.27, label=name, color=col)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['bin']}\n(n={r['n_crops']})" for r in rows])
    ax.set_ylabel(ylabel); ax.set_title(title); ax.legend()
    _finish(fig, save)


def draw_qualitative(rows: Sequence[Dict[str, Any]], title: str, save: Optional[str] = None):
    """Mỗi hàng: ảnh blur (img_blur) | ảnh clean (img_clean) | PSU (sr) | chữ: target, raw, main, clean (khoá chữ ``clean`` = dự đoán của Qwen trên crop clean)."""
    plt = _plt()
    n = len(rows)
    if n == 0:
        print("(không có mẫu)")
        return
    fig, ax = plt.subplots(n, 4, figsize=(16, 2.4 * n), gridspec_kw={"width_ratios": [1, 1, 1, 2.2]})
    ax = np.atleast_2d(ax)
    for i, r in enumerate(rows):
        ax[i, 0].imshow(r["img_blur"]); ax[i, 1].imshow(r["img_clean"])
        if r.get("sr") is not None:
            ax[i, 2].imshow(np.clip(r["sr"], 0, 1))
        ax[i, 3].text(0, 1, f"đích : {_wrap(r['target'], 62)}\n" + "\n".join(
            f"{k:<5}: {'✓' if r[k] == r['target'] else '✗'} {_wrap(r[k], 62)}" for k in ("raw", "main", "clean")),
            va="top", fontsize=7.5, family="monospace")
        for j in range(4):
            ax[i, j].axis("off")
        if i == 0:
            for j, t in enumerate(("crop blur", "crop clean", "PSU(main)", "transcript")):
                ax[i, j].set_title(t, fontsize=9)
    fig.suptitle(title)
    _finish(fig, save)


def plot_feature_diag(diag: Dict[str, np.ndarray], save: Optional[str] = None):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.3))
    for a, k, t in ((ax[0], "cos", "cosine với token clean (ô thuộc từ)"), (ax[1], "rel", "‖x − clean‖ / ‖clean‖")):
        a.hist(diag[f"{k}_raw"], bins=40, alpha=.6, label="raw (mờ)")
        a.hist(diag[f"{k}_enh"], bins=40, alpha=.6, label="enhanced")
        a.set_title(t); a.legend()
    _finish(fig, save)


def draw_metric_outliers(rows: Sequence[Dict[str, Any]], ratio_raw: Sequence[float], ratio_clean: Sequence[float], save: Optional[str] = None,
                         max_chars: int = 160):
    """Hàng trên: histogram ed/len từng crop của raw vs clean (cắt ở 3; vạch đỏ = 1, chỗ cer_crop bị chặn). Phía dưới: các crop cực đoan
    (ảnh blur, ảnh clean, đích, đầu ra raw/clean, ed/len)."""
    plt = _plt()
    n = len(rows)
    fig = plt.figure(figsize=(15, 3.2 + 2.3 * n))
    gs = fig.add_gridspec(n + 1, 3, width_ratios=[1, 1, 2.6], height_ratios=[1.6] + [1] * n)
    ax = fig.add_subplot(gs[0, :])
    rr, rc = np.asarray(ratio_raw, dtype=float), np.asarray(ratio_clean, dtype=float)
    bins = np.linspace(0, 3, 31)
    ax.hist([np.minimum(rr, 3), np.minimum(rc, 3)], bins=bins, label=[f"raw ({int((rr > 1).sum())} crop có ed/len > 1)", f"clean ({int((rc > 1).sum())} crop có ed/len > 1)"],
            color=["C1", "C2"])
    ax.axvline(1.0, color="r", ls="--", label="ed/len = 1 (cer_crop chặn ở đây)")
    ax.set_yscale("log"); ax.set_xlabel("ed / len (cắt ở 3)"); ax.set_ylabel("số crop (log)"); ax.legend(fontsize=8)
    ax.set_title("Phân bố CER theo crop: đuôi dài ed/len > 1 chi phối CER corpus nhưng bị chặn trong cer_crop")
    for i, r in enumerate(rows):
        a0, a1, a2 = (fig.add_subplot(gs[i + 1, j]) for j in range(3))
        a0.imshow(r["img_blur"]); a1.imshow(r["img_clean"] if r.get("img_clean") is not None else r["img_blur"])
        a2.text(0, 1, f"#{r['idx']}  len={r['len']}  ed/len: raw {r['ed_raw'] / max(r['len'], 1):.2f} (ed {r['ed_raw']}) | clean {r['ed_clean'] / max(r['len'], 1):.2f} (ed {r['ed_clean']})\n"
                      f"đích : {_wrap(r['target'][:max_chars], 80)}\nraw  : {_wrap(r['raw'][:max_chars], 80)}\nclean: {_wrap(r['clean'][:max_chars], 80)}",
                va="top", fontsize=7, family="monospace")
        for a in (a0, a1, a2):
            a.axis("off")
        if i == 0:
            a0.set_title("blur", fontsize=8); a1.set_title("clean", fontsize=8)
    _finish(fig, save)
