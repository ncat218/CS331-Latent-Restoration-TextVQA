"""Gates (kiểm tra chặn) cho pipeline. Hiện có Gate_1 (Data).

Gate_1 kiểm tra: load ảnh, blur, ROI crop, OCR, căn chỉnh bbox->token, encode/decode,
ghép cặp clean/blur. Xuất visualization và ghi cờ ``gate1_passed`` vào file trạng thái
gate trong ``cfg.paths.work_root`` (``gate_state.json``).

matplotlib được import lười (chỉ khi vẽ visualization).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageChops, ImageDraw, ImageStat

from .blur import blur_image
from .charset import CHARSET, decode, encode, is_illegible, normalize
from .roi import (
    bbox_to_token_indices,
    crop_roi_from_blurred,
    expand_bbox,
    validate_bbox,
)
from .supervision import build_roi_transcript, check_alignment, words_in_roi

GATE_STATE_FILE = "gate_state.json"
GATE1_VIS_DIR = "gate1_vis"
PATCH, MERGE = 14, 2
CELL = PATCH * MERGE  # 28 px per merged token
MAX_TOKENS = 1280  # cap the simulated grid (keeps visualization small)

CHECKS = (
    "image_load", "blur", "roi_crop", "ocr", "bbox_alignment", "encode_decode", "clean_blur_pair",
)


class GateError(RuntimeError):
    """Raised when a gate fails; message names the failed check and a concrete example."""


class Gate1Error(GateError):
    def __init__(self, failures: Dict[str, List[str]]):
        self.failures = failures
        parts = [f"[{name}] {len(ex)} failure(s), e.g. {ex[0]}" for name, ex in failures.items()]
        super().__init__("Gate_1 FAILED: " + " | ".join(parts))


# ---------------------------------------------------------------- gate state

def gate_state_path(cfg) -> str:
    return os.path.join(cfg.paths.work_root, GATE_STATE_FILE)


def read_gate_state(cfg) -> Dict[str, Any]:
    p = gate_state_path(cfg)
    if os.path.isfile(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}
    return {}


def write_gate_state(cfg, **updates: Any) -> Dict[str, Any]:
    """Merge ``updates`` into the gate-state JSON file and return the new state."""
    state = read_gate_state(cfg)
    state.update(updates)
    os.makedirs(cfg.paths.work_root, exist_ok=True)
    with open(gate_state_path(cfg), "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    return state


# ---------------------------------------------------------------- helpers

def _sim_resized_size(w: int, h: int) -> Tuple[int, int]:
    """Approximate Qwen resize: round to multiples of 28, cap the number of merged tokens."""
    scale = 1.0
    if (w / CELL) * (h / CELL) > MAX_TOKENS:
        scale = math.sqrt(MAX_TOKENS * CELL * CELL / (w * h))
    rw = max(CELL, round(w * scale / CELL) * CELL)
    rh = max(CELL, round(h * scale / CELL) * CELL)
    return rw, rh


def _sample_attr(s: Any, name: str, default: Any = None) -> Any:
    if isinstance(s, dict):
        return s.get(name, default)
    return getattr(s, name, default)


def _pick_words(words, img_wh) -> list:
    """Valid words with a valid bbox, in input order."""
    return [w for w in words if validate_bbox(w.xyxy, img_wh) is None]


def _is_constant(img: Image.Image) -> bool:
    return all(hi == lo for lo, hi in img.convert("RGB").getextrema())


def _fail(failures: Dict[str, List[str]], check: str, msg: str) -> None:
    failures.setdefault(check, []).append(msg)


# ---------------------------------------------------------------- visualization

def _save_visualization(path: str, original, blurred, roi_crop, roi_xyxy, word_xyxy,
                        resized_wh, grid_hw, token_idx, title: str) -> None:
    import matplotlib  # lazy import
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
    axes[0].imshow(original); axes[0].set_title("original (clean)")
    axes[1].imshow(blurred); axes[1].set_title("blurred")
    axes[2].imshow(roi_crop); axes[2].set_title("ROI crop (from blurred)")
    axes[3].imshow(blurred); axes[3].set_title("bbox overlay")
    for xy, color in ((roi_xyxy, "lime"), (word_xyxy, "red")):
        axes[3].add_patch(Rectangle((xy[0], xy[1]), xy[2] - xy[0], xy[3] - xy[1],
                                    fill=False, edgecolor=color, linewidth=2))
    # token grid on the resized image (merged grid, 28x28 px cells)
    rw, rh = resized_wh
    mh, mw = grid_hw[0] // MERGE, grid_hw[1] // MERGE
    axes[4].imshow(blurred.resize((rw, rh)))
    axes[4].set_title(f"bbox on token grid ({mh}x{mw}), {len(token_idx)} tokens")
    for i in token_idx:
        r, c = divmod(i, mw)
        axes[4].add_patch(Rectangle((c * CELL, r * CELL), CELL, CELL, facecolor="red", alpha=0.35,
                                    edgecolor="red", linewidth=0.5))
    for c in range(mw + 1):
        axes[4].axvline(c * CELL, color="white", linewidth=0.2, alpha=0.5)
    for r in range(mh + 1):
        axes[4].axhline(r * CELL, color="white", linewidth=0.2, alpha=0.5)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


# ---------------------------------------------------------------- Gate_1

def run_gate1(cfg, samples: Sequence[Any], wordboxes: Optional[Dict[str, list]] = None,
              out_dir: Optional[str] = None) -> Dict[str, Any]:
    """Run Gate_1 (Data). Raises ``Gate1Error`` (and writes ``gate1_passed=False``) on failure.

    Args:
        cfg: Central_Config (uses blur_radius, roi_expand_ratio, gates.g1_vis_samples, paths).
        samples: TextVQA ``Sample`` objects (or dicts) with ``image_path`` and ``image_id``.
        wordboxes: ``dict[image_id, list[WordBox]]`` from ``load_textocr`` (TextOCR labels).
        out_dir: visualization directory (default ``<work_root>/gate1_vis``).

    Returns a report dict on success; also writes ``gate1_passed=True`` into gate_state.json.
    """
    wordboxes = wordboxes or {}
    out_dir = out_dir or os.path.join(cfg.paths.work_root, GATE1_VIS_DIR)
    os.makedirs(out_dir, exist_ok=True)
    n_vis_target = cfg.gates.g1_vis_samples
    failures: Dict[str, List[str]] = {}
    checked = {c: 0 for c in CHECKS}
    n_vis = 0
    n_dropped_labels = 0
    labels_seen = 0

    if not samples:
        _fail(failures, "image_load", "no samples were provided to Gate_1")

    for s in samples:
        iid = str(_sample_attr(s, "image_id"))
        path = _sample_attr(s, "image_path")
        tag = f"image_id={iid}"

        # --- image_load
        try:
            with Image.open(path) as im:
                clean = im.convert("RGB")
                clean.load()
            if clean.width <= 0 or clean.height <= 0:
                raise ValueError(f"empty image size {clean.size}")
            checked["image_load"] += 1
        except Exception as e:  # noqa: BLE001 - report any loader error with the example
            _fail(failures, "image_load", f"{tag} path={path!r}: {type(e).__name__}: {e}")
            continue

        # --- blur + clean/blur pairing
        try:
            blurred = blur_image(clean, cfg.blur_radius)
            blurred2 = blur_image(clean, cfg.blur_radius)
            checked["blur"] += 1
            if blurred.size != clean.size:
                _fail(failures, "blur", f"{tag}: size changed {clean.size} -> {blurred.size}")
            elif ImageChops.difference(blurred, blurred2).getbbox() is not None:
                _fail(failures, "blur", f"{tag}: blur is not deterministic")
            checked["clean_blur_pair"] += 1
            if blurred.size != clean.size:
                _fail(failures, "clean_blur_pair", f"{tag}: clean {clean.size} vs blur {blurred.size}")
            elif not _is_constant(clean) and ImageChops.difference(clean, blurred).getbbox() is None:
                _fail(failures, "clean_blur_pair",
                      f"{tag}: blurred image identical to clean (radius={cfg.blur_radius})")
        except Exception as e:  # noqa: BLE001
            _fail(failures, "blur", f"{tag}: {type(e).__name__}: {e}")
            continue

        # --- OCR labels
        words = wordboxes.get(iid, [])
        checked["ocr"] += 1
        valid_words = _pick_words(words, clean.size)
        if not valid_words:
            _fail(failures, "ocr", f"{tag}: no valid TextOCR word/bbox found for this image "
                                   f"({len(words)} raw word(s))")
            continue

        # --- encode/decode on every label of the image
        for w in words:
            text = (w.utf8_string or "")
            if is_illegible(text):
                continue
            labels_seen += 1
            checked["encode_decode"] += 1
            norm = normalize(text)
            if all(c in CHARSET for c in norm):
                if decode(encode(text)) != text:
                    _fail(failures, "encode_decode",
                          f"{tag}: label {text!r} -> decode(encode)={decode(encode(text))!r}")
            else:
                n_dropped_labels += 1  # out-of-charset chars are dropped by design (logged)

        # --- ROI crop (from blurred) + bbox alignment on the first valid word
        w0 = valid_words[0]
        try:
            roi_xyxy = expand_bbox(w0.xyxy, clean.size, cfg.roi_expand_ratio)
            roi_img = crop_roi_from_blurred(blurred, w0.xyxy, cfg.roi_expand_ratio)
            checked["roi_crop"] += 1
            if roi_img.width <= 0 or roi_img.height <= 0:
                _fail(failures, "roi_crop", f"{tag}: empty ROI crop for bbox {w0.xyxy}")
                continue
            if not (roi_xyxy[0] <= w0.xyxy[0] and roi_xyxy[1] <= w0.xyxy[1]
                    and roi_xyxy[2] >= min(w0.xyxy[2], clean.width)
                    and roi_xyxy[3] >= min(w0.xyxy[3], clean.height)):
                _fail(failures, "roi_crop", f"{tag}: expanded ROI {roi_xyxy} does not contain {w0.xyxy}")
            if not words_in_roi(words, roi_xyxy):
                _fail(failures, "roi_crop", f"{tag}: no word found inside ROI {roi_xyxy}")
            elif not build_roi_transcript(words, roi_xyxy):
                _fail(failures, "ocr", f"{tag}: empty ROI transcript for ROI {roi_xyxy}")
        except Exception as e:  # noqa: BLE001
            _fail(failures, "roi_crop", f"{tag}: {type(e).__name__}: {e}")
            continue

        # alignment on the simulated resized image
        rw, rh = _sim_resized_size(clean.width, clean.height)
        sx, sy = rw / clean.width, rh / clean.height
        grid_hw = (rh // PATCH, rw // PATCH)  # patch grid before Merger
        checked["bbox_alignment"] += 1
        from .data_textocr import WordBox
        sw = WordBox(image_id=iid, bbox=[w0.bbox[0] * sx, w0.bbox[1] * sy, w0.bbox[2] * sx, w0.bbox[3] * sy],
                     utf8_string=w0.utf8_string)
        al = check_alignment(sw, grid_hw, PATCH, MERGE)
        if not al.ok:
            _fail(failures, "bbox_alignment",
                  f"{tag}: word {w0.utf8_string!r} bbox(resized)={[round(v, 1) for v in sw.xyxy]} "
                  f"grid={grid_hw}: {'; '.join(al.reasons)}")

        # --- visualization
        if n_vis < n_vis_target:
            try:
                vp = os.path.join(out_dir, f"gate1_sample_{n_vis:02d}_{iid}.png")
                _save_visualization(
                    vp, clean, blurred, roi_img, roi_xyxy, list(w0.xyxy), (rw, rh), grid_hw,
                    al.token_indices, f"{tag} word={w0.utf8_string!r}")
                n_vis += 1
            except Exception as e:  # noqa: BLE001
                _fail(failures, "image_load", f"visualization failed for {tag}: {type(e).__name__}: {e}")

    if n_vis < n_vis_target and not failures:
        _fail(failures, "image_load",
              f"only {n_vis} visualization(s) produced, need g1_vis_samples={n_vis_target} "
              f"(got {len(samples)} sample(s))")

    report = {
        "checked": checked,
        "num_samples": len(samples),
        "num_visualizations": n_vis,
        "vis_dir": out_dir,
        "labels_checked": labels_seen,
        "labels_with_dropped_chars": n_dropped_labels,
    }
    if failures:
        write_gate_state(cfg, gate1_passed=False,
                         gate1_failures={k: v[:3] for k, v in failures.items()})
        raise Gate1Error(failures)
    write_gate_state(cfg, gate1_passed=True, gate1_report=report)
    return report


# =============================================================================== notebook 02: Gate_1b, Gate_2, Gate_3
GATE_KEYS_FOR_TRAINING = ("gate1_passed", "gate1b_passed", "gate2_passed", "gate3_passed")


class Gate2Error(GateError):
    pass


class Gate3Error(GateError):
    pass


def write_nb02_gate(cfg, name: str, passed: bool, **extra: Any) -> Dict[str, Any]:
    """Ghi ``<name>_passed`` + hash config (để gate cũ không bị dùng lại khi cấu hình mô hình/dữ liệu đã đổi)."""
    from .checkpoint import config_hash
    h, old = config_hash(cfg), read_gate_state(cfg)
    if old.get("gate_cfg_hash") not in (None, h):       # gate cũ của cấu hình khác: bỏ, tránh dùng nhầm
        stale = {f"{n}_{s}": None for n in ("gate1b", "gate2", "gate3") for s in ("passed", "report")}
        write_gate_state(cfg, **stale)
    return write_gate_state(cfg, **{f"{name}_passed": bool(passed), f"{name}_report": extra}, gate_cfg_hash=h)


def require_gates(cfg, names: Sequence[str] = GATE_KEYS_FOR_TRAINING) -> Dict[str, Any]:
    """Từ chối huấn luyện đầy đủ nếu một gate chưa đạt (hoặc gate được ghi bởi cấu hình khác)."""
    from .checkpoint import config_hash
    st = read_gate_state(cfg)
    missing = [n for n in names if st.get(n) is not True]
    if missing:
        raise GateError("Từ chối huấn luyện đầy đủ: gate chưa đạt/chưa chạy: " + ", ".join(missing)
                        + f" (gate_state: { {k: st.get(k) for k in names} })")
    h = st.get("gate_cfg_hash")
    if h is not None and h != config_hash(cfg):
        raise GateError(f"Từ chối huấn luyện: gate_state ghi bởi cấu hình khác (hash {h} != {config_hash(cfg)}); chạy lại Gate_2/3.")
    return st


def raise_if_failed(result: Dict[str, Any], exc=GateError) -> None:
    if not result["passed"]:
        raise exc(result.get("message", "gate failed"))


# ---------------------------------------------------------------- Gate_1b: dữ liệu huấn luyện
def run_gate1b(cfg, renders: Sequence[Any]) -> Dict[str, Any]:
    """Kiểm tra các CropRender (cần ``clean_full``): crop = cắt từ ảnh ĐÃ BLUR toàn ảnh, cặp clean/blur cùng hộp, hộp từ
    nằm trong crop và ô token giao với từ, nhãn mã hoá/giải mã đúng. Ghi ``gate1b_passed``."""
    from .data_textocr import WordBox
    from .qwen_wrap import fit_roi_crop
    from .train_data import supervision_report

    fails: List[str] = []
    checked = {"crop_from_blurred": 0, "pair_same_box": 0, "encode_decode": 0, "box_alignment": 0, "words_present": 0}
    for r in renders:
        tag = r.key
        if r.clean_full is None:
            fails.append(f"{tag}: thiếu clean_full để kiểm tra")
            continue
        blurred = blur_image(r.clean_full, cfg.blur_radius)
        ref = fit_roi_crop(blurred.crop(r.crop_box))
        checked["crop_from_blurred"] += 1
        if ref.size != r.blur_crop.size or ImageChops.difference(ref, r.blur_crop).getbbox() is not None:
            fails.append(f"{tag}: blur_crop khác crop cắt từ ảnh blur toàn ảnh")
        checked["pair_same_box"] += 1
        if r.clean_crop.size != r.blur_crop.size:
            fails.append(f"{tag}: crop clean {r.clean_crop.size} != crop blur {r.blur_crop.size}")
        elif not _is_constant(r.clean_crop) and ImageChops.difference(r.clean_crop, r.blur_crop).getbbox() is None:
            fails.append(f"{tag}: crop clean giống hệt crop blur")
        checked["words_present"] += 1
        if not r.words:
            fails.append(f"{tag}: crop không có từ nào")
        mh, mw = r.merged_hw
        W, H = r.blur_crop.size
        if (W, H) != (mw * CELL, mh * CELL):
            fails.append(f"{tag}: crop {W}x{H} không phải bội số 28 của lưới {mh}x{mw}")
        for w in r.words:
            checked["encode_decode"] += 1
            if w.ids != encode(w.text) or decode(w.ids) != normalize(w.text):
                fails.append(f"{tag}: nhãn {w.text!r} -> ids -> {decode(w.ids)!r}")
            checked["box_alignment"] += 1
            x1, y1, x2, y2 = w.box
            if not (0 <= x1 < x2 <= W + 1e-6 and 0 <= y1 < y2 <= H + 1e-6):
                fails.append(f"{tag}: hộp từ {w.text!r} {w.box} nằm ngoài crop {W}x{H}")
                continue
            al = check_alignment(WordBox(r.image_id, [x1, y1, x2 - x1, y2 - y1], w.text), (mh * 2, mw * 2), PATCH, MERGE)
            if not al.ok:
                fails.append(f"{tag}: từ {w.text!r}: {'; '.join(al.reasons)}")
    rep = supervision_report(renders)
    res = {"passed": not fails, "checked": checked, "failures": fails[:5], "supervision": rep,
           "message": "Gate_1b FAILED: " + " | ".join(fails[:3])}
    write_nb02_gate(cfg, "gate1b", res["passed"], checked=checked, supervision={k: v for k, v in rep.items() if k != "label_len_hist"},
                    failures=fails[:5])
    return res


# ---------------------------------------------------------------- Gate_2: kiến trúc
def check_patch_order(preprocess, mean, std, cells: int = 16) -> Tuple[bool, float]:
    """4 patch liên tiếp sau processor = một ô 28x28 (merge 2x2) và ô thứ u ở vị trí row-major u.
    Ảnh tổng hợp: màu mỗi ô = f(hàng, cột); so với màu kỳ vọng sau chuẩn hoá (mean/std của processor)."""
    import numpy as np

    n = cells * CELL
    arr = np.zeros((n, n, 3), np.uint8)
    for r in range(cells):
        for c in range(cells):
            arr[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = (10 + 14 * r, 10 + 14 * c, 100)
    pv, grid = preprocess(Image.fromarray(arr))
    pv = pv.reshape(-1, 4, 3, 2 * PATCH * PATCH).float()               # (units, 4 patch, C, T*14*14)
    got = pv.mean(dim=-1)                                              # (units, 4, 3)
    mean_t, std_t = np.asarray(mean, np.float32), np.asarray(std, np.float32)
    err = 0.0
    for u in range(cells * cells):
        r, c = divmod(u, cells)
        exp = (np.asarray([10 + 14 * r, 10 + 14 * c, 100], np.float32) / 255.0 - mean_t) / std_t
        err = max(err, float(np.abs(got[u].numpy() - exp[None, :]).max()))
    return err < 1e-2, err


def _row(rows, name, ok, detail):
    rows.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})


def run_gate2(cfg, visual, processor, preprocess, samples: Sequence[Any], models: Dict[str, Any], device,
              pair_images: Optional[Tuple[Image.Image, Image.Image]] = None) -> Dict[str, Any]:
    """Gate_2 trên model thật (xem notebook 02). ``models`` là bộ model THROWAWAY (sẽ bị đổi trọng số bởi 1 bước optimizer).
    Trả ``{"passed", "rows"}``; không raise (notebook in bảng rồi gọi ``raise_if_failed``)."""
    import torch
    from . import qwen_wrap as qw
    from .train import sample_losses, extract_item

    rows: List[Dict[str, Any]] = []
    levels = list(cfg.vit_tap_levels)
    sample = samples[0]
    merge, wsz, patch = qw._vision_geometry(visual)

    # 1) thứ tự patch của processor
    ip = getattr(processor, "image_processor", processor)
    ok, err = check_patch_order(preprocess, ip.image_mean, ip.image_std)
    _row(rows, "processor: 4 patch liên tiếp = 1 ô merge, ô u ở hàng-cột row-major", ok, f"max|got-expected|={err:.2e}")

    # 2) thứ tự cửa sổ trên model thật
    grid = torch.as_tensor(sample.grid_thw).reshape(1, 3).long()
    cap = {}
    h = visual.blocks[levels[-1]].register_forward_hook(lambda _m, _i, o: cap.__setitem__("last", qw._hook_tensor(o).detach()))
    try:
        with torch.no_grad():
            p0 = next(visual.parameters())
            ref = qw.merged_from_output(visual(sample.pixel_values.to(p0.device, p0.dtype), grid_thw=grid.to(p0.device))).detach()
    finally:
        h.remove()
    wi = qw.window_index(grid, merge, wsz, patch).to(ref.device)
    last = cap["last"]
    rm = qw.regroup_level(last, wi, merge)
    with torch.no_grad():
        recon = visual.merger(rm.reshape(-1, last.shape[1]))
        wrong = visual.merger(last)                     # không đảo hoán vị: phải SAI nếu lưới có >1 cửa sổ
    rel = ((recon - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-6)).max().item()
    nontrivial = not torch.equal(wi, torch.arange(wi.numel(), device=wi.device))
    rel_wrong = ((wrong - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-6)).max().item()
    _row(rows, "window order: merger(regroup(hidden block cuối)) == output vision (max rel theo token)", rel < 1e-4,
         f"max rel={rel:.2e}; thứ tự cửa sổ khác row-major: {nontrivial}; nếu KHÔNG đảo thì sai {rel_wrong:.2e}")
    if nontrivial:
        _row(rows, "window order: kiểm tra có sức phát hiện (bỏ đảo -> sai rõ rệt)", rel_wrong > 1e-3, f"rel_wrong={rel_wrong:.2e}")

    # 3) shape từng level + routing đa level
    feats = qw.vision_features(visual, sample.pixel_values, sample.grid_thw, levels)
    mh, mw = feats.merged_hw
    shapes = [tuple(l.shape) for l in feats.levels]
    _row(rows, f"shape: mỗi level (N_merged, {cfg.enhancer.level_dim}) row-major", all(s == (mh * mw, cfg.enhancer.level_dim) for s in shapes),
         f"levels {levels}: {shapes}; post {tuple(feats.post.shape)}; lưới merged {mh}x{mw}")
    dpost = ((feats.post - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-6)).max().item()
    _row(rows, "vision_features.post == output vision gốc (chạy lại, max rel theo token)", dpost < 1e-5, f"max rel={dpost:.2e}")
    enh = models["enhancer"]
    # Enhancer thật khởi tạo lớp cuối = 0 (lúc đầu out == post). Kiểm tra đó ở đây, rồi cho bộ model THROWAWAY này một lớp
    # cuối nhỏ khác 0 để các kiểm tra đường đi (vị trí token, gradient tới mọi tham số) có tín hiệu để đo.
    with torch.no_grad():
        ident0 = torch.equal(enh(feats.levels, feats.post.to(device), feats.merged_hw), feats.post.to(device))
        enh.out.weight.normal_(0.0, 0.02, generator=torch.Generator(device=enh.out.weight.device).manual_seed(0))
    _row(rows, "Enhancer khởi tạo = identity (lớp cuối zero-init: out == post)", ident0,
         "out == post từng bit" if ident0 else "out != post lúc khởi tạo")
    with torch.no_grad():
        out = enh(feats.levels, feats.post.to(device), feats.merged_hw)
    _row(rows, "Enhancer: shape ra == shape token vào", tuple(out.shape) == tuple(feats.post.shape), f"{tuple(feats.post.shape)} -> {tuple(out.shape)}")
    _row(rows, "routing: số level truyền vào == len(vit_tap_levels)", len(feats.levels) == len(levels) == enh.n_levels,
         f"{len(feats.levels)} level (block {levels})")
    try:
        enh(feats.levels[:-1], feats.post, feats.merged_hw)
        thrown = False
    except AssertionError:
        thrown = True
    _row(rows, "routing: truyền thiếu 1 level bị assertion chặn", thrown, "AssertionError" if thrown else "KHÔNG báo lỗi")

    # 4) thứ tự/vị trí token: nhiễu động tại (r0,c0) chỉ ảnh hưởng ô 3x3 quanh nó (lưới không vuông 5x7)
    g = torch.Generator().manual_seed(0)
    th, tw, r0, c0 = 5, 7, 1, 5
    lv = [torch.randn(th * tw, cfg.enhancer.level_dim, generator=g).to(device) for _ in levels]
    po = torch.randn(th * tw, cfg.enhancer.d_model, generator=g).to(device)
    with torch.no_grad():
        a = enh(lv, po, (th, tw))
        k = r0 * tw + c0
        lv2 = [x.clone() for x in lv]
        po2 = po.clone()
        for x in lv2:      # nhiễu ngẫu nhiên (hằng số +1 bị LayerNorm triệt tiêu)
            x[k] += torch.randn(x.shape[1], generator=g).to(device)
        po2[k] += torch.randn(po.shape[1], generator=g).to(device)
        b = enh(lv2, po2, (th, tw))
    changed = ((a - b).abs().amax(dim=1) > 1e-6).view(th, tw).cpu()
    expect = torch.zeros(th, tw, dtype=torch.bool)
    expect[max(r0 - 1, 0):r0 + 2, max(c0 - 1, 0):c0 + 2] = True
    _row(rows, "thứ tự/vị trí token: đổi 1 token chỉ làm đổi đúng ô 3x3 quanh nó (lưới 5x7, không bị hoán vị/transposed)",
         torch.equal(changed, expect), f"ô thay đổi={int(changed.sum())}, kỳ vọng={int(expect.sum())}")

    # 5) Global tokens bất biến + injection trên cặp ảnh thật qua processor thật
    if pair_images is None:
        _row(rows, "global tokens bất biến (cặp ảnh qua processor)", False, "thiếu pair_images")
    else:
        g_img, r_img = pair_images
        msgs = qw.build_messages(g_img, "What is written?", r_img, cfg.prompt_template)
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = processor(text=[text], images=[g_img, qw.fit_roi_crop(r_img)], return_tensors="pt")
        gthw = inp["image_grid_thw"]
        with torch.no_grad():
            p0 = next(visual.parameters())
            allv = qw.merged_from_output(visual(inp["pixel_values"].to(p0.device, p0.dtype), grid_thw=gthw.to(p0.device))).detach()
        counts = qw.n_roi_tokens(gthw, merge)
        roi_alone = qw.vision_features(visual, inp["pixel_values"][sum(c * 4 for c in counts[:1]):], gthw[1:], levels)
        d = ((allv[counts[0]:] - roi_alone.post).norm(dim=1) / roi_alone.post.norm(dim=1).clamp_min(1e-6)).max().item()
        # Ngưỡng 1e-2: ROI chạy chung với ảnh global dùng ma trận lớn hơn -> thứ tự cộng FP32 khác -> lệch làm tròn
        # (đo trên Kaggle: max ~1e-3). Rò rỉ attention thật sẽ cho lệch ~1e-1 trở lên; kiểm tra riêng ở dòng dưới.
        _row(rows, "ROI chạy riêng == ROI chạy chung với ảnh toàn cục (mỗi ảnh một cửa sổ attention riêng)", d < 1e-2, f"max rel={d:.2e}")
        # Phép thử rò rỉ có sức phát hiện: thay ảnh global bằng ảnh nhiễu, ROI phải gần như không đổi.
        import numpy as _np
        g_noise = Image.fromarray(_np.random.default_rng(0).integers(0, 256, (g_img.size[1], g_img.size[0], 3), dtype=_np.uint8))
        msgs_n = qw.build_messages(g_noise, "What is written?", r_img, cfg.prompt_template)
        text_n = processor.apply_chat_template(msgs_n, tokenize=False, add_generation_prompt=True)
        inp_n = processor(text=[text_n], images=[g_noise, qw.fit_roi_crop(r_img)], return_tensors="pt")
        with torch.no_grad():
            allv_n = qw.merged_from_output(visual(inp_n["pixel_values"].to(p0.device, p0.dtype),
                                                  grid_thw=inp_n["image_grid_thw"].to(p0.device))).detach()
        n0n = qw.n_roi_tokens(inp_n["image_grid_thw"], merge)[0]
        roi_j = allv[counts[0]:]
        dl = ((allv_n[n0n:] - roi_j).norm(dim=1) / roi_j.norm(dim=1).clamp_min(1e-6)).max().item()
        _row(rows, "không rò rỉ giữa 2 ảnh: thay ảnh global bằng ảnh nhiễu, ROI token gần như không đổi", dl < 1e-2,
             f"max rel={dl:.2e}")
        with torch.no_grad():
            new_roi = enh(roi_alone.levels, roi_alone.post, roi_alone.merged_hw)
        injected = qw.inject_tokens(allv, new_roi, gthw, roi_index=1, merge=merge)
        glob_same = torch.equal(injected[:counts[0]], allv[:counts[0]])
        roi_same = torch.equal(injected[counts[0]:], new_roi) and not torch.equal(injected[counts[0]:], allv[counts[0]:])
        _row(rows, "global tokens giống hệt từng bit trước/sau Enhancer; ROI đã bị thay; số lượng không đổi",
             glob_same and roi_same and injected.shape == allv.shape, f"global {counts[0]} token, ROI {counts[1]} token")
        tid = qw.get_image_token_id(processor)
        mask = qw.build_roi_mask(inp["input_ids"], tid, gthw, 1, merge)
        base = torch.zeros(inp["input_ids"].reshape(-1).shape[0], allv.shape[1], device=allv.device)
        scat = qw.scatter_image_embeds(base, inp["input_ids"], tid, injected)
        ids = inp["input_ids"].reshape(-1)
        ok_scatter = (int(mask.sum()) == counts[1] and torch.equal(scat[mask.to(scat.device)], new_roi.to(scat.dtype))
                      and bool((scat[~(ids == tid).to(scat.device)] == 0).all())
                      and torch.equal(scat[(ids == tid).to(scat.device) & ~mask.to(scat.device)], allv[:counts[0]]))
        _row(rows, "scatter vào chuỗi: ROI đúng vị trí image token thứ 2, global nguyên vẹn, ngoài image token không đổi", ok_scatter,
             f"mask ROI={int(mask.sum())} token; input_ids/grid không bị sửa")

    # 6) gradient hữu hạn, khác 0 tới MỌI tham số; không gradient vào Qwen
    for m in models.values():
        m.zero_grad(set_to_none=True)
    for s in samples[:2]:
        f, pc = extract_item(visual, s, cfg, "head_clean" in models)
        L = sample_losses(models, f.to(device), None if pc is None else pc.to(device), s, cfg, device)
        L["main"].backward()
        for k in ("raw", "clean"):
            if k in L:
                L[k].backward()
    bad = []
    for name, m in models.items():
        for pn, p in m.named_parameters():
            if p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.norm()) == 0.0:
                bad.append(f"{name}.{pn}")
    ntot = sum(1 for m in models.values() for _ in m.parameters())
    _row(rows, "gradient: hữu hạn và khác 0 tới mọi tham số Enhancer/head/PSU/probe", not bad,
         f"{ntot - len(bad)}/{ntot} tham số OK" + (f"; LỖI: {bad[:4]}" if bad else ""))
    _row(rows, "gradient: không có gradient nào vào Qwen vision (đường vision no_grad, Enhancer đứng sau Merger)",
         all(p.grad is None for p in visual.parameters()), "visual.*.grad = None")

    # 7) Qwen frozen và không đổi sau 1 bước optimizer
    vis_params = list(visual.parameters())
    snap = [p.detach().clone() for p in vis_params]
    train_params = [p for m in models.values() for p in m.parameters()]
    overlap = {id(p) for p in train_params} & {id(p) for p in vis_params}
    opt = torch.optim.AdamW(train_params, lr=1e-3)
    before = [p.detach().clone() for p in models["enhancer"].parameters()]
    opt.step()
    moved = any(not torch.equal(b, p) for b, p in zip(before, models["enhancer"].parameters()))
    same = all(torch.equal(a, b) for a, b in zip(snap, vis_params))
    _row(rows, "Qwen: mọi tham số requires_grad=False", not any(p.requires_grad for p in vis_params), f"{len(vis_params)} tensor vision")
    _row(rows, "Qwen: không tham số nào nằm trong optimizer", not overlap, f"giao={len(overlap)}")
    _row(rows, "Qwen: không đổi từng bit sau 1 bước optimizer (Enhancer thì đổi)", same and moved, f"vision đổi: {not same}; Enhancer đổi: {moved}")
    del snap

    passed = all(r["result"] == "PASS" for r in rows)
    failed = [r["check"] for r in rows if r["result"] == "FAIL"]
    res = {"passed": passed, "rows": rows, "message": "Gate_2 FAILED: " + "; ".join(failed)}
    write_nb02_gate(cfg, "gate2", passed, failed=failed)
    return res


# ---------------------------------------------------------------- Gate_3: overfit tập nhỏ
def run_gate3(cfg, items: Sequence[Any], device) -> Dict[str, Any]:
    """Overfit ``items`` (CachedItem, tập nhỏ cố định) tối đa ``g3_max_steps`` step. Mô hình MỚI (không dùng lại cho train đầy đủ).
    Không raise (để notebook vẽ hình trước); dùng ``raise_if_failed``."""
    import numpy as np
    from .train import build_models, build_optimizers, do_step, predict_items, summarize

    g = cfg.gates
    models = build_models(cfg, device)
    # lr cố định + full batch (cả 32 crop mỗi step): khớp thí nghiệm chẩn đoán trên Kaggle, nơi head BiLSTM
    # học thuộc 32 crop (CER 0) sau ~400-600 step. Bản cũ (8 crop/step, 300 step, cosine) học ít hơn ~4 lần nên FAIL.
    opts, scheds = build_optimizers(cfg, models, g.g3_lr, g.g3_max_steps, warmup=20, constant=True)
    bs = min(g.g3_batch, len(items))
    hist, evals = [], []
    passed_at = None
    for step in range(g.g3_max_steps):
        batch = [items[(step * bs + i) % len(items)] for i in range(bs)]
        st = do_step(models, opts, scheds, [batch], cfg, device, None, bs)
        st["step"] = step + 1
        hist.append(st)
        if (step + 1) % g.g3_log_every == 0 or step + 1 == g.g3_max_steps:
            recs = predict_items(models, items, cfg, device)
            ev = summarize(recs)
            ev["step"] = step + 1
            evals.append(ev)
            m = ev["main"]
            if m["cer"] <= g.g3_cer_max and m["word_acc"] >= g.g3_word_acc_min and passed_at is None:
                passed_at = step + 1
                break
    recs = predict_items(models, items, cfg, device)
    final = summarize(recs)
    first = float(np.mean([h["rec"] for h in hist[:10]]))
    last = float(np.mean([h["rec"] for h in hist[-10:]]))
    ident = float(np.mean([h["ident_med"] for h in hist[-10:]]))
    checks = {
        "loss giảm (rec cuối <= g3_loss_drop x đầu)": (last <= g.g3_loss_drop * first, f"{first:.3f} -> {last:.3f}"),
        f"CER main <= {g.g3_cer_max}": (final["main"]["cer"] <= g.g3_cer_max, f"{final['main']['cer']:.3f}"),
        f"word accuracy main >= {g.g3_word_acc_min}": (final["main"]["word_acc"] >= g.g3_word_acc_min, f"{final['main']['word_acc']:.3f}"),
        f"Enhancer không là identity (median ‖out−in‖/‖in‖ > {g.g3_identity_eps})": (ident > g.g3_identity_eps, f"{ident:.4f}"),
        "mọi số hữu hạn": (all(np.isfinite([h["rec"], h["grad_norm_main"]]).all() for h in hist), ""),
    }
    passed = all(v[0] for v in checks.values())
    res = {"passed": passed, "checks": {k: {"ok": bool(v[0]), "value": v[1]} for k, v in checks.items()}, "history": hist,
           "evals": evals, "final": final, "records": recs, "steps_run": len(hist), "passed_at": passed_at, "models": models,
           "message": "Gate_3 FAILED: " + "; ".join(k for k, v in checks.items() if not v[0])}
    res["diagnosis"] = [] if passed else gate3_diagnosis(cfg, res, items)
    write_nb02_gate(cfg, "gate3", passed, final=final, steps_run=len(hist), checks=res["checks"])
    return res


def gate3_diagnosis(cfg, res: Dict[str, Any], items: Sequence[Any]) -> List[str]:
    """Danh sách kiểm tra chẩn đoán (Requirement 16.8) kèm số đo cụ thể."""
    T = cfg.rec_head.seq_len
    lens = [len(w.ids) for it in items for w in it.sample.words]
    cols = [w.cols for it in items for w in it.sample.words]
    f = res["final"]
    out = [f"1. Nhãn encode/decode: đã kiểm ở Gate_1b; nếu chưa chạy hãy chạy lại.",
           f"2. Căn chỉnh hộp từ -> ô token: Gate_1b; hiện có {sum(c <= 1 for c in cols)}/{len(cols)} từ chỉ trải 1 cột token.",
           f"3. T={T} so với độ dài nhãn: max {max(lens)}, trung bình {sum(lens) / len(lens):.1f}; "
           f"{sum(2 * n + 1 > T for n in lens)}/{len(lens)} từ cần T >= 2L+1 > T (CTC không thể phát hết ký tự lặp).",
           f"4. Tốc độ học: lr={cfg.gates.g3_lr}; loss rec {res['checks'][next(iter(res['checks']))]['value']}. "
           "Thử tăng g3_max_steps hoặc lr nếu loss còn giảm đều.",
           f"5. Identity collapse: median ‖out−in‖/‖in‖ = {res['checks'][[k for k in res['checks'] if 'identity' in k][0]]['value']}."]
    if "raw" in f and "clean" in f:
        out.append(f"6. So sánh probe: main CER {f['main']['cer']:.3f}, raw {f['raw']['cer']:.3f}, clean {f['clean']['cer']:.3f}. "
                   "Nếu probe_clean cũng không fit được -> lỗi head/nhãn/căn chỉnh (không phải Enhancer); "
                   "nếu probe_clean fit nhưng main không -> lỗi Enhancer/lr/PSU (thử use_psu=False).")
    return out
