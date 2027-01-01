"""Dữ liệu huấn luyện cho notebook 02: 'contextual ROI crop' từ ảnh TextVQA-train + nhãn TextOCR.

Mỗi mẫu: chọn một từ hạt giống, mở rộng thành hộp ngữ cảnh có diện tích ~ phân phối ROI lúc eval, mở rộng 20% + clip
(như ROI eval), cắt từ ảnh ĐÃ BLUR toàn ảnh (blur 2.0 như eval), rồi ``fit_roi_crop`` y như Config_C. Crop clean (cùng hộp)
là đích của PSU và là đầu vào của probe_clean. Mọi thứ xác định theo (seed, image_id, word_idx, variant).
Nhãn: TẤT CẢ từ hợp lệ có >= 50% diện tích trong crop (``supervision.words_in_roi``), không bao giờ một từ ngẫu nhiên.
"""
from __future__ import annotations

import math
import os
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .blur import blur_image
from .charset import encode, is_encodable
from .data_textocr import WordBox
from .enhancer import word_cell_span
from .qwen_wrap import fit_roi_crop
from .roi import expanded_int_box
from .supervision import _is_valid_word, order_reading, words_in_roi

CELL = 28
Z90 = 1.2815515655446004  # phân vị 90% của chuẩn tắc


class NoWordsError(RuntimeError):
    """Crop không có từ nào dùng được (hiếm; dataset thử từ hạt giống khác)."""


# ----------------------------------------------------------------------------- phân phối diện tích
def fit_lognormal(median: float, p90: float) -> Tuple[float, float]:
    """(mu, sigma) của log-normal có median và phân vị 90% cho trước."""
    if not (0 < median < p90):
        raise ValueError(f"cần 0 < median < p90, nhận {median}, {p90}")
    return math.log(median), (math.log(p90) - math.log(median)) / Z90


def eval_roi_areas(manifest) -> List[float]:
    """Diện tích (pixel ảnh gốc) của ROI mở rộng trong Manifest, chỉ ROI thật (bỏ ``full_image``)."""
    out = []
    for e in manifest.entries:
        if getattr(e, "roi_fallback", None):
            continue
        x1, y1, x2, y2 = e.roi_bbox_expanded
        out.append(max(0.0, (x2 - x1) * (y2 - y1)))
    return out


def area_params(cfg, eval_areas: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """Tham số log-normal: lấy từ ROI eval thật nếu có, nếu không dùng median/p90 trong config (đo ở notebook 01)."""
    if eval_areas is not None and len(eval_areas) >= 50:
        med, p90 = float(np.median(eval_areas)), float(np.percentile(eval_areas, 90))
        src = f"Manifest (n={len(eval_areas)})"
    else:
        med, p90, src = cfg.data.area_median_px, cfg.data.area_p90_px, "config (đo ở notebook 01)"
    mu, sigma = fit_lognormal(med, p90)
    return {"mu": mu, "sigma": sigma, "median": med, "p90": p90, "source": src}


# ----------------------------------------------------------------------------- hộp ngữ cảnh + render
def sample_context_box(word_xyxy: Sequence[float], img_wh: Tuple[int, int], rng: np.random.Generator,
                       mu: float, sigma: float, aspect_sigma: float = 0.3, expand: float = 0.2) -> List[float]:
    """Hộp ngữ cảnh chứa từ hạt giống; sau khi mở rộng ``expand`` mỗi phía, diện tích ~ LogNormal(mu, sigma)
    (nhưng không nhỏ hơn chính từ), tỉ lệ khung ngẫu nhiên, vị trí từ trong hộp ngẫu nhiên."""
    W, H = img_wh
    x1, y1, x2, y2 = (float(v) for v in word_xyxy)
    bw, bh = x2 - x1, y2 - y1
    target = math.exp(mu + sigma * float(rng.standard_normal()))
    k = math.sqrt(max(1.0, target / ((1 + 2 * expand) ** 2 * bw * bh)))
    r = math.exp(aspect_sigma * float(rng.standard_normal()))
    Wb, Hb = min(bw * max(1.0, k * r), W), min(bh * max(1.0, k / r), H)

    def place(lo_word, hi_word, size, limit):
        lo, hi = max(hi_word - size, 0.0), min(lo_word, limit - size)
        if lo > hi:
            lo = hi = min(max(lo_word, 0.0), max(limit - size, 0.0))
        return float(rng.uniform(lo, hi)) if hi > lo else lo

    bx, by = place(x1, x2, Wb, W), place(y1, y2, Hb, H)
    return [bx, by, bx + Wb, by + Hb]


@dataclass
class WordLabel:
    text: str
    ids: List[int]
    box: List[float]          # [x1, y1, x2, y2] trong toạ độ pixel của crop ĐÃ resize (lưới token 28 px)
    rows: int = 0             # số hàng ô token mà từ trải qua (chiều cao từ theo token)
    cols: int = 0


@dataclass
class CropRender:
    key: str
    image_id: str
    word_idx: int
    crop_box: Tuple[int, int, int, int]
    context_box: List[float]
    blur_crop: Image.Image    # đã fit_roi_crop (đầu vào Config-C-giống)
    clean_crop: Image.Image   # cùng hộp, cùng kích thước
    words: List[WordLabel]
    skipped: Dict[str, int]
    area_px: int              # diện tích crop (pixel ảnh gốc) trước resize
    merged_hw: Tuple[int, int]
    clean_full: Optional[Image.Image] = None


def key_seed(seed: int, image_id: str, word_idx: int, variant: int) -> List[int]:
    return [int(seed), zlib.crc32(str(image_id).encode()), int(word_idx), int(variant)]


def render_crop(clean: Image.Image, words: Sequence[WordBox], word_idx: int, cfg, mu: float, sigma: float,
                variant: int = 0, image_id: Optional[str] = None, keep_full: bool = False,
                blurred: Optional[Image.Image] = None) -> CropRender:
    """Dựng một crop huấn luyện (xem docstring module). Thuần theo (seed, image_id, word_idx, variant)."""
    image_id = str(image_id if image_id is not None else words[word_idx].image_id)
    rng = np.random.default_rng(key_seed(cfg.seed, image_id, word_idx, variant))
    seed_word = words[word_idx]
    ctx = sample_context_box(seed_word.xyxy, clean.size, rng, mu, sigma, cfg.data.aspect_sigma, cfg.roi_expand_ratio)
    box = expanded_int_box(ctx, clean.size, cfg.roi_expand_ratio)
    blurred = blurred if blurred is not None else blur_image(clean, cfg.blur_radius)  # blur TOÀN ảnh rồi mới crop (như eval)
    blur_raw, clean_raw = blurred.crop(box), clean.crop(box)
    cw, ch = blur_raw.size
    blur_crop, clean_crop = fit_roi_crop(blur_raw), fit_roi_crop(clean_raw)
    assert blur_crop.size == clean_crop.size
    nw, nh = blur_crop.size
    sx, sy = nw / cw, nh / ch
    mh, mw = nh // CELL, nw // CELL
    inside = order_reading(words_in_roi(words, list(box), cfg.data.min_inside))
    labels: List[WordLabel] = []
    skipped = {"too_long": 0, "no_cells": 0, "out_of_charset": 0}
    for w in inside:
        text = (w.utf8_string or "").strip()
        if not is_encodable(text):        # vd '£23m.': encode bỏ '£' -> nhãn lệch với ảnh -> không supervise từ này
            skipped["out_of_charset"] += 1
            continue
        ids = encode(text)
        if len(ids) > cfg.rec_head.max_label_len:
            skipped["too_long"] += 1
            continue
        x1, y1, x2, y2 = w.xyxy
        b = [min(max(x1 - box[0], 0.0), cw) * sx, min(max(y1 - box[1], 0.0), ch) * sy,
             min(max(x2 - box[0], 0.0), cw) * sx, min(max(y2 - box[1], 0.0), ch) * sy]
        try:
            r0, r1, c0, c1 = word_cell_span(b, (mh, mw))
        except ValueError:
            skipped["no_cells"] += 1
            continue
        labels.append(WordLabel((w.utf8_string or "").strip(), ids, b, r1 - r0 + 1, c1 - c0 + 1))
    if not labels:
        raise NoWordsError(f"{image_id}#{word_idx}: crop {box} không có từ dùng được ({skipped})")
    return CropRender(key=f"{image_id}|{word_idx}|{variant}", image_id=image_id, word_idx=word_idx, crop_box=box,
                      context_box=ctx, blur_crop=blur_crop, clean_crop=clean_crop, words=labels, skipped=skipped,
                      area_px=cw * ch, merged_hw=(mh, mw), clean_full=clean if keep_full else None)


# ----------------------------------------------------------------------------- mẫu cho model
@dataclass
class CropSample:
    key: str
    image_id: str
    crop_box: Tuple[int, int, int, int]
    words: List[WordLabel]
    skipped: Dict[str, int]
    area_px: int
    merged_hw: Tuple[int, int]
    pixel_values: Any = None            # (N_pre, 1176) ảnh blur
    grid_thw: Tuple[int, int, int] = (1, 0, 0)
    pixel_values_clean: Any = None
    target: Any = None                  # uint8 (s*mh, s*mw, 3): crop clean thu nhỏ, đích của PSU
    vis: Optional[Dict[str, Any]] = None  # ảnh để vẽ (blur_crop, clean_crop, uint8) khi keep_images


def to_sample(r: CropRender, preprocess: Callable, cfg, with_clean: bool = True, with_target: bool = True,
              keep_images: bool = False) -> CropSample:
    pv, grid = preprocess(r.blur_crop)
    mh, mw = r.merged_hw
    assert tuple(grid) == (1, mh * 2, mw * 2), f"processor đổi kích thước crop: grid {grid} vs {(1, mh * 2, mw * 2)}"
    s = CropSample(r.key, r.image_id, r.crop_box, r.words, r.skipped, r.area_px, r.merged_hw, pv, tuple(grid))
    if with_clean:
        s.pixel_values_clean, g2 = preprocess(r.clean_crop)
        assert tuple(g2) == tuple(grid)
    if with_target:
        sc = cfg.psu.scale
        s.target = np.asarray(r.clean_crop.resize((sc * mw, sc * mh), Image.BICUBIC), dtype=np.uint8)
    if keep_images:
        s.vis = {"blur_crop": np.asarray(r.blur_crop), "clean_crop": np.asarray(r.clean_crop)}
    return s


# ----------------------------------------------------------------------------- pool từ hạt giống + dataset
def eligible_pool(words_by_image: Dict[str, List[WordBox]], image_ids: Sequence[str], cfg,
                  sizes: Optional[Dict[str, Tuple[int, int]]] = None,
                  have_image: Optional[Callable[[str], bool]] = None) -> List[Tuple[str, int]]:
    """Danh sách (image_id, word_idx) từ hạt giống hợp lệ: đọc được, 2..max_label_len ký tự mã hoá, hộp đủ lớn và
    nằm trong ảnh (nếu biết kích thước), ảnh có trên đĩa. Thứ tự xác định (id đã sort)."""
    out = []
    for iid in sorted(str(i) for i in image_ids):
        ws = words_by_image.get(iid)
        if not ws or (have_image is not None and not have_image(iid)):
            continue
        wh = (sizes or {}).get(iid)
        for j, w in enumerate(ws):
            if not _is_valid_word(w):
                continue
            text = (w.utf8_string or "").strip()
            if not is_encodable(text):    # hạt giống phải mã hoá được trọn vẹn (không bỏ ký tự)
                continue
            n = len(encode(text))
            if not (cfg.data.min_chars <= n <= cfg.rec_head.max_label_len):
                continue
            x1, y1, x2, y2 = w.xyxy
            if min(x2 - x1, y2 - y1) < cfg.data.min_box_px:
                continue
            if wh and (x1 < -1 or y1 < -1 or x2 > wh[0] + 1 or y2 > wh[1] + 1):
                continue
            out.append((iid, j))
    return out


def pick_fixed(pool: Sequence[Tuple[str, int]], n: int, seed: int) -> List[Tuple[str, int]]:
    """n mục cố định, mỗi ảnh tối đa một từ hạt giống (holdout/Gate_3 gồm ảnh khác nhau), xác định theo seed."""
    by_img: Dict[str, List[int]] = {}
    for iid, j in pool:
        by_img.setdefault(iid, []).append(j)
    ids = sorted(by_img)
    rng = np.random.default_rng([seed, 7919])
    out = []
    for k in rng.permutation(len(ids))[:n]:
        iid = ids[int(k)]
        out.append((iid, by_img[iid][int(rng.integers(len(by_img[iid])))]))
    return out


class TrainCropDataset:
    """Map-style dataset. Dùng được trong DataLoader (worker) hoặc gọi trực tiếp.

    ``stream`` (train): lấy mẫu THEO ẢNH. Mục n -> ảnh ``perm_epoch[n % P]`` (P = số ảnh), rồi một từ hạt giống ngẫu nhiên
    (xác định theo seed, epoch) trong ảnh đó; variant = epoch. Mỗi ảnh có xác suất như nhau, giống holdout/Gate_3
    (``pick_fixed``: một từ/ảnh) và Eval_Cohort TextVQA.
    Bản trước hoán vị trên DANH SÁCH TỪ nên ảnh có hàng trăm từ (trang sách) bị chọn nhiều hơn hẳn: lần train 2 trên Kaggle
    có trung bình 18.7 từ/crop khi train so với 4.4 trên holdout, và head sụp về đoán một ký tự phổ biến.
    ``fixed``: mục n -> entries[n], variant 0."""

    def __init__(self, entries: Sequence[Tuple[str, int]], words_by_image, image_paths: Dict[str, str], cfg,
                 preprocess: Callable, ap: Dict[str, Any], mode: str = "stream", with_clean: bool = True,
                 with_target: bool = True, keep_images: bool = False, seed_offset: int = 0):
        assert mode in ("stream", "fixed")
        self.entries, self.words, self.paths, self.cfg = list(entries), words_by_image, image_paths, cfg
        self.pre, self.ap, self.mode = preprocess, ap, mode
        self.with_clean, self.with_target, self.keep_images = with_clean, with_target, keep_images
        self.seed_offset = seed_offset
        self._perm: Dict[int, np.ndarray] = {}
        by_img: Dict[str, List[int]] = {}
        for iid, j in self.entries:
            by_img.setdefault(iid, []).append(j)
        self.image_ids = sorted(by_img)                       # thứ tự xác định
        self.seeds_by_image = by_img

    def __len__(self):
        return len(self.entries) if self.mode == "fixed" else 10 ** 9

    def _entry(self, n: int, attempt: int) -> Tuple[Tuple[str, int], int]:
        if self.mode == "fixed":
            return self.entries[(n + attempt) % len(self.entries)], 0
        P = len(self.image_ids)
        m = n + attempt
        ep = m // P
        if ep not in self._perm:
            self._perm = {ep: np.random.default_rng([self.cfg.seed + self.seed_offset, 104729, ep]).permutation(P)}
        iid = self.image_ids[int(self._perm[ep][m % P])]
        seeds = self.seeds_by_image[iid]
        k = int(np.random.default_rng([self.cfg.seed + self.seed_offset, 15485863, ep, m % P]).integers(len(seeds)))
        return (iid, seeds[k]), ep

    def render(self, n: int, keep_full: bool = False) -> CropRender:
        last = None
        for attempt in range(8):
            (iid, j), variant = self._entry(n, attempt)
            with Image.open(self.paths[iid]) as im:
                clean = im.convert("RGB")
            try:
                return render_crop(clean, self.words[iid], j, self.cfg, self.ap["mu"], self.ap["sigma"], variant, iid,
                                   keep_full)
            except NoWordsError as e:
                last = e
        raise last

    def __getitem__(self, n: int) -> CropSample:
        return to_sample(self.render(int(n)), self.pre, self.cfg, self.with_clean, self.with_target, self.keep_images)


def collate_list(batch):
    return list(batch)


# ----------------------------------------------------------------------------- báo cáo
def supervision_report(samples: Sequence[Any]) -> Dict[str, Any]:
    """Mật độ supervision: số từ / ký tự mỗi crop, phân phối độ dài nhãn, số từ bị bỏ theo lý do. Nhận CropSample/CropRender."""
    wpc = [len(s.words) for s in samples]
    lens = [len(w.ids) for s in samples for w in s.words]
    skipped: Dict[str, int] = {}
    for s in samples:
        for k, v in s.skipped.items():
            skipped[k] = skipped.get(k, 0) + v
    return {"n_crops": len(samples), "words_per_crop_mean": float(np.mean(wpc)) if wpc else 0.0,
            "words_per_crop_median": float(np.median(wpc)) if wpc else 0.0, "words_total": int(sum(wpc)),
            "chars_total": int(sum(lens)), "label_len_mean": float(np.mean(lens)) if lens else 0.0,
            "label_len_hist": {int(k): int(v) for k, v in zip(*np.unique(lens, return_counts=True))},
            "skipped": skipped}


def estimate_cache_bytes(n_samples: int, tokens_per_sample: float, n_levels: int = 4, with_clean: bool = True,
                         bytes_per_value: int = 4) -> int:
    """Ước lượng cache đặc trưng trên đĩa: mỗi token = n_levels x 5120 + 2048 (+2048 clean) giá trị."""
    vals = n_levels * 5120 + 2048 + (2048 if with_clean else 0)
    return int(n_samples * tokens_per_sample * vals * bytes_per_value)


def caching_decision(est_bytes: int, free_bytes: int, enabled: bool = False, margin: float = 0.8) -> Tuple[bool, str]:
    """(bật?, lý do). Không bật nếu cấu hình tắt hoặc ước lượng > ``margin`` x đĩa trống (Requirement 14.6)."""
    gb = 1024 ** 3
    if est_bytes > margin * free_bytes:
        return False, f"không cache: ước lượng {est_bytes / gb:.1f} GB > {margin:.0%} đĩa trống ({free_bytes / gb:.1f} GB)"
    if not enabled:
        return False, f"cache tắt trong config (ước lượng {est_bytes / gb:.1f} GB, đĩa trống {free_bytes / gb:.1f} GB)"
    return True, f"cache bật: {est_bytes / gb:.1f} GB <= {margin:.0%} đĩa trống ({free_bytes / gb:.1f} GB)"
