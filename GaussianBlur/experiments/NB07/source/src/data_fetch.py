"""Thu thập dữ liệu trên Kaggle: TextVQA JSON, kiểm tra TextOCR/ảnh, tuỳ chọn tải ảnh.

- TextVQA question/answer JSON không có sẵn như dataset Kaggle đã biết: tải từ
  dl.fbaipublicfiles.com vào /kaggle/working khi Internet bật; nếu tắt thì raise
  ``DataFetchError`` nêu rõ file nào thiếu và cách xử lý.
- Layout TextOCR trên Kaggle (robikscube/textocr-text-extraction-from-images-dataset) CHƯA
  được kiểm chứng: mọi hàm tìm kiếm đệ quy và chỉ BÁO CÁO cái thực sự thấy.
- Không dùng credential. Không bịa dữ liệu.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import urllib.request
import zipfile
from typing import Callable, Dict, List, Optional

from .data_textvqa import (DataNotFoundError, IMG_EXTS, find_annotation_file, find_image_dir,
                           search_roots)

DEFAULT_WORK = "/kaggle/working"
DEFAULT_INPUT = "/kaggle/input"
TEXTVQA_BASE = "https://dl.fbaipublicfiles.com/textvqa"
TEXTVQA_URLS = {
    "val": f"{TEXTVQA_BASE}/data/TextVQA_0.5.1_val.json",
    "train": f"{TEXTVQA_BASE}/data/TextVQA_0.5.1_train.json",
}
IMAGES_ZIP_URL = f"{TEXTVQA_BASE}/images/train_val_images.zip"
IMAGES_ZIP_GB = 7.0           # kích thước zip xấp xỉ
IMAGES_EXTRACTED_GB = 7.5     # dung lượng sau giải nén xấp xỉ
TEXTOCR_KAGGLE_DATASET = "robikscube/textocr-text-extraction-from-images-dataset"


class DataFetchError(RuntimeError):
    """Thiếu dữ liệu và không thể tự tải (Internet tắt / không đủ đĩa / lỗi tải)."""


# ----------------------------------------------------------------------------- mạng
def internet_available(host: str = "dl.fbaipublicfiles.com", port: int = 443, timeout: float = 5.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _urlretrieve(url: str, dest: str) -> None:
    """Tải streaming về ``dest`` (ghi file tạm rồi đổi tên)."""
    tmp = dest + ".part"
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    os.replace(tmp, dest)


def _valid_json(path: str) -> bool:
    try:
        with open(path, "r", encoding="utf-8") as f:
            json.load(f)
        return True
    except (OSError, ValueError):
        return False


# ----------------------------------------------------------------------------- TextVQA JSON
def fetch_textvqa_annotations(
    work_dir: str = DEFAULT_WORK,
    input_root: Optional[str] = DEFAULT_INPUT,
    splits=("val", "train"),
    internet_check: Optional[Callable[[], bool]] = None,
    downloader: Optional[Callable[[str, str], None]] = None,
) -> Dict[str, str]:
    """Đảm bảo có ``TextVQA_0.5.1_<split>.json`` cho mỗi split. Trả về {split: path}.

    File đã có trong input hoặc working thì dùng lại (không tải). Thiếu mà Internet tắt
    -> ``DataFetchError`` liệt kê file thiếu. Lỗi tải cũng raise (không bỏ lặng)."""
    internet_check = internet_check or internet_available
    downloader = downloader or _urlretrieve
    os.makedirs(work_dir, exist_ok=True)
    paths: Dict[str, str] = {}
    missing: List[str] = []
    for sp in splits:
        try:
            paths[sp] = find_annotation_file(sp, input_root)
        except DataNotFoundError:
            missing.append(sp)
    # find_annotation_file(root=input_root) chỉ quét working khi root mặc định; quét working tường minh:
    for sp in list(missing):
        cand = os.path.join(work_dir, f"TextVQA_0.5.1_{sp}.json")
        if os.path.isfile(cand) and _valid_json(cand):
            paths[sp] = cand
            missing.remove(sp)
    if not missing:
        return paths
    names = [f"TextVQA_0.5.1_{sp}.json" for sp in missing]
    if not internet_check():
        raise DataFetchError(
            f"Thiếu {names} và Internet đang TẮT. Cách xử lý: (1) Settings -> Internet -> On rồi chạy lại "
            f"để tải từ {TEXTVQA_BASE}/data/, hoặc (2) tự tải rồi upload thành Kaggle Dataset và attach, "
            f"hoặc chép file vào '{work_dir}'."
        )
    for sp in missing:
        dest = os.path.join(work_dir, f"TextVQA_0.5.1_{sp}.json")
        try:
            downloader(TEXTVQA_URLS[sp], dest)
        except Exception as e:  # noqa: BLE001
            raise DataFetchError(f"Tải {TEXTVQA_URLS[sp]} thất bại: {type(e).__name__}: {e}") from e
        if not _valid_json(dest):
            raise DataFetchError(f"File tải về '{dest}' không phải JSON hợp lệ (tải hỏng?). Xoá file rồi chạy lại.")
        paths[sp] = dest
    return paths


# ----------------------------------------------------------------------------- TextOCR
def check_textocr(input_root: str = DEFAULT_INPUT) -> dict:
    """Quét đệ quy và BÁO CÁO những gì thực sự có của dataset TextOCR (layout chưa kiểm chứng)."""
    rep = {"dataset_expected": TEXTOCR_KAGGLE_DATASET, "root": input_root, "json_files": [],
           "annot_tables": [], "image_dirs": [], "n_images_total": 0, "found_train_json": False,
           "message": ""}
    if not os.path.isdir(input_root):
        rep["message"] = f"'{input_root}' không tồn tại."
        return rep
    for dp, _dn, fns in os.walk(input_root):
        imgs = [f for f in fns if f.lower().endswith(IMG_EXTS)]
        if imgs:
            rep["image_dirs"].append({"dir": dp, "n_images": len(imgs)})
            rep["n_images_total"] += len(imgs)
        for fn in fns:
            low = fn.lower()
            full = os.path.join(dp, fn)
            if "textocr" in low and low.endswith(".json"):
                rep["json_files"].append(full)
            elif low.endswith((".csv", ".parquet")) and ("annot" in low or "textocr" in low or "annot" in dp.lower()):
                rep["annot_tables"].append(full)
    rep["found_train_json"] = any(os.path.basename(p).lower().endswith("_train.json") for p in rep["json_files"])
    rep["image_dirs"].sort(key=lambda d: -d["n_images"])
    if not rep["json_files"] and not rep["annot_tables"]:
        rep["message"] = (f"Không thấy file TextOCR nào trong '{input_root}'. Attach dataset "
                          f"'{TEXTOCR_KAGGLE_DATASET}' (Add Input).")
    else:
        rep["message"] = (f"Thấy {len(rep['json_files'])} JSON TextOCR, {len(rep['annot_tables'])} bảng annot, "
                          f"{rep['n_images_total']} ảnh trong {len(rep['image_dirs'])} thư mục. "
                          f"TextOCR_*_train.json: {'có' if rep['found_train_json'] else 'KHÔNG'}.")
    return rep


def check_textvqa_images(val_json: str, input_root: Optional[str] = DEFAULT_INPUT,
                         image_dir: Optional[str] = None) -> dict:
    """Báo cáo bao nhiêu image_id của TextVQA val có file ảnh tương ứng."""
    with open(val_json, "r", encoding="utf-8") as f:
        blob = json.load(f)
    rows = blob["data"] if isinstance(blob, dict) and "data" in blob else blob
    ids = sorted({str(r["image_id"]) for r in rows})
    rep = {"n_val_images": len(ids), "n_present": 0, "n_missing": len(ids), "image_dir": None,
           "all_present": False, "message": ""}
    try:
        image_dir = image_dir or find_image_dir("val", input_root)
    except DataNotFoundError as e:
        rep["message"] = f"Không thấy thư mục ảnh: {e}"
        return rep
    present = sum(1 for i in ids if any(os.path.isfile(os.path.join(image_dir, i + e)) for e in IMG_EXTS))
    rep.update(image_dir=image_dir, n_present=present, n_missing=len(ids) - present,
               all_present=present == len(ids) and len(ids) > 0)
    rep["message"] = f"Ảnh TextVQA val: {present}/{len(ids)} có trong '{image_dir}'."
    return rep


# ----------------------------------------------------------------------------- tải ảnh (tuỳ chọn)
def free_gb(path: str) -> float:
    p = path
    while p and not os.path.exists(p):
        p = os.path.dirname(p)
    return shutil.disk_usage(p or ".").free / 1e9


def fetch_textvqa_images(
    work_dir: str = DEFAULT_WORK,
    internet_check: Optional[Callable[[], bool]] = None,
    downloader: Optional[Callable[[str, str], None]] = None,
    free_gb_fn: Optional[Callable[[str], float]] = None,
    zip_gb: float = IMAGES_ZIP_GB,
    extracted_gb: float = IMAGES_EXTRACTED_GB,
    margin_gb: float = 1.0,
) -> Optional[str]:
    """Tải + giải nén ``train_val_images.zip`` vào ``<work_dir>/textvqa_images``.

    Trả về thư mục giải nén, hoặc ``None`` kèm lý do trong ``DataFetchError`` nếu không đủ đĩa
    (kiểm tra TRƯỚC khi tải: cần zip + giải nén cùng lúc). Xoá zip sau khi giải nén."""
    internet_check = internet_check or internet_available
    downloader = downloader or _urlretrieve
    free_gb_fn = free_gb_fn or free_gb
    need = zip_gb + extracted_gb + margin_gb
    free = free_gb_fn(work_dir)
    if free < need:
        raise DataFetchError(
            f"Không tải ảnh: cần ~{need:.1f} GB trống (zip {zip_gb} + giải nén {extracted_gb} + dự phòng), "
            f"chỉ còn {free:.1f} GB ở '{work_dir}'. Hãy attach dataset có ảnh TextVQA thay vì tải."
        )
    if not internet_check():
        raise DataFetchError("Không tải ảnh: Internet đang TẮT (Settings -> Internet -> On).")
    os.makedirs(work_dir, exist_ok=True)
    out = os.path.join(work_dir, "textvqa_images")
    zpath = os.path.join(work_dir, "train_val_images.zip")
    try:
        downloader(IMAGES_ZIP_URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(out)
    except Exception as e:  # noqa: BLE001
        raise DataFetchError(f"Tải/giải nén ảnh thất bại: {type(e).__name__}: {e}") from e
    finally:
        for p in (zpath, zpath + ".part"):
            if os.path.isfile(p):
                os.remove(p)
    return out
