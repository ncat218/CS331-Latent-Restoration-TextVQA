"""Data_Audit: quét /kaggle/input, tìm artifact cũ, checklist upload, ước lượng tài nguyên.

Chỉ dùng thư viện chuẩn (không import torch). Mọi hàm xử lý thư mục không tồn tại và trả về
báo cáo "not found" (``found=False`` kèm ``message``) thay vì raise. Không sinh dữ liệu giả:
số đo chưa có (None) được báo là "chưa đo", không được thay bằng số ước đoán.
"""
from __future__ import annotations

import fnmatch
import hashlib
import math
import os
from typing import Any, Dict, Iterable, List, Optional

DEFAULT_ROOT = "/kaggle/input"
MAX_FILES_SCANNED = 200_000   # chặn quét vô hạn trên dataset rất lớn

_IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_ANN_EXT = {".json", ".jsonl", ".csv", ".txt", ".lmdb", ".mdb"}
_CKPT_EXT = {".pt", ".pth", ".ckpt", ".safetensors", ".bin"}
_CODE_EXT = {".py", ".ipynb"}
_ROI_EXT = {".json", ".jsonl", ".csv", ".pkl", ".npy", ".npz", ".parquet"}

# (category, keywords). Thứ tự quan trọng: kiểm tra từ trên xuống, tên đã bỏ "-_ ".
_DATASET_RULES = [
    ("textvqa_train", ("textvqa",)),
    ("textocr", ("textocr",)),
    ("synthetic_degraded_crops", ("degraded", "degrade", "lowres", "blurcrop", "syntheticcrop")),
    ("str", ("mjsynth", "synthtext", "iiit5k", "svt", "icdar", "cute80", "cocotext", "str", "scenetext", "ocrdata")),
]
REQUIRED_CATEGORIES = ("textvqa_train", "textocr", "str", "synthetic_degraded_crops")


def _norm(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _not_found(what: str, root: str, **extra: Any) -> Dict[str, Any]:
    rep = {"found": False, "message": f"Không tìm thấy {what} tại '{root}'."}
    rep.update(extra)
    return rep


def _walk_stats(path: str, max_files: int = MAX_FILES_SCANNED) -> Dict[str, Any]:
    """Đếm file/dung lượng/số ảnh dưới ``path``; không raise khi lỗi quyền truy cập."""
    n_files = n_images = n_ann = 0
    size = 0
    truncated = False
    try:
        for dp, _dn, fns in os.walk(path, onerror=lambda e: None):
            for fn in fns:
                n_files += 1
                ext = os.path.splitext(fn)[1].lower()
                if ext in _IMG_EXT:
                    n_images += 1
                elif ext in _ANN_EXT:
                    n_ann += 1
                try:
                    size += os.path.getsize(os.path.join(dp, fn))
                except OSError:
                    pass
                if n_files >= max_files:
                    truncated = True
                    break
            if truncated:
                break
    except OSError:
        pass
    return {
        "n_files": n_files,
        "n_samples_images": n_images,
        "n_annotation_files": n_ann,
        "size_bytes": size,
        "size_gb": round(size / 1e9, 4),
        "truncated": truncated,
    }


def classify_dataset(name: str) -> Optional[str]:
    n = _norm(name)
    for cat, kws in _DATASET_RULES:
        if any(k in n for k in kws):
            return cat
    return None


# Kaggle mới mount dataset ở /kaggle/input/datasets/<owner>/<slug>/ (không còn /kaggle/input/<slug>/).
CONTAINER_DIRS = ("datasets", "competitions", "models", "notebooks", "kernels")


def _dataset_dirs(root: str) -> List[Dict[str, str]]:
    """Các thư mục dataset thật dưới ``root``: ``<root>/<slug>`` (layout cũ) và
    ``<root>/<container>/<owner>/<slug>`` (layout mới). ``name`` là slug (phần dùng để phân loại)."""
    out: List[Dict[str, str]] = []
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name)
        if not os.path.isdir(p):
            continue
        if name.lower() in CONTAINER_DIRS:
            try:
                owners = sorted(os.listdir(p))
            except OSError:
                continue
            for owner in owners:
                op = os.path.join(p, owner)
                if not os.path.isdir(op):
                    continue
                try:
                    slugs = sorted(os.listdir(op))
                except OSError:
                    continue
                for slug in slugs:
                    sp = os.path.join(op, slug)
                    if os.path.isdir(sp):
                        out.append({"name": slug, "path": sp, "display": f"{name}/{owner}/{slug}"})
        else:
            out.append({"name": name, "path": p, "display": name})
    return out


def _textvqa_json_in(work_root: Optional[str]) -> List[str]:
    if not work_root or not os.path.isdir(work_root):
        return []
    try:
        return sorted(os.path.join(work_root, f) for f in os.listdir(work_root)
                      if f.lower().startswith("textvqa") and f.lower().endswith(".json") and "cap" not in f.lower())
    except OSError:
        return []


def _has_image_subdir(path: str, max_depth: int = 4) -> bool:
    """Có thư mục ``train_images``/``train_val_images`` ở độ sâu <= max_depth dưới ``path``
    (dataset Kaggle hay bọc thêm một tầng như ``archive/``). Không đi vào thư mục ảnh."""
    base = path.rstrip("/\\").count(os.sep)
    try:
        for dp, dn, _fn in os.walk(path, onerror=lambda e: None):
            if dp.count(os.sep) - base >= max_depth:
                dn[:] = []
                continue
            if any(d in ("train_images", "train_val_images") for d in dn):
                return True
    except OSError:
        pass
    return False


def reconcile_textvqa_train(scan: Optional[Dict[str, Any]], textvqa_json_splits: Optional[Iterable[str]],
                            images_present: bool) -> Dict[str, Any]:
    """Sửa báo thiếu sai ``textvqa_train`` (task 1.25): nếu notebook đã nạp TextVQA ``train`` JSON
    (từ working hoặc input) và ảnh TextVQA có mặt (dataset TextOCR chứa ``train_val_images``) thì
    nhóm này KHÔNG thiếu. Chỉ bổ sung khi đủ cả hai bằng chứng; không bịa."""
    scan = scan if scan is not None else {}
    ds = scan.setdefault("datasets", {c: [] for c in REQUIRED_CATEGORIES})
    ds.setdefault("textvqa_train", [])
    if not ds["textvqa_train"] and "train" in set(textvqa_json_splits or ()) and images_present:
        ds["textvqa_train"].append({
            "name": "TextVQA train JSON (đã nạp) + ảnh train_val_images (đã có)", "path": "(đã nạp ở bước c2)",
            "n_files": 0, "n_samples_images": 0, "n_annotation_files": 1, "size_bytes": 0, "size_gb": 0.0,
            "truncated": False, "inferred": True})
    scan["missing"] = [c for c in REQUIRED_CATEGORIES if not ds.get(c)]
    scan["found"] = any(ds.get(c) for c in ds) or scan.get("found", False)
    if not scan["missing"]:
        scan["message"] = "Đủ các nhóm dữ liệu."
    return scan


def scan_inputs(root: str = DEFAULT_ROOT, work_root: Optional[str] = None) -> Dict[str, Any]:
    """Liệt kê TextVQA train, TextOCR, STR, synthetic degraded crops kèm kích thước và số mẫu.

    Nhận cả layout cũ ``/kaggle/input/<slug>`` và mới ``/kaggle/input/datasets/<owner>/<slug>``
    (vd. robikscube/textocr-text-extraction-from-images-dataset). Nếu ``work_root`` có
    ``TextVQA_*.json`` (tải bằng data_fetch) thì tính là đã có annotation TextVQA, kèm ảnh nếu
    một dataset khác chứa ``train_val_images/train_images``."""
    cats: Dict[str, List[Dict[str, Any]]] = {c: [] for c in REQUIRED_CATEGORIES}
    other: List[str] = []
    if not root or not os.path.isdir(root):
        return _not_found("thư mục input", root, datasets=cats, missing=list(REQUIRED_CATEGORIES), other=other)
    try:
        dirs = _dataset_dirs(root)
    except OSError as e:
        return _not_found("thư mục input (không đọc được: %s)" % e, root, datasets=cats,
                          missing=list(REQUIRED_CATEGORIES), other=other)
    image_dirs: List[Dict[str, Any]] = []
    for d in dirs:
        cat = classify_dataset(d["name"])
        if cat is None:
            other.append(d["display"])
            continue
        info = {"name": d["display"], "path": d["path"]}
        info.update(_walk_stats(d["path"]))
        cats[cat].append(info)
        if _has_image_subdir(d["path"]):
            image_dirs.append(info)
    tv_json = _textvqa_json_in(work_root)
    img = max(image_dirs, key=lambda i: i["n_samples_images"], default=None)
    if tv_json and img and not cats["textvqa_train"]:  # cần cả JSON lẫn ảnh mới tính là có
        cats["textvqa_train"].append({
            "name": f"TextVQA JSON trong working + ảnh từ {img['name']}",
            "path": work_root, "n_files": len(tv_json), "n_samples_images": img["n_samples_images"],
            "n_annotation_files": len(tv_json), "size_bytes": sum(os.path.getsize(p) for p in tv_json),
            "size_gb": round(sum(os.path.getsize(p) for p in tv_json) / 1e9, 4), "truncated": False,
            "json_files": tv_json})
    missing = [c for c in REQUIRED_CATEGORIES if not cats[c]]
    return {
        "found": any(cats[c] for c in cats),
        "message": ("Đủ các nhóm dữ liệu." if not missing
                    else "Thiếu nhóm dữ liệu: " + ", ".join(missing)),
        "root": root,
        "datasets": cats,
        "missing": missing,
        "other": other,
    }


# File do CHÍNH pipeline notebook 00 sinh ra (task 1.25). Chúng chỉ là nguồn resume, KHÔNG BAO GIỜ là ROI Vision-RL2.
PIPELINE_OUTPUT_PATTERNS = (
    "roi_artifact_fallback_qwen3b*.json",
    "roi_failures_fallback_qwen3b*.json",
    "roi_final_fallback_qwen3b*.json",
    "*.before_rerun.json",
    "manifest.json",
    "cohort_question_ids.json",
    "split.json",
    "train_subset.json",
    "notebook00_summary.json",
    "gate_state.json",
    "architecture_inspection.json",
)
# Tên chính xác của các file resume ROI (chép từ input sang working khi chạy lại).
RESUME_FILENAMES = (
    "roi_artifact_fallback_qwen3b.json",
    "roi_failures_fallback_qwen3b.json",
    "roi_failures_fallback_qwen3b.before_rerun.json",
    "roi_final_fallback_qwen3b.json",
    "cohort_question_ids.json",
)
# Dấu hiệu tường minh của ROI Vision-RL2 (so sánh trên đường dẫn đã bỏ ký tự không phải chữ/số).
VISION_RL2_MARKERS = ("visionrl2",)


def is_pipeline_output(filename: str) -> bool:
    """True nếu ``filename`` là file do chính pipeline notebook 00 sinh ra."""
    low = os.path.basename(filename).lower()
    return any(fnmatch.fnmatch(low, pat) for pat in PIPELINE_OUTPUT_PATTERNS)


def classify_roi_candidate(path: str, root: str = "") -> Dict[str, str]:
    """Quyết định một file có phải ROI Vision-RL2 hay không và nêu LÝ DO.

    decision: ``vision_rl2`` (có dấu hiệu tường minh), ``resume_source`` (file của chính pipeline),
    ``ignored`` (tên có 'roi' nhưng không có dấu hiệu Vision-RL2)."""
    try:
        rel = os.path.relpath(path, root) if root else path
    except ValueError:
        rel = path
    rel = rel.replace("\\", "/")
    name = os.path.basename(path)
    if is_pipeline_output(name):
        return {"path": path, "decision": "resume_source",
                "reason": f"'{name}' là file do chính pipeline notebook 00 sinh ra (chỉ dùng để resume, không phải Vision-RL2)"}
    key = _norm(rel)
    if any(m in key for m in VISION_RL2_MARKERS):
        return {"path": path, "decision": "vision_rl2",
                "reason": f"đường dẫn '{rel}' chứa dấu hiệu tường minh 'visionrl2'/'vision_rl2'"}
    return {"path": path, "decision": "ignored",
            "reason": f"tên '{name}' có 'roi' nhưng đường dẫn '{rel}' không chứa 'visionrl2'/'vision_rl2'"}


def describe_roi_decisions(legacy: Optional[Dict[str, Any]]) -> List[str]:
    """Các dòng để in: file nào được chọn là ROI Vision-RL2 và vì sao, file nào bị loại hoặc chỉ dùng để resume."""
    dec = (legacy or {}).get("roi_decisions") or []
    chosen = [d for d in dec if d["decision"] == "vision_rl2"]
    resume = [d for d in dec if d["decision"] == "resume_source"]
    ign = [d for d in dec if d["decision"] == "ignored"]
    lines = [f"ROI Vision-RL2 được chọn: {len(chosen)} file"]
    lines += [f"  [VISION-RL2] {d['path']}: {d['reason']}" for d in chosen]
    lines += [f"  [BỎ QUA]     {d['path']}: {d['reason']}" for d in ign]
    if resume:
        lines.append(f"File do chính pipeline sinh ra (nguồn resume, KHÔNG phải Vision-RL2): {len(resume)} file")
        lines += [f"  [RESUME]     {d['path']}" for d in resume]
    return lines


def find_legacy_artifacts(root: str = DEFAULT_ROOT) -> Dict[str, Any]:
    """Tìm code, ROI artifacts (Vision-RL2) và checkpoint (gồm SwinIR) từ các lần thử trước.

    ``roi_artifacts`` chỉ chứa file có dấu hiệu Vision-RL2 tường minh. File do chính pipeline sinh ra
    (roi_artifact/roi_failures/roi_final/before_rerun/manifest/cohort...) nằm ở ``resume_files`` và
    ``roi_decisions`` (kèm lý do), không bao giờ ở ``roi_artifacts``."""
    res: Dict[str, List[str]] = {"code": [], "roi_artifacts": [], "checkpoints": [], "swinir_checkpoints": []}
    decisions: List[Dict[str, str]] = []
    resume: Dict[str, List[str]] = {n: [] for n in RESUME_FILENAMES}
    if not root or not os.path.isdir(root):
        return _not_found("artifact cũ", root, roi_decisions=decisions, resume_files=resume, **res)
    n = 0
    try:
        for dp, _dn, fns in os.walk(root, onerror=lambda e: None):
            for fn in fns:
                n += 1
                if n > MAX_FILES_SCANNED:
                    break
                full = os.path.join(dp, fn)
                ext = os.path.splitext(fn)[1].lower()
                low = full.lower().replace("\\", "/")
                key = _norm(low)
                if ext in _CKPT_EXT:
                    res["checkpoints"].append(full)
                    if "swinir" in key:
                        res["swinir_checkpoints"].append(full)
                elif ext in _ROI_EXT and (is_pipeline_output(fn) or "visionrl2" in key or "roi" in _norm(fn)):
                    d = classify_roi_candidate(full, root)
                    decisions.append(d)
                    if d["decision"] == "vision_rl2":
                        res["roi_artifacts"].append(full)
                    elif fn in resume:
                        resume[fn].append(full)
                elif ext in _CODE_EXT:
                    res["code"].append(full)
            if n > MAX_FILES_SCANNED:
                break
    except OSError:
        pass
    any_found = any(res.values())
    rep: Dict[str, Any] = {
        "found": any_found,
        "message": "Đã tìm thấy artifact cũ." if any_found else f"Không tìm thấy artifact cũ tại '{root}'.",
        "root": root,
        "roi_decisions": decisions,
        "resume_files": resume,
    }
    rep.update(res)
    return rep


def upload_checklist(found: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Liệt kê thứ người dùng còn cần upload.

    ``found`` có thể là ``{"scan": scan_inputs(..), "legacy": find_legacy_artifacts(..)}``,
    hoặc trực tiếp một trong hai báo cáo, hoặc None/rỗng (coi như không có gì).
    """
    found = found or {}
    scan = found.get("scan") or (found if "datasets" in found else {})
    legacy = found.get("legacy") or (found if "roi_artifacts" in found else {})
    ds = scan.get("datasets") or {}
    items: List[Dict[str, str]] = []

    def need(item: str, level: str, why: str, alt: str = "") -> None:
        items.append({"item": item, "priority": level, "reason": why, "alternative": alt})

    if not ds.get("textvqa_train"):
        need("TextVQA train (ảnh + annotation)", "required", "Cần cho Eval_Cohort/Manifest và baseline.")
    if not ds.get("textocr"):
        need("TextOCR (annotation + ảnh)", "required", "Nguồn supervision transcript ROI (Requirement 8.5-8.6).",
             "Không có thay thế; không sinh dữ liệu giả.")
    if not ds.get("str"):
        need("Dataset STR (MJSynth/SynthText/...)", "optional", "Tăng đa dạng supervision nhận dạng.",
             "Chỉ dùng TextOCR.")
    if not ds.get("synthetic_degraded_crops"):
        need("Synthetic degraded crops", "optional", "Tuỳ chọn cho PSU/huấn luyện degradation-aware.",
             "Tạo blur từ ảnh sạch bằng Blur_Operator.")
    if not legacy.get("roi_artifacts"):
        need("ROI artifacts Vision-RL2", "required", "Cần ROI dùng chung cho Config_C/D.",
             "Fallback ROI (ghi roi_source='fallback'); ghi rõ trong báo cáo.")
    if not legacy.get("code"):
        need("Code helper (thư mục src/)", "required", "Notebook import helper từ src/.",
             "Chép src/ vào /kaggle/working.")
    if not legacy.get("checkpoints"):
        need("Checkpoint cũ (nếu muốn resume)", "optional", "Resume huấn luyện từ lần trước.", "Train từ đầu.")
    if not legacy.get("swinir_checkpoints"):
        need("SwinIR checkpoint", "optional", "Chỉ cho SwinIR_Reference (tuỳ chọn).",
             "Bỏ qua và ghi rõ lý do; không thay bằng số ước lượng.")
    return items


def _num(x: Any) -> Optional[float]:
    try:
        v = float(x)
        return v if math.isfinite(v) and v >= 0 else None
    except (TypeError, ValueError):
        return None


def estimate_resources(
    n_train_rois: Optional[int] = None,
    avg_roi_tokens: Optional[float] = None,
    bytes_per_token: int = 2048 * 2,
    n_levels_cached: int = 1,
    peak_gpu_gb: Optional[float] = None,
    base_gpu_gb: Optional[float] = None,
    measured_batch_size: Optional[int] = None,
    target_batch_size: Optional[int] = None,
    gpu_total_gb: Optional[float] = None,
    disk_free_gb: Optional[float] = None,
    ckpt_size_mb: Optional[float] = None,
    n_ckpts_kept: int = 2,
    working_overhead_gb: float = 2.0,
) -> Dict[str, Any]:
    """Ước lượng GPU và đĩa (gồm feature cache) từ số đo thực tế. Thiếu số đo thì báo 'chưa đo'."""
    notes: List[str] = []
    out: Dict[str, Any] = {"found": True}

    # GPU: peak(bs) = base + per_sample * bs
    peak, base, mbs, tbs = _num(peak_gpu_gb), _num(base_gpu_gb), measured_batch_size, target_batch_size
    gpu: Dict[str, Any] = {"measured": False}
    if peak is not None and base is not None and mbs and mbs > 0:
        per_sample = max(peak - base, 0.0) / mbs
        est = base + per_sample * (tbs or mbs)
        gpu.update(measured=True, per_sample_gb=round(per_sample, 4), est_peak_gb=round(est, 3))
        total = _num(gpu_total_gb)
        if total:
            gpu["fits"] = est <= total * 0.92
            if not gpu["fits"]:
                notes.append("GPU: ước lượng vượt ~92% VRAM, giảm batch_size hoặc tăng grad_accum.")
    else:
        notes.append("GPU: chưa đo (cần peak_gpu_gb, base_gpu_gb, measured_batch_size từ Architecture_Inspection).")
    out["gpu"] = gpu

    # Disk: feature cache + checkpoints + overhead
    disk: Dict[str, Any] = {"measured": False}
    cache_gb = None
    if n_train_rois is not None and avg_roi_tokens is not None:
        cache_gb = n_train_rois * avg_roi_tokens * bytes_per_token * max(n_levels_cached, 1) / 1e9
        disk["feature_cache_gb"] = round(cache_gb, 3)
    else:
        notes.append("Đĩa: chưa đủ số liệu để ước lượng feature cache (n_train_rois, avg_roi_tokens).")
    ckpt_gb = (_num(ckpt_size_mb) or 0.0) * max(n_ckpts_kept, 0) / 1024
    disk["checkpoints_gb"] = round(ckpt_gb, 3)
    disk["overhead_gb"] = working_overhead_gb
    free = _num(disk_free_gb)
    if free is not None:
        disk["free_gb"] = free
        disk["measured"] = True
        if cache_gb is not None:
            need = cache_gb + ckpt_gb + working_overhead_gb
            disk["total_needed_gb"] = round(need, 3)
            disk["caching_allowed"] = need <= free
            if not disk["caching_allowed"]:
                notes.append("Đĩa: cache feature vượt dung lượng còn trống, không bật caching (Requirement 14.6).")
    else:
        notes.append("Đĩa: chưa đo dung lượng trống.")
    out["disk"] = disk
    out["notes"] = notes
    return out


def _stable_order(ids: Iterable[Any], seed: int) -> List[Any]:
    return sorted(ids, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())


def propose_train_subset(
    n_available: Optional[int] = None,
    image_ids: Optional[Iterable[Any]] = None,
    time_budget_hours: Optional[float] = None,
    sec_per_step: Optional[float] = None,
    effective_bs: int = 16,
    epochs: float = 3.0,
    max_cache_gb: Optional[float] = None,
    bytes_per_sample: Optional[float] = None,
    seed: int = 1337,
) -> Dict[str, Any]:
    """Đề xuất subset huấn luyện theo quota thời gian và đĩa. Chọn image_id tất định theo hash+seed."""
    ids = list(image_ids) if image_ids is not None else None
    avail = len(ids) if ids is not None else n_available
    if not avail:
        return _not_found("dữ liệu huấn luyện khả dụng", "(n_available=0/None)", subset_size=0, image_ids=[])
    limits = {"available": int(avail)}
    sps = _num(sec_per_step)
    hrs = _num(time_budget_hours)
    notes: List[str] = []
    if sps and hrs and epochs > 0:
        limits["time_quota"] = int(hrs * 3600 / sps * effective_bs / epochs)
    else:
        notes.append("Quota thời gian: chưa đo sec_per_step hoặc chưa đặt time_budget_hours.")
    cg, bps = _num(max_cache_gb), _num(bytes_per_sample)
    if cg is not None and bps:
        limits["disk_quota"] = int(cg * 1e9 / bps)
    binding = min(limits, key=lambda k: limits[k])
    size = max(min(limits.values()), 0)
    rep: Dict[str, Any] = {
        "found": True,
        "subset_size": size,
        "limits": limits,
        "binding_limit": binding,
        "estimated_steps": int(size * epochs / effective_bs) if effective_bs else None,
        "notes": notes,
    }
    if ids is not None:
        rep["image_ids"] = _stable_order(ids, seed)[:size]
    return rep


def recommend_min_config_2xT4(
    peak_gpu_gb: Optional[float] = None,
    base_gpu_gb: Optional[float] = None,
    measured_batch_size: Optional[int] = None,
    gpu_total_gb: float = 15.0,
    target_effective_bs: int = 16,
    qwen_fp16_gb: float = 7.5,
) -> Dict[str, Any]:
    """Cấu hình tối thiểu cho 2 x T4 (FP16, SDPA, không BF16/FlashAttention-2)."""
    rec: Dict[str, Any] = {
        "found": True,
        "precision": "fp16",
        "attn_implementation": "sdpa",
        "attn_fallback": "eager",
        "gradient_checkpointing": False,
        "num_gpus_train": 1,
        "notes": ["T4 không hỗ trợ BF16; không dùng FlashAttention-2."],
    }
    bs = 1
    peak, base = _num(peak_gpu_gb), _num(base_gpu_gb)
    if peak is not None and base is not None and measured_batch_size:
        per_sample = max(peak - base, 0.0) / measured_batch_size
        budget = gpu_total_gb * 0.9 - base
        bs = max(int(budget // per_sample), 1) if per_sample > 0 else target_effective_bs
        bs = min(bs, target_effective_bs)
        rec["measured"] = True
    else:
        rec["measured"] = False
        rec["notes"].append("Chưa có số đo GPU; dùng batch_size=1 an toàn, cần đo lại ở Architecture_Inspection.")
    rec["batch_size"] = bs
    rec["grad_accum"] = math.ceil(target_effective_bs / bs)
    rec["effective_bs"] = bs * rec["grad_accum"]
    if qwen_fp16_gb > gpu_total_gb * 0.9:
        rec["num_gpus_train"] = 2
        rec["notes"].append("Qwen FP16 không vừa 1 GPU: chia model qua 2 GPU (device_map).")
    else:
        rec["notes"].append("GPU thứ hai dùng song song cho đánh giá/shard cohort, không bắt buộc cho train.")
    return rec
