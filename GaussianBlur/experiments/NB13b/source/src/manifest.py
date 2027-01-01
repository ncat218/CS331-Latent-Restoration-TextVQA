"""Manifest của Eval_Cohort: chọn theo seed cố định, lưu JSON, hash nội dung, khoá sau khi xem kết quả.

Việc chọn cohort chỉ phụ thuộc seed và danh sách question_id của TextVQA val,
KHÔNG phụ thuộc bất kỳ output nào của model (Requirement 7.1).
Selection depends only on the seed and the val question_ids.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .roi import expand_bbox, validate_bbox

DEFAULT_WORK_DIR = "/kaggle/working"
DEFAULT_FILENAME = "manifest.json"
FALLBACK_QWEN3B_SOURCE = "fallback_qwen3b_grounding"
# "fallback" giữ nguyên hành vi cũ; "fallback_qwen3b_grounding" = ROI sinh lại bằng
# Qwen2.5-VL-3B frozen trên ảnh blur (task 1.22), KHÁC ROI gốc của Vision-RL2.
FALLBACK_ROI_SOURCES = ("fallback", FALLBACK_QWEN3B_SOURCE)
ROI_SOURCES = ("vision_rl2",) + FALLBACK_ROI_SOURCES
FULL_IMAGE_FLAG = "full_image"


class ManifestLockedError(RuntimeError):
    """Raised when trying to modify a manifest already marked as 'results seen'."""


@dataclass
class ManifestEntry:
    question_id: int
    image_id: str
    question: str
    answers: List[str]
    roi_bbox_original: List[float]
    roi_bbox_expanded: List[float]
    roi_source: str
    blur_radius: float
    seed: int
    # None = ROI thật; "full_image" = model từ chối/bbox lỗi nên ROI = toàn ảnh (task 1.24)
    roi_fallback: Optional[str] = None


@dataclass
class Manifest:
    seed: int
    size: int
    created_at: str
    entries: List[ManifestEntry] = field(default_factory=list)
    excluded: List[Dict[str, Any]] = field(default_factory=list)
    fallback_reason: Optional[str] = None
    results_seen: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def manifest_hash(m: Manifest) -> str:
    """SHA-256 của nội dung manifest, bỏ qua created_at và results_seen
    (để hash ổn định khi lưu/nạp lại hoặc khi đánh dấu đã xem)."""
    d = m.to_dict()
    d.pop("created_at", None)
    d.pop("results_seen", None)
    for e in d.get("entries", []):  # tương thích hash của manifest cũ (chưa có trường roi_fallback)
        if e.get("roi_fallback") is None:
            e.pop("roi_fallback", None)
    blob = json.dumps(d, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def select_question_ids(question_ids: Sequence[int], seed: int, size: int) -> List[int]:
    """Chọn `size` question_id tất định theo seed (sắp xếp trước rồi shuffle bằng RNG riêng)."""
    ids = sorted({int(q) for q in question_ids})
    if size > len(ids):
        raise ValueError(f"Requested size {size} > available val questions {len(ids)}")
    rng = random.Random(seed)
    rng.shuffle(ids)
    return sorted(ids[:size])


def _image_size(sample) -> Optional[tuple]:
    w, h = getattr(sample, "width", None), getattr(sample, "height", None)
    if w and h:
        return int(w), int(h)
    try:
        from PIL import Image

        with Image.open(sample.image_path) as im:
            return im.size
    except Exception:
        return None


def build_manifest(
    seed: int,
    size: int,
    samples: Optional[Sequence[Any]] = None,
    roi_lookup: Optional[Dict[int, Dict[str, Any]]] = None,
    blur_radius: float = 2.0,
    roi_expand_ratio: float = 0.2,
    fallback_reason: Optional[str] = None,
    save_path: Optional[str] = None,
    cohort_ids: Optional[Sequence[int]] = None,
) -> Manifest:
    """Dựng Manifest Eval_Cohort.

    - samples: danh sách Sample của TextVQA val (mặc định nạp bằng load_textvqa('val')).
    - roi_lookup: {question_id: {"bbox": [x1,y1,x2,y2], "source": "vision_rl2"|"fallback"}}.
      Không có ROI hoặc ROI không hợp lệ -> vào excluded[], KHÔNG tự tạo ROI thay thế.
    - size 500 yêu cầu fallback_reason (ghi lại lý do dùng cohort 500).
    - cohort_ids: nếu có thì dùng đúng các question_id này (bắt buộc đủ ``size``) thay vì chọn theo seed.
    - save_path: nếu có thì lưu JSON ngay (dùng default_manifest_path() cho /kaggle/working).
    """
    if size == 500 and not fallback_reason:
        raise ValueError("size=500 is the fallback cohort; a fallback_reason is required.")
    if samples is None:
        from .data_textvqa import load_textvqa

        samples = load_textvqa("val")
    roi_lookup = roi_lookup or {}
    by_qid = {int(s.question_id): s for s in samples}
    if cohort_ids is not None:
        # cohort đã chọn/lưu trước (cohort_question_ids.json): dùng đúng các id đó, không chọn lại theo seed
        chosen = sorted({int(q) for q in cohort_ids})
        if len(chosen) != size:
            raise ValueError(f"cohort_ids has {len(chosen)} ids but size={size}")
    else:
        chosen = select_question_ids(list(by_qid), seed, size)

    entries: List[ManifestEntry] = []
    excluded: List[Dict[str, Any]] = []
    for qid in chosen:
        s = by_qid.get(qid)
        if s is None:  # defensive: cannot happen given chosen ⊂ by_qid
            excluded.append({"id": qid, "reason": "sample missing"})
            continue
        if s.image_path is None or not os.path.isfile(s.image_path):
            excluded.append({"id": qid, "reason": "image file missing"})
            continue
        roi = roi_lookup.get(qid)
        if not roi or roi.get("bbox") is None:
            excluded.append({"id": qid, "reason": "ROI missing"})
            continue
        source = roi.get("source")
        if source not in ROI_SOURCES:
            excluded.append({"id": qid, "reason": f"invalid roi_source: {source!r}"})
            continue
        wh = _image_size(s)
        if wh is None:
            excluded.append({"id": qid, "reason": "cannot read image size"})
            continue
        bbox = [float(v) for v in roi["bbox"]] if _is_seq4(roi["bbox"]) else roi["bbox"]
        reason = validate_bbox(bbox, wh)
        if reason is not None:
            excluded.append({"id": qid, "reason": f"invalid ROI: {reason}"})
            continue
        rf = roi.get("roi_fallback")
        if rf not in (None, FULL_IMAGE_FLAG):
            excluded.append({"id": qid, "reason": f"invalid roi_fallback: {rf!r}"})
            continue
        entries.append(
            ManifestEntry(
                question_id=qid,
                image_id=str(s.image_id),
                question=s.question,
                answers=list(s.answers),
                roi_bbox_original=bbox,
                roi_bbox_expanded=expand_bbox(bbox, wh, roi_expand_ratio),
                roi_source=source,
                blur_radius=float(blur_radius),
                seed=int(seed),
                roi_fallback=rf,
            )
        )
    m = Manifest(
        seed=int(seed),
        size=int(size),
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        entries=entries,
        excluded=excluded,
        fallback_reason=fallback_reason if size == 500 else None,
    )
    if save_path:
        save_manifest(m, save_path)
    return m


def entries_with_real_roi(m: Manifest) -> List[ManifestEntry]:
    """Tập con có ROI thật (loại mục ``roi_fallback == "full_image"``) để báo cáo song song với cả cohort."""
    return [e for e in m.entries if e.roi_fallback is None]


def assert_same_cohort(m: Manifest, cohort_ids: Sequence[int]) -> None:
    """question_id của Manifest (entries + excluded) phải đúng bằng cohort đã chọn trước (cohort_question_ids.json)."""
    got = [e.question_id for e in m.entries] + [int(x["id"]) for x in m.excluded]
    want = [int(i) for i in cohort_ids]
    assert len(got) == len(set(got)), "Manifest có question_id trùng"
    assert set(got) == set(want), (
        f"Cohort lệch: thiếu {sorted(set(want) - set(got))[:5]}, thừa {sorted(set(got) - set(want))[:5]}")


COHORT_FILENAME = "cohort_question_ids.json"


class CohortError(RuntimeError):
    """Cohort đã lưu không hợp lệ hoặc mâu thuẫn giữa các bản (working vs input)."""


def _read_cohort_file(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    ids = d.get("question_ids") if isinstance(d, dict) else None
    if not isinstance(ids, list) or not ids:
        raise CohortError(f"'{path}' không có danh sách question_ids hợp lệ.")
    ids = [int(i) for i in ids]
    if len(ids) != len(set(ids)):
        raise CohortError(f"'{path}' có question_id trùng.")
    return {"seed": d.get("seed"), "ids": ids}


def resolve_cohort_ids(val_question_ids: Sequence[int], seed: int, size: int, fallback_size: int,
                       work_root: str, input_root: str, log=print) -> Dict[str, Any]:
    """Chọn cohort cho notebook 00 mà KHÔNG phụ thuộc output model (task 1.25).

    Ưu tiên cohort ĐÃ LƯU (``cohort_question_ids.json`` trong working, rồi trong input, tức output của
    phiên trước được attach) để cohort giữ nguyên tuyệt đối; nếu chưa có thì chọn theo seed rồi ghi vào working.
    Bản working và các bản input mà khác nhau, hoặc chứa id ngoài TextVQA val -> ``CohortError``.
    Trả {"ids", "source", "path", "seed_selection_matches"}."""
    import glob

    val = {int(q) for q in val_question_ids}
    work_path = os.path.join(work_root, COHORT_FILENAME)
    paths = [work_path] if os.path.isfile(work_path) else []
    paths += [p for p in sorted(glob.glob(os.path.join(input_root, "**", COHORT_FILENAME), recursive=True))
              if os.path.abspath(p) != os.path.abspath(work_path)]
    loaded = [(p, _read_cohort_file(p)) for p in paths]
    try:
        seeded = select_question_ids(list(val), seed, size)
    except ValueError as e:
        log(f"Dùng cohort fallback: {e}")
        seeded = select_question_ids(list(val), seed, fallback_size)
    if not loaded:
        os.makedirs(work_root, exist_ok=True)
        with open(work_path, "w", encoding="utf-8") as f:
            json.dump({"seed": seed, "question_ids": seeded}, f)
        return {"ids": seeded, "source": "seed", "path": work_path, "seed_selection_matches": True}
    ref_path, ref = loaded[0]
    for p, d in loaded[1:]:
        if set(d["ids"]) != set(ref["ids"]):
            raise CohortError(f"Cohort khác nhau giữa '{ref_path}' và '{p}'. Chỉ attach MỘT output notebook 00 làm input, "
                              "hoặc xóa file sai.")
    unknown = sorted(set(ref["ids"]) - val)
    if unknown:
        raise CohortError(f"Cohort đã lưu ở '{ref_path}' có {len(unknown)} question_id không có trong TextVQA val "
                          f"(vd {unknown[:5]}).")
    ids = sorted(ref["ids"])
    matches = set(ids) == set(seeded)
    if not matches:
        log(f"CẢNH BÁO: cohort đã lưu ({ref_path}, seed={ref['seed']}) KHÁC cohort chọn theo seed={seed}/size={size}. "
            "Vẫn dùng cohort đã lưu để giữ nguyên question_id đã có kết quả.")
    if os.path.abspath(ref_path) != os.path.abspath(work_path):
        os.makedirs(work_root, exist_ok=True)
        with open(work_path, "w", encoding="utf-8") as f:
            json.dump({"seed": ref["seed"], "question_ids": ids}, f)
    return {"ids": ids, "source": ref_path, "path": work_path, "seed_selection_matches": matches}


def roi_missing_guard(m: Manifest, using_vision_rl2: bool) -> Optional[str]:
    """Thông báo lỗi lớn nếu manifest sắp loại id với lý do "ROI missing" trong khi KHÔNG dùng Vision-RL2
    (nghĩa là bước rerun/resume chưa chạy hoặc chưa xong). ``None`` nếu không có vấn đề."""
    if using_vision_rl2:
        return None
    missing = [x["id"] for x in m.excluded if x.get("reason") == "ROI missing"]
    if not missing:
        return None
    return ("!" * 70 + f"\nLỖI: Manifest sắp LOẠI {len(missing)} question_id với lý do 'ROI missing' "
            f"(vd {missing[:5]}) trong khi KHÔNG dùng ROI Vision-RL2.\n"
            "Nguyên nhân thường gặp: bước rerun ROI (cell 6c) CHƯA CHẠY hoặc chưa xong (không có GPU, lỗi nạp model, "
            "COHORT_IDS rỗng, hoặc thiếu file resume roi_artifact/roi_failures từ output phiên trước).\n"
            "→ Chạy lại cell h1 và 6c với GPU rồi mới dựng Manifest. Manifest này KHÔNG được lưu.\n" + "!" * 70)


def _is_seq4(b) -> bool:
    try:
        return len(b) == 4 and all(isinstance(v, (int, float)) for v in b)
    except TypeError:
        return False


def default_manifest_path(work_dir: str = DEFAULT_WORK_DIR, filename: str = DEFAULT_FILENAME) -> str:
    return os.path.join(work_dir, filename)


def save_manifest(m: Manifest, path: Optional[str] = None) -> str:
    """Lưu manifest JSON. Từ chối ghi đè nếu file đang có đã đánh dấu results_seen
    và nội dung mới khác (Requirement 7.5)."""
    path = path or default_manifest_path()
    if os.path.isfile(path):
        old = load_manifest(path)
        if old.results_seen and manifest_hash(old) != manifest_hash(m):
            raise ManifestLockedError(
                f"Manifest '{path}' is marked 'results seen'; modification refused."
            )
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    d = m.to_dict()
    d["content_hash"] = manifest_hash(m)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2, sort_keys=True)
    return path


def load_manifest(path: Optional[str] = None) -> Manifest:
    path = path or default_manifest_path()
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    stored = d.pop("content_hash", None)
    m = Manifest(
        seed=d["seed"],
        size=d["size"],
        created_at=d["created_at"],
        entries=[ManifestEntry(**e) for e in d["entries"]],
        excluded=d.get("excluded", []),
        fallback_reason=d.get("fallback_reason"),
        results_seen=bool(d.get("results_seen", False)),
    )
    if stored is not None and stored != manifest_hash(m):
        raise ValueError(f"Manifest '{path}' content hash mismatch (file was modified).")
    return m


def mark_results_seen(path: Optional[str] = None) -> Manifest:
    """Đánh dấu manifest đã xem kết quả; sau đó mọi thay đổi nội dung bị từ chối."""
    path = path or default_manifest_path()
    m = load_manifest(path)
    m.results_seen = True
    save_manifest(m, path)
    return m


def modify_manifest(m: Manifest, path: Optional[str] = None, **changes) -> Manifest:
    """Sửa trường của manifest (vd. entries, excluded). Từ chối nếu đã 'results seen'."""
    if m.results_seen:
        raise ManifestLockedError("Manifest is marked 'results seen'; modification refused.")
    for k, v in changes.items():
        if not hasattr(m, k) or k == "results_seen":
            raise AttributeError(f"Cannot modify manifest field '{k}'")
        setattr(m, k, v)
    if path:
        save_manifest(m, path)
    return m
