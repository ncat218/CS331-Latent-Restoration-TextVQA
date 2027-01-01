"""Sinh ROI fallback bằng Qwen2.5-VL-3B-Instruct frozen (grounding trên ảnh BLUR).

Vì sao có file này: checkpoint Vision-RL2 chính thức không có cho Qwen2.5-VL-3B nên ROI gốc
không tái tạo được. ROI ở đây là PHƯƠNG ÁN THAY THẾ: model frozen, FP16, một T4, prompt
phụ thuộc câu hỏi, chỉ nhìn ảnh ĐÃ BLUR. KHÔNG dùng đáp án GT, KHÔNG dùng OCR GT.
Nhãn nguồn: ``fallback_qwen3b_grounding``. Config B/C phải đo lại với ROI này.

``generate_rois(questions, model, cfg)``: ``model`` là callable
``model(pil_image, question) -> (raw_text, (resized_w, resized_h))`` (xem ``QwenGrounder``),
nên logic parse/đổi toạ độ/checkpoint kiểm thử được mà không cần GPU.
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from .blur import blur_image
from .manifest import FALLBACK_QWEN3B_SOURCE
from .qwen_wrap import find_local_qwen, load_qwen  # noqa: F401  (re-export)
from .roi import validate_bbox

ROI_SOURCE = FALLBACK_QWEN3B_SOURCE
DEFAULT_ROI_FILENAME = "roi_artifact_fallback_qwen3b.json"
DEFAULT_FAIL_FILENAME = "roi_failures_fallback_qwen3b.json"
DEFAULT_FAIL_BEFORE_FILENAME = "roi_failures_fallback_qwen3b.before_rerun.json"  # bản lỗi gốc trước rerun
DEFAULT_FINAL_FILENAME = "roi_final_fallback_qwen3b.json"  # ROI cuối cho cohort (thật + toàn ảnh)
GROUNDING_PROMPT = (
    "Question about this image: {question}\n"
    "Locate the single image region that contains the text or object needed to answer the question. "
    'Output its bounding box in JSON format, e.g. [{{"bbox_2d": [x1, y1, x2, y2]}}].'
)
_NUM = r"(-?\d+(?:\.\d+)?)"
_RE_BBOX_KEY = re.compile(r'"?bbox(?:_2d)?"?\s*[:=]\s*[\[\(]\s*' + r"\s*,\s*".join([_NUM] * 4))
_RE_QWEN_BOX = re.compile(r"\(\s*" + _NUM + r"\s*,\s*" + _NUM + r"\s*\)\s*,?\s*\(\s*" + _NUM + r"\s*,\s*" + _NUM + r"\s*\)")
_RE_LIST4 = re.compile(r"[\[\(]\s*" + r"\s*,\s*".join([_NUM] * 4) + r"\s*[\]\)]")


# ----------------------------------------------------------------------------- parse
def _find_in_json(obj: Any) -> Optional[Sequence[float]]:
    if isinstance(obj, dict):
        for k in ("bbox_2d", "bbox", "box"):
            v = obj.get(k)
            if isinstance(v, (list, tuple)) and len(v) == 4:
                return v
        for v in obj.values():
            r = _find_in_json(v)
            if r is not None:
                return r
    elif isinstance(obj, (list, tuple)):
        if len(obj) == 4 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj):
            return obj
        for v in obj:
            r = _find_in_json(v)
            if r is not None:
                return r
    return None


def parse_bbox(text: Optional[str]) -> Optional[list]:
    """Rút bbox [x1,y1,x2,y2] đầu tiên từ output của model; ``None`` nếu không có.
    Chịu: JSON (có/không code fence), ``bbox_2d: [..]`` lệch JSON, ``[a,b,c,d]``, ``(a,b),(c,d)``."""
    if not text or not isinstance(text, str):
        return None
    t = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    body = fence.group(1) if fence else t
    for cand in (body, t):
        try:
            r = _find_in_json(json.loads(cand))
            if r is not None:
                return [float(v) for v in r]
        except (ValueError, TypeError):
            pass
    for rx in (_RE_BBOX_KEY, _RE_QWEN_BOX, _RE_LIST4):
        m = rx.search(t)
        if m:
            return [float(g) for g in m.groups()]
    return None


# ----------------------------------------------------------------------------- toạ độ
def smart_resize(h: int, w: int, factor: int = 28, min_pixels: int = 56 * 56,
                 max_pixels: int = 14 * 14 * 4 * 1280) -> Tuple[int, int]:
    """Bản sao logic smart_resize của Qwen2.5-VL (dùng khi không có image_grid_thw). Trả (h, w)."""
    h_bar = max(factor, round(h / factor) * factor)
    w_bar = max(factor, round(w / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = max(factor, math.floor(h / beta / factor) * factor)
        w_bar = max(factor, math.floor(w / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_bar = math.ceil(h * beta / factor) * factor
        w_bar = math.ceil(w * beta / factor) * factor
    return h_bar, w_bar


def to_original_pixels(bbox: Sequence[float], resized_wh: Tuple[int, int], orig_wh: Tuple[int, int]) -> list:
    """Đổi bbox tuyệt đối trên ảnh đã resize của Qwen về pixel ảnh gốc (chưa clip)."""
    rw, rh = resized_wh
    ow, oh = orig_wh
    if rw <= 0 or rh <= 0:
        raise ValueError(f"invalid resized size {resized_wh}")
    sx, sy = ow / rw, oh / rh
    x1, y1, x2, y2 = (float(v) for v in bbox)
    return [x1 * sx, y1 * sy, x2 * sx, y2 * sy]


def _clip(bbox: Sequence[float], wh: Tuple[int, int]) -> list:
    w, h = wh
    x1, y1, x2, y2 = bbox
    return [min(max(x1, 0.0), w), min(max(y1, 0.0), h), min(max(x2, 0.0), w), min(max(y2, 0.0), h)]


# ----------------------------------------------------------------------------- lưu/nạp
def _atomic_dump(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def _load_json_dict(path: str) -> dict:
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)  # file hỏng -> ValueError, KHÔNG ghi đè âm thầm
    if not isinstance(d, dict):
        raise ValueError(f"'{path}' phải là JSON object.")
    return d


def load_json_dict(path: str) -> dict:
    """Nạp JSON object (``{}`` nếu file chưa có); file hỏng thì raise, không ghi đè âm thầm."""
    return _load_json_dict(path)


def atomic_dump(obj: Any, path: str) -> None:
    _atomic_dump(obj, path)


def load_roi_artifact(path: str) -> Dict[int, Dict[str, Any]]:
    """Nạp artifact -> {int(question_id): {"bbox": [...], "source": ...}}."""
    return {int(k): v for k, v in _load_json_dict(path).items()}


def restore_resume_files(input_root: str, work_root: str, log=print,
                         names: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, Any]]:
    """Chép file resume (roi_artifact/roi_failures/before_rerun/roi_final) từ output phiên trước (đã attach
    làm input) sang working khi working CHƯA có (task 1.25). Nhiều bản trong input: chọn bản có nhiều mục nhất
    (ROI/lỗi của lần chạy đầy đủ nhất), hòa thì theo thứ tự đường dẫn. Không bao giờ ghi đè file working.
    Trả {tên: {"action": "copied"|"kept_work"|"absent", "source": path|None, "n": số mục|None}}."""
    import glob
    import shutil

    names = list(names) if names is not None else [
        DEFAULT_ROI_FILENAME, DEFAULT_FAIL_FILENAME, DEFAULT_FAIL_BEFORE_FILENAME, DEFAULT_FINAL_FILENAME]
    out: Dict[str, Dict[str, Any]] = {}
    for name in names:
        dst = os.path.join(work_root, name)
        if os.path.isfile(dst):
            out[name] = {"action": "kept_work", "source": dst, "n": len(_load_json_dict(dst))}
            continue
        cands = sorted(glob.glob(os.path.join(input_root, "**", name), recursive=True))
        scored = []
        for p in cands:
            try:
                scored.append((len(_load_json_dict(p)), p))
            except (OSError, ValueError):
                log(f"  (bỏ qua file resume không đọc được: {p})")
        if not scored:
            out[name] = {"action": "absent", "source": None, "n": None}
            continue
        n, best = sorted(scored, key=lambda t: (-t[0], t[1]))[0]
        os.makedirs(work_root, exist_ok=True)
        shutil.copy(best, dst)
        out[name] = {"action": "copied", "source": best, "n": n}
        log(f"Resume từ phiên trước: {best} ({n} mục) -> {dst}")
    return out


# ----------------------------------------------------------------------------- phân loại lỗi
PIPELINE_TAG = "vision_fp32_lm_fp16_v1"   # đánh dấu mẫu chạy SAU khi sửa lỗi FP16 (task 1.24)
FULL_IMAGE_FLAG = "full_image"
KIND_DEGENERATE = "degenerate"            # output lặp một ký tự ("!!!!...") = NaN/inf -> token id 0
KIND_REFUSAL = "refusal"                  # model trả lời không có bbox ("There are none.")
KIND_INVALID = "invalid_bbox"             # có bbox nhưng không hợp lệ sau đổi toạ độ
KIND_EXCEPTION = "exception"              # OOM, ảnh hỏng, ...: KHÔNG dùng full-image, phải chạy lại
FULL_IMAGE_KINDS = (KIND_DEGENERATE, KIND_REFUSAL, KIND_INVALID)


def is_degenerate_output(raw: Optional[str], min_len: int = 8) -> bool:
    """Output rỗng nghĩa hoặc chỉ lặp một ký tự (vd. 64 dấu '!')."""
    s = (raw or "").strip()
    return len(s) >= min_len and len(set(s)) == 1


def classify_failure(entry: Dict[str, Any]) -> str:
    """Phân loại một mục trong file failures (cả mục cũ không có trường ``kind``)."""
    if entry.get("kind"):
        return entry["kind"]
    reason = entry.get("reason") or ""
    raw = entry.get("raw") or ""
    if is_degenerate_output(raw):
        return KIND_DEGENERATE
    if reason.startswith("bbox không hợp lệ"):
        return KIND_INVALID
    if "không parse được" in reason or "parse" in reason.lower():
        return KIND_REFUSAL
    return KIND_EXCEPTION


# ----------------------------------------------------------------------------- sinh ROI
def _unpack_model_output(out) -> Tuple[str, Tuple[int, int], Dict[str, Any]]:
    """model có thể trả (raw, wh) hoặc (raw, wh, diag)."""
    if len(out) == 3:
        return out[0], out[1], dict(out[2] or {})
    return out[0], out[1], {}


def generate_rois(
    questions: Sequence[Any],
    model: Callable[[Any, str], Tuple],
    cfg: Any,
    roi_path: Optional[str] = None,
    failures_path: Optional[str] = None,
    save_every: int = 25,
    retry_failed: bool = False,
    verbose: bool = True,
) -> dict:
    """Sinh ROI cho ``questions`` (đối tượng có question_id, image_path, question).

    Chỉ đọc ba trường đó: không đụng tới đáp án hay OCR. Ảnh được blur bằng
    ``cfg.blur_radius`` trước khi đưa cho model. Resume: bỏ qua question_id đã có trong
    artifact (và đã ghi lỗi, trừ khi ``retry_failed``): ROI đã có KHÔNG bị sinh lại/ghi đè.
    Mẫu lỗi ghi vào file failures kèm ``kind``, lý do và cờ chẩn đoán, KHÔNG thay bằng bbox khác.
    ``model`` trả (raw, wh) hoặc (raw, wh, diag); ``diag`` (vd. ``nonfinite_scores``,
    ``vision_nonfinite``) được ghi cho từng mẫu vào artifact/failures.
    Trả {"artifact", "failures", "n_new", "n_skipped", "n_failed_new", ...}."""
    from PIL import Image

    work = cfg.paths.work_root
    roi_path = roi_path or os.path.join(work, DEFAULT_ROI_FILENAME)
    failures_path = failures_path or os.path.join(work, DEFAULT_FAIL_FILENAME)
    artifact = _load_json_dict(roi_path)
    failures = _load_json_dict(failures_path)

    def flush():
        _atomic_dump(artifact, roi_path)
        _atomic_dump(failures, failures_path)

    n_new = n_skip = n_fail = 0
    for i, q in enumerate(questions):
        key = str(int(q.question_id))
        if key in artifact or (key in failures and not retry_failed):
            n_skip += 1
            continue
        reason, raw, kind = None, None, None
        bbox, diag = None, {}
        try:
            with Image.open(q.image_path) as im:
                orig_wh = im.size
                blurred = blur_image(im, cfg.blur_radius)
            raw, resized_wh, diag = _unpack_model_output(model(blurred, q.question))
            if is_degenerate_output(raw):
                kind, reason = KIND_DEGENERATE, "output suy biến (lặp một ký tự), nghi NaN/inf trong forward"
            else:
                parsed = parse_bbox(raw)
                if parsed is None:
                    kind, reason = KIND_REFUSAL, "không parse được bbox từ output của model"
                else:
                    bbox = _clip(to_original_pixels(parsed, resized_wh, orig_wh), orig_wh)
                    reason = validate_bbox(bbox, orig_wh)
                    if reason is not None:
                        kind, reason = KIND_INVALID, f"bbox không hợp lệ sau đổi toạ độ: {reason}"
        except Exception as e:  # noqa: BLE001  (OOM, ảnh hỏng, ...): ghi lại, không thay thế
            kind, reason = KIND_EXCEPTION, f"{type(e).__name__}: {e}"
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
        diag["pipeline"] = PIPELINE_TAG
        if reason is None:
            entry = {"bbox": [round(float(v), 2) for v in bbox], "source": ROI_SOURCE, "diag": diag}
            artifact[key] = entry
            failures.pop(key, None)
            n_new += 1
        else:
            failures[key] = {"reason": reason, "raw": (raw or "")[:200], "kind": kind, "diag": diag}
            n_fail += 1
        if (n_new + n_fail) % max(1, save_every) == 0:
            flush()
            if verbose:
                print(f"  ROI: {i + 1}/{len(questions)} (mới {n_new}, lỗi {n_fail}, bỏ qua {n_skip})")
    flush()
    return {"artifact": artifact, "failures": failures, "n_new": n_new, "n_skipped": n_skip,
            "n_failed_new": n_fail, "roi_path": roi_path, "failures_path": failures_path}


# ----------------------------------------------------------------------------- quy tắc ROI toàn ảnh
def build_final_roi_lookup(
    cohort_ids: Sequence[int],
    artifact: Dict[Any, Dict[str, Any]],
    failures: Dict[Any, Dict[str, Any]],
    image_size_fn: Callable[[int], Optional[Tuple[int, int]]],
    require_pipeline_tag: bool = True,
) -> dict:
    """Quy tắc đã chốt (người dùng quyết định TRƯỚC khi xem accuracy): mọi câu trong cohort
    đều có ROI. Có ROI thật -> giữ nguyên. Còn lỗi (``degenerate``/``refusal``/``invalid_bbox``)
    sau khi đã chạy lại bằng pipeline đã sửa -> ROI = toàn ảnh ``[0,0,W,H]`` với
    ``roi_fallback="full_image"`` (``source`` vẫn là fallback_qwen3b_grounding).

    Không áp full-image cho: lỗi ``exception`` (OOM/ảnh hỏng, phải chạy lại), mẫu lỗi CHƯA
    được chạy lại sau khi sửa (thiếu ``diag.pipeline``; ``require_pipeline_tag``), mẫu không
    đọc được kích thước ảnh. Các mẫu đó vào ``pending`` và KHÔNG có trong ``lookup``.
    Trả {"lookup", "n_real", "n_full_image", "pending": {qid: lý do}, "full_image_ids"}."""
    art = {str(k): v for k, v in artifact.items()}
    fl = {str(k): v for k, v in failures.items()}
    lookup: Dict[int, Dict[str, Any]] = {}
    pending: Dict[int, str] = {}
    n_real = 0
    full_ids = []
    for qid in cohort_ids:
        key = str(int(qid))
        if key in art:
            e = art[key]
            lookup[int(qid)] = {"bbox": e["bbox"], "source": e.get("source", ROI_SOURCE)}
            n_real += 1
            continue
        f = fl.get(key)
        if f is None:
            pending[int(qid)] = "chưa có ROI và chưa có bản ghi lỗi (chưa sinh)"
            continue
        kind = classify_failure(f)
        if kind not in FULL_IMAGE_KINDS:
            pending[int(qid)] = f"lỗi '{kind}' cần chạy lại: {f.get('reason', '')[:80]}"
            continue
        if require_pipeline_tag and (f.get("diag") or {}).get("pipeline") != PIPELINE_TAG:
            pending[int(qid)] = "chưa được chạy lại sau khi sửa FP16 (thiếu diag.pipeline)"
            continue
        wh = image_size_fn(int(qid))
        if not wh or validate_bbox([0, 0, wh[0], wh[1]], wh) is not None:
            pending[int(qid)] = "không đọc được kích thước ảnh để tạo ROI toàn ảnh"
            continue
        lookup[int(qid)] = {"bbox": [0.0, 0.0, float(wh[0]), float(wh[1])], "source": ROI_SOURCE,
                            "roi_fallback": FULL_IMAGE_FLAG, "fallback_kind": kind,
                            "fallback_reason": f.get("reason", "")}
        full_ids.append(int(qid))
    return {"lookup": lookup, "n_real": n_real, "n_full_image": len(full_ids),
            "pending": pending, "full_image_ids": full_ids}


# ----------------------------------------------------------------------------- model thật
class QwenGrounder:
    """Bọc Qwen2.5-VL-3B-Instruct frozen. Gọi: ``grounder(pil_image, question) -> (raw, (rw, rh), diag)``.

    ``diag``: ``nonfinite_scores`` (logits sinh ra có NaN/inf), ``n_nonfinite_steps``, ``first_token_id``,
    cộng cờ vision (``vision_nonfinite``, ``vision_clamped``, ``vision_max_abs``) nếu có ``guard``."""

    def __init__(self, model, processor, max_new_tokens: int = 64, guard=None, info=None):
        self.model, self.processor, self.max_new_tokens = model, processor, max_new_tokens
        self.guard, self.info = guard, info or {}

    def __call__(self, image, question: str):
        import torch

        msgs = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": GROUNDING_PROMPT.format(question=question)}]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.model.device)
        if self.guard is not None:
            self.guard.reset()
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      num_beams=1, output_scores=True, return_dict_in_generate=True)
        seq = out.sequences
        gen = seq[:, inputs["input_ids"].shape[1]:]
        raw = self.processor.batch_decode(gen, skip_special_tokens=True)[0]
        bad_steps = sum(0 if bool(torch.isfinite(s).all()) else 1 for s in (out.scores or ()))
        diag = {"nonfinite_scores": bad_steps > 0, "n_nonfinite_steps": bad_steps,
                "first_token_id": int(gen[0, 0]) if gen.shape[1] else None}
        if self.guard is not None:
            diag.update(self.guard.flags())
        grid = inputs["image_grid_thw"][0]            # (t, h, w) theo patch 14
        return raw, (int(grid[2]) * 14, int(grid[1]) * 14), diag


def load_qwen_grounder(cfg: Any, model_id: Optional[str] = None, max_pixels: int = 1024 * 28 * 28,
                       vision_dtype: str = "fp32", lm_dtype: str = "fp16") -> QwenGrounder:
    """Nạp Qwen bằng ``qwen_wrap.load_qwen`` (vision FP32, LM FP16) và bọc thành grounder."""
    model, processor, info = load_qwen(cfg, model_id=model_id, max_pixels=max_pixels,
                                       vision_dtype=vision_dtype, lm_dtype=lm_dtype)
    return QwenGrounder(model, processor, guard=info.get("guard"), info=info)
