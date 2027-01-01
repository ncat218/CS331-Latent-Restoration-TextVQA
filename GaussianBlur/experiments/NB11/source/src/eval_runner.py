"""Chạy Config_A/B/C trên Eval_Cohort (task 3.2) và tổng hợp kết quả.

Config_A: ảnh clean (global).            Config_B: ảnh blur (global).
Config_C: ảnh blur (global) + ROI crop CẮT TỪ ẢNH BLUR (``roi_bbox_expanded``) làm ảnh thứ hai;
          mục ``roi_fallback == "full_image"`` thì ROI = toàn bộ ảnh blur (quy tắc đã chốt).

``run_config`` không biết gì về model: nhận ``generate_fn(global_img, question, roi_img) -> dict`` nên test được
bằng fake. Dự đoán ghi từng dòng vào ``preds_<config>.jsonl`` (flush mỗi mẫu) để resume sau khi hết session.
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from .blur import blur_image
from .metrics import paired_bootstrap_ci, paired_counts, vqa_accuracy

CONFIGS = ("A", "B", "C")
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
RIGHT_THR = 0.5   # "đúng" = VQA soft acc >= 0.5 khi phân tích lỗi


def preds_path(work_root: str, config_name: str) -> str:
    return os.path.join(work_root, f"preds_{config_name}.jsonl")


# ----------------------------------------------------------------------------- ảnh
def find_image_paths(image_ids: Sequence[str], input_root: str, extra_roots: Sequence[str] = ()) -> Dict[str, str]:
    """Tìm ảnh theo image_id (tên file không đuôi) trong ``input_root`` (đệ quy). Ưu tiên thư mục tên
    ``train_images`` (TextVQA val dùng ảnh train của OpenImages); không hardcode một đường dẫn."""
    want = {str(i) for i in image_ids}
    found: Dict[str, str] = {}

    def scan(root: str, only_dirs_named: Optional[str]) -> None:
        for dp, _dn, fns in os.walk(root):
            if only_dirs_named and os.path.basename(dp) != only_dirs_named:
                continue
            for f in fns:
                stem, ext = os.path.splitext(f)
                if ext.lower() in IMG_EXT and stem in want and stem not in found:
                    found[stem] = os.path.join(dp, f)
            if len(found) == len(want):
                return

    for root in [input_root, *extra_roots]:
        if os.path.isdir(root):
            scan(root, "train_images")
    if len(found) < len(want):  # fallback: mọi thư mục
        for root in [input_root, *extra_roots]:
            if os.path.isdir(root) and len(found) < len(want):
                scan(root, None)
    return found


def config_inputs(config_name: str, entry: Any, image_path: str):
    """Trả ``(global_image, roi_image | None)`` cho một mẫu. ROI của C luôn lấy từ ảnh ĐÃ BLUR."""
    from PIL import Image

    if config_name not in CONFIGS:
        raise ValueError(f"config không hợp lệ: {config_name!r}")
    with Image.open(image_path) as im:
        clean = im.convert("RGB")
    if config_name == "A":
        return clean, None
    blurred = blur_image(clean, entry.blur_radius)
    if config_name == "B":
        return blurred, None
    if entry.roi_fallback == "full_image":
        return blurred, blurred.copy()
    # roi_bbox_expanded đã mở rộng + clip sẵn trong manifest: cắt thẳng, không mở rộng lần nữa
    x1, y1, x2, y2 = entry.roi_bbox_expanded
    box = (int(math.floor(x1)), int(math.floor(y1)), int(math.ceil(x2)), int(math.ceil(y2)))
    roi = blurred.crop(box)
    if roi.size[0] < 1 or roi.size[1] < 1:
        raise ValueError(f"ROI crop rỗng: bbox={entry.roi_bbox_expanded} size={blurred.size}")
    return blurred, roi


# ----------------------------------------------------------------------------- file dự đoán
def load_preds(path: str) -> Dict[int, Dict[str, Any]]:
    """Đọc jsonl -> {question_id: bản ghi cuối cùng}. Dòng cuối hỏng (ghi dở khi session chết) bị bỏ qua."""
    out: Dict[int, Dict[str, Any]] = {}
    if not os.path.isfile(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                out[int(r["question_id"])] = r
            except (ValueError, KeyError):
                continue
    return out


def is_degenerate(pred: Optional[str]) -> bool:
    """Rỗng hoặc chỉ lặp một ký tự ('!!!!!...')."""
    s = (pred or "").strip()
    return len(s) == 0 or (len(s) >= 4 and len(set(s)) == 1)


def run_config(
    config_name: str,
    manifest: Any,
    cfg: Any,
    generate_fn: Callable[[Any, str, Any], Dict[str, Any]],
    image_paths: Dict[str, str],
    out_path: Optional[str] = None,
    limit: Optional[int] = None,
    retry_errors: bool = True,
    max_consecutive_errors: int = 20,
    estimate_after: int = 20,
    progress_every: int = 50,
    require_locked: bool = True,
    log: Callable[[str], None] = print,
    clock: Callable[[], float] = time.time,
) -> Dict[str, Any]:
    """Chạy một config trên ``manifest.entries``, ghi ``preds_<config>.jsonl``, trả tóm tắt.

    * Resume: bỏ qua ``question_id`` đã có bản ghi THÀNH CÔNG; bản ghi lỗi được chạy lại (``retry_errors``).
    * Mỗi mẫu một dòng: question_id, pred, raw, vqa_acc, n_image_tokens, latency_s, nonfinite, error (+ chẩn đoán).
    * Mẫu lỗi (thiếu ảnh, OOM, exception) được GHI với ``error`` và ``vqa_acc=None``, không bị bỏ âm thầm.
    * ``require_locked``: Manifest phải ở trạng thái ``results_seen`` (đã gọi ``mark_results_seen``) trước khi sinh.
    """
    if require_locked and not getattr(manifest, "results_seen", False):
        raise RuntimeError("Manifest chưa mark_results_seen: gọi mark_results_seen() TRƯỚC khi sinh dự đoán đầu tiên.")
    out_path = out_path or preds_path(cfg.paths.work_root, config_name)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    done = load_preds(out_path)
    entries = list(manifest.entries)[: limit if limit else None]
    todo = [e for e in entries if not (e.question_id in done and (done[e.question_id].get("error") is None or not retry_errors))]
    n_skip = len(entries) - len(todo)
    log(f"[{config_name}] {len(entries)} mẫu; bỏ qua {n_skip} (đã có trong {os.path.basename(out_path)}); chạy {len(todo)}.")
    t_start = clock()
    n_new = n_err = consecutive = 0
    f = open(out_path, "a", encoding="utf-8")
    try:
        for i, e in enumerate(todo):
            t0 = clock()
            rec: Dict[str, Any] = {"question_id": e.question_id, "config": config_name, "pred": None, "raw": None,
                                   "vqa_acc": None, "n_image_tokens": None, "latency_s": None,
                                   "nonfinite": False, "error": None}
            try:
                path = image_paths.get(str(e.image_id))
                if path is None:
                    raise FileNotFoundError(f"không tìm thấy ảnh image_id={e.image_id}")
                g_img, roi_img = config_inputs(config_name, e, path)
                res = generate_fn(g_img, e.question, roi_img)
                raw = res.get("raw")
                pred = (raw or "").strip()
                rec.update({k: v for k, v in res.items() if k not in ("raw", "image_tokens_each")})
                rec.update({"pred": pred, "raw": raw, "vqa_acc": vqa_accuracy(pred, e.answers),
                            "nonfinite": bool(res.get("nonfinite_scores") or res.get("vision_nonfinite"))})
                rec["n_image_tokens"] = res.get("n_image_tokens")
                if res.get("image_tokens_each") is not None:
                    rec["image_tokens_each"] = res["image_tokens_each"]
                consecutive = 0
            except Exception as ex:  # noqa: BLE001  (OOM, ảnh hỏng, ...): ghi lại, không bỏ âm thầm
                rec["error"] = f"{type(ex).__name__}: {ex}"
                n_err += 1
                consecutive += 1
            rec["latency_s"] = round(clock() - t0, 4)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 25 == 0:
                os.fsync(f.fileno())
            n_new += 1
            if rec["error"]:
                log(f"  [{config_name}] LỖI q{e.question_id}: {rec['error']}")
            if consecutive >= max_consecutive_errors:
                raise RuntimeError(f"[{config_name}] {consecutive} lỗi liên tiếp, dừng sớm (đã lưu {n_new} bản ghi). "
                                   f"Lỗi cuối: {rec['error']}")
            elapsed = clock() - t_start
            remaining = len(todo) - (i + 1)
            if i + 1 == estimate_after and remaining > 0:
                per = elapsed / (i + 1)
                log(f"  [{config_name}] ĐO THỰC TẾ sau {i + 1} mẫu: {per:.2f}s/mẫu -> ước tính còn {remaining} mẫu "
                    f"~ {per * remaining / 60:.1f} phút.")
            elif (i + 1) % max(1, progress_every) == 0 and remaining > 0:
                per = elapsed / (i + 1)
                log(f"  [{config_name}] {i + 1}/{len(todo)} | {per:.2f}s/mẫu | còn ~{per * remaining / 60:.1f} phút | lỗi {n_err}")
    finally:
        f.flush()
        f.close()
    final = load_preds(out_path)
    n_ok = sum(1 for e in entries if e.question_id in final and final[e.question_id].get("error") is None)
    log(f"[{config_name}] xong: mới {n_new}, lỗi mới {n_err}, thành công tổng {n_ok}/{len(entries)}, thời gian {clock() - t_start:.0f}s.")
    return {"config": config_name, "path": out_path, "n_entries": len(entries), "n_skipped_resume": n_skip,
            "n_new": n_new, "n_errors_new": n_err, "n_ok_total": n_ok, "n_failed_total": len(entries) - n_ok}


def run_parallel(queues: Dict[int, Sequence[str]], runner: Callable[[int, str], Any]) -> Dict[str, Any]:
    """Chế độ 2 GPU đơn giản: mỗi GPU một thread, chạy tuần tự các config trong hàng đợi của nó.
    ``runner(device, config_name)`` tự nạp/dùng model của device đó và ghi file jsonl riêng của config.
    Lỗi của một thread được ném lại sau khi các thread kia kết thúc."""
    from concurrent.futures import ThreadPoolExecutor

    def worker(dev: int):
        return {name: runner(dev, name) for name in queues[dev]}

    results: Dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=max(1, len(queues))) as ex:
        futs = {dev: ex.submit(worker, dev) for dev in queues}
        errs = []
        for dev, fu in futs.items():
            try:
                results.update(fu.result())
            except Exception as e:  # noqa: BLE001
                errs.append(f"GPU{dev}: {type(e).__name__}: {e}")
    if errs:
        raise RuntimeError("; ".join(errs))
    return results


# ----------------------------------------------------------------------------- tổng hợp
def compute_results(manifest: Any, preds: Dict[str, Dict[int, Dict[str, Any]]], n_boot: int = 10000,
                    seed: int = 1337) -> Dict[str, Any]:
    """Accuracy từng config, Paired_Bootstrap_CI (B-A, C-B), improved/worsened/unchanged, trên 2 tập:
    ``all`` (mọi mẫu) và ``real_roi`` (loại ``roi_fallback == "full_image"``).

    Tập loại trừ là HỢP của các mẫu lỗi ở BẤT KỲ config nào, nên mọi config được tính trên cùng một tập mẫu."""
    names = [c for c in CONFIGS if c in preds]
    ok = lambda c, q: q in preds[c] and preds[c][q].get("error") is None  # noqa: E731
    excluded: Dict[int, Dict[str, str]] = {}
    for e in manifest.entries:
        errs = {c: (preds[c][e.question_id].get("error") if e.question_id in preds[c] else "chưa chạy")
                for c in names if not ok(c, e.question_id)}
        if errs:
            excluded[e.question_id] = errs
    keep = [e for e in manifest.entries if e.question_id not in excluded]
    out: Dict[str, Any] = {
        "configs": names, "n_manifest_entries": len(manifest.entries), "n_excluded_common": len(excluded),
        "excluded": {str(k): v for k, v in excluded.items()},
        "n_failed_per_config": {c: sum(1 for e in manifest.entries if not ok(c, e.question_id)) for c in names},
        "subsets": {},
    }
    for sname, ents in (("all", keep), ("real_roi", [e for e in keep if e.roi_fallback is None])):
        if not ents:
            out["subsets"][sname] = {"n": 0}
            continue
        acc = {c: [preds[c][e.question_id]["vqa_acc"] for e in ents] for c in names}
        sub: Dict[str, Any] = {"n": len(ents), "accuracy": {c: 100.0 * sum(v) / len(v) for c, v in acc.items()}}
        # CI 95% của trung bình từng config (bootstrap trên mẫu; = paired CI của (x - 0))
        sub["accuracy_ci95"] = {c: [100.0 * x for x in paired_bootstrap_ci([0.0] * len(v), v, n=n_boot, seed=seed)]
                                for c, v in acc.items()}
        for label, base, new in (("exp1_B_minus_A", "A", "B"), ("exp2_C_minus_B", "B", "C")):
            if base in acc and new in acc:
                lo, hi = paired_bootstrap_ci(acc[base], acc[new], n=n_boot, seed=seed)
                diff = 100.0 * (sum(acc[new]) - sum(acc[base])) / len(ents)
                sub[label] = {"diff": diff, "ci95": [100.0 * lo, 100.0 * hi], **paired_counts(acc[base], acc[new])}
        out["subsets"][sname] = sub
    return out


def results_rows(res: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Dòng phẳng cho CSV: mỗi (subset, config) một dòng, và mỗi (subset, so sánh) một dòng."""
    rows = []
    for sname, sub in res["subsets"].items():
        if not sub.get("n"):
            continue
        for c, a in sub["accuracy"].items():
            rows.append({"subset": sname, "row": f"Config_{c}", "n": sub["n"], "accuracy": round(a, 3)})
        for k in ("exp1_B_minus_A", "exp2_C_minus_B"):
            if k in sub:
                r = sub[k]
                rows.append({"subset": sname, "row": k, "n": sub["n"], "accuracy": round(r["diff"], 3),
                             "ci95_lo": round(r["ci95"][0], 3), "ci95_hi": round(r["ci95"][1], 3),
                             "improved": r["improved"], "worsened": r["worsened"], "unchanged": r["unchanged"]})
    return rows


def error_groups(manifest: Any, preds: Dict[str, Dict[int, Dict[str, Any]]], thr: float = RIGHT_THR,
                 eps: float = 1e-9) -> Dict[str, List[int]]:
    """Ba nhóm phân tích lỗi (chỉ mẫu thành công ở mọi config): A đúng & B sai; B sai & C đúng; C kém B."""
    g: Dict[str, List[int]] = {"A_right_B_wrong": [], "B_wrong_C_right": [], "C_worse_than_B": []}
    for e in manifest.entries:
        q = e.question_id
        try:
            a, b, c = (preds[k][q] for k in "ABC")
        except KeyError:
            continue
        if any(r.get("error") is not None for r in (a, b, c)):
            continue
        a, b, c = a["vqa_acc"], b["vqa_acc"], c["vqa_acc"]
        if a >= thr and b < thr:
            g["A_right_B_wrong"].append(q)
        if b < thr and c >= thr:
            g["B_wrong_C_right"].append(q)
        if c < b - eps:
            g["C_worse_than_B"].append(q)
    return g


def sanity_report(manifest: Any, preds: Dict[str, Dict[int, Dict[str, Any]]]) -> Dict[str, Any]:
    """Số liệu kiểm tra cần in to: non-finite, đáp án rỗng/suy biến, lỗi, vision hook không đo được."""
    rep: Dict[str, Any] = {}
    for c, d in preds.items():
        recs = [r for r in d.values() if r.get("error") is None]
        rep[c] = {
            "n_ok": len(recs),
            "n_failed": sum(1 for r in d.values() if r.get("error") is not None),
            "n_nonfinite": sum(1 for r in recs if r.get("nonfinite")),
            "n_degenerate_answers": sum(1 for r in recs if is_degenerate(r.get("pred"))),
            "n_vision_unmeasured": sum(1 for r in recs if r.get("vision_unmeasured")),
            "mean_latency_s": (sum(r["latency_s"] for r in recs) / len(recs)) if recs else None,
            "mean_image_tokens": (sum(r["n_image_tokens"] or 0 for r in recs) / len(recs)) if recs else None,
        }
    return rep
