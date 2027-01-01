"""Vòng huấn luyện + đánh giá cho notebook 02 (PlugNet-inspired adaptation).

Ba mô hình học CÙNG batch, CÙNG số step, optimizer riêng, không chia sẻ gradient (đầu vào của probe là token đã detach):
  main        = Enhancer + head (+ PSU)            trên token ROI mờ
  head_raw    = head                               trên token ROI mờ THÔ (recognizer baseline, Gate_4)
  head_clean  = head                               trên token crop CLEAN (cận trên: thông tin chữ còn ở độ phân giải token này không?)
Qwen vision chạy dưới ``no_grad`` (frozen, Enhancer đứng SAU Merger và đọc đặc trưng đã chụp nên không cần gradient vào Qwen);
phần Enhancer -> loss KHÔNG bọc no_grad. Mọi thứ FP32 nên không cần GradScaler.
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from . import checkpoint as ck
from .charset import decode
from .enhancer import Enhancer, PSU, RecognitionHead, greedy_ctc_decode, word_sequences
from .metrics import _levenshtein
from .qwen_wrap import VisualFeats, vision_features


@dataclass
class CachedItem:
    """Đặc trưng vision đã tính sẵn (holdout / Gate_3): không cần gọi lại Qwen."""
    sample: Any
    feats: VisualFeats
    post_clean: Optional[torch.Tensor] = None


# ----------------------------------------------------------------------------- dựng model/optimizer
def build_models(cfg, device, use_psu: Optional[bool] = None, use_probes: Optional[bool] = None) -> Dict[str, torch.nn.Module]:
    use_psu = cfg.psu.enabled if use_psu is None else use_psu
    use_probes = cfg.train.use_probes if use_probes is None else use_probes
    # Seed riêng cho từng module: khởi tạo của Enhancer/PSU không phụ thuộc kiến trúc head hay việc bật/tắt probe/PSU
    # (để Exp4 bật/tắt PSU và đổi head không làm đổi khởi tạo của các module còn lại).
    def _seeded(k, fn):
        torch.manual_seed(cfg.seed + k)
        return fn()

    m: Dict[str, torch.nn.Module] = {"enhancer": _seeded(0, lambda: Enhancer(cfg)),
                                     "head": _seeded(1, lambda: RecognitionHead(cfg))}
    if use_psu:
        m["psu"] = _seeded(2, lambda: PSU(cfg))
    if use_probes:
        m["head_raw"] = _seeded(3, lambda: RecognitionHead(cfg))
        if getattr(cfg.train, "use_clean_probe", True):
            m["head_clean"] = _seeded(4, lambda: RecognitionHead(cfg))
    return {k: v.to(device) for k, v in m.items()}


def _groups(models) -> Dict[str, List[torch.nn.Parameter]]:
    g = {"main": [p for k in ("enhancer", "head", "psu") if k in models for p in models[k].parameters()]}
    for k in ("head_raw", "head_clean"):
        if k in models:
            g[k] = list(models[k].parameters())
    return g


def lr_lambda(warmup: int, total: int, floor: float = 0.1, constant: bool = False) -> Callable[[int], float]:
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        if constant:          # Gate_3: lr cố định sau warmup (chẩn đoán trên Kaggle: cosine về 0.1 trong 300 step quá ngắn)
            return 1.0
        prog = min(1.0, (step - warmup) / max(total - warmup, 1))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog))
    return f


def build_optimizers(cfg, models, lr: float, total_steps: int, warmup: Optional[int] = None, constant: bool = False):
    g = _groups(models)
    w = cfg.train.warmup_steps if warmup is None else warmup
    opts = {k: torch.optim.AdamW(p, lr=lr, weight_decay=cfg.train.weight_decay) for k, p in g.items()}
    if "psu" in models:
        # PSU: nhóm tham số riêng với lr riêng (cfg.psu.lr, RCAN dùng 1e-4); cùng optimizer "main" nên grad clip và lịch lr
        # (LambdaLR nhân hệ số lên lr gốc của TỪNG nhóm) vẫn chung với Enhancer/head.
        psu_ids = {id(p) for p in models["psu"].parameters()}
        rest = [p for p in g["main"] if id(p) not in psu_ids]
        opts["main"] = torch.optim.AdamW([{"params": rest, "lr": lr},
                                          {"params": list(models["psu"].parameters()), "lr": cfg.psu.lr}],
                                         weight_decay=cfg.train.weight_decay)
    scheds = {k: torch.optim.lr_scheduler.LambdaLR(o, lr_lambda(w, total_steps, constant=constant)) for k, o in opts.items()}
    return opts, scheds


# ----------------------------------------------------------------------------- loss trên một crop
def extract_item(visual, sample, cfg, need_clean: bool) -> Tuple[VisualFeats, Optional[torch.Tensor]]:
    f = vision_features(visual, sample.pixel_values, sample.grid_thw, cfg.vit_tap_levels, True)
    pc = None
    if need_clean:
        pc = vision_features(visual, sample.pixel_values_clean, sample.grid_thw, want_levels=False).post
    return f, pc


def sample_losses(m, feats: VisualFeats, post_clean, sample, cfg, device) -> Dict[str, Any]:
    """Loss của một crop cho main / probe_raw / probe_clean. Đầu vào probe là token detach (không chia sẻ gradient)."""
    T = cfg.rec_head.seq_len
    hw = feats.merged_hw
    boxes, targets = [w.box for w in sample.words], [w.ids for w in sample.words]
    out: Dict[str, Any] = {}
    enh = m["enhancer"](feats.levels, feats.post, hw)
    out["rec"] = m["head"].loss(m["head"](word_sequences(enh, hw, boxes, T)), targets)
    out["main"] = cfg.loss_weights.rec * out["rec"]
    out["sr"] = None
    if "psu" in m and sample.target is not None:
        tgt = torch.from_numpy(np.array(sample.target)).to(device).permute(2, 0, 1).float() / 255.0
        out["sr"] = F.l1_loss(m["psu"](enh, hw), tgt)
        out["main"] = out["main"] + cfg.loss_weights.sr * out["sr"]
    if "head_raw" in m:
        out["raw"] = m["head_raw"].loss(m["head_raw"](word_sequences(feats.post, hw, boxes, T)), targets)
    if "head_clean" in m and post_clean is not None:
        out["clean"] = m["head_clean"].loss(m["head_clean"](word_sequences(post_clean, hw, boxes, T)), targets)
    out["enh"] = enh.detach()
    return out


def identity_ratio(enh: torch.Tensor, post: torch.Tensor) -> Tuple[float, float]:
    """(median theo token, toàn tensor) của ‖out − in‖/‖in‖. Median vì vài token có outlier ~1e5 làm lệch tỉ lệ toàn cục."""
    d = (enh - post).norm(dim=1)
    n = post.norm(dim=1).clamp_min(1e-6)
    return float((d / n).median()), float(d.norm() / post.norm().clamp_min(1e-6))


def _grad_norm(params, clip: Optional[float]) -> float:
    if clip:
        return float(torch.nn.utils.clip_grad_norm_(params, clip))
    return float(torch.norm(torch.stack([p.grad.norm() for p in params if p.grad is not None])))


def do_step(models, opts, scheds, groups_of_items: Sequence[Sequence[Any]], cfg, device, visual=None,
            eff: Optional[int] = None, timers: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Một bước optimizer: cộng gradient qua mọi crop (backward ngay sau mỗi crop để giải phóng đồ thị), rồi step.

    ``groups_of_items``: các micro-batch; mỗi item là ``CachedItem`` (đặc trưng đã có) hoặc ``CropSample`` (chạy Qwen ngay).
    """
    items = [it for g in groups_of_items for it in g]
    eff = eff or len(items)
    probes = "head_clean" in models          # chỉ probe_clean cần chạy vision cho crop clean
    for o in opts.values():
        o.zero_grad(set_to_none=True)
    agg: Dict[str, float] = defaultdict(float)
    sync = (lambda: torch.cuda.synchronize()) if torch.cuda.is_available() else (lambda: None)
    for it in items:
        t0 = time.perf_counter()
        if isinstance(it, CachedItem):
            feats, pc, sample = it.feats.to(device), (None if it.post_clean is None else it.post_clean.to(device)), it.sample
        else:
            sample = it
            feats, pc = extract_item(visual, sample, cfg, probes)
        sync()
        t1 = time.perf_counter()
        L = sample_losses(models, feats, pc, sample, cfg, device)
        if not torch.isfinite(L["main"]):
            agg["n_nonfinite"] += 1
            continue
        (L["main"] / eff).backward()
        for k in ("raw", "clean"):
            if k in L and torch.isfinite(L[k]):
                (L[k] / eff).backward()
        sync()
        t2 = time.perf_counter()
        if timers is not None:
            timers["vision"] = timers.get("vision", 0.0) + (t1 - t0)
            timers["model"] = timers.get("model", 0.0) + (t2 - t1)
        agg["rec"] += float(L["rec"].detach())
        agg["sr"] += 0.0 if L["sr"] is None else float(L["sr"].detach())
        agg["main"] += float(L["main"].detach())
        if "raw" in L:
            agg["raw"] += float(L["raw"].detach())
        if "clean" in L:
            agg["clean"] += float(L["clean"].detach())
        agg["words"] += len(sample.words)
        med, glob = identity_ratio(L["enh"], feats.post)
        agg["ident_med"] += med
        agg["ident_glob"] += glob
        agg["n"] += 1
    n = max(agg["n"], 1)
    clip = cfg.train.grad_clip
    gn = {k: _grad_norm(p, clip) for k, p in _groups(models).items()}
    for o in opts.values():
        o.step()
    for s in scheds.values():
        s.step()
    stats = {k: agg[k] / n for k in ("rec", "sr", "main", "raw", "clean", "ident_med", "ident_glob")}
    stats.update({"words_per_crop": agg["words"] / n, "n_crops": agg["n"], "n_nonfinite": agg["n_nonfinite"],
                  "grad_norm_main": gn["main"], "alpha": float(models["enhancer"].alpha.detach()),
                  "lr": opts["main"].param_groups[0]["lr"]})
    for k in ("head_raw", "head_clean"):
        if k in gn:
            stats[f"grad_norm_{k}"] = gn[k]
    return stats


# ----------------------------------------------------------------------------- đánh giá
def corpus_cer(preds: Sequence[str], gts: Sequence[str]) -> float:
    """Tổng khoảng cách chỉnh sửa / tổng độ dài nhãn (CER cấp corpus)."""
    tot = sum(len(g) for g in gts)
    return float(sum(_levenshtein(p, g) for p, g in zip(preds, gts)) / tot) if tot else 0.0


def word_acc(preds: Sequence[str], gts: Sequence[str], lower: bool = False) -> float:
    if not gts:
        return 0.0
    f = (lambda s: s.lower()) if lower else (lambda s: s)
    return float(np.mean([f(p) == f(g) for p, g in zip(preds, gts)]))


def cache_features(samples: Iterable[Any], visual, cfg, device, store_device="cpu", keep_pixels: bool = False,
                   need_clean: bool = True) -> List[CachedItem]:
    """Chạy Qwen một lần cho mỗi crop và giữ đặc trưng (FP32) ở ``store_device``. Xoá pixel_values để tiết kiệm RAM."""
    out = []
    for s in samples:
        f, pc = extract_item(visual, s, cfg, need_clean and s.pixel_values_clean is not None)
        if not keep_pixels:
            s.pixel_values = s.pixel_values_clean = None
        out.append(CachedItem(s, f.to(store_device), None if pc is None else pc.to(store_device)))
    return out


@torch.no_grad()
def predict_items(models, items: Sequence[CachedItem], cfg, device) -> List[Dict[str, Any]]:
    """Dự đoán greedy-CTC từng từ cho main / raw / clean. Mỗi bản ghi = một từ (đủ cho phân tích theo từ)."""
    for v in models.values():
        v.eval()
    T = cfg.rec_head.seq_len
    recs: List[Dict[str, Any]] = []
    for ci, it in enumerate(items):
        f = it.feats.to(device)
        s = it.sample
        hw = f.merged_hw
        boxes = [w.box for w in s.words]
        enh = models["enhancer"](f.levels, f.post, hw)
        pm = greedy_ctc_decode(models["head"](word_sequences(enh, hw, boxes, T)))
        pr = greedy_ctc_decode(models["head_raw"](word_sequences(f.post, hw, boxes, T))) if "head_raw" in models else None
        pc = None
        if "head_clean" in models and it.post_clean is not None:
            pc = greedy_ctc_decode(models["head_clean"](word_sequences(it.post_clean.to(device), hw, boxes, T)))
        for j, w in enumerate(s.words):
            # "text" = nhãn ĐÃ CHUẨN HOÁ (decode(ids)), đúng chuỗi mà CTC được train để đọc (vd 'Ingrèdients' -> 'Ingredients').
            # Bản trước so với nhãn gốc nên chấm sai các từ có dấu/ký tự tương đương. Nhãn gốc giữ ở "text_raw".
            recs.append({"crop": ci, "key": s.key, "text": decode(w.ids), "text_raw": w.text, "label_len": len(w.ids),
                         "rows": w.rows, "cols": w.cols,
                         "box": w.box, "pred_main": pm[j], "pred_raw": None if pr is None else pr[j],
                         "pred_clean": None if pc is None else pc[j]})
    for v in models.values():
        v.train()
    return recs


def summarize(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    gts = [r["text"] for r in recs]
    out: Dict[str, Any] = {"n_words": len(recs)}
    for k in ("main", "raw", "clean"):
        preds = [r[f"pred_{k}"] for r in recs]
        if any(p is None for p in preds) or not preds:
            continue
        top1 = max(Counter(preds).values()) / len(preds)
        out[k] = {"cer": corpus_cer(preds, gts), "cer_ci": corpus_cer([p.lower() for p in preds], [g.lower() for g in gts]),
                  "word_acc": word_acc(preds, gts), "word_acc_ci": word_acc(preds, gts, lower=True),
                  # sụp dự đoán: tỉ lệ của dự đoán phổ biến nhất (lần 2: '1' cho hầu hết từ) và số dự đoán khác nhau
                  "top1_share": float(top1), "n_unique_pred": len(set(preds))}
    return out


def stop_rule(cfg, ev: Dict[str, Any]) -> Optional[str]:
    """Quy tắc dừng đặt trước (lần 3). Trả lý do dừng hoặc None."""
    t = cfg.train
    if ev["step"] >= t.stop_rule_step and "raw" in ev and ev["raw"]["cer"] >= t.stop_rule_raw_cer:
        return (f"DỪNG theo quy tắc đặt trước: step {ev['step']} >= {t.stop_rule_step} và CER holdout của probe_raw "
                f"{ev['raw']['cer']:.3f} >= {t.stop_rule_raw_cer}: bộ đọc nhỏ không học đọc được chữ trên token Qwen.")
    return None


def evaluate(models, items, cfg, device) -> Dict[str, Any]:
    return summarize(predict_items(models, items, cfg, device))


# ----------------------------------------------------------------------------- checkpoint
def make_state(cfg, models, opts, scheds, step: int, best: Optional[float], history: Optional[dict] = None) -> Dict[str, Any]:
    names = {"enhancer": "enhancer", "head": "head", "psu": "psu", "head_raw": "head_raw", "head_clean": "head_clean"}
    return {"step": int(step), "best_holdout_metric": best if best is not None else float("inf"),
            "config_hash": ck.config_hash(cfg), "rng": ck.capture_rng(),
            "modules": {names[k]: v.state_dict() for k, v in models.items()},
            "optimizers": {k: o.state_dict() for k, o in opts.items()},
            "scheduler": {k: s.state_dict() for k, s in scheds.items()}, "scaler": None,
            "history": history or {}}


def load_state(state, models, opts, scheds) -> None:
    for k, v in models.items():
        if k not in state["modules"]:
            raise ck.CheckpointError(f"thiếu 'modules.{k}' trong checkpoint")
        v.load_state_dict(state["modules"][k])
    for k, o in opts.items():
        if k not in state["optimizers"]:
            raise ck.CheckpointError(f"thiếu 'optimizers.{k}' trong checkpoint")
        o.load_state_dict(state["optimizers"][k])
        scheds[k].load_state_dict(state["scheduler"][k])
    ck.restore_rng(state["rng"])


# ----------------------------------------------------------------------------- vòng huấn luyện đầy đủ
def append_jsonl(path: str, rec: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def train(cfg, visual, models, opts, scheds, batches: Iterable[Sequence[Any]], start_step: int, total_steps: int, device,
          ckpt_dir: Optional[str] = None, log_dir: Optional[str] = None, holdout: Optional[Sequence[CachedItem]] = None,
          best: Optional[float] = None, history: Optional[dict] = None, stop_after: Optional[int] = None,
          verbose: bool = True) -> Dict[str, Any]:
    """Huấn luyện từ ``start_step`` đến ``total_steps`` (hoặc ``stop_after`` step nữa). ``batches`` yield micro-batch
    (list CropSample), mỗi step dùng ``grad_accum`` micro-batch. Lưu ``last.pt`` mỗi ``ckpt_every_steps``; đánh giá holdout
    mỗi ``eval_every_steps`` và lưu ``best.pt`` theo CER của main trên holdout (không phải TextVQA val)."""
    t = cfg.train
    assert t.batch_size * t.grad_accum == t.effective_bs, "batch_size * grad_accum phải bằng effective_bs"
    history = history or {"train": [], "eval": []}
    it = iter(batches)
    end = total_steps if stop_after is None else min(total_steps, start_step + stop_after)
    timers: Dict[str, float] = {}
    t_start, step = time.time(), start_step
    for step in range(start_step, end):
        s0 = time.time()
        micro = [next(it) for _ in range(t.grad_accum)]
        t_data = time.time() - s0                      # thời gian chờ dữ liệu (DataLoader)
        st = do_step(models, opts, scheds, micro, cfg, device, visual, t.effective_bs, timers)
        st.update({"step": step + 1, "sec_per_step": time.time() - s0, "data_wait_s": t_data})
        history["train"].append(st)
        if log_dir and ((step + 1) % t.log_every_steps == 0 or step + 1 == end):
            append_jsonl(os.path.join(log_dir, "train_log.jsonl"), st)
        if verbose and (step + 1) % t.log_every_steps == 0:
            print(f"step {step + 1}/{total_steps} rec {st['rec']:.3f} sr {st['sr']:.4f} raw {st.get('raw', float('nan')):.3f} "
                  f"clean {st.get('clean', float('nan')):.3f} gnorm {st['grad_norm_main']:.2f} α {st['alpha']:.3f} "
                  f"ident {st['ident_med']:.3f} {st['sec_per_step']:.1f}s/step")
        last = step + 1 == end
        if holdout and ((step + 1) % t.eval_every_steps == 0 or last):
            ev = evaluate(models, holdout, cfg, device)
            ev["step"] = step + 1
            history["eval"].append(ev)
            if log_dir:
                append_jsonl(os.path.join(log_dir, "eval_log.jsonl"), ev)
            if verbose:
                print("  holdout:", {k: {m: round(x, 4) for m, x in v.items()} for k, v in ev.items() if isinstance(v, dict)})
                for k, v in ev.items():
                    if isinstance(v, dict) and v.get("top1_share", 0) > cfg.train.collapse_top1_share:
                        print(f"  !!! SỤP DỰ ĐOÁN ({k}): dự đoán phổ biến nhất chiếm {v['top1_share']:.0%} holdout "
                              f"({v['n_unique_pred']} dự đoán khác nhau)")
            reason = stop_rule(cfg, ev)
            if ck.select_best(ev["main"]["cer"], best):
                best = ev["main"]["cer"]
                if ckpt_dir:
                    ck.save_ckpt(make_state(cfg, models, opts, scheds, step + 1, best, history), os.path.join(ckpt_dir, ck.BEST))
            if reason:
                history["stopped"] = {"step": step + 1, "reason": reason}
                if verbose:
                    print("  " + reason)
                if ckpt_dir:
                    ck.save_ckpt(make_state(cfg, models, opts, scheds, step + 1, best, history), os.path.join(ckpt_dir, ck.LAST))
                break
        if ckpt_dir and ((step + 1) % t.ckpt_every_steps == 0 or last):
            ck.save_ckpt(make_state(cfg, models, opts, scheds, step + 1, best, history), os.path.join(ckpt_dir, ck.LAST))
    return {"step": step + 1 if end > start_step else start_step, "best": best, "history": history, "timers": timers,
            "wall_s": time.time() - t_start, "stopped": history.get("stopped")}
