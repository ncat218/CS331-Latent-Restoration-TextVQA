"""Notebook 02b: Enhancer được huấn luyện với Qwen LLM frozen làm bộ đọc (LLM-in-the-loop).

Luồng một crop: ảnh ROI mờ -> processor -> ``model(**inputs)`` THẬT, trong đó ``EnhancedROIHook`` (qwen_wrap) thay token ROI
sau Merger bằng token đã qua Enhancer. Loss = cross-entropy token trên transcript đích (chỉ token target) + λ·L1 (PSU).
Qwen frozen hoàn toàn; gradient đi NGƯỢC qua LM FP16 frozen vào Enhancer nên dùng GradScaler.

Module không import transformers (processor/model được truyền vào) để test bằng đồ giả trên CPU.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import math
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import checkpoint as ck
from . import gates
from .charset import normalize
from .enhancer import PSU, Enhancer, word_cell_span
from .metrics import _levenshtein
from .qwen_wrap import EnhancedROIHook, get_visual
from .train import append_jsonl, identity_ratio, lr_lambda
from .train_data import CropRender

LEVELS = (7, 15, 23, 31)
GATE_NAMES = ("gate1b_llm", "gate0b", "gate2b", "gate3b")
_HASH_SKIP = {"time_budget_h", "max_steps", "eval_every", "ckpt_every", "log_every", "num_workers", "bootstrap_n",
              "throughput_steps", "gate3b_cer_margin", "gate3b_n", "gate3b_max_steps", "gate3b_check_every", "gate3b_loss_drop",
              "grad_checkpointing", "primary_metric"}


# ----------------------------------------------------------------------------- config hash + gate state
def llm_config_hash(cfg) -> str:
    """Hash của config_hash cũ (Enhancer/PSU/data/seed/λ) + các tham số llm_reader làm đổi kết quả (không gồm độ dài chạy)."""
    d = {k: v for k, v in cfg.to_dict()["llm_reader"].items() if k not in _HASH_SKIP}
    return hashlib.sha256((ck.config_hash(cfg) + json.dumps(d, sort_keys=True)).encode()).hexdigest()[:16]


def write_llm_gate(cfg, name: str, passed: bool, **extra: Any) -> Dict[str, Any]:
    """Ghi ``<name>_passed`` kèm hash; gate cũ của cấu hình khác bị xoá."""
    h, old = llm_config_hash(cfg), gates.read_gate_state(cfg)
    if old.get("gate_llm_hash") not in (None, h):
        gates.write_gate_state(cfg, **{f"{n}_{s}": None for n in GATE_NAMES for s in ("passed", "report")})
    return gates.write_gate_state(cfg, **{f"{name}_passed": bool(passed), f"{name}_report": extra}, gate_llm_hash=h)


def require_llm_gates(cfg) -> Dict[str, Any]:
    """Từ chối huấn luyện nếu Gate_0b/1b/2b/3b chưa đạt (hoặc ghi bởi cấu hình khác). Gate_1 (notebook 00): sai -> từ chối; thiếu -> cảnh báo."""
    st = gates.read_gate_state(cfg)
    missing = [f"{n}_passed" for n in GATE_NAMES if st.get(f"{n}_passed") is not True]
    if st.get("gate1_passed") is False:
        missing.insert(0, "gate1_passed")
    if missing:
        raise gates.GateError("Từ chối huấn luyện: gate chưa đạt/chưa chạy: " + ", ".join(missing))
    if st.get("gate_llm_hash") != llm_config_hash(cfg):
        raise gates.GateError(f"Từ chối huấn luyện: gate_state ghi bởi cấu hình khác (hash {st.get('gate_llm_hash')} != {llm_config_hash(cfg)}).")
    if st.get("gate1_passed") is None:
        print("!!! Cảnh báo: không có gate1_passed (notebook 00) trong gate_state; tiếp tục vì Gate_1b/0b/2b/3b đã đạt.")
    return st


# ----------------------------------------------------------------------------- mẫu huấn luyện
@dataclass
class LLMSample:
    key: str
    image_id: str
    crop_box: Tuple[int, int, int, int]
    words: List[Any]                      # WordLabel theo thứ tự đọc (cùng bộ lọc với notebook 02)
    skipped: Dict[str, int]
    area_px: int
    merged_hw: Tuple[int, int]
    blur_crop: Image.Image                # đầu vào duy nhất của reader (Config-C-giống)
    clean_crop: Optional[Image.Image] = None
    psu_target: Optional[np.ndarray] = None   # uint8 (8h, 8w, 3)
    target_text: str = ""
    n_target_tokens: int = 0
    truncated: bool = False
    n_words_kept: int = 0


def make_llm_sample(r: CropRender, cfg, with_clean: bool = False, with_target: bool = True) -> LLMSample:
    tgt = None
    if with_target:
        sc, (mh, mw) = cfg.psu.scale, r.merged_hw
        tgt = np.asarray(r.clean_crop.resize((sc * mw, sc * mh), Image.BICUBIC), dtype=np.uint8)
    return LLMSample(r.key, r.image_id, r.crop_box, r.words, r.skipped, r.area_px, r.merged_hw, r.blur_crop,
                     r.clean_crop if with_clean else None, tgt)


class LLMCropDataset:
    """Bọc ``TrainCropDataset`` (cùng lấy mẫu theo ảnh, cùng crop/blur/lọc từ như notebook 02) -> ``LLMSample``."""

    def __init__(self, base, cfg, with_clean: bool = False, with_target: bool = True):
        self.base, self.cfg, self.with_clean, self.with_target = base, cfg, with_clean, with_target

    def __len__(self):
        return len(self.base)

    def __getitem__(self, n: int) -> LLMSample:
        return make_llm_sample(self.base.render(int(n)), self.cfg, self.with_clean, self.with_target)


# ----------------------------------------------------------------------------- transcript đích
def make_counter(processor) -> Callable[[str], int]:
    tok = getattr(processor, "tokenizer", processor)
    return lambda text: len(tok(text, add_special_tokens=False)["input_ids"])


def make_target(texts: Sequence[str], count: Callable[[str], int], max_tokens: int) -> Tuple[str, int, bool, int]:
    """Nối các từ (đã ở thứ tự đọc) bằng dấu cách; nếu quá ``max_tokens`` token Qwen thì cắt ở RANH GIỚI TỪ
    (luôn giữ ít nhất 1 từ). Trả (text, số token, bị cắt?, số từ giữ lại)."""
    texts = [t for t in texts if t]
    full = " ".join(texts)
    n = count(full) if full else 0
    if n <= max_tokens:
        return full, n, False, len(texts)
    keep, best = 1, texts[0]
    for k in range(2, len(texts) + 1):
        cand = " ".join(texts[:k])
        if count(cand) > max_tokens:
            break
        keep, best = k, cand
    return best, count(best), True, keep


def attach_target(s: LLMSample, count: Callable[[str], int], cfg) -> LLMSample:
    if not s.target_text:
        s.target_text, s.n_target_tokens, s.truncated, s.n_words_kept = make_target(
            [w.text for w in s.words], count, cfg.llm_reader.max_target_tokens)
    return s


# ----------------------------------------------------------------------------- đầu vào model
def _im_end_id(processor) -> int:
    return int(getattr(processor, "tokenizer", processor).convert_tokens_to_ids("<|im_end|>"))


def build_inputs(processor, images, instruction: str, target_text: Optional[str] = None, device=None):
    """Chat một lượt: [ảnh..., chữ]. Trả (inputs, n_prompt). Có ``target_text``: nối token đích + <|im_end|> vào cuối
    (``mm_token_type_ids`` = 0 cho phần nối). Token đích được tokenize RIÊNG (không phụ thuộc ranh giới BPE với prompt)."""
    images = [images] if isinstance(images, Image.Image) else list(images)
    content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": instruction}]
    text = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    enc = processor(text=[text], images=images, return_tensors="pt")
    inp = {k: v for k, v in enc.items()}
    if "mm_token_type_ids" not in inp:      # thiếu -> transformers 5.x tính position_ids 1D (sai M-RoPE) mà KHÔNG báo lỗi
        raise RuntimeError("processor không trả mm_token_type_ids: M-RoPE 3D sẽ sai. Dùng transformers >= 5 hoặc return_mm_token_type_ids=True.")
    ids = inp["input_ids"]
    inp.setdefault("attention_mask", torch.ones_like(ids))
    n_prompt = int(ids.shape[1])
    if target_text is not None:
        tids = list(getattr(processor, "tokenizer", processor)(target_text, add_special_tokens=False)["input_ids"]) + [_im_end_id(processor)]
        t = torch.tensor([tids], dtype=ids.dtype)
        inp["input_ids"] = torch.cat([ids, t], 1)
        inp["attention_mask"] = torch.cat([inp["attention_mask"], torch.ones_like(t)], 1)
        if "mm_token_type_ids" in inp:
            inp["mm_token_type_ids"] = torch.cat([inp["mm_token_type_ids"], torch.zeros_like(t, dtype=inp["mm_token_type_ids"].dtype)], 1)
    if device is not None:
        inp = {k: v.to(device) for k, v in inp.items()}
    return inp, n_prompt


def target_rows(inp, n_prompt: int):
    """(rows, target_ids): logits tại rows dự đoán token target (vị trí n_prompt..L-1)."""
    L = inp["input_ids"].shape[1]
    return torch.arange(n_prompt - 1, L - 1, device=inp["input_ids"].device), inp["input_ids"][0, n_prompt:]


def lm_forward(model, inp, rows=None):
    """``model(**inp)`` nguyên bản; trả logits ``(len(rows), V)`` (hoặc ``(L, V)`` nếu rows=None). Dùng ``logits_to_keep`` nếu model hỗ trợ
    (không tính logits cho cả chuỗi ảnh)."""
    kw: Dict[str, Any] = {"use_cache": False}
    keep = rows is not None and "logits_to_keep" in inspect.signature(model.forward).parameters
    if keep:
        kw["logits_to_keep"] = rows
    lg = model(**inp, **kw).logits[0]
    return lg if (rows is None or keep) else lg[rows]


def forward_with_enhanced_roi(model, enhance_fn, inp, rows=None, roi_index: int = 0, levels: Sequence[int] = LEVELS,
                              keep_debug: bool = False):
    """HÀM DÙNG CHUNG (notebook 02b train/eval, notebook 03 Config D): forward thật với token ROI đã qua Enhancer.
    Trả (logits_rows, hook); ``hook.last`` = {"enh", "post", "hw"}. Không bọc no_grad: gọi trong ``torch.no_grad()`` khi chỉ đánh giá."""
    with EnhancedROIHook(get_visual(model), enhance_fn, roi_index, levels, keep_debug) as h:
        lg = lm_forward(model, inp, rows)
    return lg, h


# ----------------------------------------------------------------------------- loss
def micro_loss(model, processor, enhancer, psu, s: LLMSample, cfg, device) -> Dict[str, Any]:
    """CE token (FP32, chỉ token target) + λ·L1(PSU). Có đồ thị tới Enhancer/PSU."""
    inp, n_prompt = build_inputs(processor, s.blur_crop, cfg.llm_reader.instruction, s.target_text, device)
    rows, tgt = target_rows(inp, n_prompt)
    with lm_train_mode(model, cfg.llm_reader.grad_checkpointing):
        lg, h = forward_with_enhanced_roi(model, enhancer, inp, rows)
    if tuple(h.last["hw"]) != tuple(s.merged_hw):
        raise RuntimeError(f"{s.key}: lưới token processor {h.last['hw']} != lưới crop {s.merged_hw} (processor đổi kích thước crop)")
    ce = F.cross_entropy(lg.float(), tgt)
    out: Dict[str, Any] = {"ce": ce, "sr": None, "total": ce, "n_tgt": int(tgt.numel())}
    if psu is not None and s.psu_target is not None:
        img = psu(h.last["enh"], h.last["hw"])
        t = torch.from_numpy(np.array(s.psu_target)).to(device).permute(2, 0, 1).float() / 255.0
        out["sr"] = F.l1_loss(img, t)
        out["total"] = ce + cfg.loss_weights.sr * out["sr"]
    out["ident"] = identity_ratio(h.last["enh"].detach(), h.last["post"])[0]
    return out


def build_trainables(cfg, device):
    """Enhancer (+ PSU) với seed riêng như notebook 02 (khởi tạo không phụ thuộc phần khác)."""
    torch.manual_seed(cfg.seed)
    enh = Enhancer(cfg).to(device)
    psu = None
    if cfg.psu.enabled:
        torch.manual_seed(cfg.seed + 2)
        psu = PSU(cfg).to(device)
    return enh, psu


def build_optimizer(cfg, enhancer, psu, total_steps: int, warmup: Optional[int] = None, constant: bool = False):
    r = cfg.llm_reader
    groups = [{"params": list(enhancer.parameters()), "lr": r.lr}]
    if psu is not None:
        groups.append({"params": list(psu.parameters()), "lr": cfg.psu.lr})
    opt = torch.optim.AdamW(groups, lr=r.lr, weight_decay=r.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(r.warmup_steps if warmup is None else warmup, total_steps, constant=constant))
    return opt, sched


def make_scaler(cfg, device):
    dev = "cuda" if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu"
    return torch.amp.GradScaler(dev, init_scale=cfg.llm_reader.scaler_init)


def _lm_module(model):
    return getattr(getattr(model, "model", model), "language_model", model)


def set_lm_checkpointing(model, on: bool) -> None:
    """Bật gradient checkpointing (chỉ có tác dụng khi LM ở train mode, xem ``lm_train_mode``). Không có dropout nên kết quả không đổi."""
    if on:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


@contextlib.contextmanager
def lm_train_mode(model, on: bool):
    """Chỉ khi checkpointing bật: LM ở train mode trong forward/backward có gradient (HF chỉ checkpoint khi ``training``);
    ra khỏi khối là về eval để ``generate`` vẫn dùng KV cache."""
    if not on:
        yield
        return
    lm = _lm_module(model)
    was = lm.training
    lm.train()
    try:
        yield
    finally:
        lm.train(was)


def train_step(model, processor, enhancer, psu, opt, sched, scaler, samples: Sequence[LLMSample], cfg, device, count) -> Dict[str, float]:
    """Một bước optimizer = len(samples) micro-batch (1 crop mỗi lần), cộng gradient, unscale, clip, step (bỏ nếu inf/nan)."""
    enhancer.train()
    if psu is not None:
        psu.train()
    opt.zero_grad(set_to_none=True)
    agg: Dict[str, float] = defaultdict(float)
    n = len(samples)
    for s in samples:
        attach_target(s, count, cfg)
        L = micro_loss(model, processor, enhancer, psu, s, cfg, device)
        if not torch.isfinite(L["total"]):
            agg["n_nonfinite_loss"] += 1
            continue
        scaler.scale(L["total"] / n).backward()
        agg["ce"] += float(L["ce"].detach())
        agg["sr"] += 0.0 if L["sr"] is None else float(L["sr"].detach())
        agg["total"] += float(L["total"].detach())
        agg["ident_med"] += L["ident"]
        agg["n_tgt"] += L["n_tgt"]
        agg["n"] += 1
        del L
    if agg["n"] == 0:      # mọi micro-batch có loss không hữu hạn: không có gradient để unscale
        return {"ce": float("nan"), "sr": float("nan"), "total": float("nan"), "ident_med": float("nan"), "n_tgt_tokens": 0.0,
                "grad_norm": float("nan"), "skipped": 1, "n_nonfinite_loss": int(agg["n_nonfinite_loss"]),
                "loss_scale": float(scaler.get_scale()), "alpha": float(enhancer.alpha.detach()), "lr": opt.param_groups[0]["lr"], "n_crops": 0}
    scaler.unscale_(opt)
    params = [p for g in opt.param_groups for p in g["params"]]
    gn = float(torch.nn.utils.clip_grad_norm_(params, cfg.llm_reader.grad_clip))
    skipped = not math.isfinite(gn)
    scale_before = float(scaler.get_scale())
    scaler.step(opt)
    scaler.update()
    sched.step()
    k = max(agg["n"], 1)
    return {"ce": agg["ce"] / k, "sr": agg["sr"] / k, "total": agg["total"] / k, "ident_med": agg["ident_med"] / k,
            "n_tgt_tokens": agg["n_tgt"] / k, "grad_norm": gn if not skipped else float("nan"), "skipped": int(skipped),
            "n_nonfinite_loss": int(agg["n_nonfinite_loss"]), "loss_scale": scale_before, "alpha": float(enhancer.alpha.detach()),
            "lr": opt.param_groups[0]["lr"], "n_crops": int(agg["n"])}


# ----------------------------------------------------------------------------- sinh + metric
@torch.no_grad()
def generate_text(model, processor, image, cfg, enhancer=None, device=None) -> str:
    """Greedy (num_beams=1). ``enhancer`` không None: token ROI qua Enhancer (cùng hook với lúc train)."""
    r = cfg.llm_reader
    inp, _ = build_inputs(processor, image, r.instruction, None, device or model.device)
    kw = dict(max_new_tokens=r.max_target_tokens + r.gen_margin, do_sample=False, num_beams=1)
    ctx = EnhancedROIHook(get_visual(model), enhancer, 0, LEVELS) if enhancer is not None else contextlib.nullcontext()
    with ctx:
        out = model.generate(**inp, **kw)
    out = getattr(out, "sequences", out)
    return processor.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


@torch.no_grad()
def teacher_forced_ce(model, processor, samples: Sequence[LLMSample], cfg, device, count, enhancer=None) -> float:
    """CE token trung bình (có trọng số theo số token) trên transcript đích; ``enhancer=None`` = Qwen đọc crop mờ thô."""
    tot, n = 0.0, 0
    for s in samples:
        attach_target(s, count, cfg)
        inp, n_prompt = build_inputs(processor, s.blur_crop, cfg.llm_reader.instruction, s.target_text, device)
        rows, tgt = target_rows(inp, n_prompt)
        lg = lm_forward(model, inp, rows) if enhancer is None else forward_with_enhanced_roi(model, enhancer, inp, rows)[0]
        tot += float(F.cross_entropy(lg.float(), tgt, reduction="sum"))
        n += int(tgt.numel())
    return tot / max(n, 1)


def norm_text(s: str) -> str:
    """Cùng chuẩn hoá charset (bỏ dấu, ngoặc kép cong -> thẳng) rồi gộp khoảng trắng."""
    return " ".join(normalize(s or "").split())


def score_transcripts(preds: Sequence[str], refs: Sequence[str]) -> Dict[str, Any]:
    """CER cấp corpus (tổng edit distance / tổng độ dài nhãn) và word accuracy (từ đích khớp từ sinh ra theo multiset; corpus-level),
    cả phân biệt và không phân biệt hoa/thường. Kèm mảng theo crop cho bootstrap."""
    out: Dict[str, Any] = {"n": len(refs)}
    for tag, f in (("", lambda x: x), ("_ci", str.lower)):
        P, R = [f(norm_text(p)) for p in preds], [f(norm_text(r)) for r in refs]
        ed = [_levenshtein(p, r) for p, r in zip(P, R)]
        ln = [len(r) for r in R]
        hits = sum(sum((Counter(p.split()) & Counter(r.split())).values()) for p, r in zip(P, R))
        nw = sum(len(r.split()) for r in R)
        out["cer" + tag] = float(sum(ed) / max(sum(ln), 1))
        out["word_acc" + tag] = float(hits / max(nw, 1))
        out["ed" + tag], out["len" + tag] = ed, ln
    return add_crop_metrics(out)


def crop_cer_values(ed: Sequence[float], ln: Sequence[float]) -> List[float]:
    """CER từng crop bị chặn trên 1: min(ed / len_đích, 1). Một crop sinh cả đoạn văn chỉ tính tối đa 1 lỗi/ký tự."""
    return [min(float(e) / max(float(l), 1.0), 1.0) for e, l in zip(ed, ln)]


def add_crop_metrics(sc: Dict[str, Any]) -> Dict[str, Any]:
    """METRIC CHÍNH ``cer_crop`` = trung bình theo crop của min(ed/len, 1). Tính lại được từ ``ed``/``len`` đã lưu (không cần sinh lại).
    Thêm vào ``sc`` (tại chỗ): ``crop_cer`` (list), ``cer_crop``, ``n_over1`` (số crop có ed/len > 1), và bản ``_ci`` (không hoa/thường)."""
    for tag in ("", "_ci"):
        if "ed" + tag not in sc:
            continue
        v = crop_cer_values(sc["ed" + tag], sc["len" + tag])
        sc["crop_cer" + tag] = v
        sc["cer_crop" + tag] = float(np.mean(v)) if v else 0.0
        sc["n_over1" + tag] = int(sum(float(e) > max(float(l), 1.0) for e, l in zip(sc["ed" + tag], sc["len" + tag])))
    return sc


def _crop_vals(sc: Dict[str, Any]) -> np.ndarray:
    return np.asarray(sc["crop_cer"] if "crop_cer" in sc else crop_cer_values(sc["ed"], sc["len"]), dtype=np.float64)


def bootstrap_diff(ed_a, ed_b, lens, n: int = 2000, seed: int = 0, chunk: int = 200) -> Dict[str, float]:
    """CER(a) − CER(b) cấp corpus, CI 95% bootstrap ghép cặp theo CROP."""
    a, b, ln = (np.asarray(x, dtype=np.float64) for x in (ed_a, ed_b, lens))
    N = len(a)
    rng = np.random.default_rng(seed)
    d = np.empty(n)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        idx = rng.integers(0, N, size=(e - s, N))
        d[s:e] = (a[idx].sum(1) - b[idx].sum(1)) / np.maximum(ln[idx].sum(1), 1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": float((a.sum() - b.sum()) / max(ln.sum(), 1)), "lo": float(lo), "hi": float(hi), "n_crops": int(N), "n_boot": n}


def bootstrap_crop_diff(vals_a, vals_b, n: int = 2000, seed: int = 0, chunk: int = 200) -> Dict[str, float]:
    """Metric chính: mean(a) − mean(b) của CER-theo-crop đã chặn ở 1, CI 95% bootstrap ghép cặp (cùng crop được chọn lại cho cả hai)."""
    d = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    N = len(d)
    rng = np.random.default_rng(seed)
    m = np.empty(n)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        m[s:e] = d[rng.integers(0, N, size=(e - s, N))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "n_crops": int(N), "n_boot": n}


# ----------------------------------------------------------------------------- quy tắc đặt trước
def restore_gap_decision(sc_raw, sc_clean, min_gap: float, n: int = 2000, seed: int = 0) -> Dict[str, Any]:
    """Gate_0b trên metric CHÍNH ``cer_crop``: cer_crop(raw) − cer_crop(clean) >= min_gap và CI 95% (bootstrap ghép cặp theo crop) > 0.
    Kết quả giữ thêm khoảng cách CER cấp corpus (metric phụ, metric đặt trước ban đầu) với tiền tố ``corpus_``."""
    b = bootstrap_crop_diff(_crop_vals(sc_raw), _crop_vals(sc_clean), n, seed)
    c = bootstrap_diff(sc_raw["ed"], sc_clean["ed"], sc_raw["len"], n, seed)
    passed = b["diff"] >= min_gap and b["lo"] > 0
    return {"passed": bool(passed), "metric": "cer_crop", "gap": b["diff"], "lo": b["lo"], "hi": b["hi"], "min_gap": min_gap,
            "cer_raw": float(_crop_vals(sc_raw).mean()), "cer_clean": float(_crop_vals(sc_clean).mean()),
            "n_over1_raw": int(sum(e > max(l, 1) for e, l in zip(sc_raw["ed"], sc_raw["len"]))),
            "n_over1_clean": int(sum(e > max(l, 1) for e, l in zip(sc_clean["ed"], sc_clean["len"]))),
            "corpus_passed": bool(c["diff"] >= min_gap and c["lo"] > 0), "corpus_gap": c["diff"], "corpus_lo": c["lo"], "corpus_hi": c["hi"],
            "corpus_cer_raw": float(sum(sc_raw["ed"]) / max(sum(sc_raw["len"]), 1)),
            "corpus_cer_clean": float(sum(sc_clean["ed"]) / max(sum(sc_clean["len"]), 1))}


def gate0b_message(g: Dict[str, Any]) -> str:
    """Thông điệp Gate_0b theo số đo thật. "Gần như đọc crop clean" CHỈ khi ước lượng điểm của khoảng cách < ngưỡng."""
    head = (f"cer_crop(raw) − cer_crop(clean) = {g['gap']:+.4f}  CI95 [{g['lo']:+.4f}, {g['hi']:+.4f}]  (ngưỡng ≥ {g['min_gap']} và CI > 0)"
            f" | phụ, CER corpus: {g['corpus_gap']:+.4f}  CI95 [{g['corpus_lo']:+.4f}, {g['corpus_hi']:+.4f}]")
    if g["passed"]:
        return "Gate_0b PASS: " + head
    if g["gap"] < g["min_gap"]:
        why = (f"khoảng cách ước lượng {g['gap']:+.4f} nhỏ hơn ngưỡng {g['min_gap']}: "
               "Qwen đọc crop mờ gần như đọc crop clean, không có gì để Enhancer khôi phục.")
    else:
        why = (f"khoảng cách ước lượng {g['gap']:+.4f} >= ngưỡng {g['min_gap']} nhưng CI95 [{g['lo']:+.4f}, {g['hi']:+.4f}] chứa 0: "
               "khoảng cách không chắc chắn lớn hơn 0.")
    return "Gate_0b FAIL: " + head + " -> khoảng cách không chắc chắn >= ngưỡng; " + why


def llm_stop_rule(cfg, step: int, cer_main: float, cer_raw: float, checked: bool) -> Tuple[Optional[str], bool]:
    """Ở lần đánh giá holdout ĐẦU TIÊN từ ``stop_rule_step``: dừng nếu cer_crop(main) > cer_crop(raw) − min_gain (truyền cer_crop vào). Trả (lý do|None, đã kiểm tra)."""
    r = cfg.llm_reader
    if checked or step < r.stop_rule_step:
        return None, checked
    if cer_main > cer_raw - r.stop_rule_min_gain:
        return (f"DỪNG theo quy tắc đặt trước: step {step} >= {r.stop_rule_step} và cer_crop(main) {cer_main:.4f} > cer_crop(raw) {cer_raw:.4f} "
                f"− {r.stop_rule_min_gain}: Enhancer chưa giúp Qwen đọc chữ mờ tốt hơn mức tối thiểu."), True
    return None, True


def interpret(cer_raw: float, cer_main: float, cer_clean: float, ci: Tuple[float, float]) -> str:
    """Áp bảng diễn giải viết TRƯỚC khi có kết quả. Truyền cer_crop (metric chính). ``ci`` = CI 95% của cer_crop(main) − cer_crop(raw)."""
    lo, hi = ci
    frac = (cer_raw - cer_main) / (cer_raw - cer_clean) if cer_raw > cer_clean else float("nan")
    if lo > 0:
        return "main TỆ HƠN raw (CI > 0): Enhancer làm hại việc đọc của Qwen."
    if hi >= 0 or not (frac >= 0.1):
        return "main ≈ raw (CI chứa 0 hoặc khôi phục < 10% khoảng raw→clean): Enhancer KHÔNG giúp Qwen đọc."
    if frac < 0.8:
        return f"main nằm giữa raw và clean (khôi phục ≈ {frac:.0%} khoảng raw→clean): khôi phục MỘT PHẦN; cần notebook 03 xác nhận trên TextVQA."
    return f"main gần clean (khôi phục ≈ {frac:.0%}): khôi phục MẠNH trên đọc chữ; cần notebook 03 xác nhận trên TextVQA."


# ----------------------------------------------------------------------------- đánh giá holdout
def eval_reader(model, processor, samples: Sequence[LLMSample], cfg, device, count, mode: str, enhancer=None,
                verbose: bool = False) -> Dict[str, Any]:
    """``mode``: raw (crop mờ, không Enhancer) | clean (crop clean) | main (crop mờ + Enhancer). Trả điểm + dự đoán + CE teacher-forced."""
    assert mode in ("raw", "clean", "main")
    if enhancer is not None:
        enhancer.eval()
    preds = []
    for i, s in enumerate(samples):
        attach_target(s, count, cfg)
        img = s.clean_crop if mode == "clean" else s.blur_crop
        preds.append(generate_text(model, processor, img, cfg, enhancer if mode == "main" else None, device))
        if verbose and (i + 1) % 25 == 0:
            print(f"    {mode}: {i + 1}/{len(samples)}")
    sc = score_transcripts(preds, [s.target_text for s in samples])
    sc["preds"] = preds
    if mode == "clean":      # CE trên crop clean: đổi ảnh đầu vào
        tmp = [LLMSample(**{**s.__dict__, "blur_crop": s.clean_crop}) for s in samples]
        sc["tf_loss"] = teacher_forced_ce(model, processor, tmp, cfg, device, count)
    else:
        sc["tf_loss"] = teacher_forced_ce(model, processor, samples, cfg, device, count, enhancer if mode == "main" else None)
    return sc


def crop_attrs(samples: Sequence[LLMSample]) -> List[Dict[str, Any]]:
    return [{"key": s.key, "n_words": s.n_words_kept or len(s.words), "median_rows": float(np.median([w.rows for w in s.words])),
             "max_rows": int(max(w.rows for w in s.words)), "truncated": bool(s.truncated), "n_tokens": s.n_target_tokens} for s in samples]


def outlier_rows(samples: Sequence[LLMSample], raw: Dict[str, Any], clean: Dict[str, Any], top: int = 8) -> List[Dict[str, Any]]:
    """``top`` crop có ed(raw)+ed(clean) lớn nhất: những crop chi phối CER cấp corpus."""
    order = sorted(range(len(samples)), key=lambda i: -(raw["ed"][i] + clean["ed"][i]))[:top]
    return [{"idx": i, "key": samples[i].key, "target": samples[i].target_text, "raw": raw["preds"][i], "clean": clean["preds"][i],
             "len": raw["len"][i], "ed_raw": raw["ed"][i], "ed_clean": clean["ed"][i],
             "img_blur": samples[i].blur_crop, "img_clean": samples[i].clean_crop} for i in order]


def share_of_edits(raw: Dict[str, Any], clean: Dict[str, Any], top: int = 8) -> Dict[str, float]:
    """Tỉ lệ tổng edit distance của raw+clean do ``top`` crop lớn nhất (theo ed raw+clean) đóng góp."""
    tot = np.asarray(raw["ed"], dtype=float) + np.asarray(clean["ed"], dtype=float)
    return {"top": top, "share": float(np.sort(tot)[::-1][:top].sum() / max(tot.sum(), 1.0))}


def breakdown(attrs, scores: Dict[str, Dict[str, Any]], value: Callable[[Dict[str, Any]], float], edges: Sequence[float],
              metric: str = "corpus") -> List[Dict[str, Any]]:
    """CER mỗi hệ thống theo nhóm (``metric``: "corpus" = tổng ed / tổng len; "cer_crop" = trung bình min(ed/len, 1) theo crop) của ``value(attrs)`` (nửa mở [lo, hi); nhóm cuối mở)."""
    v = np.asarray([value(a) for a in attrs], dtype=float)
    rows = []
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else np.inf
        m = (v >= lo) & (v < hi)
        if m.any():
            r = {"bin": f"{lo:g}-{hi:g}" if np.isfinite(hi) else f"{lo:g}+", "n_crops": int(m.sum())}
            for k, sc in scores.items():
                ed, ln = np.asarray(sc["ed"]), np.asarray(sc["len"])
                r[k] = float(np.minimum(ed[m] / np.maximum(ln[m], 1), 1.0).mean()) if metric == "cer_crop" else float(ed[m].sum() / max(ln[m].sum(), 1))
            rows.append(r)
    return rows


@torch.no_grad()
def feature_diag(visual, enhancer, samples: Sequence[LLMSample], preprocess, cfg, device, max_n: int = 100) -> Dict[str, np.ndarray]:
    """Trên ô token thuộc từ: cosine và relative-L2 của token mờ thô / token mờ+Enhancer so với token crop clean."""
    enhancer.eval()
    out = {k: [] for k in ("cos_raw", "rel_raw", "cos_enh", "rel_enh")}
    p = next(visual.parameters())
    for s in samples[:max_n]:
        if s.clean_crop is None:
            continue
        (pv, g), (pvc, _) = preprocess(s.blur_crop), preprocess(s.clean_crop)
        grid = torch.tensor([g], device=p.device)
        with EnhancedROIHook(visual, enhancer, 0, LEVELS) as h:
            visual(pv.to(p.device, p.dtype), grid_thw=grid)
        raw, enh = h.last["post"], h.last["enh"].detach()
        clean = qwen_post(visual, pvc, grid)
        mh, mw = h.last["hw"]
        cells = sorted({r * mw + c for w in s.words for (r0, r1, c0, c1) in [word_cell_span(w.box, (mh, mw))]
                        for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)})
        idx = torch.tensor(cells, device=raw.device)
        for tag, x in (("raw", raw), ("enh", enh)):
            a, b = x[idx], clean[idx]
            out[f"cos_{tag}"] += F.cosine_similarity(a, b, dim=1).tolist()
            out[f"rel_{tag}"] += ((a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-6)).tolist()
    return {k: np.asarray(v) for k, v in out.items()}


@torch.no_grad()
def psu_image(visual, enhancer, psu, image, preprocess) -> np.ndarray:
    """Ảnh PSU (h*8, w*8, 3) trong [0,1] của crop mờ ``image`` (qua cùng hook Enhancer)."""
    pv, g = preprocess(image)
    p = next(visual.parameters())
    with EnhancedROIHook(visual, enhancer, 0, LEVELS) as h:
        visual(pv.to(p.device, p.dtype), grid_thw=torch.tensor([g], device=p.device))
    return psu(h.last["enh"], h.last["hw"]).permute(1, 2, 0).cpu().numpy()


def run_gate1b_llm(cfg, renders: Sequence[CropRender], samples: Sequence[LLMSample]) -> Dict[str, Any]:
    """Gate_1b (dữ liệu): crop = cắt từ ảnh ĐÃ BLUR toàn ảnh; cặp blur/clean cùng hộp; transcript đích = các từ giữ lại theo thứ tự đọc,
    mã hoá được trọn vẹn, <= max_target_tokens. ``renders`` cần ``clean_full``."""
    from PIL import ImageChops
    from .blur import blur_image
    from .charset import is_encodable
    from .qwen_wrap import fit_roi_crop

    fails: List[str] = []
    for r, s in zip(renders, samples):
        ref = fit_roi_crop(blur_image(r.clean_full, cfg.blur_radius).crop(r.crop_box))
        if ref.size != s.blur_crop.size or ImageChops.difference(ref, s.blur_crop).getbbox() is not None:
            fails.append(f"{s.key}: blur_crop khác crop cắt từ ảnh blur toàn ảnh")
        if s.clean_crop is None or s.clean_crop.size != s.blur_crop.size:
            fails.append(f"{s.key}: crop clean thiếu hoặc khác kích thước crop blur")
        if not s.target_text or s.target_text != " ".join(w.text for w in s.words[:s.n_words_kept]):
            fails.append(f"{s.key}: transcript đích không khớp các từ giữ lại")
        if s.n_target_tokens > cfg.llm_reader.max_target_tokens:
            fails.append(f"{s.key}: {s.n_target_tokens} token > {cfg.llm_reader.max_target_tokens}")
        fails += [f"{s.key}: từ {w.text!r} không mã hoá được trọn vẹn" for w in s.words if not is_encodable(w.text)]
    res = {"passed": not fails, "failures": fails[:5], "n": len(samples), "message": "Gate_1b FAILED: " + " | ".join(fails[:3])}
    write_llm_gate(cfg, "gate1b_llm", res["passed"], n=len(samples), failures=fails[:5])
    return res


def qwen_post(visual, pv, grid):
    from .qwen_wrap import merged_from_output
    p = next(visual.parameters())
    return merged_from_output(visual(pv.to(p.device, p.dtype), grid_thw=grid)).float()


# ----------------------------------------------------------------------------- checkpoint
def make_llm_state(cfg, enhancer, psu, opt, sched, scaler, step: int, best: Optional[float], history: dict) -> Dict[str, Any]:
    mods = {"enhancer": enhancer.state_dict()}
    if psu is not None:
        mods["psu"] = psu.state_dict()
    return {"step": int(step), "best_holdout_metric": best if best is not None else float("inf"),
            "config_hash": llm_config_hash(cfg), "rng": ck.capture_rng(), "modules": mods,
            "optimizers": {"main": opt.state_dict()}, "scheduler": {"main": sched.state_dict()},
            "scaler": scaler.state_dict(), "history": history}


def load_llm_state(state, enhancer, psu, opt, sched, scaler) -> None:
    enhancer.load_state_dict(state["modules"]["enhancer"])
    if psu is not None:
        if "psu" not in state["modules"]:
            raise ck.CheckpointError("thiếu 'modules.psu' trong checkpoint")
        psu.load_state_dict(state["modules"]["psu"])
    opt.load_state_dict(state["optimizers"]["main"])
    sched.load_state_dict(state["scheduler"]["main"])
    if state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    ck.restore_rng(state["rng"])


# ----------------------------------------------------------------------------- vòng huấn luyện
def train(model, processor, enhancer, psu, opt, sched, scaler, batches, start: int, total: int, cfg, device, count,
          ckpt_dir=None, log_dir=None, holdout: Optional[Sequence[LLMSample]] = None, raw_scores: Optional[dict] = None,
          best: Optional[float] = None, history: Optional[dict] = None, stop_after: Optional[int] = None,
          verbose: bool = True) -> Dict[str, Any]:
    """Huấn luyện ``start..total`` (hoặc ``stop_after`` step). Mỗi step dùng ``grad_accum`` micro-batch. Mỗi ``eval_every`` step:
    holdout (generate + CE) cho main, lưu ``best.pt`` theo cer_crop(main) (metric chính), áp quy tắc dừng. ``last.pt`` mỗi ``ckpt_every`` step."""
    r = cfg.llm_reader
    history = history or {"train": [], "eval": [], "stop_rule_checked": False}
    it = iter(batches)
    end = total if stop_after is None else min(total, start + stop_after)
    t_start, step = time.time(), start
    for step in range(start, end):
        s0 = time.time()
        micro = [s for _ in range(r.grad_accum) for s in next(it)]
        st = train_step(model, processor, enhancer, psu, opt, sched, scaler, micro, cfg, device, count)
        st.update({"step": step + 1, "sec_per_step": time.time() - s0})
        history["train"].append(st)
        if log_dir and ((step + 1) % r.log_every == 0 or step + 1 == end):
            append_jsonl(os.path.join(log_dir, "train_log.jsonl"), st)
        if verbose and (step + 1) % r.log_every == 0:
            print(f"step {step + 1}/{total} ce {st['ce']:.3f} sr {st['sr']:.4f} gnorm {st['grad_norm']:.2f} skipped {st['skipped']} "
                  f"scale {st['loss_scale']:.0f} α {st['alpha']:.3f} ident {st['ident_med']:.3f} {st['sec_per_step']:.1f}s/step")
        last = step + 1 == end
        if holdout and ((step + 1) % r.eval_every == 0 or last):
            ev = eval_reader(model, processor, holdout, cfg, device, count, "main", enhancer)
            row = {"step": step + 1, **{k: ev[k] for k in ("cer_crop", "cer_crop_ci", "n_over1", "cer", "cer_ci", "word_acc", "word_acc_ci", "tf_loss")}}
            history["eval"].append(row)
            if log_dir:
                append_jsonl(os.path.join(log_dir, "eval_log.jsonl"), {**row, "preds": ev["preds"]})
            if verbose:
                print("  holdout:", {k: round(v, 4) for k, v in row.items()}, "| raw cer_crop", round(raw_scores["cer_crop"], 4) if raw_scores else None)
            reason, history["stop_rule_checked"] = llm_stop_rule(cfg, step + 1, ev["cer_crop"], raw_scores["cer_crop"], history.get("stop_rule_checked", False)) \
                if raw_scores else (None, history.get("stop_rule_checked", False))
            if ck.select_best(ev["cer_crop"], best):
                best = ev["cer_crop"]
                if ckpt_dir:
                    ck.save_ckpt(make_llm_state(cfg, enhancer, psu, opt, sched, scaler, step + 1, best, history), os.path.join(ckpt_dir, ck.BEST))
            if reason:
                history["stopped"] = {"step": step + 1, "reason": reason}
                if verbose:
                    print("  " + reason)
                if ckpt_dir:
                    ck.save_ckpt(make_llm_state(cfg, enhancer, psu, opt, sched, scaler, step + 1, best, history), os.path.join(ckpt_dir, ck.LAST))
                break
        if ckpt_dir and ((step + 1) % r.ckpt_every == 0 or last):
            ck.save_ckpt(make_llm_state(cfg, enhancer, psu, opt, sched, scaler, step + 1, best, history), os.path.join(ckpt_dir, ck.LAST))
    return {"step": step + 1 if end > start else start, "best": best, "history": history, "wall_s": time.time() - t_start,
            "stopped": history.get("stopped")}


# ----------------------------------------------------------------------------- Gate_2b / Gate_3b
def params_checksum(model) -> Dict[str, Tuple[int, int]]:
    """Checksum từng tham số theo bit (view int16/int32, tổng và tổng có trọng số vị trí), theo chunk để không tốn VRAM."""
    out = {}
    for n, p in model.named_parameters():
        v = p.detach().reshape(-1).view({2: torch.int16, 4: torch.int32}[p.element_size()])
        a = b = 0
        for i in range(0, v.numel(), 1 << 23):
            c = v[i:i + (1 << 23)].long()
            a += int(c.sum())
            b += int((c * (torch.arange(c.numel(), device=c.device) % 251 + 1)).sum())
        out[n] = (a, b)
    return out


def _row(rows, name, ok, detail):
    rows.append({"kiểm tra": name, "kết quả": "PASS" if ok else "FAIL", "chi tiết": detail})
    return ok


def _rel(a, b) -> float:
    return float((a.float() - b.float()).abs().max() / a.float().abs().max().clamp_min(1e-12))


def run_gate2b(cfg, model, processor, samples: Sequence[LLMSample], device, count, pair_global: Optional[Image.Image] = None) -> Dict[str, Any]:
    """Gate_2b trên model thật: (1) identity equivalence, (2) forward == generate, (3) cặp [global, ROI]: chỉ ROI đổi,
    ROI-trong-cặp == ROI-riêng, (4) gradient hữu hạn/khác 0 cho MỌI tham số Enhancer/PSU qua LM frozen, (5) Qwen bit-identical sau
    1 bước optimizer, không có tham số Qwen trong optimizer, (6) VRAM peak."""
    rows: List[Dict[str, Any]] = []
    tol, ok_all = cfg.llm_reader.identity_rel_tol, True
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    visual, ins = get_visual(model), cfg.llm_reader.instruction
    # 1. identity equivalence
    enh0, _ = build_trainables(cfg, device)
    enh0.eval()
    worst = 0.0
    with torch.no_grad():
        for s in samples[:2]:
            attach_target(s, count, cfg)
            inp, npmt = build_inputs(processor, s.blur_crop, ins, s.target_text, device)
            rows_, tgt = target_rows(inp, npmt)
            ref = model(**inp, use_cache=False).logits[0][rows_]
            got, h = forward_with_enhanced_roi(model, enh0, inp, rows_)
            worst = max(worst, _rel(ref, got))
            same_arg = bool((ref.argmax(-1) == got.argmax(-1)).all())
            ce_d = abs(float(F.cross_entropy(ref.float(), tgt)) - float(F.cross_entropy(got.float(), tgt)))
            if not same_arg:
                worst = max(worst, 1.0)
    ok_all &= _row(rows, "identity: Enhancer zero-init == model gốc (logits tại vị trí target)", worst <= tol,
                   f"max rel diff {worst:.2e} (ngưỡng {tol:g}); argmax trùng; |ΔCE| cuối {ce_d:.2e}; mm_token_type_ids có trong input: {'mm_token_type_ids' in inp}")
    # 2. forward vs generate
    with torch.no_grad():
        s = samples[0]
        inp, npmt = build_inputs(processor, s.blur_crop, ins, None, device)
        lg = lm_forward(model, inp, torch.tensor([inp["input_ids"].shape[1] - 1], device=device))
        g = model.generate(**inp, max_new_tokens=1, do_sample=False, num_beams=1)
        g = getattr(g, "sequences", g)
        first_gen, first_fwd = int(g[0, inp["input_ids"].shape[1]]), int(lg[-1].argmax())
        txt_plain = generate_text(model, processor, s.blur_crop, cfg, None, device)
        txt_hook = generate_text(model, processor, s.blur_crop, cfg, enh0, device)
    ok_all &= _row(rows, "forward == generate (vị trí M-RoPE đúng) và generate qua hook == không hook",
                   first_gen == first_fwd and txt_plain == txt_hook, f"token đầu: generate {first_gen} vs forward {first_fwd}; text hook == text gốc: {txt_plain == txt_hook} ({txt_plain!r})")
    # 3. cặp [global, ROI]
    if pair_global is not None:
        enh_r, _ = build_trainables(cfg, device)
        torch.manual_seed(1)
        torch.nn.init.normal_(enh_r.out.weight, std=0.02)
        enh_r.eval()
        s = samples[0]
        with torch.no_grad():
            inp, _n = build_inputs(processor, [pair_global, s.blur_crop], ins, None, device)
            out_, h2 = forward_with_enhanced_roi(model, enh_r, inp, None, roi_index=1, keep_debug=True)
            a, bnew, (s0, e0) = h2.last["merged_before"], h2.last["merged_after"], h2.last["roi_slice"]
            glob_same = bool(torch.equal(a[:s0], bnew[:s0]))
            roi_changed = float((a[s0:e0] - bnew[s0:e0]).abs().max())
            inp1, _n = build_inputs(processor, s.blur_crop, ins, None, device)
            _, h1 = forward_with_enhanced_roi(model, enh_r, inp1, torch.tensor([inp1["input_ids"].shape[1] - 1], device=device), roi_index=0, keep_debug=True)
            alone = _rel(h1.last["enh"], h2.last["enh"])
        ok_all &= _row(rows, "cặp [global, ROI]: token global giống từng bit, chỉ ROI đổi", glob_same and roi_changed > 0 and s0 > 0,
                       f"{s0} token global bit-identical: {glob_same}; max |Δ| trên ROI {roi_changed:.3g}; logits hữu hạn: {bool(torch.isfinite(out_.float()).all())}")
        ok_all &= _row(rows, "token ROI đã enhance: chạy trong cặp == chạy riêng", alone <= tol, f"max rel diff {alone:.2e} (ngưỡng {tol:g})")
    # 4-5. gradient qua LM frozen + Qwen không đổi
    enh, psu = build_trainables(cfg, device)
    torch.manual_seed(2)
    torch.nn.init.normal_(enh.out.weight, std=0.02)       # zero-init làm gradient của lớp trước = 0 (đúng lý thuyết); gate cần Enhancer khác identity
    opt, sched = build_optimizer(cfg, enh, psu, 100, warmup=1)
    scaler = make_scaler(cfg, device)
    q_ids = {id(p) for p in model.parameters()}
    in_opt = any(id(p) in q_ids for g_ in opt.param_groups for p in g_["params"])
    before = params_checksum(model)
    frozen = not any(p.requires_grad or p.grad is not None for p in model.parameters())
    opt.zero_grad(set_to_none=True)
    for s in samples[:2]:
        attach_target(s, count, cfg)
        L = micro_loss(model, processor, enh, psu, s, cfg, device)
        scaler.scale(L["total"] / 2).backward()
    scaler.unscale_(opt)
    bad = [f"{pre}.{n}" for pre, m in (("enhancer", enh), ("psu", psu)) if m is not None for n, p in m.named_parameters()
           if p.grad is None or not bool(torch.isfinite(p.grad).all()) or float(p.grad.abs().max()) == 0.0]
    n_par = sum(1 for m in (enh, psu) if m is not None for _ in m.parameters())
    ok_all &= _row(rows, "gradient hữu hạn và khác 0 tới MỌI tham số Enhancer/PSU qua LM FP16 frozen", not bad,
                   f"{n_par - len(bad)}/{n_par} tham số OK; lỗi: {bad[:6]}; CE {float(L['ce'].detach()):.3f}, loss scale {scaler.get_scale():.0f}")
    gn = float(torch.nn.utils.clip_grad_norm_([p for g_ in opt.param_groups for p in g_["params"]], 1.0))
    scaler.step(opt)
    scaler.update()
    after = params_checksum(model)
    changed = [n for n in before if before[n] != after[n]]
    ok_all &= _row(rows, "Qwen frozen: requires_grad=False, không có .grad, không trong optimizer, bit-identical sau 1 bước", frozen and not in_opt and not changed,
                   f"{len(before)} tham số Qwen; đổi: {changed[:3]}; trong optimizer: {in_opt}; grad norm {gn:.3g}; bước optimizer {'bị bỏ (inf/nan)' if not math.isfinite(gn) else 'đã chạy'}")
    vr = {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)} if torch.cuda.is_available() else {}
    _row(rows, "VRAM peak (không phải điều kiện PASS/FAIL)", True, str(vr or "không có CUDA"))
    res = {"passed": bool(ok_all), "rows": rows, "vram": vr, "message": "Gate_2b FAILED: " + " | ".join(r["kiểm tra"] for r in rows if r["kết quả"] == "FAIL")}
    write_llm_gate(cfg, "gate2b", res["passed"], rows=rows, vram=vr)
    return res


def run_gate3b(cfg, model, processor, samples: Sequence[LLMSample], device, count, log: Callable = print) -> Dict[str, Any]:
    """Overfit 16 crop cố định (Enhancer/PSU mới, bỏ sau gate): CE teacher-forced của main <= 0.5x ban đầu và CER(main) < CER(raw) trên chính các crop đó."""
    r = cfg.llm_reader
    for s in samples:
        attach_target(s, count, cfg)
    raw = eval_reader(model, processor, samples, cfg, device, count, "raw")
    enh, psu = build_trainables(cfg, device)
    opt, sched = build_optimizer(cfg, enh, psu, r.gate3b_max_steps, warmup=10, constant=True)
    scaler = make_scaler(cfg, device)
    loss0 = raw["tf_loss"]
    curve, hist, passed, main_sc, step = [{"step": 0, "tf_loss": loss0}], [], False, None, 0
    n = len(samples)
    for step in range(1, r.gate3b_max_steps + 1):
        batch = [samples[((step - 1) * r.grad_accum + k) % n] for k in range(r.grad_accum)]
        hist.append(train_step(model, processor, enh, psu, opt, sched, scaler, batch, cfg, device, count))
        if step % r.gate3b_check_every == 0 or step == r.gate3b_max_steps:
            enh.eval()
            tf = teacher_forced_ce(model, processor, samples, cfg, device, count, enh)
            curve.append({"step": step, "tf_loss": tf, "train_ce": hist[-1]["ce"]})
            log(f"  Gate_3b step {step}: CE holdout-16 {tf:.3f} (đầu {loss0:.3f}), train CE {hist[-1]['ce']:.3f}")
            if tf <= r.gate3b_loss_drop * loss0:
                main_sc = eval_reader(model, processor, samples, cfg, device, count, "main", enh)
                if main_sc["cer_crop"] < raw["cer_crop"] - r.gate3b_cer_margin:   # cer_crop nh? Gate_0b
                    passed = True
                    break
    if main_sc is None:
        main_sc = eval_reader(model, processor, samples, cfg, device, count, "main", enh)
    loss_end = curve[-1]["tf_loss"]
    checks = {"loss_drop": {"ok": loss_end <= r.gate3b_loss_drop * loss0, "value": f"{loss0:.3f} -> {loss_end:.3f} (ngưỡng {r.gate3b_loss_drop}x)"},
              "cer_below_raw": {"ok": main_sc["cer_crop"] < raw["cer_crop"] - r.gate3b_cer_margin,
                                "value": f"cer_crop main {main_sc['cer_crop']:.3f} vs raw {raw['cer_crop']:.3f} (margin {r.gate3b_cer_margin:g}); "
                                         f"corpus CER main {main_sc['cer']:.3f} vs raw {raw['cer']:.3f}"},
              "finite": {"ok": all(math.isfinite(c["tf_loss"]) for c in curve), "value": "mọi loss hữu hạn"}}
    passed = all(c["ok"] for c in checks.values())
    table = [{"đích": s.target_text, "raw": p, "main": m} for s, p, m in zip(samples, raw["preds"], main_sc["preds"])]
    res = {"passed": passed, "checks": checks, "curve": curve, "steps_run": step, "table": table, "train_hist": hist,
           "cer": {"raw": raw["cer_crop"], "main": main_sc["cer_crop"], "raw_corpus": raw["cer"], "main_corpus": main_sc["cer"]},
           "skipped_steps": int(sum(h["skipped"] for h in hist)),
           "message": "Gate_3b FAILED: " + "; ".join(f"{k}: {v['value']}" for k, v in checks.items() if not v["ok"])}
    write_llm_gate(cfg, "gate3b", passed, checks={k: v for k, v in checks.items()}, steps_run=step, cer=res["cer"])
    return res
