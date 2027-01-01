"""Nạp Qwen2.5-VL-3B-Instruct frozen với precision đã sửa lỗi FP16 (task 1.24).

Vấn đề (chạy thật notebook 00): FP16 toàn model làm vision tower tràn số (NaN/inf) nên LM
sinh token id 0 = "!" (94/1000 mẫu có output "!!!!..."). Cách sửa tối thiểu:

* ``model.visual`` (gồm cả merger) giữ ở **FP32**;
* language model giữ ở **FP16** (vừa 1 x T4);
* đầu ra của ``model.visual`` được ép về FP16 bằng forward hook (clamp về ±65504 để cast
  không tạo inf) trước khi vào LM. Hook cũng ghi cờ non-finite để chẩn đoán.

``roi_gen`` và (task 3.1) sinh câu trả lời ở notebook 01 PHẢI dùng cùng ``load_qwen``
để cùng precision. Module này import torch/transformers lười (trong hàm) để test được
bằng fake.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, Optional, Tuple

FP16_MAX = 65504.0
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"


def find_local_qwen(input_root: str) -> Optional[str]:
    """Tìm thư mục model Qwen2.5-VL-3B (hidden_size 2048) đã attach dưới ``input_root``."""
    for pat in ("*/config.json", "*/*/config.json", "*/*/*/config.json", "*/*/*/*/config.json"):
        for cp in sorted(glob.glob(os.path.join(input_root, pat))):
            try:
                with open(cp, "r", encoding="utf-8") as f:
                    c = json.load(f)
            except (OSError, ValueError):
                continue
            if c.get("model_type") == "qwen2_5_vl" and c.get("hidden_size") == 2048:
                return os.path.dirname(cp)
    return None


def get_visual(model):
    """Trả về module vision tower: ``model.visual`` (cũ) hoặc ``model.model.visual`` (transformers mới)."""
    for path in ("visual", "model.visual"):
        obj = model
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None:
            return obj
    raise AttributeError("Không tìm thấy vision tower (model.visual / model.model.visual).")


class VisionGuard:
    """Forward hook cho ``model.visual``: ép output về dtype của LM và ghi cờ non-finite.

    Cờ (đọc sau mỗi lần generate, gọi ``reset()`` trước lần sau):
    ``nonfinite`` (output vision có NaN/inf thật), ``clamped`` (giá trị hữu hạn vượt
    ±65504 và bị clamp khi cast FP16), ``max_abs`` (max |x| thật), ``calls``, ``tensors_seen``.

    Sửa lỗi (task 3.1): bản cũ chỉ xử lý khi ``output`` là ``torch.Tensor``; nếu transformers trả
    ``ModelOutput``/tuple thì hook bỏ qua âm thầm và ``vision_max_abs`` luôn = 0.0 (đúng triệu chứng
    ở lần chạy ROI). Giờ hook duyệt mọi tensor float trong output (tensor, tuple/list, ModelOutput/dict);
    nếu KHÔNG đo được tensor nào thì ``vision_unmeasured=True`` được ghi ra, không còn 0.0 "im lặng".
    """

    def __init__(self, target_dtype=None):
        self.target_dtype = target_dtype
        self.reset()

    def reset(self) -> None:
        self.calls = 0
        self.tensors_seen = 0
        self.nonfinite = False
        self.clamped = False
        self.max_abs = 0.0

    def flags(self) -> Dict[str, Any]:
        return {"vision_nonfinite": bool(self.nonfinite), "vision_clamped": bool(self.clamped),
                "vision_max_abs": round(float(self.max_abs), 3), "vision_calls": int(self.calls),
                "vision_unmeasured": self.tensors_seen == 0}

    def _process(self, t):
        import torch

        if not torch.is_floating_point(t):
            return t
        self.tensors_seen += 1
        finite = torch.isfinite(t)
        if not bool(finite.all()):
            self.nonfinite = True
        if bool(finite.any()):
            self.max_abs = max(self.max_abs, float(t.detach()[finite].abs().max()))
        tgt = self.target_dtype or t.dtype
        if tgt == torch.float16:
            if self.max_abs > FP16_MAX:
                self.clamped = True
            t = t.clamp(-FP16_MAX, FP16_MAX)  # NaN giữ nguyên (không che giấu)
        return t.to(tgt)

    def _apply(self, obj):
        import torch

        if torch.is_tensor(obj):
            return self._process(obj)
        if type(obj) in (tuple, list):
            return type(obj)(self._apply(o) for o in obj)
        if hasattr(obj, "items") and hasattr(obj, "keys"):  # ModelOutput / dict: sửa tại chỗ
            for k, v in list(obj.items()):
                obj[k] = self._apply(v)
            return obj
        return obj

    def __call__(self, module, args, output):
        self.calls += 1
        return self._apply(output)


def vram_report() -> Dict[str, float]:
    """VRAM (GB) của GPU 0 sau khi nạp; rỗng nếu không có CUDA."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {}
        free, total = torch.cuda.mem_get_info(0)
        return {"allocated_gb": round(torch.cuda.memory_allocated(0) / 1e9, 3),
                "reserved_gb": round(torch.cuda.memory_reserved(0) / 1e9, 3),
                "free_gb": round(free / 1e9, 3), "total_gb": round(total / 1e9, 3)}
    except Exception:  # noqa: BLE001
        return {}


def load_qwen(
    cfg: Any,
    model_id: Optional[str] = None,
    max_pixels: int = 1024 * 28 * 28,
    min_pixels: int = 256 * 28 * 28,
    vision_dtype: str = "fp32",
    lm_dtype: str = "fp16",
    device: int = 0,
    verbose: bool = True,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Nạp Qwen2.5-VL-3B-Instruct frozen. Trả ``(model, processor, info)``.

    ``vision_dtype="fp32"`` + ``lm_dtype="fp16"`` là mặc định đã sửa lỗi. ``lm_dtype="fp32"``
    chỉ là phương án dự phòng chẩn đoán (~12 GB, sát giới hạn T4). ``info["guard"]`` là
    ``VisionGuard`` (cờ non-finite của vision), ``info["vram"]`` là báo cáo VRAM sau khi nạp.
    """
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    if vision_dtype not in dt or lm_dtype not in dt:
        raise ValueError("vision_dtype/lm_dtype phải là 'fp16' hoặc 'fp32'.")
    model_id = model_id or find_local_qwen(cfg.paths.input_root) or DEFAULT_MODEL_ID
    last, model = None, None
    for attn in (cfg.train.attn_implementation, cfg.train.attn_fallback):
        try:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id, torch_dtype=dt[lm_dtype], attn_implementation=attn, device_map={"": device})
            break
        except Exception as e:  # noqa: BLE001
            last = e
    if model is None:
        raise RuntimeError(f"Không nạp được {model_id}: {last}")
    freeze_all(model)
    visual = get_visual(model)
    if vision_dtype == "fp32":
        visual.float()
    guard = VisionGuard(dt[lm_dtype])
    visual.register_forward_hook(guard)
    processor = AutoProcessor.from_pretrained(model_id, min_pixels=min_pixels, max_pixels=max_pixels)
    vis_dtypes = sorted({str(p.dtype) for p in visual.parameters()})
    lm_dtypes = sorted({str(p.dtype) for n, p in model.named_parameters() if "visual" not in n})
    info = {"model_id": model_id, "vision_param_dtypes": vis_dtypes, "lm_param_dtypes": lm_dtypes,
            "vram": vram_report(), "guard": guard}
    if verbose:
        print(f"Qwen nạp từ {model_id}: vision {vis_dtypes}, LM {lm_dtypes}; VRAM {info['vram'] or 'không có CUDA'}")
    return model, processor, info


# ----------------------------------------------------------------------------- task 3.1: sinh câu trả lời
GLOBAL_MAX_PIXELS = 1024 * 28 * 28   # = max_pixels của processor trong load_qwen (ảnh toàn cục, mọi config)
ROI_MAX_PIXELS = 512 * 28 * 28       # trần cố định cho ROI crop (config C), tối đa 512 image token
MIN_PIXELS = 256 * 28 * 28
ROI_HINT = ("The first image is the full picture. The second image is a zoomed-in view of the region "
            "of the first image that is most relevant to the question.")


class OutOfVRAMError(RuntimeError):
    """Hết VRAM khi sinh một mẫu (batch = 1 nên không còn gì để hạ; báo rõ để người dùng xử lý)."""


def freeze_all(model) -> int:
    """Đặt ``requires_grad=False`` cho mọi tham số và ``eval()``. Trả số tham số."""
    model.eval()
    n = 0
    for p in model.parameters():
        p.requires_grad_(False)
        n += p.numel()
    return n


def build_messages(image, question: str, roi_image=None, prompt_template: Optional[str] = None) -> list:
    """Chat messages dùng CHUNG cho mọi config (cùng ``prompt_template``).

    Config A/B (``roi_image=None``): ``[image, text]``. Config C: ``[image, roi_image, text]`` với
    ``text = ROI_HINT + "\\n" + prompt``. Phần prompt (câu hỏi + chỉ dẫn trả lời ngắn) giống hệt nhau;
    C chỉ thêm đúng một câu cố định ``ROI_HINT``. Ảnh PIL nằm trong khoá ``"image"`` để ``generate_answer``
    lấy ra đưa cho processor (chat template chỉ dùng ``type``)."""
    if prompt_template is None:
        from .config import PROMPT_TEMPLATE
        prompt_template = PROMPT_TEMPLATE
    prompt = prompt_template.format(question=question)
    content = [{"type": "image", "image": image}]
    if roi_image is not None:
        content.append({"type": "image", "image": roi_image})
        prompt = ROI_HINT + "\n" + prompt
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def fit_roi_crop(img, max_pixels: int = ROI_MAX_PIXELS, min_pixels: int = MIN_PIXELS):
    """Resize ROI crop về bội số của 28 với số pixel trong [min_pixels, max_pixels] (cùng smart_resize của Qwen)
    để số token ROI cố định theo ``max_pixels`` riêng, không phụ thuộc max_pixels của ảnh toàn cục."""
    from PIL import Image
    from .roi_gen import smart_resize  # import trễ: roi_gen import module này

    w, h = img.size
    h2, w2 = smart_resize(h, w, 28, min_pixels, max_pixels)
    return img if (w2, h2) == (w, h) else img.resize((w2, h2), Image.BICUBIC)


def n_tokens_from_grid(image_grid_thw) -> list:
    """Số image token mỗi ảnh = t*h*w / 4 (merge 2x2)."""
    return [int(t) * int(h) * int(w) // 4 for t, h, w in (tuple(int(v) for v in r) for r in image_grid_thw)]


def generate_answer(model, processor, image, question: str, cfg: Any, roi_image=None, guard=None,
                    roi_max_pixels: int = ROI_MAX_PIXELS) -> Dict[str, Any]:
    """Sinh một câu trả lời (greedy, ``num_beams=1``, tham số từ ``cfg.decoding``).

    Trả dict: ``raw`` (text sinh ra), ``n_image_tokens`` (tổng), ``image_tokens_each``, ``nonfinite_scores``,
    ``n_nonfinite_steps`` và cờ vision (``vision_*``) nếu có ``guard``. Hết VRAM -> ``OutOfVRAMError``."""
    import torch

    if roi_image is not None:
        roi_image = fit_roi_crop(roi_image, roi_max_pixels)
    messages = build_messages(image, question, roi_image, cfg.prompt_template)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [c["image"] for c in messages[0]["content"] if c["type"] == "image"]
    d = cfg.decoding
    try:
        inputs = processor(text=[text], images=images, return_tensors="pt").to(model.device)
        if guard is not None:
            guard.reset()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=d.max_new_tokens, do_sample=d.do_sample,
                                 num_beams=d.num_beams, output_scores=True, return_dict_in_generate=True)
    except torch.cuda.OutOfMemoryError as e:
        torch.cuda.empty_cache()
        raise OutOfVRAMError(
            f"Hết VRAM khi sinh (batch=1, {len(images)} ảnh). Giảm max_pixels hoặc khởi động lại session. {e}") from e
    gen = out.sequences[:, inputs["input_ids"].shape[1]:]
    raw = processor.batch_decode(gen, skip_special_tokens=True)[0]
    # bước nào mà max score không hữu hạn (NaN, +inf, hoặc cả hàng -inf) thì coi là non-finite
    bad = sum(0 if bool(torch.isfinite(s.max(dim=-1).values).all()) else 1 for s in (out.scores or ()))
    each = n_tokens_from_grid(inputs["image_grid_thw"])
    res = {"raw": raw, "n_image_tokens": int(sum(each)), "image_tokens_each": each,
           "nonfinite_scores": bad > 0, "n_nonfinite_steps": bad}
    if guard is not None:
        res.update(guard.flags())
    return res


# ----------------------------------------------------------------------------- task 4.1: token sau Merger + multi-level
# Qwen2.5-VL vision tower: patch_embed -> hoán vị theo cửa sổ (window_index, nhóm 4 patch = 1 ô merge 2x2)
# -> 32 block (4 block full-attention, còn lại window-attention) -> Merger (gộp 4 patch -> 1 token 2048-d)
# -> hoán vị ngược. Hidden state của block nằm ở THỨ TỰ CỬA SỔ (N_pre, 1280); token sau Merger đã ở row-major.
# Muốn đưa hidden state về lưới token row-major ta phải tự tính window_index (transformers trên Kaggle
# không có visual.get_window_index) và gộp 2x2.
from dataclasses import dataclass, field
from typing import List, Sequence


def window_index(grid_thw, merge: int = 2, window_size: int = 112, patch: int = 14):
    """Thứ tự cửa sổ của các ô merge (hàm thuần, sao chép logic ``get_window_index`` của transformers).

    ``window_index[k]`` = chỉ số row-major (trên lưới merged) của ô merge đứng ở vị trí ``k`` theo thứ tự cửa sổ.
    Cửa sổ cạnh ``window_size // merge // patch`` ô merge, duyệt cửa sổ row-major, trong cửa sổ cũng row-major
    (cửa sổ ở mép bị cắt, không padding). Ảnh nhiều khung/nhiều ảnh: nối tiếp, cộng offset.
    """
    import torch
    import torch.nn.functional as F

    if hasattr(grid_thw, "tolist"):
        grid_thw = grid_thw.tolist()
    wsz = window_size // merge // patch
    out, offset = [], 0
    for t, h, w in grid_thw:
        t, h, w = int(t), int(h), int(w)
        gh, gw = h // merge, w // merge
        idx = torch.arange(t * gh * gw).reshape(t, gh, gw)
        pad_h, pad_w = wsz - gh % wsz, wsz - gw % wsz
        nwh, nww = (gh + pad_h) // wsz, (gw + pad_w) // wsz
        idx = F.pad(idx, (0, pad_w, 0, pad_h), "constant", -100)
        idx = idx.reshape(t, nwh, wsz, nww, wsz).permute(0, 1, 3, 2, 4).reshape(-1)
        out.append(idx[idx != -100] + offset)
        offset += t * gh * gw
    return torch.cat(out)


def regroup_level(hidden, win_idx, merge: int = 2):
    """Hidden state một level ``(N_pre, C)`` (thứ tự cửa sổ) -> ``(N_merged, merge*merge*C)`` thứ tự row-major.

    4 patch liên tiếp trong thứ tự cửa sổ là một ô merge 2x2 (hoán vị của Qwen làm trên nhóm 4 patch),
    nên reshape thẳng rồi đảo hoán vị bằng ``argsort(window_index)`` (giống ``reverse_indices`` của model).
    """
    import torch

    unit = merge * merge
    n_pre, c = hidden.shape
    if n_pre != win_idx.numel() * unit:
        raise ValueError(f"hidden có {n_pre} hàng, window_index kỳ vọng {win_idx.numel() * unit}")
    return hidden.reshape(-1, unit * c)[torch.argsort(win_idx).to(hidden.device)]


@dataclass
class VisualFeats:
    """Đặc trưng vision của MỘT ảnh. Mọi tensor theo thứ tự row-major của lưới merged ``merged_hw``."""
    post: Any                                   # (N, 2048) token sau Merger (cái LLM nhận)
    levels: List[Any] = field(default_factory=list)   # mỗi level (N, 4*1280), đúng thứ tự ``vit_tap_levels``
    merged_hw: Tuple[int, int] = (0, 0)
    patch_hw: Tuple[int, int] = (0, 0)

    def to(self, device):
        return VisualFeats(self.post.to(device), [l.to(device) for l in self.levels], self.merged_hw, self.patch_hw)


def _vision_geometry(visual) -> Tuple[int, int, int]:
    cfg = getattr(visual, "config", None)

    def g(name, default):
        v = getattr(visual, name, None)
        if v is None and cfg is not None:
            v = getattr(cfg, name, None)
        return default if v is None else int(v)

    return g("spatial_merge_size", 2), g("window_size", 112), g("patch_size", 14)


def merged_from_output(out):
    """Token sau Merger từ output của ``visual(...)`` (tensor, hoặc object có ``pooler_output``)."""
    import torch

    if torch.is_tensor(out):
        return out
    po = getattr(out, "pooler_output", None)
    if po is not None:
        return po
    if isinstance(out, (tuple, list)) and torch.is_tensor(out[-1]):
        return out[-1]
    raise TypeError(f"Không đọc được token sau Merger từ output kiểu {type(out)}")


def _hook_tensor(out):
    import torch

    if torch.is_tensor(out):
        return out
    if isinstance(out, (tuple, list)) and torch.is_tensor(out[0]):
        return out[0]
    return getattr(out, "last_hidden_state", out)


def vision_features(visual, pixel_values, grid_thw, levels: Sequence[int] = (7, 15, 23, 31),
                    want_levels: bool = True) -> VisualFeats:
    """Chạy vision tower (no_grad: Qwen frozen, gradient KHÔNG cần chảy vào đây) cho MỘT ảnh.

    Trả token sau Merger ``(N, 2048)`` row-major và (nếu ``want_levels``) hidden state của các block ``levels``
    đã gộp 2x2 + đảo về row-major: ``(N, 5120)`` mỗi level. Assertion: số level thu được == ``len(levels)``.
    Phần giữa Enhancer và loss KHÔNG nằm trong hàm này nên không bị bọc no_grad.
    """
    import torch

    grid = torch.as_tensor(grid_thw).reshape(-1, 3).long()
    if grid.shape[0] != 1 or int(grid[0, 0]) != 1:
        raise ValueError(f"vision_features chỉ nhận 1 ảnh (t=1), nhận grid_thw={grid.tolist()}")
    p = next(visual.parameters())
    captured, handles = {}, []
    if want_levels:
        def mk(l):
            def hook(_m, _i, out):
                captured[l] = _hook_tensor(out).detach()
            return hook
        for l in levels:
            handles.append(visual.blocks[l].register_forward_hook(mk(l)))
    try:
        with torch.no_grad():
            out = visual(pixel_values.to(p.device, p.dtype), grid_thw=grid.to(p.device))
    finally:
        for h in handles:
            h.remove()
    post = merged_from_output(out).detach()
    merge, wsz, patch = _vision_geometry(visual)
    gh, gw = int(grid[0, 1]), int(grid[0, 2])
    mh, mw = gh // merge, gw // merge
    assert post.shape[0] == mh * mw, f"token sau Merger {post.shape[0]} != lưới merged {mh}x{mw}"
    lv: List[Any] = []
    if want_levels:
        assert len(captured) == len(levels), f"lấy được {len(captured)} level, cần {len(levels)}"
        wi = window_index(grid, merge, wsz, patch)
        for l in levels:
            lv.append(regroup_level(captured[l], wi.to(captured[l].device), merge))
    return VisualFeats(post=post, levels=lv, merged_hw=(mh, mw), patch_hw=(gh, gw))


def n_roi_tokens(grid_thw, merge: int = 2) -> List[int]:
    return [int(t) * int(h) * int(w) // (merge * merge) for t, h, w in grid_thw.tolist()]


def build_roi_mask(input_ids, image_token_id: int, grid_thw, roi_index: int = 1, merge: int = 2):
    """Mask bool ``(L,)`` các vị trí image token thuộc ảnh ROI (ảnh thứ ``roi_index``) trong chuỗi input."""
    import torch

    ids = input_ids.reshape(-1)
    is_img = ids == image_token_id
    counts = n_roi_tokens(grid_thw, merge)
    if int(is_img.sum()) != sum(counts):
        raise ValueError(f"số image token trong input_ids ({int(is_img.sum())}) != tổng theo grid ({sum(counts)})")
    pos = is_img.nonzero().flatten()
    s = sum(counts[:roi_index])
    mask = torch.zeros_like(is_img)
    mask[pos[s:s + counts[roi_index]]] = True
    return mask


def inject_tokens(image_embeds, new_roi_tokens, grid_thw, roi_index: int = 1, merge: int = 2):
    """Thay token của ảnh ROI trong ``image_embeds`` (nối mọi ảnh, ``(sum N, D)``) bằng ``new_roi_tokens``.

    Không đổi số lượng và thứ tự; token của ảnh toàn cục giữ nguyên từng bit. Dùng sau Enhancer, trước khi
    scatter vào inputs_embeds của LLM (và qua cùng clamp/cast FP16 như Config C: ``clamp_cast_fp16``).
    """
    import torch

    counts = n_roi_tokens(grid_thw, merge)
    s = sum(counts[:roi_index])
    e = s + counts[roi_index]
    if tuple(new_roi_tokens.shape) != (counts[roi_index], image_embeds.shape[1]):
        raise ValueError(f"token ROI mới {tuple(new_roi_tokens.shape)} != {(counts[roi_index], image_embeds.shape[1])}")
    return torch.cat([image_embeds[:s], new_roi_tokens.to(image_embeds.dtype), image_embeds[e:]], dim=0)


def scatter_image_embeds(inputs_embeds, input_ids, image_token_id: int, image_embeds):
    """Giống bước masked_scatter của Qwen: ghi ``image_embeds`` vào các vị trí image token (thứ tự xuất hiện)."""
    out = inputs_embeds.clone()
    mask = input_ids.reshape(-1) == image_token_id
    if int(mask.sum()) != image_embeds.shape[0]:
        raise ValueError("số image token != số image embedding")
    out[mask] = image_embeds.to(out.dtype)
    return out


def clamp_cast_fp16(x):
    """Cùng phép clamp ±65504 + cast FP16 mà VisionGuard áp cho output vision ở Config C."""
    import torch

    return x.clamp(-FP16_MAX, FP16_MAX).to(torch.float16)


def make_preprocess(processor):
    """``img (PIL) -> (pixel_values (N_pre, 1176), (t, h, w))`` bằng image processor của Qwen (ảnh đã bội số 28)."""
    ip = getattr(processor, "image_processor", processor)

    def fn(img):
        out = ip(images=[img], return_tensors="pt")
        return out["pixel_values"], tuple(int(v) for v in out["image_grid_thw"][0].tolist())

    return fn


def load_qwen_visual(cfg: Any, model_id: Optional[str] = None, device: int = 0,
                     max_pixels: int = GLOBAL_MAX_PIXELS, min_pixels: int = MIN_PIXELS, verbose: bool = True):
    """Chỉ nạp vision tower (FP32) lên GPU + processor. LM được nạp lên CPU rồi bỏ (không bao giờ lên GPU).

    Con đường nạp trọng số giống ``load_qwen`` (checkpoint -> FP16 -> vision ``.float()``), nên token vision
    giống từng bit với Config C của notebook 01. Trả ``(visual, processor, info)``; không có hook VisionGuard
    (Enhancer chạy ở FP32 TRƯỚC khi cast/clamp).
    """
    import gc
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    model_id = model_id or find_local_qwen(cfg.paths.input_root) or DEFAULT_MODEL_ID
    last, model = None, None
    for attn in (cfg.train.attn_implementation, cfg.train.attn_fallback):
        try:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id, torch_dtype=torch.float16, attn_implementation=attn, device_map={"": "cpu"})
            break
        except Exception as e:  # noqa: BLE001
            last = e
    if model is None:
        raise RuntimeError(f"Không nạp được {model_id}: {last}")
    visual = get_visual(model).float().to(f"cuda:{device}").eval()
    for p in visual.parameters():
        p.requires_grad_(False)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    processor = AutoProcessor.from_pretrained(model_id, min_pixels=min_pixels, max_pixels=max_pixels)
    n_par = sum(p.numel() for p in visual.parameters())
    info = {"model_id": model_id, "n_visual_params": n_par, "vision_param_dtypes": sorted({str(p.dtype) for p in visual.parameters()}),
            "vram": vram_report()}
    if verbose:
        print(f"Vision tower nạp từ {model_id}: {n_par / 1e6:.1f}M tham số, dtype {info['vision_param_dtypes']}; VRAM {info['vram']}")
    return visual, processor, info


def get_image_token_id(processor) -> int:
    """id của token ``<|image_pad|>`` (vị trí mà LLM thay bằng token ảnh)."""
    tid = getattr(processor, "image_token_id", None)
    if tid is None:
        tok = getattr(processor, "tokenizer", processor)
        tid = tok.convert_tokens_to_ids(getattr(processor, "image_token", "<|image_pad|>"))
    return int(tid)


# ----------------------------------------------------------------------------- notebook 02b / 03: Enhancer TRONG forward thật
def _replace_merged(out, new):
    """Thay token sau Merger trong output của ``visual(...)`` (tensor, ModelOutput có ``pooler_output``, hoặc tuple)."""
    import torch

    if torch.is_tensor(out):
        return new
    if getattr(out, "pooler_output", None) is not None:
        out.pooler_output = new
        return out
    if isinstance(out, (tuple, list)) and torch.is_tensor(out[-1]):
        return type(out)(list(out[:-1]) + [new])
    raise TypeError(f"Không thay được token sau Merger trong output kiểu {type(out)}")


class EnhancedROIHook:
    """Context manager: trong ``with``, MỌI lần gọi ``visual(...)`` (kể cả bên trong ``model(...)`` / ``model.generate(...)``)
    trả token ROI đã qua Enhancer. Phần còn lại của model (embedding, scatter vào image token, M-RoPE, LLM) chạy
    NGUYÊN BẢN, nên khi Enhancer = identity kết quả bằng model gốc theo cấu tạo.

    Cơ chế: (1) forward hook trên 4 block ViT chụp hidden state (detach); (2) forward hook trên ``visual`` đăng ký
    ``prepend=True`` để chạy TRƯỚC ``VisionGuard`` (FP32 vào Enhancer, rồi clamp ±65504, rồi VisionGuard cast FP16 đúng như Config C).
    ``enhance_fn(levels, post, merged_hw) -> (N, 2048)`` (Enhancer, FP32, CÓ gradient). ``roi_index``: ảnh nào là ROI
    (0 nếu chỉ có ROI; 1 nếu [global, ROI] như Config C/D). Token của ảnh khác giữ nguyên từng bit.
    ``last`` = {"enh", "post", "hw"} của lần gọi cuối (enh giữ đồ thị để tính PSU loss); ``keep_debug`` giữ thêm
    ``merged_before/after`` (bản detach) để gate kiểm tra.
    """

    def __init__(self, visual, enhance_fn, roi_index: int = 0, levels: Sequence[int] = (7, 15, 23, 31),
                 keep_debug: bool = False):
        self.visual, self.enhance_fn, self.roi_index = visual, enhance_fn, roi_index
        self.levels, self.keep_debug = tuple(levels), keep_debug
        self.last: Optional[Dict[str, Any]] = None
        self.calls = 0
        self._cap: Dict[int, Any] = {}
        self._handles: list = []

    def __enter__(self):
        def mk(l):
            def hook(_m, _i, out):
                self._cap[l] = _hook_tensor(out).detach()
            return hook
        for l in self.levels:
            self._handles.append(self.visual.blocks[l].register_forward_hook(mk(l)))
        self._handles.append(self.visual.register_forward_hook(self._on_visual, with_kwargs=True, prepend=True))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles, self._cap = [], {}
        return False

    def _on_visual(self, module, args, kwargs, out):
        import torch

        grid = kwargs.get("grid_thw", args[1] if len(args) > 1 else None)
        grid = torch.as_tensor(grid).reshape(-1, 3).long().cpu()
        post = merged_from_output(out)
        merge, wsz, patch = _vision_geometry(module)
        counts = n_roi_tokens(grid, merge)
        s = sum(counts[:self.roi_index])
        e = s + counts[self.roi_index]
        hw = (int(grid[self.roi_index, 1]) // merge, int(grid[self.roi_index, 2]) // merge)
        if len(self._cap) != len(self.levels):
            raise RuntimeError(f"hook chụp {len(self._cap)} level, cần {len(self.levels)}")
        wi = window_index(grid, merge, wsz, patch).to(post.device)
        lv = [regroup_level(self._cap[l], wi, merge)[s:e] for l in self.levels]
        post_roi = post[s:e].float()
        enh = self.enhance_fn(lv, post_roi, hw)
        new = inject_tokens(post, enh.clamp(-FP16_MAX, FP16_MAX), grid, self.roi_index, merge)
        self.calls += 1
        self.last = {"enh": enh, "post": post_roi.detach(), "hw": hw}
        if self.keep_debug:
            self.last.update(merged_before=post.detach().clone(), merged_after=new.detach().clone(), roi_slice=(s, e))
        self._cap = {}
        return _replace_merged(out, new)
