"""PlugNet-inspired adaptation cho Qwen2.5-VL: Enhancer, đầu nhận dạng CTC, PSU (chỉ train).

Mọi module chạy FP32 (nhỏ; tránh tràn FP16 đã thấy ở notebook 01). Không attention, không contrastive/distillation/
answer loss. Chi tiết thiết kế và ánh xạ PlugNet -> Qwen: notebook 02 và design.md.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .charset import BLANK_ID, EOS_ID, NUM_CLASSES, PAD_ID, decode
from .roi import bbox_to_token_indices

CELL = 28  # 1 token merged = 28x28 px của ảnh ROI đã resize


def count_params(module: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


# ----------------------------------------------------------------------------- Enhancer
class Enhancer(nn.Module):
    """``out = post + alpha * delta`` trên token ROI sau Merger (``(N, 2048)``, row-major, lưới ``h x w``).

    ``delta``: mỗi level ``LayerNorm(5120) -> Linear(5120, d)``, token sau Merger ``LayerNorm(2048) -> Linear(2048, d)``,
    cộng lại -> GELU -> depthwise conv 3x3 trên lưới ROI (cộng residual; ngữ cảnh không gian cục bộ) ->
    ``Linear(d, d)`` + GELU -> ``Linear(d, 2048)``. Mọi bước là theo-từng-token trừ conv 3x3, nên token (r, c)
    chỉ phụ thuộc token trong ô 3x3 quanh nó: thứ tự/vị trí token không đổi. LayerNorm đầu vào là bắt buộc
    vì output vision có giá trị tới ~85k (ngoài tầm FP16).
    """

    def __init__(self, cfg):
        super().__init__()
        e = cfg.enhancer
        d = e.d_hidden
        self.n_levels = len(cfg.vit_tap_levels)
        self.d = d
        self.level_norm = nn.ModuleList([nn.LayerNorm(e.level_dim) for _ in range(self.n_levels)])
        self.level_proj = nn.ModuleList([nn.Linear(e.level_dim, d) for _ in range(self.n_levels)])
        self.post_norm = nn.LayerNorm(e.d_model)
        self.post_proj = nn.Linear(e.d_model, d)
        k = e.conv_kernel
        self.dw = nn.Conv2d(d, d, k, padding=k // 2, groups=d)
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.out = nn.Linear(d, e.d_model)
        # Zero-init lớp cuối (như "zero conv" của ControlNet / ma trận B của LoRA): lúc bắt đầu Δ = 0, out = post, Enhancer
        # chỉ thay đổi token khi loss đòi hỏi. Bản trước (khởi tạo ngẫu nhiên) chạm trần max_rel_update ngay từ step 50
        # trên Kaggle, tức là cộng nhiễu ~50% độ lớn vào MỌI token ROI ngay từ đầu. Gradient vẫn tới mọi tham số:
        # ∂L/∂W_out = (∂L/∂Δ)·hᵀ khác 0; các lớp trước nhận gradient sau khi W_out rời 0.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.alpha = nn.Parameter(torch.tensor(float(e.gate_init)))
        self.max_rel = getattr(e, "max_rel_update", None)

    def delta(self, levels: Sequence[torch.Tensor], post: torch.Tensor, merged_hw: Tuple[int, int]) -> torch.Tensor:
        assert len(levels) == self.n_levels, f"Enhancer cần {self.n_levels} level, nhận {len(levels)}"
        h, w = merged_hw
        assert post.shape[0] == h * w, f"{post.shape[0]} token != lưới {h}x{w}"
        z = self.post_proj(self.post_norm(post))
        for f, norm, proj in zip(levels, self.level_norm, self.level_proj):
            assert f.shape[0] == h * w, f"level có {f.shape[0]} token != {h * w}"
            z = z + proj(norm(f))
        z = F.gelu(z)
        zc = z.t().reshape(1, self.d, h, w)
        z = z + self.dw(zc).reshape(self.d, h * w).t()
        return self.out(self.mlp(z))

    def forward(self, levels: Sequence[torch.Tensor], post: torch.Tensor, merged_hw: Tuple[int, int]) -> torch.Tensor:
        u = self.alpha * self.delta(levels, post, merged_hw)
        if self.max_rel is None:
            return post + u
        # Trần theo từng token: nếu ‖u‖ > max_rel·‖post‖ thì thu u về đúng mức trần; dưới trần thì giữ nguyên
        # (token nào không cần sửa vẫn được phép đổi ít). Head/PSU có LayerNorm nên không tự ràng buộc độ lớn.
        cap = self.max_rel * post.norm(dim=1, keepdim=True)
        factor = torch.clamp(cap / u.norm(dim=1, keepdim=True).clamp_min(1e-6), max=1.0)
        return post + u * factor


# ----------------------------------------------------------------------------- đầu nhận dạng CTC
def word_cell_span(box_xyxy: Sequence[float], merged_hw: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """(r0, r1, c0, c1) (bao gồm) các ô token giao với hộp từ (toạ độ pixel của ảnh ROI đã resize)."""
    mh, mw = merged_hw
    idx = bbox_to_token_indices(list(box_xyxy), (mh * 2, mw * 2), 14, 2)
    if not idx:
        raise ValueError(f"hộp {list(box_xyxy)} không giao lưới token {mh}x{mw}")
    rows, cols = [i // mw for i in idx], [i % mw for i in idx]
    return min(rows), max(rows), min(cols), max(cols)


def word_sequences(tokens: torch.Tensor, merged_hw: Tuple[int, int], boxes: Sequence[Sequence[float]],
                   seq_len: int) -> torch.Tensor:
    """Mỗi từ: lấy các ô token giao với hộp, trung bình theo hàng (còn chuỗi theo trục x), nội suy tuyến tính
    về ``seq_len`` bước. Trả ``(W, seq_len, D)``."""
    mh, mw = merged_hw
    grid = tokens.reshape(mh, mw, -1)
    seqs = []
    for b in boxes:
        r0, r1, c0, c1 = word_cell_span(b, merged_hw)
        col = grid[r0:r1 + 1, c0:c1 + 1].mean(dim=0)                       # (n_cols, D)
        seq = F.interpolate(col.t().unsqueeze(0), size=seq_len, mode="linear", align_corners=False)[0].t()
        seqs.append(seq)
    return torch.stack(seqs)


class RecognitionHead(nn.Module):
    """Đầu nhận dạng CTC, cùng kiến trúc cho main, probe_raw và probe_clean (so sánh công bằng).

    ``encoder="bilstm"`` (mặc định, kế thừa PlugNet): ``LayerNorm(2048) -> Linear(2048, 256) -> BiLSTM 2 lớp (256/chiều)
    -> Linear(512, 98) -> log_softmax``. PlugNet dùng BiLSTM 2 lớp 256 hidden làm encoder chuỗi; ở đây giữ encoder đó
    nhưng thay attention decoder bằng CTC (đơn giản, dễ debug).

    ``encoder="linear"`` (bản cũ): ``LayerNorm -> Linear(2048, 98)``. Gate_3 lần 1 trên Kaggle FAIL với bản này (kể cả
    probe_clean trên feature ẢNH RÕ: CER 0.48): mỗi token rộng 28 px thường chứa 2-3 ký tự, và một lớp Linear trên chuỗi
    nội suy tuyến tính giữa các token không phát được nhiều ký tự khác nhau cho một token. BiLSTM mang trạng thái theo
    vị trí nên phát được nhiều ký tự từ cùng một vùng token.

    LayerNorm đầu vào cần vì token thô có outlier cỡ 1e4-1e5.
    """

    def __init__(self, cfg, in_dim: int = None):
        super().__init__()
        if cfg.rec_head.type != "ctc":
            raise NotImplementedError("rec_head.type='attention' chưa được cài trong notebook 02; dùng 'ctc'.")
        in_dim = in_dim or cfg.enhancer.d_model
        rc = cfg.rec_head
        self.encoder_type = getattr(rc, "encoder", "linear")
        self.norm = nn.LayerNorm(in_dim)
        if self.encoder_type == "bilstm":
            self.proj = nn.Linear(in_dim, rc.proj_dim)
            self.rnn = nn.LSTM(rc.proj_dim, rc.lstm_hidden, num_layers=rc.lstm_layers, batch_first=True,
                               bidirectional=True)
            self.fc = nn.Linear(2 * rc.lstm_hidden, NUM_CLASSES)
        elif self.encoder_type == "linear":
            self.fc = nn.Linear(in_dim, NUM_CLASSES)
        else:
            raise ValueError(f"rec_head.encoder không hợp lệ: {self.encoder_type!r} (chọn 'bilstm' hoặc 'linear')")
        self.ctc = nn.CTCLoss(blank=BLANK_ID, zero_infinity=True)

    def forward(self, seqs: torch.Tensor) -> torch.Tensor:
        """``(W, T, D) -> log_probs (W, T, C)``."""
        x = self.norm(seqs)
        if self.encoder_type == "bilstm":
            x, _ = self.rnn(self.proj(x))
        return F.log_softmax(self.fc(x), dim=-1)

    def loss(self, log_probs: torch.Tensor, targets: Sequence[Sequence[int]]) -> torch.Tensor:
        w, t, _ = log_probs.shape
        flat = torch.tensor([i for tg in targets for i in tg], dtype=torch.long)
        lens = torch.tensor([len(tg) for tg in targets], dtype=torch.long)
        inp = torch.full((w,), t, dtype=torch.long)
        return self.ctc(log_probs.transpose(0, 1), flat, inp, lens)


def greedy_ctc_decode(log_probs: torch.Tensor) -> List[str]:
    """argmax từng bước -> gộp ký tự lặp liền kề -> bỏ blank (và eos/pad, không bao giờ là nhãn) -> chuỗi."""
    best = log_probs.argmax(dim=-1).tolist()
    out = []
    for row in best:
        ids, prev = [], None
        for i in row:
            if i != prev and i not in (BLANK_ID, EOS_ID, PAD_ID):
                ids.append(i)
            prev = i
        out.append(decode(ids))
    return out


# ----------------------------------------------------------------------------- PSU (chỉ train)
class _CA(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        self.net = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, max(c // r, 4), 1), nn.ReLU(inplace=True),
                                 nn.Conv2d(max(c // r, 4), c, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.net(x)


class _RCAB(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True),
                                  nn.Conv2d(c, c, 3, padding=1), _CA(c))

    def forward(self, x):
        return x + self.body(x)


class _RG(nn.Module):
    def __init__(self, c, n_rcab):
        super().__init__()
        self.body = nn.Sequential(*[_RCAB(c) for _ in range(n_rcab)], nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class PSU(nn.Module):
    """Pluggable Super-resolution Unit rút gọn (RCAN): lưới token ROI ``(h, w, 2048)`` -> ảnh ``(3, s*h, s*w)`` trong [0,1].

    conv1x1(2048->64) -> n_rg x Residual Group (n_rcab x RCAB, channel attention) -> conv -> log2(s) tầng
    (conv 64->256 + PixelShuffle(2)) -> conv 3 kênh -> sigmoid. Chỉ dùng khi train; bỏ khi inference.
    """

    def __init__(self, cfg):
        super().__init__()
        p = cfg.psu
        if p.scale & (p.scale - 1) or p.scale < 2:
            raise ValueError("psu.scale phải là lũy thừa của 2 (>=2)")
        c = p.n_feats
        self.scale = p.scale
        self.norm = nn.LayerNorm(cfg.enhancer.d_model)   # token thô có outlier ~1e4-1e5
        self.head = nn.Conv2d(cfg.enhancer.d_model, c, 1)
        self.body = nn.Sequential(*[_RG(c, p.n_rcab) for _ in range(p.n_rg)], nn.Conv2d(c, c, 3, padding=1))
        ups = []
        for _ in range(int(math.log2(p.scale))):
            ups += [nn.Conv2d(c, 4 * c, 3, padding=1), nn.PixelShuffle(2)]
        self.up = nn.Sequential(*ups, nn.Conv2d(c, 3, 3, padding=1))

    def forward(self, tokens: torch.Tensor, merged_hw: Tuple[int, int]) -> torch.Tensor:
        h, w = merged_hw
        x = self.head(self.norm(tokens).t().reshape(1, -1, h, w))
        x = x + self.body(x)
        return torch.sigmoid(self.up(x))[0]
