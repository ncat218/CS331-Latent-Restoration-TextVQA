"""Central_Config cho PlugNet-inspired adaptation (TextVQA blurred, Kaggle 2xT4, FP16).

Chỉ chứa hằng số/mặc định. Không import torch/transformers.
Không BF16, không FlashAttention-2, không đường dẫn H200, không credential.
"""
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List


@dataclass
class PathsConfig:
    input_root: str = "/kaggle/input"
    work_root: str = "/kaggle/working"


@dataclass
class DecodingConfig:
    do_sample: bool = False
    num_beams: int = 1
    max_new_tokens: int = 32


@dataclass
class EnhancerConfig:
    d_model: int = 2048          # out_hidden_size của Merger (verify ở Architecture_Inspection)
    d_hidden: int = 512          # chiều trong của Enhancer (~13M tham số)
    n_layers: int = 2            # (không dùng: Enhancer cố định = 1 conv depthwise + MLP 2 lớp)
    level_dim: int = 5120        # 4 x 1280: 4 patch của một ô merge 2x2 ghép lại (đúng đầu vào Merger)
    conv_kernel: int = 3         # depthwise conv trên lưới token ROI (giữ bố cục không gian)
    gate_init: float = 0.1       # khác 0 để tránh kẹt identity
    # Trần cho độ thay đổi mỗi token: ‖out − in‖ ≤ max_rel_update · ‖in‖. Lý do: head và PSU có LayerNorm ở đầu vào nên
    # loss KHÔNG phụ thuộc độ lớn output -> Enhancer trôi tự do (Gate_3 lần 2 trên Kaggle: median ‖out−in‖/‖in‖ = 49).
    # Token lệch xa như vậy sẽ lạ với language model frozen ở notebook 03. None = tắt trần.
    max_rel_update: float = 0.5
    position: str = "after_merger"  # "after_merger" | "before_merger" (chốt sau inspection)


@dataclass
class RecHeadConfig:
    type: str = "ctc"            # "ctc" | "attention" (attention: chưa cài, xem notebook 02)
    max_len: int = 64
    seq_len: int = 32            # T: độ dài chuỗi sau khi nội suy theo trục x, đưa vào CTC
    max_label_len: int = 20      # từ dài hơn bị bỏ (và đếm)
    # Bộ mã hoá chuỗi trước lớp phân loại CTC. "bilstm" = kế thừa PlugNet (BiLSTM 2 lớp, 256 hidden).
    # "linear" = bản cũ (Gate_3 lần 1 FAIL: một lớp Linear trên chuỗi nội suy không tách được nhiều ký tự / token).
    encoder: str = "bilstm"
    proj_dim: int = 256          # LayerNorm(2048) -> Linear(2048, proj_dim) trước BiLSTM
    lstm_hidden: int = 256       # mỗi chiều
    lstm_layers: int = 2


@dataclass
class PSUConfig:
    enabled: bool = True
    scale: int = 8               # 1 token ROI (28 px) -> 8x8 pixel đích (3 tầng PixelShuffle x2)
    n_rg: int = 2
    n_rcab: int = 2
    n_feats: int = 64
    # lr riêng cho PSU (bài RCAN dùng 1e-4). Lần train 2 trên Kaggle: PSU dùng lr chung 1e-3 và bị "nổ" ở ~step 250
    # (L1 0.25 -> 0.5, ảnh ra bão hoà 0/1 thành hoa văn lặp lại, không liên quan ảnh vào).
    lr: float = 1e-4


@dataclass
class LossWeights:
    rec: float = 1.0
    sr: float = 0.01             # lambda theo bài báo; quét {0.01, 0.1}


@dataclass
class TrainConfig:
    batch_size: int = 2
    grad_accum: int = 4
    effective_bs: int = 8                   # = batch_size * grad_accum
    lr: float = 1e-3                        # lần 1 dùng 3e-4: cả 3 head kẹt ở pha "chỉ đoán blank" (loss ~4.3, CER holdout 1.0
                                            # ở step 250). Chẩn đoán Gate_3 trên Kaggle: head BiLSTM thoát pha đó với lr 1e-3.
    weight_decay: float = 0.01
    warmup_steps: int = 100
    grad_clip: float = 1.0
    max_steps: int = 3000                   # trần; ngân sách thật chọn sau khi đo throughput
    time_budget_h: float = 3.5              # ngân sách mặc định (1 T4); có probe_clean ~9 s/step -> ~1400 step (> mốc dừng 1000)
    # Quy tắc dừng đặt TRƯỚC khi train (lần 3): ở lần đánh giá holdout đầu tiên từ step này trở đi, nếu CER holdout của
    # probe_raw vẫn >= ngưỡng thì dừng (bộ đọc nhỏ không học đọc được -> chuyển thiết kế, không tốn thêm GPU).
    stop_rule_step: int = 1000
    stop_rule_raw_cer: float = 0.85
    # Cảnh báo sụp dự đoán: nếu dự đoán phổ biến nhất chiếm hơn tỉ lệ này trên holdout (lần 2: '1' cho hầu hết từ).
    collapse_top1_share: float = 0.3
    ckpt_every_steps: int = 200
    eval_every_steps: int = 250
    log_every_steps: int = 10
    holdout_n: int = 300                    # số crop holdout cố định
    use_probes: bool = True                 # probe_raw (head trên token mờ thô: recognizer baseline cho Gate_4)
    # probe_clean (cận trên) chạy vision THÊM một lần cho crop clean mỗi mẫu (~gấp đôi thời gian mỗi step: 9 s/step trên T4).
    # Lần 2 đã tắt để có thêm step -> mất đối chứng "blur có xoá thông tin không". Lần 3 bật lại.
    use_clean_probe: bool = True
    precision: str = "fp32"                 # Qwen vision + Enhancer/head/PSU đều FP32 (xem notebook 02)
    num_workers: int = 2
    attn_implementation: str = "sdpa"      # fallback "eager"
    attn_fallback: str = "eager"
    num_gpus: int = 1                       # mặc định 1 GPU


@dataclass
class GatesConfig:
    g1_vis_samples: int = 8
    g3_small_set_size: int = 32
    g3_max_steps: int = 1000                # dừng sớm khi đạt; chẩn đoán Kaggle: head BiLSTM cần ~400-600 step full batch
    g3_batch: int = 32                      # full batch (cả tập nhỏ mỗi step)
    g3_loss_drop: float = 0.5               # loss cuối <= 0.5 * loss đầu
    g3_identity_eps: float = 1e-3
    g3_cer_max: float = 0.15                # train CER (main) phải <= ngưỡng này
    g3_word_acc_min: float = 0.7            # train word accuracy (main) phải >= ngưỡng này
    g3_lr: float = 1e-3                     # lr riêng cho overfit tập nhỏ
    g3_log_every: int = 50
    g4_cer_margin: float = 0.0              # CER_enh phải < CER_base - margin
    overfit_cer_target: float = 0.2


@dataclass
class CachingConfig:
    enabled: bool = False
    est_bytes_per_token: int = 2048 * 2     # FP16, 2048-d


@dataclass
class SearchConfig:
    max_configs_to_try: int = 4
    stop_criteria: str = (
        "Dừng khi hết số cấu hình tối đa, hoặc không cải thiện holdout CER "
        "sau 2 cấu hình liên tiếp."
    )
    lambda_sweep: List[float] = field(default_factory=lambda: [0.01, 0.1])


@dataclass
class TrainDataConfig:
    """Phân phối 'contextual ROI crop' khớp ROI lúc eval (đo ở notebook 01: median ~15k px, p90 ~105k px)."""
    area_median_px: float = 15000.0
    area_p90_px: float = 105000.0
    aspect_sigma: float = 0.3                # log-aspect ngẫu nhiên của hộp ngữ cảnh
    min_chars: int = 2                       # từ hạt giống phải có >= 2 ký tự mã hoá được
    min_box_px: float = 4.0                  # cạnh nhỏ nhất của từ hạt giống (ảnh gốc)
    min_inside: float = 0.5                  # từ tính là "trong crop" nếu >= 50% diện tích nằm trong


@dataclass
class LLMReaderConfig:
    """Notebook 02b: reader = Qwen LLM frozen (cau hinh 4/4 cua ngan sach tim kiem). Moi nguong tien-dang-ky nam o day."""
    instruction: str = "Read all the text in the image."
    max_target_tokens: int = 64             # transcript cat o ranh gioi tu (tinh theo token Qwen)
    gen_margin: int = 8                     # max_new_tokens = max_target_tokens + gen_margin
    lr: float = 2e-4                        # Enhancer; chua tune
    weight_decay: float = 0.01
    warmup_steps: int = 50
    grad_clip: float = 1.0
    batch_size: int = 1                     # micro-batch (1 crop)
    grad_accum: int = 8                     # effective batch = 8 crop
    scaler_init: float = 4096.0             # GradScaler: backward di qua LM FP16
    grad_checkpointing: bool = False        # chi bat neu het VRAM (chi LM)
    time_budget_h: float = 3.0
    max_steps: int = 3000
    eval_every: int = 100
    ckpt_every: int = 50
    log_every: int = 10
    num_workers: int = 2
    holdout_n: int = 150
    primary_metric: str = "cer_crop"        # METRIC CHINH (Gate_0b, stop rule, best ckpt) = mean theo crop cua min(ed/len, 1).
                                            # Metric dat truoc ban dau = CER corpus (khong bi chan, vai crop chi phoi); doi SAU khi thay Gate_0b dau tien (xem 02b).
                                            # Khong anh huong llm_config_hash.
    min_restore_gap: float = 0.05           # Gate_0b: CER(raw) - CER(clean) >= gap va CI 95% khong chua 0
    stop_rule_step: int = 400               # lan danh gia holdout dau tien tu step nay
    stop_rule_min_gain: float = 0.01        # dung neu CER(main) > CER(raw) - min_gain
    gate3b_n: int = 16
    gate3b_max_steps: int = 200
    gate3b_check_every: int = 25
    gate3b_loss_drop: float = 0.5
    gate3b_cer_margin: float = 0.0          # CER(main) < CER(raw) - margin tren 16 crop
    identity_rel_tol: float = 1e-3          # Gate_2b: max |dlogit| / max |logit| tai vi tri target
    bootstrap_n: int = 2000
    throughput_steps: int = 10
PROMPT_TEMPLATE = (
    "{question}\nAnswer the question using a single word or phrase."
)


@dataclass
class Config:
    seed: int = 1337
    paths: PathsConfig = field(default_factory=PathsConfig)
    blur_radius: float = 2.0
    roi_expand_ratio: float = 0.20
    eval_cohort_size: int = 1000
    eval_cohort_fallback: int = 500
    prompt_template: str = PROMPT_TEMPLATE
    decoding: DecodingConfig = field(default_factory=DecodingConfig)
    vit_tap_levels: List[int] = field(default_factory=lambda: [7, 15, 23, 31])  # giả định, verify
    enhancer: EnhancerConfig = field(default_factory=EnhancerConfig)
    rec_head: RecHeadConfig = field(default_factory=RecHeadConfig)
    psu: PSUConfig = field(default_factory=PSUConfig)
    loss_weights: LossWeights = field(default_factory=LossWeights)
    train: TrainConfig = field(default_factory=TrainConfig)
    gates: GatesConfig = field(default_factory=GatesConfig)
    caching: CachingConfig = field(default_factory=CachingConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    data: TrainDataConfig = field(default_factory=TrainDataConfig)
    llm_reader: LLMReaderConfig = field(default_factory=LLMReaderConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def get_config() -> Config:
    """Trả về Central_Config mặc định."""
    return Config()
