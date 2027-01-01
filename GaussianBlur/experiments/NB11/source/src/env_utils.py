"""Đo và log môi trường Kaggle. Import an toàn khi không có torch/transformers."""
import os
import shutil
import time
from typing import Any, Dict

try:  # guard: có thể không cài local
    import torch  # type: ignore
except Exception:  # pragma: no cover
    torch = None

try:
    import transformers  # type: ignore
except Exception:  # pragma: no cover
    transformers = None

# Kaggle: giới hạn session GPU thường là 9 giờ (12 giờ với CPU). Đây là giá trị tham chiếu;
# thời gian đã chạy được đo thực tế từ lúc import module.
KAGGLE_SESSION_LIMIT_HOURS_GPU = 9.0
_START_TIME = time.time()


def _disk_free_gb(path: str) -> float:
    for p in (path, os.getcwd()):
        try:
            return shutil.disk_usage(p).free / 1024 ** 3
        except Exception:
            continue
    return float("nan")


def log_environment(work_root: str = "/kaggle/working", verbose: bool = True) -> Dict[str, Any]:
    """Ghi GPU, CUDA, PyTorch, Transformers, đĩa trống, giới hạn session Kaggle."""
    info: Dict[str, Any] = {
        "torch": getattr(torch, "__version__", None),
        "transformers": getattr(transformers, "__version__", None),
        "cuda_available": False,
        "cuda_version": None,
        "gpus": [],
        "disk_free_gb": round(_disk_free_gb(work_root), 2),
        "kaggle_session_limit_hours": KAGGLE_SESSION_LIMIT_HOURS_GPU,
        "session_elapsed_hours": round((time.time() - _START_TIME) / 3600, 3),
        "is_kaggle": os.path.exists("/kaggle"),
    }
    if torch is not None:
        try:
            info["cuda_available"] = bool(torch.cuda.is_available())
            info["cuda_version"] = torch.version.cuda
            if info["cuda_available"]:
                for i in range(torch.cuda.device_count()):
                    p = torch.cuda.get_device_properties(i)
                    info["gpus"].append({
                        "index": i,
                        "name": p.name,
                        "total_gb": round(p.total_memory / 1024 ** 3, 2),
                        "capability": f"{p.major}.{p.minor}",
                        "bf16_supported": bool(torch.cuda.is_bf16_supported()) if i == 0 else None,
                    })
        except Exception as e:  # pragma: no cover
            info["gpu_error"] = repr(e)
    if verbose:
        for k, v in info.items():
            print(f"{k}: {v}")
    return info


def assert_gpu_memory(required_gb: float, device: int = 0) -> None:
    """Báo lỗi nếu bộ nhớ GPU khả dụng < required_gb; thông báo nêu cả hai mức."""
    if torch is None or not torch.cuda.is_available():
        raise RuntimeError(
            f"Cần {required_gb:.2f} GB bộ nhớ GPU nhưng không có GPU CUDA khả dụng (available = 0.00 GB)."
        )
    free_b, _total_b = torch.cuda.mem_get_info(device)
    available_gb = free_b / 1024 ** 3
    if available_gb < required_gb:
        raise RuntimeError(
            f"Không đủ bộ nhớ GPU {device}: required = {required_gb:.2f} GB, "
            f"available = {available_gb:.2f} GB."
        )
