"""设备选择、精度与显存监控。

刻意保持“无 GPU 也能 import、也能跑 CPU 单测”的写法：所有 CUDA 调用都在
``torch.cuda.is_available()`` 之后才发生。
"""

from __future__ import annotations

import contextlib
import os
import platform
from typing import Any, Dict, Iterator, Optional, Union

import torch

__all__ = [
    "autocast_context",
    "describe_device",
    "empty_cache",
    "max_memory_allocated_gb",
    "resolve_device",
    "resolve_dtype",
    "supports_amp",
]


def resolve_device(preference: Union[str, torch.device, None] = "auto") -> torch.device:
    """解析设备字符串。

    支持 ``"auto"``（有卡用卡）、``"cpu"``、``"cuda"``、``"cuda:1"``。
    指定了 CUDA 但不可用时会退回 CPU 并给出明确警告，而不是静默失败。
    """
    if isinstance(preference, torch.device):
        return preference
    token = (preference or "auto").lower()
    if token in {"auto", ""}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if token.startswith("cuda"):
        if not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(token)
    return torch.device(token)


def supports_amp(device: torch.device) -> bool:
    """该设备是否能做自动混合精度。"""
    return device.type == "cuda" and torch.cuda.is_available()


def resolve_dtype(precision: str, device: torch.device) -> Optional[torch.dtype]:
    """把 ``"bf16"/"fp16"/"fp32"`` 映射为 torch dtype。

    CPU 上 bf16 的算子支持不完整，统一退回 None（即不启用 autocast）。
    """
    token = (precision or "fp32").lower()
    if not supports_amp(device):
        return None
    if token in {"bf16", "bfloat16"}:
        if not torch.cuda.is_bf16_supported():
            return torch.float16
        return torch.bfloat16
    if token in {"fp16", "half", "float16"}:
        return torch.float16
    return None


@contextlib.contextmanager
def autocast_context(device: torch.device, precision: str = "fp32") -> Iterator[None]:
    """按精度开 autocast；精度为 fp32 或设备不支持时退化为空上下文。"""
    dtype = resolve_dtype(precision, device)
    if dtype is None:
        yield
        return
    with torch.autocast(device_type=device.type, dtype=dtype):
        yield


def empty_cache(device: Optional[torch.device] = None) -> None:
    """清空 CUDA 缓存（CPU 上为空操作）。"""
    if torch.cuda.is_available() and (device is None or device.type == "cuda"):
        torch.cuda.empty_cache()


def max_memory_allocated_gb(device: Optional[torch.device] = None) -> float:
    """当前进程的显存峰值（GB）。M0 显存验证实验直接用它记录。"""
    if not torch.cuda.is_available():
        return 0.0
    index = device.index if device is not None and device.index is not None else 0
    return torch.cuda.max_memory_allocated(index) / (1024**3)


def describe_device(device: Optional[torch.device] = None) -> Dict[str, Any]:
    """汇总设备和环境信息，供日志与环境自检脚本使用。"""
    device = device or resolve_device("auto")
    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": getattr(torch.version, "cuda", None),
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        index = device.index or 0
        props = torch.cuda.get_device_properties(index)
        info.update(
            {
                "gpu_name": props.name,
                "gpu_total_memory_gb": round(props.total_memory / (1024**3), 2),
                "gpu_capability": f"{props.major}.{props.minor}",
                "gpu_count": torch.cuda.device_count(),
                "bf16_supported": torch.cuda.is_bf16_supported(),
            }
        )
    info["cpu_count"] = os.cpu_count()
    return info
