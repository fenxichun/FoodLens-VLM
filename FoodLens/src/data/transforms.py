"""图像变换（train / eval 两套），全部参数来自 YAML。

设计要点：

* 不用 ``RandomResizedCrop`` 的默认极端裁剪——食物图像是“整盘”构图，
  裁掉一半盘子会改变食材集合，与标签语义冲突，因此缩放裁剪范围收紧到 [0.7, 1.0]。
* 归一化统计量可配置，默认 ImageNet（因为编码器用 ImageNet 预训练权重）。
* 448 分辨率消融（E3）只需改 ``image_size``，不需要动代码。
"""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor

try:  # torchvision 缺失时给出可读错误，而不是 ImportError 栈
    from torchvision import transforms as T
    from torchvision.transforms import InterpolationMode

    _TORCHVISION_AVAILABLE = True
except ImportError:  # pragma: no cover - 取决于环境
    T = None  # type: ignore[assignment]
    InterpolationMode = None  # type: ignore[assignment]
    _TORCHVISION_AVAILABLE = False

__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "build_transforms",
    "denormalize",
    "resolve_image_size",
]

#: ImageNet 归一化统计量（编码器用 ImageNet 预训练权重，必须一致）
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def _as_pair(value: Any, default: int) -> Tuple[int, int]:
    """配置里的 size 可能是 int、[h, w] 或 None，统一成 (h, w)。"""
    if value is None:
        return (default, default)
    if isinstance(value, int):
        return (value, value)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (int(value[0]), int(value[1]))
    raise ValueError(f"无法解析的图像尺寸配置: {value!r}")


def resolve_image_size(config: Optional[Mapping[str, Any]] = None, default: int = 224) -> int:
    """从配置里取单值图像边长（正方形），供模型与数据集共用。"""
    if not config:
        return default
    size = config.get("image_size", default)
    if isinstance(size, (list, tuple)):
        return int(size[0])
    return int(size)


def build_transforms(
    config: Optional[Mapping[str, Any]] = None,
    train: bool = True,
    image_size: Optional[int] = None,
) -> "T.Compose":
    """构建 torchvision 变换管线。

    Parameters
    ----------
    config:
        ``configs/data/*.yaml`` 的 ``transforms`` 段（可为 None，走默认值）。
    train:
        True 走增广版本，False 走确定性版本（验证/测试/推理必须用 False）。
    image_size:
        覆盖配置中的 ``image_size``（E3 的 448 消融用）。
    """
    if not _TORCHVISION_AVAILABLE:  # pragma: no cover
        raise ImportError("缺少 torchvision，请先安装：pip install torchvision")

    cfg: Mapping[str, Any] = config or {}
    aug: Mapping[str, Any] = cfg.get("augment", {}) if isinstance(cfg.get("augment", {}), Mapping) else {}
    size = int(image_size) if image_size is not None else _as_pair(cfg.get("image_size"), 224)
    size_pair = (size, size) if isinstance(size, int) else size

    mean: Sequence[float] = cfg.get("mean", IMAGENET_MEAN)  # type: ignore[assignment]
    std: Sequence[float] = cfg.get("std", IMAGENET_STD)  # type: ignore[assignment]

    ops: List[Any] = []
    if train:
        ops.append(
            T.RandomResizedCrop(
                size_pair,
                scale=(float(aug.get("min_scale", 0.70)), float(aug.get("max_scale", 1.0))),
                ratio=(3.0 / 4.0, 4.0 / 3.0),
                interpolation=InterpolationMode.BICUBIC,
            )
        )
        if aug.get("hflip", True):
            ops.append(T.RandomHorizontalFlip(p=float(aug.get("hflip_p", 0.5))))
        if float(aug.get("rotation_degrees", 0.0)) > 0:
            ops.append(T.RandomRotation(float(aug["rotation_degrees"])))
        jitter = aug.get("color_jitter")
        if jitter:
            ops.append(
                T.ColorJitter(
                    brightness=float(jitter.get("brightness", 0.0)),
                    contrast=float(jitter.get("contrast", 0.0)),
                    saturation=float(jitter.get("saturation", 0.0)),
                    hue=float(jitter.get("hue", 0.0)),
                )
            )
    else:
        ops.append(T.Resize(int(size_pair[0] / 0.875), interpolation=InterpolationMode.BICUBIC))
        ops.append(T.CenterCrop(size_pair))

    ops.append(T.ToTensor())
    ops.append(T.Normalize(mean=list(mean), std=list(std)))
    return T.Compose(ops)


def denormalize(image: Tensor, mean: Sequence[float] = IMAGENET_MEAN, std: Sequence[float] = IMAGENET_STD) -> Tensor:
    """反归一化回 [0, 1]，用于抽样可视化目检（风险表里的“抽样可视化”手段）。"""
    if image.dim() == 3:
        image = image.unsqueeze(0)
    mean_t = torch.tensor(mean, dtype=image.dtype, device=image.device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=image.dtype, device=image.device).view(1, 3, 1, 1)
    return (image * std_t + mean_t).clamp(0.0, 1.0)
