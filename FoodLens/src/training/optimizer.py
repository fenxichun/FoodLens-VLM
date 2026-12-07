"""优化器与学习率调度器构建（全部参数来自 YAML）。

两个实现细节值得说明：

* **参数分组**：bias 与归一化层权重不做 weight decay。对 ResNet 类骨干这是标准做法，
  对 LoRA 也有意义（LoRA 的 A/B 矩阵通常都不衰减，交给 ``lora_trainer`` 单独处理）。
* **warmup + cosine** 用 ``LambdaLR`` 实现，按 step 更新；总步数在训练脚本里由
  ``len(loader) * epochs / grad_accum`` 算出后传入，不用 epoch 级调度。
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler, ReduceLROnPlateau

__all__ = [
    "build_optimizer",
    "build_scheduler",
    "count_parameters",
    "describe_optimizer",
    "split_decay_params",
]

LOGGER = logging.getLogger("foodlens.training.optimizer")

_NO_DECAY_SUFFIXES: Tuple[str, ...] = ("bias", "norm.weight", "norm.bias", "ln.weight", "ln.bias")


def _should_skip_decay(name: str, parameter: nn.Parameter) -> bool:
    if parameter.ndim <= 1:
        return True
    return any(name.endswith(suffix) for suffix in _NO_DECAY_SUFFIXES)


def split_decay_params(
    model: nn.Module, weight_decay: float
) -> List[Dict[str, Any]]:
    """按“是否衰减”把参数分成两组；无参数的组会被省略。"""
    decay: List[nn.Parameter] = []
    no_decay: List[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (no_decay if _should_skip_decay(name, parameter) else decay).append(parameter)

    groups: List[Dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def _section(config: Any, key: str, default: Optional[Mapping[str, Any]] = None) -> Mapping[str, Any]:
    """从 Config 或 dict 中取一个子段。"""
    if config is None:
        return default or {}
    if hasattr(config, "get_path"):
        value = config.get_path(key, default or {})
    elif isinstance(config, Mapping):
        value = config.get(key, default or {})
    else:
        value = default or {}
    return value or {}


def build_optimizer(
    model: nn.Module,
    config: Any,
    lr_scale: float = 1.0,
) -> Optimizer:
    """按配置构建优化器。

    支持 ``{"name": "adamw", "lr": 1e-4, "weight_decay": 0.01, "betas": [0.9, 0.999]}``。
    ``lr_scale`` 用于给不同参数组设不同学习率（例如骨干 0.1×，头部 1×）。
    """
    section = _section(config, "optimizer", {"name": "adamw", "lr": 1e-4, "weight_decay": 0.01})
    name = str(section.get("name", "adamw")).lower()
    lr = float(section.get("lr", 1e-4)) * float(lr_scale)
    weight_decay = float(section.get("weight_decay", 0.01))
    betas_raw = section.get("betas", [0.9, 0.999])
    betas = (float(betas_raw[0]), float(betas_raw[1]))
    groups = split_decay_params(model, weight_decay)
    if not groups:
        raise ValueError("模型没有可训练参数，检查是否全部 requires_grad=False")

    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr, betas=betas)
    if name == "adam":
        return torch.optim.Adam(groups, lr=lr, betas=betas)
    if name == "sgd":
        return torch.optim.SGD(
            groups,
            lr=lr,
            momentum=float(section.get("momentum", 0.9)),
            nesterov=bool(section.get("nesterov", False)),
        )
    raise ValueError(f"未知优化器: {name!r}（支持 adamw / adam / sgd）")


def _warmup_cosine(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    """线性 warmup 到 1，再余弦退火到 ``min_ratio``。"""
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))
    progress = (step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def build_scheduler(
    optimizer: Optimizer,
    config: Any,
    total_steps: Optional[int] = None,
) -> Optional[LRScheduler]:
    """按配置构建调度器。

    ``{"name": "cosine", "warmup_ratio": 0.03, "min_lr_ratio": 0.0}``；
    也支持 ``"step"``（``step_size`` / ``gamma``）与 ``"plateau"``。
    """
    section = _section(config, "scheduler", {"name": "cosine"})
    name = str(section.get("name", "cosine")).lower()
    if name in {"none", "constant", ""}:
        return None

    if name == "cosine":
        if total_steps is None or total_steps <= 0:
            raise ValueError("cosine 调度需要 total_steps（由训练脚本按 epoch × steps 计算）")
        ratio = float(section.get("warmup_ratio", 0.03))
        warmup_steps = int(round(total_steps * ratio)) if ratio > 0 else 0
        min_ratio = float(section.get("min_lr_ratio", 0.0))
        return LambdaLR(
            optimizer,
            lr_lambda=lambda step: _warmup_cosine(step, total_steps, warmup_steps, min_ratio),
        )
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(section.get("step_size", 10)),
            gamma=float(section.get("gamma", 0.1)),
        )
    if name == "plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode=str(section.get("mode", "min")),
            factor=float(section.get("factor", 0.5)),
            patience=int(section.get("patience", 5)),
        )
    raise ValueError(f"未知调度器: {name!r}（支持 cosine / step / plateau / none）")


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """统计参数量；LoRA 实验需要同时看“可训练占比”。"""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {
        "total": int(total),
        "trainable": int(trainable),
        "trainable_ratio": round(trainable / total, 6) if total else 0.0,
    }


def describe_optimizer(optimizer: Optimizer) -> Dict[str, Any]:
    """给日志用的优化器摘要（各参数组的学习率与参数量）。"""
    groups: List[Dict[str, Any]] = []
    for index, group in enumerate(optimizer.param_groups):
        groups.append(
            {
                "group": index,
                "lr": group.get("lr"),
                "weight_decay": group.get("weight_decay"),
                "num_tensors": len(group.get("params", [])),
                "num_params": int(sum(p.numel() for p in group.get("params", []))),
            }
        )
    return {"class": optimizer.__class__.__name__, "groups": groups}
