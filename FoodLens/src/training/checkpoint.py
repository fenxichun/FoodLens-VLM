"""Checkpoint 保存/恢复。

矩池云实例释放会清空 ``/home``（开题报告 6 的持久化规定），所以：

* 保存的内容必须自包含——``model/optimizer/scheduler`` 状态 + epoch/step + 最佳指标 + RNG 状态；
* ``last.pt`` 每 N 步覆盖写，``best.pt`` 只在监控指标改进时写；
* 恢复走 ``--resume``，默认优先找 ``last.pt``。

RNG 状态一并存盘，是为了让“断点续训”与“一次跑完”得到可比的结果（报告 5.7 的可复现要求）。
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import torch
from torch import nn
from torch.optim import Optimizer

from ..utils.config import Config, save_yaml
from ..utils.seed import capture_rng_state, restore_rng_state

__all__ = [
    "CheckpointManager",
    "load_checkpoint",
    "resolve_resume_path",
    "save_checkpoint",
]

LOGGER = logging.getLogger("foodlens.training.checkpoint")

LAST_NAME = "last.pt"
BEST_NAME = "best.pt"


def _atomic_save(payload: Mapping[str, Any], path: Path) -> Path:
    """先写临时文件再改名，避免训练被中断后留下半个 checkpoint。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    os.replace(temporary, path)
    return path


def save_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    scheduler: Optional[Any] = None,
    epoch: int = 0,
    global_step: int = 0,
    best_score: Optional[float] = None,
    config: Optional[Any] = None,
    metrics: Optional[Mapping[str, Any]] = None,
    extra: Optional[Mapping[str, Any]] = None,
    save_rng: bool = True,
) -> Path:
    """保存一个自包含 checkpoint，返回落盘路径。"""
    target = Path(path)
    payload: Dict[str, Any] = {
        "format_version": 1,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_score": None if best_score is None else float(best_score),
        "model_state": model.state_dict(),
        "metrics": dict(metrics or {}),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    if config is not None:
        payload["config"] = config.to_dict() if isinstance(config, Config) else dict(config)
    if extra:
        payload.update(dict(extra))
    if save_rng:
        payload["rng_state"] = capture_rng_state()
    _atomic_save(payload, target)
    LOGGER.info("checkpoint 已保存: %s（epoch=%d, step=%d）", target, epoch, global_step)
    return target


def load_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    scheduler: Optional[Any] = None,
    map_location: Union[str, torch.device] = "cpu",
    strict: bool = True,
    restore_rng: bool = False,
) -> Dict[str, Any]:
    """加载 checkpoint 并把状态注入 model/optimizer/scheduler。

    两种输入格式都接受：
    * 本工程 ``save_checkpoint`` 产出的自包含外壳（要求有 ``model_state`` 键）；
    * 交付包里的裸 ``state_dict``（全部值为张量），视为纯权重、元信息为 None。

    返回原始 payload（去掉模型权重，避免调用方误用旧权重）。只会填 model 的权重；
    optimizer / scheduler 在裸 state_dict 下自然不动。
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {source}")
    # torch 2.6+ 默认 weights_only=True，而 RNG 状态里有 numpy 结构，必须显式关闭
    payload = torch.load(source, map_location=map_location, weights_only=False)

    # 交付包里的 checkpoint_light/*_model_state.pt 是「裸 state_dict」——
    # torch.save(model.state_dict()) 的直接产物，键就是参数名，没有 model_state / epoch 这层外壳。
    # 这里给一条显式兜底，让单图推理能直接吃交付权重；判据收紧到「非空 + 全部值为 Tensor」，
    # 免得把任意 dict 当成权重静默加载。
    if (
        isinstance(payload, Mapping)
        and "model_state" not in payload
        and payload
        and all(isinstance(value, torch.Tensor) for value in payload.values())
    ):
        model.load_state_dict(payload, strict=strict)
        LOGGER.info(
            "checkpoint 已加载（裸 state_dict，无训练元信息）: %s（%d 个张量）", source, len(payload)
        )
        return {
            "path": str(source),
            "format": "raw_state_dict",
            "num_tensors": len(payload),
            "epoch": None,
            "global_step": None,
            "best_score": None,
        }

    if "model_state" not in payload:
        raise KeyError(f"{source} 不是本工程的 checkpoint（缺少 model_state）")

    model.load_state_dict(payload["model_state"], strict=strict)
    if optimizer is not None and "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
    if scheduler is not None and "scheduler_state" in payload:
        scheduler.load_state_dict(payload["scheduler_state"])
    if restore_rng:
        restore_rng_state(payload.get("rng_state"))

    meta = {key: value for key, value in payload.items() if not key.endswith("_state")}
    meta["path"] = str(source)
    LOGGER.info(
        "checkpoint 已加载: %s（epoch=%s, step=%s, best=%s）",
        source,
        meta.get("epoch"),
        meta.get("global_step"),
        meta.get("best_score"),
    )
    return meta


def resolve_resume_path(value: Optional[Union[str, Path, bool]]) -> Optional[Path]:
    """把 ``--resume`` 的取值标准化为具体文件路径。

    支持：None/False（不恢复）、目录（找 ``last.pt``）、文件（直接用）。
    """
    if value in (None, False, "", "none", "None"):
        return None
    path = Path(str(value))
    if path.is_dir():
        candidate = path / LAST_NAME
        if not candidate.is_file():
            raise FileNotFoundError(f"目录里没有 {LAST_NAME}: {path}")
        return candidate
    if not path.is_file():
        raise FileNotFoundError(f"恢复路径不存在: {path}")
    return path


@dataclass
class CheckpointManager:
    """负责 ``last.pt`` / ``best.pt`` 的落盘节奏与最佳指标跟踪。

    Parameters
    ----------
    directory:
        保存目录，通常是 ``checkpoints/<task>/<run_name>``。
    monitor:
        监控的指标名（来自验证指标字典）。
    mode:
        ``"max"``（如 SPICE / F1）或 ``"min"``（如 MAE / loss）。
    save_every_steps:
        每多少步覆盖写 ``last.pt``；<=0 表示只在 epoch 末保存。
    """

    directory: Path
    monitor: str = "score"
    mode: str = "max"
    save_every_steps: int = 200
    best_score: Optional[float] = None
    config: Optional[Any] = None
    run_name: str = ""
    history: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self.directory = Path(self.directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if self.mode not in {"max", "min"}:
            raise ValueError(f"mode 只能是 max/min，收到 {self.mode!r}")

    # -- 路径 ------------------------------------------------------------- #
    @property
    def last_path(self) -> Path:
        return self.directory / LAST_NAME

    @property
    def best_path(self) -> Path:
        return self.directory / BEST_NAME

    # -- 比较 ------------------------------------------------------------- #
    def is_better(self, score: Optional[float]) -> bool:
        """当前分数是否优于历史最佳（None 视为不可比较）。"""
        if score is None:
            return False
        if self.best_score is None:
            return True
        return score > self.best_score if self.mode == "max" else score < self.best_score

    # -- 保存 ------------------------------------------------------------- #
    def save(
        self,
        model: nn.Module,
        optimizer: Optional[Optimizer],
        scheduler: Optional[Any],
        epoch: int,
        global_step: int,
        metrics: Optional[Mapping[str, Any]] = None,
        also_best: bool = False,
    ) -> None:
        """写 ``last.pt``；``also_best`` 为真时额外写 ``best.pt``。"""
        payload_metrics = dict(metrics or {})
        save_checkpoint(
            self.last_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            global_step=global_step,
            best_score=self.best_score,
            config=self.config,
            metrics=payload_metrics,
        )
        if also_best:
            save_checkpoint(
                self.best_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                global_step=global_step,
                best_score=self.best_score,
                config=self.config,
                metrics=payload_metrics,
            )

    def on_epoch_end(
        self,
        model: nn.Module,
        optimizer: Optional[Optimizer],
        scheduler: Optional[Any],
        epoch: int,
        global_step: int,
        metrics: Mapping[str, Any],
    ) -> bool:
        """epoch 末统一处理：写 last、按监控指标更新 best、归档指标与配置。"""
        score = metrics.get(self.monitor)
        improved = self.is_better(score if isinstance(score, (int, float)) else None)
        if improved and isinstance(score, (int, float)):
            self.best_score = float(score)
        self.save(
            model,
            optimizer,
            scheduler,
            epoch=epoch,
            global_step=global_step,
            metrics=metrics,
            also_best=improved,
        )
        record = {"epoch": epoch, "global_step": global_step, **dict(metrics)}
        self.history.append(record)
        self.dump_history()
        return improved

    def should_save_step(self, global_step: int) -> bool:
        """是否到了按步保存的时机。"""
        return self.save_every_steps > 0 and global_step > 0 and global_step % self.save_every_steps == 0

    # -- 归档 ------------------------------------------------------------- #
    def dump_history(self) -> Path:
        """把逐 epoch 指标写成 JSON，供画收敛曲线（不依赖 tensorboard）。"""
        target = self.directory / "history.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            json.dump(self.history, handle, ensure_ascii=False, indent=2)
        return target

    def dump_config(self) -> Optional[Path]:
        """把实际生效的配置复制到 checkpoint 目录（复现实验用）。"""
        if self.config is None:
            return None
        data = self.config.to_dict() if isinstance(self.config, Config) else dict(self.config)
        return save_yaml(data, self.directory / "config.yaml")
