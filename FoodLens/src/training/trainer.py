"""通用训练循环（任务无关）。

刻意把“模型前向 + 损失”抽成 ``step_fn(model, batch) -> (loss, metrics)``：

* 任务一（A/B1/B2）与任务二（三分支）复用同一个循环，训练逻辑只写一遍；
* 评测（验证集指标）通过 ``eval_fn(model) -> dict`` 注入，避免 Trainer 依赖具体指标库；
* 早停、AMP、梯度累积、梯度裁剪、按步存盘都在这里，脚本层只负责组装。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from ..utils.device import autocast_context, resolve_dtype
from .checkpoint import CheckpointManager

__all__ = ["StepFn", "TrainResult", "Trainer"]

#: ``(loss, metrics)``；metrics 会被累加求均值写进日志
StepFn = Callable[[nn.Module, Mapping[str, Any]], Tuple[Tensor, Mapping[str, float]]]


@dataclass
class TrainResult:
    """训练结果摘要。"""

    history: List[Dict[str, Any]] = field(default_factory=list)
    best_score: Optional[float] = None
    epochs_run: int = 0
    global_step: int = 0
    stopped_early: bool = False


class Trainer:
    """带 AMP / 梯度累积 / 早停 / 断点续训的训练循环。

    Parameters
    ----------
    model:
        待训练模型（已在 ``device`` 上）。
    step_fn:
        ``(model, batch) -> (loss, metrics)``。
    optimizer:
        优化器；None 表示只做前向（例如纯推理调试），此时不做参数更新。
    scheduler:
        step 级调度器（每优化步更新）。``ReduceLROnPlateau`` 这类 epoch 级调度器
        需要外部按 ``metrics`` 手动 step，本类不处理。
    grad_accum:
        梯度累积步数；等效 batch = batch_size × grad_accum。
    max_grad_norm:
        梯度裁剪阈值；None 表示不裁剪。
    """

    def __init__(
        self,
        model: nn.Module,
        step_fn: StepFn,
        device: torch.device,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        precision: str = "fp32",
        grad_accum: int = 1,
        max_grad_norm: Optional[float] = 1.0,
        log_every: int = 20,
        checkpoint_manager: Optional[CheckpointManager] = None,
        monitor: str = "score",
        mode: str = "max",
        patience: int = 0,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        if grad_accum < 1:
            raise ValueError("grad_accum 必须 >= 1")
        self.model = model
        self.step_fn = step_fn
        self.device = device
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.precision = precision
        self.grad_accum = int(grad_accum)
        self.max_grad_norm = max_grad_norm
        self.log_every = int(log_every)
        self.checkpoints = checkpoint_manager
        self.monitor = monitor
        self.mode = mode
        self.patience = int(patience)
        self.logger = logger or logging.getLogger("foodlens.train")

        dtype = resolve_dtype(self.precision, device)
        # 只有 fp16 需要 GradScaler；bf16 与 fp32 都不需要
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=True)
            if dtype is torch.float16 and device.type == "cuda"
            else None
        )
        self.global_step = 0
        self.best_score: Optional[float] = None
        self._epochs_without_improvement = 0

    # -- 单步 ------------------------------------------------------------- #
    def _run_batch(self, batch: Mapping[str, Any]) -> Tuple[Tensor, Dict[str, float], int]:
        """前向 + 损失，返回 (loss, 指标, 有效样本数)。"""
        loss, metrics = self.step_fn(self.model, batch)
        if not torch.is_tensor(loss):
            raise TypeError(f"step_fn 必须返回 Tensor 损失，收到 {type(loss).__name__}")
        if loss.dim() != 0:
            raise ValueError(f"损失必须是标量，收到形状 {tuple(loss.shape)}")
        if not torch.isfinite(loss):
            raise FloatingPointError(f"损失出现非有限值: {loss.item()}（先降 lr 或检查数据）")
        batch_size = 0
        images = batch.get("image")
        if torch.is_tensor(images):
            batch_size = int(images.shape[0])
        clean = {key: float(value) for key, value in (metrics or {}).items()}
        return loss, clean, batch_size

    # -- 训练一个 epoch --------------------------------------------------- #
    def train_epoch(self, loader: DataLoader, epoch: int, max_steps: Optional[int] = None) -> Dict[str, float]:
        """跑一个 epoch，返回该 epoch 的损失均值等指标。"""
        self.model.train()
        running: Dict[str, float] = {}
        count = 0
        started = time.time()
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(loader):
            if max_steps is not None and step >= max_steps:
                break
            batch = _to_device(batch, self.device)
            with autocast_context(self.device, self.precision):
                loss, metrics, batch_size = self._run_batch(batch)

            if self.optimizer is not None:
                scaled = loss / self.grad_accum
                if self.scaler is not None:
                    self.scaler.scale(scaled).backward()
                else:
                    scaled.backward()

                is_update_step = (step + 1) % self.grad_accum == 0
                if is_update_step:
                    if self.scaler is not None:
                        if self.max_grad_norm:
                            self.scaler.unscale_(self.optimizer)
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        if self.max_grad_norm:
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                        self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    if self.scheduler is not None:
                        self.scheduler.step()
                    self.global_step += 1
                    if self.checkpoints is not None and self.checkpoints.should_save_step(self.global_step):
                        self.checkpoints.save(
                            self.model,
                            self.optimizer,
                            self.scheduler,
                            epoch=epoch,
                            global_step=self.global_step,
                            metrics={"epoch": epoch, "loss": float(loss.detach().item())},
                        )

            metrics["loss"] = float(loss.detach().item())
            for key, value in metrics.items():
                running[key] = running.get(key, 0.0) + value * max(batch_size, 1)
            count += max(batch_size, 1)

            if self.log_every and (step + 1) % self.log_every == 0:
                lr = self.optimizer.param_groups[0]["lr"] if self.optimizer else 0.0
                self.logger.info(
                    "epoch %d | step %d/%d | loss %.4f | lr %.3e | %.1fs",
                    epoch,
                    step + 1,
                    len(loader),
                    metrics["loss"],
                    lr,
                    time.time() - started,
                )

        if count == 0:
            return {"loss": float("nan")}
        return {key: value / count for key, value in running.items()}

    # -- 完整训练 --------------------------------------------------------- #
    def fit(
        self,
        train_loader: DataLoader,
        epochs: int,
        eval_fn: Optional[Callable[[nn.Module], Mapping[str, Any]]] = None,
        start_epoch: int = 0,
        global_step: int = 0,
        max_steps_per_epoch: Optional[int] = None,
    ) -> TrainResult:
        """训练 ``epochs`` 轮；``eval_fn`` 给出验证指标时按 ``monitor`` 早停。"""
        self.global_step = int(global_step)
        result = TrainResult(global_step=self.global_step)
        if self.checkpoints is not None:
            self.checkpoints.dump_config()
            if self.checkpoints.best_score is not None:
                self.best_score = self.checkpoints.best_score
                self.monitor = self.checkpoints.monitor
                self.mode = self.checkpoints.mode

        for epoch in range(start_epoch, start_epoch + int(epochs)):
            epoch_metrics = self.train_epoch(train_loader, epoch, max_steps=max_steps_per_epoch)
            metrics: Dict[str, Any] = {"train": epoch_metrics}

            improved = False
            score_value: Optional[float] = None
            if eval_fn is not None:
                eval_metrics = dict(eval_fn(self.model))
                metrics["val"] = eval_metrics
                score = eval_metrics.get(self.monitor)
                if isinstance(score, (int, float)):
                    score_value = float(score)
                    metrics[self.monitor] = score_value

            # 最佳指标的"判定"只在一个地方做：CheckpointManager。
            # 若 Trainer 先自己更新 best_score 再交给 manager，manager 会认为"分数没变好"，
            # best.pt 永远不会落盘（这个 bug 已由 smoke 测试暴露）。
            if self.checkpoints is not None:
                self.checkpoints.best_score = self.best_score
                improved = self.checkpoints.on_epoch_end(
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    epoch=epoch,
                    global_step=self.global_step,
                    metrics={**epoch_metrics, **metrics.get("val", {}), "epoch": epoch},
                )
                self.best_score = self.checkpoints.best_score
            elif score_value is not None:
                improved = self.best_score is None or (
                    score_value > self.best_score if self.mode == "max" else score_value < self.best_score
                )
                if improved:
                    self.best_score = score_value

            if eval_fn is not None:
                if improved:
                    self._epochs_without_improvement = 0
                else:
                    self._epochs_without_improvement += 1
            self.logger.info(
                "epoch %d 完成 | train_loss %.4f | val %s",
                epoch,
                epoch_metrics.get("loss", float("nan")),
                {
                    key: round(float(value), 4)
                    for key, value in metrics.get("val", {}).items()
                    # 验证指标可能是嵌套字典（分桶/分层明细），日志只展示标量
                    if isinstance(value, (int, float))
                },
            )
            result.history.append(metrics)
            result.epochs_run += 1

            if self.patience > 0 and self._epochs_without_improvement >= self.patience:
                self.logger.warning("连续 %d 轮未改进（monitor=%s），提前停止", self.patience, self.monitor)
                result.stopped_early = True
                break

        result.best_score = self.best_score
        result.global_step = self.global_step
        return result


def _to_device(batch: Any, device: torch.device) -> Any:
    """把 batch 里的张量搬到设备；字符串 / 列表原样保留。"""
    if isinstance(batch, Mapping):
        return {
            key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
    if torch.is_tensor(batch):
        return batch.to(device, non_blocking=True)
    return batch
