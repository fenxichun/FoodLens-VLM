"""三分支损失函数（开题报告 5.5.2–5.5.4）。

三个损失各自的语义边界必须严格区分，这是本课题的核心设计：

* 分支① 食材识别：``labels`` 取 1 / 0 / -1，-1 表示“未知、不进损失”；
  负样本按 ``rho``（coverage 分段）降权，并对类别频率加权 ``w_c = f_c^{-0.5}``。
* 分支② 逐食材重量：只在“该样本真实存在的类”上算 SmoothL1，按存在掩码求均值。
* 分支③ 营养与总重：全部样本参与，**默认不加 coverage 权重**（E7 的对照臂才打开）。

``-1`` 是“未知”而不是“负样本”这件事，不能在实现里被简化成 0——
一旦简化，低覆盖样本的复合菜会被训练成“什么都没有”（报告 2.3.3 的引用）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "IngredientNutritionLoss",
    "LossBreakdown",
    "MultiTaskLoss",
    "NutritionRegressionLoss",
    "inverse_log1p",
    "log1p_target",
    "masked_bce_with_logits",
    "masked_smooth_l1",
    "nutrition_smooth_l1",
    "sequence_cross_entropy",
]


def log1p_target(values: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    """对非负目标取 log1p；mask 为 0 的位置保持原值（下游会被掩码掉）。"""
    transformed = torch.log1p(values.clamp_min(0.0))
    if mask is None:
        return transformed
    return torch.where(mask > 0, transformed, values)


def inverse_log1p(values: Tensor) -> Tensor:
    """``expm1``，把 log1p 空间的预测还原到原空间（评测与 JSON 拼装用）。"""
    return torch.expm1(values.clamp_max(20.0))


def sequence_cross_entropy(
    logits: Tensor,
    targets: Tensor,
    pad_index: int = 0,
    label_smoothing: float = 0.0,
) -> Tensor:
    """描述生成用的 token 级交叉熵，``<pad>`` 位用 ``ignore_index`` 剔除。

    Parameters
    ----------
    logits:
        ``(B, T, V)``。
    targets:
        ``(B, T)``，与 logits 的 T 对齐（即 ``captions[:, 1:]``）。
    """
    if logits.dim() != 3 or targets.dim() != 2:
        raise ValueError(f"期望 logits (B,T,V) 与 targets (B,T)，收到 {logits.shape} / {targets.shape}")
    if logits.shape[:2] != targets.shape:
        raise ValueError(f"logits 前两维 {tuple(logits.shape[:2])} 与 targets {tuple(targets.shape)} 不一致")
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=int(pad_index),
        label_smoothing=float(label_smoothing),
    )


def masked_bce_with_logits(
    logits: Tensor,
    labels: Tensor,
    neg_weight: Optional[Tensor] = None,
    class_weights: Optional[Tensor] = None,
    reduction: str = "classes",
) -> Tensor:
    """带未知掩码与分级负样本权重的多标签 BCE。

    Parameters
    ----------
    logits:
        ``(B, C)`` 未过 sigmoid 的输出。
    labels:
        ``(B, C)``，取值 1（存在）、0（观测到未出现）、-1（未知，不进损失）。
    neg_weight:
        ``(B,)`` 或 ``(B, 1)``，每个样本的负样本可信度 ``rho``；
        为 None 时等价于 ``rho = 1``（即 E8 的 A0 臂：全部当负样本）。
    class_weights:
        ``(C,)`` 类别频率权重，None 表示不加权（E8 的 A3 臂）。
    reduction:
        ``"classes"``（默认，按类别数归一，与报告公式的 1/158 一致）、
        ``"sum"`` 或 ``"none"``。注意不能用 ``mean``——掩码后的分母会随样本变化。

    Returns
    -------
    标量损失（reduction != "none" 时）。
    """
    if logits.shape != labels.shape:
        raise ValueError(f"logits {tuple(logits.shape)} 与 labels {tuple(labels.shape)} 形状不一致")
    num_classes = logits.shape[-1]

    if neg_weight is None:
        rho = torch.ones(logits.shape[0], 1, dtype=logits.dtype, device=logits.device)
    else:
        rho = neg_weight.to(dtype=logits.dtype, device=logits.device).view(-1, 1)

    positive = (labels > 0.5).to(logits.dtype)
    negative = (labels.abs() < 0.5).to(logits.dtype)  # 只匹配 0，-1 被排除
    known = positive + negative

    # 逐元素 BCE（with_logits 比先 sigmoid 再 log 数值稳定）
    bce = F.binary_cross_entropy_with_logits(logits, positive, reduction="none")

    # 正样本权重 1；负样本权重 rho；未知不计
    weights = positive + negative * rho
    if class_weights is not None:
        cw = class_weights.to(dtype=logits.dtype, device=logits.device).view(1, -1)
        weights = weights * cw

    weighted = bce * weights
    if reduction == "none":
        return weighted
    if reduction == "sum":
        return weighted.sum()
    if reduction == "classes":
        return weighted.sum() / max(num_classes, 1)
    raise ValueError(f"未知 reduction: {reduction!r}")


def masked_smooth_l1(
    predictions: Tensor,
    targets: Tensor,
    mask: Tensor,
    beta: float = 1.0,
    reduction: str = "sample",
) -> Tensor:
    """只在 mask=1 的位置算 SmoothL1，并按样本求均值（报告 5.5.3 的 max(1, |S|)）。

    Parameters
    ----------
    predictions, targets:
        ``(B, C)``（逐食材重量）或 ``(B, K)``（营养 5 维）。
    mask:
        同形状的 0/1 掩码。
    reduction:
        ``"sample"``：先按样本求均值再对 batch 求均值（默认，避免食材多的样本主导）；
        ``"sum"``：直接求和（调试用）。
    """
    if predictions.shape != targets.shape or predictions.shape != mask.shape:
        raise ValueError("predictions / targets / mask 形状必须一致")
    elementwise = F.smooth_l1_loss(predictions, targets, beta=beta, reduction="none")
    counts = mask.sum(dim=-1).clamp_min(1.0)
    per_sample = (elementwise * mask).sum(dim=-1) / counts
    if reduction == "sum":
        return (elementwise * mask).sum()
    return per_sample.mean()


def nutrition_smooth_l1(
    predictions: Tensor,
    targets: Tensor,
    mask: Tensor,
    beta: float = 1.0,
    sample_weights: Optional[Tensor] = None,
) -> Tensor:
    """分支③ 的掩码 SmoothL1（按样本先求 5 维均值，再对 batch 求均值）。

    单独抽出来的唯一原因：任务二三分支 :class:`MultiTaskLoss` 与选做③ 的两臂损失
    （:class:`NutritionRegressionLoss` / :class:`IngredientNutritionLoss`）必须共用
    同一条公式——否则"A3 与臂 M 的营养项口径一致"只能靠人眼比对两段复制代码。
    ``sample_weights`` 非 None 时对应 E7 的 coverage 加权臂，默认为 None（不加权）。
    """
    elementwise = F.smooth_l1_loss(predictions, targets, beta=beta, reduction="none")
    per_sample = (elementwise * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)
    if sample_weights is not None:
        return (per_sample * sample_weights).sum() / sample_weights.sum().clamp_min(1e-6)
    return per_sample.mean()


@dataclass
class LossBreakdown:
    """分项损失，便于日志与消融对比。"""

    total: float
    classification: float
    weight: float
    nutrition: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "loss": self.total,
            "loss_cls": self.classification,
            "loss_weight": self.weight,
            "loss_nutrition": self.nutrition,
        }


class MultiTaskLoss(nn.Module):
    """``L = λ1·L_cls + λ2·L_wt + λ3·L_nut``。

    额外提供两个消融开关（对应 E7/E8），默认值即开题报告的推荐配置：

    * ``coverage_weighted_total``：总重量损失是否按 coverage 加权。默认 **False**。
    * ``class_weights``：分支①是否使用类别频率权重。默认开启（``A3`` 臂关闭）。

    ``neg_weight_mode`` 控制负样本处理方式：

    * ``"soft"``：使用数据集给出的 ``rho``（A1，默认）；
    * ``"all_negative"``：忽略数据集的 rho，全部当负样本（A0）；
    * ``"full_only"``：只在 rho >= ``full_only_threshold`` 的样本上启用负样本，
      其余样本的负样本置为未知（A2）。
    """

    def __init__(
        self,
        num_classes: int,
        lambda_classification: float = 1.0,
        lambda_weight: float = 1.0,
        lambda_nutrition: float = 1.0,
        class_weights: Optional[Sequence[float]] = None,
        beta: float = 1.0,
        neg_weight_mode: str = "soft",
        full_only_threshold: float = 0.99,
        coverage_weighted_total: bool = False,
        num_weight_outputs: int = 5,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.lambda_classification = float(lambda_classification)
        self.lambda_weight = float(lambda_weight)
        self.lambda_nutrition = float(lambda_nutrition)
        self.beta = float(beta)
        self.neg_weight_mode = neg_weight_mode
        self.full_only_threshold = float(full_only_threshold)
        self.coverage_weighted_total = bool(coverage_weighted_total)
        self.num_weight_outputs = int(num_weight_outputs)

        if class_weights is not None:
            weights = torch.as_tensor(class_weights, dtype=torch.float32)
            if weights.numel() != self.num_classes:
                raise ValueError(
                    f"class_weights 长度 {weights.numel()} 与 num_classes {self.num_classes} 不一致"
                )
            self.register_buffer("class_weights", weights)
        else:
            self.class_weights = None  # type: ignore[assignment]

        if neg_weight_mode not in {"soft", "all_negative", "full_only"}:
            raise ValueError(f"未知 neg_weight_mode: {neg_weight_mode!r}")

    # -- 负样本权重 ------------------------------------------------------- #
    def _resolve_neg_weight(self, batch: Mapping[str, Tensor]) -> Optional[Tensor]:
        if self.neg_weight_mode == "all_negative":
            return None  # None → masked_bce_with_logits 内部按 rho=1 处理
        rho = batch.get("neg_weight")
        if rho is None:
            return None
        rho = rho.to(dtype=torch.float32)
        if self.neg_weight_mode == "full_only":
            return torch.where(
                rho >= self.full_only_threshold, torch.ones_like(rho), torch.zeros_like(rho)
            )
        return rho

    def _total_weight_sample_weights(self, batch: Mapping[str, Tensor]) -> Optional[Tensor]:
        if not self.coverage_weighted_total:
            return None
        coverage = batch.get("coverage")
        if coverage is None:
            return None
        return coverage.clamp(0.0, 1.0)

    # -- 前向 ------------------------------------------------------------- #
    def forward(
        self, predictions: Mapping[str, Tensor], batch: Mapping[str, Tensor]
    ) -> tuple[Tensor, LossBreakdown]:
        """计算总损失。

        Parameters
        ----------
        predictions:
            ``{"cls_logits": (B,C), "weight_pred": (B,C), "nutrition_pred": (B,5)}``。
        batch:
            数据集 ``collate`` 产出的标签字典（``labels`` / ``neg_weight`` /
            ``weight_target`` / ``weight_mask`` / ``regression`` / ``regression_mask``）。
        """
        for key in ("cls_logits", "weight_pred", "nutrition_pred"):
            if key not in predictions:
                raise KeyError(f"predictions 缺少 {key!r}")

        loss_cls = masked_bce_with_logits(
            predictions["cls_logits"],
            batch["labels"],
            neg_weight=self._resolve_neg_weight(batch),
            class_weights=self.class_weights,
        )
        loss_weight = masked_smooth_l1(
            predictions["weight_pred"],
            batch["weight_target"],
            batch["weight_mask"],
            beta=self.beta,
        )

        sample_weights = self._total_weight_sample_weights(batch)
        loss_nutrition = nutrition_smooth_l1(
            predictions["nutrition_pred"],
            batch["regression"],
            batch["regression_mask"],
            beta=self.beta,
            sample_weights=sample_weights,
        )

        total = (
            self.lambda_classification * loss_cls
            + self.lambda_weight * loss_weight
            + self.lambda_nutrition * loss_nutrition
        )
        breakdown = LossBreakdown(
            total=float(total.detach().item()),
            classification=float(loss_cls.detach().item()),
            weight=float(loss_weight.detach().item()),
            nutrition=float(loss_nutrition.detach().item()),
        )
        return total, breakdown

    @classmethod
    def from_config(cls, config: Any, num_classes: int, class_weights: Optional[Sequence[float]] = None):
        """从 ``configs/nutrition/cnn_multitask.yaml`` 的 ``loss`` 段构建。"""
        section: Mapping[str, Any] = {}
        if hasattr(config, "get_path"):
            section = config.get_path("loss", {}) or {}
        elif isinstance(config, Mapping):
            section = config.get("loss", {}) or {}
        return cls(
            num_classes=num_classes,
            lambda_classification=float(section.get("lambda_classification", 1.0)),
            lambda_weight=float(section.get("lambda_weight", 1.0)),
            lambda_nutrition=float(section.get("lambda_nutrition", 1.0)),
            class_weights=class_weights,
            beta=float(section.get("smooth_l1_beta", 1.0)),
            neg_weight_mode=str(section.get("neg_weight_mode", "soft")),
            full_only_threshold=float(section.get("full_only_threshold", 0.99)),
            coverage_weighted_total=bool(section.get("coverage_weighted_total", False)),
        )


# --------------------------------------------------------------------------- #
# 选做③ 第一层：两臂损失（与 MultiTaskLoss 共用同一套营养 / BCE 定义）
# --------------------------------------------------------------------------- #
class NutritionRegressionLoss(nn.Module):
    """臂 S 的单任务损失：只有分支③ 的营养 SmoothL1（无食材、无重量项）。

    反向指标 ``LossBreakdown`` 的 ``classification`` / ``weight`` 恒为 0，
    日志里看到 ``loss_nutrition == loss`` 即说明臂 S 没有额外的监督信号。
    """

    def __init__(self, beta: float = 1.0) -> None:
        super().__init__()
        self.beta = float(beta)

    def forward(
        self, predictions: Mapping[str, Tensor], batch: Mapping[str, Tensor]
    ) -> tuple[Tensor, LossBreakdown]:
        if "nutrition_pred" not in predictions:
            raise KeyError("predictions 缺少 'nutrition_pred'")
        loss_nutrition = nutrition_smooth_l1(
            predictions["nutrition_pred"],
            batch["regression"],
            batch["regression_mask"],
            beta=self.beta,
        )
        value = float(loss_nutrition.detach().item())
        breakdown = LossBreakdown(total=value, classification=0.0, weight=0.0, nutrition=value)
        return loss_nutrition, breakdown

    @classmethod
    def from_config(cls, config: Any) -> "NutritionRegressionLoss":
        section: Mapping[str, Any] = {}
        if hasattr(config, "get_path"):
            section = config.get_path("loss", {}) or {}
        elif isinstance(config, Mapping):
            section = config.get("loss", {}) or {}
        return cls(beta=float(section.get("smooth_l1_beta", 1.0)))


class IngredientNutritionLoss(MultiTaskLoss):
    """臂 M 的损失：``L = λ1·L_cls + λ3·L_nut``，**不含分支② 的重量项**。

    继承 :class:`MultiTaskLoss` 只复用负样本权重解析与 ``class_weights`` 缓冲；
    ``forward`` 不要求（也不读取）``weight_pred`` / ``weight_target`` / ``weight_mask``，
    因此权重键写错时不会静默地算出一个"带重量项"的损失。
    ``neg_weight_mode`` / ``class_weights`` 语义与任务二完全一致，臂 M（关闭类别权重、
    soft 负样本）= 模型 I 的 A3 去掉重量分支。
    """

    def __init__(
        self,
        num_classes: int,
        lambda_classification: float = 1.0,
        lambda_nutrition: float = 1.0,
        class_weights: Optional[Sequence[float]] = None,
        beta: float = 1.0,
        neg_weight_mode: str = "soft",
        full_only_threshold: float = 0.99,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            lambda_classification=lambda_classification,
            lambda_weight=0.0,
            lambda_nutrition=lambda_nutrition,
            class_weights=class_weights,
            beta=beta,
            neg_weight_mode=neg_weight_mode,
            full_only_threshold=full_only_threshold,
        )

    def forward(
        self, predictions: Mapping[str, Tensor], batch: Mapping[str, Tensor]
    ) -> tuple[Tensor, LossBreakdown]:
        for key in ("cls_logits", "nutrition_pred"):
            if key not in predictions:
                raise KeyError(f"predictions 缺少 {key!r}")
        loss_cls = masked_bce_with_logits(
            predictions["cls_logits"],
            batch["labels"],
            neg_weight=self._resolve_neg_weight(batch),
            class_weights=self.class_weights,
        )
        loss_nutrition = nutrition_smooth_l1(
            predictions["nutrition_pred"],
            batch["regression"],
            batch["regression_mask"],
            beta=self.beta,
        )
        total = self.lambda_classification * loss_cls + self.lambda_nutrition * loss_nutrition
        breakdown = LossBreakdown(
            total=float(total.detach().item()),
            classification=float(loss_cls.detach().item()),
            weight=0.0,
            nutrition=float(loss_nutrition.detach().item()),
        )
        return total, breakdown

    @classmethod
    def from_config(
        cls, config: Any, num_classes: int, class_weights: Optional[Sequence[float]] = None
    ) -> "IngredientNutritionLoss":
        section: Mapping[str, Any] = {}
        if hasattr(config, "get_path"):
            section = config.get_path("loss", {}) or {}
        elif isinstance(config, Mapping):
            section = config.get("loss", {}) or {}
        return cls(
            num_classes=num_classes,
            lambda_classification=float(section.get("lambda_classification", 1.0)),
            lambda_nutrition=float(section.get("lambda_nutrition", 1.0)),
            class_weights=class_weights,
            beta=float(section.get("smooth_l1_beta", 1.0)),
            neg_weight_mode=str(section.get("neg_weight_mode", "soft")),
            full_only_threshold=float(section.get("full_only_threshold", 0.99)),
        )
