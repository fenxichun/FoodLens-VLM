"""把"模型 → 数据加载器 → 指标"的胶水代码集中在一处。

脚本层（``scripts/evaluate_*.py`` 与训练脚本里的验证回调）都调用这里，
避免同一条推理/评测链路被复制两遍——复制是本项目最容易引入"训练与评测口径不一致"的地方。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..data.nutrition5k_dataset import NUTRITION_TARGET_KEYS
from ..utils.device import autocast_context
from .caption_metrics import SpiceScorer, compute_caption_metrics
from .classification_metrics import (
    coverage_strata,
    expand_threshold_grid,
    multilabel_f1,
    prediction_count_stats,
    select_class_scope,
    select_threshold,
    stratified_f1,
)
from .regression_metrics import bucket_report, regression_metrics, stratified_regression

__all__ = [
    "collect_nutrition_predictions",
    "evaluate_caption_model",
    "evaluate_nutrition_model",
    "predict_captions",
]

LOGGER = logging.getLogger("foodlens.evaluation.pipelines")


# --------------------------------------------------------------------------- #
# 任务一：描述生成
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_captions(
    model: nn.Module,
    loader: DataLoader,
    vocab: Any,
    device: torch.device,
    max_length: int = 30,
    beam_size: int = 1,
    precision: str = "fp32",
    limit_batches: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    """在 loader 上生成描述，返回 ``{image_id: {"prediction":..., "references":[...]}}``。"""
    model.eval()
    results: Dict[str, Dict[str, Any]] = {}
    for step, batch in enumerate(loader):
        if limit_batches is not None and step >= limit_batches:
            break
        images = batch["image"].to(device)
        with autocast_context(device, precision):
            output = model.generate(images, max_length=max_length, beam_size=beam_size)
        sequences = output["sequences"].cpu()
        for row, image_id in enumerate(batch["image_id"]):
            text = vocab.decode(sequences[row].tolist())
            results[str(image_id)] = {
                "prediction": text,
                "references": list(batch["references"][row]),
            }
    return results


def evaluate_caption_model(
    model: nn.Module,
    loader: DataLoader,
    vocab: Any,
    device: torch.device,
    max_length: int = 30,
    beam_size: int = 1,
    spice: Optional[SpiceScorer] = None,
    limit_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """生成并计算四项指标；SPICE 不可用时把 ``score`` 退回 CIDEr-D 并记录原因。"""
    predictions = predict_captions(
        model, loader, vocab, device, max_length=max_length, beam_size=beam_size, limit_batches=limit_batches
    )
    if not predictions:
        raise RuntimeError("没有生成任何描述：检查数据加载器是否为空")
    preds = {key: value["prediction"] for key, value in predictions.items()}
    refs = {key: value["references"] for key, value in predictions.items()}
    metrics = compute_caption_metrics(preds, refs, spice=spice)
    if metrics.get("SPICE") is None:
        metrics["score"] = metrics.get("CIDEr-D", 0.0)
        metrics["score_name"] = "CIDEr-D"
    else:
        metrics["score"] = metrics["SPICE"]
        metrics["score_name"] = "SPICE"
    metrics["predictions"] = preds
    return metrics


# --------------------------------------------------------------------------- #
# 任务二：三分支预测
# --------------------------------------------------------------------------- #
@torch.no_grad()
def collect_nutrition_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    precision: str = "fp32",
    limit_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """收集概率、标签、重量与营养预测，返回 numpy 数组字典。"""
    model.eval()
    probs: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    log_weights: List[np.ndarray] = []
    nutrition: List[np.ndarray] = []
    regression_targets: List[np.ndarray] = []
    weight_targets: List[np.ndarray] = []
    weight_masks: List[np.ndarray] = []
    regression_masks: List[np.ndarray] = []
    coverages: List[np.ndarray] = []
    dish_ids: List[str] = []

    for step, batch in enumerate(loader):
        if limit_batches is not None and step >= limit_batches:
            break
        images = batch["image"].to(device)
        with autocast_context(device, precision):
            output = model(images)
        probs.append(torch.sigmoid(output["cls_logits"].float()).cpu().numpy())
        labels.append(batch["labels"].numpy())
        log_weights.append(output["weight_pred"].float().cpu().numpy())
        nutrition.append(output["nutrition_pred"].float().cpu().numpy())
        regression_targets.append(batch["regression"].numpy())
        weight_targets.append(batch["weight_target"].numpy())
        weight_masks.append(batch["weight_mask"].numpy())
        regression_masks.append(batch["regression_mask"].numpy())
        coverages.append(batch["coverage"].numpy())
        dish_ids.extend([str(item) for item in batch["dish_id"]])

    if not probs:
        raise RuntimeError("没有收集到任何预测：检查数据加载器是否为空")
    return {
        "probs": np.concatenate(probs, axis=0),
        "labels": np.concatenate(labels, axis=0),
        "log_weights": np.concatenate(log_weights, axis=0),
        "nutrition": np.concatenate(nutrition, axis=0),
        "regression_targets": np.concatenate(regression_targets, axis=0),
        "weight_targets": np.concatenate(weight_targets, axis=0),
        "weight_masks": np.concatenate(weight_masks, axis=0),
        "regression_masks": np.concatenate(regression_masks, axis=0),
        "coverage": np.concatenate(coverages, axis=0),
        "dish_id": dish_ids,
    }


def evaluate_nutrition_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: Optional[float] = None,
    threshold_grid: Sequence[float] = (0.5,),
    macro_freq_threshold: int = 5,
    train_counts: Optional[Sequence[int]] = None,
    log_targets: Sequence[bool] = (True, True, False, False, False),
    calibration: Optional[Mapping[str, float]] = None,
    limit_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """计算食材 F1（多口径）、回归误差（两种空间 / 分桶 / 分层）与项数统计。

    Parameters
    ----------
    threshold:
        固定阈值（测试集评测必须用验证集选出的值，**不能用测试集自己选**）。
    threshold_grid:
        ``threshold`` 为 None 时在本 loader 上按 micro-F1 搜索（只应在验证集上这样用）。
    train_counts:
        训练集各类频次，用于生成 109 类主口径；None 时只报 118 类辅助口径。
    calibration:
        朴素基线用的训练集统计量 ``{"total_weight_g": {"mean":..,"median":..}}``，
        传入时把模型 MAE 与基线并列（报告 3.2 / 5.8 的硬性要求）。
    """
    collected = collect_nutrition_predictions(
        model, loader, device, limit_batches=limit_batches
    )
    probs = collected["probs"]
    labels = collected["labels"]
    truth = (labels > 0.5).astype(np.int8)
    # 未知标签（-1）在训练时被掩码；评测只按“观测到的正类”计算，负类为 0

    if threshold is None:
        # 阈值搜索统一走 classification_metrics，避免训练脚本与评测脚本各写一遍
        threshold_selection = dict(select_threshold(truth, probs, grid=expand_threshold_grid(threshold_grid)))
        threshold = threshold_selection["threshold"]
    else:
        threshold_selection = {"threshold": float(threshold), "micro_f1": None}

    predictions = (probs >= float(threshold)).astype(np.int8)

    per_class_support = truth.sum(axis=0)
    scope_info = select_class_scope(per_class_support, train_counts, macro_freq_threshold)
    detection = multilabel_f1(truth, predictions)
    by_scope: Dict[str, Any] = {
        "micro_f1": detection["micro_f1"],
        "micro_precision": detection["micro_precision"],
        "micro_recall": detection["micro_recall"],
    }
    scope_aliases = {
        "main": scope_info.get("main_scope"),
        "auxiliary": scope_info.get("auxiliary_scope"),
        "unseen": scope_info.get("unseen_classes"),
    }
    for scope_name, payload in scope_aliases.items():
        if not payload or not payload.get("class_indices"):
            continue
        scoped = multilabel_f1(truth, predictions, class_indices=payload["class_indices"])
        by_scope[f"macro_f1_{scope_name}"] = scoped["macro_f1"]
        by_scope[f"num_classes_{scope_name}"] = scoped["num_classes_in_macro"]

    # 主报告值：有训练频次时用 main（109 类逻辑），否则退回 auxiliary
    if "macro_f1_main" in by_scope:
        by_scope["macro_f1"] = by_scope["macro_f1_main"]
        by_scope["macro_scope"] = "main"
        by_scope["macro_num_classes"] = by_scope["num_classes_main"]
    else:
        by_scope["macro_f1"] = by_scope.get("macro_f1_auxiliary")
        by_scope["macro_scope"] = "auxiliary"
        by_scope["macro_num_classes"] = by_scope.get("num_classes_auxiliary")

    stratified = stratified_f1(truth, predictions, collected["coverage"])
    count_stats = prediction_count_stats(predictions, truth)

    # 回归：先在监督空间算，再还原原空间算一次（报告 5.8）
    nutrition_pred = collected["nutrition"]
    regression_target = collected["regression_targets"]
    regression_mask = collected["regression_masks"]
    regression: Dict[str, Any] = {}
    for index, key in enumerate(NUTRITION_TARGET_KEYS):
        mask = regression_mask[:, index]
        supervised = regression_metrics(nutrition_pred[:, index], regression_target[:, index], mask)
        pred_original = nutrition_pred[:, index].copy()
        target_original = regression_target[:, index].copy()
        if log_targets[index]:
            pred_original = np.expm1(np.clip(pred_original, None, 9.0))
            target_original = np.expm1(target_original)
        original = regression_metrics(pred_original, target_original, mask)
        entry: Dict[str, Any] = {
            "supervised_space": supervised,
            "original_space": original,
        }
        if calibration and key in calibration:
            baseline_mean = float(calibration[key].get("mean", 0.0))
            baseline_median = calibration[key].get("median")
            mae = original["mae"]
            entry["baseline_mean_mae"] = round(
                float(np.mean(np.abs(target_original[mask > 0] - baseline_mean))), 4
            ) if mask.sum() > 0 else None
            if baseline_median is not None and mask.sum() > 0:
                entry["baseline_median_mae"] = round(
                    float(np.mean(np.abs(target_original[mask > 0] - float(baseline_median)))), 4
                )
            if entry["baseline_mean_mae"]:
                entry["improvement_vs_mean_%"] = round(
                    (1 - mae / entry["baseline_mean_mae"]) * 100, 2
                )
        if key == "total_calories_kcal":
            entry["by_calorie_bucket"] = bucket_report(
                target_original, pred_original, target_original, mask=mask
            )
        if key in {"total_weight_g", "total_calories_kcal"}:
            strata = coverage_strata(collected["coverage"])
            entry["by_coverage"] = stratified_regression(pred_original, target_original, strata, mask=mask)
        regression[key] = entry

    return {
        "num_samples": int(probs.shape[0]),
        "threshold": float(threshold),
        "threshold_selection": threshold_selection,
        "ingredient": by_scope,
        # 顶层镜像：Trainer 的早停按 metrics["micro_f1"] 直接读取，
        # 不要求它知道嵌套结构（否则 monitor 会永远拿到 None）
        "micro_f1": by_scope["micro_f1"],
        "macro_f1": by_scope.get("macro_f1"),
        "per_class": detection["per_class"],
        "by_coverage_f1": stratified,
        "item_counts": count_stats,
        "regression": regression,
    }
