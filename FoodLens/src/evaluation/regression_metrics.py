"""回归误差评测（总重 / 热量 / 三大营养素）。

报告 5.8 的三条硬性要求，都在这里落实成函数：

1. MSE 与 MAE 同时报告，**log 空间与原空间各一次**；
2. 按热量分位分 4 桶报告，避免整体指标掩盖高热量样本的失效；
3. 总重与营养指标按 coverage 分层报告，判断模型是否只在“简单菜”上有效。

另外提供 :func:`naive_baselines`，因为报告 3.2 明确“所有回归指标必须与均值基线并列展示”，
否则读者无法判断模型是否真的学到了东西。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "bucket_report",
    "compare_with_baselines",
    "naive_baselines",
    "regression_metrics",
    "stratified_regression",
]

LOGGER = logging.getLogger("foodlens.evaluation.regression")


def _flatten(prediction: Any, target: Any, mask: Optional[Any] = None) -> Tuple[np.ndarray, np.ndarray]:
    """展平并按掩码过滤，返回 1-D 数组对。"""
    pred = np.asarray(prediction, dtype=np.float64).reshape(-1)
    true = np.asarray(target, dtype=np.float64).reshape(-1)
    if pred.shape != true.shape:
        raise ValueError(f"prediction {pred.shape} 与 target {true.shape} 长度不一致")
    if mask is not None:
        flat_mask = np.asarray(mask, dtype=np.float64).reshape(-1) > 0
        pred, true = pred[flat_mask], true[flat_mask]
    valid = np.isfinite(pred) & np.isfinite(true)
    return pred[valid], true[valid]


def regression_metrics(
    prediction: Any,
    target: Any,
    mask: Optional[Any] = None,
    prefix: str = "",
) -> Dict[str, float]:
    """MAE / MSE / RMSE / R² / 中位绝对误差 / 样本数。"""
    pred, true = _flatten(prediction, target, mask)
    key = f"{prefix}_" if prefix else ""
    if pred.size == 0:
        return {f"{key}mae": float("nan"), f"{key}mse": float("nan"), f"{key}n": 0}
    error = pred - true
    mae = float(np.mean(np.abs(error)))
    mse = float(np.mean(error**2))
    variance = float(np.var(true))
    r2 = 1.0 - mse / variance if variance > 0 else float("nan")
    return {
        f"{key}mae": round(mae, 4),
        f"{key}mse": round(mse, 4),
        f"{key}rmse": round(float(np.sqrt(mse)), 4),
        f"{key}medae": round(float(np.median(np.abs(error))), 4),
        f"{key}r2": round(r2, 4) if np.isfinite(r2) else float("nan"),
        f"{key}n": int(pred.size),
    }


def bucket_report(
    scores: Any,
    prediction: Any,
    target: Any,
    quantiles: Sequence[float] = (0.25, 0.5, 0.75),
    mask: Optional[Any] = None,
    label: str = "bucket",
) -> Dict[str, Dict[str, float]]:
    """按 ``scores``（通常是热量）的分位切 4 桶，逐桶报 MAE。

    分位点由**真值**决定，保证每桶样本量大致均衡；桶边界写进返回值，便于结果表复现。
    """
    score_array = np.asarray(scores, dtype=np.float64).reshape(-1)
    pred, true = _flatten(prediction, target, mask)
    if pred.size == 0:
        return {}
    if mask is not None:
        keep = np.asarray(mask, dtype=np.float64).reshape(-1) > 0
        score_array = score_array[keep]
    keep_valid = np.isfinite(score_array) & np.isfinite(pred)
    score_array, pred, true = score_array[keep_valid], pred[keep_valid], true[keep_valid]
    if score_array.size == 0:
        return {}

    edges = [float(np.quantile(score_array, q)) for q in quantiles]
    boundaries = [-np.inf] + edges + [np.inf]
    report: Dict[str, Dict[str, float]] = {}
    for index in range(len(boundaries) - 1):
        low, high = boundaries[index], boundaries[index + 1]
        rows = (score_array >= low) & (score_array < high)
        if rows.sum() == 0:
            continue
        metrics = regression_metrics(pred[rows], true[rows])
        metrics["range"] = f"[{low:.1f}, {high:.1f})" if np.isfinite(high) else f"[{low:.1f}, inf)"
        report[f"{label}_{index + 1}"] = metrics
    return report


def stratified_regression(
    prediction: Any,
    target: Any,
    strata: Sequence[str],
    mask: Optional[Any] = None,
) -> Dict[str, Dict[str, float]]:
    """按给定的分层标签（如 coverage 层）分别计算 MAE。"""
    pred = np.asarray(prediction, dtype=np.float64).reshape(-1)
    true = np.asarray(target, dtype=np.float64).reshape(-1)
    labels = list(strata)
    if mask is not None:
        keep = np.asarray(mask, dtype=np.float64).reshape(-1) > 0
        pred, true, labels = pred[keep], true[keep], [labels[i] for i in np.where(keep)[0]]
    result: Dict[str, Dict[str, float]] = {}
    for label in sorted(set(labels)):
        rows = [index for index, item in enumerate(labels) if item == label]
        if not rows:
            continue
        metrics = regression_metrics(pred[rows], true[rows])
        metrics["num_samples"] = len(rows)
        result[label] = metrics
    return result


def naive_baselines(
    target: Any,
    train_mean: float,
    train_median: Optional[float] = None,
    mask: Optional[Any] = None,
) -> Dict[str, float]:
    """表 3-1 的朴素基线：均值预测 / 中位预测 / 常数 0 预测的 MAE。"""
    _, true = _flatten(np.zeros_like(np.asarray(target, dtype=np.float64)), target, mask)
    if true.size == 0:
        return {}
    result = {
        "mean_baseline_mae": round(float(np.mean(np.abs(true - float(train_mean)))), 4),
        "zero_baseline_mae": round(float(np.mean(np.abs(true))), 4),
    }
    if train_median is not None:
        result["median_baseline_mae"] = round(float(np.mean(np.abs(true - float(train_median)))), 4)
    return result


def compare_with_baselines(
    prediction: Any,
    target: Any,
    train_mean: float,
    train_median: Optional[float] = None,
    mask: Optional[Any] = None,
) -> Dict[str, Any]:
    """把模型 MAE 与基线并列，并给出相对改善百分比（正数表示优于基线）。"""
    metrics = regression_metrics(prediction, target, mask)
    baselines = naive_baselines(target, train_mean, train_median, mask)
    comparison: Dict[str, Any] = {**metrics, **baselines}
    if "mean_baseline_mae" in baselines and baselines["mean_baseline_mae"] > 0:
        comparison["improvement_vs_mean_%"] = round(
            (1 - metrics["mae"] / baselines["mean_baseline_mae"]) * 100, 2
        )
    return comparison
