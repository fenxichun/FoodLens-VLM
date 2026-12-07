"""食材识别（多标签）评测：micro / macro F1、分组口径与按覆盖层分解。

开题报告 5.8 规定 macro-F1 必须写清类别范围，否则数字不可比：

* **主口径 109 类** = 测试集真实出现 ∩ 训练集频率 ≥5 次；
* 辅助口径 118 类 = 测试集出现的全部类别；
* 未见类组单独报告，不计入任何 macro；
* micro 对类别全集不敏感，直接在测试集上按真值∪预测计算。

本模块只做“给定类别索引集合后的指标计算”，类别集合由 :func:`select_class_scope` 生成，
调用方负责把口径与类别数写进结果表。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

__all__ = [
    "coverage_strata",
    "expand_threshold_grid",
    "multilabel_f1",
    "prediction_count_stats",
    "select_class_scope",
    "select_threshold",
    "stratified_f1",
]

LOGGER = logging.getLogger("foodlens.evaluation.classification")


def expand_threshold_grid(spec: Sequence[float]) -> List[float]:
    """把配置里的 ``[start, stop, step]`` 展开成阈值列表。

    若传入的已经是完整取值列表（长度不为 3，或 ``stop <= start``），原样返回。
    训练脚本与评测脚本都必须走这个函数，否则"验证集选的阈值"与"测试集用的阈值"
    可能来自不同的网格（这是最隐蔽的口径不一致）。
    """
    values = [float(item) for item in spec]
    if not values:
        return [0.5]
    if len(values) == 3 and values[1] > values[0] and values[2] > 0:
        start, stop, step = values
        grid: List[float] = []
        current = start
        while current <= stop + 1e-9:
            grid.append(round(current, 4))
            current += step
        return grid
    return values


def _as_binary(array: Any) -> np.ndarray:
    """把 0/1、bool、-1 数组统一成 int8 二值矩阵（-1 视为 0，仅用于已筛过的标签）。"""
    data = np.asarray(array)
    if data.ndim != 2:
        raise ValueError(f"期望二维数组 (N, C)，收到形状 {data.shape}")
    return (data > 0.5).astype(np.int8)


def multilabel_f1(
    y_true: Any,
    y_pred: Any,
    class_indices: Optional[Sequence[int]] = None,
    zero_division: float = 0.0,
) -> Dict[str, Any]:
    """多标签 F1（micro / macro / weighted）与逐类统计。

    Parameters
    ----------
    y_true, y_pred:
        ``(N, C)`` 的 0/1 矩阵。
    class_indices:
        参与 macro 的类别索引；None 表示全部类别。micro 始终按传入矩阵整体计算。
    zero_division:
        某类 TP+FP+FN 为 0 时该类 F1 的取值。默认 0——但在 macro 里应当**先排除**这类
        类别（见 5.8：109 类的由来），而不是靠这个参数把 0/0 记成 0 分。

    Returns
    -------
    dict
        ``micro_f1``、``macro_f1``、``per_class``（列表）、``num_classes`` 等。
    """
    truth = _as_binary(y_true)
    pred = _as_binary(y_pred)
    if truth.shape != pred.shape:
        raise ValueError(f"y_true {truth.shape} 与 y_pred {pred.shape} 形状不一致")

    tp = int(((truth == 1) & (pred == 1)).sum())
    fp = int(((truth == 0) & (pred == 1)).sum())
    fn = int(((truth == 1) & (pred == 0)).sum())
    micro_precision = tp / (tp + fp) if tp + fp else zero_division
    micro_recall = tp / (tp + fn) if tp + fn else zero_division
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else zero_division
    )

    indices = list(class_indices) if class_indices is not None else list(range(truth.shape[1]))
    per_class: List[Dict[str, Any]] = []
    for class_index in indices:
        column_true = truth[:, class_index]
        column_pred = pred[:, class_index]
        class_tp = int(((column_true == 1) & (column_pred == 1)).sum())
        class_fp = int(((column_true == 0) & (column_pred == 1)).sum())
        class_fn = int(((column_true == 1) & (column_pred == 0)).sum())
        precision = class_tp / (class_tp + class_fp) if class_tp + class_fp else zero_division
        recall = class_tp / (class_tp + class_fn) if class_tp + class_fn else zero_division
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else zero_division
        )
        per_class.append(
            {
                "class_index": int(class_index),
                "support": int(column_true.sum()),
                "predicted": int(column_pred.sum()),
                "tp": class_tp,
                "fp": class_fp,
                "fn": class_fn,
                "precision": round(float(precision), 6),
                "recall": round(float(recall), 6),
                "f1": round(float(f1), 6),
            }
        )

    # macro 只在"有信息"的类上求平均：support=0 且 predicted=0 的类 F1 是 0/0，
    # 把它当 0 分正是报告 5.8 批评的做法（128 与 109 的差别就来自这 19 个类）。
    # per_class 里仍然保留这些类，便于逐类排查。
    informative = [item for item in per_class if item["support"] > 0 or item["predicted"] > 0]
    macro_f1 = (
        float(np.mean([item["f1"] for item in informative])) if informative else zero_division
    )
    supports = np.array([item["support"] for item in informative], dtype=np.float64)
    weighted = (
        float(np.average([item["f1"] for item in informative], weights=supports))
        if supports.sum() > 0
        else zero_division
    )
    return {
        "micro_f1": round(float(micro_f1), 6),
        "micro_precision": round(float(micro_precision), 6),
        "micro_recall": round(float(micro_recall), 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted, 6),
        "num_classes_in_macro": len(informative),
        "num_classes_requested": len(per_class),
        "num_classes_with_support": int(sum(1 for item in per_class if item["support"] > 0)),
        "per_class": per_class,
    }


def select_class_scope(
    test_support: Sequence[int],
    train_counts: Optional[Sequence[int]] = None,
    freq_threshold: int = 5,
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """生成 5.8 的四种口径：主口径 / 辅助口径 / 未见类 / micro 全集。

    Parameters
    ----------
    test_support:
        每个类别在测试集的出现次数（长度 = 类别总数）。
    train_counts:
        每个类别在训练集的出现次数；None 时只生成“测试出现”的口径。
    """
    test_support = np.asarray(test_support)
    present = test_support > 0
    aux = [int(index) for index in np.where(present)[0]]
    result: Dict[str, Any] = {
        "auxiliary_scope": {"num_classes": len(aux), "class_indices": aux},
        "all_classes": {"num_classes": int(len(test_support))},
    }
    if train_counts is not None:
        train_counts = np.asarray(train_counts)
        frequent = train_counts >= freq_threshold
        main = [int(index) for index in np.where(present & frequent)[0]]
        unseen = [int(index) for index in np.where(present & (train_counts == 0))[0]]
        result["main_scope"] = {
            "definition": f"test_present & train_count>={freq_threshold}",
            "num_classes": len(main),
            "class_indices": main,
            "coverage_of_test_items": round(
                float(test_support[main].sum() / max(test_support.sum(), 1)), 4
            ),
        }
        result["unseen_classes"] = {
            "num_classes": len(unseen),
            "class_indices": unseen,
            "names": [class_names[index] for index in unseen] if class_names else None,
        }
    return result


def coverage_strata(coverage: Any, edges: Sequence[float] = (0.99, 0.9, 0.5)) -> List[str]:
    """按 coverage 分层，返回每层的标签名。

    与开题报告 5.8 一致：``>=0.99`` / ``0.9-0.99`` / ``0.5-0.9`` / ``<0.5``。
    NaN 归入 ``unknown``。
    """
    values = np.asarray(coverage, dtype=np.float64)
    labels: List[str] = []
    for value in values:
        if not np.isfinite(value):
            labels.append("unknown")
        elif value >= edges[0]:
            labels.append("full>=0.99")
        elif value >= edges[1]:
            labels.append("partial 0.9-0.99")
        elif value >= edges[2]:
            labels.append("incomplete 0.5-0.9")
        else:
            labels.append("severe <0.5")
    return labels


def stratified_f1(
    y_true: Any,
    y_pred: Any,
    coverage: Any,
    class_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Dict[str, Any]]:
    """按 coverage 分层报告 micro / macro F1。

    这是 E8 的判据：若某方案只在高覆盖样本上变好、低覆盖样本崩掉，
    它只是把偏差藏起来了（报告 5.11）。
    """
    truth = _as_binary(y_true)
    pred = _as_binary(y_pred)
    strata = coverage_strata(coverage)
    results: Dict[str, Dict[str, Any]] = {}
    for label in sorted(set(strata)):
        rows = [index for index, item in enumerate(strata) if item == label]
        if not rows:
            continue
        subset = multilabel_f1(truth[rows], pred[rows], class_indices=class_indices)
        results[label] = {
            "num_samples": len(rows),
            "micro_f1": subset["micro_f1"],
            "macro_f1": subset["macro_f1"],
        }
    return results


def select_threshold(
    y_true: Any,
    y_score: Any,
    grid: Sequence[float] = tuple(np.arange(0.05, 0.96, 0.05)),
) -> Dict[str, float]:
    """在验证集上按 micro-F1 选阈值 ``tau``（报告 5.5.4 的 JSON 拼装规则）。"""
    truth = _as_binary(y_true)
    scores = np.asarray(y_score, dtype=np.float64)
    best = {"threshold": 0.5, "micro_f1": -1.0}
    for threshold in grid:
        metrics = multilabel_f1(truth, (scores >= threshold).astype(np.int8))
        if metrics["micro_f1"] > best["micro_f1"]:
            best = {"threshold": float(threshold), "micro_f1": float(metrics["micro_f1"])}
    return best


def prediction_count_stats(predicted: Any, truth: Any) -> Dict[str, float]:
    """预测项数 vs 真值项数（报告 2.3.4 的过预测检验，真值均值 3.49）。"""
    pred_counts = np.asarray(predicted).sum(axis=1).astype(np.float64)
    true_counts = np.asarray(truth).sum(axis=1).astype(np.float64)
    diff = pred_counts - true_counts
    return {
        "predicted_items_mean": round(float(pred_counts.mean()), 4),
        "true_items_mean": round(float(true_counts.mean()), 4),
        "abs_diff_mean": round(float(np.abs(diff).mean()), 4),
        "bias": round(float(diff.mean()), 4),
        "num_samples": int(len(pred_counts)),
    }
