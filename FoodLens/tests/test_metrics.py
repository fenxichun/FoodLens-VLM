"""评测指标的测试：描述指标、多标签 F1 口径、阈值网格、回归分桶/分层。

指标是最不该"看起来对就行"的部分——数值错了不会报错，只会让结论错。
因此这里用可手工验证的小例子固定行为（例如同一句话的 BLEU-4 必须为 1，
错一个词就必须小于 1）。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.evaluation.caption_metrics import (
    CiderD,
    bleu_n,
    compute_caption_metrics,
    rouge_l,
    strip_special_tokens,
    tokenize_caption,
)
from src.evaluation.classification_metrics import (
    coverage_strata,
    expand_threshold_grid,
    multilabel_f1,
    prediction_count_stats,
    select_class_scope,
    select_threshold,
    stratified_f1,
)
from src.evaluation.regression_metrics import (
    bucket_report,
    naive_baselines,
    regression_metrics,
    stratified_regression,
)


# --------------------------------------------------------------------------- #
# 描述指标
# --------------------------------------------------------------------------- #
def test_tokenize_and_strip_special_tokens() -> None:
    assert strip_special_tokens("<start> a bowl of rice <end>").split() == ["a", "bowl", "of", "rice"]
    assert tokenize_caption("A bowl of rice, with <pad> egg!") == ["a", "bowl", "of", "rice", "with", "egg"]


def test_bleu_identical_sentence_is_one() -> None:
    scores = bleu_n(["a bowl of rice"], [["a bowl of rice"]], max_order=4)
    # 完全一致：各阶精确率为 1，简短惩罚为 1
    assert scores["BLEU-4"] == pytest.approx(1.0, abs=1e-6)
    assert scores["bleu_brevity_penalty"] == pytest.approx(1.0)


def test_bleu_penalizes_wrong_words() -> None:
    good = bleu_n(["a bowl of rice"], [["a bowl of rice"]])["BLEU-4"]
    bad = bleu_n(["a plate of pasta"], [["a bowl of rice"]])["BLEU-4"]
    assert good == pytest.approx(1.0, abs=1e-6)
    # 句法骨架（a ... of ...）仍能拿到部分 1/2-gram 分，因此用相对下降判断
    assert bad < good * 0.8
    assert bad < 0.7


def test_bleu_empty_prediction_is_zero() -> None:
    assert bleu_n([""], [["a bowl of rice"]])["BLEU-4"] == 0.0


def test_rouge_l_identical_and_disjoint() -> None:
    assert rouge_l("a bowl of rice", "a bowl of rice")["ROUGE-L"] == pytest.approx(1.0)
    assert rouge_l("completely different", "a bowl of rice")["ROUGE-L"] == pytest.approx(0.0)


def test_rouge_l_partial_overlap() -> None:
    score = rouge_l("a bowl of rice", "a bowl of pasta")["ROUGE-L"]
    assert 0.0 < score < 1.0


def test_cider_prefers_identical_caption() -> None:
    cider = CiderD()
    same = cider.compute_score(["a bowl of rice"], [["a bowl of rice"]])["CIDEr-D"]
    other = cider.compute_score(["a bowl of rice"], [["a plate of pasta"]])["CIDEr-D"]
    assert same > other
    assert same == pytest.approx(10.0, abs=1e-6)  # 单句单参考时 TF-IDF 余弦为 1，×10


def test_compute_caption_metrics_reports_reference_count() -> None:
    predictions = {"a": "a bowl of rice", "b": "a plate of pasta"}
    references = {"a": ["a bowl of rice"], "b": ["a bowl of pasta"]}
    metrics = compute_caption_metrics(predictions, references)
    assert metrics["num_samples"] == 2
    # 单参考必须如实上报（报告 2.2 的评测限制）
    assert metrics["num_references"] == pytest.approx(1.0)
    assert metrics["SPICE"] is None
    assert 0.0 < metrics["BLEU-4"] <= 1.0
    assert metrics["CIDEr-D"] > 0


def test_compute_caption_metrics_requires_overlap() -> None:
    with pytest.raises(ValueError):
        compute_caption_metrics({"a": "x"}, {"b": ["y"]})


# --------------------------------------------------------------------------- #
# 多标签 F1 与口径
# --------------------------------------------------------------------------- #
def test_multilabel_f1_hand_computed() -> None:
    truth = np.array([[1, 0], [0, 1]], dtype=np.int8)
    pred = np.array([[1, 0], [1, 1]], dtype=np.int8)
    metrics = multilabel_f1(truth, pred)
    # micro: tp=2, fp=1, fn=0 → p=2/3, r=1 → f1=0.8
    assert metrics["micro_f1"] == pytest.approx(0.8, abs=1e-6)
    # macro: 类0 f1=1，类1 f1=0.6667 → 0.8333
    assert metrics["macro_f1"] == pytest.approx((1.0 + 2 * 0.5 * 1.0 / 1.5) / 2, abs=1e-6)
    assert metrics["num_classes_in_macro"] == 2


def test_multilabel_f1_perfect() -> None:
    truth = np.array([[1, 0, 1]], dtype=np.int8)
    metrics = multilabel_f1(truth, truth.copy())
    assert metrics["micro_f1"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)
    # 第 2 类既无正样本也无预测 → 0/0，按报告 5.8 的做法**排除**在 macro 之外，
    # 但仍在 per_class 里保留，供逐类排查
    assert metrics["num_classes_in_macro"] == 2
    assert metrics["num_classes_requested"] == 3
    assert len(metrics["per_class"]) == 3


def test_multilabel_f1_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        multilabel_f1(np.zeros((2, 3)), np.zeros((2, 4)))


def test_select_class_scope_counts() -> None:
    # 测试集出现 0/2/3；训练集频次 10/2/4/0
    scope = select_class_scope([5, 0, 3, 1], [10, 2, 4, 0], freq_threshold=5)
    assert scope["auxiliary_scope"]["num_classes"] == 3
    assert scope["main_scope"]["num_classes"] == 1
    assert scope["main_scope"]["class_indices"] == [0]
    assert scope["main_scope"]["coverage_of_test_items"] == pytest.approx(5 / 9, abs=1e-3)
    assert scope["unseen_classes"]["class_indices"] == [3]


def test_select_class_scope_without_train_counts() -> None:
    scope = select_class_scope([0, 2, 0])
    assert scope["auxiliary_scope"]["num_classes"] == 1
    assert "main_scope" not in scope


def test_expand_threshold_grid() -> None:
    grid = expand_threshold_grid([0.05, 0.95, 0.05])
    assert len(grid) == 19
    assert grid[0] == pytest.approx(0.05)
    assert grid[-1] == pytest.approx(0.95)
    assert expand_threshold_grid([0.5]) == [0.5]
    assert expand_threshold_grid([]) == [0.5]


def test_select_threshold_picks_best_micro_f1() -> None:
    truth = np.array([[1, 0], [0, 1]], dtype=np.int8)
    scores = np.array([[0.9, 0.2], [0.4, 0.8]])
    # 阈值 0.5 时完全正确；0.3 会把 (1,0) 也预测为正 → micro 下降
    best = select_threshold(truth, scores, grid=[0.3, 0.5, 0.7])
    assert best["threshold"] == pytest.approx(0.5)
    assert best["micro_f1"] == pytest.approx(1.0)


def test_coverage_strata_boundaries() -> None:
    labels = coverage_strata([1.0, 0.99, 0.95, 0.7, 0.2, float("nan")])
    assert labels == [
        "full>=0.99",
        "full>=0.99",
        "partial 0.9-0.99",
        "incomplete 0.5-0.9",
        "severe <0.5",
        "unknown",
    ]


def test_stratified_f1_splits_by_coverage() -> None:
    truth = np.array([[1, 0], [0, 1]], dtype=np.int8)
    pred = truth.copy()
    result = stratified_f1(truth, pred, [1.0, 0.3])
    assert result["full>=0.99"]["num_samples"] == 1
    assert result["severe <0.5"]["num_samples"] == 1
    assert result["full>=0.99"]["micro_f1"] == pytest.approx(1.0)


def test_prediction_count_stats() -> None:
    truth = np.array([[1, 0, 0], [0, 1, 1]], dtype=np.int8)
    pred = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8)
    stats = prediction_count_stats(pred, truth)
    assert stats["true_items_mean"] == pytest.approx(1.5)
    assert stats["predicted_items_mean"] == pytest.approx(2.0)
    assert stats["abs_diff_mean"] == pytest.approx(0.5)
    assert stats["bias"] == pytest.approx(0.5)  # 过预测方向为正


# --------------------------------------------------------------------------- #
# 回归
# --------------------------------------------------------------------------- #
def test_regression_metrics_basic() -> None:
    metrics = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 5.0])
    assert metrics["mae"] == pytest.approx(2 / 3, abs=1e-4)
    assert metrics["mse"] == pytest.approx(4 / 3, abs=1e-4)
    assert metrics["rmse"] == pytest.approx(math.sqrt(4 / 3), abs=1e-4)
    assert metrics["n"] == 3


def test_regression_metrics_honours_mask() -> None:
    kept = regression_metrics([1.0, 100.0], [1.0, 0.0], mask=[1, 0])
    assert kept["mae"] == pytest.approx(0.0)
    assert kept["n"] == 1


def test_naive_baselines() -> None:
    result = naive_baselines([10.0, 20.0], train_mean=15.0, train_median=15.0)
    assert result["mean_baseline_mae"] == pytest.approx(5.0)
    assert result["median_baseline_mae"] == pytest.approx(5.0)
    assert result["zero_baseline_mae"] == pytest.approx(15.0)


def test_bucket_report_covers_all_samples() -> None:
    scores = [10.0, 20.0, 30.0, 40.0]
    report = bucket_report(scores, scores, scores)
    assert len(report) == 4
    total = sum(item["n"] for item in report.values())
    assert total == 4


def test_stratified_regression() -> None:
    result = stratified_regression(
        [1.0, 2.0, 3.0], [1.0, 2.0, 10.0], ["full", "full", "severe"]
    )
    assert result["full"]["mae"] == pytest.approx(0.0)
    assert result["severe"]["mae"] == pytest.approx(7.0)
