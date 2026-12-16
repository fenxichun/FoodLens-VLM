"""选做③ 第一层两臂（S / M）的模型与损失测试。

只验证形状、接口与"与任务二损失口径一致"，全部用随机张量 + ``pretrained=False``，
不下载权重、不需要 GPU、不需要数据集。
"""

from __future__ import annotations

import pytest
import torch

from models.nutrition.nutrition_arms import (
    IngredientNutritionModel,
    NutritionOnlyModel,
    build_nutrition_arm,
)
from src.training.losses import (
    IngredientNutritionLoss,
    MultiTaskLoss,
    NutritionRegressionLoss,
    nutrition_smooth_l1,
)
from src.utils.config import load_config

torch.manual_seed(0)
torch.set_num_threads(2)


# --------------------------------------------------------------------------- #
# 装配与形状
# --------------------------------------------------------------------------- #
def test_nutrition_only_from_config_forward(project_root) -> None:
    config = load_config(
        project_root / "configs" / "nutrition" / "nutrition_only.yaml",
        overrides={"model.backbone.pretrained": False},
    )
    model = build_nutrition_arm(config).eval()
    assert isinstance(model, NutritionOnlyModel)
    with torch.no_grad():
        output = model(torch.randn(2, 3, 224, 224))
    assert set(output) == {"nutrition_pred"}
    assert output["nutrition_pred"].shape == (2, 5)


def test_ingredient_nutrition_from_config_forward(project_root) -> None:
    class_names = [f"class_{index}" for index in range(8)]
    config = load_config(
        project_root / "configs" / "nutrition" / "ingredient_nutrition.yaml",
        overrides={
            "model.backbone.pretrained": False,
            "model.backbone.out_dim": 64,
            "model.num_classes": 8,
        },
    )
    model = IngredientNutritionModel.from_config(config, class_names=class_names).eval()
    with torch.no_grad():
        output = model(torch.randn(2, 3, 224, 224))
    assert output["cls_logits"].shape == (2, 8)
    assert output["nutrition_pred"].shape == (2, 5)
    assert output["attention"].shape == (2, 49)
    assert "weight_pred" not in output  # 臂 M 没有重量分支


def test_build_nutrition_arm_rejects_unknown_name(project_root) -> None:
    config = load_config(
        project_root / "configs" / "nutrition" / "nutrition_only.yaml",
        overrides={"model.name": "bogus", "model.backbone.pretrained": False},
    )
    with pytest.raises(ValueError, match="未知的营养估计臂"):
        build_nutrition_arm(config)


def test_ingredient_nutrition_requires_class_names(project_root) -> None:
    config = load_config(
        project_root / "configs" / "nutrition" / "ingredient_nutrition.yaml",
        overrides={"model.backbone.pretrained": False, "model.num_classes": 8},
    )
    with pytest.raises(ValueError, match="class_names"):
        build_nutrition_arm(config)


# --------------------------------------------------------------------------- #
# 损失：与 MultiTaskLoss 的对应分项数值一致
# --------------------------------------------------------------------------- #
def _batch() -> dict:
    return {
        "labels": torch.tensor([[1.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
        "neg_weight": torch.tensor([1.0, 0.7]),
        "weight_target": torch.rand(2, 4),
        "weight_mask": torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
        "regression": torch.rand(2, 5),
        "regression_mask": torch.ones(2, 5),
        "coverage": torch.tensor([1.0, 0.7]),
    }


def test_nutrition_regression_loss_matches_multitask_nutrition_term() -> None:
    class_weights = [1.0, 1.0, 0.5, 0.5]
    multi = MultiTaskLoss(
        num_classes=4,
        lambda_classification=0.0,
        lambda_weight=0.0,
        lambda_nutrition=1.0,
        class_weights=class_weights,
    )
    single = NutritionRegressionLoss(beta=1.0)
    batch = _batch()
    predictions = {
        "cls_logits": torch.randn(2, 4),
        "weight_pred": torch.randn(2, 4),
        "nutrition_pred": torch.randn(2, 5),
    }
    loss_multi, _ = multi(predictions, batch)
    loss_single, breakdown = single({"nutrition_pred": predictions["nutrition_pred"]}, batch)
    assert loss_single.item() == pytest.approx(loss_multi.item(), rel=1e-6)
    assert breakdown.classification == 0.0 and breakdown.weight == 0.0
    assert breakdown.total == pytest.approx(loss_single.item(), rel=1e-6)


def test_ingredient_nutrition_loss_matches_multitask_without_weight() -> None:
    class_weights = [1.0, 0.8, 0.5, 0.3]
    multi = MultiTaskLoss(
        num_classes=4,
        lambda_classification=1.0,
        lambda_weight=0.0,
        lambda_nutrition=1.0,
        class_weights=class_weights,
    )
    two_head = IngredientNutritionLoss(
        num_classes=4,
        lambda_classification=1.0,
        lambda_nutrition=1.0,
        class_weights=class_weights,
    )
    batch = _batch()
    predictions = {
        "cls_logits": torch.randn(2, 4),
        "weight_pred": torch.randn(2, 4),
        "nutrition_pred": torch.randn(2, 5),
    }
    loss_multi, breakdown_multi = multi(predictions, batch)
    # 臂 M 的 forward 不需要 weight_pred / weight_target / weight_mask
    loss_arm, breakdown_arm = two_head(
        {"cls_logits": predictions["cls_logits"], "nutrition_pred": predictions["nutrition_pred"]}, batch
    )
    assert loss_arm.item() == pytest.approx(loss_multi.item(), rel=1e-6)
    assert breakdown_arm.classification == pytest.approx(breakdown_multi.classification, rel=1e-6)
    assert breakdown_arm.nutrition == pytest.approx(breakdown_multi.nutrition, rel=1e-6)
    assert breakdown_arm.weight == 0.0


def test_nutrition_smooth_l1_weighted_matches_multitask() -> None:
    class_weights = [1.0, 1.0, 0.5, 0.5]
    multi = MultiTaskLoss(num_classes=4, lambda_weight=0.0, coverage_weighted_total=True)
    batch = _batch()
    predictions = {
        "cls_logits": torch.randn(2, 4),
        "weight_pred": torch.randn(2, 4),
        "nutrition_pred": torch.randn(2, 5),
    }
    _, breakdown = multi(predictions, batch)
    expected = nutrition_smooth_l1(
        predictions["nutrition_pred"], batch["regression"], batch["regression_mask"],
        beta=1.0, sample_weights=batch["coverage"],
    )
    assert breakdown.nutrition == pytest.approx(expected.item(), rel=1e-6)


def test_arm_losses_from_config(project_root) -> None:
    single_cfg = load_config(project_root / "configs" / "nutrition" / "nutrition_only.yaml")
    two_head_cfg = load_config(project_root / "configs" / "nutrition" / "ingredient_nutrition.yaml")
    assert isinstance(NutritionRegressionLoss.from_config(single_cfg), NutritionRegressionLoss)
    loss = IngredientNutritionLoss.from_config(two_head_cfg, num_classes=4)
    assert loss.lambda_weight == 0.0
    assert loss.class_weights is None  # 配置里 use_class_weights=false（对齐 A3）
