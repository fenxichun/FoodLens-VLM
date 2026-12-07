"""模型 I：CNN 多任务预测（三分支），并负责按 Schema 拼装 JSON。

这里要强调开题报告 2.3.2 的定位：**模型 I 是判别式多任务预测，不是序列生成**。
JSON 由代码拼装，因此「Schema 合法率 100%」是构造保证，而不是模型能力。

拼装规则（5.5.4）：

* 取 ``p_c > tau`` 的类，配分支②的对应重量；
* 按食材名字母序排序输出（数据中 38.9% 的样本本就按此序，可减少不一致）；
* 再填分支③的 5 个标量；
* 附带一致性提示：``Σ重量`` 与 ``总重`` 的偏差**记录为诊断指标**，不强制相等。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from .backbone import ResNet101Backbone
from .ingredient_head import IngredientHead
from .nutrition_head import NutritionHead
from .weight_head import WeightHead

__all__ = ["CNNMultiTaskNutrition"]

LOGGER = logging.getLogger("foodlens.models.nutrition.cnn_multitask")


class CNNMultiTaskNutrition(nn.Module):
    """共享骨干 + 三个分支。"""

    def __init__(
        self,
        backbone: ResNet101Backbone,
        ingredient_head: IngredientHead,
        weight_head: WeightHead,
        nutrition_head: NutritionHead,
        class_names: Sequence[str],
        threshold: float = 0.5,
    ) -> None:
        super().__init__()
        if len(class_names) != ingredient_head.num_classes:
            raise ValueError(
                f"class_names 长度 {len(class_names)} 与分类头维度 {ingredient_head.num_classes} 不一致"
            )
        if len(class_names) != weight_head.num_classes:
            raise ValueError(
                f"class_names 长度 {len(class_names)} 与重量头维度 {weight_head.num_classes} 不一致"
            )
        self.backbone = backbone
        self.ingredient_head = ingredient_head
        self.weight_head = weight_head
        self.nutrition_head = nutrition_head
        self.class_names: List[str] = list(class_names)
        self.threshold = float(threshold)

    # -- 构造 ------------------------------------------------------------- #
    @classmethod
    def from_config(cls, config: Any, class_names: Sequence[str]) -> "CNNMultiTaskNutrition":
        """从 ``configs/nutrition/cnn_multitask.yaml`` 构建。"""
        section: Mapping[str, Any] = config.get_path("model", {}) if hasattr(config, "get_path") else {}
        backbone_cfg = section.get("backbone", {})
        num_classes = len(class_names)
        # 配置里的结构名只用于防错配（不是多态开关）：模型 I 的骨干固定是 ResNet-101
        if str(section.get("name", "cnn_multitask")) != "cnn_multitask":
            raise ValueError(f"模型名必须是 cnn_multitask，配置里是 {section.get('name')!r}")
        if str(backbone_cfg.get("name", "resnet101")).lower() not in {"resnet101", "resnet"}:
            raise ValueError(
                f"模型 I 的骨干必须是 ResNet-101，配置里是 {backbone_cfg.get('name')!r}"
            )
        if "num_classes" in section and int(section["num_classes"]) != num_classes:
            raise ValueError(
                f"配置 num_classes={section['num_classes']} 与映射表类别数 {num_classes} 不一致，"
                "请重新生成 data/metadata/label_map.json 后再训练"
            )
        backbone = ResNet101Backbone(
            pretrained=bool(backbone_cfg.get("pretrained", True)),
            freeze=bool(backbone_cfg.get("freeze", False)),
            out_dim=int(backbone_cfg.get("out_dim", 512)),
            weights_path=backbone_cfg.get("weights_path"),
        )
        heads_cfg = section.get("heads", {})
        ingredient_head = IngredientHead(
            num_classes=num_classes,
            in_dim=backbone.out_dim,
            hidden_dim=heads_cfg.get("attention_hidden_dim"),
            dropout=float(heads_cfg.get("dropout", 0.2)),
        )
        weight_head = WeightHead(
            num_classes=num_classes,
            in_dim=backbone.out_dim,
            hidden_dim=int(heads_cfg.get("weight_hidden_dim", 512)),
            dropout=float(heads_cfg.get("dropout", 0.2)),
        )
        log_targets = config.get_path("data.log_targets", [True, True, False, False, False])
        nutrition_head = NutritionHead(
            in_dim=backbone.out_dim,
            hidden_dim=int(heads_cfg.get("nutrition_hidden_dim", 256)),
            dropout=float(heads_cfg.get("dropout", 0.2)),
            log_targets=log_targets,
        )
        return cls(
            backbone=backbone,
            ingredient_head=ingredient_head,
            weight_head=weight_head,
            nutrition_head=nutrition_head,
            class_names=class_names,
            threshold=float(section.get("threshold", 0.5)),
        )

    # -- 前向 ------------------------------------------------------------- #
    def forward(self, images: Tensor) -> Dict[str, Tensor]:
        """返回三分支输出 + 注意力权重。

        ``cls_logits`` ``(B, 158)``、``weight_pred`` ``(B, 158)``（log1p 空间）、
        ``nutrition_pred`` ``(B, 5)``（各自监督空间）、``attention`` ``(B, 49)``。
        """
        features = self.backbone(images)
        ingredient = self.ingredient_head(features["tokens"])
        weight = self.weight_head(features["pooled"])
        nutrition = self.nutrition_head(features["pooled"])
        return {
            "cls_logits": ingredient["logits"],
            "weight_pred": weight["log_weights"],
            "nutrition_pred": nutrition["nutrition"],
            "attention": ingredient["attention"],
        }

    # -- JSON 拼装 -------------------------------------------------------- #
    def assemble_json(
        self,
        cls_logits: Tensor,
        weight_log: Tensor,
        nutrition_pred: Tensor,
        threshold: Optional[float] = None,
        min_items: int = 1,
    ) -> Dict[str, Any]:
        """单条样本 → Schema 合规的 JSON 字典 + 诊断信息。

        Parameters
        ----------
        cls_logits:
            ``(158,)``。
        weight_log:
            ``(158,)`` log1p 空间重量。
        nutrition_pred:
            ``(5,)``，按 ``NUTRITION_OUTPUTS`` 顺序，仍在监督空间。
        threshold:
            覆盖模型默认 ``tau``（验证集按 micro-F1 选出，见 5.5.4）。
        min_items:
            若没有任何类超过阈值，至少输出概率最高的 ``min_items`` 个类，
            并把 ``fallback_top1`` 记进诊断——不静默输出空 items。
        """
        tau = float(self.threshold if threshold is None else threshold)
        probs = torch.sigmoid(cls_logits.detach())
        selected = torch.nonzero(probs > tau, as_tuple=False).flatten().tolist()
        fallback = False
        if len(selected) < min_items:
            top = torch.topk(probs, k=min(min_items, probs.numel())).indices.tolist()
            selected = sorted(set(selected) | set(top))
            fallback = True

        grams = WeightHead.to_grams(weight_log.detach())
        items = [
            {"name": self.class_names[index], "weight_g": round(float(grams[index].item()), 1)}
            for index in selected
        ]
        items.sort(key=lambda item: item["name"])  # 字母序，与 38.9% 的标注一致

        values = self.nutrition_head.to_original_space(nutrition_pred.detach().unsqueeze(0))[0]
        payload = {
            "items": items,
            "total_weight_g": round(float(values[0].item()), 1),
            "total_calories_kcal": round(float(values[1].item()), 1),
            "protein_g": round(float(values[2].item()), 2),
            "fat_g": round(float(values[3].item()), 2),
            "carbohydrate_g": round(float(values[4].item()), 2),
        }

        item_sum = sum(item["weight_g"] for item in items)
        total_weight = payload["total_weight_g"]
        deviation = abs(item_sum - total_weight) / total_weight if total_weight > 0 else None
        computed_kcal = (
            4.0 * payload["protein_g"] + 9.0 * payload["fat_g"] + 4.0 * payload["carbohydrate_g"]
        )
        calories = payload["total_calories_kcal"]
        macro_deviation = abs(computed_kcal - calories) / calories if calories > 0 else None

        diagnostics = {
            "num_items": len(items),
            "threshold": tau,
            "fallback_top1": fallback,
            "sum_item_weight_g": round(item_sum, 2),
            "sum_vs_total_relative_error": None if deviation is None else round(deviation, 4),
            "macro_vs_calories_relative_error": None
            if macro_deviation is None
            else round(macro_deviation, 4),
            "consistency_note": (
                "Σ食材重量与总重是独立估计，二者不保证相等（数据中仅 45.6% 的样本相等）"
            ),
        }
        return {"json": payload, "diagnostics": diagnostics}

    @torch.no_grad()
    def predict(self, images: Tensor, threshold: Optional[float] = None) -> List[Dict[str, Any]]:
        """批量推理并拼装 JSON（推理脚本直接调这个）。"""
        outputs = self.forward(images)
        results: List[Dict[str, Any]] = []
        for index in range(images.size(0)):
            results.append(
                self.assemble_json(
                    outputs["cls_logits"][index],
                    outputs["weight_pred"][index],
                    outputs["nutrition_pred"][index],
                    threshold=threshold,
                )
            )
        return results
