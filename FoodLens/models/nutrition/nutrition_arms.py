"""选做③ 第一层：单张 RGB 图像的营养估计（臂 S / 臂 M 两个模型）。

只输入一张普通食物 RGB 图像，输出 5 个标量（顺序与 :data:`NUTRITION_OUTPUTS` 一致）：
总重、总热量、蛋白质、脂肪、碳水。复用任务二的骨干与营养头，**不引入任何外部数据集**
（只用 Nutrition5k 学生版的同一划分）。

两点对照设计：

* **臂 S** ``nutrition_only``：ResNet-101 骨干 → 全局向量 → 营养头（5 维）。
  没有任何食材监督，只最小化分支③ 的掩码 SmoothL1。
* **臂 M** ``ingredient_nutrition``：在 S 上再加分支① 的多标签食材头（158 类），
  去掉任务二模型 I 的分支②（逐食材重量）。损失 = 食材 BCE + 营养 SmoothL1。

于是三点构成逐项加监督的消融梯：**S（只有营养）→ M（+食材识别）→ A3（+食材+重量）**，
回答的正是开题 J2 的问题「食材识别是否助益营养预测」；
S 与 M 的差 = 食材监督的增量，M 与模型 I A3 的差 = 逐食材重量分支的增量。

接口约定：
    臂 S ``forward`` → ``{"nutrition_pred": (B, 5)}``
    臂 M ``forward`` → ``{"cls_logits": (B, C), "nutrition_pred": (B, 5), "attention": (B, N)}``
``nutrition_pred`` 仍在各自监督空间（总重/热量是 log1p，营养素原空间），
还原统一走 :meth:`NutritionHead.to_original_space`。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Sequence

import torch.nn as nn
from torch import Tensor

from .backbone import ResNet101Backbone
from .ingredient_head import IngredientHead
from .nutrition_head import NutritionHead

__all__ = [
    "NUTRITION_ARM_MODELS",
    "IngredientNutritionModel",
    "NutritionOnlyModel",
    "build_nutrition_arm",
]

LOGGER = logging.getLogger("foodlens.models.nutrition.nutrition_arms")


def _model_section(config: Any) -> Dict[str, Any]:
    """取配置的 ``model`` 段（支持 Config 对象与普通映射）。"""
    if hasattr(config, "get_path"):
        return dict(config.get_path("model", {}) or {})
    return dict(config.get("model", {}) or {})


def _build_backbone(section: Dict[str, Any], expected_name: str) -> ResNet101Backbone:
    """按任务二同一约定构建骨干，并拒绝写错的骨干名（避免静默换结构）。"""
    backbone_cfg = dict(section.get("backbone", {}) or {})
    if str(backbone_cfg.get("name", "resnet101")).lower() not in {"resnet101", "resnet"}:
        raise ValueError(
            f"{expected_name} 的骨干必须是 ResNet-101，配置里是 {backbone_cfg.get('name')!r}"
        )
    return ResNet101Backbone(
        pretrained=bool(backbone_cfg.get("pretrained", True)),
        freeze=bool(backbone_cfg.get("freeze", False)),
        out_dim=int(backbone_cfg.get("out_dim", 512)),
        weights_path=backbone_cfg.get("weights_path"),
    )


def _build_nutrition_head(config: Any, section: Dict[str, Any], in_dim: int) -> NutritionHead:
    """营养头：输入维度 / 隐藏维 / 监督空间（log_targets）必须与数据配置一致。"""
    heads_cfg = dict(section.get("heads", {}) or {})
    if hasattr(config, "get_path"):
        log_targets = config.get_path("data.log_targets", [True, True, False, False, False])
    else:
        log_targets = dict(config.get("data", {}) or {}).get(
            "log_targets", [True, True, False, False, False]
        )
    return NutritionHead(
        in_dim=in_dim,
        hidden_dim=int(heads_cfg.get("nutrition_hidden_dim", 256)),
        dropout=float(heads_cfg.get("dropout", 0.2)),
        log_targets=log_targets,
    )


class NutritionOnlyModel(nn.Module):
    """臂 S：单任务营养回归（骨干 + 5 维营养头）。

    骨干输出与模型 I 完全一致（:class:`ResNet101Backbone`：1×1 降维到 512 后做
    LayerNorm，``pooled`` = 49 个 token 的均值），营养头的输入也是 ``pooled``，
    因此臂 S 与模型 I 的分支③ 是同一函数族，差别只在有没有别的监督信号。
    """

    def __init__(self, backbone: ResNet101Backbone, nutrition_head: NutritionHead) -> None:
        super().__init__()
        self.backbone = backbone
        self.nutrition_head = nutrition_head

    @classmethod
    def from_config(cls, config: Any) -> "NutritionOnlyModel":
        section = _model_section(config)
        if str(section.get("name", "nutrition_only")) != "nutrition_only":
            raise ValueError(f"模型名必须是 nutrition_only，配置里是 {section.get('name')!r}")
        backbone = _build_backbone(section, "nutrition_only")
        nutrition_head = _build_nutrition_head(config, section, in_dim=backbone.out_dim)
        return cls(backbone=backbone, nutrition_head=nutrition_head)

    def forward(self, images: Tensor) -> Dict[str, Tensor]:
        """返回 ``{"nutrition_pred": (B, 5)}``（监督空间）。"""
        features = self.backbone(images)
        nutrition = self.nutrition_head(features["pooled"])
        return {"nutrition_pred": nutrition["nutrition"]}


class IngredientNutritionModel(nn.Module):
    """臂 M：食材识别 + 营养回归两头模型（无逐食材重量分支）。

    食材头与营养头都复用模型 I 的同一实现；``attention`` 仅供诊断（模型 I 的
    JSON 拼装不在这里，因为选做③ 的交付物只有 5 个标量）。
    """

    def __init__(
        self,
        backbone: ResNet101Backbone,
        ingredient_head: IngredientHead,
        nutrition_head: NutritionHead,
        class_names: Sequence[str],
        threshold: float = 0.5,
    ) -> None:
        super().__init__()
        if len(class_names) != ingredient_head.num_classes:
            raise ValueError(
                f"class_names 长度 {len(class_names)} 与分类头维度 {ingredient_head.num_classes} 不一致"
            )
        self.backbone = backbone
        self.ingredient_head = ingredient_head
        self.nutrition_head = nutrition_head
        self.class_names = list(class_names)
        self.threshold = float(threshold)

    @classmethod
    def from_config(cls, config: Any, class_names: Sequence[str]) -> "IngredientNutritionModel":
        section = _model_section(config)
        if str(section.get("name", "ingredient_nutrition")) != "ingredient_nutrition":
            raise ValueError(f"模型名必须是 ingredient_nutrition，配置里是 {section.get('name')!r}")
        if "num_classes" in section and int(section["num_classes"]) != len(class_names):
            raise ValueError(
                f"配置 num_classes={section['num_classes']} 与映射表类别数 {len(class_names)} 不一致，"
                "请重新生成 data/metadata/label_map.json 后再训练"
            )
        backbone = _build_backbone(section, "ingredient_nutrition")
        heads_cfg = dict(section.get("heads", {}) or {})
        ingredient_head = IngredientHead(
            num_classes=len(class_names),
            in_dim=backbone.out_dim,
            hidden_dim=heads_cfg.get("attention_hidden_dim"),
            dropout=float(heads_cfg.get("dropout", 0.2)),
        )
        nutrition_head = _build_nutrition_head(config, section, in_dim=backbone.out_dim)
        return cls(
            backbone=backbone,
            ingredient_head=ingredient_head,
            nutrition_head=nutrition_head,
            class_names=class_names,
            threshold=float(section.get("threshold", 0.5)),
        )

    def forward(self, images: Tensor) -> Dict[str, Tensor]:
        """返回 ``cls_logits (B,C)`` / ``nutrition_pred (B,5)`` / ``attention (B,N)``。"""
        features = self.backbone(images)
        ingredient = self.ingredient_head(features["tokens"])
        nutrition = self.nutrition_head(features["pooled"])
        return {
            "cls_logits": ingredient["logits"],
            "nutrition_pred": nutrition["nutrition"],
            "attention": ingredient["attention"],
        }


#: 模型名 → 类（训练/评测脚本按配置 ``model.name`` 查表）
NUTRITION_ARM_MODELS = {
    "nutrition_only": NutritionOnlyModel,
    "ingredient_nutrition": IngredientNutritionModel,
}


def build_nutrition_arm(config: Any, class_names: Optional[Sequence[str]] = None) -> nn.Module:
    """按 ``model.name`` 构建臂 S / 臂 M。臂 M 必须给 ``class_names``，臂 S 忽略它。"""
    section = _model_section(config)
    name = str(section.get("name", ""))
    if name == "nutrition_only":
        return NutritionOnlyModel.from_config(config)
    if name == "ingredient_nutrition":
        if not class_names:
            raise ValueError("臂 M（ingredient_nutrition）必须提供 class_names（读取 label_map）")
        return IngredientNutritionModel.from_config(config, class_names=class_names)
    raise ValueError(f"未知的营养估计臂: {name!r}（可选 {sorted(NUTRITION_ARM_MODELS)}）")
