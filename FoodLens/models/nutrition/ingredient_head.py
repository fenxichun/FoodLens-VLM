"""分支① 食材识别头：注意力池化 + 线性分类到 158 类（输出 logits，不含 sigmoid）。

为什么输出 logits 而不是概率：训练要用 ``binary_cross_entropy_with_logits`` 保证数值稳定，
推理时再统一 sigmoid。这样"未知标签掩码"与"分级负样本权重"可以放在损失里，
而不是污染模型接口（见 ``src.training.losses.masked_bce_with_logits``）。

同时返回注意力权重，用于类激活图式的弱监督定位分析（开题报告 2.4：不做检测，
但以类激活图做弱监督定位作为分析）。
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import torch.nn as nn
from torch import Tensor

from ..caption.attention import AttentionPooling

__all__ = ["IngredientHead"]

LOGGER = logging.getLogger("foodlens.models.nutrition.ingredient_head")


class IngredientHead(nn.Module):
    """``(B, N, D) → 注意力池化 → (B, D) → 线性 → (B, 158)``。"""

    def __init__(
        self,
        num_classes: int = 158,
        in_dim: int = 512,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.pooling = AttentionPooling(in_dim, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, num_classes),
        )
        nn.init.xavier_uniform_(self.classifier[1].weight)
        nn.init.zeros_(self.classifier[1].bias)

    def forward(self, tokens: Tensor, mask: Optional[Tensor] = None) -> Dict[str, Tensor]:
        """返回 ``{"logits": (B, C), "attention": (B, N), "pooled": (B, D)}``。"""
        pooled, weights = self.pooling(tokens, mask=mask)
        logits = self.classifier(pooled)
        return {"logits": logits, "attention": weights, "pooled": pooled}
