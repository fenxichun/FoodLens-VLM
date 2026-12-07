"""分支② 逐食材重量头：158 个类各输出一个标量（log1p 空间）。

三个必须守住的约束（开题报告 5.5.3）：

1. 只在**真实存在的类**上算损失——未出现的类重量没有定义，既非正也非负；
2. **不要求** ``Σ预测重量 = 总重``（审计已证明 54.4% 的样本上该等式不成立）；
3. 输出留在 log1p 空间，还原用 ``expm1``，避免大重量样本主导梯度。

这里提供 :meth:`WeightHead.to_grams`（原空间重量，供 JSON 拼装）与
:meth:`WeightHead.predict_with_mask`（原空间 + 掩码，供评测）；训练侧直接用 ``forward``
输出的 log 空间张量，以便与原空间指标并列报告（报告 5.8 要求两处都报）。
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["WeightHead"]

LOGGER = logging.getLogger("foodlens.models.nutrition.weight_head")


class WeightHead(nn.Module):
    """``(B, D) → MLP → (B, 158)``，输出为 ``log1p(重量/克)``。"""

    def __init__(
        self,
        num_classes: int = 158,
        in_dim: int = 512,
        hidden_dim: int = 512,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        nn.init.xavier_uniform_(self.mlp[0].weight)
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.xavier_uniform_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, features: Tensor) -> Dict[str, Tensor]:
        """返回 ``{"log_weights": (B, 158)}``（log1p 空间）。"""
        return {"log_weights": self.mlp(features)}

    @staticmethod
    def to_grams(log_weights: Tensor) -> Tensor:
        """``expm1`` 还原到克，并裁剪到合法区间 (0, 3200]（与 2.3.4 的数值校验一致）。"""
        grams = torch.expm1(log_weights.clamp(max=8.0))
        return grams.clamp(min=0.0, max=3200.0)

    @classmethod
    def predict_with_mask(
        cls, log_weights: Tensor, mask: Optional[Tensor] = None
    ) -> Dict[str, Tensor]:
        """返回原空间重量与掩码；mask 为 0 的位置记 0 克。"""
        grams = cls.to_grams(log_weights)
        if mask is not None:
            grams = grams * mask
        return {"weight_g": grams, "mask": mask}
