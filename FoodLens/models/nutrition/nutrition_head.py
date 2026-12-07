"""分支③ 营养与总重头：512 → 256 → 5 的 MLP。

5 个输出的顺序固定为 :data:`~src.data.nutrition5k_dataset.NUTRITION_TARGET_KEYS`：

``total_weight_g`` / ``total_calories_kcal`` / ``protein_g`` / ``fat_g`` / ``carbohydrate_g``

其中总重与热量在 log1p 空间监督（右偏严重），三大营养素在原空间。哪些目标用了 log
由 ``log_targets`` 决定，模型把它作为属性保存，JSON 拼装时据此还原——避免"训练用 log、
推理忘还原"这类静默错误。
"""

from __future__ import annotations

import logging
from typing import Dict, Sequence

import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["NUTRITION_OUTPUTS", "NutritionHead"]

LOGGER = logging.getLogger("foodlens.models.nutrition.nutrition_head")

#: 输出顺序（与数据集的 NUTRITION_TARGET_KEYS 一致）
NUTRITION_OUTPUTS: tuple = (
    "total_weight_g",
    "total_calories_kcal",
    "protein_g",
    "fat_g",
    "carbohydrate_g",
)


class NutritionHead(nn.Module):
    """两层 MLP，输出 5 维（log/原空间混合）。"""

    def __init__(
        self,
        in_dim: int = 512,
        hidden_dim: int = 256,
        num_outputs: int = len(NUTRITION_OUTPUTS),
        dropout: float = 0.2,
        log_targets: Sequence[bool] = (True, True, False, False, False),
    ) -> None:
        super().__init__()
        if len(log_targets) != num_outputs:
            raise ValueError(f"log_targets 长度 {len(log_targets)} 与 num_outputs {num_outputs} 不一致")
        self.num_outputs = int(num_outputs)
        self.log_targets = [bool(flag) for flag in log_targets]
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_outputs),
        )
        nn.init.xavier_uniform_(self.mlp[0].weight)
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.xavier_uniform_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, features: Tensor) -> Dict[str, Tensor]:
        """返回 ``{"nutrition": (B, 5)}``（仍在各自监督空间）。"""
        return {"nutrition": self.mlp(features)}

    def to_original_space(self, predictions: Tensor) -> Tensor:
        """把 log 监督的那几维还原到原空间（其余保持）。

        这是上报与 JSON 拼装的唯一入口，保证"训练空间"与"报告空间"不会混淆。
        """
        if predictions.dim() != 2 or predictions.size(-1) != self.num_outputs:
            raise ValueError(
                f"期望 (B, {self.num_outputs}) 的张量，收到 {tuple(predictions.shape)}"
            )
        columns = []
        for index in range(self.num_outputs):
            column = predictions[:, index]
            if self.log_targets[index]:
                column = torch.expm1(column.clamp(max=9.0))
            columns.append(column.unsqueeze(1))
        restored = torch.cat(columns, dim=1)
        # 与 2.3.4 的数值合法区间对齐：重量 (0, 3200]，热量 [0, 4200]，营养素 >= 0
        upper = torch.tensor([3200.0, 4200.0, 400.0, 400.0, 800.0], device=restored.device)
        # clamp_min/clamp_max 分开调用：torch.clamp 不接受 float min 与 Tensor max 的混用
        return restored.clamp_min(0.0).clamp_max(upper)
