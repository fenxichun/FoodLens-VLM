"""任务二的共享骨干：ResNet-101 → 1×1 卷积降维 → 49 个 512 维 token + 全局向量。

开题报告 5.5.2 的结构说明：

* 取 layer4 的 ``7×7×2048`` 特征（224² 输入），经 1×1 卷积降到 512；
* 做两种取用——全局平均池化（512 维，供分支③）与 49 个空间 token（供分支①②）。

这里的 1×1 卷积用 ``nn.Conv1d(kernel_size=1)`` 实现（对展平后的 token 序列做逐位置线性变换），
与 ``nn.Conv2d(2048, 512, 1)`` 数学等价，但省掉一次 reshape，便于和 ViT 表示统一。

**不与任务一共用权重**：开题报告 5.1 已明确撤回"四项任务共享同一编码器"的说法，
任务二内部共享骨干，但与任务一 A/B1 的编码器是两套参数（E4 才检验跨任务初始化）。
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import torch.nn as nn
from torch import Tensor

from ..caption.encoder import ResNetGridEncoder

__all__ = ["ResNet101Backbone"]

LOGGER = logging.getLogger("foodlens.models.nutrition.backbone")


class ResNet101Backbone(nn.Module):
    """ResNet-101 骨干（输出降维后的 token 序列与全局表示）。"""

    def __init__(
        self,
        pretrained: bool = True,
        freeze: bool = False,
        out_dim: int = 512,
        weights_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.encoder = ResNetGridEncoder(
            pretrained=pretrained, freeze=freeze, weights_path=weights_path
        )
        self.out_dim = int(out_dim)
        self.reduce = nn.Conv1d(self.encoder.feature_dim, self.out_dim, kernel_size=1)
        self.norm = nn.LayerNorm(self.out_dim)

    @property
    def num_tokens(self) -> int:
        """224² 输入下的 token 数（49）。"""
        return self.encoder.num_tokens

    def forward(self, images: Tensor) -> Dict[str, Tensor]:
        """返回 ``{"tokens": (B, N, out_dim), "pooled": (B, out_dim)}``。"""
        encoded = self.encoder(images)
        grid = encoded["grid"]  # (B, N, 2048)
        tokens = self.reduce(grid.transpose(1, 2)).transpose(1, 2)  # (B, N, out_dim)
        tokens = self.norm(tokens)
        pooled = tokens.mean(dim=1)
        return {"tokens": tokens, "pooled": pooled}

    def train(self, mode: bool = True) -> "ResNet101Backbone":
        super().train(mode)
        # 冻结时保持 BN 的 running stats 不变（否则"冻结"名不副实）
        if not any(parameter.requires_grad for parameter in self.encoder.parameters()):
            self.encoder.eval()
        return self
