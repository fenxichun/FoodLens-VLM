"""注意力模块。

两个类，对应两种完全不同的用途，不要混用：

* :class:`AdditiveAttention` —— 结构 A 的 Bahdanau 加性注意力（Xu et al., 2015）：
  查询是 GRU 上一步隐状态，键与值同为 49 个网格特征，每步重算一次。
* :class:`AttentionPooling` —— 分支① 把 49 个 token 压成一个全局向量（单层自注意力池化），
  与解码器无关，只在需要“整图表示”时使用。

两者的区别是“要不要逐步解码”：前者随时间步变化，后者一次算完。
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = ["AdditiveAttention", "AttentionPooling"]


class AdditiveAttention(nn.Module):
    """加性（Bahdanau）注意力。

    .. math::
        e_{t,i} = w_2^\\top \\tanh(W_{1q} q_t + W_{1k} k_i), \\quad
        \\alpha_t = \\mathrm{softmax}(e_t), \\quad
        c_t = \\sum_i \\alpha_{t,i} v_i

    Parameters
    ----------
    query_dim:
        查询维度（GRU 隐状态 512）。
    feature_dim:
        键/值维度（ResNet-101 网格 2048）。
    attention_dim:
        打分前的公共隐层维度。
    """

    def __init__(self, query_dim: int, feature_dim: int, attention_dim: int = 512) -> None:
        super().__init__()
        self.query_proj = nn.Linear(query_dim, attention_dim, bias=False)
        self.key_proj = nn.Linear(feature_dim, attention_dim, bias=False)
        self.score = nn.Linear(attention_dim, 1, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in (self.query_proj, self.key_proj, self.score):
            nn.init.xavier_uniform_(module.weight)

    def forward(
        self, query: Tensor, keys: Tensor, values: Optional[Tensor] = None, mask: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """计算上下文向量与注意力权重。

        Parameters
        ----------
        query:
            ``(B, query_dim)`` 或 ``(B, T, query_dim)``（解码时 T=1）。
        keys:
            ``(B, N, feature_dim)``。
        values:
            默认与 ``keys`` 同源（键值共享），显式传入时用于非共享场景。
        mask:
            ``(B, N)``，True 表示可关注；用于屏蔽 padding token。

        Returns
        -------
        (context, weights)
            context ``(B, feature_dim)``（query 为 3 维时返回 ``(B, T, feature_dim)``），
            weights ``(B, N)``（或 ``(B, T, N)``）。
        """
        squeeze = query.dim() == 2
        if squeeze:
            query = query.unsqueeze(1)
        values = keys if values is None else values

        # (B, T, 1, A) + (B, 1, N, A) -> (B, T, N, A)
        projected_query = self.query_proj(query).unsqueeze(2)
        projected_key = self.key_proj(keys).unsqueeze(1)
        scores = self.score(torch.tanh(projected_query + projected_key)).squeeze(-1)  # (B, T, N)

        if mask is not None:
            scores = scores.masked_fill(~mask.bool().unsqueeze(1), float("-inf"))
        weights = F.softmax(scores, dim=-1)
        context = torch.bmm(weights, values)  # (B, T, feature_dim)
        if squeeze:
            return context.squeeze(1), weights.squeeze(1)
        return context, weights


class AttentionPooling(nn.Module):
    """单层自注意力加权池化：把 ``(B, N, D)`` 压成 ``(B, D)``。

    用途：任务二分支① 把 49 个空间 token 汇成一个 512 维表示再做分类。
    与直接平均池化相比，它能让模型把权重放到食材所在的位置上。
    """

    def __init__(self, feature_dim: int, hidden_dim: Optional[int] = None) -> None:
        super().__init__()
        hidden = hidden_dim or max(feature_dim // 2, 1)
        self.proj = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1, bias=False),
        )
        nn.init.xavier_uniform_(self.proj[0].weight)
        nn.init.zeros_(self.proj[0].bias)
        nn.init.xavier_uniform_(self.proj[2].weight)

    def forward(self, tokens: Tensor, mask: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """返回 ``(pooled, weights)``；weights 形状 ``(B, N)``，可用于类激活图分析。"""
        scores = self.proj(tokens)  # (B, N, 1)
        if mask is not None:
            scores = scores.masked_fill(~mask.bool().unsqueeze(-1), float("-inf"))
        weights = F.softmax(scores.squeeze(-1), dim=-1)  # (B, N)
        pooled = torch.bmm(weights.unsqueeze(1), tokens).squeeze(1)
        return pooled, weights
