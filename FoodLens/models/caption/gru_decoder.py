"""结构 A 的解码器：加性注意力 + 单层 GRU。

流程（开题报告 5.3）：

1. 初始隐状态 ``h0 = W_h · g + b_h``，用 **图像全局向量** 初始化，而不是零向量；
2. 每一步 ``h_t = GRU([x_t ; c_t], h_{t-1})``，``c_t`` 由注意力给出；
3. ``p_t = softmax(W_o h_t + b_o)``；
4. 训练用 Teacher-Forcing（输入真值上一词），推理用自回归（输入自己的上一步）。

关于 ``pack_padded_sequence``：报告提到用它剔除填充位。那是"整句一次性送入 RNN"的做法；
本实现是**逐步解码 + 每步注意力**，序列不是一次性过 RNN 的，因此改为在交叉熵里用
``ignore_index=pad`` 遮蔽填充位（见 :func:`src.training.losses.sequence_cross_entropy`），
两者目标一致：``<pad>`` 不参与梯度。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .attention import AdditiveAttention

__all__ = ["GRUDecoder"]

LOGGER = logging.getLogger("foodlens.models.caption.gru")


class GRUDecoder(nn.Module):
    """单层 GRUCell + 加性注意力的自回归解码器。

    Parameters
    ----------
    vocab_size:
        词表大小（含 4 个特殊符号）。
    feature_dim:
        编码器特征维度（ResNet-101 为 2048）。
    embed_dim:
        词嵌入维度。
    hidden_dim:
        GRU 隐状态维度（报告取 512）。
    attention_dim:
        注意力打分隐层维度。
    """

    def __init__(
        self,
        vocab_size: int,
        feature_dim: int = 2048,
        embed_dim: int = 512,
        hidden_dim: int = 512,
        attention_dim: int = 512,
        dropout: float = 0.3,
        pad_index: int = 0,
        start_index: int = 1,
        end_index: int = 2,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.pad_index = int(pad_index)
        self.start_index = int(start_index)
        self.end_index = int(end_index)

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_index)
        self.init_hidden = nn.Linear(feature_dim, hidden_dim)
        self.attention = AdditiveAttention(hidden_dim, feature_dim, attention_dim)
        self.gru_cell = nn.GRUCell(embed_dim + feature_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, vocab_size)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        with torch.no_grad():
            self.embedding.weight[self.pad_index].fill_(0.0)
        nn.init.xavier_uniform_(self.init_hidden.weight)
        nn.init.zeros_(self.init_hidden.bias)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    # -- 初始状态 --------------------------------------------------------- #
    def initial_state(self, global_feature: Tensor) -> Tensor:
        """用图像全局向量初始化隐状态：``h0 = tanh(W g + b)``。"""
        return torch.tanh(self.init_hidden(global_feature))

    def decode_step(self, memory: Tensor, hidden: Tensor, last_tokens: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """单步解码，返回 ``(logits, new_hidden, attention_weights)``。"""
        embedded = self.dropout(self.embedding(last_tokens))  # (B, E)
        context, weights = self.attention(hidden, memory)  # (B, D_feat)
        new_hidden = self.gru_cell(torch.cat([embedded, context], dim=-1), hidden)
        logits = self.output(self.dropout(new_hidden))
        return logits, new_hidden, weights

    # -- Teacher forcing --------------------------------------------------- #
    def forward(
        self, memory: Tensor, global_feature: Tensor, captions: Tensor
    ) -> Dict[str, Tensor]:
        """训练前向。

        Parameters
        ----------
        memory:
            ``(B, N, feature_dim)`` 编码器网格特征。
        global_feature:
            ``(B, feature_dim)``。
        captions:
            ``(B, T)``，含 ``<start>`` 与 ``<end>``。

        Returns
        -------
        dict
            ``{"logits": (B, T-1, V), "attention": (B, T-1, N)}``；
            第 t 个位置预测的是 ``captions[:, t+1]``。
        """
        if captions.size(1) < 2:
            raise ValueError("captions 至少需要 2 个 token（<start> 与目标词）")
        hidden = self.initial_state(global_feature)
        inputs = captions[:, :-1]
        steps = inputs.size(1)
        logits_list: List[Tensor] = []
        weights_list: List[Tensor] = []
        for step in range(steps):
            logits, hidden, weights = self.decode_step(memory, hidden, inputs[:, step])
            logits_list.append(logits)
            weights_list.append(weights)
        return {
            "logits": torch.stack(logits_list, dim=1),
            "attention": torch.stack(weights_list, dim=1),
        }

    # -- 推理 ------------------------------------------------------------- #
    @torch.no_grad()
    def _greedy(
        self, memory: Tensor, global_feature: Tensor, max_length: int, min_length: int
    ) -> Tuple[Tensor, Tensor]:
        batch = memory.size(0)
        hidden = self.initial_state(global_feature)
        tokens = torch.full((batch, 1), self.start_index, dtype=torch.long, device=memory.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=memory.device)
        sequences = [tokens]
        log_probs = torch.zeros(batch, dtype=torch.float32, device=memory.device)
        for step in range(max_length):
            logits, hidden, _ = self.decode_step(memory, hidden, tokens.squeeze(1))
            logp = F.log_softmax(logits, dim=-1)
            next_token = logp.argmax(dim=-1)
            # 已结束的序列继续喂 <end>，保持状态对齐但不改变输出
            next_token = torch.where(
                finished, torch.full_like(next_token, self.end_index), next_token
            )
            log_probs = log_probs + logp.gather(1, next_token.unsqueeze(1)).squeeze(1)
            tokens = next_token.unsqueeze(1)
            sequences.append(tokens)
            if step + 1 >= min_length:
                finished = finished | (next_token == self.end_index)
            if bool(finished.all()):
                break
        return torch.cat(sequences, dim=1), log_probs

    @torch.no_grad()
    def _beam_search(
        self,
        memory: Tensor,
        global_feature: Tensor,
        max_length: int,
        beam_size: int,
        min_length: int,
        length_normalize: bool,
    ) -> Tuple[Tensor, Tensor]:
        """标准束搜索；返回 ``(sequences, scores)``，scores 为长度归一化后的对数概率。"""
        batch, num_tokens, feature_dim = memory.shape
        beam = int(beam_size)
        memory = memory.unsqueeze(1).expand(batch, beam, num_tokens, feature_dim).reshape(
            batch * beam, num_tokens, feature_dim
        )
        global_feature = global_feature.unsqueeze(1).expand(batch, beam, feature_dim).reshape(
            batch * beam, feature_dim
        )
        hidden = self.initial_state(global_feature)  # (B*K, H)
        sequences = torch.full(
            (batch * beam, 1), self.start_index, dtype=torch.long, device=memory.device
        )
        scores = torch.full((batch * beam, 1), -1e9, dtype=torch.float32, device=memory.device)
        # 每个样本只有第 0 条束存活，其余置为极小值
        scores[0::beam, 0] = 0.0
        finished = torch.zeros(batch * beam, dtype=torch.bool, device=memory.device)

        for step in range(max_length):
            logits, hidden, _ = self.decode_step(memory, hidden, sequences[:, -1])
            logp = F.log_softmax(logits, dim=-1)
            # 已结束的束只允许继续输出 <end>，避免"复活"
            if finished.any():
                logp = torch.where(
                    finished.unsqueeze(1),
                    torch.full_like(logp, -1e9).scatter_(1, torch.full_like(sequences[:, :1], self.end_index), 0.0),
                    logp,
                )
            candidates = (scores + logp).view(batch, beam * self.vocab_size)
            top_scores, top_index = candidates.topk(beam, dim=-1)  # (B, K)
            beam_index = torch.div(top_index, self.vocab_size, rounding_mode="floor")
            token_index = top_index % self.vocab_size

            offsets = (torch.arange(batch, device=memory.device) * beam).unsqueeze(1)
            gather_index = (offsets + beam_index).view(-1)  # (B*K,)
            sequences = sequences[gather_index]
            hidden = hidden[gather_index]
            memory = memory[gather_index]
            scores = top_scores.view(batch * beam, 1)
            finished = finished[gather_index]
            sequences = torch.cat([sequences, token_index.view(batch * beam, 1)], dim=1)
            if step + 1 >= min_length:
                finished = finished | (sequences[:, -1] == self.end_index)
            if bool(finished.view(batch, beam).all(dim=1).all()):
                break

        sequences = sequences.view(batch, beam, -1)
        scores = scores.view(batch, beam)
        lengths = (sequences != self.pad_index).sum(dim=-1).clamp_min(1).float()
        ranking = scores / lengths.pow(1.0) if length_normalize else scores
        best = ranking.argmax(dim=-1)
        best_sequences = sequences[torch.arange(batch, device=memory.device), best]
        best_scores = ranking[torch.arange(batch, device=memory.device), best]
        return best_sequences, best_scores

    @torch.no_grad()
    def sample(
        self,
        memory: Tensor,
        global_feature: Tensor,
        max_length: int = 30,
        beam_size: int = 1,
        min_length: int = 3,
        length_normalize: bool = True,
    ) -> Dict[str, Any]:
        """推理入口。``beam_size=1`` 等价于贪心（报告 5.7 的下界配置）。"""
        beam_size = max(int(beam_size), 1)
        if beam_size == 1:
            sequences, scores = self._greedy(memory, global_feature, max_length, min_length)
        else:
            sequences, scores = self._beam_search(
                memory, global_feature, max_length, beam_size, min_length, length_normalize
            )
        return {
            "sequences": sequences,
            "scores": scores,
            "lengths": (sequences != self.pad_index).sum(dim=-1),
        }
