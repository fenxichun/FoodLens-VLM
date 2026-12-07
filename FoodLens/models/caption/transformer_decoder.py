"""结构 B1 / B2 共用的 Transformer 解码器（开题报告 5.4）。

B1 与 B2 的差异**只在编码器与投影层**，解码器结构与超参必须完全一致，
否则 E2（编码器对照）就不是单变量实验了。因此本类只有一个实现：

* B1：``encoder_dim=2048``、49 个网格 token，需要额外补**二维位置嵌入**（行/列可学习）；
* B2：``encoder_dim=768``、196 个 patch token，ViT 自身已带位置嵌入，不重复添加。

其余配置（4 层、d_model 512、8 头、FFN 2048、dropout 0.1、Pre-LN、输出层与词嵌入共享）
对两者完全相同。
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = ["TransformerCaptionDecoder", "sinusoidal_positional_encoding"]

LOGGER = logging.getLogger("foodlens.models.caption.transformer")


def sinusoidal_positional_encoding(max_len: int, d_model: int, device: Optional[torch.device] = None) -> Tensor:
    """正弦位置编码（固定，不参与训练），返回 ``(1, max_len, d_model)``。"""
    position = torch.arange(max_len, dtype=torch.float32, device=device).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / d_model)
    )
    encoding = torch.zeros(max_len, d_model, dtype=torch.float32, device=device)
    encoding[:, 0::2] = torch.sin(position * div_term)
    if d_model % 2 == 0:
        encoding[:, 1::2] = torch.cos(position * div_term)
    else:  # pragma: no cover - d_model 为奇数时最后一列补 cos
        encoding[:, 1::2] = torch.cos(position * div_term[:-1])
    return encoding.unsqueeze(0)


class TransformerCaptionDecoder(nn.Module):
    """掩码自注意力 + 交叉注意力的解码器。

    Parameters
    ----------
    encoder_dim:
        编码器输出维度（B1 2048 / B2 768），由 ``input_proj`` 投到 ``d_model``。
    encoder_tokens:
        编码器 token 数（49 或 196）。用于推断网格边长与位置嵌入表大小。
    encoder_2d_pos:
        是否为编码器 token 添加二维位置嵌入（B1 需要，B2 不需要）。
    """

    def __init__(
        self,
        vocab_size: int,
        encoder_dim: int = 2048,
        encoder_tokens: int = 49,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_len: int = 64,
        pad_index: int = 0,
        start_index: int = 1,
        end_index: int = 2,
        encoder_2d_pos: bool = True,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model {d_model} 必须能被 nhead {nhead} 整除")
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.encoder_dim = int(encoder_dim)
        self.encoder_tokens = int(encoder_tokens)
        self.pad_index = int(pad_index)
        self.start_index = int(start_index)
        self.end_index = int(end_index)
        self.max_len = int(max_len)
        self.encoder_2d_pos = bool(encoder_2d_pos)

        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_index)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "positional_encoding", sinusoidal_positional_encoding(max_len, d_model), persistent=False
        )

        self.input_proj = nn.Linear(encoder_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)

        # 二维位置嵌入：卷积特征不含位置语义，必须显式补上（5.4 的“行/列可学习参数相加”）
        self.grid_size: Optional[int] = None
        if self.encoder_2d_pos:
            side = int(round(math.sqrt(self.encoder_tokens)))
            if side * side != self.encoder_tokens:
                raise ValueError(
                    f"encoder_2d_pos=True 要求 token 数是完全平方数，收到 {self.encoder_tokens}"
                )
            self.grid_size = side
            self.row_embedding = nn.Parameter(torch.zeros(side, d_model))
            self.col_embedding = nn.Parameter(torch.zeros(side, d_model))
            nn.init.trunc_normal_(self.row_embedding, std=0.02)
            nn.init.trunc_normal_(self.col_embedding, std=0.02)

        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, vocab_size, bias=False)
        # 输出层与词嵌入共享权重（5.4）
        self.output.weight = self.token_embedding.weight

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=self.d_model**-0.5)
        with torch.no_grad():
            self.token_embedding.weight[self.pad_index].fill_(0.0)

    # -- 编码器侧投影 ----------------------------------------------------- #
    def project_memory(self, memory: Tensor) -> Tensor:
        """``(B, N, encoder_dim) → (B, N, d_model)``，并按需叠加二维位置嵌入。"""
        if memory.size(-1) != self.encoder_dim:
            raise ValueError(
                f"memory 最后一维 {memory.size(-1)} 与 encoder_dim {self.encoder_dim} 不一致"
            )
        projected = self.input_proj(memory)
        if self.grid_size is not None:
            if memory.size(1) != self.encoder_tokens:
                raise ValueError(
                    f"token 数 {memory.size(1)} 与 encoder_tokens {self.encoder_tokens} 不一致"
                )
            side = self.grid_size
            rows = torch.arange(side, device=memory.device).repeat_interleave(side)
            cols = torch.arange(side, device=memory.device).repeat(side)
            projected = projected + self.row_embedding[rows] + self.col_embedding[cols]
        return self.input_norm(projected)

    # -- 解码 ------------------------------------------------------------- #
    def _target_mask(self, length: int, device: torch.device) -> Tensor:
        return nn.Transformer.generate_square_subsequent_mask(length, device=device)

    def decode(
        self,
        memory: Tensor,
        captions: Tensor,
        memory_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """给定前缀返回逐步 logits，形状 ``(B, L, V)``。"""
        if captions.size(1) > self.max_len:
            raise ValueError(f"序列长度 {captions.size(1)} 超过 max_len {self.max_len}")
        embedded = self.token_embedding(captions) * math.sqrt(self.d_model)
        embedded = embedded + self.positional_encoding[:, : captions.size(1)]
        embedded = self.dropout(embedded)

        projected = self.project_memory(memory)
        causal = self._target_mask(captions.size(1), captions.device)
        # 注意力掩码统一用 float 加性形式（0 / -inf）：
        # 布尔 padding mask 与 float causal mask 混用会被 torch 判为 deprecated（未来版本报错）
        padding = captions == self.pad_index
        padding_mask = torch.zeros(
            padding.shape, dtype=embedded.dtype, device=captions.device
        ).masked_fill(padding, float("-inf"))
        if memory_key_padding_mask is not None and memory_key_padding_mask.dtype == torch.bool:
            memory_mask = torch.zeros(
                memory_key_padding_mask.shape, dtype=embedded.dtype, device=captions.device
            ).masked_fill(memory_key_padding_mask, float("-inf"))
        else:
            memory_mask = memory_key_padding_mask
        decoded = self.decoder(
            embedded,
            projected,
            tgt_mask=causal,
            tgt_key_padding_mask=padding_mask,
            memory_key_padding_mask=memory_mask,
        )
        decoded = self.output_norm(decoded)
        return self.output(decoded)

    def forward(
        self,
        memory: Tensor,
        captions: Tensor,
        memory_key_padding_mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """Teacher forcing 前向：返回 ``{"logits": (B, T-1, V)}``。"""
        if captions.size(1) < 2:
            raise ValueError("captions 至少需要 2 个 token")
        logits = self.decode(memory, captions[:, :-1], memory_key_padding_mask)
        return {"logits": logits}

    # -- 推理 ------------------------------------------------------------- #
    @torch.no_grad()
    def _greedy(self, memory: Tensor, max_length: int, min_length: int) -> Tuple[Tensor, Tensor]:
        batch = memory.size(0)
        tokens = torch.full((batch, 1), self.start_index, dtype=torch.long, device=memory.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=memory.device)
        log_probs = torch.zeros(batch, dtype=torch.float32, device=memory.device)
        for step in range(max_length):
            logits = self.decode(memory, tokens)[:, -1]
            logp = F.log_softmax(logits, dim=-1)
            next_token = logp.argmax(dim=-1)
            next_token = torch.where(finished, torch.full_like(next_token, self.end_index), next_token)
            log_probs = log_probs + logp.gather(1, next_token.unsqueeze(1)).squeeze(1)
            tokens = torch.cat([tokens, next_token.unsqueeze(1)], dim=1)
            if step + 1 >= min_length:
                finished = finished | (next_token == self.end_index)
            if bool(finished.all()):
                break
        return tokens, log_probs

    @torch.no_grad()
    def _beam_search(
        self,
        memory: Tensor,
        max_length: int,
        beam_size: int,
        min_length: int,
        length_normalize: bool,
    ) -> Tuple[Tensor, Tensor]:
        """束搜索：每步对全部前缀整体重算（无 KV cache），短句场景可接受。"""
        batch, num_tokens, feature_dim = memory.shape
        beam = int(beam_size)
        memory = memory.unsqueeze(1).expand(batch, beam, num_tokens, feature_dim).reshape(
            batch * beam, num_tokens, feature_dim
        )
        sequences = torch.full(
            (batch * beam, 1), self.start_index, dtype=torch.long, device=memory.device
        )
        scores = torch.full((batch * beam,), -1e9, dtype=torch.float32, device=memory.device)
        scores[0::beam] = 0.0
        finished = torch.zeros(batch * beam, dtype=torch.bool, device=memory.device)

        for step in range(max_length):
            logits = self.decode(memory, sequences)[:, -1]
            logp = F.log_softmax(logits, dim=-1)
            logp = torch.where(
                finished.unsqueeze(1),
                torch.full_like(logp, -1e9).scatter_(
                    1, torch.full((batch * beam, 1), self.end_index, device=memory.device), 0.0
                ),
                logp,
            )
            candidates = (scores.unsqueeze(1) + logp).view(batch, beam * self.vocab_size)
            top_scores, top_index = candidates.topk(beam, dim=-1)
            beam_index = torch.div(top_index, self.vocab_size, rounding_mode="floor")
            token_index = top_index % self.vocab_size

            offsets = (torch.arange(batch, device=memory.device) * beam).unsqueeze(1)
            gather = (offsets + beam_index).view(-1)
            sequences = sequences[gather]
            memory = memory[gather]
            finished = finished[gather]
            scores = top_scores.view(-1)
            sequences = torch.cat([sequences, token_index.view(-1, 1)], dim=1)
            if step + 1 >= min_length:
                finished = finished | (sequences[:, -1] == self.end_index)
            if bool(finished.view(batch, beam).all(dim=1).all()):
                break

        sequences = sequences.view(batch, beam, -1)
        scores = scores.view(batch, beam)
        lengths = (sequences != self.pad_index).sum(dim=-1).clamp_min(1).float()
        ranking = scores / lengths if length_normalize else scores
        best = ranking.argmax(dim=-1)
        index = torch.arange(batch, device=memory.device)
        return sequences[index, best], ranking[index, best]

    @torch.no_grad()
    def sample(
        self,
        memory: Tensor,
        max_length: int = 30,
        beam_size: int = 1,
        min_length: int = 3,
        length_normalize: bool = True,
    ) -> Dict[str, Any]:
        """推理入口，接口与 :class:`GRUDecoder.sample` 保持一致。"""
        beam_size = max(int(beam_size), 1)
        if beam_size == 1:
            sequences, scores = self._greedy(memory, max_length, min_length)
        else:
            sequences, scores = self._beam_search(
                memory, max_length, beam_size, min_length, length_normalize
            )
        return {
            "sequences": sequences,
            "scores": scores,
            "lengths": (sequences != self.pad_index).sum(dim=-1),
        }
