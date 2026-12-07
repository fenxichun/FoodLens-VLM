"""结构 A：ResNet-101 网格 + 加性注意力 + GRU（开题报告 5.3）。

这是 E1 的一侧基线：编码器固定为 ResNet-101 的 49 个网格 token，
唯一可变的因素是解码器类型，因此本文件不包含任何 Transformer 相关分支。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn
from torch import Tensor

from .encoder import ResNetGridEncoder, encoder_output
from .gru_decoder import GRUDecoder

__all__ = ["ResNetGRUCaptioner"]

LOGGER = logging.getLogger("foodlens.models.caption.resnet_gru")


class ResNetGRUCaptioner(nn.Module):
    """结构 A 完整模型。"""

    def __init__(
        self,
        vocab_size: int,
        encoder: ResNetGridEncoder,
        decoder: GRUDecoder,
        freeze_encoder: bool = False,
    ) -> None:
        super().__init__()
        if encoder.feature_dim != decoder.feature_dim:
            raise ValueError(
                f"编码器特征维度 {encoder.feature_dim} 与解码器 {decoder.feature_dim} 不一致"
            )
        self.encoder = encoder
        self.decoder = decoder
        self.freeze_encoder = bool(freeze_encoder)
        if self.freeze_encoder:
            self.encoder.freeze()

    @classmethod
    def from_config(cls, config: Any, vocab_size: Optional[int] = None) -> "ResNetGRUCaptioner":
        """从 ``configs/caption/resnet_gru.yaml`` 构建。"""
        section: Mapping[str, Any] = config.get_path("model", {}) if hasattr(config, "get_path") else {}
        enc_cfg = section.get("encoder", {})
        dec_cfg = section.get("decoder", {})
        # 结构名是配置里唯一能防"配错编码器"的字段：乱填就直接拒绝，而不是静默按 ResNet 跑
        if str(enc_cfg.get("name", "resnet101")).lower() not in {"resnet101", "resnet"}:
            raise ValueError(
                f"结构 A 的编码器必须是 ResNet-101，配置里是 {enc_cfg.get('name')!r}"
            )
        if vocab_size is None:
            vocab_size = int(section.get("vocab_size", 0))
        if not vocab_size:
            raise ValueError("构建模型必须提供 vocab_size（从词表读取，不要猜）")

        encoder = ResNetGridEncoder(
            pretrained=bool(enc_cfg.get("pretrained", True)),
            freeze=bool(enc_cfg.get("freeze", False)),
            weights_path=enc_cfg.get("weights_path"),
            # 输入尺寸以 data.image_size 为准（E3 的 448 消融只改这一处，
            # token 数随之从 49 变 196，不需要改代码）
            image_size=int(config.get_path("data.image_size", 224)),
        )
        decoder = GRUDecoder(
            vocab_size=int(vocab_size),
            feature_dim=encoder.feature_dim,
            embed_dim=int(dec_cfg.get("embed_dim", 512)),
            hidden_dim=int(dec_cfg.get("hidden_dim", 512)),
            attention_dim=int(dec_cfg.get("attention_dim", 512)),
            dropout=float(dec_cfg.get("dropout", 0.3)),
            pad_index=int(section.get("pad_index", 0)),
            start_index=int(section.get("start_index", 1)),
            end_index=int(section.get("end_index", 2)),
        )
        return cls(
            vocab_size=int(vocab_size),
            encoder=encoder,
            decoder=decoder,
            freeze_encoder=bool(enc_cfg.get("freeze", False)),
        )

    def forward(self, images: Tensor, captions: Tensor) -> Dict[str, Tensor]:
        """训练前向，返回 ``{"logits": (B, T-1, V), "attention": (B, T-1, 49)}``。"""
        encoded = encoder_output(self.encoder, images)
        return self.decoder(encoded["memory"], encoded["global"], captions)

    @torch.no_grad()
    def generate(
        self,
        images: Tensor,
        max_length: int = 30,
        beam_size: int = 1,
        min_length: int = 3,
    ) -> Dict[str, Any]:
        """推理：返回 token 序列与分数（不含词表解码，解码交给调用方）。"""
        encoded = encoder_output(self.encoder, images)
        return self.decoder.sample(
            encoded["memory"],
            encoded["global"],
            max_length=max_length,
            beam_size=beam_size,
            min_length=min_length,
        )

    def train(self, mode: bool = True) -> "ResNetGRUCaptioner":
        """训练模式下若编码器被冻结，保持其 eval 状态（BN 统计不更新）。"""
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self
