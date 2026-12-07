"""结构 B1：ResNet-101 网格 + Transformer 解码器（开题报告 5.4）。

E1 的另一侧：**编码器与结构 A 完全相同**（ResNet-101、224²、49 个网格 token），
只把解码器从"加性注意力 + GRU"换成 4 层 Transformer。这样 A→B1 的指标差异
只有一个自变量。

网格特征不含位置语义，因此需为 49 个 token 补二维位置嵌入（``encoder_2d_pos=True``）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn
from torch import Tensor

from .encoder import ResNetGridEncoder, encoder_output
from .transformer_decoder import TransformerCaptionDecoder

__all__ = ["ResNetTransformerCaptioner"]

LOGGER = logging.getLogger("foodlens.models.caption.resnet_transformer")


class ResNetTransformerCaptioner(nn.Module):
    """结构 B1 完整模型。"""

    def __init__(
        self,
        vocab_size: int,
        encoder: ResNetGridEncoder,
        decoder: TransformerCaptionDecoder,
        freeze_encoder: bool = False,
    ) -> None:
        super().__init__()
        if encoder.feature_dim != decoder.encoder_dim:
            raise ValueError(
                f"编码器特征维度 {encoder.feature_dim} 与解码器 encoder_dim {decoder.encoder_dim} 不一致"
            )
        if encoder.num_tokens != decoder.encoder_tokens:
            raise ValueError(
                f"编码器 token 数 {encoder.num_tokens} 与解码器 {decoder.encoder_tokens} 不一致"
            )
        self.encoder = encoder
        self.decoder = decoder
        self.freeze_encoder = bool(freeze_encoder)
        if self.freeze_encoder:
            self.encoder.freeze()

    @classmethod
    def from_config(cls, config: Any, vocab_size: Optional[int] = None) -> "ResNetTransformerCaptioner":
        """从 ``configs/caption/resnet_transformer.yaml`` 构建。"""
        section: Mapping[str, Any] = config.get_path("model", {}) if hasattr(config, "get_path") else {}
        enc_cfg = section.get("encoder", {})
        dec_cfg = section.get("decoder", {})
        if str(enc_cfg.get("name", "resnet101")).lower() not in {"resnet101", "resnet"}:
            raise ValueError(
                f"结构 B1 的编码器必须是 ResNet-101（B2 才用 ViT），配置里是 {enc_cfg.get('name')!r}"
            )
        if vocab_size is None:
            vocab_size = int(section.get("vocab_size", 0))
        if not vocab_size:
            raise ValueError("构建模型必须提供 vocab_size（从词表读取，不要猜）")

        encoder = ResNetGridEncoder(
            pretrained=bool(enc_cfg.get("pretrained", True)),
            freeze=bool(enc_cfg.get("freeze", False)),
            weights_path=enc_cfg.get("weights_path"),
            # 输入尺寸以 data.image_size 为准：448 时 token 数 49→196，
            # 位置嵌入表与解码器 encoder_tokens 必须同步，因此不能在这里写死 224
            image_size=int(config.get_path("data.image_size", 224)),
        )
        decoder = TransformerCaptionDecoder(
            vocab_size=int(vocab_size),
            encoder_dim=encoder.feature_dim,
            encoder_tokens=encoder.num_tokens,
            d_model=int(dec_cfg.get("d_model", 512)),
            nhead=int(dec_cfg.get("nhead", 8)),
            num_layers=int(dec_cfg.get("num_layers", 4)),
            dim_feedforward=int(dec_cfg.get("dim_feedforward", 2048)),
            dropout=float(dec_cfg.get("dropout", 0.1)),
            max_len=int(dec_cfg.get("max_len", 64)),
            pad_index=int(section.get("pad_index", 0)),
            start_index=int(section.get("start_index", 1)),
            end_index=int(section.get("end_index", 2)),
            encoder_2d_pos=bool(dec_cfg.get("encoder_2d_pos", True)),
        )
        return cls(
            vocab_size=int(vocab_size),
            encoder=encoder,
            decoder=decoder,
            freeze_encoder=bool(enc_cfg.get("freeze", False)),
        )

    def forward(self, images: Tensor, captions: Tensor) -> Dict[str, Tensor]:
        encoded = encoder_output(self.encoder, images)
        return self.decoder(encoded["memory"], captions)

    @torch.no_grad()
    def generate(
        self,
        images: Tensor,
        max_length: int = 30,
        beam_size: int = 1,
        min_length: int = 3,
    ) -> Dict[str, Any]:
        encoded = encoder_output(self.encoder, images)
        return self.decoder.sample(
            encoded["memory"], max_length=max_length, beam_size=beam_size, min_length=min_length
        )

    def train(self, mode: bool = True) -> "ResNetTransformerCaptioner":
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self
