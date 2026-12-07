"""结构 B2：ViT-B/16 patch token + Transformer 解码器（开题报告 5.4）。

E2 的另一侧：**解码器与 B1 完全一致**（4 层、512 维、8 头、FFN 2048、Pre-LN、
输出层与词嵌入共享），只把编码器从"ResNet 49 个网格 token"换成"ViT 196 个 patch token"。

两点必须遵守：

* 用 **196 个 patch token** 做交叉注意力的记忆，**不能用 CLS**——CLS 不带空间位置，
  把它当第 197 个 patch 会让模型对所有位置看同一份全局信息（5.2.2）。
* ViT 自身已含块位置嵌入，因此 ``encoder_2d_pos=False``，不重复添加。

E2 的结论只能表述为"在该配置下 ViT 相对 ResNet 网格的表现"，因为 49 与 196 的
序列长度不同，无法做到严格单变量（5.11 已声明）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn
from torch import Tensor

from .encoder import ViTPatchEncoder, encoder_output
from .transformer_decoder import TransformerCaptionDecoder

__all__ = ["ViTTransformerCaptioner"]

LOGGER = logging.getLogger("foodlens.models.caption.vit_transformer")


class ViTTransformerCaptioner(nn.Module):
    """结构 B2 完整模型。"""

    def __init__(
        self,
        vocab_size: int,
        encoder: ViTPatchEncoder,
        decoder: TransformerCaptionDecoder,
        freeze_encoder: bool = False,
        global_pool: str = "cls",
    ) -> None:
        super().__init__()
        if encoder.feature_dim != decoder.encoder_dim:
            raise ValueError(
                f"编码器特征维度 {encoder.feature_dim} 与解码器 encoder_dim {decoder.encoder_dim} 不一致"
            )
        self.encoder = encoder
        self.decoder = decoder
        self.freeze_encoder = bool(freeze_encoder)
        if self.freeze_encoder:
            self.encoder.freeze()
        if global_pool not in {"cls", "mean"}:
            raise ValueError("global_pool 只支持 'cls' 或 'mean'")
        self.global_pool = global_pool

    @classmethod
    def from_config(cls, config: Any, vocab_size: Optional[int] = None) -> "ViTTransformerCaptioner":
        """从 ``configs/caption/vit_transformer.yaml`` 构建。"""
        section: Mapping[str, Any] = config.get_path("model", {}) if hasattr(config, "get_path") else {}
        enc_cfg = section.get("encoder", {})
        dec_cfg = section.get("decoder", {})
        if str(enc_cfg.get("name", "vit_b16")).lower() not in {"vit_b16", "vitb16", "vit"}:
            raise ValueError(
                f"结构 B2 的编码器必须是 ViT-B/16，配置里是 {enc_cfg.get('name')!r}"
            )
        if vocab_size is None:
            vocab_size = int(section.get("vocab_size", 0))
        if not vocab_size:
            raise ValueError("构建模型必须提供 vocab_size（从词表读取，不要猜）")

        image_size = int(enc_cfg.get("image_size", config.get_path("data.image_size", 224)))
        encoder = ViTPatchEncoder(
            pretrained=bool(enc_cfg.get("pretrained", True)),
            freeze=bool(enc_cfg.get("freeze", False)),
            weights_path=enc_cfg.get("weights_path"),
            image_size=image_size,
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
            # ViT 自带位置嵌入，不重复补
            encoder_2d_pos=bool(dec_cfg.get("encoder_2d_pos", False)),
        )
        return cls(
            vocab_size=int(vocab_size),
            encoder=encoder,
            decoder=decoder,
            freeze_encoder=bool(enc_cfg.get("freeze", False)),
            global_pool=str(section.get("global_pool", "cls")),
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

    def train(self, mode: bool = True) -> "ViTTransformerCaptioner":
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self
