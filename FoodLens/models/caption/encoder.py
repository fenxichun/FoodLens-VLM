"""视觉编码器：ResNet-101 网格表示 与 ViT-B/16 块表示。

开题报告 5.2 的两个关键事实，直接决定这里的接口形状：

* ResNet-101 在 224×224 输入下 layer4 输出 **7×7×2048**，即 49 个 token；
  448×448 才是 14×14（E3 消融才会用到）。下采样总步长为 32，因此 token 数按
  ``(image_size // 32) ** 2`` 计算，**不写死 49**——E3 换成 448 时，解码器的
  二维位置嵌入维度必须跟着变，写死会让 448 实验在构造期就报错。
* ViT-B/16 在 224×224 下产生 **197 个 token = 1 个 CLS + 196 个 patch**。
  CLS 是全局表示（供整图回归），patch 是局部表示（供交叉注意力），**两者不能混用**，
  因此 :class:`ViTPatchEncoder` 把它们分成两个字段返回。

两个编码器都返回 ``dict``，字段名固定（``grid``/``global`` 与 ``patches``/``cls``），
下游解码器与骨干只依赖字段名，不依赖具体实现；:func:`encoder_output` 再把两者
归一成 ``{"memory", "global"}``，这是任务一三个模型共用的取用入口。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Union

import torch
import torch.nn as nn
from torch import Tensor

__all__ = [
    "ResNetGridEncoder",
    "ViTPatchEncoder",
    "build_encoder",
    "encoder_output",
    "load_state_dict_safely",
]

LOGGER = logging.getLogger("foodlens.models.caption.encoder")

#: ResNet 的下采样总步长（conv1 2 × maxpool 2 × layer2/3/4 各 2）
RESNET_STRIDE = 32
#: ViT-B/16 的 patch 边长
VIT_PATCH_SIZE = 16


def load_state_dict_safely(module: nn.Module, weights_path: Optional[Union[str, Path]] = None) -> None:
    """加载本地权重（可选），失败即抛错——不做静默降级。

    ``weights_path`` 为空时什么都不做（用于 ``pretrained=False`` 的场景）。
    键名不匹配时只警告不中断：主干权重常与当前头部结构不同，属于预期情形。
    """
    if not weights_path:
        return
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f"编码器权重不存在: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("model_state", payload) if isinstance(payload, dict) else payload
    missing, unexpected = module.load_state_dict(state, strict=False)
    if missing:
        LOGGER.warning("加载权重时缺少 %d 个键（示例: %s）", len(missing), missing[:5])
    if unexpected:
        LOGGER.warning("加载权重时出现 %d 个多余键（示例: %s）", len(unexpected), unexpected[:5])


class ResNetGridEncoder(nn.Module):
    """ResNet-101 → 网格特征 + 全局向量。

    Parameters
    ----------
    pretrained:
        是否加载 ImageNet 权重。离线环境会退化为随机初始化，并**在日志中明确警告**，
        避免"以为是预训练"这种安静的错误。
    freeze:
        是否冻结编码器参数（特征缓存阶段需要）。
    image_size:
        训练分辨率，仅用于计算 ``num_tokens``（ResNet 本身全卷积，可接受任意尺寸）。
    """

    feature_dim: int = 2048

    def __init__(
        self,
        pretrained: bool = True,
        freeze: bool = False,
        weights_path: Optional[Union[str, Path]] = None,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        from torchvision.models import ResNet101_Weights, resnet101

        if image_size % RESNET_STRIDE != 0:
            raise ValueError(
                f"ResNet 要求输入尺寸能被 {RESNET_STRIDE} 整除，收到 {image_size}"
            )
        self.image_size = int(image_size)

        if pretrained:
            try:
                backbone = resnet101(weights=ResNet101_Weights.IMAGENET1K_V1)
            except Exception as exc:  # 离线 / 无缓存
                LOGGER.warning(
                    "ResNet-101 ImageNet 权重不可用（%s），退化为随机初始化。"
                    "正式实验前必须准备好预训练权重，否则结论不可比。",
                    exc,
                )
                backbone = resnet101(weights=None)
        else:
            backbone = resnet101(weights=None)

        # 去掉 avgpool 与 fc：前者会破坏空间网格，后者是 ImageNet 分类头
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        load_state_dict_safely(self, weights_path)
        if freeze:
            self.freeze()

    # -- 属性 ------------------------------------------------------------- #
    @property
    def num_tokens(self) -> int:
        """``image_size`` 对应的 token 数：224 → 49，448 → 196。"""
        side = self.image_size // RESNET_STRIDE
        return side * side

    def freeze(self) -> None:
        """冻结参数（BN 的 running stats 仍由调用方决定是否更新）。"""
        for parameter in self.parameters():
            parameter.requires_grad = False

    def unfreeze(self) -> None:
        for parameter in self.parameters():
            parameter.requires_grad = True

    # -- 前向 ------------------------------------------------------------- #
    def forward(self, images: Tensor) -> Dict[str, Tensor]:
        """返回 ``{"grid": (B, h*w, 2048), "global": (B, 2048)}``（均为张量）。"""
        features = self.stem(images)
        grid = features.flatten(2).transpose(1, 2).contiguous()  # (B, h*w, C)
        pooled = self.pool(features).flatten(1)  # (B, C)
        return {"grid": grid, "global": pooled}


class ViTPatchEncoder(nn.Module):
    """ViT-B/16 → 196 个 patch token（768 维）+ 1 个 CLS token。

    实现上手动走 ``conv_proj → +pos_embed → encoder``，而不是调用 ``vit.forward``，
    因为后者只返回分类 logits，拿不到 patch 序列。
    """

    feature_dim: int = 768

    def __init__(
        self,
        pretrained: bool = True,
        freeze: bool = False,
        weights_path: Optional[Union[str, Path]] = None,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        from torchvision.models import ViT_B_16_Weights, vit_b_16

        if image_size % VIT_PATCH_SIZE != 0:
            raise ValueError(f"ViT-B/16 要求输入尺寸能被 {VIT_PATCH_SIZE} 整除，收到 {image_size}")
        self.image_size = int(image_size)

        if pretrained:
            try:
                self.vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
            except Exception as exc:
                LOGGER.warning("ViT-B/16 ImageNet 权重不可用（%s），退化为随机初始化。", exc)
                self.vit = vit_b_16(weights=None)
        else:
            self.vit = vit_b_16(weights=None)

        load_state_dict_safely(self, weights_path)
        if freeze:
            self.freeze()

    @property
    def num_tokens(self) -> int:
        """patch token 数（224² 输入下为 196，**不含** CLS）。"""
        patches_per_side = self.image_size // VIT_PATCH_SIZE
        return patches_per_side * patches_per_side

    def freeze(self) -> None:
        for parameter in self.parameters():
            parameter.requires_grad = False

    def unfreeze(self) -> None:
        for parameter in self.parameters():
            parameter.requires_grad = True

    def forward(self, images: Tensor) -> Dict[str, Tensor]:
        """返回 ``{"patches": (B, N, 768), "cls": (B, 768)}``。"""
        vit = self.vit
        if images.shape[-1] != self.image_size or images.shape[-2] != self.image_size:
            images = nn.functional.interpolate(
                images, size=(self.image_size, self.image_size), mode="bicubic", align_corners=False
            )
        # patch embedding: (B, 3, H, W) -> (B, 768, h, w)
        tokens = vit.conv_proj(images)
        batch = tokens.shape[0]
        tokens = tokens.flatten(2).transpose(1, 2)  # (B, N, C)
        cls_token = vit.class_token.expand(batch, -1, -1)
        tokens = torch.cat([cls_token, tokens], dim=1)  # (B, 1+N, C)
        expected = 1 + self.num_tokens
        if tokens.shape[1] != expected:
            raise ValueError(
                f"ViT token 数 {tokens.shape[1]} 与预期 {expected} 不符（输入尺寸 {self.image_size}）"
            )
        # 位置嵌入与 dropout 的归属随 torchvision 版本不同：
        # 新版把 pos_embedding / dropout 放进 vit.encoder，旧版挂在 vit 上。
        # 两种都处理，但绝不"跳过位置嵌入"——那会毁掉 patch 的空间信息。
        if getattr(vit.encoder, "pos_embedding", None) is not None:
            encoded = vit.encoder(tokens)
        else:
            tokens = tokens + self._positional_embedding(vit)
            dropout_layer = getattr(vit, "dropout", None)
            tokens = dropout_layer(tokens) if callable(dropout_layer) else tokens
            encoded = vit.encoder(tokens)
        return {"patches": encoded[:, 1:], "cls": encoded[:, 0]}

    @staticmethod
    def _positional_embedding(vit: nn.Module) -> Tensor:
        """取 ViT 的位置嵌入。

        不同 torchvision 版本把它放在 ``vit.pos_embedding`` 或 ``vit.encoder.pos_embedding``，
        这里按顺序探测，找不到就报错（**不静默跳过**——丢了位置嵌入会毁掉空间信息）。
        """
        for holder in (vit, getattr(vit, "encoder", None)):
            if holder is None:
                continue
            embedding = getattr(holder, "pos_embedding", None)
            if embedding is not None:
                return embedding
        raise AttributeError("当前 torchvision 版本的 ViT 未找到 pos_embedding，无法复用位置嵌入")


def build_encoder(
    name: str,
    pretrained: bool = True,
    freeze: bool = False,
    weights_path: Optional[Union[str, Path]] = None,
    image_size: int = 224,
) -> nn.Module:
    """按名字构建编码器：``resnet101`` 或 ``vit_b16``。"""
    key = str(name).lower().replace("-", "").replace("_", "").replace("/", "")
    if key in {"resnet101", "resnet"}:
        return ResNetGridEncoder(
            pretrained=pretrained, freeze=freeze, weights_path=weights_path, image_size=image_size
        )
    if key in {"vitb16", "vit"}:
        return ViTPatchEncoder(
            pretrained=pretrained, freeze=freeze, weights_path=weights_path, image_size=image_size
        )
    raise ValueError(f"未知编码器 {name!r}（支持 resnet101 / vit_b16）")


def encoder_output(encoder: nn.Module, images: Tensor) -> Dict[str, Tensor]:
    """统一取用接口：把两种编码器的输出归一成 ``{"memory": (B,N,D), "global": (B,D)}``。

    解码器只需要 ``memory`` 与 ``global``，不需要知道上层是网格还是 patch。
    """
    output = encoder(images)
    if "grid" in output:
        return {"memory": output["grid"], "global": output["global"]}
    if "patches" in output:
        return {"memory": output["patches"], "global": output["cls"]}
    raise KeyError(f"编码器输出缺少 grid/patches 字段: {sorted(output)}")
