"""任务一：图像描述生成的三种结构与统一注册表。

``CAPTION_MODELS`` 是**唯一**的"模型名 → 类"映射。训练脚本与评测脚本都从这里取，
避免两边各维护一份字典（此前 ``train_caption.py`` 与 ``evaluate_caption.py`` 各写了一份，
新增结构时容易漏改一处，导致"训练能跑、评测说模型不存在"）。

三种结构共用同一套接口，这是 E1/E2 单变量对照在代码层面的保证：

* ``forward(images, captions) -> {"logits": (B, T-1, V)}``
* ``generate(images, max_length, beam_size, min_length) -> {"sequences", "scores", "lengths"}``
* ``from_config(config, vocab_size)``
"""

from __future__ import annotations

from typing import Dict, Type

from torch import nn

from .resnet_gru import ResNetGRUCaptioner
from .resnet_transformer import ResNetTransformerCaptioner
from .vit_transformer import ViTTransformerCaptioner

__all__ = [
    "CAPTION_MODELS",
    "ResNetGRUCaptioner",
    "ResNetTransformerCaptioner",
    "ViTTransformerCaptioner",
    "get_caption_model",
]

#: 结构编号与开题报告 5.3/5.4 的对应：A / B1 / B2
CAPTION_MODELS: Dict[str, Type[nn.Module]] = {
    "resnet_gru": ResNetGRUCaptioner,
    "resnet_transformer": ResNetTransformerCaptioner,
    "vit_transformer": ViTTransformerCaptioner,
}


def get_caption_model(name: str) -> Type[nn.Module]:
    """按名字取模型类；未知名字报出全部可选项。"""
    try:
        return CAPTION_MODELS[name]
    except KeyError as exc:
        raise KeyError(f"未知描述模型 {name!r}（可选: {sorted(CAPTION_MODELS)}）") from exc
