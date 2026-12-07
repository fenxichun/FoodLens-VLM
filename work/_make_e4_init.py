# -*- coding: utf-8 -*-
"""从任务一 A（resnet_gru）的 best.pt 里抽出 ResNet-101 编码器权重，供 E4 跨任务初始化。

任务一模型结构：encoder.{stem,layer1..4,pool}；任务二的骨干用同一个 ResNetGridEncoder 类，
因此键名去掉 `encoder.` 前缀后可直接被 `load_state_dict_safely` 加载。
"""
import os

import torch

SRC = "/mnt/foodlens/checkpoints/A_resnet_gru_best.pt"
DST = "/root/foodlens/e4_init/resnet101_from_captionA.pt"

payload = torch.load(SRC, map_location="cpu", weights_only=False)
state = payload.get("model_state", payload) if isinstance(payload, dict) else payload
enc = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
os.makedirs(os.path.dirname(DST), exist_ok=True)
torch.save(enc, DST)
print("encoder tensors:", len(enc))
print("first keys:", list(enc)[:3])
print("bytes:", os.path.getsize(DST))
