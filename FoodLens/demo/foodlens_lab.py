"""FoodLens 演示用模型封装：7 个已训练模型的加载、单图推理与批量推理。

本模块只做「加载 + 推理」，不依赖任何 Web 框架，供 `demo_server.py`（实时演示页）
与 `make_dashboard.py`（结果看板 / 测试集逐图预测）共用。

模型清单（全部权重都在本地，路径相对工作区根目录）：

====================  ===========================================================  ==========================================
key                   结构                                                         权重
====================  ===========================================================  ==========================================
caption · B2f        ViT-B/16（冻结编码器）+ Transformer 解码器（任务一最优）       FoodLens_交付_20261117/checkpoints_light/B2f_vit_frozen_model_state.pt
caption · B1         ResNet-101 网格 + Transformer 解码器                          FoodLens_交付_20261117/checkpoints_light/B1_resnet_transformer_model_state.pt
caption · A          ResNet-101 网格 + 加性注意力 + GRU                            FoodLens_交付_20261117/checkpoints_light/A_resnet_gru_model_state.pt
nutrition · A3       模型 I 三分支（A3 臂：关闭类别频率权重，micro-F1 最优）       FoodLens_任务二交付/checkpoints_light/E8_A3_s42_model_state.pt
nutrition · A1       模型 I 三分支（A1 臂：总重 MAE 最优）                        FoodLens_任务二交付/checkpoints_light/M1_A1_s42_model_state.pt
arms · S             选做③ 臂 S：单任务营养回归（ResNet-101 → 5 标量）             FoodLens/checkpoints/nutrition/nutrition_only/best.pt
arms · M             选做③ 臂 M：食材头 + 营养头（无逐食材重量分支）                 FoodLens/checkpoints/nutrition/ingredient_nutrition/best.pt
====================  ===========================================================  ==========================================

约定：
* 构造模型时把 ``pretrained`` 覆盖为 False，避免联网下载 ImageNet / ViT 预训练权重——
  随后整网参数会被本地 checkpoint 完整覆盖，数值不受影响（与 `scripts/predict.py` 同款做法）。
* 推理统一用 ``build_transforms(..., train=False)`` 的确定性变换（Resize 256 + CenterCrop 224），
  与测试集评测保持一致。
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

DEMO_DIR = Path(__file__).resolve().parent
FOODLENS_ROOT = DEMO_DIR.parent
WORKSPACE = FOODLENS_ROOT.parent

if str(FOODLENS_ROOT) not in sys.path:
    sys.path.insert(0, str(FOODLENS_ROOT))

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torch import Tensor  # noqa: E402

from models.caption import CAPTION_MODELS  # noqa: E402
from models.nutrition.cnn_multitask import CNNMultiTaskNutrition  # noqa: E402
from models.nutrition.nutrition_arms import build_nutrition_arm  # noqa: E402
from src.data.food500_dataset import CaptionVocab  # noqa: E402
from src.data.label_mapping import LabelMapping  # noqa: E402
from src.data.transforms import build_transforms  # noqa: E402
from src.training.checkpoint import load_checkpoint  # noqa: E402
from src.utils.config import load_config  # noqa: E402

__all__ = ["Lab", "NUTRITION_TARGETS", "NUTRITION_TARGET_LABELS", "CAPTION_SPECS", "NUTRITION_SPECS"]

#: 与 NutritionHead / 评测 JSON 的 5 个目标顺序一致
NUTRITION_TARGETS: Tuple[str, ...] = (
    "total_weight_g",
    "total_calories_kcal",
    "protein_g",
    "fat_g",
    "carbohydrate_g",
)
NUTRITION_TARGET_LABELS: Dict[str, str] = {
    "total_weight_g": "总重",
    "total_calories_kcal": "热量",
    "protein_g": "蛋白质",
    "fat_g": "脂肪",
    "carbohydrate_g": "碳水",
}
NUTRITION_TARGET_UNITS: Dict[str, str] = {
    "total_weight_g": "g",
    "total_calories_kcal": "kcal",
    "protein_g": "g",
    "fat_g": "g",
    "carbohydrate_g": "g",
}

DELIVERY_CAPTION = "FoodLens_交付_20261117"
DELIVERY_TASK2 = "FoodLens_任务二交付"

#: 展示顺序即 UI 中的展示顺序（最优在最上面）
CAPTION_SPECS: List[Dict[str, Any]] = [
    {
        "key": "B2f",
        "title": "B2",
        "subtitle": "ViT-B/16 patch token + Transformer（冻结编码器）",
        "badge": "最优",
        "config": "configs/caption/vit_transformer.yaml",
        "checkpoint": f"{DELIVERY_CAPTION}/checkpoints_light/B2f_vit_frozen_model_state.pt",
        "metrics_json": f"{DELIVERY_CAPTION}/results/evaluate_caption/test_B2f_s42/test_metrics.json",
    },
    {
        "key": "B1",
        "title": "B1",
        "subtitle": "ResNet-101 网格 + Transformer 解码器",
        "badge": "",
        "config": "configs/caption/resnet_transformer.yaml",
        "checkpoint": f"{DELIVERY_CAPTION}/checkpoints_light/B1_resnet_transformer_model_state.pt",
        "metrics_json": f"{DELIVERY_CAPTION}/results/evaluate_caption/test_B1_s42/test_metrics.json",
    },
    {
        "key": "A",
        "title": "A",
        "subtitle": "ResNet-101 网格 + 加性注意力 + GRU",
        "badge": "",
        "config": "configs/caption/resnet_gru.yaml",
        "checkpoint": f"{DELIVERY_CAPTION}/checkpoints_light/A_resnet_gru_model_state.pt",
        "metrics_json": f"{DELIVERY_CAPTION}/results/evaluate_caption/test_A_s42/test_metrics.json",
    },
]

#: 模型 I 两臂（阈值均来自测试集评测 JSON：0.20）
MODEL1_SPECS: Dict[str, Dict[str, Any]] = {
    "A3": {
        "key": "A3",
        "title": "模型 I · A3（默认）",
        "subtitle": "三分支 · 关闭类别频率权重 · 食材 micro-F1 最优",
        "config": "configs/nutrition/cnn_multitask.yaml",
        "checkpoint": f"{DELIVERY_TASK2}/checkpoints_light/E8_A3_s42_model_state.pt",
        "threshold": 0.2,
        "metrics_json": f"{DELIVERY_TASK2}/results/evaluate_nutrition/test_E8_A3_s42/test_metrics.json",
    },
    "A1": {
        "key": "A1",
        "title": "模型 I · A1（对照）",
        "subtitle": "三分支 · 类别频率权重 · 总重 MAE 最优",
        "config": "configs/nutrition/cnn_multitask.yaml",
        "checkpoint": f"{DELIVERY_TASK2}/checkpoints_light/M1_A1_s42_model_state.pt",
        "threshold": 0.2,
        "metrics_json": f"{DELIVERY_TASK2}/results/evaluate_nutrition/test_M1_A1_s42/test_metrics.json",
    },
}

ARM_SPECS: Dict[str, Dict[str, Any]] = {
    "S": {
        "key": "S",
        "title": "臂 S",
        "subtitle": "单任务营养回归（无食材监督）",
        "config": "configs/nutrition/nutrition_only.yaml",
        "checkpoint": "checkpoints/nutrition/nutrition_only/best.pt",
        "metrics_json": f"../FoodLens_选做3营养估计交付/results/evaluate_nutrition_arm/S_test_s42/test_metrics.json",
    },
    "M": {
        "key": "M",
        "title": "臂 M",
        "subtitle": "食材识别 + 营养回归两头",
        "config": "configs/nutrition/ingredient_nutrition.yaml",
        "checkpoint": "checkpoints/nutrition/ingredient_nutrition/best.pt",
        "metrics_json": f"../FoodLens_选做3营养估计交付/results/evaluate_nutrition_arm/M_test_s42/test_metrics.json",
    },
}

NUTRITION_SPECS = {"model1": MODEL1_SPECS, "arms": ARM_SPECS}


def read_json(path: Path) -> Optional[Any]:
    """读 JSON；文件不存在返回 None（看板在缺文件时可降级）。"""
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _round_values(values: Iterable[float]) -> List[float]:
    return [round(float(value), 1) for value in values]


class Lab:
    """6 个模型的加载与单图推理。

    Parameters
    ----------
    device:
        ``"auto"`` / ``"cuda"`` / ``"cpu"``；auto 时有 CUDA 用 CUDA。
    logger:
        进度输出函数（默认 print）。启动时逐个模型报告加载耗时。
    """

    def __init__(self, device: str = "auto", logger: Callable[[str], None] = print) -> None:
        self.log = logger
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            logger("[lab] CUDA 不可用，回退 CPU")
            device = "cpu"
        self.device = torch.device(device)
        self._lock = threading.Lock()
        self.load_seconds: Dict[str, float] = {}

        self.mapping = LabelMapping.load(FOODLENS_ROOT / "data/metadata/label_map.json")
        self.label_map = read_json(FOODLENS_ROOT / "data/metadata/label_map.json") or {}

        # ---- 任务一：三种描述结构 ----
        self.caption_vocab = CaptionVocab.load(FOODLENS_ROOT / "data/metadata/food500_vocab.json")
        self.caption_paths: Dict[str, str] = {}
        self._caption_cfg: Dict[str, Any] = {}
        self.caption_metrics: Dict[str, Any] = {}
        self.caption_models: Dict[str, torch.nn.Module] = {}
        self.caption_transforms: Dict[str, Any] = {}
        for spec in CAPTION_SPECS:
            key = spec["key"]
            t0 = time.time()
            cfg = load_config(
                FOODLENS_ROOT / spec["config"],
                overrides={"model.encoder.pretrained": False},
            )
            model = CAPTION_MODELS[str(cfg.get_path("model.name"))].from_config(
                cfg, vocab_size=len(self.caption_vocab)
            )
            load_checkpoint(WORKSPACE / spec["checkpoint"], model, map_location="cpu")
            model.to(self.device).eval()
            self.caption_models[key] = model
            self._caption_cfg[key] = cfg
            image_size = int(cfg.get_path("data.image_size", 224))
            self.caption_transforms[key] = build_transforms(
                dict(cfg.get_path("data.transforms", {})), train=False, image_size=image_size
            )
            metrics = read_json(WORKSPACE / spec["metrics_json"]) or {}
            self.caption_metrics[key] = {
                "CIDEr-D": metrics.get("CIDEr-D"),
                "SPICE": metrics.get("SPICE"),
                "BLEU-4": metrics.get("BLEU-4"),
                "ROUGE-L": metrics.get("ROUGE-L"),
                "num_samples": metrics.get("num_samples"),
            }
            self.load_seconds["caption_" + key] = round(time.time() - t0, 1)
            logger(f"[lab] caption {key:<3} loaded in {self.load_seconds['caption_' + key]:.1f}s")

        # ---- 任务二：模型 I 两臂 ----
        self.m1_models: Dict[str, torch.nn.Module] = {}
        self.m1_thresholds: Dict[str, float] = {}
        self.m1_transforms: Dict[str, Any] = {}
        self.m1_metrics: Dict[str, Any] = {}
        for key, spec in MODEL1_SPECS.items():
            t0 = time.time()
            cfg = load_config(
                FOODLENS_ROOT / spec["config"],
                overrides={"model.backbone.pretrained": False},
            )
            model = CNNMultiTaskNutrition.from_config(cfg, class_names=self.mapping.names)
            load_checkpoint(WORKSPACE / spec["checkpoint"], model, map_location="cpu")
            model.to(self.device).eval()
            self.m1_models[key] = model
            self.m1_thresholds[key] = float(spec["threshold"])
            image_size = int(cfg.get_path("data.image_size", 224))
            self.m1_transforms[key] = build_transforms(
                dict(cfg.get_path("data.transforms", {})), train=False, image_size=image_size
            )
            self.m1_metrics[key] = read_json(WORKSPACE / spec["metrics_json"]) or {}
            self.load_seconds["model1_" + key] = round(time.time() - t0, 1)
            logger(f"[lab] modelI  {key:<3} loaded in {self.load_seconds['model1_' + key]:.1f}s")

        # ---- 选做③：臂 S / 臂 M ----
        self.arm_models: Dict[str, torch.nn.Module] = {}
        self.arm_transforms: Dict[str, Any] = {}
        self.arm_metrics: Dict[str, Any] = {}
        for key, spec in ARM_SPECS.items():
            t0 = time.time()
            cfg = load_config(
                FOODLENS_ROOT / spec["config"],
                overrides={"model.backbone.pretrained": False},
            )
            model = build_nutrition_arm(cfg, class_names=self.mapping.names if key == "M" else None)
            load_checkpoint(FOODLENS_ROOT / spec["checkpoint"], model, map_location="cpu")
            model.to(self.device).eval()
            self.arm_models[key] = model
            image_size = int(cfg.get_path("data.image_size", 224))
            self.arm_transforms[key] = build_transforms(
                dict(cfg.get_path("data.transforms", {})), train=False, image_size=image_size
            )
            self.arm_metrics[key] = read_json((FOODLENS_ROOT / spec["metrics_json"]).resolve()) or {}
            self.load_seconds["arm_" + key] = round(time.time() - t0, 1)
            logger(f"[lab] arm     {key:<3} loaded in {self.load_seconds['arm_' + key]:.1f}s")

    # ------------------------------------------------------------------ #
    # 设备信息
    # ------------------------------------------------------------------ #
    def device_info(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "device": str(self.device),
            "torch": torch.__version__,
            "gpu": None,
            "vram_gb": None,
            "counts": {
                "caption": len(self.caption_models),
                "model1": len(self.m1_models),
                "arms": len(self.arm_models),
            },
            "load_seconds": self.load_seconds,
        }
        if self.device.type == "cuda":
            info["gpu"] = torch.cuda.get_device_name(0)
            info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
        return info

    # ------------------------------------------------------------------ #
    # 推理：任务一（三结构）
    # ------------------------------------------------------------------ #
    def caption(self, image: Image.Image) -> Dict[str, Any]:
        """同一张图跑 A / B1 / B2 三个结构（beam=3），返回逐结构句子与耗时。"""
        results: List[Dict[str, Any]] = []
        with self._lock, torch.no_grad():
            for spec in CAPTION_SPECS:
                key = spec["key"]
                tensor = self.caption_transforms[key](image).unsqueeze(0).to(self.device)
                cfg = self._caption_cfg[key]
                beam = int(cfg.get_path("eval.beam_size", 3))
                max_length = int(cfg.get_path("eval.max_length", 30))
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                output = self.caption_models[key].generate(
                    tensor, max_length=max_length, beam_size=beam
                )
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                seconds = time.time() - t0
                text = self.caption_vocab.decode(output["sequences"][0].tolist())
                metrics = self.caption_metrics.get(key, {})
                results.append(
                    {
                        "key": key,
                        "title": spec["title"],
                        "subtitle": spec["subtitle"],
                        "badge": spec.get("badge", ""),
                        "caption": text,
                        "seconds": round(seconds, 3),
                        "beam_size": beam,
                        "test_metrics": {
                            "CIDEr-D": metrics.get("CIDEr-D"),
                            "SPICE": metrics.get("SPICE"),
                            "BLEU-4": metrics.get("BLEU-4"),
                            "ROUGE-L": metrics.get("ROUGE-L"),
                        },
                    }
                )
        return {"models": results}

    # ------------------------------------------------------------------ #
    # 推理：任务二（模型 I 两臂）
    # ------------------------------------------------------------------ #
    def model1(self, image: Image.Image) -> Dict[str, Any]:
        """模型 I A3（默认）+ A1 对照：输出结构化 JSON 与诊断。"""
        out: Dict[str, Any] = {}
        with self._lock, torch.no_grad():
            for key in ("A3", "A1"):
                model = self.m1_models[key]
                tensor = self.m1_transforms[key](image).unsqueeze(0).to(self.device)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                result = model.predict(tensor, threshold=self.m1_thresholds[key])[0]
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                metrics = self.m1_metrics.get(key, {})
                out[key] = {
                    "title": MODEL1_SPECS[key]["title"],
                    "subtitle": MODEL1_SPECS[key]["subtitle"],
                    "json": result["json"],
                    "diagnostics": result["diagnostics"],
                    "seconds": round(time.time() - t0, 3),
                    "threshold": self.m1_thresholds[key],
                    "test_metrics": {
                        "micro_f1": metrics.get("micro_f1"),
                        "macro_f1": metrics.get("macro_f1"),
                    },
                }
        return out

    # ------------------------------------------------------------------ #
    # 推理：选做③ 两臂 S / M
    # ------------------------------------------------------------------ #
    def arms(self, image: Image.Image) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        with self._lock, torch.no_grad():
            for key in ("S", "M"):
                model = self.arm_models[key]
                tensor = self.arm_transforms[key](image).unsqueeze(0).to(self.device)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                outputs = model(tensor)
                values = model.nutrition_head.to_original_space(outputs["nutrition_pred"])[0]
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                seconds = round(time.time() - t0, 3)
                entry: Dict[str, Any] = {
                    "title": ARM_SPECS[key]["title"],
                    "subtitle": ARM_SPECS[key]["subtitle"],
                    "values": _round_values(values.tolist()),
                    "seconds": seconds,
                }
                if "cls_logits" in outputs:
                    probs = torch.sigmoid(outputs["cls_logits"][0])
                    top_values, top_indices = torch.topk(probs, k=5)
                    entry["top_classes"] = [
                        {"name": self.mapping.names[i], "p": round(float(v), 3)}
                        for v, i in zip(top_values.tolist(), top_indices.tolist())
                    ]
                out[key] = entry
        return out

    def _target_labels(self) -> Dict[str, str]:
        return {target: NUTRITION_TARGET_LABELS[target] for target in NUTRITION_TARGETS}

    # ------------------------------------------------------------------ #
    # 批量推理（看板构建：测试集 506 张 → 逐图预测）
    # ------------------------------------------------------------------ #
    def predict_nutrition_batch(
        self, images: Sequence[Image.Image], batch_size: int = 32
    ) -> List[Dict[str, Any]]:
        """一次性对一批图跑 模型I(A3/A1) + 臂S/M，返回逐图预测字典列表。

        每项结构::

            {
              "a3": {"values": [5], "json": {...}, "diagnostics": {...}},
              "a1": {...},
              "s": [5], "m": [5], "m_top": [{"name","p"} x3]
            }
        """
        records: List[Dict[str, Any]] = []
        with self._lock, torch.no_grad():
            for start in range(0, len(images), batch_size):
                chunk = images[start : start + batch_size]
                # 三个模型族的变换参数一致（224 / ImageNet 均值方差），但分别构建，按各自变换取张量
                t_m1 = torch.stack([self.m1_transforms["A3"](img) for img in chunk]).to(self.device)
                t_s = torch.stack([self.arm_transforms["S"](img) for img in chunk]).to(self.device)
                t_m = torch.stack([self.arm_transforms["M"](img) for img in chunk]).to(self.device)

                m1_outputs: Dict[str, List[Dict[str, Any]]] = {}
                for key in ("A3", "A1"):
                    m1_outputs[key] = self.m1_models[key].predict(
                        t_m1, threshold=self.m1_thresholds[key]
                    )

                s_values = self.arm_models["S"].nutrition_head.to_original_space(
                    self.arm_models["S"](t_s)["nutrition_pred"]
                )
                m_out = self.arm_models["M"](t_m)
                m_values = self.arm_models["M"].nutrition_head.to_original_space(
                    m_out["nutrition_pred"]
                )
                m_probs = torch.sigmoid(m_out["cls_logits"])
                top_values, top_indices = torch.topk(m_probs, k=3, dim=1)

                for i in range(len(chunk)):
                    records.append(
                        {
                            "a3": {
                                "values": _round_values(
                                    [
                                        m1_outputs["A3"][i]["json"][target]
                                        for target in NUTRITION_TARGETS
                                    ]
                                ),
                                "json": m1_outputs["A3"][i]["json"],
                                "diagnostics": m1_outputs["A3"][i]["diagnostics"],
                            },
                            "a1": {
                                "values": _round_values(
                                    [
                                        m1_outputs["A1"][i]["json"][target]
                                        for target in NUTRITION_TARGETS
                                    ]
                                ),
                                "json": m1_outputs["A1"][i]["json"],
                                "diagnostics": m1_outputs["A1"][i]["diagnostics"],
                            },
                            "s": _round_values(s_values[i].tolist()),
                            "m": _round_values(m_values[i].tolist()),
                            "m_top": [
                                {"name": self.mapping.names[int(idx)], "p": round(float(val), 3)}
                                for val, idx in zip(top_values[i].tolist(), top_indices[i].tolist())
                            ],
                        }
                    )
        return records
