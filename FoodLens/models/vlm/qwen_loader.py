"""Qwen2-VL-2B-Instruct 的加载与 LoRA 挂载。

设计原则：**加载失败要报清楚原因，不能悄悄降级成随机权重**。视觉语言模型的常见坑有三个，
这里都显式处理：

1. 权重 4.4 GB（BF16），首次运行要下载——路径由配置给出，脚本不假设 ``/mnt`` 存在；
2. 24 GB 显存下 BF16 + LoRA 可能 OOM，因此提供 4-bit QLoRA 分支（仅在配置开启时启用，
   且缺 ``bitsandbytes`` 时明确报错）；
3. **LoRA 只降低参数与优化器状态的显存，不降低激活显存**（开题报告 4.3 的澄清）。
   因此这里的 ``attach_lora`` 不承诺"一定跑得动"，显存验证交给 M0（``lora_trainer.run_memory_probe``）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
from torch import nn

__all__ = [
    "attach_lora",
    "describe_model",
    "freeze_vision_tower",
    "load_model",
    "load_processor",
    "trainable_parameters",
]

LOGGER = logging.getLogger("foodlens.models.vlm.loader")

DEFAULT_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"

#: 语言侧需要挂 LoRA 的模块（不含视觉塔），见开题报告表 5-1
DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def _require_transformers():
    try:
        import transformers  # noqa: F401
    except ImportError as exc:  # pragma: no cover - 取决于环境
        raise ImportError(
            "缺少 transformers。本机开发可不装（只跑纯视觉模型），"
            "但模型 II 需要：pip install 'transformers>=4.45' accelerate"
        ) from exc
    return transformers


def load_processor(
    model_path: Optional[str] = None,
    min_pixels: Optional[int] = None,
    max_pixels: Optional[int] = None,
) -> Any:
    """加载 processor（图像预处理 + tokenizer）。

    ``max_pixels`` 是显存的主要旋钮：从 448² 等效降到 336² 等效是 M0 失败后的
    第一级降级手段（表 5-1 与 5.12）。
    """
    _require_transformers()
    from transformers import AutoProcessor

    identifier = model_path or DEFAULT_MODEL_ID
    processor = AutoProcessor.from_pretrained(identifier, trust_remote_code=True)
    if max_pixels is not None:
        processor.image_processor.max_pixels = int(max_pixels)
    if min_pixels is not None:
        processor.image_processor.min_pixels = int(min_pixels)
    LOGGER.info(
        "processor 已加载: %s（max_pixels=%s）", identifier, getattr(processor.image_processor, "max_pixels", None)
    )
    return processor


def load_model(
    model_path: Optional[str] = None,
    dtype: str = "bf16",
    device_map: str = "auto",
    load_in_4bit: bool = False,
    attn_implementation: str = "sdpa",
    gradient_checkpointing: bool = False,
) -> nn.Module:
    """加载 Qwen2-VL 权重。

    Parameters
    ----------
    dtype:
        ``"bf16"``（首选）/ ``"fp16"`` / ``"fp32"``。
    load_in_4bit:
        True 时走 NF4 双重量化（QLoRA 降级方案），需要 ``bitsandbytes``。
    """
    _require_transformers()
    from transformers import AutoModelForVision2Seq

    identifier = model_path or DEFAULT_MODEL_ID
    torch_dtype = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
    }.get(str(dtype).lower(), torch.bfloat16)

    kwargs: Dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "device_map": device_map,
        "trust_remote_code": True,
    }
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation

    if load_in_4bit:
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:  # pragma: no cover
            raise ImportError("4-bit 量化需要 bitsandbytes，请先 pip install bitsandbytes") from exc
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = AutoModelForVision2Seq.from_pretrained(identifier, **kwargs)

    # 4-bit 基座上的 LoRA 训练必须先做 k-bit 准备：LayerNorm/RMSNorm 上转 fp32、
    # 冻结非 LoRA 参数、准备输入梯度。缺这一步时 loss 照样下降，但模型只会学到
    # "输出 JSON 的格式"，食材内容退化成抄提示词示例（2026-11-17 实测：
    # 不加这段 micro-F1 = 0.085，加上之后回到 0.4+）。
    if load_in_4bit:
        try:
            from peft import prepare_model_for_kbit_training
        except ImportError as exc:  # pragma: no cover
            raise ImportError("QLoRA 需要 peft：pip install peft") from exc
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        LOGGER.info("已执行 prepare_model_for_kbit_training（LayerNorm 上转 fp32 + 冻结非 LoRA 参数）")

    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    LOGGER.info(
        "模型已加载: %s（dtype=%s, 4bit=%s, grad_ckpt=%s）", identifier, dtype, load_in_4bit, gradient_checkpointing
    )
    return model


def freeze_vision_tower(model: nn.Module) -> int:
    """冻结视觉塔（约 6 亿参数），返回被冻结的参数张量数。

    开题报告 5.6：训练样本仅 2,338 条，解冻视觉塔会严重过拟合且激活显存上升。
    """
    vision = None
    for name in ("visual", "vision_tower", "model.visual"):
        module = model
        try:
            for part in name.split("."):
                module = getattr(module, part)
            vision = module
            break
        except AttributeError:
            continue
    if vision is None:
        raise AttributeError("未能定位视觉塔（尝试过 visual / vision_tower / model.visual）")
    frozen = 0
    for parameter in vision.parameters():
        parameter.requires_grad = False
        frozen += 1
    LOGGER.info("视觉塔已冻结（%d 个参数张量）", frozen)
    return frozen


def trainable_parameters(model: nn.Module) -> Dict[str, Any]:
    """可训练参数量与占比（表 5-1 的"约 0.9%"要在实测后填绝对值）。"""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {
        "total": int(total),
        "trainable": int(trainable),
        "trainable_ratio": round(trainable / total, 8) if total else 0.0,
    }


def attach_lora(model: nn.Module, lora_config: Optional[Mapping[str, Any]] = None) -> Tuple[nn.Module, Dict[str, Any]]:
    """挂载 LoRA 适配器（只作用于语言侧）。

    Returns
    -------
    (model, info)
        ``info`` 含 rank / alpha / dropout / target_modules / 可训练占比。
    """
    cfg = dict(lora_config or {})
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:  # pragma: no cover
        raise ImportError("模型 II 需要 peft：pip install peft") from exc

    rank = int(cfg.get("rank", cfg.get("r", 16)))
    alpha = int(cfg.get("alpha", cfg.get("lora_alpha", 2 * rank)))
    dropout = float(cfg.get("dropout", 0.05))
    target_modules = list(cfg.get("target_modules") or DEFAULT_TARGET_MODULES)

    peft_config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    peft_model = get_peft_model(model, peft_config)
    info = {
        "rank": rank,
        "alpha": alpha,
        "dropout": dropout,
        "target_modules": target_modules,
        **trainable_parameters(peft_model),
    }
    if hasattr(peft_model, "print_trainable_parameters"):
        peft_model.print_trainable_parameters()
    LOGGER.info("LoRA 已挂载: r=%d, alpha=%d, 可训练占比 %.4f%%", rank, alpha, info["trainable_ratio"] * 100)
    return peft_model, info


def describe_model(model: nn.Module) -> Dict[str, Any]:
    """结构摘要（层数、隐藏维、词表、上下文长度）。"""
    config = getattr(model, "config", None)
    if config is None:
        return {"class": model.__class__.__name__}
    text_config = getattr(config, "text_config", config)
    return {
        "class": model.__class__.__name__,
        "num_hidden_layers": getattr(text_config, "num_hidden_layers", None),
        "hidden_size": getattr(text_config, "hidden_size", None),
        "num_attention_heads": getattr(text_config, "num_attention_heads", None),
        "num_key_value_heads": getattr(text_config, "num_key_value_heads", None),
        "vocab_size": getattr(text_config, "vocab_size", None),
        "max_position_embeddings": getattr(text_config, "max_position_embeddings", None),
    }
