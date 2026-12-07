#!/usr/bin/env python
"""模型 II 评测：生成 JSON → 五级校验 → F1 / MAE / 合法性 / 幻觉率。

评测对象是**端到端的原始输出文本**，不是模型内部的张量：这样"解析失败""名字编造"
"数值越界"都会如实计入指标，而不是被后处理掩盖（报告 5.6）。

用法::

    python scripts/evaluate_qwen2vl.py --config configs/vlm/qwen2vl_lora.yaml \
        --adapter checkpoints/vlm/qwen2vl_lora/adapter_epoch2 --split test
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse  # noqa: E402

from models.vlm.json_generator import JsonGenerator  # noqa: E402
from models.vlm.qwen_loader import load_model, load_processor  # noqa: E402
from src.data.label_mapping import LabelMapping  # noqa: E402
from src.data.nutrition5k_dataset import read_jsonl  # noqa: E402
from src.evaluation.json_metrics import evaluate_json_outputs  # noqa: E402
from src.utils.cli import prepare_run, save_json  # noqa: E402
from src.utils.config import resolve_path  # noqa: E402
from src.utils.device import resolve_device  # noqa: E402


def attach_adapter(model: Any, adapter_dir: Path) -> Any:
    """加载 LoRA adapter（缺 peft 时明确报错）。"""
    try:
        from peft import PeftModel
    except ImportError as exc:  # pragma: no cover
        raise ImportError("评测 LoRA 模型需要 peft：pip install peft") from exc
    return PeftModel.from_pretrained(model, str(adapter_dir))


def main() -> int:
    parser = argparse.ArgumentParser(description="模型 II 评测（JSON 合法性 / F1 / MAE / 幻觉率）")
    parser.add_argument("--config", required=True)
    parser.add_argument("--adapter", required=True, help="LoRA adapter 目录")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--limit", type=int, default=None, help="只评测前 N 条（调试）")
    parser.add_argument("--device", default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--load-in-4bit", action="store_true", help="QLoRA adapter 评测时须与训练一致")
    args = parser.parse_args()

    ctx = prepare_run(args, task="evaluate_qwen2vl")
    config, logger = ctx.config, ctx.logger
    device = resolve_device(args.device or config.get_path("device", "auto"))

    processor_cfg = config.get_path("processor", {})
    processor = load_processor(
        config.get_path("model.path", None),
        min_pixels=processor_cfg.get("min_pixels"),
        max_pixels=processor_cfg.get("max_pixels"),
    )
    model = load_model(
        config.get_path("model.path", None),
        dtype=str(config.get_path("model.dtype", "bf16")),
        load_in_4bit=bool(args.load_in_4bit or config.get_path("model.load_in_4bit", False)),
        attn_implementation=str(config.get_path("model.attn_implementation", "sdpa")),
    )
    adapter_dir = resolve_path(args.adapter, ctx.root)
    if not adapter_dir.is_dir():
        raise SystemExit(f"adapter 目录不存在: {adapter_dir}")
    model = attach_adapter(model, adapter_dir)
    model.eval()

    map_path = config.get_path("data.label_map", None)
    if not map_path:
        raise SystemExit("配置缺少 data.label_map；模型 II 的闭集映射也依赖它")
    mapping = LabelMapping.load(resolve_path(str(map_path), ctx.root))

    annotations_dir = config.resolve("data.annotations_dir")
    records = read_jsonl(annotations_dir / str(config.get_path(f"data.splits.{args.split}")))
    if args.limit:
        records = records[: args.limit]
    image_root = config.resolve(f"data.image_root.{args.split}", config.resolve("data.image_root"))
    fields = dict(config.get_path("data.fields", {}))

    generator = JsonGenerator.from_config(config, model, processor, mapping.names)
    predictions: Dict[str, str] = {}
    references: Dict[str, Dict[str, Any]] = {}
    diagnostics: List[Dict[str, Any]] = []

    from PIL import Image

    for index, record in enumerate(records):
        dish_id = str(record.get(fields.get("dish_id", "dish_id"), index))
        image_path = image_root / str(record.get(fields.get("image", "image")))
        if not image_path.is_file():
            logger.warning("跳过不存在的图像: %s", image_path)
            continue
        with Image.open(image_path) as handle:
            image = handle.convert("RGB")
        result = generator.generate(image)
        predictions[dish_id] = result["text"]
        references[dish_id] = record.get(fields.get("target", "target"), {})
        diagnostics.append({"dish_id": dish_id, **result["diagnostics"]})
        if (index + 1) % 50 == 0:
            logger.info("已生成 %d/%d", index + 1, len(records))

    if not predictions:
        raise SystemExit("没有生成任何结果：检查图像路径与划分配置")

    metrics = evaluate_json_outputs(
        predictions,
        references,
        class_names=mapping.names,
        tolerance=float(config.get_path("generation.match_threshold", 0.85)),
        macro_consistency_tolerance=float(config.get_path("generation.macro_tolerance", 0.30)),
    )
    metrics.update({"split": args.split, "adapter": str(adapter_dir), "num_samples": len(predictions)})
    save_json(metrics, ctx.output_dir / f"{args.split}_metrics.json", logger)
    save_json(diagnostics, ctx.output_dir / f"{args.split}_diagnostics.json", logger)

    logger.info("解析成功率 %.3f | JSON 合法率 %.3f | 幻觉率 %.3f",
                metrics["parse_rate"], metrics["json_legal_rate"], metrics["hallucination_rate"])
    logger.info("micro-F1 %s | macro-F1 %s",
                metrics["ingredient_f1"]["micro_f1"], metrics["ingredient_f1"]["macro_f1"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
