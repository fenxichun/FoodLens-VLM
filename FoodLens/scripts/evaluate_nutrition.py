#!/usr/bin/env python
"""任务二评测：食材 F1（多口径）+ 回归误差（原空间/监督空间、分桶、按 coverage 分层）。

阈值纪律：``--threshold`` 必须来自**验证集**选出的值（训练脚本会写进 train_summary.json）。
只有显式加 ``--search-threshold`` 才会在当前划分上搜索，那是验证集专用行为。

用法::

    python scripts/evaluate_nutrition.py --config configs/nutrition/cnn_multitask.yaml \
        --checkpoint checkpoints/nutrition/cnn_multitask/best.pt --split test --threshold 0.35
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from torch.utils.data import DataLoader  # noqa: E402

from models.nutrition.cnn_multitask import CNNMultiTaskNutrition  # noqa: E402
from src.data.label_mapping import LabelMapping  # noqa: E402
from src.data.nutrition5k_dataset import (  # noqa: E402
    Nutrition5kDataset,
    collate_nutrition,
    read_jsonl,
    target_statistics,
)
from src.evaluation.classification_metrics import expand_threshold_grid  # noqa: E402
from src.evaluation.pipelines import evaluate_nutrition_model  # noqa: E402
from src.training.checkpoint import load_checkpoint  # noqa: E402
from src.utils.cli import build_parser, prepare_run, save_json  # noqa: E402
from src.utils.config import resolve_path  # noqa: E402


def main() -> int:
    parser = build_parser("任务二评测（食材 F1 + 营养 MAE）", with_limit=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--threshold", type=float, default=None, help="验证集选出的阈值")
    parser.add_argument("--search-threshold", action="store_true", help="在当前划分上搜索阈值（仅验证集可用）")
    args = parser.parse_args()

    ctx = prepare_run(args, task="evaluate_nutrition")
    config, logger, device = ctx.config, ctx.logger, ctx.device

    map_path = config.get_path("data.label_map", None)
    if not map_path:
        raise SystemExit("配置缺少 data.label_map")
    resolved_map = resolve_path(str(map_path), config.root)
    if not resolved_map.is_file():
        raise SystemExit(f"类别映射不存在: {resolved_map}")
    mapping = LabelMapping.load(resolved_map)

    fields = dict(config.get_path("data.fields", {}))
    dataset = Nutrition5kDataset.from_config(config, args.split, mapping=mapping, limit=args.limit)
    logger.info("%s 数据集: %d 条", args.split, len(dataset))
    loader = DataLoader(
        dataset,
        batch_size=int(config.get_path("train.batch_size", 32)),
        shuffle=False,
        num_workers=int(config.get_path("train.num_workers", 0)),
        collate_fn=collate_nutrition,
    )

    model = CNNMultiTaskNutrition.from_config(config, class_names=mapping.names)
    ckpt = resolve_path(args.checkpoint, ctx.root)
    load_checkpoint(ckpt, model, map_location="cpu")
    model.to(device)

    if args.search_threshold and args.split == "test":
        raise SystemExit("拒绝在测试集上搜索阈值（报告 5.8 的测试纪律）")

    train_records = read_jsonl(config.resolve("data.annotations_dir") / str(config.get_path("data.splits.train")))
    train_counts: List[int] = mapping.frequencies(
        train_records,
        items_path=fields.get("items", "target.items"),
        name_key=fields.get("item_name", "name"),
    )
    calibration = target_statistics(train_records, fields)

    metrics: Dict[str, Any] = evaluate_nutrition_model(
        model,
        loader,
        device,
        threshold=None if args.search_threshold else (args.threshold if args.threshold is not None else 0.5),
        threshold_grid=expand_threshold_grid(config.get_path("eval.threshold_grid", [0.5])),
        macro_freq_threshold=int(config.get_path("eval.macro_freq_threshold", 5)),
        train_counts=train_counts,
        log_targets=config.get_path("data.log_targets", [True, True, False, False, False]),
        calibration=calibration,
    )
    metrics.update({"split": args.split, "checkpoint": str(ckpt), "model": "cnn_multitask"})
    save_json(metrics, ctx.output_dir / f"{args.split}_metrics.json", logger)

    logger.info("阈值: %.2f（%s）", metrics["threshold"], "搜索" if args.search_threshold else "固定")
    for key in ("micro_f1", "macro_f1", "macro_scope", "macro_num_classes"):
        logger.info("%-18s : %s", key, metrics["ingredient"].get(key))
    for target, payload in metrics["regression"].items():
        logger.info("%-22s MAE(原空间) = %s", target, payload["original_space"].get("mae"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
