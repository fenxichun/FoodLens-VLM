#!/usr/bin/env python
"""选做③ 第一层评测：单张 RGB 营养估计两臂（5 目标 MAE/R² + 常数基线 + 分桶）。

阈值纪律与任务二一致：``--threshold`` 用验证集选出的值，测试集只接受固定阈值；
``--search-threshold`` 只能在验证集用。臂 S 没有分类头，阈值参数对它无效。

用法::

    python scripts/evaluate_nutrition_arm.py --config configs/nutrition/nutrition_only.yaml \
        --checkpoint checkpoints/nutrition/nutrition_only/best.pt --split test --name S_eval_test
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from torch.utils.data import DataLoader  # noqa: E402

from models.nutrition.nutrition_arms import build_nutrition_arm  # noqa: E402
from src.data.label_mapping import LabelMapping  # noqa: E402
from src.data.nutrition5k_dataset import (  # noqa: E402
    Nutrition5kDataset,
    collate_nutrition,
    read_jsonl,
    target_statistics,
)
from src.evaluation.classification_metrics import expand_threshold_grid  # noqa: E402
from src.evaluation.pipelines import evaluate_nutrition_arm  # noqa: E402
from src.training.checkpoint import load_checkpoint  # noqa: E402
from src.utils.cli import build_parser, prepare_run, save_json  # noqa: E402
from src.utils.config import resolve_path  # noqa: E402


def load_mapping(config: Any) -> Optional[LabelMapping]:
    path = config.get_path("data.label_map", None)
    if not path:
        return None
    resolved = resolve_path(str(path), config.root)
    if not resolved.is_file():
        raise SystemExit(f"类别映射不存在: {resolved}")
    return LabelMapping.load(resolved)


def main() -> int:
    parser = build_parser("选做③ 评测（单图营养估计两臂）", with_limit=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--threshold", type=float, default=None, help="验证集选出的分类阈值（仅臂 M 的 F1 诊断用）")
    parser.add_argument("--search-threshold", action="store_true", help="在当前划分上搜索阈值（仅验证集可用）")
    args = parser.parse_args()

    ctx = prepare_run(args, task="evaluate_nutrition_arm")
    config, logger, device = ctx.config, ctx.logger, ctx.device

    if args.search_threshold and args.split == "test":
        raise SystemExit("拒绝在测试集上搜索阈值（报告 5.8 的测试纪律）")

    model_name = str(config.get_path("model.name", ""))
    mapping = load_mapping(config)
    dataset = Nutrition5kDataset.from_config(config, args.split, mapping=mapping, limit=args.limit)
    logger.info("%s 数据集: %d 条 | 臂=%s", args.split, len(dataset), model_name)
    loader = DataLoader(
        dataset,
        batch_size=int(config.get_path("train.batch_size", 32)),
        shuffle=False,
        num_workers=int(config.get_path("train.num_workers", 0)),
        collate_fn=collate_nutrition,
    )

    class_names = mapping.names if mapping is not None else None
    model = build_nutrition_arm(config, class_names=class_names)
    ckpt = resolve_path(args.checkpoint, ctx.root)
    load_checkpoint(ckpt, model, map_location="cpu")
    model.to(device)

    fields = dict(config.get_path("data.fields", {}))
    train_records = read_jsonl(
        config.resolve("data.annotations_dir") / str(config.get_path("data.splits.train"))
    )
    calibration = target_statistics(train_records, fields)

    threshold = None if args.search_threshold else (args.threshold if args.threshold is not None else 0.5)
    metrics: Dict[str, Any] = evaluate_nutrition_arm(
        model,
        loader,
        device,
        threshold=threshold,
        threshold_grid=expand_threshold_grid(config.get_path("eval.threshold_grid", [0.5])),
        log_targets=config.get_path("data.log_targets", [True, True, False, False, False]),
        calibration=calibration,
    )
    metrics.update({"split": args.split, "checkpoint": str(ckpt), "model": model_name})
    save_json(metrics, ctx.output_dir / f"{args.split}_metrics.json", logger)

    logger.info("nutrition_mae_index = %s", metrics.get("nutrition_mae_index"))
    for target, payload in metrics["regression"].items():
        original = payload["original_space"]
        logger.info(
            "%-22s MAE=%s R2=%s (常数基线=%s)",
            target,
            original.get("mae"),
            original.get("r2"),
            payload.get("baseline_mean_mae"),
        )
    if "micro_f1" in metrics:
        logger.info("食材 micro_f1（诊断）= %s @ threshold %.2f", metrics["micro_f1"], metrics["threshold"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
