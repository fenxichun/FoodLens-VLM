#!/usr/bin/env python
"""任务二补充统计：表 3-1 朴素基线 + JSON 三级校验（报告 3.2 / 5.8）。

两个部分互相独立：

1. **朴素基线**（纯数据，不需要模型）：训练集均值/中位预测在测试集上的 5 项 MAE；
   固定 Top-5 高频类预测的 micro-F1 与 macro-F1（109 类主口径 / 118 类辅助口径）。
2. **JSON 三级校验**（需要模型）：用验证集选出的阈值拼装 JSON，统计
   结构合法率、数值合法率（含"掩码前需要修正"的比例）、Σ单项重量与预测总重的偏差分布。

用法::

    python scripts/task2_extras.py --config configs/nutrition/cnn_multitask.yaml \
        --checkpoint checkpoints/nutrition/cnn_multitask/best.pt --split test --threshold 0.35
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from torch.utils.data import DataLoader  # noqa: E402

from models.nutrition.cnn_multitask import CNNMultiTaskNutrition  # noqa: E402
from src.data.label_mapping import LabelMapping  # noqa: E402
from src.data.nutrition5k_dataset import (  # noqa: E402
    NUTRITION_TARGET_KEYS,
    TARGET_FIELD_KEYS,
    Nutrition5kDataset,
    collate_nutrition,
    read_jsonl,
    target_statistics,
)
from src.evaluation.classification_metrics import multilabel_f1, select_class_scope  # noqa: E402
from src.evaluation.pipelines import collect_nutrition_predictions  # noqa: E402
from src.training.checkpoint import load_checkpoint  # noqa: E402
from src.utils.cli import build_parser, prepare_run, save_json  # noqa: E402
from src.utils.config import get_by_path, resolve_path  # noqa: E402


def naive_baselines(config: Any, mapping: LabelMapping, fields: Dict[str, str]) -> Dict[str, Any]:
    """表 3-1：均值/中位预测的 MAE + 固定 Top-5 高频类的 F1。"""
    ann = config.resolve("data.annotations_dir")
    train = read_jsonl(ann / str(config.get_path("data.splits.train")))
    test = read_jsonl(ann / str(config.get_path("data.splits.test")))
    stats = target_statistics(train, fields)

    regression: Dict[str, Any] = {}
    for key in NUTRITION_TARGET_KEYS:
        path = fields.get(TARGET_FIELD_KEYS[key])
        values = [
            float(v)
            for v in (get_by_path(record, path, default=None) for record in test)
            if isinstance(v, (int, float))
        ]
        if not values or key not in stats:
            continue
        array = np.asarray(values, dtype=np.float64)
        mean, median = stats[key]["mean"], stats[key]["median"]
        regression[key] = {
            "num_test": len(values),
            "train_mean": mean,
            "train_median": median,
            "mae_mean_predictor": round(float(np.abs(array - mean).mean()), 4),
            "mae_median_predictor": round(float(np.abs(array - median).mean()), 4),
        }

    items_path = fields.get("items", "target.items")
    name_key = fields.get("item_name", "name")
    train_counts = mapping.frequencies(train, items_path=items_path, name_key=name_key)
    order = np.argsort(np.asarray(train_counts))[::-1]
    top5 = [int(i) for i in order[:5] if train_counts[i] > 0]

    truth = np.zeros((len(test), len(mapping)), dtype=np.int8)
    for row, record in enumerate(test):
        for item in get_by_path(record, items_path, default=[]) or []:
            if isinstance(item, dict) and item.get(name_key) is not None:
                index = mapping.index_of(str(item[name_key]))
                if index >= 0:
                    truth[row, index] = 1
    pred = np.zeros_like(truth)
    pred[:, top5] = 1

    detection = multilabel_f1(truth, pred)
    scope = select_class_scope(truth.sum(axis=0), train_counts, int(config.get_path("eval.macro_freq_threshold", 5)))
    out: Dict[str, Any] = {
        "top5_classes": [mapping.name_of(i) for i in top5],
        "micro_f1": round(detection["micro_f1"], 4),
        "micro_precision": round(detection["micro_precision"], 4),
        "micro_recall": round(detection["micro_recall"], 4),
        "truth_items_mean": round(float(truth.sum(axis=1).mean()), 3),
    }
    for name in ("main_scope", "auxiliary_scope"):
        payload = scope.get(name) or {}
        if payload.get("class_indices"):
            scoped = multilabel_f1(truth, pred, class_indices=payload["class_indices"])
            out[f"macro_f1_{name}"] = round(scoped["macro_f1"], 4)
            out[f"num_classes_{name}"] = scoped["num_classes_in_macro"]
    return {"regression": regression, "classification": out}


def json_checks(model: Any, loader: DataLoader, device: Any, mapping: LabelMapping, threshold: float) -> Dict[str, Any]:
    """JSON 三级校验：结构 / 数值 / Σ重量-总重一致性。"""
    collected = collect_nutrition_predictions(model, loader, device)
    probs = collected["probs"]
    log_weights = collected["log_weights"]
    nutrition = collected["nutrition"]
    masks = collected["weight_masks"]

    weights = np.expm1(np.clip(log_weights, 0.0, None))
    total_weight = np.expm1(np.clip(nutrition[:, 0], 0.0, None))
    calories = np.expm1(np.clip(nutrition[:, 1], 0.0, None))
    macros = nutrition[:, 2:5]

    rows = probs.shape[0]
    structure_bad = 0
    numeric_need_fix = 0
    numeric_bad_after = 0
    sum_ratios: List[float] = []
    pred_counts: List[int] = []

    for row in range(rows):
        selected = np.where(probs[row] >= threshold)[0]
        pred_counts.append(int(selected.size))
        item_weights = [float(weights[row, index]) for index in selected]

        record = {
            "items": [{"name": mapping.name_of(int(i)), "weight_g": w} for i, w in zip(selected, item_weights)],
            "total_weight_g": float(total_weight[row]),
            "total_calories_kcal": float(calories[row]),
            "protein_g": float(macros[row, 0]),
            "fat_g": float(macros[row, 1]),
            "carbohydrate_g": float(macros[row, 2]),
        }
        keys_ok = set(record) == {
            "items", "total_weight_g", "total_calories_kcal", "protein_g", "fat_g", "carbohydrate_g"
        }
        types_ok = all(
            isinstance(record[key], float) and np.isfinite(record[key])
            for key in ("total_weight_g", "total_calories_kcal", "protein_g", "fat_g", "carbohydrate_g")
        ) and all(isinstance(item["weight_g"], float) and np.isfinite(item["weight_g"]) for item in record["items"])
        if not (keys_ok and types_ok):
            structure_bad += 1

        needs_fix = (
            record["total_weight_g"] <= 0
            or record["total_calories_kcal"] < 0
            or min(record["protein_g"], record["fat_g"], record["carbohydrate_g"]) < 0
            or any(item["weight_g"] < 0 for item in record["items"])
        )
        if needs_fix:
            numeric_need_fix += 1
        clipped_ok = (
            max(record["total_weight_g"], 1e-6) > 0
            and min(
                record["total_calories_kcal"],
                record["protein_g"],
                record["fat_g"],
                record["carbohydrate_g"],
                min([item["weight_g"] for item in record["items"]] or [0.0]),
            )
            >= 0.0
        )
        if not clipped_ok:
            numeric_bad_after += 1

        item_sum = float(sum(item_weights))
        if record["total_weight_g"] > 0:
            sum_ratios.append(item_sum / record["total_weight_g"])

    truth_counts = (collected["labels"] > 0.5).sum(axis=1)
    ratios = np.asarray(sum_ratios) if sum_ratios else np.asarray([np.nan])
    return {
        "num_rows": rows,
        "structure_legal_rate": round(1.0 - structure_bad / rows, 4),
        "numeric_legal_rate_after_clip": round(1.0 - numeric_bad_after / rows, 4),
        "numeric_out_of_range_rate": round(numeric_need_fix / rows, 4),
        "weight_sum_over_total": {
            "mean": round(float(np.nanmean(ratios)), 3),
            "median": round(float(np.nanmedian(ratios)), 3),
            "p10": round(float(np.nanpercentile(ratios, 10)), 3),
            "p90": round(float(np.nanpercentile(ratios, 90)), 3),
            "abs_dev_median": round(float(np.nanmedian(np.abs(ratios - 1.0))), 3),
        },
        "predicted_items_mean": round(float(np.mean(pred_counts)), 3),
        "truth_items_mean": round(float(truth_counts.mean()), 3),
        "empty_prediction_rate": round(float(np.mean([c == 0 for c in pred_counts])), 4),
        "threshold": float(threshold),
    }


def main() -> int:
    parser = build_parser("任务二补充统计：朴素基线 + JSON 三级校验", with_limit=True)
    parser.add_argument("--checkpoint", default=None, help="不传则只算朴素基线")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    ctx = prepare_run(args, task="task2_extras")
    config, logger, device = ctx.config, ctx.logger, ctx.device
    mapping = LabelMapping.load(resolve_path(str(config.get_path("data.label_map")), config.root))
    fields = dict(config.get_path("data.fields", {}))
    logger.info("类别数: %d", len(mapping))

    payload: Dict[str, Any] = {"split": args.split}
    payload["baselines"] = naive_baselines(config, mapping, fields)
    logger.info("朴素基线: %s", payload["baselines"]["regression"].get("total_weight_g"))

    if args.checkpoint:
        dataset = Nutrition5kDataset.from_config(config, args.split, mapping=mapping, limit=args.limit)
        loader = DataLoader(
            dataset,
            batch_size=int(config.get_path("train.batch_size", 32)),
            shuffle=False,
            num_workers=int(config.get_path("train.num_workers", 0)),
            collate_fn=collate_nutrition,
        )
        model = CNNMultiTaskNutrition.from_config(config, class_names=mapping.names)
        load_checkpoint(resolve_path(args.checkpoint, ctx.root), model, map_location="cpu")
        model.to(device)
        payload["json_checks"] = json_checks(model, loader, device, mapping, float(args.threshold))
        logger.info("JSON 校验: %s", payload["json_checks"])

    save_json(payload, ctx.output_dir / f"{args.split}_extras.json", logger)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
