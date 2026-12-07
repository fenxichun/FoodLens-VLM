#!/usr/bin/env python
"""数据准备：构建固定类别映射、词表与规范化清单。

**不下载任何数据**。本脚本只做三件事：

1. 读原始标注 → 统计 → 落盘 ``data/metadata/``（类别映射、类频、划分统计）；
2. 生成 ``data/processed/`` 下的规范化清单（食材名归一、同名聚合、rho 标注），
   供审计与训练复核；
3. Food-500 Cap 存在时构建词表。

类别映射的顺序一经落盘就不能随意重建：模型输出维度与类别索引绑定，
重新构建会导致"第 37 维对应哪个名字"错位（报告 5.5.1）。

用法::

    python scripts/prepare_data.py --config configs/data/nutrition5k.yaml
    python scripts/prepare_data.py --config configs/data/food500.yaml
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse  # noqa: E402

from src.data.food500_dataset import CaptionVocab, load_json_records  # noqa: E402
from src.data.label_mapping import LabelMapping, aggregate_duplicate_items, normalize_name  # noqa: E402
from src.data.nutrition5k_dataset import (  # noqa: E402
    TARGET_FIELD_KEYS,
    compute_negative_weight,
    read_jsonl,
)
from src.utils.cli import save_json  # noqa: E402
from src.utils.config import Config, get_by_path, load_config  # noqa: E402
from src.utils.logger import get_logger, setup_logging  # noqa: E402


def _annotations_dir(config: Config) -> Path:
    return config.resolve("data.annotations_dir", config.root)


def _split_file(config: Config, split: str) -> Path:
    filename = config.get_path(f"data.splits.{split}", f"{split}.jsonl")
    return _annotations_dir(config) / str(filename)


def prepare_nutrition(config: Config, logger: Any) -> Dict[str, Any]:
    """统计三个划分、构建 158 类映射、写规范化清单。"""
    fields = dict(config.get_path("data.fields", {}))
    items_path = fields.get("items", "target.items")
    name_key = fields.get("item_name", "name")
    weight_key = fields.get("item_weight", "weight_g")

    splits: Dict[str, List[Dict[str, Any]]] = {}
    for split in ("train", "val", "test"):
        path = _split_file(config, split)
        if not path.is_file():
            logger.warning("缺少 %s 划分文件: %s（跳过）", split, path)
            continue
        splits[split] = read_jsonl(path)
        logger.info("%s: %d 条", split, len(splits[split]))
    if not splits:
        raise SystemExit("没有找到任何标注文件，先按 docs/data_pending_questions.md 准备数据")

    # 类别映射取三个划分的并集：模型输出维度固定为 158，未在训练集出现的类
    # 仍然占一维（召回率为 0，作为开集泛化的观察项，报告 2.3.1 / 5.8）
    all_names: List[str] = []
    for records in splits.values():
        for record in records:
            for item in get_by_path(record, items_path, default=[]) or []:
                if isinstance(item, dict) and item.get(name_key) is not None:
                    all_names.append(str(item[name_key]))
    mapping = LabelMapping.build(all_names)
    label_map_path = _ROOT / "data" / "metadata" / "label_map.json"
    mapping.save(label_map_path)
    logger.info("类别映射: %d 类 → %s", mapping.num_classes, label_map_path)

    split_stats: Dict[str, Any] = {}
    frequencies: Dict[str, List[int]] = {}
    processed_dir = _ROOT / "data" / "processed" / "nutrition5k"
    processed_dir.mkdir(parents=True, exist_ok=True)

    neg_cfg = config.get_path("data.negative_weight", {})
    for split, records in splits.items():
        counts = [0] * mapping.num_classes
        attr_counts = {"full": 0, "partial": 0, "severe": 0}
        processed_rows: List[Dict[str, Any]] = []
        for record in records:
            raw_items = [
                item for item in (get_by_path(record, items_path, default=[]) or []) if isinstance(item, dict)
            ]
            aggregated = aggregate_duplicate_items(raw_items, name_key=name_key, weight_key=weight_key)
            items: List[Dict[str, Any]] = []
            for item in aggregated:
                name = normalize_name(str(item.get(name_key, "")))
                index = mapping.index_of(name)
                if index < 0:
                    continue
                weight = item.get(weight_key)
                items.append({"name": name, "index": index, "weight_g": weight})
                counts[index] += 1
            coverage = get_by_path(record, fields.get("coverage", ""), default=None)
            rho = compute_negative_weight(
                coverage,
                full_threshold=float(neg_cfg.get("full_threshold", 0.99)),
                partial_lower=float(neg_cfg.get("partial_lower", 0.5)),
                partial_upper=float(neg_cfg.get("partial_upper", 0.99)),
            )
            if coverage is None:
                attr_counts["severe"] += 1
            elif float(coverage) >= float(neg_cfg.get("full_threshold", 0.99)):
                attr_counts["full"] += 1
            elif float(coverage) >= float(neg_cfg.get("partial_lower", 0.5)):
                attr_counts["partial"] += 1
            else:
                attr_counts["severe"] += 1

            processed_rows.append(
                {
                    "dish_id": record.get(fields.get("dish_id", "dish_id")),
                    "image": record.get(fields.get("image", "image")),
                    "items": items,
                    "coverage": coverage,
                    "neg_weight": rho,
                    "regression": {
                        target_key: get_by_path(record, fields.get(field_key, ""), default=None)
                        for target_key, field_key in TARGET_FIELD_KEYS.items()
                    },
                }
            )

        frequencies[split] = counts
        split_stats[split] = {
            "num_samples": len(records),
            "classes_present": sum(1 for value in counts if value > 0),
            "items_total": int(sum(counts)),
            "items_per_image": round(sum(counts) / max(len(records), 1), 3),
            "coverage_strata": attr_counts,
        }
        target = processed_dir / f"{split}.jsonl"
        with target.open("w", encoding="utf-8") as handle:
            for row in processed_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        logger.info("规范化清单已写入: %s", target)

    if "train" in splits:
        train_counts = frequencies["train"]
        frequent5 = [mapping.name_of(index) for index, value in enumerate(train_counts) if value >= 5]
        test_present = {mapping.name_of(i) for i, v in enumerate(frequencies.get("test", [])) if v > 0}
        unseen = sorted(test_present - {mapping.name_of(i) for i, v in enumerate(train_counts) if v > 0})
        main_scope = sorted(set(frequent5) & test_present) if test_present else []
        summary = {
            "num_classes": mapping.num_classes,
            "train_classes": split_stats.get("train", {}).get("classes_present"),
            "train_classes_freq_ge_5": len(frequent5),
            "main_scope_num_classes": len(main_scope),
            "main_scope_definition": "test_present ∩ train_freq>=5",
            "unseen_in_train": unseen,
        }
    else:
        summary = {"num_classes": mapping.num_classes}

    save_json(split_stats, _ROOT / "data" / "metadata" / "split_stats.json", logger)
    save_json({"classes": mapping.names, "counts": frequencies}, _ROOT / "data" / "metadata" / "class_frequencies.json", logger)
    save_json(summary, _ROOT / "data" / "metadata" / "class_scope.json", logger)
    return {"num_classes": mapping.num_classes, "splits": split_stats, "scope": summary}


def prepare_caption(config: Config, logger: Any) -> Dict[str, Any]:
    """构建词表（只读标注文件；图像可用性由数据集在训练时校验）。"""
    annotations_dir = _annotations_dir(config)
    fields = dict(config.get_path("data.fields", {}))
    list_key = config.get_path("data.list_key", None)
    totals: Dict[str, Any] = {}
    captions: List[str] = []

    for split in ("train", "val", "test"):
        filename = config.get_path(f"data.splits.{split}", None)
        if not filename:
            logger.warning("配置里没有 %s 划分，跳过", split)
            continue
        path = annotations_dir / str(filename)
        if not path.is_file():
            logger.warning("%s 划分文件不存在: %s（跳过）", split, path)
            continue
        records = load_json_records(path, list_key=list_key)
        totals[split] = len(records)
        for record in records:
            if "caption_list" in fields and fields["caption_list"]:
                values = get_by_path(record, fields["caption_list"], default=None) or []
                captions.extend(str(item) for item in values)
            else:
                value = get_by_path(record, fields.get("caption", ""), default=None)
                if value is not None:
                    captions.append(str(value))
        logger.info("%s: %d 条记录", split, len(records))

    if not captions:
        logger.warning(
            "没有读到任何描述文本：检查 configs/data/food500.yaml 的 fields 是否与实际键名一致"
        )
        return {"splits": totals, "vocab_size": 0}

    vocab = CaptionVocab.build(
        captions,
        min_freq=int(config.get_path("data.vocab_min_freq", 2)),
        max_size=config.get_path("data.vocab_max_size", 10000),
    )
    vocab_path = _ROOT / "data" / "metadata" / "food500_vocab.json"
    vocab.save(vocab_path)
    return {"splits": totals, "vocab_size": len(vocab), "vocab_path": str(vocab_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description="构建类别映射 / 词表 / 规范化清单")
    parser.add_argument("--config", required=True, help="数据配置路径，如 configs/data/nutrition5k.yaml")
    parser.add_argument("--task", default=None, choices=["nutrition", "caption"], help="覆盖配置里的任务类型")
    args = parser.parse_args()

    setup_logging("INFO")
    logger = get_logger("prepare_data")
    config = load_config(args.config)
    task = args.task or str(config.get_path("project.task", "nutrition"))
    logger.info("任务类型: %s", task)

    if task == "caption":
        summary = prepare_caption(config, logger)
    else:
        summary = prepare_nutrition(config, logger)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
