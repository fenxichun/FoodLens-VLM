#!/usr/bin/env python
"""数据审计：把开题报告 2.3.1 的检查表跑成可复现的脚本。

输出 ``results/data_audit/<timestamp>/`` 下每个划分一个 ``.json`` + ``.md``，
以及跨划分的类别口径汇总。

用法::

    python scripts/audit_data.py --config configs/data/nutrition5k.yaml
    python scripts/audit_data.py --config configs/data/food500.yaml --splits train,test
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse  # noqa: E402

from src.data.data_audit import (  # noqa: E402
    audit_captions,
    audit_nutrition,
    save_report,
    summarize_class_coverage,
)
from src.data.food500_dataset import load_json_records  # noqa: E402
from src.data.label_mapping import LabelMapping  # noqa: E402
from src.data.nutrition5k_dataset import read_jsonl  # noqa: E402
from src.utils.cli import save_json  # noqa: E402
from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.logger import get_logger, setup_logging  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="数据审计（字段齐全率 / 权重分布 / coverage / 类别覆盖）")
    parser.add_argument("--config", required=True)
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--out", default=None, help="输出目录，默认 results/data_audit/<timestamp>")
    parser.add_argument("--task", default=None, choices=["nutrition", "caption"])
    args = parser.parse_args()

    setup_logging("INFO")
    logger = get_logger("audit_data")
    config = load_config(args.config)
    task = args.task or str(config.get_path("project.task", "nutrition"))
    splits = [item.strip() for item in args.splits.split(",") if item.strip()]

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else _ROOT / "results" / "data_audit" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("输出目录: %s", out_dir)

    annotations_dir = config.resolve("data.annotations_dir", config.root)
    mapping = None
    map_path = config.get_path("data.label_map", None)
    if task == "nutrition" and map_path:
        candidate = resolve_path(str(map_path), config.root)
        if candidate.is_file():
            mapping = LabelMapping.load(candidate)
            logger.info("已加载类别映射: %d 类", mapping.num_classes)
        else:
            logger.warning("类别映射不存在（先跑 prepare_data.py）: %s", candidate)

    reports: Dict[str, Any] = {}
    class_names: Dict[str, List[str]] = {}
    class_counts: Dict[str, Dict[str, int]] = {}
    for split in splits:
        filename = config.get_path(f"data.splits.{split}", None)
        if not filename:
            logger.warning("配置里没有 %s 划分", split)
            continue
        path = annotations_dir / str(filename)
        if not path.is_file():
            logger.warning("文件不存在，跳过: %s", path)
            continue

        if task == "caption":
            records = load_json_records(path, list_key=config.get_path("data.list_key", None))
            report = audit_captions(records, dict(config.get_path("data.fields", {})), split=split)
        else:
            records = read_jsonl(path)
            report = audit_nutrition(
                records,
                dict(config.get_path("data.fields", {})),
                mapping=mapping,
                split=split,
            )
            fields = dict(config.get_path("data.fields", {}))
            name_key = fields.get("item_name", "name")
            items_path = fields.get("items", "target.items")
            from src.utils.config import get_by_path

            counts: Dict[str, int] = {}
            for record in records:
                for item in get_by_path(record, items_path, default=[]) or []:
                    if isinstance(item, dict) and item.get(name_key) is not None:
                        key = str(item[name_key]).strip().lower()
                        counts[key] = counts.get(key, 0) + 1
            class_names[split] = list(counts)
            class_counts[split] = counts

        reports[split] = report
        save_report(report, out_dir / f"audit_{split}.json", title=f"{split} 划分数据审计")
        logger.info("%s 审计完成", split)

    if task != "caption" and len(class_names) >= 2:
        coverage = summarize_class_coverage(class_names, min_frequency=class_counts, freq_threshold=5)
        save_json(coverage, out_dir / "class_scope.json", logger)
        reports["class_scope"] = coverage

    save_json({"config": str(config.source_path), "splits": splits, "reports": reports},
              out_dir / "audit_summary.json", logger)
    print(f"审计报告目录: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
