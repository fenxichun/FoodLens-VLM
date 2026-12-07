"""数据审计：先核查标签，再定建模（开题报告 2.3.1 的脚本化版本）。

审计输出的是**事实**，不是假设：字段齐全率、单项重量分布、Σ食材重量与总重量的一致率、
coverage 分桶、每图食材项数、类别覆盖与开集情况。这些数字直接决定损失设计与评测口径，
因此必须能用一条命令重跑（``scripts/audit_data.py``）。

实现只依赖标准库 + 可选的 :class:`LabelMapping`，不读图像像素，几秒钟就能跑完全集。
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..utils.config import get_by_path
from .label_mapping import LabelMapping, normalize_name

__all__ = [
    "audit_nutrition",
    "audit_captions",
    "quantiles",
    "render_markdown",
    "save_report",
]

LOGGER = logging.getLogger("foodlens.data.audit")

COVERAGE_BUCKETS: Tuple[Tuple[str, float, float], ...] = (
    ("完整 >=0.99", 0.99, math.inf),
    ("部分 0.9-0.99", 0.9, 0.99),
    ("不完整 0.5-0.9", 0.5, 0.9),
    ("严重 <0.5", -math.inf, 0.5),
)


def quantiles(values: Sequence[float], points: Sequence[float] = (0.25, 0.5, 0.75, 0.9, 0.99)) -> Dict[str, float]:
    """线性插值分位数（不引入 numpy，保证审计脚本在最简环境也能跑）。"""
    data = sorted(float(value) for value in values if value is not None and math.isfinite(float(value)))
    if not data:
        return {}
    result: Dict[str, float] = {}
    for point in points:
        position = (len(data) - 1) * point
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            value = data[lower]
        else:
            weight = position - lower
            value = data[lower] * (1 - weight) + data[upper] * weight
        result[f"p{int(round(point * 100))}"] = round(value, 3)
    return result


def _mean(values: Sequence[float]) -> Optional[float]:
    filtered = [float(value) for value in values if value is not None]
    if not filtered:
        return None
    return round(sum(filtered) / len(filtered), 3)


def _get(record: Mapping[str, Any], path: Optional[str], default: Any = None) -> Any:
    if not path:
        return default
    return get_by_path(record, path, default=default)


def audit_nutrition(
    records: Sequence[Mapping[str, Any]],
    fields: Mapping[str, str],
    mapping: Optional[LabelMapping] = None,
    split: str = "unknown",
    coverage_checks: Sequence[float] = (1.0, 0.99, 0.9, 0.5),
) -> Dict[str, Any]:
    """审计一个划分的结构化标注，返回可渲染为 Markdown 的字典。"""
    total = len(records)
    field_presence: Dict[str, int] = defaultdict(int)
    item_count_per_image: List[float] = []
    item_weights: List[float] = []
    coverage_values: List[float] = []
    sum_vs_total_ratio: List[float] = []
    sum_equals_total = 0
    coverage_over_one: List[str] = []
    duplicate_name_images = 0
    nutrition_consistency: List[float] = []
    class_counter: Counter = Counter()
    missing_weight_items = 0
    nonpositive_weight_items = 0
    total_items = 0

    check_fields = [
        ("items", fields.get("items")),
        ("total_weight", fields.get("total_weight")),
        ("calories", fields.get("calories")),
        ("protein", fields.get("protein")),
        ("fat", fields.get("fat")),
        ("carbohydrate", fields.get("carbohydrate")),
    ]

    for record in records:
        for label, path in check_fields:
            if path and _get(record, path, None) is not None:
                field_presence[label] += 1
        if _get(record, fields.get("coverage"), None) is not None:
            field_presence["coverage"] += 1
        if _get(record, fields.get("dish_id"), None) is not None:
            field_presence["dish_id"] += 1
        if _get(record, fields.get("image"), None) is not None:
            field_presence["image"] += 1

        items = _get(record, fields.get("items"), []) or []
        items = [item for item in items if isinstance(item, Mapping)]
        item_count_per_image.append(float(len(items)))
        total_items += len(items)

        names: List[str] = []
        weight_sum = 0.0
        has_missing_weight = False
        name_key = fields.get("item_name", "name")
        weight_key = fields.get("item_weight", "weight_g")
        for item in items:
            raw_name = item.get(name_key)
            if raw_name is None:
                continue
            name = normalize_name(str(raw_name))
            names.append(name)
            class_counter[name] += 1
            weight = item.get(weight_key)
            if weight is None:
                missing_weight_items += 1
                has_missing_weight = True
                continue
            weight_value = float(weight)
            if weight_value <= 0:
                nonpositive_weight_items += 1
            item_weights.append(weight_value)
            weight_sum += weight_value

        if len(names) != len(set(names)):
            duplicate_name_images += 1

        coverage = _get(record, fields.get("coverage"), None)
        total_weight = _get(record, fields.get("total_weight"), None)
        if coverage is not None:
            coverage_values.append(float(coverage))
            if float(coverage) > 1.0:
                coverage_over_one.append(str(_get(record, fields.get("dish_id"), "?")))
        if total_weight is not None and float(total_weight) > 0 and not has_missing_weight:
            ratio = weight_sum / float(total_weight)
            sum_vs_total_ratio.append(ratio)
            if abs(ratio - 1.0) <= 1e-3:
                sum_equals_total += 1

        protein = _get(record, fields.get("protein"), None)
        fat = _get(record, fields.get("fat"), None)
        carb = _get(record, fields.get("carbohydrate"), None)
        calories = _get(record, fields.get("calories"), None)
        if None not in (protein, fat, carb, calories) and float(calories) > 0:
            computed = 4 * float(protein) + 9 * float(fat) + 4 * float(carb)
            nutrition_consistency.append(abs(computed - float(calories)) / float(calories))

    buckets: Dict[str, Dict[str, Any]] = {}
    for label, low, high in COVERAGE_BUCKETS:
        rows = [
            record
            for record in records
            if _get(record, fields.get("coverage"), None) is not None
            and low <= float(_get(record, fields.get("coverage"))) < high
        ]
        bucket_items = [len(_get(row, fields.get("items"), []) or []) for row in rows]
        bucket_total = [_get(row, fields.get("total_weight"), None) for row in rows]
        bucket_cal = [_get(row, fields.get("calories"), None) for row in rows]
        buckets[label] = {
            "count": len(rows),
            "share": round(len(rows) / total, 4) if total else 0.0,
            "items_mean": _mean(bucket_items),
            "total_weight_median": quantiles([v for v in bucket_total if v is not None], (0.5,)).get("p50"),
            "calories_median": quantiles([v for v in bucket_cal if v is not None], (0.5,)).get("p50"),
        }

    report: Dict[str, Any] = {
        "split": split,
        "num_records": total,
        "field_presence": {key: f"{count}/{total}" for key, count in sorted(field_presence.items())},
        "items_total": total_items,
        "items_per_image": {
            "mean": _mean(item_count_per_image),
            "median": quantiles(item_count_per_image, (0.5,)).get("p50"),
            "max": max(item_count_per_image) if item_count_per_image else None,
        },
        "item_weight_g": {
            "count": len(item_weights),
            "quantiles": quantiles(item_weights, (0.25, 0.5, 0.75, 0.99)),
            "max": max(item_weights) if item_weights else None,
            "missing": missing_weight_items,
            "nonpositive": nonpositive_weight_items,
        },
        "duplicate_name_images": duplicate_name_images,
        "sum_vs_total": {
            "comparable": len(sum_vs_total_ratio),
            "exact_match": sum_equals_total,
            "exact_match_rate": round(sum_equals_total / len(sum_vs_total_ratio), 4)
            if sum_vs_total_ratio
            else None,
            "abs_relative_error_quantiles": quantiles([abs(1 - r) for r in sum_vs_total_ratio], (0.5, 0.9)),
            "max_abs_relative_error": round(max((abs(1 - r) for r in sum_vs_total_ratio), default=0.0), 4),
        },
        "coverage": {
            "quantiles": quantiles(coverage_values, (0.05, 0.5, 0.9)),
            "min": min(coverage_values) if coverage_values else None,
            "over_one_count": len(coverage_over_one),
            "over_one_ids": coverage_over_one[:10],
        },
        "coverage_buckets": buckets,
        "macro_consistency_4p9f4c": {
            "count": len(nutrition_consistency),
            "quantiles": quantiles(nutrition_consistency, (0.5, 0.9)),
            "max": round(max(nutrition_consistency), 4) if nutrition_consistency else None,
        },
        "unique_classes": len(class_counter),
    }

    if mapping is not None:
        counts = [class_counter.get(name, 0) for name in mapping.names]
        report["classes_outside_mapping"] = sorted(
            name for name in class_counter if mapping.index_of(name) < 0
        )[:20]
        report["class_frequency"] = {
            "num_classes_in_mapping": mapping.num_classes,
            "classes_seen": sum(1 for value in counts if value > 0),
            "freq_1": sum(1 for value in counts if value == 1),
            "freq_2_to_5": sum(1 for value in counts if 2 <= value <= 5),
            "freq_ge_5": sum(1 for value in counts if value >= 5),
            "top20_share": round(sum(sorted(counts, reverse=True)[:20]) / max(sum(counts), 1), 4),
        }
    else:
        report["class_frequency"] = {
            "classes_seen": len(class_counter),
            "freq_1": sum(1 for value in class_counter.values() if value == 1),
            "freq_2_to_5": sum(1 for value in class_counter.values() if 2 <= value <= 5),
            "freq_ge_5": sum(1 for value in class_counter.values() if value >= 5),
            "top20_share": round(
                sum(sorted(class_counter.values(), reverse=True)[:20]) / max(sum(class_counter.values()), 1), 4
            ),
        }
    return report


def audit_captions(
    records: Sequence[Mapping[str, Any]],
    fields: Mapping[str, str],
    split: str = "unknown",
) -> Dict[str, Any]:
    """审计图文对：字段齐全率、描述长度分布、一句多句情况。"""
    total = len(records)
    lengths: List[int] = []
    ref_counts: Counter = Counter()
    missing_caption = 0
    missing_image = 0
    empty_caption = 0
    duplicates: Counter = Counter()

    for record in records:
        image = _get(record, fields.get("image"), None)
        if image is None:
            missing_image += 1
        else:
            duplicates[str(image)] += 1

        if "caption_list" in fields and fields["caption_list"]:
            values = _get(record, fields["caption_list"], None)
            captions = [str(item) for item in values] if values else []
        else:
            value = _get(record, fields.get("caption"), None)
            captions = [str(value)] if value is not None else []

        if not captions:
            missing_caption += 1
            continue
        if all(not caption.strip() for caption in captions):
            empty_caption += 1
        ref_counts[len(captions)] += 1
        for caption in captions:
            lengths.append(len(caption.split()))

    repeated = {key: value for key, value in duplicates.items() if value > 1}
    return {
        "split": split,
        "num_records": total,
        "missing_image_field": missing_image,
        "missing_caption_field": missing_caption,
        "empty_caption": empty_caption,
        "duplicate_image_paths": len(repeated),
        "references_per_image": dict(ref_counts),
        "caption_words": {
            "mean": _mean(lengths),
            "quantiles": quantiles(lengths, (0.5, 0.9, 0.99)),
            "min": min(lengths) if lengths else None,
            "max": max(lengths) if lengths else None,
        },
    }


def _format_mapping(mapping: Mapping[str, Any], indent: int = 0) -> List[str]:
    """把嵌套字典渲染成 Markdown 列表（标量一行，字典递归）。"""
    lines: List[str] = []
    pad = "  " * indent
    for key, value in mapping.items():
        if isinstance(value, Mapping):
            lines.append(f"{pad}- **{key}**")
            lines.extend(_format_mapping(value, indent + 1))
        else:
            lines.append(f"{pad}- {key}: `{value}`")
    return lines


def render_markdown(report: Mapping[str, Any], title: str = "数据审计报告") -> str:
    """把审计字典渲染为 Markdown。"""
    lines: List[str] = [f"# {title}", ""]
    lines.append(
        "> 本报告由 `scripts/audit_data.py` 自动生成，数字来自原始标注文件的实际统计，"
        "不含任何假设或估计值。"
    )
    lines.append("")
    for section, payload in report.items():
        lines.append(f"## {section}")
        lines.append("")
        if isinstance(payload, Mapping):
            lines.extend(_format_mapping(payload))
        elif isinstance(payload, (list, tuple)):
            lines.append(", ".join(f"`{item}`" for item in payload) or "（空）")
        else:
            lines.append(f"`{payload}`")
        lines.append("")
    return "\n".join(lines)


def save_report(report: Mapping[str, Any], path: Path | str, title: str = "数据审计报告") -> Path:
    """把审计结果落盘为 ``.json`` 与 ``.md`` 两个文件（同名不同后缀）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    json_path = target.with_suffix(".json")
    md_path = target.with_suffix(".md")
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    md_path.write_text(render_markdown(report, title=title), encoding="utf-8")
    LOGGER.info("审计报告已写入: %s / %s", json_path, md_path)
    return md_path


def summarize_class_coverage(
    split_class_names: Mapping[str, Iterable[str]],
    min_frequency: Mapping[str, int] | None = None,
    freq_threshold: int = 5,
) -> Dict[str, Any]:
    """跨划分的类别覆盖统计（开题报告 5.8 的 109 / 118 / 3 类口径）。

    Parameters
    ----------
    split_class_names:
        ``{"train": [...], "val": [...], "test": [...]}``，每个值是该划分出现过的类名集合。
    min_frequency:
        每个划分内各类的出现次数，用于算"训练集频率 ≥5 次"的口径。
    """
    sets = {key: {normalize_name(name) for name in names} for key, names in split_class_names.items()}
    result: Dict[str, Any] = {
        "per_split_counts": {key: len(value) for key, value in sets.items()},
        "union": len(set().union(*sets.values())) if sets else 0,
    }
    train = sets.get("train", set())
    test = sets.get("test", set())
    if test:
        result["test_only"] = sorted(test - train)
        result["test_intersection_train"] = len(test & train)
    if train and test and min_frequency:
        freq = min_frequency.get("train", {})
        frequent = {name for name, count in freq.items() if count >= freq_threshold}
        main_scope = test & frequent
        result["main_scope"] = {
            "definition": f"test ∩ train_freq>={freq_threshold}",
            "num_classes": len(main_scope),
        }
    return result
