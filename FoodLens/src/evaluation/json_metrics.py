"""结构化 JSON 输出的解析、校验与评测（对应开题报告 2.3.4 与 5.6 的五级流水线）。

四级校验 + 五级生成校验分开实现，是为了让“环境不行”和“模型不行”可以被区分：

* :func:`parse_model_output` —— 文本 → dict（去代码围栏、括号配平、正则兜底）；
* :func:`validate_structure` —— 字段与类型；
* :func:`clip_numeric` —— 数值区间裁剪并**计数**（裁剪次数是要报告的指标）；
* :func:`check_macro_consistency` —— ``4P+9F+4C`` 与热量的偏差；
* :func:`closed_set_map` —— 食材名与 158 类做编辑距离匹配（阈值 0.85），
  匹配不上计入“幻觉率”。这一步只在模型 II 上需要，模型 I 的类名由构造保证。

本模块不依赖 torch，可以在纯 CPU、无数据的环境下单测。
"""

from __future__ import annotations

import difflib
import json
import logging
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .classification_metrics import multilabel_f1, prediction_count_stats
from .regression_metrics import regression_metrics

__all__ = [
    "DEFAULT_RANGES",
    "REQUIRED_ITEM_FIELDS",
    "REQUIRED_TOP_FIELDS",
    "check_macro_consistency",
    "clip_numeric",
    "closed_set_map",
    "evaluate_json_outputs",
    "parse_model_output",
    "validate_structure",
]

LOGGER = logging.getLogger("foodlens.evaluation.json")

REQUIRED_TOP_FIELDS: Tuple[str, ...] = (
    "items",
    "total_weight_g",
    "total_calories_kcal",
    "protein_g",
    "fat_g",
    "carbohydrate_g",
)
REQUIRED_ITEM_FIELDS: Tuple[str, ...] = ("name", "weight_g")

#: 数值合法区间（2.3.4 的“数值”一级校验）
DEFAULT_RANGES: Dict[str, Tuple[float, float]] = {
    "total_weight_g": (0.0, 3200.0),
    "total_calories_kcal": (0.0, 4200.0),
    "protein_g": (0.0, 400.0),
    "fat_g": (0.0, 400.0),
    "carbohydrate_g": (0.0, 800.0),
    "weight_g": (0.0, 3200.0),
}

_FENCE_PATTERN = re.compile(r"```(?:json)?\s*|\s*```", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# 1) 解析
# --------------------------------------------------------------------------- #
def _strip_fences(text: str) -> str:
    return _FENCE_PATTERN.sub("", text).strip()


def _balanced(text: str) -> bool:
    """括号配平检查（忽略字符串内部的括号）。"""
    depth = 0
    in_string = False
    escape = False
    for char in text:
        if escape:
            escape = False
            continue
        if char == "\\":
            escape = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0 and not in_string


def _first_json_block(text: str) -> Optional[str]:
    """提取第一个括号配平的 ``{...}`` 块（用于模型输出夹带解释文字的情形）。"""
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escape = False
        for position in range(start, len(text)):
            char = text[position]
            if escape:
                escape = False
                continue
            if char == "\\":
                escape = True
                continue
            if char == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start : position + 1]
        start = text.find("{", start + 1)
    return None


def parse_model_output(text: str) -> Dict[str, Any]:
    """模型输出文本 → dict，返回解析诊断信息。

    Returns
    -------
    dict
        ``{"parsed": dict|None, "stage": str, "error": str|None, "raw_length": int}``。
        ``stage`` 取值 ``fence_stripped`` / ``direct`` / ``regex_block`` / ``failed``，
        便于统计“需要兜底的比例”这一失败模式。
    """
    if not isinstance(text, str):
        return {"parsed": None, "stage": "invalid_input", "error": f"输入类型 {type(text).__name__}", "raw_length": 0}
    raw_length = len(text)
    stripped = _strip_fences(text)

    if not _balanced(stripped):
        # 以 "{" 开头说明整段本就是 JSON 对象，只是被截断/写坏。
        # 此时**不能**退回"提取第一个配平块"——那会把内层的 {"name":...} 当成答案，
        # 等于用残缺输出伪造一个合法结果。
        if stripped.startswith("{"):
            return {
                "parsed": None,
                "stage": "failed",
                "error": "括号不配平（疑似输出被截断）",
                "raw_length": raw_length,
            }
        block = _first_json_block(stripped)
        if block is None:
            return {
                "parsed": None,
                "stage": "failed",
                "error": "括号不配平且无法提取 JSON 块",
                "raw_length": raw_length,
            }
        stripped = block

    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError as exc:
        block = None if stripped.startswith("{") else _first_json_block(stripped)
        if block is not None and block != stripped:
            try:
                payload = json.loads(block)
            except json.JSONDecodeError:
                return {
                    "parsed": None,
                    "stage": "failed",
                    "error": f"JSON 解析失败: {exc}",
                    "raw_length": raw_length,
                }
            return {"parsed": payload, "stage": "regex_block", "error": None, "raw_length": raw_length}
        return {"parsed": None, "stage": "failed", "error": f"JSON 解析失败: {exc}", "raw_length": raw_length}

    if not isinstance(payload, dict):
        return {"parsed": None, "stage": "failed", "error": "顶层不是对象", "raw_length": raw_length}
    return {
        "parsed": payload,
        "stage": "direct",
        "error": None,
        "raw_length": raw_length,
    }


# --------------------------------------------------------------------------- #
# 2) 结构与数值校验
# --------------------------------------------------------------------------- #
def validate_structure(payload: Any) -> Dict[str, Any]:
    """字段与类型校验（不含数值范围）。"""
    errors: List[str] = []
    missing: List[str] = []
    if not isinstance(payload, dict):
        return {"valid": False, "errors": ["顶层不是对象"], "missing_fields": list(REQUIRED_TOP_FIELDS)}

    for key in REQUIRED_TOP_FIELDS:
        if key not in payload:
            missing.append(key)
    if missing:
        errors.append(f"缺少顶层字段: {missing}")

    items = payload.get("items")
    if not isinstance(items, list):
        errors.append("items 不是列表")
        items = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            errors.append(f"items[{index}] 不是对象")
            continue
        for key in REQUIRED_ITEM_FIELDS:
            if key not in item:
                errors.append(f"items[{index}] 缺少 {key}")
                continue
            if key == "name" and not isinstance(item[key], str):
                errors.append(f"items[{index}].name 不是字符串")
            if key == "weight_g" and not isinstance(item[key], (int, float)):
                errors.append(f"items[{index}].weight_g 不是数值")

    for key in REQUIRED_TOP_FIELDS:
        if key == "items" or key not in payload:
            continue
        if not isinstance(payload[key], (int, float)):
            errors.append(f"{key} 不是数值")

    return {"valid": not errors, "errors": errors, "missing_fields": missing, "num_items": len(items)}


def clip_numeric(
    payload: Mapping[str, Any],
    ranges: Optional[Mapping[str, Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    """把越界数值裁剪到合法区间，返回裁剪后的结构与裁剪记录。"""
    bounds = dict(DEFAULT_RANGES)
    if ranges:
        bounds.update({key: tuple(value) for key, value in ranges.items()})  # type: ignore[misc]

    clipped_payload = json.loads(json.dumps(payload)) if payload else {}
    clipped: List[Dict[str, Any]] = []

    for key, (low, high) in bounds.items():
        if key == "weight_g":
            continue
        if key in clipped_payload and isinstance(clipped_payload[key], (int, float)):
            original = float(clipped_payload[key])
            fixed = min(max(original, low), high)
            if abs(fixed - original) > 1e-9:
                clipped.append({"field": key, "from": original, "to": fixed})
                clipped_payload[key] = fixed

    items = clipped_payload.get("items")
    if isinstance(items, list):
        low, high = bounds.get("weight_g", (0.0, 3200.0))
        for index, item in enumerate(items):
            if isinstance(item, dict) and isinstance(item.get("weight_g"), (int, float)):
                original = float(item["weight_g"])
                fixed = min(max(original, low), high)
                if abs(fixed - original) > 1e-9:
                    clipped.append({"field": f"items[{index}].weight_g", "from": original, "to": fixed})
                    item["weight_g"] = fixed

    return {"payload": clipped_payload, "num_clipped": len(clipped), "clipped": clipped}


def check_macro_consistency(
    payload: Mapping[str, Any],
    tolerance: float = 0.30,
) -> Dict[str, Any]:
    """``4P + 9F + 4C`` 与热量的相对偏差（2.3.4 的第三级校验）。

    偏差超过 ``tolerance`` 记为不一致，但**只记录不报错**——标签本身也有 3.9% 中位、
    16.9% P90 的内部不一致（2.3.1），把标签噪声当成模型错误会误判。
    """
    try:
        protein = float(payload["protein_g"])
        fat = float(payload["fat_g"])
        carbohydrate = float(payload["carbohydrate_g"])
        calories = float(payload["total_calories_kcal"])
    except (KeyError, TypeError, ValueError):
        return {"applicable": False, "reason": "字段缺失或非数值"}
    if calories <= 0:
        return {"applicable": False, "reason": "热量为 0，无法计算相对偏差"}
    computed = 4.0 * protein + 9.0 * fat + 4.0 * carbohydrate
    relative = abs(computed - calories) / calories
    return {
        "applicable": True,
        "computed_kcal": round(computed, 2),
        "reported_kcal": round(calories, 2),
        "relative_error": round(relative, 4),
        "within_tolerance": bool(relative <= tolerance),
        "tolerance": tolerance,
    }


def closed_set_map(
    names: Sequence[str],
    class_names: Sequence[str],
    threshold: float = 0.85,
) -> Dict[str, Any]:
    """把自由文本食材名映射到闭集（158 类），基于编辑距离相似度。

    匹配不上（相似度 < 阈值）的名称被丢弃并计入“幻觉率”（报告 5.6 第 4 级）。
    """
    lookup = {name: name for name in class_names}
    mapped: List[Tuple[str, str, float]] = []
    unmatched: List[str] = []
    for name in names:
        candidate = " ".join(str(name).strip().lower().split())
        if candidate in lookup:
            mapped.append((str(name), candidate, 1.0))
            continue
        best_name, best_ratio = None, 0.0
        for class_name in class_names:
            ratio = difflib.SequenceMatcher(None, candidate, class_name).ratio()
            if ratio > best_ratio:
                best_name, best_ratio = class_name, ratio
        if best_name is not None and best_ratio >= threshold:
            mapped.append((str(name), best_name, round(best_ratio, 4)))
        else:
            unmatched.append(str(name))
    return {
        "mapped": mapped,
        "unmatched": unmatched,
        "hit_rate": round(len(mapped) / max(len(names), 1), 4),
        "threshold": threshold,
    }


# --------------------------------------------------------------------------- #
# 3) 整体评测
# --------------------------------------------------------------------------- #
def _items_to_matrix(
    records: Sequence[Iterable[str]],
    name_to_index: Mapping[str, int],
    num_classes: int,
) -> np.ndarray:
    matrix = np.zeros((len(records), num_classes), dtype=np.int8)
    for row, names in enumerate(records):
        for name in names:
            index = name_to_index.get(str(name))
            if index is not None:
                matrix[row, index] = 1
    return matrix


def evaluate_json_outputs(
    predictions: Mapping[str, str],
    references: Mapping[str, Mapping[str, Any]],
    class_names: Sequence[str],
    tolerance: float = 0.85,
    macro_consistency_tolerance: float = 0.30,
) -> Dict[str, Any]:
    """对模型输出做端到端评测（解析 → 结构 → 数值 → 闭集 → F1/MAE）。

    Parameters
    ----------
    predictions:
        ``{image_id: 模型原始输出文本}``。
    references:
        ``{image_id: 标准 JSON 结构}``（即 ``target`` 字段内容）。
    class_names:
        闭集类名（158 类），用于 hallucination 判定与多标签矩阵。
    tolerance:
        闭集名称匹配的编辑距离阈值（0.85，报告 5.6）。
    macro_consistency_tolerance:
        ``4P+9F+4C`` 与热量的允许相对偏差（0.30）。
    """
    ids = [key for key in predictions if key in references]
    if not ids:
        raise ValueError("predictions 与 references 没有共同的 image_id")

    name_to_index = {name: index for index, name in enumerate(class_names)}
    num_classes = len(class_names)
    stats = {
        "parse_success": 0,
        "structure_valid": 0,
        "numeric_valid": 0,
        "closed_set_hits": 0,
        "closed_set_names": 0,
        "clipped_total": 0,
        "macro_consistent": 0,
        "macro_applicable": 0,
        "regex_fallback": 0,
        "sum_vs_total_errors": [],
    }
    pred_names: List[List[str]] = []
    true_names: List[List[str]] = []
    pred_matrix_rows: List[np.ndarray] = []
    true_matrix_rows: List[np.ndarray] = []
    regression_keys = ("total_weight_g", "total_calories_kcal", "protein_g", "fat_g", "carbohydrate_g")
    pred_values: Dict[str, List[float]] = {key: [] for key in regression_keys}
    true_values: Dict[str, List[float]] = {key: [] for key in regression_keys}
    reg_masks: Dict[str, List[float]] = {key: [] for key in regression_keys}
    item_count_pred: List[int] = []
    item_count_true: List[int] = []
    failures: List[Dict[str, Any]] = []

    for image_id in ids:
        reference = references[image_id]
        parse_result = parse_model_output(predictions[image_id])
        payload = parse_result["parsed"]
        if parse_result["stage"] == "regex_block":
            stats["regex_fallback"] += 1

        true_items = reference.get("items", []) if isinstance(reference, Mapping) else []
        reference_names = [str(item.get("name")) for item in true_items if isinstance(item, Mapping)]
        true_names.append(reference_names)
        true_matrix_rows.append(_items_to_matrix([reference_names], name_to_index, num_classes)[0])
        item_count_true.append(len(reference_names))

        for key in regression_keys:
            value = reference.get(key) if isinstance(reference, Mapping) else None
            true_values[key].append(float(value) if isinstance(value, (int, float)) else float("nan"))
            reg_masks[key].append(1.0 if isinstance(value, (int, float)) else 0.0)

        if payload is None:
            failures.append({"image_id": image_id, "stage": parse_result["stage"], "error": parse_result["error"]})
            pred_names.append([])
            pred_matrix_rows.append(np.zeros(num_classes, dtype=np.int8))
            item_count_pred.append(0)
            for key in regression_keys:
                pred_values[key].append(float("nan"))
            continue

        stats["parse_success"] += 1
        structure = validate_structure(payload)
        if structure["valid"]:
            stats["structure_valid"] += 1
        else:
            failures.append({"image_id": image_id, "stage": "structure", "error": structure["errors"][:3]})

        clipped = clip_numeric(payload)
        stats["clipped_total"] += clipped["num_clipped"]
        numeric_ok = clipped["num_clipped"] == 0
        if numeric_ok:
            stats["numeric_valid"] += 1

        consistency = check_macro_consistency(clipped["payload"], tolerance=macro_consistency_tolerance)
        if consistency.get("applicable"):
            stats["macro_applicable"] += 1
            if consistency.get("within_tolerance"):
                stats["macro_consistent"] += 1

        raw_names = [
            str(item.get("name"))
            for item in clipped["payload"].get("items", [])
            if isinstance(item, Mapping) and item.get("name") is not None
        ]
        mapping_result = closed_set_map(raw_names, class_names, threshold=tolerance)
        stats["closed_set_names"] += len(raw_names)
        stats["closed_set_hits"] += len(mapping_result["mapped"])
        mapped_names = [target for _, target, _ in mapping_result["mapped"]]
        pred_names.append(mapped_names)
        pred_matrix_rows.append(_items_to_matrix([mapped_names], name_to_index, num_classes)[0])
        item_count_pred.append(len(mapped_names))

        payload_items = clipped["payload"].get("items", [])
        for key in regression_keys:
            value = clipped["payload"].get(key)
            pred_values[key].append(float(value) if isinstance(value, (int, float)) else float("nan"))

        total_weight = clipped["payload"].get("total_weight_g")
        if isinstance(total_weight, (int, float)) and float(total_weight) > 0 and payload_items:
            item_sum = sum(
                float(item.get("weight_g", 0.0))
                for item in payload_items
                if isinstance(item, Mapping) and isinstance(item.get("weight_g"), (int, float))
            )
            stats["sum_vs_total_errors"].append(abs(item_sum - float(total_weight)) / float(total_weight))

    pred_matrix = np.vstack(pred_matrix_rows) if pred_matrix_rows else np.zeros((0, num_classes))
    true_matrix = np.vstack(true_matrix_rows) if true_matrix_rows else np.zeros((0, num_classes))
    detection = multilabel_f1(true_matrix, pred_matrix) if len(ids) else {}
    count_stats = prediction_count_stats(pred_matrix, true_matrix) if len(ids) else {}

    regression: Dict[str, Dict[str, float]] = {}
    for key in regression_keys:
        pred_array = np.array(pred_values[key], dtype=np.float64)
        true_array = np.array(true_values[key], dtype=np.float64)
        mask = np.array(reg_masks[key], dtype=np.float64)
        regression[key] = regression_metrics(pred_array, true_array, mask)

    error_array = np.array(stats["sum_vs_total_errors"], dtype=np.float64)
    result: Dict[str, Any] = {
        "num_samples": len(ids),
        "parse_rate": round(stats["parse_success"] / len(ids), 4),
        "structure_valid_rate": round(stats["structure_valid"] / len(ids), 4),
        "numeric_valid_rate": round(stats["numeric_valid"] / len(ids), 4),
        "regex_fallback_rate": round(stats["regex_fallback"] / len(ids), 4),
        "closed_set_hit_rate": round(stats["closed_set_hits"] / max(stats["closed_set_names"], 1), 4),
        "hallucination_rate": round(
            1 - stats["closed_set_hits"] / max(stats["closed_set_names"], 1), 4
        ),
        "clipped_total": int(stats["clipped_total"]),
        "macro_consistency_rate": round(
            stats["macro_consistent"] / max(stats["macro_applicable"], 1), 4
        ),
        "sum_vs_total": {
            "count": int(error_array.size),
            "mean_relative_error": round(float(error_array.mean()), 4) if error_array.size else None,
            "p90_relative_error": round(float(np.quantile(error_array, 0.9)), 4) if error_array.size else None,
        },
        "ingredient_f1": {
            "micro_f1": detection.get("micro_f1"),
            "macro_f1": detection.get("macro_f1"),
            "num_classes_in_macro": detection.get("num_classes_in_macro"),
        },
        "item_counts": count_stats,
        "regression": regression,
        "failures": failures[:20],
    }
    result["json_legal_rate"] = round(
        min(result["structure_valid_rate"], result["numeric_valid_rate"]), 4
    )
    return result
