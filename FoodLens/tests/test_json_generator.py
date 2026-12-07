"""JSON 生成后处理与评测的测试。

这些用例模拟的是**真实的模型失败模式**：夹带解释文字、代码围栏、名字拼错、
数值越界、字段缺失。它们不需要模型，只测解析与校验链路——所以能稳定复现、
也不会把"环境不可用"误判成"模型不行"。
"""

from __future__ import annotations

import json

import pytest

from models.vlm.json_generator import JsonPostProcessor
from src.evaluation.json_metrics import (
    check_macro_consistency,
    clip_numeric,
    closed_set_map,
    evaluate_json_outputs,
    parse_model_output,
    validate_structure,
)

CLASSES = ["bacon", "brown rice", "cherry tomatoes", "egg", "spinach (raw)"]

VALID_PAYLOAD = {
    "items": [{"name": "bacon", "weight_g": 25.0}, {"name": "egg", "weight_g": 50.0}],
    "total_weight_g": 75.0,
    "total_calories_kcal": 250.0,
    "protein_g": 12.0,
    "fat_g": 15.0,
    "carbohydrate_g": 5.0,
}


# --------------------------------------------------------------------------- #
# 解析
# --------------------------------------------------------------------------- #
def test_parse_plain_json() -> None:
    result = parse_model_output(json.dumps(VALID_PAYLOAD))
    assert result["stage"] == "direct"
    assert result["parsed"] == VALID_PAYLOAD


def test_parse_strips_code_fence() -> None:
    text = "```json\n" + json.dumps(VALID_PAYLOAD) + "\n```"
    result = parse_model_output(text)
    assert result["parsed"] is not None


def test_parse_extracts_json_from_prose() -> None:
    text = "Sure. Here is the result:\n" + json.dumps(VALID_PAYLOAD) + "\nHope this helps!"
    result = parse_model_output(text)
    assert result["parsed"] == VALID_PAYLOAD
    assert result["stage"] in {"direct", "regex_block"}


def test_parse_truncated_json_fails_cleanly() -> None:
    text = '{"items": [{"name": "bacon", "weight_g": 25.0}], "total_weight_g":'
    result = parse_model_output(text)
    assert result["parsed"] is None
    assert result["stage"] == "failed"
    assert result["error"]


def test_parse_non_object_top_level() -> None:
    result = parse_model_output("[1, 2, 3]")
    assert result["parsed"] is None


def test_parse_non_string_input() -> None:
    result = parse_model_output(None)  # type: ignore[arg-type]
    assert result["parsed"] is None
    assert result["stage"] == "invalid_input"


# --------------------------------------------------------------------------- #
# 结构与数值
# --------------------------------------------------------------------------- #
def test_validate_structure_ok() -> None:
    assert validate_structure(VALID_PAYLOAD)["valid"] is True


def test_validate_structure_missing_fields() -> None:
    payload = dict(VALID_PAYLOAD)
    payload.pop("protein_g")
    result = validate_structure(payload)
    assert result["valid"] is False
    assert "protein_g" in result["missing_fields"]


def test_validate_structure_bad_item_type() -> None:
    payload = json.loads(json.dumps(VALID_PAYLOAD))
    payload["items"][0]["weight_g"] = "25 g"
    result = validate_structure(payload)
    assert result["valid"] is False


def test_clip_numeric_counts_and_clamps() -> None:
    payload = json.loads(json.dumps(VALID_PAYLOAD))
    payload["total_calories_kcal"] = 9999.0
    payload["items"][0]["weight_g"] = -5.0
    clipped = clip_numeric(payload)
    assert clipped["num_clipped"] == 2
    assert clipped["payload"]["total_calories_kcal"] == 4200.0
    assert clipped["payload"]["items"][0]["weight_g"] == 0.0


def test_clip_numeric_leaves_valid_values_alone() -> None:
    clipped = clip_numeric(VALID_PAYLOAD)
    assert clipped["num_clipped"] == 0


def test_macro_consistency() -> None:
    # 4*12 + 9*15 + 4*5 = 203 vs 250 → 18.8% 偏差，在 30% 容差内
    result = check_macro_consistency(VALID_PAYLOAD)
    assert result["applicable"] is True
    assert result["within_tolerance"] is True

    bad = dict(VALID_PAYLOAD, total_calories_kcal=1000.0)
    assert check_macro_consistency(bad)["within_tolerance"] is False


def test_macro_consistency_zero_calories() -> None:
    bad = dict(VALID_PAYLOAD, total_calories_kcal=0.0)
    result = check_macro_consistency(bad)
    assert result["applicable"] is False


# --------------------------------------------------------------------------- #
# 闭集映射
# --------------------------------------------------------------------------- #
def test_closed_set_exact_and_fuzzy() -> None:
    result = closed_set_map(["bacon", "browm rice", "unicorn meat"], CLASSES, threshold=0.85)
    names = [target for _, target, _ in result["mapped"]]
    assert "bacon" in names
    assert "brown rice" in names  # 拼写错误通过编辑距离纠正
    assert result["unmatched"] == ["unicorn meat"]
    assert 0.0 < result["hit_rate"] < 1.0


def test_closed_set_map_all_unmatched() -> None:
    result = closed_set_map(["zzz", "qqq"], CLASSES)
    assert result["mapped"] == []
    assert result["hit_rate"] == 0.0


# --------------------------------------------------------------------------- #
# 后处理器（模型 II 的真实出口）
# --------------------------------------------------------------------------- #
@pytest.fixture()
def processor() -> JsonPostProcessor:
    return JsonPostProcessor(CLASSES, match_threshold=0.85, macro_tolerance=0.30)


def test_postprocessor_happy_path(processor: JsonPostProcessor) -> None:
    result = processor.process(json.dumps(VALID_PAYLOAD))
    assert result["payload"] is not None
    assert result["diagnostics"]["structure_valid"] is True
    assert result["diagnostics"]["num_clipped"] == 0
    assert result["diagnostics"]["closed_set_hit_rate"] == 1.0


def test_postprocessor_corrects_name_and_sorts(processor: JsonPostProcessor) -> None:
    payload = json.loads(json.dumps(VALID_PAYLOAD))
    payload["items"] = [
        {"name": "eggg", "weight_g": 50.0},
        {"name": "Bacon", "weight_g": 25.0},
    ]
    result = processor.process(json.dumps(payload))
    names = [item["name"] for item in result["payload"]["items"]]
    assert names == ["bacon", "egg"]
    assert result["diagnostics"]["unmatched_names"] == []


def test_postprocessor_drops_hallucinated_item(processor: JsonPostProcessor) -> None:
    payload = json.loads(json.dumps(VALID_PAYLOAD))
    payload["items"].append({"name": "moon cheese", "weight_g": 10.0})
    result = processor.process(json.dumps(payload))
    names = [item["name"] for item in result["payload"]["items"]]
    assert "moon cheese" not in names
    assert "moon cheese" in result["diagnostics"]["unmatched_names"]


def test_postprocessor_records_parse_failure(processor: JsonPostProcessor) -> None:
    result = processor.process("I cannot answer that.")
    assert result["payload"] is None
    assert result["diagnostics"]["stage"] == "failed"


def test_postprocessor_clips_out_of_range(processor: JsonPostProcessor) -> None:
    payload = json.loads(json.dumps(VALID_PAYLOAD))
    payload["total_weight_g"] = 99999.0
    result = processor.process(json.dumps(payload))
    assert result["payload"]["total_weight_g"] == 3200.0
    assert result["diagnostics"]["num_clipped"] >= 1


def test_postprocessor_reports_sum_vs_total(processor: JsonPostProcessor) -> None:
    payload = json.loads(json.dumps(VALID_PAYLOAD))
    payload["items"] = [{"name": "bacon", "weight_g": 25.0}]
    payload["total_weight_g"] = 75.0
    result = processor.process(json.dumps(payload))
    # 25 vs 75 → 66.7% 偏差，只记录不报错
    assert result["diagnostics"]["sum_vs_total_relative_error"] == pytest.approx(0.6667, rel=1e-3)


# --------------------------------------------------------------------------- #
# 端到端评测
# --------------------------------------------------------------------------- #
def test_evaluate_json_outputs_rates() -> None:
    references = {
        "a": {"items": [{"name": "bacon", "weight_g": 25.0}], **{k: v for k, v in VALID_PAYLOAD.items() if k != "items"}},
        "b": {"items": [{"name": "egg", "weight_g": 50.0}], **{k: v for k, v in VALID_PAYLOAD.items() if k != "items"}},
    }
    predictions = {
        "a": json.dumps(VALID_PAYLOAD),
        "b": "sorry, no json here",
    }
    metrics = evaluate_json_outputs(predictions, references, CLASSES)
    assert metrics["num_samples"] == 2
    assert metrics["parse_rate"] == 0.5
    assert metrics["json_legal_rate"] <= 0.5
    assert metrics["ingredient_f1"]["micro_f1"] is not None
    assert metrics["item_counts"]["num_samples"] == 2


def test_evaluate_json_outputs_requires_overlap() -> None:
    with pytest.raises(ValueError):
        evaluate_json_outputs({"x": "{}"}, {"y": {}}, CLASSES)
