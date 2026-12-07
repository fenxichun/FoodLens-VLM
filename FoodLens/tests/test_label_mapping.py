"""类别映射与同名聚合规则的测试（对应开题报告 5.5.1）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data.label_mapping import (
    LabelMapping,
    aggregate_duplicate_items,
    normalize_name,
)


def test_normalize_name_rules() -> None:
    assert normalize_name("  Spinach   (Raw) ") == "spinach (raw)"
    # 不做单复数还原
    assert normalize_name("Cucumbers") == "cucumbers"
    # 不做同义词合并
    assert normalize_name("Cherry Tomatoes") == "cherry tomatoes"


def test_normalize_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        normalize_name(123)  # type: ignore[arg-type]


def test_build_sorts_and_deduplicates() -> None:
    mapping = LabelMapping.build(["Bacon", "egg", "egg ", "EGG"])
    assert mapping.num_classes == 2
    assert mapping.names == ["bacon", "egg"]


def test_duplicate_names_rejected() -> None:
    with pytest.raises(ValueError, match="重复"):
        LabelMapping(["bacon", "Bacon"])


def test_encode_decode_roundtrip() -> None:
    mapping = LabelMapping.build(["bacon", "egg", "rice"])
    assert mapping.encode(["egg", "rice"]) == [1, 2]
    assert mapping.decode([0, 2]) == ["bacon", "rice"]
    assert mapping.encode_one("EGG") == 1
    assert mapping.encode_one("unknown-class") == -1
    assert mapping.encode(["unknown-class"]) == []
    with pytest.raises(KeyError):
        mapping.encode(["unknown-class"], strict=True)


def test_name_of_out_of_range() -> None:
    mapping = LabelMapping.build(["a", "b"])
    with pytest.raises(IndexError):
        mapping.name_of(5)


def test_one_hot_matrix() -> None:
    mapping = LabelMapping.build(["a", "b", "c"])
    assert mapping.one_hot_matrix(["c", "a"]) == [1.0, 0.0, 1.0]


def test_class_weights_inverse_sqrt_normalized() -> None:
    mapping = LabelMapping.build(["a", "b", "c"])
    weights = mapping.class_weights([4, 16, 0])
    mean = sum(weights) / len(weights)
    assert mean == pytest.approx(1.0)
    # 高频类权重更低
    assert weights[0] > weights[1]
    # 频次 0 的类按最小非零频次处理，不应出现 inf
    assert all(value < 10 for value in weights)


def test_class_weights_length_mismatch() -> None:
    mapping = LabelMapping.build(["a", "b"])
    with pytest.raises(ValueError):
        mapping.class_weights([1, 2, 3])


def test_frequencies_from_records() -> None:
    mapping = LabelMapping.build(["bacon", "egg", "rice"])
    records = [
        {"target": {"items": [{"name": "Bacon"}, {"name": "egg"}]}},
        {"target": {"items": [{"name": "bacon"}]}},
    ]
    assert mapping.frequencies(records) == [2, 1, 0]


def test_synonyms_must_point_to_existing_class() -> None:
    with pytest.raises(ValueError):
        LabelMapping(["bacon"], synonyms={"bacon strips": "not-in-table"})


def test_synonyms_map_alias() -> None:
    mapping = LabelMapping(["scrambled eggs"], synonyms={"eggs": "scrambled eggs"})
    assert mapping.index_of("eggs") == 0


def test_save_and_load(tmp_path: Path) -> None:
    mapping = LabelMapping.build(["bacon", "egg"])
    path = mapping.save(tmp_path / "label_map.json")
    reloaded = LabelMapping.load(path)
    assert reloaded.names == mapping.names
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["num_classes"] == 2
    assert payload["classes"] == ["bacon", "egg"]


def test_load_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        LabelMapping.load(tmp_path / "nope.json")


def test_aggregate_duplicate_items_sums_weight() -> None:
    items = [
        {"name": "Bacon", "weight_g": 10.0},
        {"name": "bacon ", "weight_g": 5.0},
        {"name": "egg", "weight_g": 50.0},
    ]
    merged = aggregate_duplicate_items(items)
    assert len(merged) == 2
    assert merged[0]["name"] == "bacon"
    assert merged[0]["weight_g"] == 15.0
    assert merged[1]["name"] == "egg"


def test_aggregate_duplicate_items_keeps_none_weight() -> None:
    items = [{"name": "egg", "weight_g": None}, {"name": "egg", "weight_g": 20.0}]
    merged = aggregate_duplicate_items(items)
    assert merged == [{"name": "egg", "weight_g": 20.0}]
