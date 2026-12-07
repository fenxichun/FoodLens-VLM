"""数据集测试：用**明确标注的合成数据**验证标签构造逻辑。

这些图像与标注都是测试数据（纯色小图 + 手写 JSON），不是真实数据集，
只用于验证:

* coverage → 负样本可信度 rho 的三段式；
* ``-1``（未知）与 ``0``（观测到未出现）必须区分；
* 逐食材重量只在存在类上有掩码；
* 一词多句的 collate 补齐。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from src.data.food500_dataset import (
    CaptionVocab,
    Food500CaptionDataset,
    collate_captions,
    simple_tokenize,
)
from src.data.label_mapping import LabelMapping
from src.data.nutrition5k_dataset import (
    Nutrition5kDataset,
    collate_nutrition,
    compute_negative_weight,
)
from src.data.transforms import build_transforms

FIELDS = {
    "dish_id": "dish_id",
    "image": "image",
    "items": "target.items",
    "item_name": "name",
    "item_weight": "weight_g",
    "total_weight": "target.total_weight_g",
    "calories": "target.total_calories_kcal",
    "protein": "target.protein_g",
    "fat": "target.fat_g",
    "carbohydrate": "target.carbohydrate_g",
    "coverage": "metadata.visible_item_mass_coverage",
}

MAPPING = LabelMapping.build(["bacon", "egg", "rice"])


def _make_image(path: Path, color: tuple) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path)


def _record(dish_id: str, coverage: float, items: list) -> dict:
    total = sum(item["weight_g"] for item in items) / max(coverage, 1e-6)
    return {
        "schema_version": "test-v1",
        "dish_id": dish_id,
        "image": f"train/{dish_id}.png",
        "split": "train",
        "target": {
            "items": items,
            "total_weight_g": total,
            "total_calories_kcal": 200.0,
            "protein_g": 10.0,
            "fat_g": 8.0,
            "carbohydrate_g": 20.0,
        },
        "metadata": {"visible_item_mass_coverage": coverage},
    }


@pytest.fixture()
def nutrition_records(tmp_path: Path) -> list:
    """三条覆盖层各一的合成样本（测试数据，非真实标注）。"""
    for name in ("full", "partial", "severe"):
        _make_image(tmp_path / "train" / f"{name}.png", (200, 100, 50))
    return [
        _record("full", 1.0, [{"name": "Bacon", "weight_g": 23.0}]),
        _record("partial", 0.7, [{"name": "egg", "weight_g": 50.0}]),
        _record("severe", 0.2, [{"name": "rice", "weight_g": 120.0}]),
    ]


def test_compute_negative_weight_segments() -> None:
    assert compute_negative_weight(1.0) == 1.0
    assert compute_negative_weight(1.0199) == 1.0  # coverage>1 的 6 条按 1 处理
    assert compute_negative_weight(0.99) == 1.0
    assert compute_negative_weight(0.7) == pytest.approx(0.2 / 0.49, rel=1e-5)
    assert compute_negative_weight(0.5) == 0.0
    assert compute_negative_weight(0.1) == 0.0
    assert compute_negative_weight(None) == 0.0
    assert compute_negative_weight(float("nan")) == 0.0


def test_dataset_label_semantics(nutrition_records, tmp_path: Path) -> None:
    dataset = Nutrition5kDataset(
        records=nutrition_records,
        image_root=tmp_path,
        mapping=MAPPING,
        fields=FIELDS,
        transform=build_transforms({"image_size": 32}, train=False),
    )
    assert len(dataset) == 3

    full = dataset[0]
    assert full["image"].shape == (3, 32, 32)
    assert full["labels"][MAPPING.index_of("bacon")] == 1.0
    # coverage=1 → 未出现的类是可信负样本 0
    assert full["labels"][MAPPING.index_of("egg")] == 0.0
    assert float(full["neg_weight"]) == 1.0
    assert full["weight_mask"][MAPPING.index_of("bacon")] == 1.0
    assert full["weight_mask"].sum() == 1.0
    assert full["weight_target"][MAPPING.index_of("bacon")] == pytest.approx(
        torch.log1p(torch.tensor(23.0)).item(), rel=1e-5
    )

    partial = dataset[1]
    assert partial["labels"][MAPPING.index_of("egg")] == 1.0
    assert partial["labels"][MAPPING.index_of("bacon")] == 0.0
    assert 0.0 < float(partial["neg_weight"]) < 1.0

    severe = dataset[2]
    # coverage<0.5 → 未出现的类必须记为未知 -1，而不是 0
    assert severe["labels"][MAPPING.index_of("bacon")] == -1.0
    assert severe["labels"][MAPPING.index_of("egg")] == -1.0
    assert severe["labels"][MAPPING.index_of("rice")] == 1.0
    assert float(severe["neg_weight"]) == 0.0


def test_dataset_regression_targets(nutrition_records, tmp_path: Path) -> None:
    dataset = Nutrition5kDataset(
        records=nutrition_records,
        image_root=tmp_path,
        mapping=MAPPING,
        fields=FIELDS,
        transform=build_transforms({"image_size": 32}, train=False),
        log_targets=(True, True, False, False, False),
    )
    sample = dataset[0]
    assert sample["regression"].shape == (5,)
    assert sample["regression_mask"].tolist() == [1.0] * 5
    # 总重取 log1p，蛋白保持原空间
    assert sample["regression"][0] == pytest.approx(torch.log1p(torch.tensor(23.0)).item(), rel=1e-5)
    assert sample["regression"][2] == pytest.approx(10.0)


def test_dataset_missing_regression_value_masked(tmp_path: Path) -> None:
    _make_image(tmp_path / "train" / "x.png", (10, 10, 10))
    record = _record("x", 1.0, [{"name": "egg", "weight_g": 10.0}])
    record["target"]["protein_g"] = None
    dataset = Nutrition5kDataset(
        records=[record],
        image_root=tmp_path,
        mapping=MAPPING,
        fields=FIELDS,
        transform=build_transforms({"image_size": 32}, train=False),
    )
    sample = dataset[0]
    assert sample["regression_mask"][2] == 0.0


def test_dataset_unknown_class_is_skipped_with_warning(nutrition_records, tmp_path: Path, caplog) -> None:
    records = [_record("full", 1.0, [{"name": "dragonfruit", "weight_g": 10.0}])]
    _make_image(tmp_path / "train" / "full.png", (1, 2, 3))
    dataset = Nutrition5kDataset(
        records=records,
        image_root=tmp_path,
        mapping=MAPPING,
        fields=FIELDS,
        transform=build_transforms({"image_size": 32}, train=False),
    )
    sample = dataset[0]
    assert sample["weight_mask"].sum() == 0.0
    assert "映射表外食材" in caplog.text


def test_collate_nutrition(nutrition_records, tmp_path: Path) -> None:
    dataset = Nutrition5kDataset(
        records=nutrition_records,
        image_root=tmp_path,
        mapping=MAPPING,
        fields=FIELDS,
        transform=build_transforms({"image_size": 32}, train=False),
    )
    batch = collate_nutrition([dataset[0], dataset[1]])
    assert batch["image"].shape == (2, 3, 32, 32)
    assert batch["labels"].shape == (2, 3)
    assert batch["dish_id"] == ["full", "partial"]


def test_missing_image_raises(tmp_path: Path) -> None:
    records = [_record("ghost", 1.0, [{"name": "egg", "weight_g": 5.0}])]
    with pytest.raises(FileNotFoundError, match="图像不存在"):
        Nutrition5kDataset(
            records=records,
            image_root=tmp_path,
            mapping=MAPPING,
            fields=FIELDS,
            transform=build_transforms({"image_size": 32}, train=False),
        )


# --------------------------------------------------------------------------- #
# 任务一：图文对
# --------------------------------------------------------------------------- #
def test_simple_tokenize() -> None:
    assert simple_tokenize("A bowl of rice, don't forget!") == ["a", "bowl", "of", "rice", "don't", "forget"]


def test_vocab_special_tokens_and_roundtrip() -> None:
    vocab = CaptionVocab.build(["a bowl of rice", "a plate of rice"], min_freq=1)
    assert vocab.tokens[:4] == ["<pad>", "<start>", "<end>", "<unk>"]
    ids = vocab.encode("a bowl of rice")
    assert ids[0] == vocab.start_index and ids[-1] == vocab.end_index
    assert vocab.decode(ids) == "a bowl of rice"
    assert vocab.pad_index == 0


def test_vocab_min_freq_maps_rare_to_unk() -> None:
    vocab = CaptionVocab.build(["common word", "common thing"], min_freq=2)
    assert "common" in vocab
    assert "word" not in vocab
    # encode 结果形如 [<start>, common, <unk>, <end>]
    assert vocab.encode("common word")[2] == vocab.unk_index


def test_vocab_save_load(tmp_path: Path) -> None:
    vocab = CaptionVocab.build(["a bowl of rice"], min_freq=1)
    path = vocab.save(tmp_path / "vocab.json")
    reloaded = CaptionVocab.load(path)
    assert reloaded.tokens == vocab.tokens


def test_food500_dataset_and_collate(tmp_path: Path) -> None:
    """合成图文对（测试数据）：验证字段映射、补齐与参考句保留。"""
    _make_image(tmp_path / "images" / "a.png", (5, 5, 5))
    _make_image(tmp_path / "images" / "b.png", (6, 6, 6))
    records = [
        {"file_name": "a.png", "text": "a plate of bacon and eggs"},
        {"file_name": "b.png", "text": "a bowl of rice"},
    ]
    vocab = CaptionVocab.build([record["text"] for record in records], min_freq=1)
    dataset = Food500CaptionDataset(
        records=records,
        image_root=tmp_path / "images",
        vocab=vocab,
        fields={"image": "file_name", "caption": "text"},
        transform=build_transforms({"image_size": 32}, train=False),
        max_length=20,
    )
    sample = dataset[0]
    assert sample["image"].shape == (3, 32, 32)
    assert sample["references"] == ["a plate of bacon and eggs"]

    batch = collate_captions([dataset[0], dataset[1]], pad_index=vocab.pad_index)
    assert batch["caption_ids"].shape[0] == 2
    assert batch["caption_ids"].shape[1] == int(batch["caption_len"].max())
    assert batch["caption_text"][1] == "a bowl of rice"


def test_food500_missing_field_lists_actual_keys(tmp_path: Path) -> None:
    _make_image(tmp_path / "images" / "a.png", (5, 5, 5))
    vocab = CaptionVocab.build(["a bowl of rice"], min_freq=1)
    dataset = Food500CaptionDataset(
        records=[{"file_name": "a.png", "text": "a bowl of rice"}],
        image_root=tmp_path / "images",
        vocab=vocab,
        fields={"image": "file_name", "caption": "wrong_key"},
        transform=build_transforms({"image_size": 32}, train=False),
    )
    with pytest.raises(KeyError, match="wrong_key"):
        _ = dataset[0]
