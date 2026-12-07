"""Nutrition5k 学生版数据集：多任务标签构造（部分观测监督）。

对应开题报告 2.3 / 5.5。这个文件是整个工程最容易出错的地方，因此把三条原则写进代码：

1. **字段名全部来自配置**（``configs/data/nutrition5k.yaml`` 的 ``fields`` 段），
   代码里不出现硬编码的 JSON 键名。本地实测字段已确认，但换数据版本时不改代码。
2. **未出现在 items 中的食材不一定是负样本**。由 ``metadata.visible_item_mass_coverage``
   决定该样本“未出现的类”是可靠负样本（0）、软负样本（0）、还是未知（-1）。
3. **总重量与 Σ食材重量分别处理**，互不替代；逐食材重量只在“存在”的类上计算损失。

标签向量的取值约定：``1`` 正类，``0`` 观测到未出现（可信负样本），``-1`` 未知（不进损失）。
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor
from torch.utils.data import Dataset

from ..utils.config import Config, get_by_path, resolve_path
from .label_mapping import LabelMapping, aggregate_duplicate_items, normalize_name
from .transforms import build_transforms, resolve_image_size

__all__ = [
    "NUTRITION_TARGET_KEYS",
    "TARGET_FIELD_KEYS",
    "Nutrition5kDataset",
    "NutritionSample",
    "collate_nutrition",
    "compute_negative_weight",
    "read_jsonl",
    "target_statistics",
]

LOGGER = logging.getLogger("foodlens.data.nutrition5k")

#: 回归分支（分支③）的 5 个输出，顺序固定，模型与评测都按这个顺序解释
NUTRITION_TARGET_KEYS: Tuple[str, ...] = (
    "total_weight_g",
    "total_calories_kcal",
    "protein_g",
    "fat_g",
    "carbohydrate_g",
)

UNKNOWN_LABEL = -1

#: 回归目标名 → 配置里 ``fields`` 的键名。
#: 两者故意分开：``NUTRITION_TARGET_KEYS`` 是**输出语义**（模型第几维是什么），
#: ``fields`` 的键是**数据字段**（JSON 里叫什么）。混用会让回归掩码静默全 0。
TARGET_FIELD_KEYS: Dict[str, str] = {
    "total_weight_g": "total_weight",
    "total_calories_kcal": "calories",
    "protein_g": "protein",
    "fat_g": "fat",
    "carbohydrate_g": "carbohydrate",
}


def read_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """逐行读取 JSONL，跳过空行；解析失败时报出具体行号。"""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(
            f"标注文件不存在: {source}\n"
            "提示：本地数据未就位时先看 docs/data_pending_questions.md，不要手工伪造标注。"
        )
    records: List[Dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source} 第 {lineno} 行不是合法 JSON: {exc}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"{source} 第 {lineno} 行顶层不是对象")
            records.append(payload)
    return records


def compute_negative_weight(
    coverage: Optional[float],
    full_threshold: float = 0.99,
    partial_lower: float = 0.5,
    partial_upper: float = 0.99,
    missing_value: float = 0.0,
) -> float:
    """把 ``visible_item_mass_coverage`` 映射为“负样本可信度” ``rho``（开题报告 5.5.2）。

    .. math::

        \\rho = \\begin{cases}
            1, & \\mathrm{cov} \\ge 0.99 \\\\
            \\mathrm{clip}\\!\\left(\\frac{\\mathrm{cov}-0.5}{0.49}, 0, 1\\right),
                & 0.5 \\le \\mathrm{cov} < 0.99 \\\\
            0, & \\mathrm{cov} < 0.5
        \\end{cases}

    ``coverage`` 为 None（字段缺失）时返回 ``missing_value``：默认 0，即“不给负样本”，
    这是保守选择——宁可少监督，也不要把漏标当不存在。
    """
    if coverage is None:
        return float(missing_value)
    value = float(coverage)
    if not math.isfinite(value):
        return float(missing_value)
    # coverage > 1 的 6 条样本是逐项称重取整误差（最大 1.0199），按 1 处理
    value = min(max(value, 0.0), 1.0)
    if value >= full_threshold:
        return 1.0
    if value >= partial_lower:
        span = max(partial_upper - partial_lower, 1e-6)
        return float(min(max((value - partial_lower) / span, 0.0), 1.0))
    return 0.0


def target_statistics(
    records: Sequence[Mapping[str, Any]],
    fields: Mapping[str, str],
) -> Dict[str, Dict[str, float]]:
    """统计 5 个回归目标在给定记录集合上的均值/中位数/极值。

    用途是表 3-1 的**朴素基线**：报告 3.2 / 5.8 要求所有回归指标与"均值预测"并列展示，
    否则读者无法判断模型是否真的学到了东西。放在数据集模块里而不是各脚本里，
    是为了保证"训练集统计量"只有一种算法（此前 `prepare_data.py` 与
    `train_nutrition.py` 各写了一份，容易算出不同的数）。
    """
    stats: Dict[str, Dict[str, float]] = {}
    for target_key in NUTRITION_TARGET_KEYS:
        path = fields.get(TARGET_FIELD_KEYS[target_key])
        if not path:
            continue
        values = [
            float(value)
            for value in (get_by_path(record, path, default=None) for record in records)
            if isinstance(value, (int, float))
        ]
        if not values:
            continue
        values.sort()
        count = len(values)
        median = (
            values[count // 2]
            if count % 2 == 1
            else 0.5 * (values[count // 2 - 1] + values[count // 2])
        )
        stats[target_key] = {
            "count": count,
            "mean": round(sum(values) / count, 4),
            "median": round(float(median), 4),
            "min": round(values[0], 4),
            "max": round(values[-1], 4),
        }
    return stats


@dataclass
class NutritionSample:
    """单条样本的中间表示（不参与批处理，便于审计与单测断言）。"""

    dish_id: str
    image_path: Path
    item_names: List[str]
    item_weights: List[float]
    regression: List[Optional[float]]
    coverage: Optional[float]
    neg_weight: float
    raw_items: List[Dict[str, Any]] = field(default_factory=list)


class Nutrition5kDataset(Dataset):
    """读取 ``annotations/*.jsonl`` 并产出三分支训练目标。

    Parameters
    ----------
    records:
        已解析的标注记录列表。
    image_root:
        图像根目录；记录里的 ``image`` 字段是相对该目录的路径。
    mapping:
        固定的 158 类映射；训练集构建一次后落盘，验证/测试复用同一份。
    fields:
        字段路径映射（点号路径），见 ``configs/data/nutrition5k.yaml``。
    transform:
        图像变换；None 表示只做 ToTensor + Normalize 的验证版。
    log_targets:
        5 个回归目标是否取 log1p；默认总重与热量取、三大营养素不取（开题报告 5.5.4）。
    strict_fields:
        True 时缺字段直接报错；False 时缺字段记为缺失并降级（默认 True，防止静默错位）。
    """

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        image_root: Union[str, Path],
        mapping: LabelMapping,
        fields: Mapping[str, str],
        transform: Optional[Callable[[Any], Tensor]] = None,
        log_targets: Sequence[bool] = (True, True, False, False, False),
        strict_fields: bool = True,
        check_image_exists: bool = True,
        full_threshold: float = 0.99,
        partial_lower: float = 0.5,
        partial_upper: float = 0.99,
    ) -> None:
        if len(log_targets) != len(NUTRITION_TARGET_KEYS):
            raise ValueError(
                f"log_targets 长度应为 {len(NUTRITION_TARGET_KEYS)}，收到 {len(log_targets)}"
            )
        self.records = list(records)
        self.image_root = Path(image_root)
        self.mapping = mapping
        self.fields = dict(fields)
        self.transform = transform if transform is not None else build_transforms(None, train=False)
        self.log_targets = [bool(flag) for flag in log_targets]
        self.strict_fields = strict_fields
        self.check_image_exists = check_image_exists
        self.num_classes = mapping.num_classes
        # coverage 分段阈值（开题报告 5.5.2 的三段式），由配置驱动，便于 E8 换阈值
        self.full_threshold = float(full_threshold)
        self.partial_lower = float(partial_lower)
        self.partial_upper = float(partial_upper)

        for required in ("image", "items", "item_name", "item_weight"):
            if required not in self.fields:
                raise KeyError(f"fields 缺少必需项 {required!r}（见 configs/data/nutrition5k.yaml）")

        if self.check_image_exists and self.records:
            self._validate_images()

    # -- 构造 ------------------------------------------------------------- #
    @classmethod
    def from_config(
        cls,
        config: Config,
        split: str,
        mapping: Optional[LabelMapping] = None,
        transform: Optional[Callable[[Any], Tensor]] = None,
        limit: Optional[int] = None,
    ) -> "Nutrition5kDataset":
        """从配置构建某个划分的数据集。

        图像根目录与标注目录分别由 ``data.image_root`` 与 ``data.annotations_dir`` 指定，
        缺省用环境变量展开后的相对路径（矩池云上把 ``FOODLENS_DATA_ROOT`` 指到 ``/mnt``）。
        """
        annotations_dir = config.resolve("data.annotations_dir")
        annotation_file = Path(str(config.get_path(f"data.splits.{split}", f"{split}.jsonl")))
        records = read_jsonl(annotations_dir / annotation_file)
        if limit is not None:
            records = records[: int(limit)]

        image_root = config.resolve(f"data.image_root.{split}", config.resolve("data.image_root"))
        if mapping is None:
            map_file = config.get_path("data.label_map", None)
            if map_file:
                mapping = LabelMapping.load(resolve_path(map_file, config.root))
            else:
                mapping = LabelMapping.from_records(
                    records,
                    items_path=config.get_path("data.fields.items", "target.items"),
                    name_key=config.get_path("data.fields.item_name", "name"),
                )
        fields = dict(config.get_path("data.fields", {}))
        log_targets = config.get_path("data.log_targets", [True, True, False, False, False])
        neg_cfg = config.get_path("data.negative_weight", {})
        aug_cfg = config.get_path("data.transforms", {})
        image_size = resolve_image_size(aug_cfg, default=int(config.get_path("data.image_size", 224)))
        if transform is None:
            transform = build_transforms(
                dict(aug_cfg, image_size=image_size), train=(split == "train"), image_size=image_size
            )
        return cls(
            records=records,
            image_root=image_root,
            mapping=mapping,
            fields=fields,
            transform=transform,
            log_targets=log_targets,
            strict_fields=bool(config.get_path("data.strict_fields", True)),
            check_image_exists=bool(config.get_path("data.check_image_exists", True)),
            full_threshold=float(neg_cfg.get("full_threshold", 0.99)),
            partial_lower=float(neg_cfg.get("partial_lower", 0.5)),
            partial_upper=float(neg_cfg.get("partial_upper", 0.99)),
        )

    # -- 内部工具 --------------------------------------------------------- #
    def _field(self, record: Mapping[str, Any], key: str, default: Any = None) -> Any:
        """按字段映射取原始值；strict 模式下缺失即报错。"""
        path = self.fields.get(key)
        if path is None:
            return default
        value = get_by_path(record, path, default=None)
        if value is None and self.strict_fields and key in {"items", "image"}:
            raise KeyError(f"记录缺少字段 {key!r}（路径 {path!r}）")
        return default if value is None else value

    def _validate_images(self) -> None:
        """抽样校验图像路径能否解析，避免训练时才发现路径错位。"""
        missing: List[str] = []
        for record in self.records[: min(len(self.records), 32)]:
            relative = str(self._field(record, "image"))
            if not (self.image_root / relative).is_file():
                missing.append(relative)
        if missing:
            raise FileNotFoundError(
                f"{len(missing)}/{min(len(self.records), 32)} 条抽样样本的图像不存在，"
                f"image_root={self.image_root}，示例={missing[:3]}"
            )

    def _load_image(self, path: Path) -> Tensor:
        from PIL import Image

        with Image.open(path) as image:
            image = image.convert("RGB")
            return self.transform(image)

    def parse_sample(self, record: Mapping[str, Any]) -> NutritionSample:
        """把一条记录解析为中间表示（不读图像，便于单测与审计复用）。"""
        relative_image = str(self._field(record, "image"))
        raw_items = list(self._field(record, "items") or [])
        name_key = self.fields.get("item_name", "name")
        weight_key = self.fields.get("item_weight", "weight_g")

        # 同名食材聚合（实测 0 条触发，规则仍实现并记录）
        aggregated = aggregate_duplicate_items(
            [item for item in raw_items if isinstance(item, Mapping)],
            name_key=name_key,
            weight_key=weight_key,
            logger=LOGGER,
        )
        names: List[str] = []
        weights: List[float] = []
        for item in aggregated:
            name = normalize_name(str(item.get(name_key, "")))
            if not name:
                continue
            if name not in self.mapping:
                # 不静默丢弃：换映射表导致的未知类必须暴露出来
                LOGGER.warning("记录 %s 含映射表外食材 %r，已跳过", record.get("dish_id"), name)
                continue
            weight = item.get(weight_key)
            names.append(name)
            weights.append(float(weight) if weight is not None else float("nan"))

        regression: List[Optional[float]] = []
        for key in NUTRITION_TARGET_KEYS:
            value = self._field(record, TARGET_FIELD_KEYS[key], None)
            regression.append(None if value is None else float(value))

        coverage_value = self._field(record, "coverage", None)
        coverage = None if coverage_value is None else float(coverage_value)
        neg_weight = compute_negative_weight(
            coverage,
            full_threshold=self.full_threshold,
            partial_lower=self.partial_lower,
            partial_upper=self.partial_upper,
            missing_value=0.0,
        )
        return NutritionSample(
            dish_id=str(record.get(self.fields.get("dish_id", "dish_id"), "")),
            image_path=self.image_root / relative_image,
            item_names=names,
            item_weights=weights,
            regression=regression,
            coverage=coverage,
            neg_weight=neg_weight,
            raw_items=raw_items,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        sample = self.parse_sample(record)
        image = self._load_image(sample.image_path)

        num_classes = self.num_classes
        labels = torch.full((num_classes,), float(UNKNOWN_LABEL), dtype=torch.float32)
        weight_target = torch.zeros(num_classes, dtype=torch.float32)
        weight_mask = torch.zeros(num_classes, dtype=torch.float32)

        # 负样本可信度：coverage 完整时全部为 0（可信负样本），部分时 0 且带 rho 权重，
        # 严重不全时保持 -1（未知，不进损失）。
        if sample.neg_weight > 0.0:
            labels.fill_(0.0)

        for name, weight in zip(sample.item_names, sample.item_weights):
            class_index = self.mapping.index_of(name)
            if class_index < 0:
                continue
            labels[class_index] = 1.0
            if not math.isnan(weight):
                weight_target[class_index] = math.log1p(max(weight, 0.0))
                weight_mask[class_index] = 1.0

        regression = torch.zeros(len(NUTRITION_TARGET_KEYS), dtype=torch.float32)
        regression_mask = torch.zeros(len(NUTRITION_TARGET_KEYS), dtype=torch.float32)
        for position, value in enumerate(sample.regression):
            if value is None:
                continue
            transformed = math.log1p(max(value, 0.0)) if self.log_targets[position] else value
            regression[position] = float(transformed)
            regression_mask[position] = 1.0

        return {
            "image": image,
            "labels": labels,
            "neg_weight": torch.tensor(sample.neg_weight, dtype=torch.float32),
            "weight_target": weight_target,
            "weight_mask": weight_mask,
            "regression": regression,
            "regression_mask": regression_mask,
            "coverage": torch.tensor(
                float(sample.coverage) if sample.coverage is not None else float("nan"),
                dtype=torch.float32,
            ),
            "dish_id": sample.dish_id,
            "item_names": sample.item_names,
        }


def collate_nutrition(batch: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """把样本列表拼成 batch；字符串字段（dish_id / item_names）保留为 list。"""
    if not batch:
        raise ValueError("collate 收到空 batch")
    collated: Dict[str, Any] = {}
    tensor_keys = [
        "image",
        "labels",
        "neg_weight",
        "weight_target",
        "weight_mask",
        "regression",
        "regression_mask",
        "coverage",
    ]
    for key in tensor_keys:
        collated[key] = torch.stack([sample[key] for sample in batch], dim=0)
    collated["dish_id"] = [sample["dish_id"] for sample in batch]
    collated["item_names"] = [sample["item_names"] for sample in batch]
    return collated
