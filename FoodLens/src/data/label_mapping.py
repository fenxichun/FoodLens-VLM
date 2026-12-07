"""食材类别名 ↔ 模型输出维度的统一映射。

对应开题报告 5.5.1「训练前的标签规范化」与 5.5.3「158 类固定输出维度」：

1. 字符级归一：去首尾空白、压缩连续空格、统一小写；
2. **不做**自动单复数还原（实测 158 个类名中不存在单复数并存的类别对，
   自动 singularize 会把 ``mixed greens`` 之类误伤，收益为零风险非零）；
3. 保留括号后缀（``spinach (raw)`` 与 ``spinach (cooked)`` 是两个类别）；
4. 同义词表初始为空，仅作为后续扩展接口。

类别顺序按名称排序（``sorted``）固定下来，保证“第 37 维是哪个名字”在任何机器上一致；
映射一旦训练就必须落盘复用，不要在推理时重新构建。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from ..utils.config import get_by_path

__all__ = [
    "LabelMapping",
    "aggregate_duplicate_items",
    "normalize_name",
]

LOGGER = logging.getLogger("foodlens.data.label_mapping")


def normalize_name(name: str) -> str:
    """字符级归一：去首尾空白、连续空白压成一个、统一小写。

    ``"  Spinach  (Raw) "`` → ``"spinach (raw)"``
    """
    if not isinstance(name, str):
        raise TypeError(f"食材名必须是 str，收到 {type(name).__name__}")
    return " ".join(name.strip().split()).lower()


def aggregate_duplicate_items(
    items: Sequence[Mapping[str, Any]],
    name_key: str = "name",
    weight_key: str = "weight_g",
    logger: Optional[logging.Logger] = None,
) -> List[Dict[str, Any]]:
    """同一张图里同名食材的重量求和合并。

    开题报告实测：原始同名项 0 条、规范化后重复 0 条，该分支不会被触发；
    但代码仍实现并记录日志，保证换数据或换映射表时行为确定。
    重量为 None 的项不参与求和，合并后若全部为 None 则重量记为 None。
    """
    log = logger or LOGGER
    merged: "Dict[str, Dict[str, Any]]" = {}
    order: List[str] = []
    for item in items:
        raw_name = item.get(name_key)
        if raw_name is None:
            continue
        key = normalize_name(str(raw_name))
        weight = item.get(weight_key)
        if key not in merged:
            merged[key] = {name_key: key, weight_key: weight}
            order.append(key)
            continue
        previous = merged[key][weight_key]
        if weight is None:
            continue
        merged[key][weight_key] = float(weight) if previous is None else float(previous) + float(weight)
        log.warning(
            "检测到同一图像内重复食材 %r，已按规则聚合重量（该情形在本地标注中出现 0 次，"
            "出现说明数据或映射表发生变化，需要复核）",
            key,
        )
    return [merged[key] for key in order]


class LabelMapping:
    """固定顺序的类别表，负责名称与索引的双向转换。

    Examples
    --------
    >>> mapping = LabelMapping.build(["Bacon", "egg", "egg "])
    >>> mapping.num_classes
    2
    >>> mapping.encode_one("EGG")
    1
    """

    def __init__(
        self,
        names: Sequence[str],
        synonyms: Optional[Mapping[str, str]] = None,
    ) -> None:
        normalized = [normalize_name(name) for name in names]
        if len(set(normalized)) != len(normalized):
            duplicates = sorted({name for name in normalized if normalized.count(name) > 1})
            raise ValueError(f"类别名在归一化后出现重复: {duplicates}")
        self._names: List[str] = list(normalized)
        self._name_to_index: Dict[str, int] = {name: idx for idx, name in enumerate(self._names)}
        # 同义词表：别名 -> 规范名。默认空，合并会改变类数，必须显式调用并记录。
        self._synonyms: Dict[str, str] = {
            normalize_name(alias): normalize_name(target)
            for alias, target in (synonyms or {}).items()
        }
        for alias, target in self._synonyms.items():
            if target not in self._name_to_index:
                raise ValueError(f"同义词目标不存在于类别表: {alias!r} -> {target!r}")

    # -- 构造 ------------------------------------------------------------- #
    @classmethod
    def build(cls, names: Iterable[str], synonyms: Optional[Mapping[str, str]] = None) -> "LabelMapping":
        """从名称集合构建（自动去重、排序）。"""
        unique = sorted({normalize_name(name) for name in names})
        return cls(unique, synonyms=synonyms)

    @classmethod
    def from_records(
        cls,
        records: Iterable[Mapping[str, Any]],
        items_path: str = "target.items",
        name_key: str = "name",
    ) -> "LabelMapping":
        """从原始标注记录里收集食材名构建映射。

        ``items_path`` 用点号路径描述 items 列表所在位置，字段名由配置决定，
        这里不假设固定结构（见工程规范：字段映射留给数据审计阶段确认）。
        """
        collected: List[str] = []
        for record in records:
            items = get_by_path(record, items_path, default=[]) or []
            for item in items:
                if isinstance(item, Mapping) and item.get(name_key) is not None:
                    collected.append(str(item[name_key]))
        return cls.build(collected)

    # -- 属性 ------------------------------------------------------------- #
    @property
    def names(self) -> List[str]:
        """按索引顺序排列的类别名。"""
        return list(self._names)

    @property
    def num_classes(self) -> int:
        return len(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        return self.canonical(name) in self._name_to_index

    # -- 转换 ------------------------------------------------------------- #
    def canonical(self, name: str) -> str:
        """归一化并应用同义词表，返回规范名。"""
        key = normalize_name(name)
        return self._synonyms.get(key, key)

    def index_of(self, name: str, default: int = -1) -> int:
        """名称 → 索引；未知名称返回 ``default``（默认 -1）。"""
        return self._name_to_index.get(self.canonical(name), default)

    def name_of(self, index: int) -> str:
        """索引 → 名称（越界抛 IndexError）。"""
        if index < 0 or index >= len(self._names):
            raise IndexError(f"类别索引越界: {index}（共 {len(self._names)} 类）")
        return self._names[index]

    def encode(self, names: Iterable[str], strict: bool = False) -> List[int]:
        """名称序列 → 索引序列。``strict=True`` 时遇到未知名称抛错。"""
        indices: List[int] = []
        for name in names:
            index = self.index_of(name)
            if index < 0:
                if strict:
                    raise KeyError(f"类别表中不存在: {name!r}")
                continue
            indices.append(index)
        return indices

    def encode_one(self, name: str, strict: bool = False) -> int:
        """单个名称 → 索引。"""
        index = self.index_of(name)
        if index < 0 and strict:
            raise KeyError(f"类别表中不存在: {name!r}")
        return index

    def decode(self, indices: Iterable[int]) -> List[str]:
        """索引序列 → 名称序列。"""
        return [self.name_of(int(index)) for index in indices]

    def one_hot_matrix(self, names: Iterable[str]) -> List[float]:
        """名称集合 → 多热向量（1.0 表示出现）。"""
        vector = [0.0] * len(self._names)
        for index in self.encode(names):
            vector[index] = 1.0
        return vector

    # -- 统计 ------------------------------------------------------------- #
    def class_weights(self, counts: Sequence[float], power: float = 0.5) -> List[float]:
        """类别频率权重 ``w_c = f_c ** -power``，归一化到均值 1。

        对应开题报告 5.5.2 的 ``w_c = f_c^{-0.5}``；``counts`` 为 0 的类按最小非零频次处理，
        避免除零把权重推到无穷。
        """
        if len(counts) != len(self._names):
            raise ValueError(f"counts 长度 {len(counts)} 与类别数 {len(self._names)} 不一致")
        positive = [float(value) for value in counts if value and value > 0]
        fallback = min(positive) if positive else 1.0
        raw = [(float(value) if value and value > 0 else fallback) ** (-power) for value in counts]
        mean = sum(raw) / len(raw) if raw else 1.0
        return [value / mean for value in raw]

    def frequencies(
        self, records: Iterable[Mapping[str, Any]], items_path: str = "target.items", name_key: str = "name"
    ) -> List[int]:
        """统计每个类别在记录集合中的出现次数（按类别索引顺序）。"""
        counts = [0] * len(self._names)
        for record in records:
            for item in get_by_path(record, items_path, default=[]) or []:
                if isinstance(item, Mapping) and item.get(name_key) is not None:
                    index = self.index_of(str(item[name_key]))
                    if index >= 0:
                        counts[index] += 1
        return counts

    # -- 持久化 ----------------------------------------------------------- #
    def to_dict(self) -> Dict[str, Any]:
        """导出为可 JSON 序列化的字典。"""
        return {
            "version": 1,
            "num_classes": len(self._names),
            "classes": list(self._names),
            "synonyms": dict(self._synonyms),
        }

    def save(self, path: Path | str) -> Path:
        """保存映射表（训练与推理必须用同一份文件）。"""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)
        LOGGER.info("类别映射已保存: %s（%d 类）", target, len(self._names))
        return target

    @classmethod
    def load(cls, path: Path | str) -> "LabelMapping":
        """从 JSON 读回映射表。"""
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"类别映射文件不存在: {source}")
        with source.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls(payload["classes"], synonyms=payload.get("synonyms") or {})

    def __repr__(self) -> str:
        return f"LabelMapping(num_classes={len(self._names)})"
