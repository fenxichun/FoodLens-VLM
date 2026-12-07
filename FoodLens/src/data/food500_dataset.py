"""Food-500 Cap 图文对数据集与词表。

**字段名不确定**是本模块的显式前提：官方 ``finetune_data.json`` / ``evaluation_data.json``
的具体键名需在数据审计阶段确认，因此这里不写死任何键名，全部通过
``configs/data/food500.yaml`` 的 ``fields`` 段配置；字段对不上时抛出的错误会列出
记录里实际存在的键，便于一次性定位（而不是静默产出空描述）。

词表（:class:`CaptionVocab`）是本文件内的轻量实现：word-level、含
``<pad> <start> <end> <unk>`` 四个特殊符号。它只服务于"从零训练"的结构 A/B1/B2，
不用于 Qwen2-VL（那个走 Hugging Face processor）。
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor
from torch.utils.data import Dataset

from ..utils.config import Config, get_by_path, resolve_path
from .transforms import build_transforms, resolve_image_size

__all__ = [
    "PAD_TOKEN",
    "SPECIAL_TOKENS",
    "START_TOKEN",
    "END_TOKEN",
    "UNK_TOKEN",
    "CaptionVocab",
    "Food500CaptionDataset",
    "collate_captions",
    "load_json_records",
]

LOGGER = logging.getLogger("foodlens.data.food500")

PAD_TOKEN = "<pad>"
START_TOKEN = "<start>"
END_TOKEN = "<end>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS: Tuple[str, ...] = (PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def simple_tokenize(text: str) -> List[str]:
    """小写化 + 正则分词，保留 ``don't`` 这类缩写。

    Food-500 Cap 的描述是英文短句（平均 18.57 词），不需要子词切分；
    统一用这个函数保证词表构建与推理时切分方式一致。
    """
    return _TOKEN_PATTERN.findall(text.lower())


def load_json_records(path: Path, list_key: Optional[str] = None) -> List[Dict[str, Any]]:
    """读取 JSON / JSONL 形式的标注文件，返回记录列表。

    支持三种常见落盘形态：

    * JSONL（每行一个对象）；
    * JSON 数组 ``[{...}, {...}]``；
    * JSON 对象包一层列表，如 ``{"data": [...]}``，用 ``list_key`` 指定。
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(
            f"标注文件不存在: {source}\n"
            "提示：Food-500 Cap 的图像需从 ISIA Food-500 单独获取，见 docs/data_pending_questions.md。"
        )
    with source.open("r", encoding="utf-8") as handle:
        text = handle.read().strip()
    if not text:
        return []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        records: List[Dict[str, Any]] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source} 第 {lineno} 行解析失败: {exc}") from exc
            records.append(item)
        return records

    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        if list_key and isinstance(payload.get(list_key), list):
            return [item for item in payload[list_key] if isinstance(item, dict)]
        # 未指定 list_key 时，尝试唯一一个列表型字段
        list_fields = [key for key, value in payload.items() if isinstance(value, list)]
        if len(list_fields) == 1:
            return [item for item in payload[list_fields[0]] if isinstance(item, dict)]
        raise ValueError(
            f"{source} 是对象而非数组，需在配置里指定 data.list_key；实际字段: {sorted(payload)}"
        )
    raise ValueError(f"{source} 顶层既不是数组也不是对象")


class CaptionVocab:
    """word-level 词表。

    ``<pad>`` 固定为 0（``nn.Embedding(padding_idx=0)`` 与 packed 序列都依赖这一点）。
    """

    def __init__(self, tokens: Sequence[str], counts: Optional[Sequence[int]] = None) -> None:
        self._tokens: List[str] = list(tokens)
        self._index: Dict[str, int] = {token: idx for idx, token in enumerate(self._tokens)}
        self._counts: List[int] = list(counts) if counts is not None else [0] * len(self._tokens)

    # -- 构造 ------------------------------------------------------------- #
    @classmethod
    def build(
        cls,
        captions: Iterable[str],
        min_freq: int = 2,
        max_size: Optional[int] = 10000,
    ) -> "CaptionVocab":
        """按词频构建词表，低于 ``min_freq`` 的词并入 ``<unk>``。"""
        counter: Counter = Counter()
        for caption in captions:
            counter.update(simple_tokenize(caption))
        ordered = [token for token, freq in counter.most_common() if freq >= max(1, min_freq)]
        if max_size is not None:
            ordered = ordered[: max(0, int(max_size) - len(SPECIAL_TOKENS))]
        tokens = list(SPECIAL_TOKENS) + ordered
        counts = [0] * len(SPECIAL_TOKENS) + [counter[token] for token in ordered]
        return cls(tokens, counts)

    # -- 属性 ------------------------------------------------------------- #
    @property
    def pad_index(self) -> int:
        return self._index[PAD_TOKEN]

    @property
    def start_index(self) -> int:
        return self._index[START_TOKEN]

    @property
    def end_index(self) -> int:
        return self._index[END_TOKEN]

    @property
    def unk_index(self) -> int:
        return self._index[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self._tokens)

    def __contains__(self, token: object) -> bool:
        return token in self._index

    @property
    def tokens(self) -> List[str]:
        return list(self._tokens)

    # -- 转换 ------------------------------------------------------------- #
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """文本 → 索引序列（默认加 ``<start> ... <end>``）。"""
        ids = [self._index.get(token, self.unk_index) for token in simple_tokenize(text)]
        if add_special_tokens:
            return [self.start_index] + ids + [self.end_index]
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """索引序列 → 文本；遇到 ``<end>`` 即截断。"""
        words: List[str] = []
        specials = set(SPECIAL_TOKENS)
        for index in ids:
            index = int(index)
            if index < 0 or index >= len(self._tokens):
                continue
            token = self._tokens[index]
            if token == END_TOKEN:
                break
            if skip_special_tokens and token in specials:
                continue
            words.append(token)
        return " ".join(words)

    # -- 持久化 ----------------------------------------------------------- #
    def to_dict(self) -> Dict[str, Any]:
        return {"version": 1, "tokens": self._tokens, "counts": self._counts}

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)
        LOGGER.info("词表已保存: %s（%d 词）", target, len(self._tokens))
        return target

    @classmethod
    def load(cls, path: Path | str) -> "CaptionVocab":
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"词表文件不存在: {source}")
        with source.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls(payload["tokens"], payload.get("counts"))


class Food500CaptionDataset(Dataset):
    """图文对数据集，支持一词多句（Food-500 Cap 只有 1 句参考）。

    Parameters
    ----------
    records:
        记录列表。
    image_root:
        图像根目录。
    vocab:
        词表；None 时抛错（训练必须显式传，避免每次随机重建导致索引漂移）。
    fields:
        ``{"image": "...", "caption": "..."}``；一对多时用 ``caption_list`` 指向列表字段。
    max_length:
        词元截断长度（含 ``<start>/<end>``）。
    """

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        image_root: Union[str, Path],
        vocab: CaptionVocab,
        fields: Mapping[str, str],
        transform: Optional[Callable[[Any], Tensor]] = None,
        max_length: int = 40,
        caption_separator: str = " ",
        check_image_exists: bool = True,
    ) -> None:
        self.records = list(records)
        self.image_root = Path(image_root)
        self.vocab = vocab
        self.fields = dict(fields)
        self.transform = transform if transform is not None else build_transforms(None, train=False)
        self.max_length = int(max_length)
        self.caption_separator = caption_separator
        if "image" not in self.fields:
            raise KeyError("fields 缺少 'image'；请在 configs/data/food500.yaml 中确认字段映射")
        if "caption" not in self.fields and "caption_list" not in self.fields:
            raise KeyError("fields 需至少提供 'caption' 或 'caption_list' 之一")
        if check_image_exists and self.records:
            self._validate_images()

    @classmethod
    def from_config(
        cls,
        config: Config,
        split: str,
        vocab: Optional[CaptionVocab] = None,
        transform: Optional[Callable[[Any], Tensor]] = None,
        limit: Optional[int] = None,
    ) -> "Food500CaptionDataset":
        annotation_file = config.get_path(f"data.splits.{split}")
        annotations_dir = config.resolve("data.annotations_dir", config.root)
        path = resolve_path(str(annotation_file), annotations_dir)
        # Food-500 Cap 官方只有 train/test 两段。若把 val 直接指向 test，
        # 早停就是在测试集上选模型（测试集泄漏），必须大声警告而不是默默接受。
        test_file = config.get_path("data.splits.test", None)
        if split == "val" and test_file and str(test_file) == str(annotation_file):
            LOGGER.warning(
                "val 与 test 指向同一个文件（%s）：早停将在测试集上进行，属于测试集泄漏。"
                "正式实验前必须从 train 里切出独立验证集，或改用官方提供的划分。",
                annotation_file,
            )
        list_key = config.get_path("data.list_key", None)
        records = load_json_records(path, list_key=list_key)
        if limit is not None:
            records = records[: int(limit)]

        if vocab is None:
            vocab_path = config.get_path("data.vocab_file", None)
            if vocab_path:
                vocab = CaptionVocab.load(resolve_path(vocab_path, config.root))
            else:
                raise ValueError(
                    "未提供词表：训练前先运行 scripts/prepare_data.py 生成 vocab，"
                    "或在配置中指定 data.vocab_file"
                )

        image_root = config.resolve(f"data.image_root.{split}", config.resolve("data.image_root"))
        aug_cfg = config.get_path("data.transforms", {})
        image_size = resolve_image_size(aug_cfg, default=int(config.get_path("data.image_size", 224)))
        if transform is None:
            transform = build_transforms(
                dict(aug_cfg, image_size=image_size), train=(split == "train"), image_size=image_size
            )
        return cls(
            records=records,
            image_root=image_root,
            vocab=vocab,
            fields=dict(config.get_path("data.fields", {})),
            transform=transform,
            max_length=int(config.get_path("data.max_length", 40)),
            caption_separator=str(config.get_path("data.caption_separator", " ")),
            check_image_exists=bool(config.get_path("data.check_image_exists", True)),
        )

    # -- 内部工具 --------------------------------------------------------- #
    def _validate_images(self) -> None:
        missing: List[str] = []
        for record in self.records[: min(len(self.records), 32)]:
            relative = str(get_by_path(record, self.fields["image"], default=""))
            if not relative or not (self.image_root / relative).is_file():
                missing.append(relative)
        if missing:
            raise FileNotFoundError(
                f"{len(missing)}/{min(len(self.records), 32)} 条抽样样本的图像不存在，"
                f"image_root={self.image_root}，示例={missing[:3]}"
            )

    def raw_captions(self, record: Mapping[str, Any]) -> List[str]:
        """取一条记录的全部参考描述；字段缺失时抛错并列出实际键名。"""
        if "caption_list" in self.fields:
            values = get_by_path(record, self.fields["caption_list"], default=None)
            if values is None:
                raise KeyError(
                    f"记录缺少 caption_list 字段 {self.fields['caption_list']!r}，"
                    f"实际键: {sorted(record)}"
                )
            return [str(item) for item in values]
        value = get_by_path(record, self.fields["caption"], default=None)
        if value is None:
            raise KeyError(
                f"记录缺少 caption 字段 {self.fields['caption']!r}，实际键: {sorted(record)}"
            )
        return [str(value)]

    def _load_image(self, path: Path) -> Tensor:
        from PIL import Image

        with Image.open(path) as image:
            return self.transform(image.convert("RGB"))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        relative = str(get_by_path(record, self.fields["image"], default=""))
        image = self._load_image(self.image_root / relative)
        captions = self.raw_captions(record)
        # 一词多句时取第一句作为训练目标，其余作为评测参考（Food-500 Cap 恒为 1 句）
        encoded = self.vocab.encode(captions[0])[: self.max_length]
        return {
            "image": image,
            "caption_ids": torch.tensor(encoded, dtype=torch.long),
            "caption_len": torch.tensor(len(encoded), dtype=torch.long),
            "caption_text": captions[0],
            "references": captions,
            "image_id": str(get_by_path(record, self.fields["image"], default=index)),
        }


def collate_captions(batch: Sequence[Mapping[str, Any]], pad_index: int = 0) -> Dict[str, Any]:
    """把不同长度的描述 pad 到同一长度。

    不在这里排序：GRU 解码器需要 ``pack_padded_sequence``，由模型内部完成排序与还原，
    这样 batch 顺序对调用方保持一致（便于对齐 image_id 与生成结果）。
    """
    if not batch:
        raise ValueError("collate 收到空 batch")
    lengths = torch.stack([sample["caption_len"] for sample in batch]).long()
    max_len = int(lengths.max().item())
    padded = torch.full((len(batch), max_len), int(pad_index), dtype=torch.long)
    for row, sample in enumerate(batch):
        ids = sample["caption_ids"]
        padded[row, : ids.numel()] = ids
    return {
        "image": torch.stack([sample["image"] for sample in batch], dim=0),
        "caption_ids": padded,
        "caption_len": lengths,
        "caption_text": [sample["caption_text"] for sample in batch],
        "references": [sample["references"] for sample in batch],
        "image_id": [sample["image_id"] for sample in batch],
    }
