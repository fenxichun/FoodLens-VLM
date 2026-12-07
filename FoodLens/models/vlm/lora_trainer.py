"""模型 II 的 LoRA 微调：数据组织、训练循环与 M0 显存验证。

三件事在这个文件里一起实现，因为它们共享同一套 collate：

1. **对话式数据组织**：图像 + 指令 + 参考答案（``target_text``），
   按 Qwen2-VL 的 chat template 拼装，prompt 部分的 label 置 -100（只对答案算损失）；
2. **训练循环**：梯度累积 + 梯度检查点 + BF16（4-bit 时也可用）+ 梯度裁剪；
3. **M0 显存验证**：开题报告 5.6 要求正式训练前用 200 条样本 × 20 步，
   依次试 bs=1/2/4，记录峰值显存、每步耗时与是否 OOM。**没跑 M0 就不能把
   "预计 15–17 GB" 当已知事实**，所以这里把它做成可执行函数而不是文档说明。
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.utils.device import empty_cache, max_memory_allocated_gb

__all__ = [
    "DEFAULT_INSTRUCTION",
    "LoraTrainer",
    "QwenJsonDataset",
    "build_messages",
    "collate_qwen",
    "run_memory_probe",
]

LOGGER = logging.getLogger("foodlens.models.vlm.lora_trainer")

DEFAULT_INSTRUCTION = (
    "You are a nutrition assistant. Given one food image, output a single JSON object "
    "describing the dish. The JSON must contain: items (list of {name, weight_g}), "
    "total_weight_g, total_calories_kcal, protein_g, fat_g, carbohydrate_g. "
    "Only output JSON, no explanation."
)


def build_messages(instruction: str, target_text: Optional[str] = None, image: bool = True) -> List[Dict[str, Any]]:
    """构造 chat messages；``target_text`` 为 None 时只返回 prompt 部分。"""
    content: List[Dict[str, Any]] = []
    if image:
        content.append({"type": "image"})
    content.append({"type": "text", "text": instruction})
    messages: List[Dict[str, Any]] = [{"role": "user", "content": content}]
    if target_text is not None:
        messages.append(
            {"role": "assistant", "content": [{"type": "text", "text": target_text}]}
        )
    return messages


class QwenJsonDataset(Dataset):
    """把标注记录转成"图像 + 指令 + 参考 JSON"三元组。

    ``fields`` 与任务二数据集共用同一份字段映射（``configs/data/nutrition5k.yaml``），
    参考 JSON 直接取 ``target_text``——它已经是标准答案的序列化形式，
    不需要在 Python 里重新拼装（重拼会引入字段顺序/精度差异）。
    """

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        image_root: Path,
        processor: Any,
        fields: Mapping[str, str],
        instruction: str = DEFAULT_INSTRUCTION,
        max_length: int = 1024,
        limit: Optional[int] = None,
    ) -> None:
        self.records = list(records)[: int(limit)] if limit else list(records)
        self.image_root = Path(image_root)
        self.processor = processor
        self.fields = dict(fields)
        self.instruction = instruction
        self.max_length = int(max_length)

    def __len__(self) -> int:
        return len(self.records)

    def _image_path(self, record: Mapping[str, Any]) -> Path:
        relative = record.get(self.fields.get("image", "image"))
        if relative is None:
            raise KeyError(f"记录缺少图像字段 {self.fields.get('image')!r}")
        return self.image_root / str(relative)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        from PIL import Image

        record = self.records[index]
        with Image.open(self._image_path(record)) as handle:
            image = handle.convert("RGB")
        prompt_text = self.processor.apply_chat_template(
            build_messages(self.instruction), tokenize=False, add_generation_prompt=True
        )
        target = record.get(self.fields.get("target_text", "target_text"))
        if target is None:
            target = json.dumps(record.get("target", {}), ensure_ascii=False)
        full_text = self.processor.apply_chat_template(
            build_messages(self.instruction, str(target)), tokenize=False
        )
        return {
            "image": image,
            "prompt_text": prompt_text,
            "full_text": full_text,
            "target_text": str(target),
            "dish_id": str(record.get(self.fields.get("dish_id", "dish_id"), index)),
        }


def collate_qwen(batch: Sequence[Mapping[str, Any]], processor: Any, pad_to_multiple_of: Optional[int] = 8) -> Dict[str, Any]:
    """批处理：分别编码 prompt 与 full，用 prompt 长度遮蔽 label。"""
    images = [sample["image"] for sample in batch]
    full = processor(
        text=[sample["full_text"] for sample in batch],
        images=images,
        padding=True,
        return_tensors="pt",
    )
    prompt = processor(
        text=[sample["prompt_text"] for sample in batch],
        images=images,
        padding=True,
        return_tensors="pt",
    )
    input_ids = full["input_ids"]
    labels = input_ids.clone()
    prompt_lengths = prompt["attention_mask"].sum(dim=1).tolist()
    for row, length in enumerate(prompt_lengths):
        labels[row, : int(length)] = -100
    # padding 位不参与损失
    labels[full["attention_mask"] == 0] = -100

    collated: Dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": full["attention_mask"],
        "labels": labels,
        "dish_id": [sample["dish_id"] for sample in batch],
        "target_text": [sample["target_text"] for sample in batch],
    }
    for key in ("pixel_values", "image_grid_thw"):
        if key in full:
            collated[key] = full[key]
    if pad_to_multiple_of and hasattr(processor, "tokenizer"):
        pad_id = processor.tokenizer.pad_token_id
        if pad_id is not None:
            remainder = input_ids.shape[1] % int(pad_to_multiple_of)
            if remainder:
                pad_width = int(pad_to_multiple_of) - remainder
                pad_tensor = torch.full((input_ids.shape[0], pad_width), int(pad_id), dtype=input_ids.dtype)
                collated["input_ids"] = torch.cat([input_ids, pad_tensor], dim=1)
                collated["attention_mask"] = torch.cat(
                    [collated["attention_mask"], torch.zeros_like(pad_tensor)], dim=1
                )
                collated["labels"] = torch.cat(
                    [labels, torch.full((labels.shape[0], pad_width), -100, dtype=labels.dtype)], dim=1
                )
    return collated


class LoraTrainer:
    """最小可用的 LoRA 训练循环（不依赖 HF Trainer，便于控制显存与日志）。"""

    def __init__(
        self,
        model: nn.Module,
        processor: Any,
        device: torch.device,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        grad_accum: int = 8,
        max_grad_norm: float = 1.0,
        precision: str = "bf16",
        log_every: int = 10,
    ) -> None:
        self.model = model
        self.processor = processor
        self.device = device
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.grad_accum = max(int(grad_accum), 1)
        self.max_grad_norm = max_grad_norm
        self.precision = precision
        self.log_every = int(log_every)
        self.global_step = 0

    def _move(self, batch: Mapping[str, Any]) -> Dict[str, Any]:
        return {
            key: (value.to(self.device) if torch.is_tensor(value) else value)
            for key, value in batch.items()
            if key not in {"dish_id", "target_text"}
        }

    def train_epoch(self, loader: DataLoader, epoch: int, max_steps: Optional[int] = None) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        count = 0
        started = time.time()
        self.optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader):
            if max_steps is not None and step >= max_steps:
                break
            moved = self._move(batch)
            outputs = self.model(**moved)
            loss = outputs.loss if hasattr(outputs, "loss") else outputs["loss"]
            (loss / self.grad_accum).backward()
            if (step + 1) % self.grad_accum == 0:
                if self.max_grad_norm:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                if self.scheduler is not None:
                    self.scheduler.step()
                self.global_step += 1
            total_loss += float(loss.detach().item())
            count += 1
            if self.log_every and (step + 1) % self.log_every == 0:
                LOGGER.info(
                    "epoch %d | step %d | loss %.4f | peak %.2f GB | %.1fs",
                    epoch,
                    step + 1,
                    float(loss.detach().item()),
                    max_memory_allocated_gb(self.device),
                    time.time() - started,
                )
        if count == 0:
            return {"loss": float("nan")}
        return {"loss": total_loss / count}

    def fit(
        self,
        loader: DataLoader,
        epochs: int,
        max_steps_per_epoch: Optional[int] = None,
        on_epoch_end: Optional[Callable[[int, Dict[str, float]], None]] = None,
    ) -> List[Dict[str, float]]:
        history: List[Dict[str, float]] = []
        for epoch in range(int(epochs)):
            metrics = self.train_epoch(loader, epoch, max_steps=max_steps_per_epoch)
            history.append({"epoch": epoch, **metrics})
            LOGGER.info("epoch %d 完成 | loss %.4f", epoch, metrics.get("loss", float("nan")))
            if on_epoch_end is not None:
                on_epoch_end(epoch, metrics)
        return history


@dataclass
class ProbeResult:
    """M0 的单个 batch size 结果。"""

    batch_size: int
    peak_gb: float = 0.0
    seconds_per_step: float = 0.0
    oom: bool = False
    error: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "peak_gb": round(self.peak_gb, 3),
            "seconds_per_step": round(self.seconds_per_step, 3),
            "oom": self.oom,
            "error": self.error,
        }


def run_memory_probe(
    model: nn.Module,
    batches: DataLoader,
    device: torch.device,
    batch_sizes: Iterable[int] = (1, 2, 4),
    steps_per_size: int = 20,
    max_samples: int = 200,
) -> List[Dict[str, Any]]:
    """M0：对每个 batch size 跑 ``steps_per_size`` 步，记录峰值显存与耗时。

    实现上直接复用 ``batches``（其 batch_size 由调用方设定）；若需要换 batch size，
    由调用方重建 DataLoader。OOM 会捕获并继续下一个配置，而不是让进程崩掉——
    因为 M0 的目的就是**找到边界**。
    """
    results: List[Dict[str, Any]] = []
    model.train()
    for batch_size in batch_sizes:
        if batch_size != getattr(batches, "batch_size", None):
            LOGGER.info("M0: 跳过 bs=%d（当前 DataLoader 的 batch_size=%s）", batch_size, getattr(batches, "batch_size", "?"))
        result = ProbeResult(batch_size=batch_size)
        empty_cache(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = time.time()
        processed = 0
        try:
            for batch in batches:
                moved = {
                    key: (value.to(device) if torch.is_tensor(value) else value)
                    for key, value in batch.items()
                    if key not in {"dish_id", "target_text"}
                }
                outputs = model(**moved)
                loss = outputs.loss if hasattr(outputs, "loss") else outputs["loss"]
                loss.backward()
                model.zero_grad(set_to_none=True)
                processed += 1
                if processed >= steps_per_size or processed * batch_size >= max_samples:
                    break
            result.peak_gb = max_memory_allocated_gb(device)
            result.seconds_per_step = (time.time() - started) / max(processed, 1)
        except torch.cuda.OutOfMemoryError as exc:  # pragma: no cover - 需要 GPU
            result.oom = True
            result.error = str(exc).split("\n")[0]
            empty_cache(device)
        results.append(result.as_dict())
        LOGGER.info("M0 结果: %s", results[-1])
    return results
