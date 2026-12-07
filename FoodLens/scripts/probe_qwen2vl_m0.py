#!/usr/bin/env python
"""M0 显存探针（开题报告 5.6 的硬性前置）。

与 ``train_qwen2vl.py --probe`` 的区别：那条路径复用同一个 DataLoader，
batch size 一旦和配置不符就只能跳过（等于全部在测同一个 bs）。
这里为每个 batch size **重建 DataLoader**，才真正测到 bs=1/2/4 三条边界。

用法::

    python scripts/probe_qwen2vl_m0.py --config configs/vlm/qwen2vl_lora.yaml \
        --split val --samples 200 --steps 20 --bs 1,2,4
"""

from __future__ import annotations

import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from models.vlm.lora_trainer import DEFAULT_INSTRUCTION, QwenJsonDataset, collate_qwen  # noqa: E402
from models.vlm.qwen_loader import (  # noqa: E402
    attach_lora,
    describe_model,
    freeze_vision_tower,
    load_model,
    load_processor,
    trainable_parameters,
)
from src.data.nutrition5k_dataset import read_jsonl  # noqa: E402
from src.utils.cli import build_parser, prepare_run, save_json  # noqa: E402


def main() -> int:
    parser = build_parser("M0 显存探针：bs ∈ {1,2,4}", with_limit=True)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--bs", default="1,2,4")
    parser.add_argument("--load-in-4bit", action="store_true")
    args = parser.parse_args()

    ctx = prepare_run(args, task="probe_qwen2vl_m0")
    config, logger, device = ctx.config, ctx.logger, ctx.device

    processor_cfg = config.get_path("processor", {})
    processor = load_processor(
        config.get_path("model.path", None),
        min_pixels=processor_cfg.get("min_pixels"),
        max_pixels=processor_cfg.get("max_pixels"),
    )
    load_in_4bit = bool(args.load_in_4bit or config.get_path("model.load_in_4bit", False))
    model = load_model(
        config.get_path("model.path", None),
        dtype=str(config.get_path("model.dtype", "bf16")),
        load_in_4bit=load_in_4bit,
        attn_implementation=str(config.get_path("model.attn_implementation", "sdpa")),
        gradient_checkpointing=bool(config.get_path("model.gradient_checkpointing", True)),
    )
    if bool(config.get_path("model.freeze_vision_tower", True)):
        freeze_vision_tower(model)
    model, lora_info = attach_lora(model, config.get_path("lora", {}))
    logger.info("模型结构: %s", describe_model(model))
    logger.info("可训练参数: %s", trainable_parameters(model))

    fields = dict(config.get_path("data.fields", {}))
    annotations_dir = config.resolve("data.annotations_dir")
    records = read_jsonl(annotations_dir / str(config.get_path(f"data.splits.{args.split}", f"{args.split}.jsonl")))
    records = records[: args.samples]
    image_root = config.resolve("data.image_root")
    dataset = QwenJsonDataset(
        records,
        image_root=image_root,
        processor=processor,
        fields=fields,
        instruction=str(config.get_path("generation.instruction", "") or DEFAULT_INSTRUCTION),
        max_length=int(config.get_path("train.max_length", 1024)),
    )
    logger.info("探针样本: %d（%s）", len(dataset), args.split)

    results: List[Dict[str, Any]] = []
    for batch_size in [int(item) for item in str(args.bs).split(",")]:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=partial(collate_qwen, processor=processor),
        )
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        started = time.time()
        steps, oom, error = 0, False, ""
        model.train()
        try:
            for batch in loader:
                moved = {
                    key: (value.to(device) if torch.is_tensor(value) else value)
                    for key, value in batch.items()
                    if key not in {"dish_id", "target_text"}
                }
                outputs = model(**moved)
                loss = outputs.loss if hasattr(outputs, "loss") else outputs["loss"]
                loss.backward()
                model.zero_grad(set_to_none=True)
                steps += 1
                if steps >= args.steps:
                    break
        except torch.cuda.OutOfMemoryError as exc:
            oom, error = True, str(exc).split("\n")[0]
            torch.cuda.empty_cache()
        elapsed = time.time() - started
        peak_alloc = torch.cuda.max_memory_allocated(device) / 1024**3
        peak_reserved = torch.cuda.max_memory_reserved(device) / 1024**3
        record = {
            "batch_size": batch_size,
            "steps": steps,
            "oom": oom,
            "error": error,
            "peak_allocated_gb": round(peak_alloc, 2),
            "peak_reserved_gb": round(peak_reserved, 2),
            "seconds_per_step": round(elapsed / max(steps, 1), 3),
        }
        results.append(record)
        logger.info("M0 bs=%d -> %s", batch_size, record)

    save_json(
        {
            "run": ctx.run_name,
            "load_in_4bit": load_in_4bit,
            "max_pixels": processor_cfg.get("max_pixels"),
            "lora": lora_info,
            "results": results,
        },
        ctx.output_dir / "m0_probe.json",
        logger,
    )
    for record in results:
        print(
            "bs=%d peak=%.2f GB reserved=%.2f GB %s %.3f s/step"
            % (record["batch_size"], record["peak_allocated_gb"], record["peak_reserved_gb"],
               "OOM" if record["oom"] else "OK", record["seconds_per_step"]),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
