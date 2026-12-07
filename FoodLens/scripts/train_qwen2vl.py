#!/usr/bin/env python
"""任务二模型 II 训练入口：Qwen2-VL-2B-Instruct + LoRA。

必须先跑 M0 显存验证，再全量训练——这是开题报告 5.6 的硬性前置：

    python scripts/train_qwen2vl.py --config configs/vlm/qwen2vl_lora.yaml --probe
    python scripts/train_qwen2vl.py --config configs/vlm/qwen2vl_lora.yaml

本机没有 GPU / 没有 peft 时会直接报出缺什么，不做静默降级。
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path
from typing import Dict

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from torch.utils.data import DataLoader  # noqa: E402

from models.vlm.lora_trainer import (  # noqa: E402
    DEFAULT_INSTRUCTION,
    LoraTrainer,
    QwenJsonDataset,
    collate_qwen,
    run_memory_probe,
)
from models.vlm.qwen_loader import (  # noqa: E402
    attach_lora,
    describe_model,
    freeze_vision_tower,
    load_model,
    load_processor,
    trainable_parameters,
)
from src.data.nutrition5k_dataset import read_jsonl  # noqa: E402
from src.training.optimizer import build_optimizer, build_scheduler  # noqa: E402
from src.utils.cli import build_parser, prepare_run, save_json  # noqa: E402


def main() -> int:
    parser = build_parser("模型 II：Qwen2-VL + LoRA（含 M0 显存验证）", with_limit=True)
    parser.add_argument("--probe", action="store_true", help="只做 M0 显存验证，不训练")
    args = parser.parse_args()
    ctx = prepare_run(args, task="train_qwen2vl")
    config, logger, device = ctx.config, ctx.logger, ctx.device

    if device.type != "cuda":
        logger.warning("当前设备为 CPU：Qwen2-VL 训练/推理在实践中不可行，仅跑通代码路径")

    processor_cfg = config.get_path("processor", {})
    processor = load_processor(
        config.get_path("model.path", None),
        min_pixels=processor_cfg.get("min_pixels"),
        max_pixels=processor_cfg.get("max_pixels"),
    )
    model = load_model(
        config.get_path("model.path", None),
        dtype=str(config.get_path("model.dtype", "bf16")),
        load_in_4bit=bool(config.get_path("model.load_in_4bit", False)),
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
    train_file = annotations_dir / str(config.get_path("data.splits.train", "train.jsonl"))
    records = read_jsonl(train_file)
    image_root = config.resolve("data.image_root.train", config.resolve("data.image_root"))
    dataset = QwenJsonDataset(
        records,
        image_root=image_root,
        processor=processor,
        fields=fields,
        instruction=str(config.get_path("generation.instruction", "") or DEFAULT_INSTRUCTION),
        max_length=int(config.get_path("train.max_length", 1024)),
        limit=args.limit,
    )
    logger.info("训练样本: %d", len(dataset))

    batch_size = int(config.get_path("train.batch_size", 2))
    collate = partial(collate_qwen, processor=processor)
    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(config.get_path("train.num_workers", 0)),
        collate_fn=collate,
    )

    probe_cfg = config.get_path("probe", {})
    if args.probe:
        results = run_memory_probe(
            model,
            train_loader,
            device,
            batch_sizes=probe_cfg.get("batch_sizes", [batch_size]),
            steps_per_size=int(probe_cfg.get("steps_per_size", 20)),
            max_samples=int(probe_cfg.get("max_samples", 200)),
        )
        save_json({"run": ctx.run_name, "probe": results, "lora": lora_info},
                  ctx.output_dir / "m0_probe.json", logger)
        logger.info("M0 完成：%s", results)
        return 0

    optimizer = build_optimizer(model, config)
    epochs = int(config.get_path("train.epochs", 3))
    grad_accum = int(config.get_path("train.grad_accum", 8))
    steps_per_epoch = max(len(train_loader) // max(grad_accum, 1), 1)
    scheduler = build_scheduler(optimizer, config, total_steps=steps_per_epoch * max(epochs, 1))

    adapter_dir = config.resolve("checkpoint.dir")
    adapter_dir.mkdir(parents=True, exist_ok=True)

    def save_adapter(epoch: int, metrics: Dict[str, float]) -> None:
        target = adapter_dir / f"adapter_epoch{epoch}"
        model.save_pretrained(str(target))
        processor.save_pretrained(str(target))
        logger.info("LoRA adapter 已保存: %s（loss=%.4f）", target, metrics.get("loss", float("nan")))

    trainer = LoraTrainer(
        model=model,
        processor=processor,
        device=device,
        optimizer=optimizer,
        scheduler=scheduler,
        grad_accum=grad_accum,
        max_grad_norm=config.get_path("train.max_grad_norm", 1.0),
        precision=str(config.get_path("train.precision", "bf16")),
        log_every=int(config.get_path("train.log_every", 10)),
    )
    history = trainer.fit(
        train_loader,
        epochs=epochs,
        max_steps_per_epoch=config.get_path("train.limit_train_batches", None),
        on_epoch_end=save_adapter,
    )
    save_json(
        {"run": ctx.run_name, "lora": lora_info, "history": history},
        ctx.output_dir / "train_summary.json",
        logger,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
