#!/usr/bin/env python
"""任务二训练入口：模型 I（CNN 三分支多任务）。

与任务一共用 ``src.training.Trainer``，但损失换成 :class:`MultiTaskLoss`，
验证集指标换成食材 F1 + 回归 MAE（含按 coverage 分层）。

用法::

    python scripts/train_nutrition.py --config configs/nutrition/cnn_multitask.yaml
    # E8 的 A0 臂（全部当负样本）
    python scripts/train_nutrition.py --config configs/nutrition/cnn_multitask.yaml \
        --set loss.neg_weight_mode=all_negative --name E8_A0
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Optional

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from torch.utils.data import DataLoader  # noqa: E402

from models.nutrition.cnn_multitask import CNNMultiTaskNutrition  # noqa: E402
from src.data.label_mapping import LabelMapping  # noqa: E402
from src.data.nutrition5k_dataset import (  # noqa: E402
    Nutrition5kDataset,
    collate_nutrition,
    read_jsonl,
    target_statistics,
)
from src.evaluation.classification_metrics import expand_threshold_grid  # noqa: E402
from src.evaluation.pipelines import evaluate_nutrition_model  # noqa: E402
from src.training.checkpoint import CheckpointManager, load_checkpoint, resolve_resume_path  # noqa: E402
from src.training.losses import MultiTaskLoss  # noqa: E402
from src.training.optimizer import build_optimizer, build_scheduler, count_parameters  # noqa: E402
from src.training.trainer import Trainer  # noqa: E402
from src.utils.cli import build_parser, prepare_run, save_json  # noqa: E402
from src.utils.config import resolve_path  # noqa: E402


def load_mapping(config: Any) -> LabelMapping:
    """类别映射必须已落盘：训练时重新构建会让输出维度与历史 checkpoint 错位。"""
    path = config.get_path("data.label_map", None)
    if not path:
        raise SystemExit("配置缺少 data.label_map；先运行 scripts/prepare_data.py")
    resolved = resolve_path(str(path), config.root)
    if not resolved.is_file():
        raise SystemExit(
            f"类别映射不存在: {resolved}\n"
            "先运行: python scripts/prepare_data.py --config configs/data/nutrition5k.yaml"
        )
    mapping = LabelMapping.load(resolved)
    expected = config.get_path("data.num_classes", None)
    if expected is not None and int(expected) != mapping.num_classes:
        raise SystemExit(
            f"配置 num_classes={expected} 与映射表 {mapping.num_classes} 不一致，拒绝训练"
        )
    return mapping


def main() -> int:
    parser = build_parser("训练任务二（模型 I：CNN 三分支）", with_resume=True, with_limit=True)
    args = parser.parse_args()
    ctx = prepare_run(args, task="train_nutrition")
    config, logger, device = ctx.config, ctx.logger, ctx.device

    mapping = load_mapping(config)
    logger.info("类别映射: %d 类", mapping.num_classes)

    fields = dict(config.get_path("data.fields", {}))
    train_dataset = Nutrition5kDataset.from_config(config, "train", mapping=mapping, limit=args.limit)
    val_dataset = Nutrition5kDataset.from_config(config, "val", mapping=mapping, limit=args.limit)
    logger.info("train=%d, val=%d", len(train_dataset), len(val_dataset))

    batch_size = int(config.get_path("train.batch_size", 32))
    num_workers = int(config.get_path("train.num_workers", 0))
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_nutrition,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_nutrition,
    )

    model = CNNMultiTaskNutrition.from_config(config, class_names=mapping.names).to(device)
    logger.info("模型: cnn_multitask | 参数 %s", count_parameters(model))

    use_class_weights = bool(config.get_path("loss.use_class_weights", True))
    class_weights: Optional[List[float]] = None
    train_counts = mapping.frequencies(
        train_dataset.records, items_path=fields.get("items", "target.items"), name_key=fields.get("item_name", "name")
    )
    if use_class_weights:
        class_weights = mapping.class_weights(train_counts)
        logger.info("类别频率权重已启用（w_c = f_c^-0.5，归一化到均值 1）")

    loss_module = MultiTaskLoss.from_config(config, num_classes=mapping.num_classes, class_weights=class_weights)

    def step_fn(module: Any, batch: Dict[str, Any]):
        outputs = module(batch["image"])
        loss, breakdown = loss_module(outputs, batch)
        return loss, breakdown.as_dict()

    optimizer = build_optimizer(model, config)
    epochs = int(config.get_path("train.epochs", 30))
    grad_accum = int(config.get_path("train.grad_accum", 1))
    steps_per_epoch = max(len(train_loader) // max(grad_accum, 1), 1)
    scheduler = build_scheduler(optimizer, config, total_steps=steps_per_epoch * max(epochs, 1))

    # monitor / mode 由配置决定（此前代码里写死，配置中的同名键成了摆设）
    monitor = str(config.get_path("train.monitor", "micro_f1"))
    monitor_mode = str(config.get_path("train.mode", "max"))
    manager = CheckpointManager(
        directory=config.resolve("checkpoint.dir"),
        monitor=monitor,
        mode=monitor_mode,
        save_every_steps=int(config.get_path("checkpoint.save_every_steps", 200)),
        config=config,
        run_name=ctx.run_name,
    )

    log_targets = config.get_path("data.log_targets", [True, True, False, False, False])
    calibration = target_statistics(train_dataset.records, fields)
    threshold_grid = expand_threshold_grid(config.get_path("eval.threshold_grid", [0.5]))
    macro_freq = int(config.get_path("eval.macro_freq_threshold", 5))

    def eval_fn(module: Any) -> Dict[str, Any]:
        metrics = evaluate_nutrition_model(
            module,
            val_loader,
            device,
            threshold=None,  # 验证集上搜索阈值，测试集必须传固定值
            threshold_grid=threshold_grid,
            macro_freq_threshold=macro_freq,
            train_counts=train_counts,
            log_targets=log_targets,
            calibration=calibration,
        )
        metrics.pop("per_class", None)  # 逐类明细另存，不塞进每轮日志
        return metrics

    start_epoch, global_step = 0, 0
    resume_path = resolve_resume_path(args.resume)
    if resume_path is not None:
        meta = load_checkpoint(resume_path, model, optimizer, scheduler, map_location="cpu", restore_rng=True)
        start_epoch = int(meta.get("epoch", 0)) + 1
        global_step = int(meta.get("global_step", 0))
        manager.best_score = meta.get("best_score")
        logger.info("从 %s 恢复：epoch=%d, step=%d", resume_path, start_epoch, global_step)

    trainer = Trainer(
        model=model,
        step_fn=step_fn,
        device=device,
        optimizer=optimizer,
        scheduler=scheduler,
        precision=str(config.get_path("train.precision", "fp32")),
        grad_accum=grad_accum,
        max_grad_norm=config.get_path("train.max_grad_norm", 1.0),
        log_every=int(config.get_path("train.log_every", 20)),
        checkpoint_manager=manager,
        monitor=monitor,
        mode=monitor_mode,
        patience=int(config.get_path("train.patience", 0)),
        logger=logger,
    )

    remaining = max(epochs - start_epoch, 0)
    result = trainer.fit(
        train_loader,
        epochs=remaining,
        eval_fn=eval_fn,
        start_epoch=start_epoch,
        global_step=global_step,
        max_steps_per_epoch=config.get_path("train.limit_train_batches", None),
    )

    save_json(
        {
            "run": ctx.run_name,
            "model": "cnn_multitask",
            "seed": ctx.seed,
            "epochs_run": result.epochs_run,
            "best_score": result.best_score,
            "threshold_grid": threshold_grid,
            "history": result.history,
            "calibration": calibration,
            "checkpoint_dir": str(manager.directory),
        },
        ctx.output_dir / "train_summary.json",
        logger,
    )
    logger.info("训练结束：best micro_f1 = %s", result.best_score)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
