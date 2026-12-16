#!/usr/bin/env python
"""选做③ 第一层训练入口：单张 RGB 图像营养估计的两臂。

* 臂 S ``nutrition_only``：骨干 + 5 维营养头，仅分支③ 的 SmoothL1；
* 臂 M ``ingredient_nutrition``：骨干 + 食材头 + 营养头，无逐食材重量分支。

与任务二 ``scripts/train_nutrition.py`` 共用 :class:`Trainer` / 数据集 / 优化器，
区别只在「模型装配」「损失」「验证指标」三处主动作，且都用独立的函数实现，
不修改任务二任何代码路径（任务二的复现仍是原样）。

用法::

    python scripts/train_nutrition_arm.py --config configs/nutrition/nutrition_only.yaml --name S_s42
    python scripts/train_nutrition_arm.py --config configs/nutrition/ingredient_nutrition.yaml --name M_s42
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from torch.utils.data import DataLoader  # noqa: E402

from models.nutrition.nutrition_arms import IngredientNutritionModel, build_nutrition_arm  # noqa: E402
from src.data.label_mapping import LabelMapping  # noqa: E402
from src.data.nutrition5k_dataset import (  # noqa: E402
    Nutrition5kDataset,
    collate_nutrition,
    target_statistics,
)
from src.evaluation.classification_metrics import expand_threshold_grid  # noqa: E402
from src.evaluation.pipelines import evaluate_nutrition_arm  # noqa: E402
from src.training.checkpoint import CheckpointManager, load_checkpoint, resolve_resume_path  # noqa: E402
from src.training.losses import IngredientNutritionLoss, NutritionRegressionLoss  # noqa: E402
from src.training.optimizer import build_optimizer, build_scheduler, count_parameters  # noqa: E402
from src.training.trainer import Trainer  # noqa: E402
from src.utils.cli import build_parser, prepare_run, save_json  # noqa: E402
from src.utils.config import resolve_path  # noqa: E402


def load_mapping(config: Any) -> LabelMapping:
    """臂 M 的类别映射：必须已落盘（与任务二同一份 label_map.json）。"""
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
        raise SystemExit(f"配置 num_classes={expected} 与映射表 {mapping.num_classes} 不一致，拒绝训练")
    return mapping


def main() -> int:
    parser = build_parser("训练选做③ 两臂（S 单任务营养回归 / M 食材+营养两头）", with_resume=True, with_limit=True)
    args = parser.parse_args()
    ctx = prepare_run(args, task="train_nutrition_arm")
    config, logger, device = ctx.config, ctx.logger, ctx.device

    model_name = str(config.get_path("model.name", ""))
    if model_name not in {"nutrition_only", "ingredient_nutrition"}:
        raise SystemExit(f"未知的 model.name={model_name!r}；可选 nutrition_only / ingredient_nutrition")

    mapping: Optional[LabelMapping] = load_mapping(config) if model_name == "ingredient_nutrition" else None
    class_names = mapping.names if mapping is not None else None

    fields = dict(config.get_path("data.fields", {}))
    train_dataset = Nutrition5kDataset.from_config(config, "train", mapping=mapping, limit=args.limit)
    val_dataset = Nutrition5kDataset.from_config(config, "val", mapping=mapping, limit=args.limit)
    logger.info("选做③ 臂 %s | train=%d, val=%d", model_name, len(train_dataset), len(val_dataset))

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

    model = build_nutrition_arm(config, class_names=class_names).to(device)
    logger.info("模型: %s | 参数 %s", model_name, count_parameters(model))

    if isinstance(model, IngredientNutritionModel):
        assert mapping is not None
        class_weights: Optional[List[float]] = None
        if bool(config.get_path("loss.use_class_weights", False)):
            train_counts = mapping.frequencies(
                train_dataset.records,
                items_path=fields.get("items", "target.items"),
                name_key=fields.get("item_name", "name"),
            )
            class_weights = mapping.class_weights(train_counts)
            logger.info("类别频率权重已启用（w_c = f_c^-0.5，归一化到均值 1）")
        loss_module = IngredientNutritionLoss.from_config(
            config, num_classes=mapping.num_classes, class_weights=class_weights
        )
    else:
        loss_module = NutritionRegressionLoss.from_config(config)

    def step_fn(module: Any, batch: Dict[str, Any]):
        outputs = module(batch["image"])
        loss, breakdown = loss_module(outputs, batch)
        return loss, breakdown.as_dict()

    optimizer = build_optimizer(model, config)
    epochs = int(config.get_path("train.epochs", 30))
    grad_accum = int(config.get_path("train.grad_accum", 1))
    steps_per_epoch = max(len(train_loader) // max(grad_accum, 1), 1)
    scheduler = build_scheduler(optimizer, config, total_steps=steps_per_epoch * max(epochs, 1))

    monitor = str(config.get_path("train.monitor", "nutrition_mae_index"))
    monitor_mode = str(config.get_path("train.mode", "min"))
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

    def eval_fn(module: Any) -> Dict[str, Any]:
        # threshold=None 只在验证集允许（臂 S 没有 logits，会被忽略）
        return evaluate_nutrition_arm(
            module,
            val_loader,
            device,
            threshold=None,
            threshold_grid=threshold_grid,
            log_targets=log_targets,
            calibration=calibration,
        )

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
            "model": model_name,
            "seed": ctx.seed,
            "epochs_run": result.epochs_run,
            "best_score": result.best_score,
            "monitor": monitor,
            "threshold_grid": threshold_grid,
            "history": result.history,
            "calibration": calibration,
            "checkpoint_dir": str(manager.directory),
        },
        ctx.output_dir / "train_summary.json",
        logger,
    )
    logger.info("训练结束：best %s = %s", monitor, result.best_score)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
