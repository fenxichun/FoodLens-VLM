#!/usr/bin/env python
"""任务一训练入口：结构 A / B1 / B2。

三种结构共用这一条命令，靠 ``--config`` 切换，保证除模型外的所有条件（数据、分词、
早停准则、束宽）完全一致——这是 E1/E2 可归因的前提。

用法::

    python scripts/train_caption.py --config configs/caption/resnet_gru.yaml
    python scripts/train_caption.py --config configs/caption/resnet_transformer.yaml --set seed=1
    python scripts/train_caption.py --config configs/caption/resnet_gru.yaml --resume auto
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path
from typing import Any, Dict

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from torch.utils.data import DataLoader  # noqa: E402

from models.caption import CAPTION_MODELS  # noqa: E402
from src.data.food500_dataset import CaptionVocab, Food500CaptionDataset, collate_captions  # noqa: E402
from src.evaluation.caption_metrics import SpiceScorer  # noqa: E402
from src.evaluation.pipelines import evaluate_caption_model  # noqa: E402
from src.training.checkpoint import CheckpointManager, load_checkpoint, resolve_resume_path  # noqa: E402
from src.training.losses import sequence_cross_entropy  # noqa: E402
from src.training.optimizer import build_optimizer, build_scheduler, count_parameters  # noqa: E402
from src.training.trainer import Trainer  # noqa: E402
from src.utils.cli import build_parser, prepare_run, save_json  # noqa: E402
from src.utils.config import resolve_path  # noqa: E402


def load_vocab(config: Any) -> CaptionVocab:
    """读取词表；不存在时给出可执行的修复指令。"""
    vocab_file = config.get_path("data.vocab_file", None)
    if not vocab_file:
        raise SystemExit("配置缺少 data.vocab_file；先运行 scripts/prepare_data.py 生成词表")
    path = resolve_path(str(vocab_file), config.root)
    if not path.is_file():
        raise SystemExit(
            f"词表不存在: {path}\n"
            "先运行: python scripts/prepare_data.py --config configs/data/food500.yaml"
        )
    return CaptionVocab.load(path)


def build_loaders(config: Any, vocab: CaptionVocab, limit: int | None, logger: Any) -> Dict[str, DataLoader]:
    """构建 train / val 两个 loader（验证集不做增广）。"""
    batch_size = int(config.get_path("train.batch_size", 32))
    num_workers = int(config.get_path("train.num_workers", 0))
    collate = partial(collate_captions, pad_index=vocab.pad_index)
    loaders: Dict[str, DataLoader] = {}
    for split in ("train", "val"):
        dataset = Food500CaptionDataset.from_config(config, split, vocab=vocab, limit=limit)
        logger.info("%s 数据集: %d 条", split, len(dataset))
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            collate_fn=collate,
            pin_memory=False,
        )
    return loaders


def build_spice(config: Any) -> SpiceScorer | None:
    """配置了 jar 才构造 SPICE 评分器；否则评测会自动退回 CIDEr-D 并记录原因。"""
    jar = config.get_path("eval.spice_jar", None)
    if not jar:
        return None
    return SpiceScorer(jar_path=resolve_path(str(jar), config.root))


def main() -> int:
    parser = build_parser("训练任务一（图像描述）：结构 A / B1 / B2", with_resume=True, with_limit=True)
    args = parser.parse_args()
    ctx = prepare_run(args, task="train_caption")
    config, logger, device = ctx.config, ctx.logger, ctx.device

    model_name = str(config.get_path("model.name", "resnet_gru"))
    if model_name not in CAPTION_MODELS:
        raise SystemExit(f"未知模型 {model_name!r}（可选: {sorted(CAPTION_MODELS)}）")

    vocab = load_vocab(config)
    logger.info("词表大小: %d（pad=%d, start=%d, end=%d）", len(vocab), vocab.pad_index, vocab.start_index, vocab.end_index)

    loaders = build_loaders(config, vocab, args.limit, logger)
    model = CAPTION_MODELS[model_name].from_config(config, vocab_size=len(vocab)).to(device)
    logger.info("模型: %s | 参数 %s", model_name, count_parameters(model))

    pad_index = vocab.pad_index

    def step_fn(module: Any, batch: Dict[str, Any]):
        output = module(batch["image"], batch["caption_ids"])
        loss = sequence_cross_entropy(
            output["logits"], batch["caption_ids"][:, 1:], pad_index=pad_index
        )
        return loss, {"loss": float(loss.detach().item())}

    optimizer = build_optimizer(model, config)
    epochs = int(config.get_path("train.epochs", 20))
    grad_accum = int(config.get_path("train.grad_accum", 1))
    steps_per_epoch = max(len(loaders["train"]) // max(grad_accum, 1), 1)
    scheduler = build_scheduler(optimizer, config, total_steps=steps_per_epoch * max(epochs, 1))

    # 早停准则由配置决定；caption 的 score = SPICE（可用时）否则 CIDEr-D，
    # 由 evaluate_caption_model 统一给出，因此配置里写 "score" 而不是 "SPICE"，
    # 避免 SPICE 缺失时最佳指标永远是 None。
    monitor = str(config.get_path("train.monitor", "score"))
    monitor_mode = str(config.get_path("train.mode", "max"))
    manager = CheckpointManager(
        directory=config.resolve("checkpoint.dir"),
        monitor=monitor,
        mode=monitor_mode,
        save_every_steps=int(config.get_path("checkpoint.save_every_steps", 200)),
        config=config,
        run_name=ctx.run_name,
    )

    eval_config = config.get_path("eval", {})
    spice = build_spice(config)

    def eval_fn(module: Any) -> Dict[str, Any]:
        metrics = evaluate_caption_model(
            module,
            loaders["val"],
            vocab,
            device,
            max_length=int(eval_config.get("max_length", 30)),
            beam_size=int(eval_config.get("beam_size", 3)),
            spice=spice,
        )
        # 预测文本不写进指标文件，避免结果 json 体积膨胀
        metrics.pop("predictions", None)
        return metrics

    start_epoch, global_step = 0, 0
    resume_path = resolve_resume_path(args.resume)
    if resume_path is not None:
        meta = load_checkpoint(
            resume_path, model, optimizer, scheduler, map_location="cpu", restore_rng=True
        )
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
        log_every=int(config.get_path("train.log_every", 50)),
        checkpoint_manager=manager,
        monitor=monitor,
        mode=monitor_mode,
        patience=int(config.get_path("train.patience", 0)),
        logger=logger,
    )

    remaining = max(epochs - start_epoch, 0)
    if remaining == 0:
        logger.warning("start_epoch=%d 已达到 epochs=%d，不执行训练", start_epoch, epochs)
    result = trainer.fit(
        loaders["train"],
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
            "history": result.history,
            "checkpoint_dir": str(manager.directory),
        },
        ctx.output_dir / "train_summary.json",
        logger,
    )
    logger.info("训练结束：best %s = %s", manager.monitor, result.best_score)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
