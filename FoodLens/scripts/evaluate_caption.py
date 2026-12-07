#!/usr/bin/env python
"""任务一评测：加载 checkpoint，在指定划分上生成描述并计算四项指标。

测试集只在最终评估时使用一次（报告 5.8 的测试纪律）；这里不做任何基于测试结果的调参。

用法::

    python scripts/evaluate_caption.py --config configs/caption/resnet_gru.yaml \
        --checkpoint checkpoints/caption/resnet_gru/best.pt --split test --beam-size 3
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
from src.evaluation.pipelines import evaluate_caption_model, predict_captions  # noqa: E402
from src.training.checkpoint import load_checkpoint  # noqa: E402
from src.utils.cli import build_parser, prepare_run, save_json  # noqa: E402
from src.utils.config import resolve_path  # noqa: E402


def main() -> int:
    parser = build_parser("任务一评测（BLEU-4 / ROUGE-L / CIDEr-D / SPICE）", with_limit=True)
    parser.add_argument("--checkpoint", required=True, help="模型权重路径")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--beam-size", type=int, default=None)
    parser.add_argument("--save-predictions", action="store_true", help="把每句预测写进结果文件")
    args = parser.parse_args()

    ctx = prepare_run(args, task="evaluate_caption")
    config, logger, device = ctx.config, ctx.logger, ctx.device

    model_name = str(config.get_path("model.name", "resnet_gru"))
    if model_name not in CAPTION_MODELS:
        raise SystemExit(f"未知模型 {model_name!r}")

    vocab_path = config.get_path("data.vocab_file", None)
    if not vocab_path:
        raise SystemExit("配置缺少 data.vocab_file")
    vocab_file = resolve_path(str(vocab_path), config.root)
    if not vocab_file.is_file():
        raise SystemExit(f"词表不存在: {vocab_file}")
    vocab = CaptionVocab.load(vocab_file)

    dataset = Food500CaptionDataset.from_config(config, args.split, vocab=vocab, limit=args.limit)
    logger.info("%s 数据集: %d 条", args.split, len(dataset))
    loader = DataLoader(
        dataset,
        batch_size=int(config.get_path("train.batch_size", 32)),
        shuffle=False,
        num_workers=int(config.get_path("train.num_workers", 0)),
        collate_fn=partial(collate_captions, pad_index=vocab.pad_index),
    )

    model = CAPTION_MODELS[model_name].from_config(config, vocab_size=len(vocab))
    ckpt = resolve_path(args.checkpoint, ctx.root)
    load_checkpoint(ckpt, model, map_location="cpu")
    model.to(device)

    eval_config = config.get_path("eval", {})
    beam_size = int(args.beam_size or eval_config.get("beam_size", 3))
    max_length = int(eval_config.get("max_length", 30))
    jar = eval_config.get("spice_jar")
    spice = SpiceScorer(jar_path=resolve_path(str(jar), config.root)) if jar else None

    if args.save_predictions:
        predictions = predict_captions(
            model, loader, vocab, device, max_length=max_length, beam_size=beam_size
        )
        rows = [
            {"image_id": key, "prediction": value["prediction"], "references": value["references"]}
            for key, value in predictions.items()
        ]
        with (ctx.output_dir / f"{args.split}_predictions.jsonl").open("w", encoding="utf-8") as handle:
            import json

            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        logger.info("逐句预测已写入 %s", ctx.output_dir / f"{args.split}_predictions.jsonl")

    metrics: Dict[str, Any] = evaluate_caption_model(
        model, loader, vocab, device, max_length=max_length, beam_size=beam_size, spice=spice
    )
    metrics.pop("predictions", None)
    metrics.update(
        {
            "split": args.split,
            "checkpoint": str(ckpt),
            "beam_size": beam_size,
            "max_length": max_length,
            "model": model_name,
        }
    )
    save_json(metrics, ctx.output_dir / f"{args.split}_metrics.json", logger)
    for key in ("SPICE", "CIDEr-D", "BLEU-4", "ROUGE-L", "num_samples", "num_references"):
        logger.info("%-16s : %s", key, metrics.get(key))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
