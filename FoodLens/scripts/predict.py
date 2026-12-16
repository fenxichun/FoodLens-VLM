#!/usr/bin/env python
"""单图推理入口（任务一描述 / 任务二模型 I / 任务二模型 II）。

三种模式共用一条命令，输出统一为 JSON：
任务二输出 Schema 结构 + 诊断信息；任务一输出描述文本与 token 序列长度。

用法::

    python scripts/predict.py --task caption \
        --config configs/caption/resnet_gru.yaml \
        --checkpoint checkpoints/caption/resnet_gru/best.pt --image path/to/food.jpg

    python scripts/predict.py --task nutrition \
        --config configs/nutrition/cnn_multitask.yaml \
        --checkpoint checkpoints/nutrition/cnn_multitask/best.pt --image path/to/food.jpg

权重两种格式都能直接读：训练产出的自包含 `best.pt`，或交付包的 `checkpoints_light/*_model_state.pt`
（裸 state_dict）。交付权重不携带 `state_dict` 以外的信息，所以模型结构仍由 `--config` 决定。

若本机没有 torchvision 的预训练缓存（`~/.cache/torch/hub/checkpoints` 为空），构造模型时
加 `--set model.encoder.pretrained=false`（或 `model.backbone.pretrained=false`）跳过下载——
随后整网权重会被 checkpoint 覆盖，值不受影响::

    python scripts/predict.py --task caption --config configs/caption/vit_transformer.yaml \
        --set model.encoder.pretrained=false \
        --checkpoint ../FoodLens_交付_20261117/checkpoints_light/B2f_vit_frozen_model_state.pt \
        --image path/to/food.jpg --device cpu
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.training.checkpoint import load_checkpoint  # noqa: E402
from src.utils.cli import build_parser, prepare_run, save_json  # noqa: E402
from src.utils.config import resolve_path  # noqa: E402
from src.utils.device import resolve_device  # noqa: E402


def load_image(path: Path, image_size: int) -> Any:
    from PIL import Image

    with Image.open(path) as handle:
        return handle.convert("RGB").resize((image_size, image_size))


def run_caption(config: Any, checkpoint: Path, image_path: Path, device: Any, beam_size: int, max_length: int) -> Dict[str, Any]:
    import torch

    from models.caption import CAPTION_MODELS
    from src.data.food500_dataset import CaptionVocab
    from src.data.transforms import build_transforms

    name = str(config.get_path("model.name", "resnet_gru"))
    if name not in CAPTION_MODELS:
        raise SystemExit(f"未知模型 {name!r}（可选: {sorted(CAPTION_MODELS)}）")
    vocab_path = config.get_path("data.vocab_file", None)
    if not vocab_path:
        raise SystemExit("配置缺少 data.vocab_file")
    vocab = CaptionVocab.load(resolve_path(str(vocab_path), config.root))

    model = CAPTION_MODELS[name].from_config(config, vocab_size=len(vocab))
    load_checkpoint(checkpoint, model, map_location="cpu")
    model.to(device).eval()

    image_size = int(config.get_path("data.image_size", 224))
    transform = build_transforms(dict(config.get_path("data.transforms", {}), image_size=image_size), train=False)
    tensor = transform(load_image(image_path, image_size)).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model.generate(tensor, max_length=max_length, beam_size=beam_size)
    caption = vocab.decode(output["sequences"][0].tolist())
    return {"task": "caption", "image": str(image_path), "caption": caption, "beam_size": beam_size}


def run_nutrition(config: Any, checkpoint: Path, image_path: Path, device: Any, threshold: float) -> Dict[str, Any]:
    import torch

    from models.nutrition.cnn_multitask import CNNMultiTaskNutrition
    from src.data.label_mapping import LabelMapping
    from src.data.transforms import build_transforms

    map_path = config.get_path("data.label_map", None)
    if not map_path:
        raise SystemExit("配置缺少 data.label_map")
    mapping = LabelMapping.load(resolve_path(str(map_path), config.root))

    model = CNNMultiTaskNutrition.from_config(config, class_names=mapping.names)
    load_checkpoint(checkpoint, model, map_location="cpu")
    model.to(device).eval()

    image_size = int(config.get_path("data.image_size", 224))
    transform = build_transforms(dict(config.get_path("data.transforms", {}), image_size=image_size), train=False)
    tensor = transform(load_image(image_path, image_size)).unsqueeze(0).to(device)
    with torch.no_grad():
        result = model.predict(tensor, threshold=threshold)[0]
    return {"task": "nutrition", "image": str(image_path), **result}


def run_vlm(config: Any, adapter: Path, image_path: Path, device: Any) -> Dict[str, Any]:
    from models.vlm.json_generator import JsonGenerator
    from models.vlm.qwen_loader import load_model, load_processor
    from src.data.label_mapping import LabelMapping

    try:
        from peft import PeftModel
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("需要 peft：pip install peft") from exc

    map_path = config.get_path("data.label_map", None)
    if not map_path:
        raise SystemExit("配置缺少 data.label_map")
    mapping = LabelMapping.load(resolve_path(str(map_path), config.root))

    processor = load_processor(config.get_path("model.path", None))
    base = load_model(config.get_path("model.path", None), dtype=str(config.get_path("model.dtype", "bf16")))
    model = PeftModel.from_pretrained(base, str(adapter)).eval()
    generator = JsonGenerator.from_config(config, model, processor, mapping.names)
    return {"task": "vlm", "image": str(image_path), **generator.generate(load_image(image_path, 448))}


def main() -> int:
    # 必须走公共 build_parser：prepare_run 要读 args.overrides / args.device / args.seed，
    # 自带 argparse 的话这几个属性不存在（AttributeError），--set 也不被接受。
    parser = build_parser("FoodLens 单图推理")
    parser.add_argument("--task", required=True, choices=["caption", "nutrition", "vlm"])
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", default=None, help="caption / nutrition 模式的权重")
    parser.add_argument("--adapter", default=None, help="vlm 模式的 LoRA adapter 目录")
    parser.add_argument("--threshold", type=float, default=None, help="食材判定阈值（默认取配置值）")
    parser.add_argument("--beam-size", type=int, default=None)
    parser.add_argument("--out", default=None, help="结果 JSON 路径；不给则只打印")
    args = parser.parse_args()

    ctx = prepare_run(args, task="predict")
    config, logger = ctx.config, ctx.logger
    device = resolve_device(args.device or config.get_path("device", "auto"))
    image_path = Path(args.image)
    if not image_path.is_file():
        raise SystemExit(f"图像不存在: {image_path}")

    if args.task == "caption":
        if not args.checkpoint:
            raise SystemExit("caption 模式需要 --checkpoint")
        result = run_caption(
            config,
            resolve_path(args.checkpoint, ctx.root),
            image_path,
            device,
            beam_size=int(args.beam_size or config.get_path("eval.beam_size", 3)),
            max_length=int(config.get_path("eval.max_length", 30)),
        )
    elif args.task == "nutrition":
        if not args.checkpoint:
            raise SystemExit("nutrition 模式需要 --checkpoint")
        threshold = args.threshold if args.threshold is not None else config.get_path("model.threshold", 0.5)
        result = run_nutrition(
            config, resolve_path(args.checkpoint, ctx.root), image_path, device, float(threshold)
        )
    else:
        if not args.adapter:
            raise SystemExit("vlm 模式需要 --adapter")
        result = run_vlm(config, resolve_path(args.adapter, ctx.root), image_path, device)

    print(result.get("caption") or result.get("json") or result)
    if args.out:
        save_json(result, Path(args.out), logger)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
