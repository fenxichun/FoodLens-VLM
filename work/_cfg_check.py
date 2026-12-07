import json
import sys
from pathlib import Path

ROOT = Path(r"D:\2026-2\神经网络与深度学习\FoodLens")
sys.path.insert(0, str(ROOT))

from src.utils.config import load_config

c = load_config(ROOT / "configs" / "vlm" / "qwen2vl_lora_4060.yaml")
keys = [
    "train.batch_size", "train.grad_accum", "train.epochs", "train.num_workers",
    "processor.max_pixels", "processor.min_pixels",
    "lora.rank", "model.dtype", "model.load_in_4bit",
    "model.freeze_vision_tower", "model.gradient_checkpointing",
    "data.num_classes", "probe.batch_sizes",
]
out = {k: c.get_path(k, "<MISSING>") for k in keys}
Path(ROOT.parent / "work" / "_cfg_check.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("ok")
