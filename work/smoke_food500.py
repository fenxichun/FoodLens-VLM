"""冒烟：确认 Food-500 Cap 能被项目代码直接加载（配置 → 数据集 → 张量）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"D:\2026-2\神经网络与深度学习\FoodLens")
sys.path.insert(0, str(ROOT))

from src.data.food500_dataset import Food500CaptionDataset  # noqa: E402
from src.utils.config import load_config  # noqa: E402

out: dict = {}
try:
    cfg = load_config(ROOT / "configs" / "caption" / "resnet_gru.yaml")
    out["image_size"] = cfg.get_path("data.image_size")
    out["fields"] = dict(cfg.get_path("data.fields"))
    for split in ("train", "val", "test"):
        ds = Food500CaptionDataset.from_config(cfg, split)
        item = ds[0]
        out[split] = {
            "n": len(ds),
            "image_shape": list(item["image"].shape),
            "image_dtype": str(item["image"].dtype),
            "caption_ids_shape": list(item["caption_ids"].shape),
            "caption_len": int(item["caption_len"]),
            "caption_text": str(item["caption_text"])[:120],
            "token_head": [int(t) for t in item["caption_ids"][:8]],
            "image_id": str(item.get("image_id", ""))[:80],
        }
    out["ok"] = True
except Exception as exc:  # noqa: BLE001
    import traceback
    out["ok"] = False
    out["error"] = f"{type(exc).__name__}: {exc}"
    out["traceback"] = traceback.format_exc()[-1500:]

(ROOT.parent / "work" / "smoke_food500.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("ok")
