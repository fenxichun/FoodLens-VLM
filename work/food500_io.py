"""实测 Food-500 Cap 真实图像的 IO+transform 成本（num_workers=0 时是串行瓶颈）。"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\2026-2\神经网络与深度学习\FoodLens")
sys.path.insert(0, str(ROOT))

from src.data.food500_dataset import Food500CaptionDataset  # noqa: E402
from src.utils.config import load_config  # noqa: E402

BATCH = 32
REPEATS = 5

cfg = load_config(ROOT / "configs" / "caption" / "resnet_gru.yaml")
ds = Food500CaptionDataset.from_config(cfg, "train")

# warmup
for i in range(BATCH):
    ds[i]

times = []
for r in range(REPEATS):
    base = r * BATCH
    t0 = time.perf_counter()
    for i in range(base, base + BATCH):
        ds[i % len(ds)]
    times.append(time.perf_counter() - t0)

out = {
    "n": len(ds),
    "batch": BATCH,
    "io_batch_seconds_mean": round(statistics.mean(times), 4),
    "io_batch_seconds_min": round(min(times), 4),
    "io_batch_seconds_max": round(max(times), 4),
    "per_image_ms": round(statistics.mean(times) / BATCH * 1000, 2),
    "img_per_sec_io": round(BATCH / statistics.mean(times), 1),
}
(ROOT.parent / "work" / "food500_io.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("ok")
