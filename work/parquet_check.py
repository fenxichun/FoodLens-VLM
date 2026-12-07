"""检查解析 parquet 所需的库，并确认 hf-mirror 上 parquet 的可达性与体积。"""

from __future__ import annotations

import importlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(r"D:\2026-2\神经网络与深度学习")
out: dict = {"libs": {}, "remote": {}}

for name in ["pyarrow", "pandas", "numpy", "datasets", "huggingface_hub", "PIL", "torch"]:
    try:
        mod = importlib.import_module(name)
        out["libs"][name] = getattr(mod, "__version__", "installed")
    except Exception as exc:  # noqa: BLE001
        out["libs"][name] = f"MISSING ({type(exc).__name__})"

BASE = "https://hf-mirror.com/datasets/advancedcv/Food500Cap/resolve/main/data/"
FILES = [
    "train-00000-of-00007-9de56bcdafdee2d8.parquet",
    "train-00001-of-00007-d4acaf169b202bde.parquet",
    "train-00002-of-00007-3eeb547f5ee2bc77.parquet",
    "train-00003-of-00007-db06d49ad5d281c2.parquet",
    "train-00004-of-00007-34cdb0916951598d.parquet",
    "train-00005-of-00007-25f227541c143e60.parquet",
    "train-00006-of-00007-84404baa7f02576e.parquet",
    "test-00000-of-00002-032e07b311d1db77.parquet",
    "test-00001-of-00002-d55c6542fe70f451.parquet",
]

total = 0
for f in FILES:
    try:
        req = urllib.request.Request(BASE + f, method="HEAD",
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            size = r.headers.get("Content-Length")
            out["remote"][f] = {"status": r.status,
                                "bytes": int(size) if size else None}
            if size:
                total += int(size)
    except Exception as exc:  # noqa: BLE001
        out["remote"][f] = {"error": repr(exc)}

out["remote"]["_total_bytes"] = total
out["remote"]["_total_GB"] = round(total / 1024**3, 2)

(ROOT / "work" / "parquet_check.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("ok")
