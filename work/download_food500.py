"""从 hf-mirror 下载 advancedcv/Food500Cap 的 parquet（图文一体，2.79 GB）。

官方 huggingface.co 在本机不通（代理 502），hf-mirror.com 可达。
支持断点续传：中途失败重跑本脚本即可，已完成的文件会跳过。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

DST = Path(r"D:\2026-2\神经网络与深度学习\FoodLens\data\raw\food500\hf")
DST.mkdir(parents=True, exist_ok=True)

from huggingface_hub import snapshot_download  # noqa: E402

try:
    path = snapshot_download(
        repo_id="advancedcv/Food500Cap",
        repo_type="dataset",
        local_dir=str(DST),
        allow_patterns=["data/*.parquet", "README.md"],
        endpoint="https://hf-mirror.com",
        max_workers=3,
    )
    files = sorted((Path(path) / "data").glob("*.parquet"))
    total = sum(f.stat().st_size for f in files)
    print(f"done: {path} files={len(files)} bytes={total}", flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"FAILED: {type(exc).__name__}: {exc}", flush=True)
    sys.exit(1)
