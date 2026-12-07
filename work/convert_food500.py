"""把 advancedcv/Food500Cap 的 parquet 拆成磁盘图片 + 规范化 jsonl。

现有 `Food500CaptionDataset` 按 `image_root/相对路径` 读磁盘文件，不能直接吃 parquet
的 image 二进制列，所以必须先落盘。

输出布局（与 configs/data/food500.yaml 对齐）：

    data/raw/food500/
      images/train/<dir>/<name>.jpg
      images/test/<dir>/<name>.jpg
      annotations/train.jsonl    {"image": "train/<dir>/<name>.jpg", "caption": "...", "cat": "..."}
      annotations/test.jsonl

用法：
    python work/convert_food500.py --probe     # 只看结构，不写文件
    python work/convert_food500.py             # 全量转换
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(r"D:\2026-2\神经网络与深度学习")
SRC = ROOT / "FoodLens" / "data" / "raw" / "food500" / "hf" / "data"
DST = ROOT / "FoodLens" / "data" / "raw" / "food500"
IMG = DST / "images"
ANN = DST / "annotations"


def split_of(name: str) -> str:
    return "train" if name.startswith("train") else "test"


def probe() -> int:
    import pyarrow.parquet as pq

    files = sorted(SRC.glob("*.parquet"))
    if not files:
        print(f"没有找到 parquet：{SRC}")
        return 1
    f = files[0]
    pf = pq.ParquetFile(f)
    print(f"file={f.name} rows={pf.metadata.num_rows} row_groups={pf.num_row_groups}")
    print(f"schema:\n{pf.schema_arrow}")
    batch = next(pf.iter_batches(batch_size=2))
    rows = batch.to_pylist()
    for i, row in enumerate(rows):
        info = {}
        for k, v in row.items():
            if k == "image" and isinstance(v, dict):
                info[k] = {kk: (f"<{len(vv)} bytes>" if isinstance(vv, (bytes, bytearray)) else vv)
                           for kk, vv in v.items()}
            else:
                info[k] = str(v)[:100]
        print(f"row{i}: {json.dumps(info, ensure_ascii=False)}")
    return 0


def convert(limit: int | None = None) -> int:
    import pyarrow.parquet as pq

    files = sorted(SRC.glob("*.parquet"))
    if not files:
        print(f"没有找到 parquet：{SRC}")
        return 1

    stats: dict[str, dict] = {}
    hand = {s: None for s in ("train", "test")}
    for s in ("train", "test"):
        (IMG / s).mkdir(parents=True, exist_ok=True)
        ANN.mkdir(parents=True, exist_ok=True)
        hand[s] = (ANN / f"{s}.jsonl").open("w", encoding="utf-8")
        stats[s] = {"rows": 0, "written": 0, "missing_path": 0, "missing_bytes": 0}

    try:
        for f in files:
            split = split_of(f.name)
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=128, columns=["image", "cat", "caption"]):
                for row in batch.to_pylist():
                    stats[split]["rows"] += 1
                    im = row.get("image") or {}
                    blob = im.get("bytes")
                    rel = im.get("path") or ""
                    cat = row.get("cat") or "unknown"
                    caption = (row.get("caption") or "").strip()
                    if not blob:
                        stats[split]["missing_bytes"] += 1
                        continue
                    if not rel:
                        stats[split]["missing_path"] += 1
                        rel = f"{cat}/{stats[split]['rows']:06d}.jpg"
                    rel = rel.replace("\\", "/").lstrip("/")
                    # parquet 里的 path 只有文件名（如 AEbleflaesk_0082.jpg），不带类目录，
                    # 必须用 cat 补上，否则 2 万多张图会平铺在同一层
                    if "/" not in rel:
                        rel = f"{cat}/{rel}"
                    out = IMG / split / rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    if not out.exists():
                        out.write_bytes(blob)
                    hand[split].write(json.dumps(
                        {"image": f"{split}/{rel}", "cat": cat, "caption": caption},
                        ensure_ascii=False) + "\n")
                    stats[split]["written"] += 1
                    if limit and stats[split]["written"] >= limit:
                        break
            print(f"  {f.name}: cumulative={stats[split]['rows']}", flush=True)
    finally:
        for h in hand.values():
            if h:
                h.close()

    report = {"source": str(SRC), "dest": str(DST), "stats": stats}
    (ROOT / "work" / "convert_food500.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="每个 split 最多写多少条（试跑用）")
    a = ap.parse_args()
    sys.exit(probe() if a.probe else convert(a.limit))
