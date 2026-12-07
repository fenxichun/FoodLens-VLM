"""核验拆包结果：图片文件数 / jsonl 行数 / 每条记录的图是否存在 / 抽样校验 JPEG 头。"""

from __future__ import annotations

import json
import random
from pathlib import Path

BASE = Path(r"D:\2026-2\神经网络与深度学习\FoodLens\data\raw\food500")
IMG = BASE / "images"
ANN = BASE / "annotations"
ROOT_IMG = IMG


def main() -> int:
    rep: dict = {"splits": {}}
    for split in ("train", "test"):
        d = IMG / split
        files = [p for p in d.rglob("*") if p.is_file()]
        jl = ANN / f"{split}.jsonl"
        rows = [json.loads(l) for l in jl.open(encoding="utf-8") if l.strip()]
        missing = []
        for r in rows:
            if not (ROOT_IMG / r["image"]).is_file():
                missing.append(r["image"])
        cats = {r["cat"] for r in rows}
        dirs = {p.parent.name for p in files}
        rep["splits"][split] = {
            "jsonl_rows": len(rows),
            "image_files": len(files),
            "missing_images": len(missing),
            "missing_examples": missing[:5],
            "n_cats_in_jsonl": len(cats),
            "n_cat_dirs_on_disk": len(dirs),
            "cat_set_mismatch": sorted(cats - dirs)[:10],
        }

    # 抽样校验 JPEG 魔数
    all_jpg = list((IMG / "train").rglob("*.jpg"))
    rng = random.Random(0)
    sample = rng.sample(all_jpg, min(60, len(all_jpg)))
    bad = []
    for p in sample:
        with p.open("rb") as fh:
            if fh.read(2) != b"\xff\xd8":
                bad.append(str(p.relative_to(IMG)))
    sizes = [p.stat().st_size for p in sample]
    rep["jpeg_check"] = {
        "sampled": len(sample),
        "bad_header": len(bad),
        "bad_examples": bad[:5],
        "avg_kb": round(sum(sizes) / len(sizes) / 1024, 1),
        "min_kb": round(min(sizes) / 1024, 1),
        "max_kb": round(max(sizes) / 1024, 1),
    }
    total_bytes = sum(p.stat().st_size for p in IMG.rglob("*") if p.is_file())
    rep["images_total_GB"] = round(total_bytes / 1024**3, 2)

    (BASE.parent.parent.parent.parent / "work" / "verify_food500.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
