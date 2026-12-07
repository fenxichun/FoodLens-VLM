# -*- coding: utf-8 -*-
"""任务二开跑前自检：类别映射、数据完整性、图像可读性抽样。"""
import json
import os

from src.data.label_mapping import LabelMapping

PROJ = "/root/foodlens/FoodLens"
ANN = os.path.join(PROJ, "data/raw/nutrition5k/annotations")
IMG = os.path.join(PROJ, "data/raw/nutrition5k/images")

mapping = LabelMapping.load(os.path.join(PROJ, "data/metadata/label_map.json"))
print("num_classes:", len(mapping))
print("first5:", mapping.names[:5])
print("has_bread/pilaf/tuna_salad:",
      [mapping.index_of(n) for n in ("bread", "pilaf", "tuna salad")])

for split in ("train", "val", "test"):
    rows = [json.loads(line) for line in open(os.path.join(ANN, f"{split}.jsonl"), encoding="utf-8") if line.strip()]
    missing = []
    items_total = 0
    cov = []
    for record in rows:
        path = os.path.join(IMG, record["image"])
        if not os.path.exists(path):
            missing.append(record["image"])
        items_total += len(record["target"]["items"])
        value = record["metadata"].get("visible_item_mass_coverage")
        if isinstance(value, (int, float)):
            cov.append(float(value))
    print(split, "rows", len(rows), "missing_img", len(missing),
          "items_mean", round(items_total / max(len(rows), 1), 3),
          "coverage_median", round(sorted(cov)[len(cov) // 2], 4) if cov else None)
    if missing[:3]:
        print("   missing examples:", missing[:3])
