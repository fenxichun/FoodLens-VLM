# -*- coding: utf-8 -*-
"""把 jsonl 里的 image 路径改成磁盘上真实的大小写（Windows 本地验证会掩盖这个问题）。

改写前会备份到 *_pre_casefix.jsonl。任何无法解析的行原样保留并计数。
"""
from __future__ import annotations

import io
import json
import os
import shutil

from _case_check import real_path

BASE = r"D:/2026-2/神经网络与深度学习/FoodLens/data/raw/food500"
ANN = os.path.join(BASE, "annotations")

summary = {}
for split in ("train", "val", "test"):
    path = os.path.join(ANN, f"{split}.jsonl")
    backup = os.path.join(ANN, f"{split}_pre_casefix.jsonl")
    if not os.path.exists(backup):
        shutil.copy2(path, backup)
    rows, fixed, missing = [], 0, 0
    for line in io.open(backup, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        real, exact = real_path(record["image"])
        if real is None:
            missing += 1
        elif not exact:
            record["image"] = real
            fixed += 1
        rows.append(record)
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        for record in rows:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary[split] = {"rows": len(rows), "fixed": fixed, "missing": missing}
    print(split, summary[split])

with open(r"D:/2026-2/神经网络与深度学习/work/_case_fix.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
