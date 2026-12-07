# -*- coding: utf-8 -*-
"""检查 jsonl 里的 image 路径与磁盘条目是否**逐字符大小写一致**（Linux 敏感）。

Windows 不区分大小写，本地校验会通过；上传到 Linux 后 1000 张里的少数几张会 FileNotFound。
输出：不一致清单 + 大小写不敏感时的候选真实路径。
"""
from __future__ import annotations

import io
import json
import os
from collections import defaultdict

BASE = r"D:/2026-2/神经网络与深度学习/FoodLens/data/raw/food500"
IMG = os.path.join(BASE, "images")

_cache: dict[str, dict[str, str]] = {}


def entries(path: str) -> dict[str, str]:
    """返回 {小写名: 真实名}。"""
    if path not in _cache:
        try:
            _cache[path] = {n.lower(): n for n in os.listdir(path)}
        except OSError:
            _cache[path] = {}
    return _cache[path]


def real_path(rel: str) -> tuple[str | None, bool]:
    """按大小写敏感方式解析 rel；返回 (真实相对路径 或 None, 是否精确匹配)。"""
    parts = rel.split("/")
    cur = IMG
    out = []
    exact = True
    for part in parts:
        table = entries(cur)
        if part in table.values():
            real = part
        else:
            real = table.get(part.lower())
            exact = False
        if real is None:
            return None, False
        out.append(real)
        cur = os.path.join(cur, real)
    return "/".join(out), exact


report = defaultdict(list)
for split in ("train", "val", "test"):
    path = os.path.join(BASE, "annotations", f"{split}.jsonl")
    for line in io.open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        rel = json.loads(line)["image"]
        real, exact = real_path(rel)
        if not exact:
            report[split].append({"json": rel, "disk": real})

out = r"D:/2026-2/神经网络与深度学习/work/_case_check.json"
with open(out, "w", encoding="utf-8") as f:
    json.dump({k: v for k, v in report.items()}, f, ensure_ascii=False, indent=2)

for split, rows in report.items():
    print(split, "mismatch:", len(rows))
    for row in rows[:10]:
        print("   ", row["json"], "->", row["disk"])
print("written", out)
