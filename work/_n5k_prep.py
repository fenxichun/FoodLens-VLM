# -*- coding: utf-8 -*-
"""Nutrition5k 学生版：路径大小写一致性检查 + 打包（为上传准备）。

Windows 不区分大小写，本地校验全通过；Linux 上大小写不一致会 FileNotFound。
先把 jsonl 的 image 字段改成磁盘真实大小写，再 tar。
"""
from __future__ import annotations

import io
import json
import os
import tarfile

ANN = r"D:/2026-2/神经网络与深度学习/annotations/annotations"
IMG = r"D:/2026-2/神经网络与深度学习/images"
TAR = r"D:/2026-2/神经网络与深度学习/work/_n5k.tar"
REPORT = r"D:/2026-2/神经网络与深度学习/work/_n5k_check.json"

_cache: dict[str, dict[str, str]] = {}


def entries(path: str) -> dict[str, str]:
    if path not in _cache:
        try:
            _cache[path] = {n.lower(): n for n in os.listdir(path)}
        except OSError:
            _cache[path] = {}
    return _cache[path]


def resolve(rel: str) -> tuple[str | None, bool]:
    cur, out, exact = IMG, [], True
    for part in rel.split("/"):
        table = entries(cur)
        real = part if part in table.values() else table.get(part.lower())
        if real is None:
            return None, False
        if real != part:
            exact = False
        out.append(real)
        cur = os.path.join(cur, real)
    return "/".join(out), exact


summary = {}
for split in ("train", "val", "test"):
    rows, fixed, missing = [], 0, 0
    for line in io.open(os.path.join(ANN, f"{split}.jsonl"), encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        rel, exact = resolve(rec["image"])
        if rel is None:
            missing += 1
        elif not exact:
            rec["image"] = rel
            fixed += 1
        rows.append(rec)
    with io.open(os.path.join(ANN, f"{split}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for rec in rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary[split] = {"rows": len(rows), "fixed_case": fixed, "missing": missing}
    print(split, summary[split], flush=True)

n_imgs = sum(len(fs) for _, _, fs in os.walk(os.path.join(IMG, "images")))
summary["image_files"] = n_imgs
print("images on disk", n_imgs, flush=True)

os.makedirs(os.path.dirname(TAR), exist_ok=True)
with tarfile.open(TAR, "w") as tf:
    tf.add(ANN, arcname="annotations")
    tf.add(os.path.join(IMG, "images"), arcname="images/images")
summary["tar_bytes"] = os.path.getsize(TAR)
print("tar", round(summary["tar_bytes"] / 1e9, 2), "GB", flush=True)

with open(REPORT, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
