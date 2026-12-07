"""探测 ISIA Food-500 分卷压缩包的体积与可达性（只发 HEAD，不下载）。"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

ROOT = Path(r"D:\2026-2\神经网络与深度学习")
BASE = "http://123.57.42.89/Dataset_ict/ISIA_Food500_Dir/"
UA = {"User-Agent": "Mozilla/5.0"}

names = [f"ISIA_Food500.z{i:02d}" for i in range(1, 11)] + ["metadata_ISIAFood_500.zip"]
res: dict = {"base": BASE, "parts": {}}


def head(url: str) -> dict:
    try:
        req = urllib.request.Request(url, headers=UA, method="HEAD")
        with urllib.request.urlopen(req, timeout=25) as r:
            size = r.headers.get("Content-Length")
            return {"status": r.status, "content_length": int(size) if size else None,
                    "type": r.headers.get("Content-Type")}
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)}


total = 0
for name in names:
    info = head(BASE + name)
    res["parts"][name] = info
    if info.get("content_length"):
        total += info["content_length"]

# 目录列表是否可浏览
try:
    with urllib.request.urlopen(urllib.request.Request(BASE, headers=UA), timeout=25) as r:
        body = r.read(200000).decode("utf-8", "replace")
    res["dir_listing"] = {"status": r.status, "bytes": len(body),
                          "has_z01": "z01" in body.lower(),
                          "head": body[:400]}
except Exception as exc:  # noqa: BLE001
    res["dir_listing"] = {"error": repr(exc)}

res["total_bytes"] = total
res["total_GB"] = round(total / 1024**3, 2)

(ROOT / "work" / "isia_size.json").write_text(
    json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print("ok")
