"""列出 ISIA Food-500 下载目录的完整内容（含 dataset/ 子目录）。"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(r"D:\2026-2\神经网络与深度学习")
UA = {"User-Agent": "Mozilla/5.0"}
BASE = "http://123.57.42.89/Dataset_ict/ISIA_Food500_Dir/"
res: dict = {}


def listing(url: str) -> dict:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=25) as r:
            body = r.read().decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)}
    rows = re.findall(r'<a href="([^"]+)">[^<]*</a>\s*([^\r\n<]*)', body)
    return {"bytes": len(body), "rows": [{"href": h, "meta": m.strip()} for h, m in rows]}


res["root"] = listing(BASE)
res["dataset"] = listing(BASE + "dataset/")

(ROOT / "work" / "isia_listing.json").write_text(
    json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print("ok")
