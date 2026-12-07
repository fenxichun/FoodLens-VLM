"""抓 ISIA Food-500 页面的下载入口，并核对 finetune_data.json 的结构。"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(r"D:\2026-2\神经网络与深度学习")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
out: dict = {}

# 1) finetune_data.json 结构
p = ROOT / "FoodLens" / "data" / "raw" / "food500" / "finetune_data.json"
try:
    obj = json.loads(p.read_text(encoding="utf-8"))
    first = obj[0] if isinstance(obj, list) and obj else {}
    out["finetune"] = {
        "bytes": p.stat().st_size,
        "n_records": len(obj) if isinstance(obj, list) else None,
        "record_keys": list(first.keys()) if isinstance(first, dict) else None,
        "first": {k: str(v)[:120] for k, v in first.items()} if isinstance(first, dict) else None,
    }
except Exception as exc:  # noqa: BLE001
    out["finetune"] = {"error": repr(exc)}

# 2) ISIA 页面
URL = "http://123.57.42.89/FoodComputing-Dataset/ISIA-Food500.html"
try:
    with urllib.request.urlopen(urllib.request.Request(URL, headers=UA), timeout=30) as r:
        raw = r.read()
    html = None
    for enc in ("utf-8", "gbk", "latin-1"):
        try:
            html = raw.decode(enc)
            used = enc
            break
        except UnicodeDecodeError:
            continue
    links = re.findall(r'href=["\']([^"\']+)["\']', html or "")
    imgs = re.findall(r'src=["\']([^"\']+)["\']', html or "")
    text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", html or "", flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    out["isia"] = {
        "encoding": used,
        "bytes": len(raw),
        "text_head": text[:1200],
        "links": [l for l in links if not l.startswith("javascript")][:40],
        "images": imgs[:10],
    }
except Exception as exc:  # noqa: BLE001
    out["isia"] = {"error": repr(exc)}

(ROOT / "work" / "isia_probe.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("ok")
