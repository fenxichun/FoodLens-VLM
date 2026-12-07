"""探测 HuggingFace 上的 advancedcv/Food500Cap（含图像）是否可下载，比较官方与国内镜像。"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

ROOT = Path(r"D:\2026-2\神经网络与深度学习")
UA = {"User-Agent": "Mozilla/5.0"}
DS = "advancedcv/Food500Cap"
ENDPOINTS = {
    "official": f"https://huggingface.co/api/datasets/{DS}",
    "mirror": f"https://hf-mirror.com/api/datasets/{DS}",
}
res: dict = {}

for name, url in ENDPOINTS.items():
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
            data = json.loads(r.read())
        sib = data.get("siblings", [])
        res[name] = {
            "ok": True,
            "id": data.get("id"),
            "private": data.get("private"),
            "gated": data.get("gated"),
            "downloads": data.get("downloads"),
            "lastModified": data.get("lastModified"),
            "n_files": len(sib),
            "files": [s.get("rfilename") for s in sib][:40],
            "card": (data.get("cardData") or {}).get("dataset_info"),
        }
    except Exception as exc:  # noqa: BLE001
        res[name] = {"ok": False, "error": repr(exc)}

(ROOT / "work" / "hf_probe.json").write_text(
    json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print("ok")
