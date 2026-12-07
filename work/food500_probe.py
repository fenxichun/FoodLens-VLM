"""探测 Food-500 Cap 的两个标注文件与 ISIA Food-500 图像下载入口是否可达。

只做只读探测 + 下载标注（约 4.8 MB），不碰图像。结果写 work/food500_probe.json。
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

ROOT = Path(r"D:\2026-2\神经网络与深度学习")
DST = ROOT / "FoodLens" / "data" / "raw" / "food500"
DST.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
BASE = "https://raw.githubusercontent.com/aaronma2020/Food500-Cap/main/"

report: dict = {"files": {}, "isia": {}}


def probe_file(name: str) -> None:
    url = BASE + name
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=90) as resp:
            blob = resp.read()
        (DST / name).write_bytes(blob)
        obj = json.loads(blob)
        item = {"bytes": len(blob), "top_type": type(obj).__name__}
        if isinstance(obj, list):
            item["n_records"] = len(obj)
            first = obj[0] if obj else {}
        elif isinstance(obj, dict):
            item["top_keys"] = list(obj.keys())
            first = next(iter(obj.values()), {})
            if isinstance(first, list) and first:
                item["n_records"] = len(first)
                first = first[0]
        else:
            first = {}
        if isinstance(first, dict):
            item["record_keys"] = list(first.keys())
            item["first_record"] = {k: (str(v)[:160] if not isinstance(v, (int, float, bool, type(None))) else v)
                                    for k, v in first.items()}
        report["files"][name] = item
    except Exception as exc:  # noqa: BLE001
        report["files"][name] = {"error": repr(exc)}


def probe_isia() -> None:
    targets = [
        "http://123.57.42.89/FoodComputing-Dataset/ISIA-Food500.html",
        "http://123.57.42.89/",
    ]
    for url in targets:
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=25) as resp:
                body = resp.read(200000).decode("utf-8", "replace")
            title = ""
            low = body.lower()
            if "<title>" in low:
                s = low.index("<title>") + 7
                e = low.index("</title>", s)
                title = body[s:e].strip()
            report["isia"][url] = {
                "status": resp.status,
                "bytes_read": len(body),
                "title": title,
                "mentions_baidu_pan": "pan.baidu" in low,
                "mentions_download": "download" in low or "下载" in body,
            }
        except Exception as exc:  # noqa: BLE001
            report["isia"][url] = {"error": repr(exc)}


probe_file("finetune_data.json")
probe_file("evaluation_data.json")
probe_isia()

out = ROOT / "work" / "food500_probe.json"
out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print("ok")
