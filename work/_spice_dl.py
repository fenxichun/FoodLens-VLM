# -*- coding: utf-8 -*-
"""从 hf-mirror 拉取 SPICE-1.0（jar + lib 依赖），保留目录结构。"""
import json
import os
import urllib.request

BASE = "https://hf-mirror.com/datasets/Gayanukaa/spice-1.0-jar/resolve/main/"
API = "https://hf-mirror.com/api/datasets/Gayanukaa/spice-1.0-jar/tree/main?recursive=true"
DST = "/root/foodlens/spice"

os.makedirs(DST, exist_ok=True)


def fetch(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


entries = json.loads(fetch(API))
files = [e for e in entries if e["type"] == "file"]
print("files:", len(files), flush=True)

for item in files:
    rel = item["path"]
    if rel in {".gitattributes", "README.md", "get_stanford_models.sh"}:
        continue
    target = os.path.join(DST, rel)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if os.path.exists(target) and os.path.getsize(target) == item["size"]:
        print("skip", rel, flush=True)
        continue
    url = BASE + rel
    print("get", rel, item["size"], flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=120) as r, open(target, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    got = os.path.getsize(target)
    print("done", rel, got, "OK" if got == item["size"] else "SIZE_MISMATCH", flush=True)

print("ALL_DONE", flush=True)
