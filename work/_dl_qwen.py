# -*- coding: utf-8 -*-
"""下载 Qwen2-VL-2B-Instruct 到系统盘（HF_HOME 下），走 hf-mirror。"""
import os
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "/root/.cache/huggingface")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

from huggingface_hub import snapshot_download  # noqa: E402

DST = "/root/.cache/huggingface/Qwen2-VL-2B-Instruct"
t0 = time.time()
path = snapshot_download(
    repo_id="Qwen/Qwen2-VL-2B-Instruct",
    local_dir=DST,
    max_workers=8,
    ignore_patterns=["*.md", "*.png", "*.jpg", "onnx/*"],
)
print("OK", path, "%.1f min" % ((time.time() - t0) / 60), flush=True)
total = sum(
    os.path.getsize(os.path.join(root, f)) for root, _, files in os.walk(DST) for f in files
)
print("bytes", total, "%.2f GB" % (total / 1e9), flush=True)
print(sorted(os.listdir(DST)), flush=True)
