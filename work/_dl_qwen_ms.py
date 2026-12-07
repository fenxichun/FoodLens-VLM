# -*- coding: utf-8 -*-
"""用 ModelScope（阿里，国内直连）下载 Qwen2-VL-2B-Instruct 到系统盘。

hf-mirror 的 API 被 429 限流（共享 IP 配额），ModelScope 上没有这个问题。
"""
import os
import time

DST = "/root/.cache/huggingface/Qwen2-VL-2B-Instruct"
os.makedirs("/root/.cache/huggingface", exist_ok=True)

from modelscope import snapshot_download  # noqa: E402

t0 = time.time()
path = snapshot_download("Qwen/Qwen2-VL-2B-Instruct", local_dir=DST)
print("OK", path, "%.1f min" % ((time.time() - t0) / 60), flush=True)
total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(DST) for f in fs)
print("bytes", total, "%.2f GB" % (total / 1e9), flush=True)
print(sorted(os.listdir(DST)), flush=True)
