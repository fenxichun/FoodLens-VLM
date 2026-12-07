# -*- coding: utf-8 -*-
"""测 SFTP 上传速度 + 远端 hf-mirror 下载速度。"""
from __future__ import annotations

import os
import time

import paramiko

from _ssh import get_client, run

c = get_client()

# 1) 本地造 50MB 随机文件
local = r"D:/2026-2/神经网络与深度学习/work/_speedtest.bin"
if not os.path.exists(local):
    with open(local, "wb") as f:
        for _ in range(50):
            f.write(os.urandom(1024 * 1024))
size = os.path.getsize(local)

t0 = time.time()
sftp = c.open_sftp()
sftp.put(local, "/root/_speedtest.bin")
dt = time.time() - t0
sftp.close()
up = size / dt / 1e6

# 2) 远端 hf-mirror 下载 100MB 测速
rc, out, err = run(
    c,
    "cd /root && timeout 90 curl -sL -o _dl.bin -w '%{speed_download} %{size_download}' "
    "--max-time 60 -r 0-104857599 "
    "'https://hf-mirror.com/datasets/advancedcv/Food500Cap/resolve/main/data/train-00000-of-00007-9de56bcdafdee2d8.parquet'; ls -l _dl.bin",
    timeout=120,
)
run(c, "rm -f /root/_speedtest.bin /root/_dl.bin")

with open(r"D:/2026-2/神经网络与深度学习/work/_speed.txt", "w", encoding="utf-8") as f:
    f.write(f"sftp_upload_MBps={up:.2f} ({size/1e6:.0f}MB in {dt:.1f}s)\n")
    f.write(f"remote_hf_download={out.strip()}\nerr={err.strip()}\n")
c.close()
print("ok")
