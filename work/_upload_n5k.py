# -*- coding: utf-8 -*-
"""上传 Nutrition5k tar 到远端并解压。"""
from __future__ import annotations

import os
import time

from _ssh import get_client, run

TAR = r"D:/2026-2/神经网络与深度学习/work/_n5k.tar"
LOG = r"D:/2026-2/神经网络与深度学习/work/_n5k_upload.log"
REMOTE_TAR = "/root/foodlens/_n5k.tar"
DEST = "/root/foodlens/FoodLens/data/raw/nutrition5k"


def log(msg: str) -> None:
    line = "%s %s\n" % (time.strftime("%H:%M:%S"), msg)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line)
    print(line, end="", flush=True)


size = os.path.getsize(TAR)
c = get_client()
rc, out, err = run(c, "mkdir -p %s" % DEST, timeout=60)
sftp = c.open_sftp()
t0 = time.time()
last = [0.0]


def cb(done: int, total: int) -> None:
    now = time.time()
    if now - last[0] > 20 or done == total:
        last[0] = now
        log("上传 %.1f%% (%.2f/%.2f GB) %.2f MB/s" % (
            100.0 * done / total, done / 1e9, total / 1e9, done / (now - t0) / 1e6))


log("开始上传 %.2f GB" % (size / 1e9))
sftp.put(TAR, REMOTE_TAR, callback=cb, confirm=True)
sftp.close()
log("上传完成 %.1f min，开始解压" % ((time.time() - t0) / 60))

rc, out, err = run(c, "cd %s && tar xf %s && echo EXTRACTED && find images -type f -name '*.png' | wc -l && ls annotations" % (DEST, REMOTE_TAR), timeout=1800)
log(out + err)
c.close()
