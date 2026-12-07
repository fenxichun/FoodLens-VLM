# -*- coding: utf-8 -*-
"""把本地已核验的 Food-500 Cap（images + annotations）打成 tar 并 SFTP 上传到远端。

远端落点：/root/foodlens/_food500.tar  → 解压到 /root/foodlens/data/raw/food500
"""
from __future__ import annotations

import os
import tarfile
import time

import paramiko

from _ssh import get_client

ROOT = r"D:/2026-2/神经网络与深度学习/FoodLens/data/raw/food500"
TAR = r"D:/2026-2/神经网络与深度学习/work/_food500.tar"
LOG = r"D:/2026-2/神经网络与深度学习/work/_upload.log"


def log(msg: str) -> None:
    line = "%s %s\n" % (time.strftime("%H:%M:%S"), msg)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line)
    print(line, end="", flush=True)


def build_tar() -> None:
    if os.path.exists(TAR) and os.path.getsize(TAR) > 2 * 1024**3:
        log("tar 已存在，跳过打包 %.2f GB" % (os.path.getsize(TAR) / 1e9))
        return
    log("开始打包 images + annotations ...")
    t0 = time.time()
    with tarfile.open(TAR, "w") as tf:
        for sub in ("images", "annotations"):
            tf.add(os.path.join(ROOT, sub), arcname=sub)
    log("打包完成 %.2f GB 用时 %.1f min" % (os.path.getsize(TAR) / 1e9, (time.time() - t0) / 60))


def upload() -> None:
    size = os.path.getsize(TAR)
    c = get_client()
    sftp = c.open_sftp()
    t0 = time.time()
    last = [0.0]

    def cb(done: int, total: int) -> None:
        now = time.time()
        if now - last[0] > 20 or done == total:
            last[0] = now
            log("上传 %.1f%% (%.2f/%.2f GB) %.2f MB/s" % (
                100.0 * done / total, done / 1e9, total / 1e9, done / (now - t0) / 1e6))

    sftp.put(TAR, "/root/foodlens/_food500.tar", callback=cb, confirm=True)
    sftp.close()
    c.close()
    log("上传完成 用时 %.1f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    build_tar()
    upload()
