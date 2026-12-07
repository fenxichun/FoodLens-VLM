# -*- coding: utf-8 -*-
"""把回传包拉回本地并校验。"""
from __future__ import annotations

import hashlib
import os
import time

from _ssh import get_client

REMOTE = "/root/foodlens_deliver.tgz"
LOCAL = r"D:/2026-2/神经网络与深度学习/work/foodlens_deliver.tgz"
LOG = r"D:/2026-2/神经网络与深度学习/work/_download.log"


def log(msg: str) -> None:
    line = "%s %s\n" % (time.strftime("%H:%M:%S"), msg)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line)
    print(line, end="", flush=True)


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


c = get_client()
sftp = c.open_sftp()
size = sftp.stat(REMOTE).st_size
log("remote size %.1f MB" % (size / 1e6))
t0 = time.time()
last = [0.0]


def cb(done: int, total: int) -> None:
    now = time.time()
    if now - last[0] > 15 or done == total:
        last[0] = now
        log("下载 %.1f%% (%.0f/%.0f MB) %.2f MB/s" % (
            100.0 * done / total, done / 1e6, total / 1e6, done / (now - t0) / 1e6))


sftp.get(REMOTE, LOCAL, callback=cb)
sftp.close()
c.close()
log("本地 md5 %s，字节 %d" % (md5(LOCAL), os.path.getsize(LOCAL)))
log("下载完成 用时 %.1f min" % ((time.time() - t0) / 60))
