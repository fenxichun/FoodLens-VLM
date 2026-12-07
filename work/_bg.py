# -*- coding: utf-8 -*-
"""在远端后台启动一条命令（彻底脱离 SSH 通道，写日志到指定文件）。"""
from __future__ import annotations

import sys

from _ssh import get_client, run

# 用法: python _bg.py "<shell command>" <logfile>
cmd = sys.argv[1]
logfile = sys.argv[2]

c = get_client()
wrapped = (
    "cd /root && setsid bash -c %r < /dev/null > %s 2>&1 & echo STARTED_PID=$!" % (cmd, logfile)
)
rc, out, err = run(c, wrapped, timeout=30)
with open(r"D:/2026-2/神经网络与深度学习/work/_bg_out.txt", "w", encoding="utf-8") as f:
    f.write("rc=%d\nout=%s\nerr=%s\n" % (rc, out, err))
c.close()
print("rc", rc)
