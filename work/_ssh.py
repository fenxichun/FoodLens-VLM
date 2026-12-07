# -*- coding: utf-8 -*-
"""极简 paramiko 封装：连一次、跑命令、拿回 stdout/stderr。"""
from __future__ import annotations

import sys
import time

import paramiko

HOST = "px1-jcy.matpool.com"
PORT = 26357
USER = "root"
PWD = "x)wf+]IX87ligVuU"


def get_client(timeout: int = 25, attempts: int = 6) -> paramiko.SSHClient:
    """连不上就重试——矩池云对短时间内的多次连接会节流（banner 读不到）。"""
    last: Exception | None = None
    for index in range(attempts):
        c = paramiko.SSHClient()
        c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            c.connect(
                hostname=HOST,
                port=PORT,
                username=USER,
                password=PWD,
                timeout=timeout,
                banner_timeout=timeout,
                auth_timeout=timeout,
                look_for_keys=False,
                allow_agent=False,
            )
            c.get_transport().set_keepalive(20)
            return c
        except Exception as exc:  # noqa: BLE001
            last = exc
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass
            time.sleep(6 + 3 * index)
    raise RuntimeError(f"SSH 连接失败（重试 {attempts} 次）: {last}")


def run(c: paramiko.SSHClient, cmd: str, timeout: int = 900) -> tuple[int, str, str]:
    stdin, stdout, stderr = c.exec_command(cmd, timeout=timeout, get_pty=False)
    out = stdout.read().decode("utf-8", "replace")
    err = stderr.read().decode("utf-8", "replace")
    rc = stdout.channel.recv_exit_status()
    return rc, out, err


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "echo hello"
    c = get_client()
    rc, out, err = run(c, cmd)
    log = open(r"D:/2026-2/神经网络与深度学习/work/_ssh_out.txt", "w", encoding="utf-8")
    log.write("rc=%d\n--- STDOUT ---\n%s\n--- STDERR ---\n%s\n" % (rc, out, err))
    log.close()
    c.close()
    print("rc=", rc)
