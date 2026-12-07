"""探测实验课 API 的可用模型（只做 GET，不消耗生成额度）。"""
import json
import urllib.request
import urllib.error

import os

# 凭据与内网地址一律从环境变量读取，不写进仓库
BASE = os.environ.get("AIS_BASE_URL", "http://<lab-api-host>:8080/apis/ais-v2")
TOKEN = os.environ.get("AIS_TOKEN", "<set-AIS_TOKEN-env>")

candidates = [
    f"{BASE}/models",
    f"{BASE}/v1/models",
    f"{BASE}/models?limit=50",
]

out = []
for url in candidates:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {TOKEN}"})
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            body = resp.read().decode("utf-8", "replace")
            out.append({"url": url, "status": resp.status, "body": body[:3000]})
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:500]
        out.append({"url": url, "status": exc.code, "body": body})
    except Exception as exc:
        out.append({"url": url, "status": "ERR", "body": f"{type(exc).__name__}: {exc}"})

# 顺便测 TCP 是否通（不涉及鉴权）
import socket

HOST = os.environ.get("AIS_HOST", "<lab-api-host>")
PORT = int(os.environ.get("AIS_PORT", "8080"))
try:
    socket.create_connection((HOST, PORT), timeout=5).close()
    out.append({"tcp": f"{HOST}:{PORT}", "status": "reachable"})
except Exception as exc:
    out.append({"tcp": f"{HOST}:{PORT}", "status": f"{type(exc).__name__}: {exc}"})

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_api_probe.json"),
          "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=2)
print("done")
