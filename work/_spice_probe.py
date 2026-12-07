# -*- coding: utf-8 -*-
"""探测 SPICE jar 的可用下载源（远端执行）。"""
import re
import urllib.request

PAGE = "http://stanfordnlp.github.io/scene-graph-parser/"


def head(url: str, timeout: int = 20):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "curl/8"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.headers.get("Content-Length"), r.geturl()
    except Exception as exc:  # noqa: BLE001
        return type(exc).__name__, str(exc)[:80], ""


try:
    with urllib.request.urlopen(urllib.request.Request(PAGE, headers={"User-Agent": "Mozilla/5.0"}), timeout=25) as r:
        html = r.read().decode("utf-8", "replace")
    print("PAGE len", len(html))
    links = re.findall(r'href="([^"]+)"', html)
    for link in links:
        if any(ext in link.lower() for ext in (".jar", ".tgz", ".zip", "download")):
            print("LINK", link)
except Exception as exc:  # noqa: BLE001
    print("PAGE FAIL", type(exc).__name__, str(exc)[:120])

CANDIDATES = [
    "http://stanfordnlp.github.io/scene-graph-parser/spice-1.0.jar",
    "https://stanfordnlp.github.io/scene-graph-parser/spice-1.0.jar",
    "https://raw.githubusercontent.com/StanfordVL/SPICE/master/spice-1.0.jar",
    "https://ghproxy.net/https://raw.githubusercontent.com/StanfordVL/SPICE/master/spice-1.0.jar",
    "https://ghfast.top/https://raw.githubusercontent.com/StanfordVL/SPICE/master/spice-1.0.jar",
    "https://cdn.jsdelivr.net/gh/StanfordVL/SPICE@master/spice-1.0.jar",
]
for url in CANDIDATES:
    print("HEAD", head(url), url)
