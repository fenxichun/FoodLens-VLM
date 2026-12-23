#!/usr/bin/env python
"""FoodLens 本地实时演示服务（零第三方 Web 框架，仅用 Python 标准库 http.server）。

提供两个页面：
* ``/``               实时演示页：左侧选示例图 / 上传图片，右侧 6 个模型同图实时推理；
* ``/dashboard.html`` 结果看板：静态图表 + 图文预测墙（由 ``make_dashboard.py`` 生成）。

启动（推荐用项目自带 conda 环境，torch 2.8 + CUDA）：:

    D:\\anaconda\\envs\\py_enviroment\\python.exe FoodLens\\demo\\demo_server.py
    # 打开 http://127.0.0.1:7860 （可加 --open 自动打开浏览器）

用法要点：
* 默认只监听 127.0.0.1，不对外暴露；录屏/演示在本机浏览器完成。
* 启动时一次性加载 6 个模型（约 15 秒，RTX 4060 显存占用 < 1 GB）；之后单图推理：
  caption 三结构 ~0.5 s、模型 I 两臂 ~0.2 s、选做③两臂 ~0.05 s。
* 上传图片同时跑任务一（三结构）与任务二（模型 I A3/A1 + 选做③ S/M），无真值可对照。
* 演示用的示例图与真值来自 ``samples.json``（由 ``make_dashboard.py`` 生成）。

说明：本文件不引入 Flask / FastAPI / Gradio，避免给项目环境安装额外依赖，
也保证断网可运行（所有 CSS / JS 都是站内本地文件）。
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import sys
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import unquote, urlparse

DEMO_DIR = Path(__file__).resolve().parent
FOODLENS_ROOT = DEMO_DIR.parent
WORKSPACE = FOODLENS_ROOT.parent
SITE_DIR = DEMO_DIR / "site"
ASSETS_DIR = SITE_DIR / "assets"

if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))
if str(FOODLENS_ROOT) not in sys.path:
    sys.path.insert(0, str(FOODLENS_ROOT))

MAX_UPLOAD_BYTES = 25 * 1024 * 1024

STATE: Dict[str, Any] = {
    "lab": None,
    "samples": {},
    "sample_index": {},
    "device_info": {},
    "started": time.time(),
}


def log(msg: str) -> None:
    print(msg, flush=True)


def load_samples() -> Dict[str, Any]:
    path = DEMO_DIR / "samples.json"
    if not path.is_file():
        raise SystemExit("缺少 samples.json，请先运行: python FoodLens/demo/make_dashboard.py")
    with path.open("r", encoding="utf-8") as handle:
        samples = json.load(handle)
    index: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for kind in ("caption", "nutrition"):
        for sample in samples.get(kind, []):
            index[(kind, sample["id"])] = sample
    STATE["samples"] = samples
    STATE["sample_index"] = index
    return samples


def decode_data_url(data_url: str) -> Any:
    from PIL import Image

    if not isinstance(data_url, str) or "," not in data_url:
        raise ValueError("上传数据格式不对（应为 data:image/...;base64,...）")
    header, b64 = data_url.split(",", 1)
    if "base64" not in header:
        raise ValueError("上传数据必须是 base64 编码")
    raw = base64.b64decode(b64, validate=False)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("图片过大（> 25 MB）")
    image = Image.open(io.BytesIO(raw))
    image.load()
    return image.convert("RGB")


def handle_infer(payload: Dict[str, Any]) -> Dict[str, Any]:
    from PIL import Image

    lab = STATE["lab"]
    kind = str(payload.get("kind", "sample"))
    t0 = time.time()

    if kind == "upload":
        image = decode_data_url(payload.get("data_url", ""))
        caption = lab.caption(image)
        model1 = lab.model1(image)
        arms = lab.arms(image)
        return {
            "kind": "upload",
            "caption": caption,
            "nutrition": {"model1": model1, "arms": arms},
            "total_seconds": round(time.time() - t0, 2),
            "device": STATE["device_info"],
        }

    if kind not in ("caption", "nutrition"):
        raise ValueError(f"未知的推理类型: {kind}")
    sample_id = str(payload.get("id", ""))
    sample = STATE["sample_index"].get((kind, sample_id))
    if sample is None:
        raise ValueError(f"找不到示例 {kind}/{sample_id}")
    image_path = (WORKSPACE / sample["file"]).resolve()
    with Image.open(image_path) as handle:
        image = handle.convert("RGB")

    if kind == "caption":
        caption = lab.caption(image)
        return {
            "kind": "caption",
            "sample": sample,
            "caption": caption,
            "total_seconds": round(time.time() - t0, 2),
            "device": STATE["device_info"],
        }

    model1 = lab.model1(image)
    arms = lab.arms(image)
    return {
        "kind": "nutrition",
        "sample": sample,
        "nutrition": {"model1": model1, "arms": arms, "gt": sample.get("gt")},
        "total_seconds": round(time.time() - t0, 2),
        "device": STATE["device_info"],
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "FoodLensDemo/1.0"
    protocol_version = "HTTP/1.1"

    # ---- 基础工具 ---- #
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _send_file(self, path: Path) -> None:
        if not path.is_file():
            self._send_json(404, {"error": f"文件不存在: {path.name}"})
            return
        content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type in ("application/javascript", "application/json"):
            content_type += "; charset=utf-8"
        self._send(200, path.read_bytes(), content_type)

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        # 压掉逐条访问日志，只留推理请求的摘要（终端更干净，录屏时也不乱）
        return

    # ---- GET ---- #
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            if path in ("/", "/index.html"):
                self._send_file(SITE_DIR / "index.html")
            elif path == "/dashboard.html":
                self._send_file(SITE_DIR / "dashboard.html")
            elif path.startswith("/assets/"):
                candidate = (SITE_DIR / path.lstrip("/")).resolve()
                if ASSETS_DIR.resolve() not in candidate.parents:
                    self._send_json(403, {"error": "forbidden"})
                else:
                    self._send_file(candidate)
            elif path == "/api/samples":
                self._send_json(
                    200,
                    {
                        "samples": STATE["samples"],
                        "device": STATE["device_info"],
                        "ready": STATE["lab"] is not None,
                    },
                )
            elif path == "/api/health":
                self._send_json(200, {"ok": True, "uptime": round(time.time() - STATE["started"], 1)})
            elif path.startswith("/sample-image/"):
                parts = path.split("/")
                # /sample-image/<kind>/<id>
                if len(parts) != 4:
                    self._send_json(404, {"error": "bad sample image url"})
                    return
                kind, sample_id = parts[2], parts[3]
                sample = STATE["sample_index"].get((kind, sample_id))
                if sample is None:
                    self._send_json(404, {"error": f"unknown sample {kind}/{sample_id}"})
                    return
                image_path = (WORKSPACE / sample["file"]).resolve()
                if WORKSPACE.resolve() not in image_path.parents:
                    self._send_json(403, {"error": "forbidden"})
                    return
                self._send_file(image_path)
            elif path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
            else:
                self._send_json(404, {"error": "not found"})
        except Exception as exc:  # pragma: no cover - 兜底
            traceback.print_exc()
            self._send_json(500, {"error": str(exc)})

    # ---- POST ---- #
    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/infer":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_UPLOAD_BYTES * 2:
                self._send_json(400, {"error": "请求体为空或过大"})
                return
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            t0 = time.time()
            result = handle_infer(payload)
            kind = result.get("kind")
            label = result.get("sample", {}).get("id") or "upload"
            log(f"[infer] {kind}/{label} -> {time.time() - t0:.2f}s")
            self._send_json(200, result)
        except (ValueError, KeyError) as exc:
            # 客户端输入问题（找不到示例、图片无法解码等）：返回 400，不打印堆栈
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            traceback.print_exc()
            self._send_json(500, {"error": str(exc)})


def main() -> int:
    parser = argparse.ArgumentParser(description="FoodLens 本地实时演示服务")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认仅本机）")
    parser.add_argument("--port", type=int, default=7860, help="端口（默认 7860）")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="推理设备")
    parser.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    args = parser.parse_args()

    samples = load_samples()
    log(f"[foodlens] samples: caption={len(samples.get('caption', []))} nutrition={len(samples.get('nutrition', []))}")

    from foodlens_lab import Lab

    t0 = time.time()
    lab = Lab(device=args.device, logger=log)
    info = lab.device_info()
    STATE["lab"] = lab
    STATE["device_info"] = info
    total_models = sum(info["counts"].values())
    log(f"[foodlens] {total_models} models ready in {time.time() - t0:.1f}s on {info['device']} ({info.get('gpu') or 'CPU'})")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    url = f"http://{args.host}:{args.port}"
    log(f"[foodlens] serving on {url}")
    log(f"[foodlens] dashboard  {url}/dashboard.html")
    log("[foodlens] Ctrl+C to stop")
    if args.open:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("\n[foodlens] stopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
