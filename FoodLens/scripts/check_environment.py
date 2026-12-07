#!/usr/bin/env python
"""环境自检：依赖、设备、数据、配置读写、可选的 SPICE/Java。

这个脚本的目标是**在没有 GPU、没有数据集的情况下也能给出明确结论**：
每一项都输出 ``OK`` / ``WARN`` / ``FAIL`` 与原因，而不是抛异常退出。

用法::

    python scripts/check_environment.py
    python scripts/check_environment.py --config configs/nutrition/cnn_multitask.yaml
"""

from __future__ import annotations

import importlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.utils.cli import save_json  # noqa: E402
from src.utils.config import ConfigError, load_config  # noqa: E402
from src.utils.device import describe_device, resolve_device  # noqa: E402

STATUS_ICON = {"OK": "[OK]  ", "WARN": "[WARN]", "FAIL": "[FAIL]"}


def check_python() -> Tuple[str, str, str]:
    version = sys.version_info
    detail = f"{platform.python_version()} ({sys.executable})"
    if version >= (3, 10):
        return "OK", "Python 版本", detail
    if version >= (3, 9):
        return "WARN", "Python 版本", detail + "；项目目标为 3.10/3.11，3.9 可用但不在目标范围"
    return "FAIL", "Python 版本", detail + "；需要 >= 3.9"


def check_modules() -> List[Tuple[str, str, str]]:
    required = ["yaml", "numpy", "torch", "torchvision", "PIL", "tqdm"]
    optional = {
        "transformers": "模型 II（Qwen2-VL）推理与训练",
        "peft": "LoRA 微调",
        "accelerate": "大模型加载与 device_map",
        "pytest": "运行 tests/",
        "pycocoevalcap": "官方 BLEU/CIDEr/SPICE 实现（本项目有纯 Python 版）",
    }
    results: List[Tuple[str, str, str]] = []
    for name in required:
        try:
            module = importlib.import_module(name)
            results.append(("OK", name, getattr(module, "__version__", "已安装")))
        except ImportError as exc:
            results.append(("FAIL", name, f"缺失：{exc}；pip install -r requirements.txt"))
    for name, purpose in optional.items():
        try:
            module = importlib.import_module(name)
            results.append(("OK", name, getattr(module, "__version__", "已安装")))
        except ImportError:
            results.append(("WARN", name, f"未安装（{purpose}）；按需安装"))
    return results


def check_device() -> Tuple[str, str, str]:
    device = resolve_device("auto")
    info = describe_device(device)
    detail = json.dumps(info, ensure_ascii=False)
    if device.type == "cuda":
        return "OK", "计算设备", f"cuda ({info.get('gpu_name')}, {info.get('gpu_total_memory_gb')} GB)"
    return "WARN", "计算设备", "仅 CPU：可以跑单测与小规模调试，正式训练需 GPU"


def check_java() -> Tuple[str, str, str]:
    executable = shutil.which("java")
    if not executable:
        return "WARN", "Java（SPICE 依赖）", "未找到 java；SPICE 不可用时按报告 5.12 用三项指标降级"
    try:
        completed = subprocess.run([executable, "-version"], capture_output=True, text=True, timeout=15)
        version_line = (completed.stderr or completed.stdout).splitlines()[0]
        return "OK", "Java（SPICE 依赖）", version_line
    except (OSError, subprocess.SubprocessError, IndexError):  # pragma: no cover
        return "WARN", "Java（SPICE 依赖）", "java 存在但无法执行"


def check_configs() -> List[Tuple[str, str, str]]:
    """逐个加载仓库内 YAML，验证继承与环境变量展开是否正常。"""
    results: List[Tuple[str, str, str]] = []
    config_dir = _ROOT / "configs"
    if not config_dir.is_dir():
        return [("FAIL", "配置目录", f"不存在: {config_dir}")]
    for path in sorted(config_dir.rglob("*.yaml")):
        relative = path.relative_to(_ROOT)
        try:
            config = load_config(path)
            results.append(("OK", f"config {relative}", f"{len(config.to_dict())} 个顶层键"))
        except ConfigError as exc:
            results.append(("FAIL", f"config {relative}", str(exc)))
    return results


def check_data(config_path: Path | None) -> List[Tuple[str, str, str]]:
    """检查数据文件是否就位（缺数据是正常的开发态，只 WARN）。"""
    results: List[Tuple[str, str, str]] = []
    try:
        config = load_config(config_path or _ROOT / "configs/data/nutrition5k.yaml")
    except ConfigError as exc:
        return [("FAIL", "数据配置", str(exc))]

    for key, label in (("data.annotations_dir", "标注目录"), ("data.image_root", "图像根目录")):
        try:
            path = config.resolve(key)
        except ConfigError as exc:
            results.append(("FAIL", label, str(exc)))
            continue
        if path.exists():
            count = sum(1 for _ in path.rglob("*") if _.is_file()) if path.is_dir() else 1
            results.append(("OK", label, f"{path}（{count} 个文件）"))
        else:
            results.append(("WARN", label, f"不存在: {path}；先按 docs/data_pending_questions.md 准备数据"))

    splits = config.get_path("data.splits", {})
    annotations_dir = None
    try:
        annotations_dir = config.resolve("data.annotations_dir")
    except ConfigError:
        pass
    if annotations_dir and annotations_dir.is_dir():
        for split, filename in dict(splits).items():
            candidate = annotations_dir / str(filename)
            if candidate.is_file():
                size_mb = round(candidate.stat().st_size / (1024**2), 2)
                results.append(("OK", f"split {split}", f"{candidate.name}（{size_mb} MB）"))
            else:
                results.append(("WARN", f"split {split}", f"缺少 {candidate}"))
    return results


def check_writable() -> List[Tuple[str, str, str]]:
    results: List[Tuple[str, str, str]] = []
    for name in ("logs", "results", "checkpoints"):
        path = _ROOT / name
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            results.append(("OK", f"可写 {name}/", str(path)))
        except OSError as exc:
            results.append(("FAIL", f"可写 {name}/", f"{path}: {exc}"))
    return results


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="FoodLens 环境自检")
    parser.add_argument("--config", default=None, help="额外检查某个配置文件的数据路径")
    parser.add_argument("--json-out", default=str(_ROOT / "results" / "env_report.json"))
    args = parser.parse_args()

    rows: List[Tuple[str, str, str]] = []
    rows.append(check_python())
    rows.extend(check_modules())
    rows.append(check_device())
    rows.append(check_java())
    rows.extend(check_configs())
    rows.extend(check_data(Path(args.config) if args.config else None))
    rows.extend(check_writable())

    print("=" * 78)
    print("FoodLens 环境自检")
    print("=" * 78)
    for status, name, detail in rows:
        print(f"{STATUS_ICON.get(status, status)} {name:<38} {detail}")
    counts = {key: sum(1 for row in rows if row[0] == key) for key in ("OK", "WARN", "FAIL")}
    print("-" * 78)
    print(f"OK {counts['OK']} | WARN {counts['WARN']} | FAIL {counts['FAIL']}")

    payload: Dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "checks": [{"status": s, "item": n, "detail": d} for s, n, d in rows],
        "summary": counts,
    }
    save_json(payload, Path(args.json_out))
    print(f"报告已写入: {args.json_out}")
    return 0 if counts["FAIL"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
