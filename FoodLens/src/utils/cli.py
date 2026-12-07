"""脚本层共用的命令行与运行环境准备。

放这里的理由：10 个入口脚本都需要"读 YAML → 应用 --set 覆盖 → 设种子 → 选设备 →
建日志 → 建输出目录"这一套动作。集中实现可以保证所有脚本的日志格式、输出目录结构、
覆盖语义完全一致（否则训练与评测的参数解释会出现细微差别）。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import yaml

from .config import Config, PROJECT_ROOT, load_config
from .device import describe_device, resolve_device
from .logger import setup_logging
from .seed import set_seed

__all__ = [
    "RunContext",
    "build_parser",
    "get_git_commit",
    "parse_overrides",
    "prepare_run",
    "save_json",
    "parse_value",
]


def build_parser(description: str, with_resume: bool = False, with_limit: bool = False) -> argparse.ArgumentParser:
    """统一的参数解析器。

    ``--set train.lr=1e-4`` 可重复使用，值按 YAML 语法解析（``1e-4`` → float，
    ``[0.5, 0.9]`` → list，``true`` → bool）。
    """
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML 配置路径")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="覆盖配置项，可重复，例如 --set train.lr=1e-4")
    parser.add_argument("--device", default=None, help="auto / cpu / cuda / cuda:1")
    parser.add_argument("--seed", type=int, default=None, help="覆盖配置里的 seed")
    parser.add_argument("--name", default=None, help="运行名（用于日志与输出目录）")
    parser.add_argument("--log-level", default="INFO", help="日志级别")
    if with_resume:
        parser.add_argument("--resume", nargs="?", const="auto", default=None,
                            help="断点恢复：给定路径、目录（找 last.pt）或 'auto'")
    if with_limit:
        parser.add_argument("--limit", type=int, default=None, help="只用前 N 条样本（调试）")
    return parser


def parse_value(raw: str) -> Any:
    """按 YAML 语法解析命令行值，失败时退回字符串。"""
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def parse_overrides(pairs: Sequence[str]) -> Dict[str, Any]:
    """``["train.lr=1e-4", "model.decoder.nhead=8"]`` → ``{"train.lr": 1e-4, ...}``。

    返回**扁平的点号字典**：``load_config`` 会按键逐层写入，因此只覆盖指定的叶子节点，
    不会把整个 ``train`` 段替换掉。
    """
    overrides: Dict[str, Any] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"--set 需要 KEY=VALUE 形式，收到 {item!r}")
        key, _, raw = item.partition("=")
        key = key.strip()
        if not key:
            raise ValueError(f"--set 的键不能为空: {item!r}")
        overrides[key] = parse_value(raw.strip())
    return overrides


@dataclass
class RunContext:
    """一次运行的上下文（配置 / 设备 / 日志 / 目录 / 种子）。"""

    config: Config
    device: Any
    logger: logging.Logger
    seed: int
    run_name: str
    log_path: Path
    output_dir: Path

    @property
    def root(self) -> Path:
        return PROJECT_ROOT

    def describe(self) -> Dict[str, Any]:
        """写进日志的环境摘要。"""
        info = {"run": self.run_name, "config": str(self.config.source_path), "seed": self.seed}
        info.update(describe_device(self.device))
        info["git_commit"] = get_git_commit() or "unknown"
        return info


def prepare_run(args: argparse.Namespace, task: str, create_output: bool = True) -> RunContext:
    """读配置、设种子、选设备、建日志与输出目录。"""
    overrides = parse_overrides(getattr(args, "overrides", []) or [])
    if getattr(args, "seed", None) is not None:
        overrides.setdefault("seed", args.seed)
    config = load_config(args.config, overrides=overrides)

    seed = int(config.get_path("seed", 42))
    set_seed(seed, deterministic=bool(config.get_path("deterministic", False)))

    preference = getattr(args, "device", None) or config.get_path("device", "auto")
    device = resolve_device(preference)

    timestamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = getattr(args, "name", None) or f"{task}_{timestamp}"
    log_dir = config.resolve("paths.logs", Path("logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{run_name}.log"
    logger = setup_logging(getattr(args, "log_level", "INFO"), log_path)
    logger.info("=" * 70)
    logger.info("启动任务: %s | run=%s", task, run_name)
    logger.info("配置文件: %s", config.source_path)
    if overrides:
        logger.info("命令行覆盖: %s", json.dumps(overrides, ensure_ascii=False))

    results_dir = config.resolve("paths.results", Path("results"))
    output_dir = results_dir / task / run_name
    if create_output:
        output_dir.mkdir(parents=True, exist_ok=True)

    ctx = RunContext(
        config=config,
        device=device,
        logger=logger,
        seed=seed,
        run_name=run_name,
        log_path=log_path,
        output_dir=output_dir,
    )
    for key, value in ctx.describe().items():
        logger.info("%-18s : %s", key, value)
    return ctx


def save_json(payload: Any, path: Path, logger: Optional[logging.Logger] = None) -> Path:
    """写 JSON（自动建目录、UTF-8、不允许 NaN 以外的非法值）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=_json_default)
    if logger is not None:
        logger.info("结果已写入: %s", target)
    return target


def _json_default(value: Any) -> Any:
    """numpy 标量/数组的兜底序列化。"""
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(value, Path):
        return str(value)
    return str(value)


def get_git_commit(root: Optional[Path] = None) -> Optional[str]:
    """取当前提交号（测试纪律要求冻结代码版本，见报告 5.8）。"""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root or PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None
