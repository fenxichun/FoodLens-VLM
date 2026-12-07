"""统一日志配置。

约定：

* 所有模块用 :func:`get_logger` 获取 logger，名字形如 ``foodlens.xxx``；
* 一个进程只配置一次根 handler（:func:`setup_logging`），重复调用不会叠加 handler；
* 同时输出到控制台与 ``logs/<name>.log``，编码固定 UTF-8（Windows 默认 GBK 会乱码）。
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional, Union

__all__ = ["DEFAULT_FORMAT", "get_logger", "log_environment", "setup_logging"]

DEFAULT_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_ROOT_NAME = "foodlens"


def _coerce_level(level: Union[int, str]) -> int:
    if isinstance(level, int):
        return level
    resolved = logging.getLevelName(str(level).upper())
    if isinstance(resolved, int):
        return resolved
    raise ValueError(f"无法识别的日志级别: {level!r}")


def setup_logging(
    level: Union[int, str] = "INFO",
    log_file: Optional[Union[str, Path]] = None,
    name: str = _ROOT_NAME,
    fmt: str = DEFAULT_FORMAT,
) -> logging.Logger:
    """配置根 logger，返回该 logger。

    Parameters
    ----------
    level:
        日志级别，接受 ``"DEBUG"`` 或 ``logging.DEBUG``。
    log_file:
        同时写入的文件路径；为 None 时只输出到控制台。父目录会自动创建。
    """
    logger = logging.getLogger(name)
    logger.setLevel(_coerce_level(level))
    logger.propagate = False

    # 清掉旧 handler，避免脚本重复调用 setup_logging 时日志重复
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(fmt, datefmt=DATE_FORMAT)
    stream = logging.StreamHandler(stream=sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: Optional[str] = None, level: Optional[Union[int, str]] = None) -> logging.Logger:
    """获取带命名空间的 logger；未配置时退回一个仅控制台的临时配置。"""
    full_name = _ROOT_NAME if not name else f"{_ROOT_NAME}.{name}"
    logger = logging.getLogger(full_name)
    if level is not None:
        logger.setLevel(_coerce_level(level))
    if not logging.getLogger(_ROOT_NAME).handlers:
        setup_logging()
    return logger


def log_environment(logger: logging.Logger, info: dict) -> None:
    """把环境信息（设备、版本、路径）按对齐格式写进日志。"""
    logger.info("=" * 62)
    for key, value in info.items():
        logger.info("%-18s : %s", key, value)
    logger.info("=" * 62)
