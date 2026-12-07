"""pytest 全局配置：把项目根目录放进 ``sys.path``，让 ``src`` / ``models`` 可导入。

这样测试既可以在项目根目录运行 ``pytest``，也可以在 ``tests/`` 目录里运行，
不依赖安装成包（本工程不上 PyPI，脚本直接跑）。
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def project_root() -> Path:
    """项目根目录（FoodLens/）。"""
    return PROJECT_ROOT


@pytest.fixture()
def nutrition_config_path(project_root: Path) -> Path:
    return project_root / "configs" / "data" / "nutrition5k.yaml"
