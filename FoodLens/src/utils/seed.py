"""随机种子与 RNG 状态管理。

训练可复现是评测结论可信的前提（开题报告 5.7：主实验 2 个种子，消融 1 个固定种子），
而断点恢复要求把 *全部* RNG 状态一起存盘，因此这里同时提供设置与快照两组接口。
"""

from __future__ import annotations

import os
import random
from typing import Any, Dict, Optional

import numpy as np
import torch

__all__ = [
    "capture_rng_state",
    "restore_rng_state",
    "seed_worker",
    "set_seed",
    "seed_from_config",
]


def set_seed(seed: int, deterministic: bool = False, verbose: bool = False) -> int:
    """设置 Python / NumPy / PyTorch 的随机种子。

    Parameters
    ----------
    seed:
        非负整数种子。
    deterministic:
        是否开启 cuDNN 确定性模式。开启后结果可复现但可能变慢，
        且部分算子（如某些注意力实现）会直接报错，只在需要严格复现时打开。
    verbose:
        是否打印生效的种子（由调用方决定日志，这里不直接写日志）。
    """
    if seed < 0:
        raise ValueError(f"seed 必须非负，收到 {seed}")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # PyTorch 1.8+ 的确定性开关，影响 scatter 等原子操作
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except (AttributeError, RuntimeError):  # pragma: no cover - 旧版本兼容
            pass
    return seed


def seed_from_config(config: Any, default: int = 42) -> int:
    """从配置对象（``Config`` 或普通 dict）读取 ``seed`` 并设置。"""
    seed = default
    if config is not None:
        if hasattr(config, "get_path"):
            seed = int(config.get_path("seed", default))
        elif isinstance(config, dict):
            seed = int(config.get("seed", default))
    deterministic = False
    if config is not None:
        if hasattr(config, "get_path"):
            deterministic = bool(config.get_path("deterministic", False))
        elif isinstance(config, dict):
            deterministic = bool(config.get("deterministic", False))
    return set_seed(seed, deterministic=deterministic)


def seed_worker(worker_id: int) -> None:  # pragma: no cover - 依赖 DataLoader
    """``DataLoader(worker_init_fn=seed_worker)`` 用的 worker 种子函数。"""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def capture_rng_state() -> Dict[str, Any]:
    """快照四种 RNG 状态，供 checkpoint 保存。"""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    """恢复 ``capture_rng_state()`` 的快照；``None`` 时静默跳过。"""
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state and torch.is_tensor(state["torch"]):
        torch.set_rng_state(state["torch"].cpu().to(torch.uint8))
    if "cuda" in state and torch.cuda.is_available():
        cuda_states = [item.cpu().to(torch.uint8) for item in state["cuda"]]
        try:
            torch.cuda.set_rng_state_all(cuda_states)
        except RuntimeError:  # pragma: no cover - GPU 数量变化时
            pass
