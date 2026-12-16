"""Checkpoint 保存 / 恢复的测试。

此前这套逻辑只有冒烟训练间接验证（见 docs/design_notes.md 第 10 条），
而"断点续训能否还原 RNG 与优化器状态"直接决定 2 个种子的均值/极差是否可比，
所以这里单独覆盖：权重、优化器、调度器、epoch/step、最佳指标、RNG、原子写盘。
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import torch
from torch import nn

from src.training.checkpoint import (
    BEST_NAME,
    LAST_NAME,
    CheckpointManager,
    load_checkpoint,
    resolve_resume_path,
    save_checkpoint,
)
from src.utils.seed import set_seed


class _TinyModel(nn.Module):
    """测试用极小模型（不是工程模型）。"""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 3)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.linear(inputs)


def _make_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)


def test_save_and_load_restores_weights_and_meta(tmp_path: Path) -> None:
    model = _TinyModel()
    optimizer = _make_optimizer(model)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)

    # 先真的走一步，让优化器里产生 momentum buffer
    loss = model(torch.ones(2, 4)).sum()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    scheduler.step()

    path = save_checkpoint(
        tmp_path / LAST_NAME,
        model,
        optimizer,
        scheduler,
        epoch=3,
        global_step=120,
        best_score=0.42,
        metrics={"micro_f1": 0.42},
    )
    assert path.is_file()

    fresh = _TinyModel()
    fresh_optimizer = _make_optimizer(fresh)
    fresh_scheduler = torch.optim.lr_scheduler.StepLR(fresh_optimizer, step_size=1)
    meta = load_checkpoint(path, fresh, fresh_optimizer, fresh_scheduler)

    assert torch.allclose(model.linear.weight, fresh.linear.weight)
    assert meta["epoch"] == 3
    assert meta["global_step"] == 120
    assert meta["best_score"] == pytest.approx(0.42)
    assert meta["metrics"]["micro_f1"] == pytest.approx(0.42)
    # 优化器状态（momentum buffer）被恢复
    assert fresh_optimizer.state_dict()["state"], "优化器状态为空，说明未恢复"
    assert fresh_scheduler.last_epoch == scheduler.last_epoch


def test_rng_state_roundtrip(tmp_path: Path) -> None:
    set_seed(1234)
    model = _TinyModel()
    path = save_checkpoint(tmp_path / LAST_NAME, model, epoch=0, global_step=0)

    # 消耗随机数后再恢复，恢复后必须能复现"保存时刻之后"的序列
    random.random()
    torch.rand(3)
    load_checkpoint(path, _TinyModel(), restore_rng=True)
    after_restore = (random.random(), float(torch.rand(1)))
    load_checkpoint(path, _TinyModel(), restore_rng=True)
    again = (random.random(), float(torch.rand(1)))
    assert after_restore == again


def test_atomic_save_leaves_no_temp_file(tmp_path: Path) -> None:
    model = _TinyModel()
    save_checkpoint(tmp_path / LAST_NAME, model)
    leftovers = list(tmp_path.glob("*.tmp"))
    assert leftovers == []


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "nope.pt", _TinyModel())


def test_checkpoint_manager_best_only_on_improvement(tmp_path: Path) -> None:
    model = _TinyModel()
    optimizer = _make_optimizer(model)
    manager = CheckpointManager(tmp_path / "run", monitor="score", mode="max")

    manager.on_epoch_end(model, optimizer, None, epoch=0, global_step=1, metrics={"score": 0.3})
    assert manager.best_score == pytest.approx(0.3)
    assert (manager.directory / BEST_NAME).exists()

    # 指标变差：last.pt 更新、best.pt 保持 epoch=0 的内容
    manager.on_epoch_end(model, optimizer, None, epoch=1, global_step=2, metrics={"score": 0.1})
    assert manager.best_score == pytest.approx(0.3)
    best_meta = load_checkpoint(manager.best_path, _TinyModel())
    assert best_meta["epoch"] == 0
    last_meta = load_checkpoint(manager.last_path, _TinyModel())
    assert last_meta["epoch"] == 1

    assert len(manager.history) == 2
    assert (manager.directory / "history.json").is_file()


def test_checkpoint_manager_min_mode(tmp_path: Path) -> None:
    model = _TinyModel()
    manager = CheckpointManager(tmp_path / "run", monitor="loss", mode="min")
    manager.on_epoch_end(model, None, None, epoch=0, global_step=1, metrics={"loss": 1.0})
    manager.on_epoch_end(model, None, None, epoch=1, global_step=2, metrics={"loss": 0.5})
    assert manager.best_score == pytest.approx(0.5)


def test_step_based_saving(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path, monitor="score", mode="max", save_every_steps=10)
    assert manager.should_save_step(10)
    assert not manager.should_save_step(7)
    assert not manager.should_save_step(0)


def test_resolve_resume_path(tmp_path: Path) -> None:
    assert resolve_resume_path(None) is None
    model = _TinyModel()
    save_checkpoint(tmp_path / LAST_NAME, model)
    assert resolve_resume_path(tmp_path) == tmp_path / LAST_NAME
    assert resolve_resume_path(tmp_path / LAST_NAME) == tmp_path / LAST_NAME
    with pytest.raises(FileNotFoundError):
        resolve_resume_path(tmp_path / "missing.pt")


def test_raw_state_dict_is_accepted(tmp_path: Path) -> None:
    """交付包里的 `*_model_state.pt` 是裸 state_dict，predict.py 必须能直接吃。"""
    source = _TinyModel()
    with torch.no_grad():
        source.linear.weight.fill_(1.5)
        source.linear.bias.fill_(-0.25)
    path = tmp_path / "B2f_vit_frozen_model_state.pt"
    torch.save(source.state_dict(), path)  # 注意：没有 model_state 外壳

    target = _TinyModel()
    meta = load_checkpoint(path, target)

    assert meta["format"] == "raw_state_dict"
    assert meta["epoch"] is None
    assert torch.allclose(target.linear.weight, source.linear.weight)
    assert torch.allclose(target.linear.bias, source.linear.bias)


def test_non_state_dict_payload_still_raises(tmp_path: Path) -> None:
    """裸 dict 兜底不能太宽：混进非张量值就仍按「不是本工程的 checkpoint」报错。"""
    path = tmp_path / "mixed.pt"
    torch.save({"layer.weight": torch.zeros(1), "note": "not a tensor"}, path)
    with pytest.raises(KeyError, match="model_state"):
        load_checkpoint(path, _TinyModel())

    plain = tmp_path / "plain.pt"
    torch.save({"foo": 1, "bar": "x"}, plain)
    with pytest.raises(KeyError, match="model_state"):
        load_checkpoint(plain, _TinyModel())
