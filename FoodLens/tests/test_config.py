"""配置系统的测试：继承、覆盖、环境变量展开、路径解析、错误处理。

这些用例不依赖任何数据集，可以在 CI 或裸机上直接跑。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.utils.config import (
    Config,
    ConfigError,
    apply_overrides,
    deep_merge,
    get_by_path,
    load_config,
    resolve_path,
    save_yaml,
)


def test_load_data_config(project_root: Path, nutrition_config_path: Path) -> None:
    config = load_config(nutrition_config_path)
    assert isinstance(config, Config)
    assert config.project.name == "foodlens"
    assert config.get_path("data.num_classes") == 158
    assert config.get_path("data.fields.items") == "target.items"
    # 四个特殊符号的索引约定
    assert config.get_path("data.log_targets") == [True, True, False, False, False]


def test_inheritance_merges_parent(project_root: Path) -> None:
    """caption 配置继承 data 配置后，应同时具备 data 与 model 两段。"""
    config = load_config(project_root / "configs" / "caption" / "resnet_gru.yaml")
    assert config.get_path("model.decoder.type") == "gru"
    assert config.get_path("data.image_size") == 224
    # 子配置的 train 段不应被父配置冲掉
    assert config.get_path("train.batch_size") == 32
    assert config.get_path("eval.beam_size") == 3
    # 父配置里的 eval.metrics 仍在（深合并而非替换）
    assert "SPICE" in config.get_path("eval.metrics")


def test_override_with_dotted_key(project_root: Path) -> None:
    config = load_config(
        project_root / "configs" / "caption" / "resnet_gru.yaml",
        overrides={"train.lr": 1e-5, "model.decoder.hidden_dim": 256},
    )
    assert config.get_path("train.lr") == 1e-5
    assert config.get_path("model.decoder.hidden_dim") == 256
    # 同层的其他键不受影响
    assert config.get_path("train.batch_size") == 32


def test_env_expansion(monkeypatch: pytest.MonkeyPatch, project_root: Path) -> None:
    monkeypatch.setenv("FOODLENS_N5K_IMAGES", "/mnt/foodlens/images")
    config = load_config(project_root / "configs" / "data" / "nutrition5k.yaml")
    assert config.get_path("data.image_root") == "/mnt/foodlens/images"


def test_env_default_value(monkeypatch: pytest.MonkeyPatch, project_root: Path) -> None:
    monkeypatch.delenv("FOODLENS_CHECKPOINTS", raising=False)
    config = load_config(project_root / "configs" / "data" / "nutrition5k.yaml")
    assert config.get_path("paths.checkpoints") == "checkpoints"


def test_missing_key_raises(project_root: Path, nutrition_config_path: Path) -> None:
    config = load_config(nutrition_config_path)
    with pytest.raises(ConfigError):
        config.require("data.not_a_key")
    assert config.get_path("data.not_a_key", "fallback") == "fallback"
    with pytest.raises(AttributeError):
        _ = config.not_a_key


def test_resolve_relative_path(project_root: Path, nutrition_config_path: Path) -> None:
    config = load_config(nutrition_config_path)
    resolved = config.resolve("paths.checkpoints")
    assert resolved.is_absolute()
    assert resolved == resolve_path("checkpoints", project_root)


def test_apply_overrides_is_deep() -> None:
    data = {"train": {"lr": 1e-3, "epochs": 10}}
    apply_overrides(data, {"train.lr": 1e-4, "train.batch_size": 8})
    assert data["train"]["lr"] == 1e-4
    assert data["train"]["epochs"] == 10
    assert data["train"]["batch_size"] == 8


def test_deep_merge_nested() -> None:
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    override = {"a": {"y": 20, "z": 30}}
    merged = deep_merge(base, override)
    assert merged == {"a": {"x": 1, "y": 20, "z": 30}, "b": 3}
    # 原对象不被修改
    assert base["a"]["y"] == 2


def test_get_by_path_supports_list_index() -> None:
    payload = {"items": [{"name": "bacon", "weight_g": 23.0}]}
    assert get_by_path(payload, "items.0.name") == "bacon"
    assert get_by_path(payload, "items.5.name", "missing") == "missing"


def test_save_and_reload(tmp_path: Path) -> None:
    config = Config({"a": {"b": 1}, "c": [1, 2, 3]})
    path = save_yaml(config.to_dict(), tmp_path / "tmp.yaml")
    reloaded = load_config(path)
    assert reloaded.get_path("a.b") == 1
    assert reloaded.get_path("c") == [1, 2, 3]


def test_inheritance_cycle_detected(tmp_path: Path) -> None:
    first = tmp_path / "a.yaml"
    second = tmp_path / "b.yaml"
    first.write_text("_inherit_: b.yaml\nx: 1\n", encoding="utf-8")
    second.write_text("_inherit_: a.yaml\ny: 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="继承出现环"):
        load_config(first)


def test_missing_config_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="不存在"):
        load_config(tmp_path / "nope.yaml")


# --------------------------------------------------------------------------- #
# 配置与代码的接线：这些键必须真的被训练入口读到，否则就是"配置写给人看"
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["resnet_gru", "resnet_transformer", "vit_transformer"])
def test_caption_configs_are_wired(project_root: Path, name: str) -> None:
    config = load_config(project_root / "configs" / "caption" / f"{name}.yaml")
    assert config.get_path("model.name") == name
    # 早停键必须是 "score"：写 SPICE 时 SPICE 缺失会让 best.pt 永不落盘
    assert config.get_path("train.monitor") == "score"
    assert config.get_path("checkpoint.monitor") == "score"
    assert config.resolve("checkpoint.dir").is_absolute()
    assert str(config.get_path("data.vocab_file")).endswith(".json")
    # 模型输入尺寸统一由 data.image_size 决定，模型段不再重复声明
    assert config.get_path("model.encoder.image_size", None) is None


def test_nutrition_config_has_loss_and_eval_keys(project_root: Path) -> None:
    config = load_config(project_root / "configs" / "nutrition" / "cnn_multitask.yaml")
    assert config.get_path("model.num_classes") == 158
    assert config.get_path("train.monitor") == "micro_f1"
    assert config.get_path("train.mode") in {"max", "min"}
    assert config.get_path("loss.neg_weight_mode") == "soft"
    assert config.get_path("loss.coverage_weighted_total") is False
    grid = config.get_path("eval.threshold_grid")
    assert len(grid) == 3  # [start, stop, step]，由 expand_threshold_grid 展开
    assert config.resolve("data.label_map").name == "label_map.json"


def test_vlm_config_has_probe_and_generation(project_root: Path) -> None:
    config = load_config(project_root / "configs" / "vlm" / "qwen2vl_lora.yaml")
    assert config.get_path("probe.steps_per_size") == 20
    assert config.get_path("generation.match_threshold") == pytest.approx(0.85)
    assert config.get_path("lora.rank") == 16
    assert "q_proj" in config.get_path("lora.target_modules")
    # 视觉塔冻结是默认行为（报告 5.6）
    assert config.get_path("model.freeze_vision_tower") is True


def test_experiment_manifests_reference_existing_files(project_root: Path) -> None:
    """实验清单里的 base / config 路径必须真实存在，否则"一键复现"是假的。"""
    manifest = load_config(project_root / "configs" / "experiment" / "ablation.yaml")
    for arm in manifest.get_path("ablations"):
        base = project_root / str(arm["base"])
        assert base.is_file(), f"{arm['id']} 的 base 配置不存在: {base}"
        script = project_root / str(arm["script"])
        assert script.is_file(), f"{arm['id']} 的脚本不存在: {script}"

    baseline = load_config(project_root / "configs" / "experiment" / "baseline.yaml")
    for run in baseline.get_path("runs"):
        assert (project_root / str(run["config"])).is_file(), run["id"]
        assert (project_root / str(run["script"])).is_file(), run["id"]
