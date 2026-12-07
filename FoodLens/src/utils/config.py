"""YAML 配置的加载、继承、路径解析与点号访问工具。

设计约束（见开题报告 5.7 / 工程规范）：

* 所有实验参数来自 YAML，不在 Python 代码里写死。
* 路径一律相对项目根目录书写，运行时再解析为绝对路径，避免 Windows/Linux 绝对路径。
* 配置支持 ``_inherit_`` 继承（子配置覆盖父配置），用于 ``configs/experiment/*.yaml``
  复用 ``configs/caption/*.yaml`` 的基础参数。
* 支持 ``${ENV_VAR}`` 与 ``${ENV_VAR:-default}`` 环境变量占位，便于矩池云上用环境变量
  覆盖数据根目录（``/mnt/foodlens``）而不改动仓库内文件。
"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, MutableMapping, Optional, Sequence, Union

import yaml

__all__ = [
    "Config",
    "ConfigError",
    "PROJECT_ROOT",
    "apply_overrides",
    "deep_merge",
    "get_by_path",
    "load_config",
    "load_yaml",
    "resolve_path",
    "save_yaml",
    "set_by_path",
]

#: 项目根目录。默认取本文件的上两级目录（``FoodLens/``），可用环境变量覆盖，
#: 便于在容器内把整个仓库挂到别的路径。
PROJECT_ROOT: Path = Path(
    os.environ.get("FOODLENS_ROOT", str(Path(__file__).resolve().parents[2]))
).resolve()

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_MISSING = object()


class ConfigError(ValueError):
    """配置缺失、类型非法或继承链损坏时抛出。"""


# --------------------------------------------------------------------------- #
# 基础读写
# --------------------------------------------------------------------------- #
def load_yaml(path: Union[str, Path]) -> Any:
    """读取单个 YAML 文件，返回 Python 对象。"""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"配置文件不存在: {path}")
    with path.open("r", encoding="utf-8") as handle:
        try:
            return yaml.safe_load(handle)
        except yaml.YAMLError as exc:  # pragma: no cover - 取决于文件内容
            raise ConfigError(f"YAML 解析失败: {path}: {exc}") from exc


def save_yaml(data: Mapping[str, Any], path: Union[str, Path]) -> Path:
    """把字典写成 YAML（用于归档实际生效的配置）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(
            _to_plain(data), handle, allow_unicode=True, sort_keys=False, default_flow_style=False
        )
    return path


def _to_plain(data: Any) -> Any:
    """把 ``Config`` 递归还原成普通 dict/list，供 yaml.dump 使用。"""
    if isinstance(data, Mapping):
        return {str(key): _to_plain(value) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return [_to_plain(item) for item in data]
    return data


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """递归合并两个映射，``override`` 优先；dict 深合并，其余类型直接覆盖。"""
    merged: Dict[str, Any] = {key: copy.deepcopy(value) for key, value in base.items()}
    for key, value in override.items():
        if key in merged and isinstance(merged[key], Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def expand_env(value: Any) -> Any:
    """递归展开字符串中的 ``${VAR}`` / ``${VAR:-default}`` 占位符。"""
    if isinstance(value, str):

        def _replace(match: "re.Match[str]") -> str:
            name, default = match.group(1), match.group(2)
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            raise ConfigError(f"环境变量未定义且无默认值: ${{{name}}}")

        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, Mapping):
        return {key: expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_env(item) for item in value]
    return value


# --------------------------------------------------------------------------- #
# 点号路径访问
# --------------------------------------------------------------------------- #
def get_by_path(
    data: Mapping[str, Any], dotted: str, default: Any = _MISSING
) -> Any:
    """按 ``"a.b.c"`` 取嵌套值；缺失时返回 default，未给 default 则抛错。

    列表下标也支持：``"items.0.name"``。
    """
    current: Any = data
    for part in dotted.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        elif isinstance(current, Sequence) and not isinstance(current, (str, bytes)):
            try:
                current = current[int(part)]
            except (ValueError, IndexError):
                current = _MISSING
        else:
            current = _MISSING
        if current is _MISSING:
            break
    if current is _MISSING:
        if default is _MISSING:
            raise ConfigError(f"配置项不存在: {dotted}")
        return default
    return current


def set_by_path(data: MutableMapping[str, Any], dotted: str, value: Any) -> None:
    """按点号路径写入，缺失的中间层自动创建为 dict。"""
    parts = dotted.split(".")
    current: MutableMapping[str, Any] = data
    for part in parts[:-1]:
        nxt = current.get(part)
        if not isinstance(nxt, MutableMapping):
            nxt = {}
            current[part] = nxt
        current = nxt  # type: ignore[assignment]
    current[parts[-1]] = value


def apply_overrides(
    data: MutableMapping[str, Any], overrides: Optional[Mapping[str, Any]] = None
) -> MutableMapping[str, Any]:
    """把 ``{"train.lr": 1e-4}`` 形式的覆盖应用到嵌套字典上（原地修改并返回）。"""
    if not overrides:
        return data
    for key, value in overrides.items():
        set_by_path(data, key, value)
    return data


def resolve_path(path: Union[str, Path], root: Optional[Union[str, Path]] = None) -> Path:
    """相对路径按项目根目录解析为绝对路径；绝对路径原样返回。"""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    base = Path(root) if root is not None else PROJECT_ROOT
    return (base / candidate).resolve()


# --------------------------------------------------------------------------- #
# Config 容器
# --------------------------------------------------------------------------- #
class Config(MutableMapping[str, Any]):
    """薄包装的映射容器：支持 ``cfg.train.lr`` 与 ``cfg["train"]["lr"]`` 两种访问。

    嵌套的 dict 会被包装成 ``Config``，列表内的 dict 保持原样（避免列表下标赋值时的歧义）。
    """

    __slots__ = ("_data", "_path", "_root")

    def __init__(
        self,
        data: Optional[Mapping[str, Any]] = None,
        path: Optional[Path] = None,
        root: Optional[Path] = None,
    ) -> None:
        self._data: Dict[str, Any] = {}
        self._path = Path(path).resolve() if path is not None else None
        self._root = Path(root).resolve() if root is not None else PROJECT_ROOT
        for key, value in (data or {}).items():
            self._data[str(key)] = self._wrap(value)

    # -- 包装 ------------------------------------------------------------- #
    def _wrap(self, value: Any) -> Any:
        if isinstance(value, Config):
            return value
        if isinstance(value, Mapping):
            return Config(value, path=self._path, root=self._root)
        if isinstance(value, list):
            return [self._wrap(item) for item in value]
        return value

    # -- 元信息 ----------------------------------------------------------- #
    @property
    def source_path(self) -> Optional[Path]:
        """该配置来自哪个 YAML 文件（内存构造的配置为 None）。"""
        return self._path

    @property
    def root(self) -> Path:
        """解析相对路径时使用的根目录。"""
        return self._root

    # -- 映射协议 --------------------------------------------------------- #
    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._data[key] = self._wrap(value)

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._data[name]
        except KeyError as exc:
            raise AttributeError(
                f"配置中没有键 {name!r}（可用键: {sorted(self._data)}）"
            ) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        if name in Config.__slots__:
            object.__setattr__(self, name, value)
        else:
            self._data[name] = self._wrap(value)

    def __repr__(self) -> str:
        return f"Config({self._data!r})"

    # -- 便捷方法 --------------------------------------------------------- #
    def get_path(self, dotted: str, default: Any = _MISSING) -> Any:
        """点号取值，支持默认值。"""
        return get_by_path(self._data, dotted, default)

    def require(self, dotted: str) -> Any:
        """点号取值，缺失即抛 ``ConfigError``（用于必需参数）。"""
        return get_by_path(self._data, dotted)

    def resolve(self, dotted: str, default: Any = _MISSING) -> Path:
        """取路径型配置项并解析为绝对路径。"""
        value = get_by_path(self._data, dotted, default)
        if value is None or value is _MISSING:
            raise ConfigError(f"路径型配置项缺失: {dotted}")
        return resolve_path(str(value), self._root)

    def to_dict(self) -> Dict[str, Any]:
        """递归导出为普通 dict（去掉 Config 包装）。"""
        return {key: _to_plain(value) for key, value in self._data.items()}

    def clone(self) -> "Config":
        """深拷贝一份配置，避免实验间互相污染。"""
        return Config(copy.deepcopy(self.to_dict()), path=self._path, root=self._root)

    def merged(self, overrides: Mapping[str, Any]) -> "Config":
        """返回合并后的新配置（不修改自身）。"""
        return Config(
            deep_merge(self.to_dict(), overrides), path=self._path, root=self._root
        )


# --------------------------------------------------------------------------- #
# 加载入口
# --------------------------------------------------------------------------- #
def load_config(
    path: Union[str, Path],
    overrides: Optional[Mapping[str, Any]] = None,
    root: Optional[Union[str, Path]] = None,
    _seen: Optional[Sequence[Path]] = None,
) -> Config:
    """加载 YAML 配置，处理 ``_inherit_`` 继承、环境变量与点号覆盖。

    Parameters
    ----------
    path:
        YAML 文件路径（相对路径按当前工作目录解析）。
    overrides:
        ``{"train.lr": 1e-4}`` 形式的覆盖项，命令行 ``--set`` 最终落到这里。
    root:
        解析配置内相对路径的根目录，默认 ``PROJECT_ROOT``。
    """
    config_path = Path(path).expanduser().resolve()
    seen = list(_seen or [])
    if config_path in seen:
        chain = " -> ".join(str(item.name) for item in seen + [config_path])
        raise ConfigError(f"配置继承出现环: {chain}")
    seen.append(config_path)

    raw = load_yaml(config_path)
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ConfigError(f"配置文件顶层必须是映射: {config_path}")

    raw = dict(raw)
    parents = raw.pop("_inherit_", None)
    merged: Dict[str, Any] = {}
    if parents:
        if isinstance(parents, (str, Path)):
            parents = [parents]
        if not isinstance(parents, (list, tuple)):
            raise ConfigError(f"_inherit_ 必须是字符串或列表: {config_path}")
        for parent in parents:
            parent_path = Path(str(parent))
            if not parent_path.is_absolute():
                parent_path = (config_path.parent / parent_path).resolve()
            base = load_config(parent_path, root=root, _seen=seen)
            merged = deep_merge(merged, base.to_dict())
    merged = deep_merge(merged, raw)
    merged = expand_env(merged)
    apply_overrides(merged, overrides)
    return Config(merged, path=config_path, root=root)  # type: ignore[arg-type]
