"""FoodLens 代码审查脚本（只读检查，不改工程）。"""
from __future__ import annotations

import ast
import io
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\12992\Desktop\2026-2\神经网络与深度学习\FoodLens")
sys.path.insert(0, str(ROOT))
OUT = io.StringIO()


def w(line: str = "") -> None:
    OUT.write(line + "\n")


PY_FILES = sorted(
    p for p in ROOT.rglob("*.py")
    if "__pycache__" not in p.parts and ".git" not in p.parts
)
w(f"# Python 文件数: {len(PY_FILES)}")

# ---------------------------------------------------------------- 1) 导入解析
def module_name(path: Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def resolve_relative(mod: str, level: int, name: str | None, is_pkg: bool) -> str:
    base = mod.split(".")
    if is_pkg:
        pass
    else:
        base = base[:-1]
    up = level - 1
    if up:
        base = base[: len(base) - up] if up <= len(base) else []
    target = ".".join([p for p in base if p])
    if name:
        target = f"{target}.{name}" if target else name
    return target


graph: dict[str, set[str]] = {}
parse_errors = []
for path in PY_FILES:
    mod = module_name(path)
    is_pkg = path.name == "__init__.py"
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as exc:
        parse_errors.append((path, exc))
        continue
    deps: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                deps.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = resolve_relative(mod, node.level, node.module, is_pkg)
            else:
                base = node.module or ""
            deps.add(base)
            for alias in node.names:
                deps.add(f"{base}.{alias.name}")
    graph[mod] = deps

w(f"# 语法错误: {len(parse_errors)}")
for path, exc in parse_errors:
    w(f"  {path.relative_to(ROOT)} -> {exc}")

local_mods = set(graph)
unknown_roots = sorted({d.split(".")[0] for deps in graph.values() for d in deps
                        if d and d.split(".")[0] not in {"src", "models", "tests", "conftest", "scripts"}})
w(f"# 顶层依赖（外部包）: {unknown_roots}")

# 只保留工程内部的边
internal: dict[str, set[str]] = {}
for mod, deps in graph.items():
    edges = set()
    for dep in deps:
        parts = dep.split(".")
        for i in range(len(parts), 0, -1):
            candidate = ".".join(parts[:i])
            if candidate in local_mods and candidate != mod:
                edges.add(candidate)
                break
    internal[mod] = edges

# 环检测（DFS 三色）
WHITE, GRAY, BLACK = 0, 1, 2
color = {m: WHITE for m in internal}
cycles: list[list[str]] = []
stack: list[str] = []


def dfs(node: str) -> None:
    color[node] = GRAY
    stack.append(node)
    for nb in sorted(internal.get(node, ())):
        if color.get(nb, BLACK) == GRAY:
            idx = stack.index(nb)
            cycles.append(stack[idx:] + [nb])
        elif color.get(nb, BLACK) == WHITE:
            dfs(nb)
    stack.pop()
    color[node] = BLACK


for m in sorted(internal):
    if color[m] == WHITE:
        dfs(m)

w(f"# 循环依赖: {len(cycles)}")
for cyc in cycles:
    w("  " + " -> ".join(cyc))

# ---------------------------------------------------------------- 2) 硬编码路径
abs_patterns = [
    (re.compile(r"[A-Za-z]:\\\\"), "Windows 盘符路径"),
    (re.compile(r"[A-Za-z]:/"), "Windows 盘符路径(/)"),
    (re.compile(r"[\"']/(mnt|home|root|data|opt)/"), "Linux 绝对路径"),
    (re.compile(r"C:\\\\Users"), "本机用户路径"),
    (re.compile(r"\\\\Users\\\\"), "UNC/用户路径"),
]
hits = []
for path in PY_FILES + sorted((ROOT / "configs").rglob("*.yaml")):
    text = path.read_text(encoding="utf-8")
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        for pattern, label in abs_patterns:
            if pattern.search(line):
                hits.append((path.relative_to(ROOT), lineno, label, stripped[:110]))
w(f"# 硬编码绝对路径: {len(hits)}")
for rel, lineno, label, snippet in hits:
    w(f"  {rel}:{lineno} [{label}] {snippet}")

# ---------------------------------------------------------------- 3) 空函数 / __all__ 不一致
empty = []
all_mismatch = []
for path in PY_FILES:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    defined |= {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    # 带类型注解的模块级常量（ast.AnnAssign）与导入名也算"已定义"
    defined |= {
        n.target.id
        for n in ast.walk(tree)
        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
    }
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                defined.add(alias.asname or alias.name.split(".")[0])
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = [n for n in node.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))]
            if not body or (len(body) == 1 and isinstance(body[0], ast.Pass)):
                empty.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.name}()")
            elif len(body) == 1 and isinstance(body[0], ast.Raise):
                empty.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.name}() 只抛异常（有意：NotImplemented）")
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            names = [e.value for e in node.value.elts if isinstance(e, ast.Constant)]
            missing = [n for n in names if n not in defined]
            if missing:
                all_mismatch.append(f"{path.relative_to(ROOT)}: __all__ 中 {missing} 未定义")
w(f"# 空函数: {len(empty)}")
for item in empty:
    w(f"  {item}")
w(f"# __all__ 与实际定义不一致: {len(all_mismatch)}")
for item in all_mismatch:
    w(f"  {item}")

# ---------------------------------------------------------------- 4) 重复逻辑：同名函数/常量
names: dict[str, list[str]] = {}
for path in PY_FILES:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.setdefault(node.name, []).append(str(path.relative_to(ROOT)))
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id.isupper():
                    names.setdefault(t.id, []).append(str(path.relative_to(ROOT)))
dup = {k: v for k, v in names.items() if len(v) > 1 and not k.startswith("__")}
w(f"# 重名定义（可能重复实现）: {len(dup)}")
for k, v in sorted(dup.items()):
    w(f"  {k}: {v}")

# ---------------------------------------------------------------- 5) 模型接口一致性
w("\n# 模型接口一致性")
from models.caption.resnet_gru import ResNetGRUCaptioner
from models.caption.resnet_transformer import ResNetTransformerCaptioner
from models.caption.vit_transformer import ViTTransformerCaptioner
import inspect

for cls in (ResNetGRUCaptioner, ResNetTransformerCaptioner, ViTTransformerCaptioner):
    sig_f = str(inspect.signature(cls.forward))
    sig_g = str(inspect.signature(cls.generate))
    has_from_cfg = hasattr(cls, "from_config")
    w(f"  {cls.__name__}: forward{sig_f} | generate{sig_g} | from_config={has_from_cfg}")
w(f"  CNNMultiTaskNutrition: {str(inspect.signature(__import__('models.nutrition.cnn_multitask', fromlist=['x']).CNNMultiTaskNutrition.forward))}")

# ---------------------------------------------------------------- 6) 输出
report = OUT.getvalue()
Path(r"C:\Users\12992\Desktop\2026-2\神经网络与深度学习\work\_review.txt").write_text(report, encoding="utf-8")
print(report[:200])
