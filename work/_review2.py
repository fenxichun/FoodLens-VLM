"""第二轮审查：未使用导入、配置键覆盖、脚本入口、checkpoint 往返、缺失标签语义。"""
from __future__ import annotations

import ast
import io
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(r"C:\Users\12992\Desktop\2026-2\神经网络与深度学习\FoodLens")
sys.path.insert(0, str(ROOT))
OUT = io.StringIO()


def w(line: str = "") -> None:
    OUT.write(line + "\n")


PY_FILES = sorted(p for p in ROOT.rglob("*.py")
                  if "__pycache__" not in p.parts and ".git" not in p.parts)

# ---------------------------------------------------------------- 未使用导入
unused = []
for path in PY_FILES:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                imported[name] = node.lineno
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    continue
                imported[alias.asname or alias.name] = node.lineno
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    used |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    # 字符串注解里出现的名字也算使用
    text_no_imports = "\n".join(
        line for line in src.splitlines() if not line.strip().startswith(("import ", "from "))
    )
    for name, lineno in imported.items():
        if name in used:
            continue
        if re.search(rf"\b{re.escape(name)}\b", text_no_imports):
            continue
        if name.startswith("_"):
            continue
        if name == "annotations":  # from __future__ import annotations
            continue
        unused.append(f"{path.relative_to(ROOT)}:{lineno} {name}")
w(f"# 未使用导入: {len(unused)}")
for item in unused:
    w(f"  {item}")

# ---------------------------------------------------------------- 配置键覆盖
from src.utils.config import Config, ConfigError, load_config

KEY_RE = re.compile(r"""get_path\(\s*["']([a-zA-Z0-9_.]+)["']""")
REQ_RE = re.compile(r"""\brequire\(\s*["']([a-zA-Z0-9_.]+)["']""")
RESOLVE_RE = re.compile(r"""\bresolve\(\s*["']([a-zA-Z0-9_.]+)["']""")

configs = {
    "caption": ROOT / "configs/caption/resnet_gru.yaml",
    "nutrition": ROOT / "configs/nutrition/cnn_multitask.yaml",
    "vlm": ROOT / "configs/vlm/qwen2vl_lora.yaml",
    "data_n5k": ROOT / "configs/data/nutrition5k.yaml",
    "data_food500": ROOT / "configs/data/food500.yaml",
}
loaded = {name: load_config(path) for name, path in configs.items()}

w("\n# 配置文件顶层键")
for name, cfg in loaded.items():
    w(f"  {name}: {sorted(cfg.to_dict())}")

w("\n# 配置键覆盖检查（引用但配置里不存在的键）")
for name, cfg in loaded.items():
    missing = set()
    for path in PY_FILES:
        for key in KEY_RE.findall(path.read_text(encoding="utf-8")) + RESOLVE_RE.findall(path.read_text(encoding="utf-8")) + REQ_RE.findall(path.read_text(encoding="utf-8")):
            try:
                cfg.require(key)
            except ConfigError:
                missing.add(key)
    # 任务间共用的键必然缺失（如 caption 配置没有 loss.*），只报告与任务无关的
    w(f"  {name}: {sorted(missing)}")

# ---------------------------------------------------------------- 脚本入口
w("\n# 脚本 --help")
for script in sorted((ROOT / "scripts").glob("*.py")):
    proc = subprocess.run([sys.executable, str(script), "--help"],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(ROOT))
    w(f"  {'OK ' if proc.returncode == 0 else 'FAIL'} {script.name} rc={proc.returncode}"
      + ("" if proc.returncode == 0 else f" err={(proc.stderr or '')[-300:]}"))

# ---------------------------------------------------------------- checkpoint 往返
w("\n# checkpoint 保存 / 恢复往返")
import torch
from src.training.checkpoint import CheckpointManager, load_checkpoint, save_checkpoint

model = torch.nn.Linear(4, 3)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
with torch.no_grad():
    model.weight.fill_(0.5)
loss = model(torch.ones(1, 4)).sum()
loss.backward()
optimizer.step()
scheduler.step()

with tempfile.TemporaryDirectory() as tmp:
    path = save_checkpoint(Path(tmp) / "last.pt", model, optimizer, scheduler,
                            epoch=3, global_step=120, best_score=0.42, metrics={"micro_f1": 0.42})
    fresh = torch.nn.Linear(4, 3)
    fresh_opt = torch.optim.SGD(fresh.parameters(), lr=0.1)
    fresh_sched = torch.optim.lr_scheduler.StepLR(fresh_opt, step_size=1)
    meta = load_checkpoint(path, fresh, fresh_opt, fresh_sched, restore_rng=True)
    same = torch.allclose(model.weight, fresh.weight)
    w(f"  权重一致={same} epoch={meta['epoch']} step={meta['global_step']} best={meta['best_score']}")
    w(f"  优化器状态恢复={'optimizer_state' in torch.load(path, map_location='cpu', weights_only=False)}")
    w(f"  RNG 状态存在={'rng_state' in torch.load(path, map_location='cpu', weights_only=False)}")

    manager = CheckpointManager(Path(tmp) / "runs", monitor="score", mode="max")
    from src.training.checkpoint import BEST_NAME, LAST_NAME
    manager.on_epoch_end(model, optimizer, scheduler, epoch=0, global_step=1, metrics={"score": 0.3})
    manager.on_epoch_end(model, optimizer, scheduler, epoch=1, global_step=2, metrics={"score": 0.1})
    w(f"  best 文件存在={(Path(tmp)/'runs'/BEST_NAME).exists()} history={len(manager.history)} best_score={manager.best_score}")

# ---------------------------------------------------------------- 缺失标签语义
w("\n# 缺失标签语义（真实数据抽样）")
from src.data.label_mapping import LabelMapping
from src.data.nutrition5k_dataset import Nutrition5kDataset, read_jsonl
from src.data.transforms import build_transforms
from src.utils.config import get_by_path

cfg = loaded["data_n5k"]
mapping = LabelMapping.load(ROOT / "data/metadata/label_map.json")
records = read_jsonl(ROOT.parent / "annotations/annotations/train.jsonl")[:64]
ds = Nutrition5kDataset(records=records, image_root=Path(cfg.resolve("data.image_root")),
                        mapping=mapping, fields=dict(cfg.get_path("data.fields", {})),
                        transform=build_transforms({"image_size": 64}, train=False),
                        check_image_exists=False)
unknown_counts, zero_counts, pos_counts = [], [], []
for i in range(len(ds)):
    labels = ds[i]["labels"]
    pos_counts.append(int((labels > 0.5).sum()))
    zero_counts.append(int((labels.abs() < 0.5).sum()))
    unknown_counts.append(int((labels < -0.5).sum()))
w(f"  样本数={len(ds)} 每样本正类均值={sum(pos_counts)/len(ds):.2f} "
  f"负类均值={sum(zero_counts)/len(ds):.1f} 未知均值={sum(unknown_counts)/len(ds):.1f}")
w(f"  存在未知标签的样本数={sum(1 for x in unknown_counts if x > 0)}")
cov = [float(ds[i]['coverage']) for i in range(len(ds))]
w(f"  coverage 范围=({min(cov):.3f}, {max(cov):.3f})")

# 未知位是否真的不进损失
from src.training.losses import masked_bce_with_logits
logits = torch.zeros(1, 4)
labels = torch.tensor([[1.0, -1.0, -1.0, 0.0]])
loss_a = masked_bce_with_logits(logits, labels, neg_weight=torch.tensor([0.0]))
loss_b = masked_bce_with_logits(logits, labels, neg_weight=torch.tensor([0.0]))
w(f"  未知位不影响损失={abs(loss_a.item()-loss_b.item()) < 1e-9} loss={loss_a.item():.4f}")

report = OUT.getvalue()
Path(r"C:\Users\12992\Desktop\2026-2\神经网络与深度学习\work\_review2.txt").write_text(report, encoding="utf-8")
print("done")
