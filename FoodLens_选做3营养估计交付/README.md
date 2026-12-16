# FoodLens 选做③ 第一层交付快照：单张 RGB 图像营养估计（两臂）

> 生成时间：2026-12-16 22:18　｜　本目录只收**指标 JSON + 训练摘要 + 日志**（415.8 KB，可入库）；
> 权重不在此（`*.pt` 不入库，见下方「本地权重」）。

## 内容

| 路径 | 内容 |
|---|---|
| `results/evaluate_nutrition_arm/S_val_s42/val_metrics.json` | 臂 S（单任务营养回归）验证集指标（414 张） |
| `results/evaluate_nutrition_arm/S_test_s42/test_metrics.json` | 臂 S 测试集指标（506 张，一次性） |
| `results/evaluate_nutrition_arm/M_val_s42/val_metrics.json` | 臂 M（食材+营养两头）验证集指标 + 阈值搜索结果 |
| `results/evaluate_nutrition_arm/M_test_s42/test_metrics.json` | 臂 M 测试集指标（固定阈值 0.20，来自验证集） |
| `results/train_nutrition_arm/S_s42/train_summary.json` | 臂 S 训练摘要（30 epoch，best epoch 25，val 监控 0.4005） |
| `results/train_nutrition_arm/M_s42/train_summary.json` | 臂 M 训练摘要（18 epoch 早停，best epoch 11，val 监控 0.4026） |
| `logs/*.log` | 训练 / 验证 / 测试全程日志 |

## 测试集核心数字（原空间 MAE）

| 目标 | 常数基线 | 臂 S | 臂 M | 模型 I A1 | 模型 I A3 |
|---|---|---|---|---|---|
| 总重 (g) | 120.68 | 56.32 | 59.99 | 52.45 | 59.29 |
| 总热量 (kcal) | 167.59 | 70.90 | 73.25 | 77.64 | 75.77 |
| 蛋白质 (g) | 14.96 | 6.34 | 7.01 | 6.34 | 6.23 |
| 脂肪 (g) | 10.57 | 4.84 | 5.13 | 4.96 | 4.91 |
| 碳水 (g) | 13.73 | 6.81 | 7.79 | 6.92 | 6.85 |

完整对照表见工作区根 `选做3_营养估计_对照表.md`（由 `选做3_营养估计_汇总.py` 生成），
结论与局限见 `选做3_单图营养估计_结题章节.md`。

## 本地权重（未入库，留档）

| 路径 | 大小 |
|---|---|
| `FoodLens/checkpoints/nutrition/nutrition_only/{best.pt,last.pt}` | 525.1 MB × 2 |
| `FoodLens/checkpoints/nutrition/ingredient_nutrition/{best.pt,last.pt}` | 527.7 MB × 2 |
| `weights/torch_cache/hub/checkpoints/resnet101-63fe2227.pth`（ImageNet 预训练，`TORCH_HOME`） | 178.8 MB |

`best.pt` 含 `model_state`（可直接被 `load_checkpoint` 读取）与优化器状态；交付/发布时只带 `best.pt` 的 `model_state` 即可推理。

## 复现命令

```powershell
cd D:\2026-2\神经网络与深度学习\FoodLens
$env:TORCH_HOME = "D:\2026-2\神经网络与深度学习\weights\torch_cache"
& D:\anaconda\envs\py_enviroment\python.exe scripts/train_nutrition_arm.py --config configs/nutrition/nutrition_only.yaml --name S_s42
& D:\anaconda\envs\py_enviroment\python.exe scripts/train_nutrition_arm.py --config configs/nutrition/ingredient_nutrition.yaml --name M_s42
& D:\anaconda\envs\py_enviroment\python.exe scripts/evaluate_nutrition_arm.py --config configs/nutrition/nutrition_only.yaml --checkpoint checkpoints/nutrition/nutrition_only/best.pt --split test --name S_test_s42
& D:\anaconda\envs\py_enviroment\python.exe scripts/evaluate_nutrition_arm.py --config configs/nutrition/ingredient_nutrition.yaml --checkpoint checkpoints/nutrition/ingredient_nutrition/best.pt --split test --threshold 0.2 --name M_test_s42
& D:\anaconda\envs\py_enviroment\python.exe ..\选做3_营养估计_汇总.py
```
