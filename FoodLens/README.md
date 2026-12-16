# FoodLens

面向食物图像的多任务描述生成与营养结构化解析（神经网络与深度学习课程设计）。

单张 RGB 食物图像 → 两件事：**一句英文描述**（任务一，50 分）与 **一份结构化膳食记录 JSON**（任务二，30 分）。
选做部分为 LLM-as-Judge 一致性分析与单张 RGB 营养估计。

> 本仓库是**工程实现 + 实验记录**：三条线（任务一、任务二模型 I、模型 II）均已训练并完成测试集一次性评测，
> 数字与 `FoodLens_*进展报告_*.md` 一致；选做②（LLM-as-Judge）与选做③ 第一层（单图营养估计两臂 S/M）
> 均已完成（结论见仓库根 `选做2_LLM_Judge_结题章节.md`、`选做3_单图营养估计_结题章节.md`）。
> 数据集、图像、权重未入库（体积原因），放回原路径即可复现；交付权重的推理命令见 §7。

---

## 1. 技术路线

### 任务一：图像描述（三种结构，两条单变量对照边）

| 编号 | 视觉编码器 | 编码器输出 | 解码器 |
|---|---|---|---|
| A | ResNet-101 @224 | 7×7×2048 → 49 token | 加性注意力 + 单层 GRU |
| B1 | ResNet-101 @224 | 49 token | Transformer 解码器（4 层） |
| B2 | ViT-B/16 @224 | 196 patch token（768 维） | Transformer 解码器（4 层） |

* **A→B1 只换解码器**（E1），**B1→B2 只换编码器**（E2），其余超参完全一致；
* 指标：BLEU-4 / ROUGE-L / CIDEr-D / SPICE。Food-500 Cap 每图仅 1 句参考，
  故以 SPICE 为主、CIDEr-D 为辅，结果表必须标注 `num_references = 1`。

### 任务二：结构化营养预测（两条范式对照）

* **模型 I**：CNN 三分支判别式预测（本课题主路线）
  * ① 食材识别：158 类多标签，**负样本按 `visible_item_mass_coverage` 分级可信度 + 未知标签掩码**；
  * ② 逐食材重量：158 维 log1p，**只对已列出的项计算损失**；
  * ③ 营养与总重：5 维（总重、热量、蛋白、脂肪、碳水），总重项**默认不按 coverage 加权**；
  * JSON 由代码拼装 → Schema 合法率 100%（构造保证）。
* **模型 II**：Qwen2-VL-2B-Instruct + LoRA（视觉塔冻结，只挂语言侧），生成 JSON 后经五级校验。

核心数据事实（由 `scripts/audit_data.py` 实测可复现）：

| 事实 | 数值 | 对建模的影响 |
|---|---|---|
| 逐食材重量是否有真值 | 11,911 项全部有 `weight_g` | 分支②可做监督 |
| Σ食材重量 = 总重量 | 仅 45.6% 的样本 | 两者不可互相替代 |
| coverage 中位 / 最小 | 0.989 / 0.074 | 约一半样本食材列表不完整 |
| 类别数（全 / 训练 / 验证 / 测试） | 158 / 151 / 100 / 118 | macro-F1 必须分组报告 |
| macro 主口径 | 109 类（测试出现 ∩ 训练 ≥5 次） | 覆盖测试集 98.8% 的标注项 |

---

## 2. 目录结构

```
FoodLens/
├── configs/
│   ├── data/            nutrition5k.yaml, food500.yaml     # 路径 + 字段映射 + 变换
│   ├── caption/         resnet_gru.yaml, resnet_transformer.yaml, vit_transformer.yaml
│   ├── nutrition/       cnn_multitask.yaml                 # 模型 I + 损失 + 训练
│   │                    nutrition_only.yaml, ingredient_nutrition.yaml  # 选做③ 两臂（S / M）
│   ├── vlm/             qwen2vl_lora.yaml                  # 模型 II + M0 + 生成
│   └── experiment/      baseline.yaml, ablation.yaml        # 运行清单 / 消融矩阵
├── data/
│   ├── raw/             food500/, nutrition5k/              # 原始数据（不入库）
│   ├── processed/       food500/, nutrition5k/              # 规范化清单（prepare_data 生成）
│   └── metadata/        label_map.json, food500_vocab.json  # 类别映射与词表（生成物）
├── models/
│   ├── caption/         encoder.py, attention.py, gru_decoder.py,
│   │                    transformer_decoder.py, resnet_gru.py,
│   │                    resnet_transformer.py, vit_transformer.py
│   ├── nutrition/       backbone.py, ingredient_head.py, weight_head.py,
│   │                    nutrition_head.py, cnn_multitask.py, nutrition_arms.py
│   └── vlm/             qwen_loader.py, lora_trainer.py, json_generator.py
├── src/
│   ├── data/            food500_dataset.py, nutrition5k_dataset.py, transforms.py,
│   │                    label_mapping.py, data_audit.py
│   ├── training/        trainer.py, losses.py, optimizer.py, checkpoint.py
│   ├── evaluation/      caption_metrics.py, classification_metrics.py,
│   │                    regression_metrics.py, json_metrics.py, pipelines.py
│   └── utils/           seed.py, logger.py, config.py, device.py, cli.py
├── scripts/             14 个入口（见 §4）
├── tests/               8 个测试文件 + conftest.py（不依赖数据集与 GPU）
├── checkpoints/         caption/ nutrition/ vlm/（不入库）
├── logs/  results/      日志与结果（不入库）
├── docs/                待确认事项、设计说明
├── requirements.txt  README.md  .gitignore  .env.example
```

`src/evaluation/pipelines.py` 与 `src/utils/cli.py` 不在最初的文件清单里，是为消除重复而加的：
前者集中"模型→loader→指标"的推理评测链路，后者集中 10 个脚本共用的参数/日志/设备准备。

---

## 3. 环境配置

### 3.1 本地（Windows + VS Code）

目标 Python 3.10 / 3.11。本机用 conda 环境 `py_enviroment`（Python 3.9.23 + torch 2.8.0+cu126）验证通过，
代码全部带 `from __future__ import annotations`，3.9 亦可运行。

```bash
# 1) 依赖（torch/torchvision 建议用平台镜像或官方命令装，不要混装 CPU/CUDA 版）
pip install -r requirements.txt

# 2) 环境自检（会检查依赖、设备、Java、全部 YAML、数据文件、目录可写）
python scripts/check_environment.py

# 3) 测试（不需要数据集与 GPU）
pytest -q
```

### 3.2 矩池云（Ubuntu + RTX 4090 24 GB）

```bash
# 网盘持久化：代码、数据、checkpoint、日志、结果全部放 /mnt/foodlens
export FOODLENS_CHECKPOINTS=/mnt/foodlens/checkpoints
export FOODLENS_LOGS=/mnt/foodlens/logs
export FOODLENS_RESULTS=/mnt/foodlens/results
export FOODLENS_N5K_ANNOTATIONS=/mnt/foodlens/data/nutrition5k/annotations
export FOODLENS_N5K_IMAGES=/mnt/foodlens/data/nutrition5k/images
export FOODLENS_QWEN_PATH=/mnt/foodlens/models/Qwen2-VL-2B-Instruct
export HF_HOME=/mnt/foodlens/hf_cache

git clone <repo> && cd FoodLens
pip install -r requirements.txt
python scripts/check_environment.py
```

**纪律**（对应开题报告第 6 章）：

1. 实例本地目录（`/home`、`/root`）释放即清空，**只有 `/mnt` 保留**；
2. 每 200 步存 `last.pt`，脚本 `--resume` 支持断点续训（含 RNG 状态）；
3. 下机前确认 `checkpoint / log / metrics` 三类产物存在且非空；
4. 不用"保存环境"功能备份数据——那是系统盘快照，不是数据备份；
5. 权重与数据集都不入库（见 `.gitignore`）。

### 3.3 数据集就位

本地已核实的 Nutrition5k 学生版布局（无需下载）：

```
<工作区>/annotations/annotations/{train,val,test}.jsonl   # 2338 / 414 / 506
<工作区>/images/images/{train,val,test}/*.png             # 3,258 张
```

`configs/data/nutrition5k.yaml` 默认指向 `../annotations/annotations` 与 `../images`（相对 `FoodLens/`），
标注里的 `image` 字段形如 `images/train/dish_x.png`，相对 `image_root` 解析。

Food-500 Cap 需要另行获取（图像来自 ISIA Food-500），字段映射见 `docs/data_pending_questions.md`。

---

## 4. 训练与评测命令

### 4.1 数据准备与审计（先做，不要跳过）

```bash
# 构建 158 类映射 + 规范化清单 + 类频（生成 data/metadata/label_map.json）
python scripts/prepare_data.py --config configs/data/nutrition5k.yaml

# 全量审计三个划分，输出 results/data_audit/<时间戳>/*.md|json
python scripts/audit_data.py --config configs/data/nutrition5k.yaml
```

### 4.2 任务一

```bash
python scripts/train_caption.py --config configs/caption/resnet_gru.yaml
python scripts/train_caption.py --config configs/caption/resnet_transformer.yaml --set seed=1
python scripts/train_caption.py --config configs/caption/vit_transformer.yaml

# 测试集评测（只跑一次）
python scripts/evaluate_caption.py --config configs/caption/resnet_gru.yaml \
    --checkpoint checkpoints/caption/resnet_gru/best.pt --split test --beam-size 3
```

### 4.3 任务二：模型 I

```bash
python scripts/train_nutrition.py --config configs/nutrition/cnn_multitask.yaml

# 消融臂（只改一个开关，不改代码）
python scripts/train_nutrition.py --config configs/nutrition/cnn_multitask.yaml \
    --set loss.neg_weight_mode=all_negative --name E8_A0
python scripts/train_nutrition.py --config configs/nutrition/cnn_multitask.yaml \
    --set loss.coverage_weighted_total=true --name E7_weighted

# 评测：阈值必须来自验证集
python scripts/evaluate_nutrition.py --config configs/nutrition/cnn_multitask.yaml \
    --checkpoint checkpoints/nutrition/cnn_multitask/best.pt --split test --threshold 0.35
```

### 4.4 任务二：模型 II（云端）

```bash
# M0 显存验证（必做前置，未跑不许全量训练）
python scripts/train_qwen2vl.py --config configs/vlm/qwen2vl_lora.yaml --probe

# 正式训练（LoRA adapter 落 /mnt）
python scripts/train_qwen2vl.py --config configs/vlm/qwen2vl_lora.yaml

# 评测：解析成功率 / JSON 合法率 / F1 / MAE / 幻觉率
python scripts/evaluate_qwen2vl.py --config configs/vlm/qwen2vl_lora.yaml \
    --adapter checkpoints/vlm/qwen2vl_lora/adapter_epoch2 --split test
```

### 4.5 单图推理

```bash
python scripts/predict.py --task nutrition --config configs/nutrition/cnn_multitask.yaml \
    --checkpoint checkpoints/nutrition/cnn_multitask/best.pt --image path/to/food.jpg \
    --out results/predict/one.json
```

交付包里的 `checkpoints_light/*_model_state.pt`（裸 state_dict）可直接作为 `--checkpoint`，
实测命令见 §7。

### 4.6 选做③：单图营养估计两臂（S / M）

```bash
# 臂 S：仅 5 维营养回归（ResNet-101 骨干 + 营养头）
python scripts/train_nutrition_arm.py --config configs/nutrition/nutrition_only.yaml --name S_s42
# 臂 M：食材识别 + 营养回归两头（主对照臂）
python scripts/train_nutrition_arm.py --config configs/nutrition/ingredient_nutrition.yaml --name M_s42

# 冻结后评测（测试集只评一次；臂 S 无分类头，--threshold 对它不起作用）
python scripts/evaluate_nutrition_arm.py --config configs/nutrition/nutrition_only.yaml \
    --checkpoint checkpoints/nutrition/nutrition_only/best.pt --split test --name S_test_s42
python scripts/evaluate_nutrition_arm.py --config configs/nutrition/ingredient_nutrition.yaml \
    --checkpoint checkpoints/nutrition/ingredient_nutrition/best.pt --split test \
    --threshold <验证集评测 threshold> --name M_test_s42
```

ImageNet 预训练权重由 torchvision 缓存到 `TORCH_HOME`（本机指向 `<工作区>/weights/torch_cache`）；
训练期监控量为 `nutrition_mae_index`（5 目标原空间 MAE 各自除以训练集均值的平均，越小越好），
两臂同一监控量保证模型选择口径一致。

### 4.7 测试

```bash
pytest -q                                  # 全部
pytest tests/test_models.py -q             # 只测模型
pytest -q -k "json"                        # 按关键字
```

测试用**明确标注的合成数据**（纯色小图 + 手写 JSON），验证的是标签语义与张量契约，
不代表任何实验结果；模型测试一律 `pretrained=False`，不下载权重。

---

## 5. 关键实现约定

| 约定 | 原因 |
|---|---|
| 标签取值 `1 / 0 / -1` | `-1` 是"未知"，必须与"观测到未出现"（0）分开，否则低覆盖样本的复合菜会被训练成"什么都没有" |
| 字段名全部来自 YAML | 换数据版本只改配置；字段对不上时错误信息会列出实际键名 |
| 路径一律相对项目根目录 | 本地与云端共用代码，靠环境变量切换根目录 |
| JSON 由代码拼装（模型 I） | Schema 合法是构造保证，不需要模型学会语法 |
| `Σ食材重量 ≠ 总重` 只记录不报错 | 数据中 54.4% 的样本本就不相等（Σ与总重是两次独立测量） |
| 测试集只在最终评测使用一次 | 避免测试集调参；`--search-threshold` 明确拒绝在 test 上搜索 |

---

## 6. 当前状态

**已完成（可运行、有测试覆盖）**

- 配置系统：继承、点号覆盖、环境变量展开、路径解析、`--set` 命令行覆盖；
- 数据层：两份数据集的**可配置字段映射**读取、158 类映射与规范化、同名聚合、
  coverage→负样本可信度三段式、审计脚本（字段齐全率/重量分布/Σ与总重/coverage 分桶/类别覆盖）；
- 模型：结构 A / B1 / B2 完整前向与贪心/束搜索推理；模型 I 三分支 + JSON 拼装；模型 II 的加载/LoRA/生成封装；
- 训练：通用 Trainer（AMP、梯度累积、裁剪、早停、按步存盘、断点恢复含 RNG）、三分支损失（三种负样本模式 + coverage 加权开关）、优化器/调度器；
- 评测：纯 Python BLEU-4 / ROUGE-L / CIDEr-D、多口径 F1（109/118/未见类）、
  分桶与分层回归误差、朴素基线对照、JSON 五级校验与幻觉率；
- 选做③ 两臂：`NutritionOnlyModel`（臂 S，单任务营养回归）与 `IngredientNutritionModel`（臂 M，食材+营养两头）、
  `NutritionRegressionLoss` / `IngredientNutritionLoss`、`evaluate_nutrition_arm`（5 目标回归 + 常数基线 + 分桶/分层 + 诊断 F1）、
  两臂训练/评测入口（`train_nutrition_arm.py` / `evaluate_nutrition_arm.py`）与 2 份 YAML；
  任务二的 `regression_report` 抽出与两臂共用同一公式；
- 工程：14 个入口脚本、**141 项单测**、环境自检、`.gitignore`、`.env.example`、文档。

**质量基线（2026-11-11 代码审查，2026-12-16 复测）**

| 检查 | 结果 |
|---|---|
| `pytest -q` | 141 passed，0 warning（新增 2 项 raw state_dict 测试 + 8 项选做③ 测试） |
| 全模块 import | 41 个模块 0 失败；`compileall` 无语法错误 |
| YAML 加载 | 9/9 通过（含 `_inherit_` 与环境变量展开） |
| 循环依赖 | 0（AST 导入图检测） |
| `__all__` 与实现不一致 | 0 |
| 空函数 / 无实际功能的定义 | 0 |
| 未使用导入 | 0 |
| 硬编码绝对路径 | 仅 `tests/test_config.py` 里 2 处 `/mnt/...`（用于断言环境变量展开，非工程代码） |
| 环境自检 | OK 26 / WARN 5 / FAIL 0 |

**未完成 / 已知不足**

- 模型 II 的 QLoRA 臂未收敛（micro-F1 ≈ 0.09）：已定位为训练阶段没有条件化到图像，不是推理量化的问题；
  当前最强假设是冻结的视觉塔被一并量化到 4-bit，缺 `llm_int8_skip_modules=["visual"]` 的对照实验；
- 未见类（bread / pilaf / tuna salad）召回恒为 0——闭集 158 类的直接后果，作为边界结论报告；
- SPICE 依赖 Java 与 `spice-1.0.jar`（`--set eval.spice_jar=...` 指定）；缺 jar 时 `SpiceScorer` 明确报错，
  不会静默返回 0；离线环境把 `eval.metrics` 里的 SPICE 去掉即可；
- 模型 II 的 vlm 推理需要本机已有 Qwen2-VL-2B 基座（约 4.4 GB，默认 HF 缓存里没有）；
- 未跑的实验：E3（448 分辨率，入口见 `configs/experiment/ablation.yaml`）、E5（生成式对照）、
  模型 I v2（P1 项数过预测 / P2 Σ 重量与总重的一致性），均为可裁剪项；
- 选做③ 第二层（相对深度第 4 通道）与第三层（餐盘尺度几何体积）**未做**：按开题属探索层，
  第一层（单图营养估计两臂）已给出结论（食材监督没有正迁移），时间让给结题材料；选做③ 为单种子（seed 42）。

---

## 7. 单图推理与交付权重

交付包 `checkpoints_light/*_model_state.pt` 是**裸 state_dict**（`torch.save(model.state_dict())` 的产物，
键就是参数名，没有 `model_state` 外壳），`load_checkpoint` 已支持直接读；训练产出的 `best.pt` 仍走原路径。
`predict.py` 用公共 `build_parser`，所以 `--set / --device / --seed` 都可用。

```bash
# 任务一：ViT-B/16 冻结编码器 + Transformer（交付权重）
python scripts/predict.py --task caption \
    --config configs/caption/vit_transformer.yaml \
    --set model.encoder.pretrained=false \
    --checkpoint ../FoodLens_交付_20261117/checkpoints_light/B2f_vit_frozen_model_state.pt \
    --image ../FoodLens/data/raw/food500/images/test/Lentil_soup/Lentil_soup_0091.jpg \
    --device cpu
# → a bowl of squash soup with sour cream and paprika（测试集第 1 条，与评测记录一致）

# 任务二模型 I：A3 臂（τ=0.20 来自验证集）
python scripts/predict.py --task nutrition \
    --config configs/nutrition/cnn_multitask.yaml \
    --set model.backbone.pretrained=false --threshold 0.2 \
    --checkpoint ../FoodLens_任务二交付/checkpoints_light/E8_A3_s42_model_state.pt \
    --image ../images/images/test/dish_1556575327.png --device cpu
# → items 5 项 / total_weight_g 240.2 / total_calories_kcal 98.9
```

`--set model.*.pretrained=false` 只在**本机没有 torchvision 预训练缓存**时需要（构造模型时不联网下载）；
随后整网权重会被 checkpoint 覆盖，输出不受影响。缓存存在时省掉这一项即可。

---

## 8. 待确认事项

见 [`docs/data_pending_questions.md`](docs/data_pending_questions.md)；
关键设计取舍见 [`docs/design_notes.md`](docs/design_notes.md)。
