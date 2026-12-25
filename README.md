# FoodLens —— 面向食物图像的多任务描述生成与营养结构化解析

> 课程项目「神经网络与深度学习」核心代码仓库。
> 输入单张 RGB 食物图像，同时完成两件事：**生成一句英文描述**（任务一）与 **输出符合 Schema 的结构化膳食记录 JSON**（任务二）；选做部分为 LLM-as-Judge 一致性分析与单图营养估计。

本仓库是精简版，只保留 **核心工程代码 + 两套数据的标注文件 + 本说明**。数据集图像、模型权重、实验交付快照、进展/结题报告与演示材料体积较大或无长期价值，仅在本地保留、不入库（见 §5）。

---

## 1. 目录结构

```
FoodLens/                              主工程：数据层 / 视觉层 / 任务层 / 评测层
├── configs/                           12 份 YAML：三种描述结构、模型 I、选做③两臂、LoRA、消融
├── src/                               数据集、变换、指标、训练器、配置与日志工具
├── models/                            三种描述结构、营养三分支、选做③两臂（S / M）、Qwen2-VL LoRA
├── scripts/                           14 个命令行入口：训练 / 评测 / 推理 / 数据准备 / 环境自检
├── tests/                             141 项单测（不依赖数据集与 GPU）
├── data/raw/food500/annotations/      Food-500 Cap 标注：train / val / test.jsonl（24,815 条）
├── data/metadata/food500_vocab.json   描述词表
├── checkpoints/ logs/ results/        训练产物目录骨架（.gitkeep）
├── requirements.txt                   依赖清单
└── .env.example                       环境变量模板（复制为 .env 后填写）
annotations/annotations/               Nutrition5k 标注：train / val / test.jsonl（3,258 条）
README.md                              本说明
```

**数据划分**：Food-500 Cap train 19,877 / val 1,000（从 train 切出）/ test 4,938（测试集只在最终阶段评测一次）；Nutrition5k 学生版 train 2,338 / val 414 / test 506。

---

## 2. 任务一：图像描述（三种结构，两条单变量对照边）

| 编号 | 视觉编码器 | 编码器输出 | 解码器 |
|---|---|---|---|
| A | ResNet-101 @224² | 7×7×2048 → 49 token | 加性注意力 + 单层 GRU |
| B1 | ResNet-101 @224² | 49 token | Transformer 解码器（4 层） |
| B2 | ViT-B/16 @224² | 196 patch token | Transformer 解码器（4 层） |

A→B1 只换解码器（E1），B1→B2 只换编码器（E2），其余超参完全一致。指标 BLEU-4 / ROUGE-L / CIDEr-D / SPICE；Food-500 Cap 每图仅 1 句参考，故以 SPICE 为主、CIDEr-D 为辅。

**测试集最终评测（4,938 张，一次性，beam=3，`num_references = 1`）**

| 结构 | CIDEr-D | SPICE | 备注 |
|---|---|---|---|
| A | 0.6907 | 0.1529 | ResNet 网格 + GRU |
| B1 | 0.6261 | 0.1482 | 只换解码器 → **负结果**（相对 −9.4%） |
| **B2-frozen** | **0.7302** | **0.1603** | ViT 冻结编码器 + Transformer，最优 |

核心结论：**增益来自编码器表示，不来自解码器**。更换更强的解码器是负收益；换成 ViT patch token 并在 ViT 上冻结编码器后 CIDEr-D 相对提升 +19.4%（验证集 0.6303 → 0.7528），相对 A 达 105.7%。

---

## 3. 任务二：结构化营养预测（两条范式对照）

**模型 I（判别式，主路线）**：ResNet-101 骨干 → 1×1 降维至 512 → 49 token → 三分支
① 158 类多标签食材识别（负样本按 coverage 分级加权 + 未知标签掩码）
② 158 维逐食材重量 log1p 回归（仅已列出项计损失）
③ 5 维营养与总重回归
JSON 由代码拼装，结构合法率由构造保证 100%。

**模型 II（生成式）**：Qwen2-VL-2B-Instruct + LoRA（视觉塔冻结，只挂语言侧 q/k/v/o + gate/up/down），生成 JSON 后经五级校验。

**同一测试集（506 张）对照**

| 维度 | 模型 I（A3 / A1） | 模型 II（E6_r32） |
|---|---|---|
| 食材 micro-F1 | 0.4305（A3） | **0.4913** |
| 总重 MAE | **52.4 g**（A1） | — |
| 热量 MAE | 75.8 kcal（A3） | — |
| JSON 合法率 | 100%（代码拼装） | 99.8% |
| 宏量营养素一致率 | — | 86.93% |

两范式各有胜负：判别式在数值回归上更稳（总重 MAE 52.4 g、R² 0.6965），生成式在食材召回与语义覆盖上更强（micro-F1 0.4913）。

**负结果与踩坑记录**：E1（换 Transformer 解码器）为负结果；关闭类别频率权重反而是消融里唯一的大幅正收益（micro-F1 +0.081，远超双种子 0.0063 的波动带）；QLoRA 一臂表面指标完美（解析 100%、幻觉 0%），实际 F1 仅 0.09，定位为训练阶段条件化失败而非推理量化问题。

### 3.1 选做②：LLM-as-Judge 一致性分析

100 条分层抽样（3 模型 × 4 句长箱），两位评分者独立双评 800 格（盲评、不含判官分），判官为 `deepseek-flash`、与人工共用一套 1–5 锚点。

| 项 | 结果 |
|---|---|
| 人-人 二次加权 κ（四维平均） | **0.935**（单维 0.893–0.960，无一条相差 ≥2 分） |
| 判官-人均 κ | **0.789**（幻觉 0.822 最高、语义 0.776 最低，均 ≥0.6） |
| ρ（判官, 人均） | 0.864（p < 0.001） |
| 判官 vs 逐条指标 ρ | CIDEr-D 0.774 > ROUGE-L 0.611 > BLEU-4 0.515 |
| 系统偏移 | 判官在语义/覆盖/幻觉低 0.31–0.39 分、流畅高 0.14 → 可作排序/粗筛，绝对值不能当人工分用 |
| 判官四维结构 | 语义/覆盖/幻觉两两 ρ 0.73–0.85（高度共线），流畅独立（≈0） |

### 3.2 选做③ 第一层：单张 RGB 图像营养估计（两臂对照）

只输入一张 224² RGB 图 → 直接回归 5 个标量（总重 / 热量 / 蛋白 / 脂肪 / 碳水），不引入外部数据集，沿用 Nutrition5k 同一划分。两臂唯一变量 = 有没有食材监督（代码见 `models/nutrition/nutrition_arms.py`、`scripts/train_nutrition_arm.py`、`scripts/evaluate_nutrition_arm.py`）：

| 臂 | 结构 | 损失 | 总重 MAE | 热量 MAE | 蛋白 / 脂肪 / 碳水 MAE | 食材 micro-F1 |
|---|---|---|---|---|---|---|
| **S 单任务回归** | ResNet-101 + 营养头 | 仅分支③ SmoothL1 | 56.32 g | **70.90 kcal** | 6.34 / **4.84** / **6.81** g | — |
| **M 食材+营养两头** | + 158 类食材头 | + 多标签 BCE | 59.99 g | 73.25 kcal | 7.01 / 5.13 / 7.79 g | 0.4058（诊断） |
| 模型 I A1（任务二） | 三分支 + 重量 | 三项 | **52.45 g** | 77.64 kcal | 6.34 / 4.96 / 6.92 g | 0.3431 |
| 模型 I A3（任务二） | 三分支 + 重量 | 三项 | 59.29 g | 75.77 kcal | **6.23** / 4.91 / 6.85 g | **0.4305** |
| 常数基线（训练集均值） | — | — | 120.68 g | 167.59 kcal | 14.96 / 10.57 / 13.73 g | — |

结论：① 单图 RGB 直接回归可行，各臂比常数基线 MAE 低 43–58%；② **食材识别监督对营养回归没有正迁移**——S→M 五个目标全部变差（−3.3% ~ −14.4%），验证集监控量同向（0.4026 vs 0.4005）；③ 单任务 S 在热量与总重上与三分支 A3/A1 同级或更优（热量 70.90 为全部最优，A1 总重 52.45 最优），说明模型 I 的多任务价值主要在食材识别与 JSON 结构，而非营养标量精度。

---

## 4. 工程与复现

- **质量基线**：`pytest -q` 141 项全过、0 警告；44 个 models/src 模块 import 零失败；12 份 YAML 全部可加载。
- **约定**：产物统一落盘、每 200 步存 `last.pt`（含四路 RNG）、早停键用 `monitor: score`、冻结编码器连 BN 一起 `eval()`、测试集只在最终阶段评测一次。
- **环境**：见 `FoodLens/requirements.txt`；凭据与内网地址从环境变量读取，仓库内不含任何密钥。

```bash
cd FoodLens
pip install -r requirements.txt
pytest -q                                  # 141 项单测，无需数据与 GPU
python scripts/check_environment.py        # 环境自检
python scripts/prepare_data.py             # 数据规范化（需先按 §5 准备图像）
python scripts/train_caption.py --config configs/caption/vit_transformer.yaml
python scripts/train_nutrition.py --config configs/nutrition/cnn_multitask.yaml
python scripts/train_nutrition_arm.py --config configs/nutrition/nutrition_only.yaml
python scripts/train_qwen2vl.py --config configs/vlm/qwen2vl_lora.yaml
```

`FoodLens/.env.example` 给出所需环境变量模板，复制为 `.env` 后填写。

---

## 5. 未入库内容（仅本地保留）

| 内容 | 体积 | 说明 |
|---|---|---|
| `FoodLens/data/raw/food500/images/` | 2.8 GB | Food-500 图像 24,815 张，默认配置指向此处 |
| `images/` | 1.2 GB | Nutrition5k 图像 3,258 张（`images/images/{train,val,test}/*.png`） |
| `FoodLens/data/` 其余派生物 | 5.6 GB | `raw/`、`processed/` 中间产物，运行 `prepare_data.py` 重建 |
| 模型权重 `*.pt` / `*.safetensors` | ~2.5 GB | A / B1 / B2、模型 I 两臂、模型 II 三个 adapter；按上面的训练命令重训可得 |
| 交付快照、实验日志、草稿、报告与演示 | ~30 MB+ | 历次交付目录、选做②/③脚本与评分表、进展/中期/结题报告、演示页与看板 |

图像与权重放回上面标注的路径即可复现训练与评测。
