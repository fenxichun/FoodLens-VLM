# FoodLens —— 面向食物图像的多任务描述生成与营养结构化解析

> 课程项目「神经网络与深度学习」成果仓库。
> 输入单张 RGB 食物图像，同时完成两件事：**生成一句英文描述**（任务一）与 **输出符合 Schema 的结构化膳食记录 JSON**（任务二）。
> 选做部分为 LLM-as-Judge 一致性分析与单图营养估计。

本仓库收**代码 + 文档 + 结果记录**；数据集、图像、模型权重、归档包体积过大，未入库；课程正式报告仅本地保留（见 [§5 未入库内容](#5-未入库内容)）。

---

## 1. 目录导航

| 路径 | 内容 |
|---|---|
| `FoodLens/` | 主工程：数据层 / 视觉层 / 任务层 / 评测层，8 个模块、10 个命令行入口、133 项单元测试 |
| `FoodLens/README.md` | 工程自身的详细说明（技术路线、配置、张量契约） |
| `FoodLens/src/`、`FoodLens/models/` | 评测指标、训练器、三种描述结构、营养三分支、Qwen2-VL LoRA |
| `FoodLens/scripts/` | 训练 / 评测 / 推理 / 数据审计 / 环境自检入口 |
| `FoodLens/configs/` | 9 份 YAML：描述三种结构、营养模型、LoRA、消融臂 |
| `FoodLens/tests/` | 133 项单测，不依赖数据集与 GPU |
| `FoodLens_任务一进展报告_20261117.md` | 任务一实验复盘 |
| `FoodLens_任务二进展报告_模型I.md` / `_模型II.md` | 任务二两条范式各自的实验复盘 |
| `FoodLens_交付_20261117/` | 任务一交付快照：逐句预测、指标 JSON、诊断、checkpoints 元数据 |
| `FoodLens_任务二交付/` | 任务二交付快照（模型 I + 模型 II） |
| `FoodLens_模型II交付/`、`FoodLens_模型II交付_v2/` | 模型 II 的 LoRA 三臂评测与修复版 |
| `任务一_LLM_Judge_*.py`、`任务一_LLM_Judge_评分表_100条*.xlsx` | 选做②：判官打分（`api.py`）、分层抽样（`抽样.py`）、κ 汇总（`一致性汇总.py`）、带图中文评分表（`中文评分表.py`）、分数回填（`分数回填.py`）与原始/已填评分表 |
| `选做2_LLM_Judge_结题章节.md` | 选做②结论章节（人-人 κ 0.935、判官-人均 κ 0.789、判官 vs 指标 ρ） |
| `选做2_收尾操作手册.md`、`项目状态与推进计划_20261209.md` | 选做②操作记录与项目进度核查 |
| `image_caption_代码/` | 课程提供的图像描述参考代码 |
| `annotations/` | 标注索引（train/val/test jsonl） |
| `work/` | 实验过程中的探针脚本与中间产物（排除大归档与缓存） |
| `images/`、`FoodLens/data/` | 数据集与图像，**未入库** |

---

## 2. 任务一：图像描述（三种结构，两条单变量对照边）

| 编号 | 视觉编码器 | 编码器输出 | 解码器 |
|---|---|---|---|
| A | ResNet-101 @224² | 7×7×2048 → 49 token | 加性注意力 + 单层 GRU |
| B1 | ResNet-101 @224² | 49 token | Transformer 解码器（4 层） |
| B2 | ViT-B/16 @224² | 196 patch token | Transformer 解码器（4 层） |

A→B1 只换解码器（E1），B1→B2 只换编码器（E2），其余超参完全一致。
指标 BLEU-4 / ROUGE-L / CIDEr-D / SPICE，Food-500 Cap 每图仅 1 句参考，故以 SPICE 为主、CIDEr-D 为辅。

**测试集最终评测（4,938 张，一次性，beam=3，`num_references = 1`）**

| 结构 | CIDEr-D | SPICE | 备注 |
|---|---|---|---|
| A | 0.6907 | 0.1529 | ResNet 网格 + GRU |
| B1 | 0.6261 | 0.1482 | 只换解码器 → **负结果**（相对 −9.4%） |
| **B2-frozen** | **0.7302** | **0.1603** | ViT 冻结编码器 + Transformer，最优 |

核心结论：**增益来自编码器表示，不来自解码器**。更换更强的解码器是负收益；换成 ViT patch token 并在 viT 上冻结编码器后 CIDEr-D 相对提升 +19.4%（验证集 0.6303 → 0.7528），相对 A 达 105.7%。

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

**负结果与踩坑记录**（均在报告中留档，未美化）：
- E1（换 Transformer 解码器）为负结果；
- 关闭类别频率权重反而是消融里唯一的大幅正收益（micro-F1 +0.081，远超双种子 0.0063 的波动带）；
- QLoRA 一臂表面指标完美（解析 100%、幻觉 0%），实际 F1 仅 0.09，定位为训练阶段条件化失败而非推理量化问题。

### 3.3 选做②：LLM-as-Judge 一致性分析

100 条分层抽样（3 模型 × 4 句长箱），两位评分者独立双评 800 格（盲评、不含判官分），
判官为 `deepseek-flash`、与人工共用一套 1–5 锚点。完整章节见 `选做2_LLM_Judge_结题章节.md`。

| 项 | 结果 |
|---|---|
| 人-人 二次加权 κ（四维平均） | **0.935**（单维 0.893–0.960，无一条相差 ≥2 分） |
| 判官-人均 κ | **0.789**（幻觉 0.822 最高、语义 0.776 最低，均 ≥0.6） |
| ρ（判官, 人均） | 0.864（p < 0.001） |
| 判官 vs 逐条指标 ρ | CIDEr-D 0.774 > ROUGE-L 0.611 > BLEU-4 0.515 |
| 系统偏移 | 判官在语义/覆盖/幻觉低 0.31–0.39 分、流畅高 0.14 → 可作排序/粗筛，绝对值不能当人工分用 |
| 判官四维结构 | 语义/覆盖/幻觉两两 ρ 0.73–0.85（高度共线），流畅独立（≈0） |

---

## 4. 工程与可复现

- **质量基线**（2026-11-11 代码审查）：`pytest -q` 133 项全过、0 警告；41 个模块 import 零失败；9 份 YAML 全部可加载；环境自检 OK 26 / WARN 5 / FAIL 0。
- **约定**：产物统一落盘、每 200 步存 `last.pt`（含四路 RNG）、早停键用 `monitor: score`、冻结编码器连 BN 一起 `eval()`、测试集只在最终阶段评测一次。
- **环境**：见 `FoodLens/requirements.txt`；凭据与内网地址从环境变量读取，仓库内不含任何密钥。

```bash
cd FoodLens
pip install -r requirements.txt
pytest -q                                  # 133 项单测，无需数据与 GPU
python scripts/check_environment.py        # 环境自检
python scripts/prepare_data.py             # 数据规范化（需先准备数据集，见下）
python scripts/train_caption.py --config configs/caption/vit_transformer.yaml
python scripts/train_nutrition.py --config configs/nutrition/cnn_multitask.yaml
python scripts/train_qwen2vl.py --config configs/vlm/qwen2vl_lora.yaml
```

`FoodLens/.env.example` 给出所需环境变量模板，复制为 `.env` 后填写。

---

## 5. 未入库内容

| 内容 | 体积 | 说明 |
|---|---|---|
| `images/` | 1.2 GB | Nutrition5k 图像 3,258 张（`images/images/{train,val,test}/*.png`，非 Food-500） |
| `FoodLens/data/raw/` | 5.6 GB | 两份数据集原始与规范化产物（含 Food-500 图像 24,815 张，2.8 GB） |
| 模型权重 `*.pt` / `*.safetensors` | ~2.5 GB | A / B1 / B2、模型 I 两臂、模型 II 三个 adapter |
| 归档包 `*.tar` / `*.tgz` | ~5.8 GB | 三份交付包的压缩副本 |
| 开题报告、中期报告、课程要求说明 | 15 MB | 课程正式提交物，仅本地保留 |

目录骨架（`checkpoints/`、`results/`、`data/`、`logs/` 各 `.gitkeep`）保留在仓库中，数据放回原路径即可复现。
交付目录中的 **指标 JSON、逐图预测、训练日志、诊断报告** 均已入库，可直接查阅结果。

---

## 6. 文档清单

1. `FoodLens/README.md` —— 工程自身的详细说明：技术路线、配置项、张量契约
2. `FoodLens/docs/design_notes.md` —— 设计决策与踩坑记录
3. `FoodLens_任务一进展报告_20261117.md` —— 三种结构 + 两条单变量对照边 + 束宽与双种子
4. `FoodLens_任务二进展报告_模型I.md` —— 七组 Run、四层 coverage 分解、JSON 三级校验
5. `FoodLens_任务二进展报告_模型II.md` —— M0 显存探针、LoRA 三臂、五级校验与 QLoRA 诊断

> 开题报告、中期报告与课程提供的要求说明不在本仓库内（仅本地保留）。
