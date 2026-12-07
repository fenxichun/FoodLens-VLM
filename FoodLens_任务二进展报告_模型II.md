# FoodLens 任务二（结构化膳食记录）进展报告 —— 模型 II / E6 阶段

**日期**：2026-11-17（17:30–20:45）
**范围**：任务二模型 II —— Qwen2-VL-2B-Instruct + LoRA（E6：三组配置）
**状态**：M0 显存验证完成；三组训练完成；三组测试集评测完成；**4-bit QLoRA 经两轮修复尝试仍未收敛（已定位到"图像未被条件化"，第 7 节）**

---

## 1. 结论速览

1. **M0 实测显存远低于开题报告的估算**：bs=1/2/4 的峰值 allocated 分别为 **5.26 / 6.50 / 8.88 GB**，而表 5-1 估的是 15–17 GB。原因是 448² 等效图像只有 ~256 个视觉 token，激活远小于按 448² 像素数的直觉估计。**因此 bs=4 完全安全**，取 **bs=4 × accum=4 = 等效 16**。
2. **主配置（BF16 LoRA r=16）测试集**：micro-F1 **0.4875**、macro-F1 **0.3015**、解析成功率 94.5%、JSON 合法率 94.5%、幻觉率 0.44%、总重 MAE **61.3 g**。
3. **r=32 略优且更稳**：micro-F1 **0.4913**、macro-F1 **0.3209**、解析成功率 **99.8%**、预测项数 **3.52（真值 3.49）**、总重 MAE **57.5 g**。**建议把 r=32 作为模型 II 的正式配置**。
4. **4-bit QLoRA（r=16）两轮都失败，且第二次已排除"缺 kbit 准备"这个假设**：
   - 第一轮（未加 `prepare_model_for_kbit_training`）：micro-F1 0.0853，预测项 2.25，Σ重量/总重 p90 误差 0.0000。
   - 第二轮（补上该函数后重训 25 min + 重评 50 min）：micro-F1 **0.0903**（几乎没变），预测项 **1.90**（更糟），p90 误差仍为 **0.0**，总重 MAE 125.4 g（R² −0.36）。
   - **因此"缺 prepare_model_for_kbit_training"是必要但不充分的**。逐一对照 3 张不同图在同一 adapter 上的输出（4-bit 与 bf16 各跑一遍）发现：3 张图的预测克重几乎恒定（59.0 / 219.0 / 219.0），模型**没有在条件化图像内容**——这才是 F1 塌陷的直接原因。
   - 目前最强的假设：**冻结的视觉塔被一起量化成 4-bit，图像 token 的判别信息在量化权重里丢失**（QLoRA 常规做法是把 visual 模块排除在量化之外或保持高精度）。该假设尚未做对照实验，故本报告不把 0.09 当作"4-bit 方案的下限"，只记录为**本栈下未解决的工程失败**。
5. **模型 II vs 模型 I（同测试集）**：模型 II（r=32）食材识别明显更强（micro-F1 0.4913 vs 0.4305，+0.061；macro 0.3209 vs 0.2822），但**数值回归不如模型 I**（总重 MAE 57.5 vs 52.4 g；热量 MAE 86.3 vs 75.8 kcal）。这与"判别式回归头 vs 生成式数值"的预期一致。

---

## 2. 权重获取与存储

| 项 | 内容 |
|---|---|
| 模型 | Qwen2-VL-2B-Instruct（2.21B 参数，BF16 4.43 GB） |
| 存储位置 | `/root/.cache/huggingface/Qwen2-VL-2B-Instruct`（**系统盘 200 GB，未占用 /mnt**） |
| 下载通道 | **ModelScope**（阿里），13.5 MB/s，**4.43 GB / 5 分钟** |
| 文件 | `config.json`、`generation_config.json`、`preprocessor_config.json`、`tokenizer.json`、`vocab.json`、`merges.txt`、`chat_template.json`、两个 safetensors 分片 + `model.safetensors.index.json` |
| 离线验证 | `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` 下加载成功：`Qwen2VLProcessor` + `Qwen2VLForConditionalGeneration`，bf16 占 **4.12 GB**，单图生成正常 |

> 说明：Qwen2-VL 是 transformers 架构（`AutoModelForVision2Seq`），**没有 `model_index.json`**（那是 diffusers 的约定）；等价物是 `config.json` + `preprocessor_config.json` + processor 的 tokenizer 三件套，均已就位。
> hf-mirror 的 API 被 429 限流（共享 IP：10 000 req / 5 min），`snapshot_download` 直接失败，因此改用 ModelScope。

依赖：`transformers 4.46.3` / `peft 0.13.2` / `accelerate 0.34.2` / `bitsandbytes 0.50.2` / `modelscope 1.40.3`。
（本机到 pypi.tuna 与 pypi.org 均 connect timeout，最终用**腾讯源** `mirrors.cloud.tencent.com/pypi/simple` 安装。）

---

## 3. M0 显存探针（报告 5.6 的硬性前置）

**配置**：BF16 + LoRA(r=16, α=32, dropout 0.05) 挂在语言侧 7 个投影、梯度检查点开启、视觉塔冻结（391 个参数张量）、`max_pixels=200704`（448² 等效）、200 条验证样本、每档 20 步。

| batch size | 峰值 allocated | 峰值 reserved | 每步耗时 | 是否 OOM |
|---|---|---|---|---|
| 1 | **5.26 GB** | 5.76 GB | 0.367 s | 否 |
| 2 | **6.50 GB** | 7.22 GB | 0.448 s | 否 |
| 4 | **8.88 GB** | 10.31 GB | 0.877 s | 否 |
| （训练时实测峰值） | 9.39 GB（r=16） / 9.82 GB（r=32） | — | 0.77 s | 否 |

**判读**：与开题报告表 5-1 的 15–17 GB 估算相比，实测只有一半左右。**不需要任何降级**（不必降 `max_pixels`、不必 4-bit），直接选 bs=4 / accum=4。
可训练参数：r=16 → **18.46 M / 2.23 B = 0.83%**；r=32 → 36.93 M = 1.64%。

> 工程注意：仓库原有的 `train_qwen2vl.py --probe` 复用同一个 DataLoader，bs 与配置不符时只打印一行日志就继续，**三个 bs 实际测的是同一个配置**。本次新写了 `scripts/probe_qwen2vl_m0.py`，为每个 bs 重建 DataLoader，才得到上表的真实边界。

---

## 4. 训练（3 epoch，等效 batch 16，lr 2e-4 cosine + 3% warmup）

| Run | 配置 | 可训练参数 | 墙钟 | loss（ep0 → ep2） | 显存峰值 |
|---|---|---|---|---|---|
| **E6_r16_s42** | BF16 LoRA r=16 | 18.46 M (0.83%) | 17:43→18:06（23 min） | 1.3239 → 1.0123 | 9.39 GB |
| **E6_r32_s42** | BF16 LoRA r=32 | 36.93 M (1.64%) | 18:06→18:29（23 min） | 1.2773 → 0.9975 | 9.82 GB |
| **E6_qlora_s42** | 4-bit NF4 + LoRA r=16 | 18.46 M (1.49%) | 18:35→19:06（31 min） | 1.3651 → 1.0646 | 6.89 GB |

（QLoRA 首次启动因缺 bitsandbytes 直接报错，补装后重跑，故耗时略长。）

---

## 5. 五级 JSON 流水线（测试集 506 张，一次性）

提示词：指令 + 严格 JSON Schema + **2 个少样本示例**（示例里刻意只用闭集内真实存在的名字）；解码为贪心，`max_new_tokens=256`。

| 指标 | E6_r16 | E6_r32 | E6_qlora（修复后重跑） |
|---|---|---|---|
| 解析成功率 | 0.9447 | **0.9980** | 1.0000 |
| 正则兜底率 | 0.0000 | 0.0000 | 0.0000 |
| 结构合法率 | 0.9447 | 0.9980 | 1.0000 |
| 数值合法率 | 0.9447 | 0.9980 | 1.0000 |
| 闭集命中率 | 0.9956 | 0.9944 | 1.0000 |
| **幻觉率**（未匹配上 158 类而被丢弃） | 0.0044 | 0.0056 | 0.0000 |
| JSON 合法率 | 0.9447 | **0.9980** | 1.0000 |
| 数值裁剪次数 | 0 | 0 | 0 |
| 宏量营养素一致性 | 0.8075 | **0.8693** | 0.3320 |
| 预测项数 / 真值项数 | 2.70 / 3.49 | **3.52 / 3.49** | 1.90 / 3.49 |
| Σ重量 ÷ 总重 相对误差（中位 / p90） | 0.0496 / 0.1471 | 0.0621 / 0.1701 | 0.0108 / **0.0000** |

> QLoRA 那两列的"完美"格式与"完美"内部自洽（p90 = 0）都是**模板复读**的指纹：数值按示例格式凑，而不是看图估。详见第 7 节的两轮诊断。

---

## 6. 测试集主结果与模型 I 对照

| 模型 | micro-F1 | macro-F1 | 总重 MAE | 总重 R² | 热量 MAE | 蛋白/脂肪/碳水 MAE |
|---|---|---|---|---|---|---|
| 模型 I（A1 主配置） | 0.3431 | 0.2066 | **52.4 g** | 0.70 | **77.6 kcal** | 6.3 / 5.0 / 6.9 |
| 模型 I（A3，F1 最优臂） | 0.4305 | 0.2822 | 59.3 g | — | 75.8 kcal | 6.2 / 4.9 / 6.8 |
| **模型 II（E6_r16）** | 0.4875 | 0.3015 | 61.3 g | 0.53 | 99.1 kcal | 8.8 / 7.1 / 7.6 |
| **模型 II（E6_r32）** | **0.4913** | **0.3209** | 57.5 g | 0.62 | 86.3 kcal | 7.6 / 6.1 / 7.3 |
| 模型 II（E6_qlora，重跑后） | 0.0903 | 0.0110 | 125.4 g | −0.36 | 207.9 kcal | 14.1 / 12.0 / 14.0 |

读法：

- **食材识别**：模型 II 比模型 I 最好的臂再高 **+0.061 micro / +0.039 macro**，且解析成功率接近 100%（模型 I 是判别式，不存在解析问题，但闭集外的细粒度类别它学不到）。
- **数值回归**：模型 I 更准（总重 52.4 vs 57.5 g，热量 77.6 vs 86.3 kcal）。生成式模型把数值当"文本 token"来写，缺乏回归头的连续性归纳偏置。
- 方差：模型 II 的 R²（0.62）低于模型 I（0.70），说明它对大重量样本的误差更发散。
- 任务二的评分口径是「任务一指标 + F1、MSE」，因此**两者各有胜负**：模型 II 赢 F1，模型 I 赢 MSE。

---

## 7. QLoRA 失败诊断（两轮实验后的修正版）

**第一轮**（代码未改）：JSON 合法率 100%、幻觉率 0%、裁剪 0 次，但 micro-F1 0.0853、预测项 2.25、Σ重量/总重 p90 误差 0.0000。

**第一轮假设**：`load_model(load_in_4bit=True)` 只构造了 `BitsAndBytesConfig`，没调用 `prepare_model_for_kbit_training`。
**已按此修复并在第二轮验证**（`models/vlm/qwen_loader.py` 中新增该分支 + 一行日志）：

```
2026-11-17 21:30:10 | INFO | 已执行 prepare_model_for_kbit_training（LayerNorm 上转 fp32 + 冻结非 LoRA 参数）
```

**第二轮结果：假设被推翻。**

| 指标 | 第一轮（无 kbit 准备） | 第二轮（有 kbit 准备） |
|---|---|---|
| micro-F1 | 0.0853 | 0.0903 |
| macro-F1 | 0.0097 | 0.0110 |
| 预测项数 / 真值 | 2.25 / 3.49 | **1.90 / 3.49** |
| Σ重量÷总重 p90 相对误差 | 0.0000 | **0.0000** |
| 宏量营养素一致率 | 0.8221 | 0.3320 |
| 总重 MAE / R² | 123.7 g / −0.32 | 125.4 g / −0.36 |
| 训练 loss（3 epoch） | 1.365 / 1.120 / 1.065 | 1.354 / 1.119 / 1.064 |

**关键诊断实验**：把同一个 QLoRA adapter 分别挂到 4-bit 与 bf16 基座上，对 3 张不同测试图各生成一次：

```
=== 4bit
dish_1556575327 -> {"items":[{"name":"chard","weight_g":59.0}], "total_weight_g":59.0,  ...}
dish_1557862345 -> {"items":[{"name":"broccoli","weight_g":59.0}], "total_weight_g":219.0, ...}
dish_1557862696 -> {"items":[{"name":"broccoli","weight_g":59.0}], "total_weight_g":219.0, ...}
=== bf16（同一 adapter）
dish_1556575327 -> {"items":[{"name":"olives","weight_g":18.0}], ...}
dish_1557862345 -> {"items":[{"name":"chicken breast","weight_g":150.0}]}
dish_1557862696 -> {"items":[{"name":"chicken breast","weight_g":15.0}]}
```

三张图的克重几乎恒定（59.0 / 219.0 / 219.0），名称在两张图上重复，且 bf16 下直接吐出了提示词示例里的 `chicken breast`。**结论：adapter 没有学会条件化图像内容**——问题在训练阶段，不在推理阶段的量化。

**当前最强假设（未做对照实验）**：冻结的视觉塔被一起量化到 4-bit，图像 token 的判别信息在量化权重里丢失。QLoRA 的常规做法是把 visual 模块排除在量化之外（或让其保持 bf16）。验证方式：`llm_int8_skip_modules=["visual"]` 或只对语言层做 4-bit，再训一轮；若 F1 回到 0.45+ 即可确认。

**报告口径**：E6 的主结论只用 **r=16 / r=32 两臂**；QLoRA 一臂记为"本栈下未解决的工程失败"，不参与"4-bit 是否够用"的判断。

---

## 8. 产物与持久化

### 8.1 `/mnt/foodlens/modelII/`（网盘，5 GB 用 3.0 GB，剩 2.1 GB）

| 路径 | 内容 |
|---|---|
| `adapters/E6_r16_s42/`（71 MB） | adapter_config.json + adapter_model.safetensors |
| `adapters/E6_r32_s42/`（141 MB） | 同上（推荐配置） |
| `adapters/E6_qlora_s42/`（71 MB） | 同上（**修复后重跑的那一份**，仍未收敛，留作失败证据） |
| `logs/` | e6 训练日志、eval 日志、M0 探针日志 |
| `results/probe_qwen2vl_m0/` | M0 三条边界的 json |
| `results/train_qwen2vl/` | 三组训练摘要 |
| `results/evaluate_qwen2vl/` | 三组测试集指标 + 逐图诊断 |

**没有**保存 4.4 GB 基础权重（它留在系统盘 `/root/.cache/huggingface`）。

### 8.2 本地回传（已校验，v2）

- 包：`work/task2_modelII_deliver_v2.tgz`，261 MB，**md5 两端一致**：`5df87bf7f8261cb770a3d6cc3fb1c434`；
- 解包：`FoodLens_模型II交付_v2/`，30 个文件（含修复后重跑的 `eval_E6_qlora_fixed` 结果与新 adapter）。

### 8.3 代码改动（本轮）

| 文件 | 改动 |
|---|---|
| `models/vlm/qwen_loader.py` | `load_in_4bit` 分支新增 `prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)` + 一行日志；先 prepare 再 `gradient_checkpointing_enable()` |
| `scripts/probe_qwen2vl_m0.py` | 新增：按 bs 重建 DataLoader 的 M0 探针（原 `--probe` 路径测不出真实边界） |
| `scripts/evaluate_qwen2vl.py` | 新增 `--load-in-4bit`（原生 argparse 不吃 `--set`），否则 QLoRA adapter 无法评测 |
| `configs/vlm/qwen2vl_lora.yaml` | `max_new_tokens` 512→256；补 2-shot 少样本示例（只用闭集内真实类名） |

---

## 9. 下一步

1. **E6 主结论按 r=16 / r=32 两臂写**，QLoRA 一臂标为"本栈下未解决的工程失败"（附第 7 节的两轮数据与诊断实验）。
2. 若要继续追 4-bit：按第 7 节的假设做一轮 `llm_int8_skip_modules=["visual"]`（视觉塔保持 bf16、只量化语言层）的对照，约 1 小时。**本次不做**（已与用户确认不追加优化）。
3. **收尾**：`/mnt` 现用 3.0 GB / 5 GB（modelI 1.9 + modelII 1.1），本地回传已校验。请到矩池云控制台**释放实例**——容器内 `shutdown` 不解除 GPU 计费。

---

## 10. 复现命令

```bash
cd /root/foodlens/FoodLens
export FOODLENS_N5K_ANNOTATIONS=$PWD/data/raw/nutrition5k/annotations
export FOODLENS_N5K_IMAGES=$PWD/data/raw/nutrition5k/images
export FOODLENS_QWEN_PATH=/root/.cache/huggingface/Qwen2-VL-2B-Instruct
export HF_HOME=/root/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# M0 显存探针（每个 bs 重建 DataLoader）
python3 scripts/probe_qwen2vl_m0.py --config configs/vlm/qwen2vl_lora.yaml \
    --split val --samples 200 --steps 20 --bs 1,2,4

# 三组训练（等效 batch 16）
BS=4 ACC=4 bash run_e6.sh

# 测试集评测（QLoRA 需 --load-in-4bit）
python3 scripts/evaluate_qwen2vl.py --config configs/vlm/qwen2vl_lora.yaml \
    --adapter checkpoints/vlm/E6_r32_s42/adapter_epoch2 --split test --name eval_E6_r32_s42

# 收尾：只打包 adapter + 日志 + 结果
bash pack_modelII.sh
```
