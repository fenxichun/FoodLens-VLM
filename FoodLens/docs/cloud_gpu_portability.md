# 跨显卡训练的可比性：混跑纪律

矩池云按小时抢卡，同一个 run 可能今天在 4090、明天在 A100。这份文档回答一个问题：
**换卡会不会把实验结论搞坏**，以及为了不搞坏，必须守哪几条。

结论先行：**换卡本身不会毁掉实验**，但有三件事会因为换卡而悄悄变掉；
其中只有一件是真正危险的（有效 batch 变了 → 学习率曲线跟着变）。

---

## 1. 会变 / 不会变

### 1.1 不会变

| 项 | 原因 |
|---|---|
| 模型结构、参数量、初始化 | 都由 seed 决定，与卡无关 |
| batch 顺序 | `shuffle=True` 用的是 CPU 上的 `randperm`，全局 torch RNG 已按 seed 固定；断点续训还会恢复 RNG（`src/utils/seed.py`） |
| 早停判据 | `patience` 按 **epoch** 计数（`src/training/trainer.py:268`），不是按时间，所以 A100 快 3 倍也不会更早停 |
| checkpoint 能否跨卡加载 | `load_checkpoint(..., map_location="cpu")` 先把张量搬回内存再注入，Adam 的 `exp_avg/exp_avg_sq` 是普通 fp32 张量，跨代 GPU 通用 |
| 评测指标口径 | 阈值搜索、macro 口径都在 `src/evaluation/` 里，与硬件无关 |

### 1.2 会变（三个机制，按危险程度排序）

**① 有效 batch 变了 → 学习率曲线整体变形（唯一真正危险的）**

```python
# scripts/train_nutrition.py:118-119
steps_per_epoch = max(len(train_loader) // max(grad_accum, 1), 1)
scheduler = build_scheduler(optimizer, config, total_steps=steps_per_epoch * epochs)
```

cosine + warmup 的 `total_steps` 是由 `len(loader)` 推出来的。显存不够 → `batch_size` 从 32 降到 16
→ `len(loader)` 翻倍 → `total_steps` 翻倍 → **每个 epoch 的学习率都不再是同一条曲线**。
两臂的学习率轨迹不同，最后比出来的指标差值就不是"方法差异"，而是"调度差异"。

**② `precision: bf16` 在不支持 bf16 的卡上会静默降级**

```python
# src/utils/device.py:58-61
if token in {"bf16", "bfloat16"}:
    if not torch.cuda.is_bf16_supported():
        return torch.float16        # 静默退回 fp16，日志里没有任何提示
```

- 支持 bf16（sm80+）：A100 / A800 / H100 / 3090 / 4090 / L40S —— **配置写 bf16 就真的是 bf16**；
- 不支持（sm70/75）：V100 / T4 / 2080Ti / P100 —— 悄悄变 fp16，并且 `Trainer` 会因此
  额外启用 `GradScaler`（`src/training/trainer.py:95-101`）。

bf16 与 fp16 的数值行为不同（bf16 动态范围大不会溢出、尾数少 8 位；fp16 需要 loss scaling）。
**同一组对照不能一半在 bf16 卡、一半在 fp16 卡上跑。**

**③ 浮点累加顺序不同 → 逐位不可复现**

不同 SM 架构的 Tensor Core 累加顺序、cuDNN 算法选择都不同。即使 seed 相同、配置相同，
两个卡上的 loss 曲线也会在 1e-3 量级上有偏移，几十个 epoch 后反映到指标上通常是**千分位到千分之几**的差别。
这不是 bug，是浮点运算的固有性质，**任何**深度学习实验换硬件都这样。

所以：**同 seed 换卡重跑，指标差 0.1~0.3 个点属于噪声，不能解释成"这张卡更好"。**

---

## 2. 跨卡续训的两个代码级隐患

不是不能用，而是要知道会发生什么：

1. **`GradScaler` 的状态没有存进 checkpoint。**
   `save_checkpoint()` 存了 `model / optimizer / scheduler / rng`（`src/training/checkpoint.py:65-82`），
   没有 `scaler_state_dict()`。所以 fp16 路径下 resume 后 scaler 从 1.0 重新估计，
   前几十步可能出现几次梯度溢出被跳过（表现为 loss 短暂停顿）。影响很小，但"续训 ≠ 一次跑完"这件事要承认。

2. **多卡 → 单卡恢复时 CUDA RNG 状态会被丢弃。**
   ```python
   # src/utils/seed.py:103-108
   try:
       torch.cuda.set_rng_state_all(cuda_states)
   except RuntimeError:   # GPU 数量变化时
       pass               # 静默跳过 → RNG 不同步，但不崩
   ```
   单卡实例之间切换不受影响（状态数量一致）；只有在多卡实例上跑过又回到单卡时才会有微小偏差。

---

## 3. 硬纪律（照做就不会毁实验）

1. **锁有效 batch = 32，不许动 `batch_size`。**
   显存不够时先加 `grad_accum`（`batch_size=16, grad_accum=2` 的 `total_steps` 与 32×1 完全相同），
   而不是降 `batch_size`。**这是保住可比性的唯一开关。**
2. **`precision` 显式写 `bf16`，并在启动时把 `describe_device()` 里的 `gpu_name / gpu_capability / bf16_supported`
   记进 run 目录。** 抢到 V100/T4 这类卡时，要么换实例，要么整组实验改用 fp16 重跑，
   绝不能一半一半。
3. **一个 run 尽量在同一张卡上跑完。** 必须跨卡续训时用 `--resume`，并在实验记录里注明"第 N epoch 起换卡"。
4. **同一 seed 的两次 run 不要换卡。** 报告 5.7 要报两 seed 的均值与极差——
   如果这两次分别在两张卡上跑，量到的是"卡型差 + 种子差"的混合量，极差会虚高，结论站不住。
5. **对照实验（E1 的 A vs B1、E2 的 B1 vs B2）必须在同一张卡上成对跑完。**
   跨卡只看"同卡内的相对大小"，不看绝对数值。

显存不够时的降级顺序（越靠前越不伤可比性）：
`grad_accum↑` → `activation checkpointing` → 换更大显存的卡 → 降 `image_size`（会污染 E3 分辨率消融，慎用）→
最后才是降 `batch_size` 并按 √ 缩放 lr，且必须在报告里声明。

---

## 4. 报告里怎么写

在每个 run 的结果目录保存一份硬件指纹（`describe_device()` 的输出已是现成字典），报告脚注按下表列出：

| run | seed | GPU | capability | torch / CUDA | batch × accum | 有效 batch | 备注 |
|---|---|---|---|---|---|---|---|
| E1-A-s42 | 42 | RTX 4090 24G | 8.9 | 2.x / 12.1 | 32 × 1 | 32 | — |
| E1-B1-s42 | 42 | RTX 4090 24G | 8.9 | 2.x / 12.1 | 32 × 1 | 32 | — |
| E1-B1-s1 | 1 | A100 40G | 8.0 | 2.x / 12.1 | 32 × 1 | 32 | 换卡，有效 batch 未变 |

脚注模板：

> 受租用服务器资源波动影响，部分 run 在不同型号 GPU 上完成（见上表）。
> 所有 run 的有效 batch（batch_size × grad_accum）恒为 32、混合精度恒为 bf16，
> 因此学习率调度与梯度噪声水平一致；GPU 型号差异仅影响浮点累加顺序，不改变实验设置的对照关系。

---

## 5. 对本项目的实际影响评估

显存不是约束——这一点已在 8 GB 的 RTX 4060 Laptop 上实测过（`work/gpu_probe.py`，
bf16 autocast，batch 32，224²）：

| 结构 | batch 32 峰值显存 | 每步耗时（4060） |
|---|---|---|
| A：ResNet-101 + GRU | 2.56 GiB | 0.213 s |
| B2：ViT-B/16 + Transformer | 3.33 GiB | 0.246 s |
| 模型 I：ResNet-101 三分支 | 2.55 GiB | 0.150 s |

batch 48 也都能跑（3.5 GiB 上下），8 GB 卡空载可用 6.93 GiB。

| 任务 | 32 batch 峰值 | 8 GB 卡 | 24 GB 卡 | 需要降 batch 吗 |
|---|---|---|---|---|
| 任务一 A / B1 | 2.56 GiB | 够 | 够 | **否** |
| 任务一 B2（ViT） | 3.33 GiB | 够 | 够 | **否** |
| 任务二模型 I | 2.55 GiB | 够 | 够 | **否** |
| 任务二模型 II（Qwen2-VL-2B + LoRA） | 未实测 | 贴边 | 宽裕 | 可能需要 → 用 `grad_accum` 补 |

**所以换卡对本项目的真实影响只有墙钟时间，不是可训练性。**
任务一和任务二模型 I 在任何 ≥8 GB 的卡上都是同一份配置、同一个 `batch_size=32`、
同一条学习率曲线——`batch_size` 这一栏根本不用动，"有效 batch 变形"的风险自然为 0。
需要小心降级的只有模型 II，而它本来就在 `configs/vlm/qwen2vl_lora.yaml` 里单独管着自己的 batch。

剩下的唯一差异就是 1.2 节的 ②（bf16 是否真生效）和 ③（浮点累加顺序）——
前者靠选卡规避，后者是固有噪声，任何硬件方案都消不掉。
