# 设计说明：几个容易做错的取舍

这份文档记录"为什么不那样写"。代码里的注释解释**这一段在干什么**，这里解释**为什么选它**，
以及踩过的坑。

---

## 1. `-1` 是"未知"，不是"负样本"

`Nutrition5kDataset` 把标签构造成三值：

| 值 | 含义 | 何时出现 |
|---|---|---|
| 1 | 该食材存在 | 出现在 `items` 里 |
| 0 | 观测到未出现 | `coverage ≥ 0.5`，且不在 `items` 里 |
| -1 | 未知，不进损失 | `coverage < 0.5`，且不在 `items` 里 |

如果把 -1 悄悄变成 0，低覆盖样本（每图 5.81 项食材的复合菜）会被训练成"什么都没有"，
模型会学会"食材越多的图越空"——这与真实分布正好相反。

实现上，`masked_bce_with_logits` 用 `(labels.abs() < 0.5)` 只匹配 0，
`weights = positive + negative * rho` 让正类权重恒为 1、负类按 `rho` 缩放。
`tests/test_models.py::test_unknown_labels_do_not_contribute` 用"把 -1 改成 0 会改变损失"来反证掩码生效。

---

## 2. 回归目标名 ≠ 配置字段名

`NUTRITION_TARGET_KEYS`（`total_weight_g` 等）是**模型输出的语义**，
配置 `fields` 里的键（`total_weight`、`calories`…）是**JSON 里的实际字段名**。

第一版把它们当成同一个字符串用，结果 `fields` 里查不到 `total_weight_g`，
所有回归目标的掩码静默变成全 0——损失为 0、训练"收敛"得很好，但模型什么也没学。
现在两者用 `TARGET_FIELD_KEYS` 显式映射，测试里断言 `regression_mask` 全为 1 来兜住这类错误。

**教训**：凡是"名字映射"，都要有一条断言证明它没被静默跳过。

---

## 3. 总重量不加 coverage 权重

`total_weight_g` 是**独立称重**的标签；`coverage` 描述的是"配料表列全了没有"。两者不是一回事。

更关键的是：完整子集（coverage ≥ 0.99）的总重中位是 118 g，全体是 172 g（均值 153.0 vs 213.6）。
按 coverage 加权等于把模型系统性拉向"轻的简单菜"。

因此 `MultiTaskLoss.coverage_weighted_total` 默认 `False`，加权版本只作为 E7 的对照臂
（`--set loss.coverage_weighted_total=true`）。这不是"已证结论"，是待实验判定的默认值。

---

## 4. `Σ食材重量` 与 `总重` 不强制相等

数据中只有 45.6% 的样本二者相等（相对误差中位 1.19%、P90 14.0%）。
因此：

* 分支② 只对"存在的类"回归，求和**不**作为总重的近似；
* 分支③ 的总重是独立目标；
* JSON 拼装时把偏差写进 `diagnostics.sum_vs_total_relative_error`，**只记录不报错**。

下游使用者会困惑，所以输出里附带 `consistency_note` 说明这一点。

---

## 5. 空预测的兜底：至少输出 1 项

`assemble_json` 在没有任何类超过阈值时，会取概率最高的类补上，并置
`diagnostics.fallback_top1 = True`。

理由：输出 `items: []` 在 Schema 上合法，但对"多目标"任务是无信息输出，
且会让"预测项数均值 vs 真值 3.49"这个指标失去意义。兜底后至少能观察偏差方向。
这是一个**可讨论的取舍**，不是数据事实——E8 若发现过预测严重，应调阈值而不是改这里。

---

## 6. 为什么自己写指标而不直接装 `pycocoevalcap`

* 单测环境（无 Java、无 GPU、无网络）也要能跑评测链路；
* CIDEr-D 的 TF-IDF 必须在**整个语料**上统计 document frequency，
  逐句调用官方接口容易误用；本实现把语料级计算封装在 `CiderD.compute_score` 里；
* BLEU 的平滑策略会影响单参考条件下的数值，自己实现才能把策略写进 docstring 并测试。

代价是"与官方数值不完全一致"。所以 `compute_caption_metrics` 返回的字典里保留
`num_references` 与 `bleu_brevity_penalty`，结果表必须标注，便于横向比较时说明口径。

---

## 7. 位置嵌入：ViT 与 ResNet 网格不能同样处理

* ResNet 的 49 个网格 token **不含位置语义**（卷积是平移等变的），必须补行/列可学习的二维位置嵌入；
* ViT 的 196 个 patch **自带块位置嵌入**，再补一次等于重复注入。

不同 torchvision 版本把 `pos_embedding` 放在 `vit.pos_embedding` 或 `vit.encoder.pos_embedding`，
`ViTPatchEncoder` 按版本探测；**找不到就报错**，绝不跳过——丢位置嵌入不会报错，
只会让指标莫名其妙地差。

---

## 8. 编码器冻结要连 BN 一起停

`ResNet101Backbone.train()` 会在"编码器没有可训练参数"时把 `encoder` 切回 `eval()`。
否则 `requires_grad=False` 只是不更新权重，BatchNorm 的 running mean/var 仍会被新数据改写，
"冻结"名不副实，特征缓存也会与后续训练不一致。

---

## 9. 参数覆盖必须是"点号扁平的"

`--set train.lr=1e-4` 解析成 `{"train.lr": 1e-4}`，由 `load_config` 逐层写入。
第一版把它解析成嵌套的 `{"train": {"lr": ...}}`，再交给 `apply_overrides`——
结果整个 `train` 段被替换，`batch_size`、`epochs` 全部丢失，且**不报错**。

现在 `parse_overrides` 只产出扁平点号字典，`test_config.py::test_override_with_dotted_key`
额外断言"同层其他键不受影响"。

---

## 10. 断点续训要存 RNG

`save_checkpoint` 存 `random` / `numpy` / `torch` / `cuda` 四路 RNG 状态。
不存的话，`--resume` 之后的 batch 顺序、dropout 掩码都与"一次跑完"不同，
两个种子的均值/极差就不可比了（报告 5.7 要求报极差）。

代价：`torch.load` 必须 `weights_only=False`（torch 2.6+ 默认 True，且 numpy 结构不允许），
这一点已在 `load_checkpoint` 里显式写出，避免升级 torch 后突然报错。

---

## 11. 早停键必须是"一定会出现的那个指标"

caption 配置最初写 `train.monitor: SPICE`。问题在于：SPICE 不可用时
`evaluate_caption_model` 返回的 `metrics["SPICE"]` 是 `None`（这是刻意的，绝不伪造成 0），
于是 `is_better(None)` 永远为假 → **best.pt 永远不会写盘**，而训练看起来一切正常。

现在配置写 `monitor: score`：`score` 由评测函数保证存在（SPICE 可用取 SPICE，否则取 CIDEr-D），
且配置里的键真的被脚本读取（此前脚本硬编码 `"score"`，配置键成了摆设）。
`tests/test_config.py::test_caption_configs_are_wired` 会断言这一点。

同理，nutrition 的 `train.monitor/mode` 现在由脚本读取，不再写死。

---

## 12. macro-F1 必须排除"既无真值也无预测"的类

`multilabel_f1` 最初对传入的所有类别求平均，包括 support=0 且 predicted=0 的类。
这类类的 F1 是 `0/0`，按 0 分计入平均，正是开题报告 5.8 批评的做法
（"128 与 109 的差别就来自这 19 个在测试集根本不出现的类"）。

现在 `multilabel_f1` 只在 **support>0 或 predicted>0** 的类上求 macro，
并同时返回 `num_classes_in_macro`（实际参与平均）与 `num_classes_requested`（请求范围），
`per_class` 里仍保留全部类供排查。`tests/test_metrics.py` 用"三列里有一列全 0"的例子固定该行为。

注意：`select_class_scope` 给出的主口径 109 类本身已保证每类在测试集出现，
所以"主口径 109 类"的数字不受这条改动影响；改动只影响"不传 class_indices 时的默认口径"。

---

## 13. 同一份映射只能有一处定义

审查发现三类"同一事实写了两三遍"，已合并为单一来源：

| 事实 | 原状 | 现在 |
|---|---|---|
| 回归目标名 → 数据字段名 | `prepare_data.py`、`train_nutrition.py` 各一份 `_REGRESSION_FIELDS`，`nutrition5k_dataset.py` 还有一份 `TARGET_FIELD_KEYS` | 只用 `src/data/nutrition5k_dataset.TARGET_FIELD_KEYS` |
| 阈值网格 `[start, stop, step]` | 训练脚本与评测脚本各写一个 `expand_grid` | `src/evaluation/classification_metrics.expand_threshold_grid` |
| 模型名 → 类 | `train_caption.py`、`evaluate_caption.py`、`predict.py` 各一份 registry | `models/caption.CAPTION_MODELS` |
| macro 口径与阈值搜索 | `pipelines.py` 自己实现一遍 | 复用 `select_class_scope` / `select_threshold` |
| 训练集均值/中位数 | 脚本里用 numpy 各算一遍 | `src/data/nutrition5k_dataset.target_statistics` |

`evaluate_nutrition.py` 原本 `from train_nutrition import ...` 跨脚本取工具函数，
只在"从 scripts 目录直接运行"时才成立（`python -m scripts.evaluate_nutrition` 会 ImportError），
现在改为从 `src` 导入。

---

## 14. `num_tokens` 不能写死 49

ResNet-101 的下采样步长是 32，224² → 7×7 = 49 个 token，448² → 196。
最初 `ResNetGridEncoder.num_tokens` 直接返回 49，E3（448 消融）一旦接到 Transformer 解码器上，
二维位置嵌入表只有 49 行，会在构造期报错或（改错时）静默错位。

现在按 `image_size // 32` 计算，并让三个 caption 模型都从 `data.image_size` 读分辨率——
E3 只改 YAML 一处即可。`tests/test_models.py::test_resnet_token_count_scales_with_image_size` 覆盖 224/448/非法尺寸。
