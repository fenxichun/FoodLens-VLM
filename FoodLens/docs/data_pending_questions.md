# 待确认事项

工程规范要求：**遇到不确定的数据集细节，先建接口并记录，不自行编造**。以下是当前所有未确认项，
每条都写清"影响什么"与"怎么确认"。

状态标记：`待确认` / `部分确认` / `已确认（附依据）`

---

## 1. Food-500 Cap 的字段名与文件结构 —— `已确认`

**已确认（依据 `data/raw/food500/annotations/*.jsonl`，2026-11-15）：**

* 规范化后的 jsonl 字段为 `image` / `cat` / `caption`（官方 json 的 `filename` 已并入 `image`，含 `train/` 前缀）；
* 实测行数 train 19,877 / val 1,000 / test 4,938（官方只有 train/test 两段，val 由 train 切 1,000）；
* 每图 1 句参考，平均 18.57 词。

`configs/data/food500.yaml` 已按此填 `fields.image=image` / `fields.caption=caption`，
原来的 `TODO_image_key` / `TODO_caption_key` 占位值已删除。

原始记录（保留）：官方发布 `finetune_data.json`（19,760 对）与 `evaluation_data.json`（4,940 对），
与本地实测 19,877 + 4,938 有出入，以本地实测为准。

---

## 2. Food-500 Cap 图像可用性与 id 匹配率 —— `已确认`

图像取自 HF 镜像 `advancedcv/Food500Cap` 的图文一体 parquet（2.79 GB），
由 `work/convert_food500.py` 拆成 `data/raw/food500/images/{train,test}/`，无需再去 ISIA Food-500 匹配。

**实测：** 24,815 张图全部通过 JPEG 头校验；标注里有 318 条路径大小写与磁盘不一致
（train 301 / val 17 / test 0，Linux 上会 `FileNotFoundError`），已按真实目录名改写，原件备份为 `*_pre_casefix.jsonl`。

---

## 3. 类别体系的口径需向课程确认 —— `部分确认`

本地实测：158 类、训练 151 / 验证 100 / 测试 118、三集交集 89 类、
训练未见类 3 个（bread、pilaf、tuna salad）。
`metadata.visibility_source` 全部为 `derived_taxonomy_v1`，说明食材名经过**派生分类体系**映射。

**待确认：** `derived_taxonomy_v1` 是否是课程指定的标准映射；若是，考试/评分时是否要求使用它。

**影响：** 若课程要求另一套映射，`data/metadata/label_map.json` 必须重建，**且所有已训练模型作废**
（输出维度与索引绑死）。因此在确认前不要提交任何 checkpoint。

---

## 4. `visible_item_mass_coverage > 1` 的 6 条样本 —— `已确认（判断）`

实测最大 1.0199，全部来自同一道菜的不同拍摄（brussels sprouts 64 g + olives 62 g + celery 28 g = 154 g，
而 `total_weight_g` 为 151–152 g），超出 1.3%–2.0%，三项均为整数克。

**处理：** 判为逐项称重后分别取整的累计误差，不是体系性错误；
`compute_negative_weight` 对 >1 的输入按 1 处理（`clip`），报告中如实列出这 6 条。

**仍需确认：** 课程是否要求把这 6 条剔除。当前实现**不剔除**（保留数据、只做裁剪），
若要求剔除，在 `prepare_data.py` 加一处过滤即可。

---

## 5. macro-F1 主口径 109 类 —— `待确认`

本工程的实现是"测试集真实出现 ∩ 训练集频率 ≥5 次"，实测 109 类、覆盖测试集 98.8% 的标注项。
**这是本课题的解释，不是课程的硬性规定**。若课程规定 fixed 类别表（如 158 类全量），
`src/evaluation/pipelines.py` 的 `_build_scope` 需改成按传入类别集合计算。

---

## 6. SPICE 运行环境 —— `已确认（已实现）`

`SpiceScorer` 已实现 jar 调用（`src/evaluation/caption_metrics.py`）：OpenJDK 11 + `spice-1.0.jar`
+ Stanford Scene Graph Parser 依赖，用 `--set eval.spice_jar=...` 指定 jar 路径。
缺 jar 时**明确抛错**，不会返回 0；`metrics["score"]` 会退回 CIDEr-D 并在 `spice_error` 记录原因。
任务一测试集的 SPICE 已在最终评测中补齐（见 `FoodLens_任务一进展报告_20261117.md`）。

---

## 7. 模型 II 的实际显存与可行配置 —— `已确认（已实测）`

M0 探针实测（RTX 4090，bf16，448² 等效）：bs=1 峰值 5.26 GB、bs=2 6.50 GB、bs=4 **8.88 GB**（不 OOM，单步 0.877 s）。
开题估算的 15–17 GB 作废。训练采用 bs=4 × 梯度累积 4（等效 16）。
脚本：`scripts/probe_qwen2vl_m0.py --bs 1,2,4 --samples 200 --steps 20`。

---

## 8. 数据集字段（本地 Nutrition5k 学生版）—— `已确认`

实测 `annotations/annotations/{train,val,test}.jsonl`，字段如下（这也是
`configs/data/nutrition5k.yaml` 里 `fields` 的默认值）：

```
schema_version / dish_id / image / split / target{items[{name,weight_g}], total_weight_g,
total_calories_kcal, protein_g, fat_g, carbohydrate_g} / target_text / metadata{mass_warning,
visibility_source, visible_item_mass_coverage}
```

图像实际位于 `<工作区>/images/images/{train,val,test}/*.png`，而 `image` 字段是
`images/train/dish_x.png`，因此 `image_root` 应指向 `<工作区>/images`。
**这一点容易搞错**（多一层 `images/`），`check_environment.py` 会报告实际文件数。

---

## 9. "ARCTIC" 与课程教学代码的出处 —— `待确认`

本地 `image_caption.ipynb` 自述实现 "ARCTIC 模型"（ResNet-101 + GRU + 加性注意力）。
公开文献中未见该名称，判断为课程讲义中的项目代号。本工程只复用其**结构思路**，
不作为学术引用；报告中已按此口径声明。

---

## 10. 训练超参 —— `已确认（已按实测替换）`

初版 YAML 里的 lr / batch size / epoch / patience 是建议值；2026-11-16/17 的正式训练已按实测值落定
（如 caption 三结构 lr 3e-4 / 2e-4、bf16、早停 patience 5；模型 I 30 轮上限 patience 6），
配置即最终值，见 `configs/` 与三份进展报告的结果表。
