# 待确认事项

工程规范要求：**遇到不确定的数据集细节，先建接口并记录，不自行编造**。以下是当前所有未确认项，
每条都写清"影响什么"与"怎么确认"。

状态标记：`待确认` / `部分确认` / `已确认（附依据）`

---

## 1. Food-500 Cap 的字段名与文件结构 —— `待确认`

**已知（来自论文与官方仓库说明，已核验）：**

* 官方发布 `finetune_data.json`（19,760 对）与 `evaluation_data.json`（4,940 对）；
* **只有 train / test 两段，没有验证集**；
* 图像需从 ISIA Food-500 单独获取，标注文件只给文件名；
* 每图 1 句人工描述，平均 18.57 词。

**未知：**

* 上述 JSON 里"图像路径"与"描述文本"两个键的**实际名字**；
* 顶层是数组还是 `{"data": [...]}` 这类对象；
* 一条记录是否可能带多句描述。

**影响：** `configs/data/food500.yaml` 的 `fields.image` / `fields.caption` 目前是占位值
（`TODO_image_key` / `TODO_caption_key`），`Food500CaptionDataset` 会因取不到字段而报错，
报错信息会列出记录里**实际存在的键**——照它改配置即可，无需改代码。

**怎么确认：**

```bash
python scripts/audit_data.py --config configs/data/food500.yaml --task caption --splits train,test
```

先把 `data.annotations_dir` 指向实际目录，脚本会打印字段齐全率与描述长度分布。

---

## 2. Food-500 Cap 图像可用性与 id 匹配率 —— `待确认`

论文只给文件名，图像要从 ISIA Food-500 里按 id 取。风险表（开题报告 5.12）写的判据是
**11/15 前确认下载入口有效且 id 匹配率 ≥95%**。

**怎么确认：** 抽样 200 个文件名，统计在已下载图像中的命中率；低于 95% 就按风险表的退路处理
（HF 镜像 → 自建 ISIA 子集并明确标注"非官方"）。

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

## 6. SPICE 运行环境 —— `待确认`

`SpiceScorer` 目前只做了"探测 Java 是否可用"，**没有实现 jar 调用**（`NotImplementedError`）。
原因：官方 jar 需要按其格式写临时文件，且依赖 Stanford Scene Graph Parser 的模型文件。

**两条路：**

1. 装 `pycocoevalcap`（含 `Spice` 包装）+ Java + jar，再把 `scripts/train_caption.py` 的 `build_spice` 换成
   该包装；
2. 不装，用 BLEU-4 + ROUGE-L + CIDEr-D 三项满足"至少三种指标"的下限，
   并在结题报告中说明原因（风险表的既定降级方案）。

当前实现**不会**因为 SPICE 缺失而返回 0：`metrics["SPICE"]` 为 `None`，`score` 自动退回 CIDEr-D，
并在 `metrics["spice_error"]` 里记录原因。

---

## 7. 模型 II 的实际显存与可行配置 —— `待确认（必须实测）`

表 5-1 的"15–17 GB"是**估算**。`scripts/train_qwen2vl.py --probe` 会输出：
每个 batch size 的峰值显存（`torch.cuda.max_memory_allocated`）、每步耗时、是否 OOM。

**未跑 M0 之前，禁止把该估算写进任何结论。**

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

## 10. 训练超参 —— `待确认（初始建议值）`

所有 YAML 里的 lr / batch size / epoch / patience 都是**未经实测的建议值**，
在 `configs/*/*.yaml` 里都有注释标注。首次真实训练后必须：

1. 用实测值替换并 commit；
2. 在结果表中注明"估算 vs 实测"的偏差（开题报告第 6 章末尾的要求）。
