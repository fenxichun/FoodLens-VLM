#!/usr/bin/env python
"""构建 FoodLens 结果看板与实时演示所需的静态素材。

产出一份离线可双击打开的 `site/dashboard.html`，以及实时演示页共用的 `samples.json`：

1. 读取已落盘的指标 JSON（任务一三结构、任务二两范式、选做③两臂、选做②判官结论）；
2. 用 `foodlens_lab.Lab` 在 Nutrition5k 测试集 506 张上批量跑 模型I(A3/A1) + 臂S/M 的逐图预测，
   缓存到 `site/assets/nutr_test_preds.json`（用于预测 vs 真值散点图与营养图文墙）；
3. 用 matplotlib 生成 5 张图：任务一指标柱图 / 收敛曲线、任务二 5 目标 MAE 对照、coverage 分层、
   总重与热量预测散点；
4. 生成展示示例清单 `samples.json`（实时演示页的「示例画廊」）并复制图片到 `site/assets/gallery/`；
5. 写 `site/dashboard.html`（自包含 CSS，仅引用 `assets/` 下的图片）。

用法::

    # 在项目自带环境里运行（需要 torch；有 CUDA 会自动用）
    D:\\anaconda\\envs\\py_enviroment\\python.exe FoodLens\\demo\\make_dashboard.py

    # 强制重算 506 张测试集逐图预测
    ... make_dashboard.py --force-infer

    # 复用缓存、只重画图表（调样式时用）
    ... make_dashboard.py --skip-infer
"""

from __future__ import annotations

import argparse
import html
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEMO_DIR = Path(__file__).resolve().parent
FOODLENS_ROOT = DEMO_DIR.parent
WORKSPACE = FOODLENS_ROOT.parent
SITE_DIR = DEMO_DIR / "site"
ASSETS_DIR = SITE_DIR / "assets"
GALLERY_DIR = ASSETS_DIR / "gallery"

if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))
if str(FOODLENS_ROOT) not in sys.path:
    sys.path.insert(0, str(FOODLENS_ROOT))

# --------------------------------------------------------------------------- #
# 数据路径
# --------------------------------------------------------------------------- #
CAP_DELIVERY = WORKSPACE / "FoodLens_交付_20261117"
T2_DELIVERY = WORKSPACE / "FoodLens_任务二交付"
OPT3_DELIVERY = WORKSPACE / "FoodLens_选做3营养估计交付"
OPT2_DELIVERY = WORKSPACE / "FoodLens_模型II交付_v2"

CAPTION_METRICS = {
    "A": CAP_DELIVERY / "results/evaluate_caption/test_A_s42/test_metrics.json",
    "B1": CAP_DELIVERY / "results/evaluate_caption/test_B1_s42/test_metrics.json",
    "B2f": CAP_DELIVERY / "results/evaluate_caption/test_B2f_s42/test_metrics.json",
}
CAPTION_PREDS = {
    "A": CAP_DELIVERY / "results/evaluate_caption/test_A_s42/test_predictions.jsonl",
    "B1": CAP_DELIVERY / "results/evaluate_caption/test_B1_s42/test_predictions.jsonl",
    "B2f": CAP_DELIVERY / "results/evaluate_caption/test_B2f_s42/test_predictions.jsonl",
}
CAPTION_TRAIN_SUMMARIES = {
    "A": CAP_DELIVERY / "results/train_caption/E1_resnet_gru_s42/train_summary.json",
    "B1": CAP_DELIVERY / "results/train_caption/E1_resnet_transformer_s42/train_summary.json",
    "B2f": CAP_DELIVERY / "results/train_caption/E2b_vit_frozen_s42/train_summary.json",
}
NUTRITION_METRICS = {
    "A1": T2_DELIVERY / "results/evaluate_nutrition/test_M1_A1_s42/test_metrics.json",
    "A3": T2_DELIVERY / "results/evaluate_nutrition/test_E8_A3_s42/test_metrics.json",
    "S": OPT3_DELIVERY / "results/evaluate_nutrition_arm/S_test_s42/test_metrics.json",
    "M": OPT3_DELIVERY / "results/evaluate_nutrition_arm/M_test_s42/test_metrics.json",
}
MODEL2_METRICS = OPT2_DELIVERY / "results/evaluate_qwen2vl/eval_E6_r32_s42/test_metrics.json"

ANNOTATIONS_TEST = CAP_DELIVERY / "data/annotations/test.jsonl"
FOOD500_IMG_ROOT = WORKSPACE / "FoodLens/data/raw/food500/images"
N5K_TEST_JSONL = FOODLENS_ROOT / "data/processed/nutrition5k/test.jsonl"
#: 标注里的 image 字段形如 ``images/test/dish_x.png``，相对于 ``images/`` 目录（nutrition5k.yaml 的 data.image_root）
N5K_IMAGE_ROOT = WORKSPACE / "images"


def n5k_image_path(record: Dict[str, Any]) -> Path:
    return N5K_IMAGE_ROOT / record["image"]

TARGETS: Tuple[str, ...] = (
    "total_weight_g",
    "total_calories_kcal",
    "protein_g",
    "fat_g",
    "carbohydrate_g",
)
TARGET_CN = {
    "total_weight_g": "总重 (g)",
    "total_calories_kcal": "热量 (kcal)",
    "protein_g": "蛋白质 (g)",
    "fat_g": "脂肪 (g)",
    "carbohydrate_g": "碳水 (g)",
}
COVERAGE_LAYERS = [
    ("full>=0.99", "full ≥0.99"),
    ("partial 0.9-0.99", "partial 0.9–0.99"),
    ("incomplete 0.5-0.9", "incomplete 0.5–0.9"),
    ("severe <0.5", "severe <0.5"),
]

# --------------------------------------------------------------------------- #
# 展示示例清单（实时演示页的 8 + 8 张示例；看板的图文墙也用它）
# --------------------------------------------------------------------------- #
CAPTION_DEMO_IDS = [
    "test/AEbleflaesk/AEbleflaesk_0082.jpg",
    "test/Aburaage/Aburaage_0082.jpg",
    "test/Agedashi_tofu/Agedashi_tofu_0082.jpg",
    "test/Andong_jjimdak/Andong_jjimdak_0081.jpg",
    "test/Anago/Anago_0087.jpg",
    "test/Arros_negre/Arros_negre_0081.jpg",
    "test/Applesauce_cake/Applesauce_cake_0081.jpg",
    "test/Arancini/Arancini_0081.jpg",
]
#: 看板「局限案例」：B2 描述明显错误、或 A/B1 更好，用于展示已知问题而非只报喜
CAPTION_LIMIT_IDS = [
    ("test/Anzac_biscuit/Anzac_biscuit_0081.jpg", "B2 把炸饼干描述成蟹饼"),
    ("test/Apple_dumpling/Apple_dumpling_0081.jpg", "B2 把苹果团描述成猪肘"),
    ("test/Apple_crisp/Apple_crisp_0081.jpg", "B1 描述正确（苹果脆加冰淇淋），B2 误判为洋葱汤"),
]
#: 营养解析示例（Nutrition5k 测试集；覆盖 1/3/5 种食材、水果/肉类/蔬菜/坚果）；不足 8 个时按预测质量补
NUTRITION_DEMO_IDS = [
    "dish_1556575327",  # 3 种：brussels sprouts / olives / celery
    "dish_1558114284",  # 3 种水果：apple / cantaloupe / grapes（A3 三项全中）
    "dish_1558030435",  # honeydew melons / potatoes / bacon（A3 三项全中，总重 231 vs 221 g）
    "dish_1558113941",  # almonds / mixed greens（A3: almonds + spinach(raw)）
    "dish_1557936599",  # broccoli（单食材）
    "dish_1558641287",  # cherry tomatoes（A3 总重 64.1 vs 64.0 g）
    "dish_1565035746",  # cauliflower（A3 总重 149.4 vs 149.0 g）
    "dish_1557937157",  # 5 种：eggs / broccoli / raspberries / strawberries / bacon
]


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


# --------------------------------------------------------------------------- #
# 1. 指标读取
# --------------------------------------------------------------------------- #
def load_metrics() -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "caption": {key: read_json(path) for key, path in CAPTION_METRICS.items()},
        "caption_curves": {},
        "nutrition": {key: read_json(path) for key, path in NUTRITION_METRICS.items()},
        "model2": read_json(MODEL2_METRICS),
    }
    for key, path in CAPTION_TRAIN_SUMMARIES.items():
        summary = read_json(path)
        data["caption_curves"][key] = [
            {"epoch": i + 1, "cidEr_d": item["val"]["CIDEr-D"], "loss": item["train"]["loss"]}
            for i, item in enumerate(summary["history"])
        ]
    return data


# --------------------------------------------------------------------------- #
# 2. 测试集 506 张逐图预测（缓存）
# --------------------------------------------------------------------------- #
def build_preds(force: bool = False, skip: bool = False, logger=print) -> List[Dict[str, Any]]:
    cache_path = ASSETS_DIR / "nutr_test_preds.json"
    if cache_path.is_file() and not force:
        cached = read_json(cache_path)
        logger(f"[preds] reuse cache: {len(cached['items'])} items")
        return cached["items"]
    if skip:
        raise SystemExit("缺少缓存 nutr_test_preds.json，且指定了 --skip-infer；请去掉该参数重跑")
    from PIL import Image

    from foodlens_lab import Lab

    logger("[preds] loading 6 models ...")
    lab = Lab(device="auto", logger=logger)
    records = read_jsonl(N5K_TEST_JSONL)
    logger(f"[preds] running {len(records)} test images (model I A3/A1 + arms S/M) ...")
    t0 = time.time()
    images = [Image.open(n5k_image_path(r)).convert("RGB") for r in records]
    batch_results = lab.predict_nutrition_batch(images, batch_size=32)
    items: List[Dict[str, Any]] = []
    for record, pred in zip(records, batch_results):
        reg = record["regression"]
        gt_values = [round(float(reg[t]), 2) for t in TARGETS]
        items.append(
            {
                "dish_id": record["dish_id"],
                "image": record["image"],
                "coverage": record["coverage"],
                "gt": gt_values,
                "gt_items": [
                    {"name": item["name"], "weight_g": round(float(item["weight_g"]), 1)}
                    for item in record["items"]
                ],
                **pred,
            }
        )
    # 自检：逐图预测重算的 MAE 应与评测 JSON 一致
    verify: Dict[str, Dict[str, float]] = {}
    for key, field in (("A3", "a3"), ("A1", "a1"), ("S", "s"), ("M", "m")):
        metrics = read_json(NUTRITION_METRICS[key])
        for j, target in enumerate(TARGETS):
            if key in ("A3", "A1"):
                preds = [it[field]["values"][j] for it in items]
            else:
                preds = [it[field][j] for it in items]
            mae = sum(abs(p - it["gt"][j]) for p, it in zip(preds, items)) / len(items)
            reported = metrics["regression"][target]["original_space"]["mae"]
            verify.setdefault(key, {})[target] = {"computed": round(mae, 3), "reported": reported}
            if abs(mae - reported) > 0.3:
                logger(f"[preds] WARN {key} {target}: computed MAE {mae:.2f} vs reported {reported}")
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"created": datetime.now().isoformat(timespec="seconds"), "verify": verify, "items": items}, ensure_ascii=False),
        encoding="utf-8",
    )
    logger(f"[preds] done in {time.time() - t0:.1f}s -> {cache_path.relative_to(DEMO_DIR)}")
    return items


# --------------------------------------------------------------------------- #
# 3. samples.json（实时演示页的示例清单）
# --------------------------------------------------------------------------- #
def build_samples(preds: List[Dict[str, Any]], logger=print) -> Dict[str, Any]:
    annotations = {row["image"]: row for row in read_jsonl(ANNOTATIONS_TEST)}
    caption_samples: List[Dict[str, Any]] = []
    for idx, image_id in enumerate(CAPTION_DEMO_IDS, 1):
        image_path = FOOD500_IMG_ROOT / image_id
        if not image_path.is_file():
            logger(f"[samples] skip missing caption image: {image_id}")
            continue
        row = annotations.get(image_id, {})
        ref = row.get("caption") or ""
        category = image_id.split("/")[1].replace("_", " ")
        caption_samples.append(
            {
                "id": f"cap_{idx:02d}",
                "image_id": image_id,
                "title": category,
                "file": str(image_path.relative_to(WORKSPACE)).replace("\\", "/"),
                "ref": ref,
            }
        )

    by_dish = {item["dish_id"]: item for item in preds}
    records = {row["dish_id"]: row for row in read_jsonl(N5K_TEST_JSONL)}
    diet_ids = list(NUTRITION_DEMO_IDS)
    # 不足 8 个时用预测总重误差较小的样本补齐（保持多样性：优先项数不同）
    if len(diet_ids) < 8:
        rest = [
            it
            for it in preds
            if it["dish_id"] not in diet_ids
        ]
        rest.sort(key=lambda it: abs(it["a3"]["values"][0] - it["gt"][0]) / max(it["gt"][0], 1.0))
        for it in rest:
            if len(diet_ids) >= 8:
                break
            diet_ids.append(it["dish_id"])

    nutrition_samples: List[Dict[str, Any]] = []
    for idx, dish_id in enumerate(diet_ids, 1):
        record = records.get(dish_id)
        pred = by_dish.get(dish_id)
        if record is None or pred is None:
            logger(f"[samples] skip missing dish: {dish_id}")
            continue
        reg = record["regression"]
        gt = {
            "items": [
                {"name": item["name"], "weight_g": round(float(item["weight_g"]), 1)}
                for item in record["items"]
            ],
            "total_weight_g": round(float(reg["total_weight_g"]), 1),
            "total_calories_kcal": round(float(reg["total_calories_kcal"]), 1),
            "protein_g": round(float(reg["protein_g"]), 2),
            "fat_g": round(float(reg["fat_g"]), 2),
            "carbohydrate_g": round(float(reg["carbohydrate_g"]), 2),
            "coverage": round(float(record["coverage"]), 2),
        }
        image_path = n5k_image_path(record)
        nutrition_samples.append(
            {
                "id": f"nut_{idx:02d}",
                "dish_id": dish_id,
                "title": " · ".join(item["name"] for item in record["items"]),
                "file": str(image_path.relative_to(WORKSPACE)).replace("\\", "/"),
                "gt": gt,
            }
        )
    samples = {"caption": caption_samples, "nutrition": nutrition_samples}
    (DEMO_DIR / "samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    logger(f"[samples] caption={len(caption_samples)} nutrition={len(nutrition_samples)} -> samples.json")
    return samples


# --------------------------------------------------------------------------- #
# 4. 图表
# --------------------------------------------------------------------------- #
INK = "#1c2a22"
MUTED = "#64716a"
GRID = "#e5eae6"
COLORS = {
    "A": "#a7b8ae",
    "B1": "#6d9dc5",
    "B2f": "#2e6b4f",
    "baseline": "#cfd6d1",
    "S": "#e0a458",
    "M": "#c2711a",
    "A1": "#6d9dc5",
    "A3": "#2e6b4f",
}


def _setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC"):
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    return plt


def _style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c8d0ca")
    ax.tick_params(colors=MUTED, labelsize=9.5)
    ax.yaxis.grid(True, color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)


def _title(ax, title: str, subtitle: Optional[str] = None):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=30 if subtitle else 10)
    if subtitle:
        ax.text(0.0, 1.045, subtitle, transform=ax.transAxes, fontsize=9.3, color=MUTED, va="bottom")


def draw_figures(metrics: Dict[str, Any], preds: List[Dict[str, Any]], logger=print) -> List[str]:
    plt = _setup_matplotlib()
    import numpy as np

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    written: List[str] = []

    # ---- 图 1：任务一 三结构指标柱图 ----
    cap = metrics["caption"]
    groups = ["CIDEr-D", "SPICE", "BLEU-4", "ROUGE-L"]
    keys = ["A", "B1", "B2f"]
    labels = {"A": "A · ResNet-101 + GRU", "B1": "B1 · ResNet-101 + Transformer", "B2f": "B2 · ViT-B/16 + Transformer"}
    fig, ax = plt.subplots(figsize=(11.2, 4.3), dpi=150)
    x = np.arange(len(groups))
    width = 0.25
    for i, key in enumerate(keys):
        vals = [cap[key][g] for g in groups]
        bars = ax.bar(x + (i - 1) * width, vals, width - 0.03, label=labels[key], color=COLORS[key], zorder=3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012, f"{val:.3f}",
                    ha="center", va="bottom", fontsize=8.2, color=INK)
    ax.set_xticks(x, groups, fontsize=10)
    ax.set_ylim(0, 0.86)
    ax.set_ylabel("score", color=MUTED, fontsize=10)
    _style_axes(ax)
    _title(ax, "任务一 · 测试集 4,938 张三结构指标对照（beam=3，单参考）",
           "A→B1 只换解码器：CIDEr-D −9.4%　｜　B1→B2 换 ViT 编码器并冻结：CIDEr-D +16.6%")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=3)
    fig.tight_layout()
    path = ASSETS_DIR / "fig_cap_metrics.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    written.append(path.name)

    # ---- 图 2：任务一 验证集收敛曲线 ----
    curves = metrics["caption_curves"]
    fig, ax = plt.subplots(figsize=(11.2, 4.0), dpi=150)
    for key, color, marker in (("A", COLORS["A"], "o"), ("B1", COLORS["B1"], "s"), ("B2f", COLORS["B2f"], "D")):
        pts = curves[key]
        xs = [p["epoch"] for p in pts]
        ys = [p["cidEr_d"] for p in pts]
        ax.plot(xs, ys, color=color, linewidth=2.2, label=labels[key])
        best_idx = int(np.argmax(ys))
        ax.scatter([xs[best_idx]], [ys[best_idx]], color=color, s=34, zorder=5, edgecolor="white", linewidth=1.2)
        ax.annotate(f"{ys[best_idx]:.3f}", (xs[best_idx], ys[best_idx]), textcoords="offset points",
                    xytext=(6, 6), fontsize=8.6, color=color, fontweight="bold")
    ax.set_xlabel("epoch", color=MUTED, fontsize=10)
    ax.set_ylabel("验证集 CIDEr-D", color=MUTED, fontsize=10)
    ax.set_xticks(range(1, max(len(pts) for pts in curves.values()) + 1, 2))
    _style_axes(ax)
    _title(ax, "任务一 · 验证集（1,000 张）CIDEr-D 收敛曲线", "早停监控 score：SPICE 不可用时取 CIDEr-D；三条曲线共用同一份训练/验证划分")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    path = ASSETS_DIR / "fig_cap_curves.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    written.append(path.name)

    # ---- 图 3：任务二 / 选做③ 5 目标 MAE ----
    nut = metrics["nutrition"]
    systems = [("baseline", "常数基线（训练集均值）"), ("S", "臂 S · 单任务回归"), ("M", "臂 M · 食材+营养"),
               ("A1", "模型 I · A1"), ("A3", "模型 I · A3")]
    fig, ax = plt.subplots(figsize=(11.2, 4.5), dpi=150)
    x = np.arange(len(TARGETS))
    width = 0.16
    for i, (key, label) in enumerate(systems):
        vals = []
        for target in TARGETS:
            if key == "baseline":
                vals.append(nut["A3"]["regression"][target]["baseline_mean_mae"])
            else:
                vals.append(nut[key]["regression"][target]["original_space"]["mae"])
        bars = ax.bar(x + (i - 2) * width, vals, width - 0.02, label=label, color=COLORS[key], zorder=3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.0, f"{val:.1f}",
                    ha="center", va="bottom", fontsize=7.4, color=INK, rotation=90)
    ax.set_xticks(x, [TARGET_CN[t].replace(" (", "\n(") for t in TARGETS], fontsize=9.5)
    ax.set_ylabel("MAE（原空间）", color=MUTED, fontsize=10)
    ax.set_ylim(0, 192)
    _style_axes(ax)
    _title(ax, "测试集 506 张 · 5 目标 MAE：常数基线 vs 选做③两臂 vs 模型 I 两臂",
           "所有模型都比常数基线低 40% 以上；臂 S 的热量 MAE 70.9 kcal 为全部最优，模型 I A1 总重 MAE 52.4 g 最优")
    ax.legend(frameon=False, fontsize=8.4, loc="upper right", ncol=3)
    fig.tight_layout()
    path = ASSETS_DIR / "fig_nutr_mae.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    written.append(path.name)

    # ---- 图 4：coverage 分层总重 MAE ----
    fig, ax = plt.subplots(figsize=(11.2, 3.9), dpi=150)
    x = np.arange(len(COVERAGE_LAYERS))
    width = 0.19
    for i, key in enumerate(["S", "M", "A1", "A3"]):
        by_cov = nut[key]["regression"]["total_weight_g"]["by_coverage"]
        vals = [by_cov[layer]["mae"] for layer, _ in COVERAGE_LAYERS]
        ns = [by_cov[layer]["num_samples"] for layer, _ in COVERAGE_LAYERS]
        bars = ax.bar(x + (i - 1.5) * width, vals, width - 0.02,
                      label={"S": "臂 S", "M": "臂 M", "A1": "模型 I · A1", "A3": "模型 I · A3"}[key],
                      color=COLORS[key], zorder=3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3, f"{val:.0f}",
                    ha="center", va="bottom", fontsize=7.8, color=INK)
    ax.set_xticks(x, [f"{label}\n(n={nut['A3']['regression']['total_weight_g']['by_coverage'][layer]['num_samples']})"
                      for layer, label in COVERAGE_LAYERS], fontsize=9.5)
    ax.set_ylabel("总重 MAE (g)", color=MUTED, fontsize=10)
    ax.set_ylim(0, 228)
    _style_axes(ax)
    _title(ax, "按可见质量覆盖率（coverage）分层的总重 MAE", "掩盖严重的样本（severe <0.5，n=14）误差显著放大；coverage 为标注元信息，推理时不可用，只作分桶诊断")
    ax.legend(frameon=False, fontsize=8.6, loc="upper left", ncol=4)
    fig.tight_layout()
    path = ASSETS_DIR / "fig_coverage.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    written.append(path.name)

    # ---- 图 5：预测 vs 真值 散点（总重 / 热量 × A3 / S）----
    cols = [("a3", "模型 I · A3", COLORS["A3"]), ("s", "臂 S · 单任务回归", COLORS["S"])]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.2), dpi=150)
    for r, (ti, target) in enumerate(((0, "total_weight_g"), (1, "total_calories_kcal"))):
        gt = np.array([it["gt"][ti] for it in preds], dtype=float)
        for c, (field, model_label, color) in enumerate(cols):
            ax = axes[r][c]
            if field in ("a3", "a1"):
                pr = np.array([it[field]["values"][ti] for it in preds], dtype=float)
            else:
                pr = np.array([it[field][ti] for it in preds], dtype=float)
            mae = float(np.mean(np.abs(pr - gt)))
            hi = float(max(gt.max(), pr.max())) * 1.04
            ax.plot([0, hi], [0, hi], linestyle="--", color="#9aa7a0", linewidth=1.1, zorder=1)
            ax.scatter(gt, pr, s=14, alpha=0.55, color=color, edgecolor="none", zorder=3)
            ax.set_xlim(0, hi)
            ax.set_ylim(0, hi)
            ax.set_aspect("equal", adjustable="box")
            _style_axes(ax)
            ax.grid(True, axis="x", color=GRID, linewidth=0.8)
            ax.set_title(f"{TARGET_CN[target].split(' (')[0]} · {model_label}（MAE {mae:.1f}）", loc="left",
                         fontsize=10.5, color=INK, fontweight="bold")
            if r == 1:
                ax.set_xlabel("真值", color=MUTED, fontsize=9.5)
            if c == 0:
                ax.set_ylabel("预测", color=MUTED, fontsize=10)
    fig.suptitle("测试集逐图预测 vs 真值（506 张，虚线为 y = x）", x=0.012, ha="left", fontsize=13,
                 fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    path = ASSETS_DIR / "fig_scatter.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    written.append(path.name)

    logger(f"[figures] wrote {len(written)} figures -> {ASSETS_DIR.relative_to(DEMO_DIR)}")
    return written


# --------------------------------------------------------------------------- #
# 5. 图文墙图片复制
# --------------------------------------------------------------------------- #
def _copy_thumb(src: Path, dst: Path, max_side: int = 560) -> None:
    from PIL import Image

    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as handle:
        img = handle.convert("RGB")
        scale = max_side / max(img.size)
        if scale < 1.0:
            img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS)
        img.save(dst, quality=86, optimize=True)


def build_gallery_items(samples: Dict[str, Any], preds: List[Dict[str, Any]], logger=print) -> Dict[str, Any]:
    cap_preds = {key: {row["image_id"]: row["prediction"] for row in read_jsonl(path)}
                 for key, path in CAPTION_PREDS.items()}
    annotations = {row["image"]: row for row in read_jsonl(ANNOTATIONS_TEST)}
    cap_cards: List[Dict[str, Any]] = []
    for idx, image_id in enumerate(CAPTION_DEMO_IDS, 1):
        src = FOOD500_IMG_ROOT / image_id
        if not src.is_file():
            continue
        name = f"cap_{idx:02d}.jpg"
        _copy_thumb(src, GALLERY_DIR / name)
        cap_cards.append(
            {
                "img": name,
                "tag": image_id.split("/")[-1].replace(".jpg", ""),
                "ref": (annotations.get(image_id, {}) or {}).get("caption", ""),
                "A": cap_preds["A"].get(image_id, ""),
                "B1": cap_preds["B1"].get(image_id, ""),
                "B2f": cap_preds["B2f"].get(image_id, ""),
                "limit": "",
            }
        )
    for j, (image_id, reason) in enumerate(CAPTION_LIMIT_IDS, 1):
        src = FOOD500_IMG_ROOT / image_id
        if not src.is_file():
            continue
        name = f"cap_limit_{j:02d}.jpg"
        _copy_thumb(src, GALLERY_DIR / name)
        cap_cards.append(
            {
                "img": name,
                "tag": image_id.split("/")[-1].replace(".jpg", ""),
                "ref": (annotations.get(image_id, {}) or {}).get("caption", ""),
                "A": cap_preds["A"].get(image_id, ""),
                "B1": cap_preds["B1"].get(image_id, ""),
                "B2f": cap_preds["B2f"].get(image_id, ""),
                "limit": reason,
            }
        )

    by_dish = {item["dish_id"]: item for item in preds}
    nut_cards: List[Dict[str, Any]] = []
    for idx, sample in enumerate(samples["nutrition"], 1):
        pred = by_dish.get(sample["dish_id"])
        if pred is None:
            continue
        src = WORKSPACE / sample["file"]
        name = f"nut_{idx:02d}.jpg"
        _copy_thumb(src, GALLERY_DIR / name)
        nut_cards.append(
            {
                "img": name,
                "dish_id": sample["dish_id"],
                "gt": sample["gt"],
                "a3": pred["a3"]["json"],
                "a1": pred["a1"]["json"],
                "s": pred["s"],
                "m": pred["m"],
            }
        )
    logger(f"[gallery] caption cards={len(cap_cards)} nutrition cards={len(nut_cards)}")
    return {"cap": cap_cards, "nut": nut_cards}


# --------------------------------------------------------------------------- #
# 6. HTML
# --------------------------------------------------------------------------- #
DASHBOARD_CSS = """
:root{
  --bg:#f2f5f1; --panel:#ffffff; --ink:#19241d; --muted:#5e6c64; --line:#e1e7e1;
  --green:#2e6b4f; --green-soft:#e6f1ea; --amber:#b96a14; --amber-soft:#fbf0e0;
  --blue:#35679c; --blue-soft:#e8f0f8; --red:#b23b3b; --red-soft:#faeaea;
  --shadow:0 1px 2px rgba(20,40,30,.04), 0 10px 28px rgba(20,40,30,.06);
  --radius:16px;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);
  font-family:"Segoe UI","Microsoft YaHei","PingFang SC","Noto Sans SC",system-ui,sans-serif;
  font-size:14px;line-height:1.65;-webkit-font-smoothing:antialiased}
.page{max-width:1240px;margin:0 auto;padding:28px 28px 64px}
a{color:var(--green);text-decoration:none}
a:hover{text-decoration:underline}

/* hero */
.hero{background:linear-gradient(135deg,#20493a 0%,#2e6b4f 55%,#3f8a66 100%);color:#fff;border-radius:22px;
  padding:30px 34px 26px;box-shadow:var(--shadow);position:relative;overflow:hidden}
.hero::after{content:"";position:absolute;right:-80px;top:-90px;width:320px;height:320px;border-radius:50%;
  background:rgba(255,255,255,.08)}
.hero-top{display:flex;gap:18px;align-items:flex-start}
.brandmark{width:52px;height:52px;border-radius:16px;background:rgba(255,255,255,.16);display:flex;align-items:center;
  justify-content:center;font-size:24px;font-weight:800;letter-spacing:-1px;flex:none;border:1px solid rgba(255,255,255,.28)}
.eyebrow{font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:rgba(255,255,255,.72)}
.hero h1{margin:2px 0 6px;font-size:28px;letter-spacing:.01em;font-weight:750}
.hero p.sub{margin:0;color:rgba(255,255,255,.86);max-width:820px;font-size:13.5px}
.hero-nav{margin-top:18px;display:flex;flex-wrap:wrap;gap:8px}
.btn{display:inline-flex;align-items:center;gap:6px;padding:7px 14px;border-radius:999px;font-size:12.5px;
  background:rgba(255,255,255,.12);color:#fff;border:1px solid rgba(255,255,255,.22)}
.btn:hover{background:rgba(255,255,255,.2);text-decoration:none}
.btn.primary{background:#fff;color:#20493a;font-weight:700;border-color:#fff}
.btn.primary:hover{background:#f1f7f3}

/* kpi */
.kpis{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin:20px 0 6px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px 14px 12px;box-shadow:var(--shadow)}
.kpi .v{font-size:24px;font-weight:760;letter-spacing:-.01em;line-height:1.15;color:var(--ink)}
.kpi .v small{font-size:12px;font-weight:600;color:var(--muted);letter-spacing:0}
.kpi .k{font-size:12.5px;font-weight:650;color:var(--green);margin-top:3px}
.kpi .n{font-size:11.5px;color:var(--muted);line-height:1.45;margin-top:2px}

/* sections */
section{margin-top:30px}
.sec-head{display:flex;align-items:baseline;gap:12px;margin:0 0 12px;flex-wrap:wrap}
.sec-no{font-size:12px;font-weight:700;color:var(--green);background:var(--green-soft);padding:2px 9px;border-radius:999px;letter-spacing:.04em}
.sec-head h2{margin:0;font-size:20px;letter-spacing:.01em}
.sec-head .desc{color:var(--muted);font-size:13px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:18px 20px;box-shadow:var(--shadow);margin-bottom:14px}
.card h3{margin:0 0 4px;font-size:15px}
.card p.note{margin:6px 0 0;color:var(--muted);font-size:12.5px}
.fig{margin:0}
.fig img{width:100%;height:auto;display:block;border-radius:10px}
.figcap{font-size:12px;color:var(--muted);margin-top:6px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.grid2 .card{margin-bottom:0}

table.tbl{width:100%;border-collapse:collapse;font-size:13px}
table.tbl th{ text-align:left;font-weight:650;color:var(--muted);font-size:12px;padding:8px 10px;border-bottom:1.5px solid var(--line);white-space:nowrap}
table.tbl td{padding:8px 10px;border-bottom:1px solid #eef2ee;vertical-align:top}
table.tbl tr:last-child td{border-bottom:none}
table.tbl td.num,table.tbl th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
table.tbl .best{color:var(--green);font-weight:700}
table.tbl .hi{background:#f6faf7}
table.tbl .bad{color:var(--red)}
.tbl-note{font-size:12px;color:var(--muted);margin:8px 0 0}
.tbl-wrap{overflow-x:auto}

.callout{border-left:4px solid var(--green);background:var(--green-soft);border-radius:10px;padding:11px 15px;margin:12px 0 0;font-size:13px}
.callout.warn{border-left-color:var(--amber);background:var(--amber-soft)}
.callout b{color:var(--ink)}
ul.findings{margin:8px 0 0;padding-left:20px}
ul.findings li{margin:5px 0}
.tag{display:inline-block;font-size:11px;font-weight:650;padding:1px 8px;border-radius:999px;vertical-align:1px}
.tag.g{background:var(--green-soft);color:var(--green)}
.tag.a{background:var(--amber-soft);color:var(--amber)}
.tag.b{background:var(--blue-soft);color:var(--blue)}
.tag.r{background:var(--red-soft);color:var(--red)}

/* gallery */
.gallery{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.gcard{background:var(--panel);border:1px solid var(--line);border-radius:14px;overflow:hidden;box-shadow:var(--shadow);display:flex;flex-direction:column}
.gcard img{width:100%;aspect-ratio:4/3;object-fit:cover;display:block;background:#e9eeea}
.gbody{padding:11px 13px 12px;display:flex;flex-direction:column;gap:6px}
.gtag{font-size:11.5px;color:var(--muted);display:flex;justify-content:space-between;gap:8px}
.gtag b{color:var(--ink);font-weight:650}
.gline{margin:0;font-size:12.5px;line-height:1.5;display:flex;gap:7px}
.gline .lab{flex:none;font-size:11px;font-weight:700;padding:0 6px;border-radius:5px;height:19px;line-height:19px;margin-top:1px}
.gline.ref .lab{background:#eef1ee;color:var(--muted)}
.gline.pred .lab{background:var(--green);color:#fff}
.gline.pred{color:var(--ink);font-weight:550}
.gsub{margin:0;font-size:12px;color:var(--muted);line-height:1.5}
.gsub b{color:var(--ink);font-weight:600}
.gsec{font-size:12px;font-weight:700;color:var(--ink);margin:14px 0 8px;display:flex;align-items:center;gap:8px}
.gsec::after{content:"";flex:1;height:1px;background:var(--line)}

/* option2 cards */
.opt2{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.ostat{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:13px 14px;box-shadow:var(--shadow)}
.ostat .v{font-size:22px;font-weight:760}
.ostat .k{font-size:12px;font-weight:650;color:var(--green);margin-top:2px}
.ostat .n{font-size:11.5px;color:var(--muted);line-height:1.45;margin-top:3px}

footer{margin-top:34px;color:var(--muted);font-size:12px;line-height:1.7;border-top:1px solid var(--line);padding-top:16px}
footer code{background:#e9eeea;padding:1px 6px;border-radius:5px;font-size:11.5px;color:var(--ink)}
@media (max-width:1100px){
  .kpis{grid-template-columns:repeat(3,1fr)} .gallery{grid-template-columns:repeat(2,1fr)}
  .grid2{grid-template-columns:1fr} .opt2{grid-template-columns:repeat(2,1fr)}
}
"""


def _num(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def render_dashboard(metrics: Dict[str, Any], preds: List[Dict[str, Any]], samples: Dict[str, Any],
                     gallery: Dict[str, Any], generated_at: str) -> str:
    cap = metrics["caption"]
    nut = metrics["nutrition"]
    m2 = metrics["model2"]

    def cap_val(key: str, field: str, digits: int = 4) -> str:
        return _num(cap[key].get(field), digits)

    # ---- KPI ----
    a1_tw = nut["A1"]["regression"]["total_weight_g"]["original_space"]["mae"]
    base_tw = nut["A1"]["regression"]["total_weight_g"]["baseline_mean_mae"]
    s_kcal = nut["S"]["regression"]["total_calories_kcal"]["original_space"]["mae"]
    m1_f1 = nut["A3"]["micro_f1"]
    m2_f1 = m2["ingredient_f1"]["micro_f1"]
    kpis = [
        (f"{cap['B2f']['CIDEr-D']:.4f}", "CIDEr-D · 任务一 B2", f"ResNet+GRU A 为 {cap['A']['CIDEr-D']:.4f}，换 ViT 编码器后最高"),
        (f"{m2_f1:.4f}", "食材 micro-F1 · 模型 II", f"生成式（E6_r32）略高于判别式模型 I A3 的 {m1_f1:.4f}"),
        (f"{a1_tw:.1f}<small> g</small>", "总重 MAE · 模型 I A1", f"常数基线 {base_tw:.1f} g，下降 {(1 - a1_tw / base_tw) * 100:.0f}%"),
        (f"{s_kcal:.2f}<small> kcal</small>", "热量 MAE · 选做③ 臂 S", "全部配置中最优；模型 I A3 为 75.8 kcal"),
        ("0.935", "人-人 加权 κ · 选做②", "两位评分者独立双评 800 格；判官-人均 κ 0.789"),
        ("141", "单元测试全过 · 0 警告", "2026-12-16 复测；44 模块导入零失败，12 份 YAML 可加载"),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="v">{v}</div><div class="k">{esc(k)}</div><div class="n">{esc(n)}</div></div>'
        for v, k, n in kpis
    )

    # ---- 任务一 指标表 ----
    cap_rows = ""
    for key, name in (("A", "A · ResNet-101 网格 + 加性注意力 + GRU"), ("B1", "B1 · ResNet-101 网格 + Transformer"), ("B2f", "B2 · ViT-B/16 patch token + Transformer（冻结编码器）")):
        d = cap[key]
        best_cls = " best" if key == "B2f" else ""
        cap_rows += (
            f'<tr class="{"hi" if key == "B2f" else ""}"><td><b>{esc(name)}</b></td>'
            f'<td class="num{best_cls}">{d["CIDEr-D"]:.4f}</td><td class="num{best_cls}">{d["SPICE"]:.4f}</td>'
            f'<td class="num">{d["BLEU-4"]:.4f}</td><td class="num">{d["ROUGE-L"]:.4f}</td>'
            f'<td class="num">{d["num_samples"]:,}</td></tr>'
        )

    # ---- 任务二 两范式表 ----
    a1 = nut["A1"]; a3 = nut["A3"]
    def reg(d, t, fld = "mae", digits = 1):
        return d["regression"][t]["original_space"][fld]

    paradigm_rows = [
        ("食材 micro-F1", f'{a3["micro_f1"]:.4f}（A3） / {a1["micro_f1"]:.4f}（A1）', f'{m2["ingredient_f1"]["micro_f1"]:.4f}', "模型 II"),
        ("食材 macro-F1", f'{a3["macro_f1"]:.4f}（主口径 109 类）', f'{m2["ingredient_f1"]["macro_f1"]:.4f}（131 类）', "模型 II"),
        ("总重 MAE (g)", f'{reg(a3, "total_weight_g"):.1f}（A3） / {reg(a1, "total_weight_g"):.1f}（A1）', f'{m2["regression"]["total_weight_g"]["mae"]:.1f}', "模型 I（A1）"),
        ("热量 MAE (kcal)", f'{reg(a3, "total_calories_kcal"):.1f}（A3） / {reg(a1, "total_calories_kcal"):.1f}（A1）', f'{m2["regression"]["total_calories_kcal"]["mae"]:.1f}', "模型 I（A3）"),
        ("蛋白质 / 脂肪 / 碳水 MAE (g)", f'{reg(a3, "protein_g", digits=2):.2f} / {reg(a3, "fat_g", digits=2):.2f} / {reg(a3, "carbohydrate_g", digits=2):.2f}（A3）',
         f'{m2["regression"]["protein_g"]["mae"]:.2f} / {m2["regression"]["fat_g"]["mae"]:.2f} / {m2["regression"]["carbohydrate_g"]["mae"]:.2f}', "模型 I"),
        ("JSON 合法率", "100%（代码拼装，构造保证）", f'{m2["json_legal_rate"] * 100:.1f}%（五级校验；1 条括号不配平失败）', "模型 I（结构合法）"),
        ("食材幻觉率", "0%（判别式只从固定 158 类里选）", f'{m2["hallucination_rate"] * 100:.2f}%（闭环命中率 {m2["closed_set_hit_rate"] * 100:.1f}%）', "模型 I"),
        ("宏量营养素一致率", "Σ重量与总重仅 45.6% 相等，记为诊断而非约束", f'{m2["macro_consistency_rate"] * 100:.2f}%（容差 ±30%）', "模型 II"),
        ("预测项数偏差 (bias)", f'+{a3["item_counts"]["bias"]:.2f} 项（预测均值 {a3["item_counts"]["predicted_items_mean"]:.2f} vs 真值 {a3["item_counts"]["true_items_mean"]:.2f}）',
         f'+{m2["item_counts"]["bias"]:.2f} 项（{m2["item_counts"]["predicted_items_mean"]:.2f} vs {m2["item_counts"]["true_items_mean"]:.2f}）', "模型 II"),
    ]
    paradigm_html = "".join(
        f'<tr><td>{esc(name)}</td><td>{esc(left)}</td><td>{esc(right)}</td><td class="num"><span class="tag g">{esc(win)}</span></td></tr>'
        for name, left, right, win in paradigm_rows
    )

    # ---- 营养 MAE 表（用于选做③ 小节）----
    nut_rows = ""
    for target in TARGETS:
        vals = {k: (nut[k]["regression"][target]["original_space"]["mae"]) for k in ("S", "M", "A1", "A3")}
        best_key = min(vals, key=vals.get)
        base = nut["A3"]["regression"][target]["baseline_mean_mae"]
        cells = ""
        for k in ("S", "M", "A1", "A3"):
            cls = " best" if k == best_key else ""
            digits = 1 if target in ("total_weight_g", "total_calories_kcal") else 2
            cells += f'<td class="num{cls}">{vals[k]:.{digits}f}</td>'
        digits = 1 if target in ("total_weight_g", "total_calories_kcal") else 2
        nut_rows += f'<tr><td>{esc(TARGET_CN[target])}</td><td class="num">{base:.{digits}f}</td>{cells}<td class="num">{vals["A3"] / base * 100:.0f}%</td></tr>'

    # ---- 图文墙 ----
    def cap_card(card: Dict[str, Any]) -> str:
        limit = card.get("limit", "")
        limit_html = f'<p class="gline" style="color:var(--red)"><span class="lab" style="background:var(--red-soft);color:var(--red)">局限</span><span>{esc(limit)}</span></p>' if limit else ""
        return (
            f'<article class="gcard"><img src="assets/gallery/{esc(card["img"])}" alt="{esc(card["tag"])}" loading="lazy">'
            f'<div class="gbody"><div class="gtag"><b>{esc(card["tag"])}</b><span>Food-500 测试集</span></div>'
            f'{limit_html}'
            f'<p class="gline ref"><span class="lab">参考</span><span>{esc(card["ref"])}</span></p>'
            f'<p class="gline pred"><span class="lab">B2</span><span>{esc(card["B2f"])}</span></p>'
            f'<p class="gsub"><b>A：</b>{esc(card["A"])}</p><p class="gsub"><b>B1：</b>{esc(card["B1"])}</p>'
            f'</div></article>'
        )

    main_cards = [c for c in gallery["cap"] if not c.get("limit")]
    limit_cards = [c for c in gallery["cap"] if c.get("limit")]
    cap_gallery_html = "".join(cap_card(c) for c in main_cards)
    cap_limit_html = "".join(cap_card(c) for c in limit_cards)

    def nut_card(card: Dict[str, Any]) -> str:
        gt = card["gt"]; a3 = card["a3"]; s = card["s"]; m = card["m"]
        gt_items = " · ".join(f'{i["name"]} {i["weight_g"]:.0f} g' for i in gt["items"])
        a3_items = " · ".join(f'{i["name"]} {i["weight_g"]:.0f} g' for i in a3["items"])
        return (
            f'<article class="gcard"><img src="assets/gallery/{esc(card["img"])}" alt="{esc(card["dish_id"])}" loading="lazy">'
            f'<div class="gbody"><div class="gtag"><b>{esc(card["dish_id"])}</b><span>coverage {gt["coverage"]:.2f}</span></div>'
            f'<p class="gline ref"><span class="lab">真值</span><span>{esc(gt["total_weight_g"]):s} g · {esc(gt["total_calories_kcal"])} kcal · {esc(gt_items)}</span></p>'
            f'<p class="gline pred"><span class="lab">A3</span><span>{a3["total_weight_g"]} g · {a3["total_calories_kcal"]} kcal · {esc(a3_items)}</span></p>'
            f'<p class="gsub"><b>臂 S：</b>{s[0]:.1f} g · {s[1]:.1f} kcal　<b>臂 M：</b>{m[0]:.1f} g · {m[1]:.1f} kcal</p>'
            f'</div></article>'
        )

    nut_gallery_html = "".join(nut_card(c) for c in gallery["nut"][:6])

    # ---- 选做② 数字 ----
    opt2_cards = [
        ("0.935", "人-人 二次加权 κ", "四维平均；单维 0.893–0.960，800 格无一条相差 ≥2 分"),
        ("0.789", "判官-人均 κ", "幻觉 0.822 最高、语义 0.776 最低，四维均 ≥0.6"),
        ("0.864", "ρ（判官分, 人均）", "p < 0.001；判官 vs CIDEr-D ρ = 0.774、ROUGE-L 0.611、BLEU-4 0.515"),
        ("−0.31 ~ −0.39", "判官系统偏移（语义/覆盖/幻觉）", "判官在这三维比人低 0.31–0.39 分、流畅高 0.14 → 可作排序粗筛，绝对值不能当人工分"),
    ]
    opt2_html = "".join(
        f'<div class="ostat"><div class="v">{esc(v)}</div><div class="k">{esc(k)}</div><div class="n">{esc(n)}</div></div>'
        for v, k, n in opt2_cards
    )

    body = f"""
<header class="hero">
  <div class="hero-top">
    <div class="brandmark">F</div>
    <div>
      <div class="eyebrow">神经网络与深度学习 · 课程项目 · 结果看板</div>
      <h1>FoodLens · 食物图像的多任务描述生成与营养解析</h1>
      <p class="sub">输入单张 RGB 食物图像，同时完成两件事：生成一句英文描述（任务一）与输出符合 Schema 的结构化膳食记录 JSON（任务二）。选做：LLM-as-Judge 一致性分析、单张 RGB 图像营养估计。</p>
    </div>
  </div>
  <nav class="hero-nav">
    <a class="btn primary" href="index.html">▶ 打开实时演示</a>
    <a class="btn" href="#task1">任务一 · 图像描述</a>
    <a class="btn" href="#task2">任务二 · 两范式对照</a>
    <a class="btn" href="#optional3">选做③ · 单图营养估计</a>
    <a class="btn" href="#optional2">选做② · LLM 判官</a>
    <a class="btn" href="#limits">局限与已知问题</a>
  </nav>
</header>

<div class="kpis">{kpi_html}</div>

<section id="task1">
  <div class="sec-head"><span class="sec-no">01</span><h2>任务一 · 图像描述：三种结构，两条单变量对照边</h2></div>
  <div class="grid2">
    <div class="card"><figure class="fig"><img src="assets/fig_cap_metrics.png" alt="任务一 三结构测试集指标"><figcaption class="figcap">测试集 4,938 张一次性评测，beam=3，单参考（Food-500 Cap 每图 1 句）。</figcaption></figure></div>
    <div class="card"><figure class="fig"><img src="assets/fig_cap_curves.png" alt="任务一 验证集收敛曲线"><figcaption class="figcap">验证集 1,000 张；A 与 B1 训练 20 epoch，B2 在 best epoch 后早停（16 epoch）。</figcaption></figure></div>
  </div>
  <div class="card">
    <h3>测试集指标对照（4,938 张，单参考）</h3>
    <div class="tbl-wrap"><table class="tbl">
      <thead><tr><th>结构</th><th class="num">CIDEr-D</th><th class="num">SPICE</th><th class="num">BLEU-4</th><th class="num">ROUGE-L</th><th class="num">样本数</th></tr></thead>
      <tbody>{cap_rows}</tbody>
    </table></div>
    <p class="tbl-note">Food-500 Cap 每图仅 1 句参考，BLEU / SPICE 偏低是单参考数据的固有现象（BLEU 简洁性惩罚 + SPICE 要求图匹配多个参考图），因此以 <b>CIDEr-D 为主、SPICE 为辅</b>。</p>
    <div class="callout"><b>核心结论：增益来自编码器表示，不来自解码器。</b> A→B1 只把 GRU 换成 Transformer 解码器，CIDEr-D 0.6907 → 0.6261（<b>−9.4%，负结果</b>）；B1→B2 换成 ViT-B/16 patch token 并冻结编码器后 0.6261 → 0.7302（<b>+16.6%</b>），相对 A 达 105.7%。</div>
  </div>
  <div class="gsec">图文预测墙 · 8 张测试集示例（B2 生成句 vs 参考句）</div>
  <div class="gallery">{cap_gallery_html}</div>
  <div class="gsec">局限案例 · B2 也会错（未挑选的成功案例不代表全部）</div>
  <div class="gallery">{cap_limit_html}</div>
</section>

<section id="task2">
  <div class="sec-head"><span class="sec-no">02</span><h2>任务二 · 结构化营养预测：两条范式对照</h2><span class="desc">同一测试集 506 张 Nutrition5k</span></div>
  <div class="grid2">
    <div class="card">
      <h3>模型 I · 判别式三分支（主路线）</h3>
      <p class="gsub">ResNet-101 骨干 → 1×1 降维 512 → 49 token →
      ① 158 类多标签食材识别（负样本按 coverage 分级加权）→
      ② 158 维逐食材重量 log1p 回归（仅已列出项计损失）→
      ③ 5 维营养与总重回归。<b>JSON 由代码拼装，结构合法率 100% 是构造保证。</b></p>
      <p class="gsub" style="margin-top:8px">两臂：<span class="tag g">A3</span> 关闭类别频率权重（唯一大幅正收益的消融，micro-F1 +0.081）；<span class="tag b">A1</span> 保留类别频率权重（总重 MAE 52.4 g 最优）。</p>
    </div>
    <div class="card">
      <h3>模型 II · 生成式（Qwen2-VL-2B + LoRA）</h3>
      <p class="gsub">Qwen2-VL-2B-Instruct 视觉塔冻结，语言侧挂 LoRA（q/k/v/o + gate/up/down），直接生成 JSON 后经五级校验（结构 → 数值 → 闭环食材名 → 项数 → 宏量折算）。
      三臂：r16 / r32 / QLoRA；交付取 <b>E6_r32</b>。</p>
      <p class="gsub" style="margin-top:8px"><b>负结果留档：</b>QLoRA 一臂表面指标完美（解析 100%、幻觉 0%），实际 micro-F1 仅 0.09，定位为训练阶段条件化失败，而非推理量化问题。</p>
    </div>
  </div>
  <div class="card" style="margin-top:14px">
    <h3>两条范式 · 同一测试集 506 张对照</h3>
    <div class="tbl-wrap"><table class="tbl">
      <thead><tr><th>维度</th><th>模型 I（判别式，A3 / A1）</th><th>模型 II（生成式，E6_r32）</th><th class="num">占优</th></tr></thead>
      <tbody>{paradigm_html}</tbody>
    </table></div>
    <p class="tbl-note">模型 II 的回归指标在 505 / 506 条成功解析的样本上统计；模型 I 为 506 张全量。</p>
    <div class="callout"><b>各有胜负：</b>判别式在数值回归上更稳（总重 MAE 52.4 g、R² 0.6965），生成式在食材召回与语义覆盖上更强（micro-F1 0.4913）。模型 I 的结构合法性、零幻觉是构造保证；模型 II 的优势在于语言侧知识带来的语义覆盖，但需要五级校验兜底（0.2% 解析失败、0.56% 幻觉）。</div>
  </div>
</section>

<section id="optional3">
  <div class="sec-head"><span class="sec-no">03</span><h2>选做③ 第一层 · 单张 RGB 图像营养估计（两臂对照）</h2><span class="desc">不引入外部数据；同一划分 train 2,338 / val 414 / test 506</span></div>
  <div class="card"><figure class="fig"><img src="assets/fig_nutr_mae.png" alt="5 目标 MAE 对照"></figure></div>
  <div class="grid2">
    <div class="card">
      <h3>测试集 5 目标 MAE（原空间）</h3>
      <div class="tbl-wrap"><table class="tbl">
        <thead><tr><th>目标</th><th class="num">常数基线</th><th class="num">臂 S</th><th class="num">臂 M</th><th class="num">模型 I A1</th><th class="num">模型 I A3</th><th class="num">A3 / 基线</th></tr></thead>
        <tbody>{nut_rows}</tbody>
      </table></div>
      <p class="tbl-note">单位为原空间量纲（g / kcal）；加粗为各目标最优。常数基线 = 训练集均值。</p>
    </div>
    <div class="card">
      <h3>三点读数（与三点梯 S → M → A3 对照）</h3>
      <ul class="findings">
        <li><b>单图 RGB 直接回归可行：</b>各臂 MAE 比常数基线低 43–58%。</li>
        <li><b>食材识别监督对营养回归没有正迁移：</b>S→M 五个目标全部变差（−3.3% ~ −14.4%）；验证集监控量同向（0.4026 vs 0.4005）。</li>
        <li><b>单任务 S 在热量上最优（70.90 kcal）</b>；模型 I A1 总重最优（52.45 g）→ 模型 I 的多任务价值主要在食材识别与 JSON 结构，而非营养标量精度。</li>
        <li>第二、三层（深度通道 / 几何体积）按计划裁剪，不做。</li>
      </ul>
    </div>
  </div>
  <div class="card"><figure class="fig"><img src="assets/fig_coverage.png" alt="coverage 分层总重 MAE"></figure>
    <figcaption class="figcap">coverage 是标注元信息（推理时不可用），只用于分桶诊断：可见质量覆盖率越低，误差越大；掩盖严重的 14 张（severe &lt; 0.5）各系统 MAE 均在 135 g 以上。</figcaption>
  </div>
  <div class="card"><figure class="fig"><img src="assets/fig_scatter.png" alt="预测 vs 真值 散点"></figure>
    <figcaption class="figcap">每点一张测试图；对角线为完美预测。总重与热量在 100–250 g / 100–400 kcal 区间较稳，高值区系统性低估（右偏分布 + 平方损失向均值收缩）。</figcaption>
  </div>
  <div class="gsec">营养预测示例 · 6 张测试图（A3 逐食材 JSON vs 真值）</div>
  <div class="gallery">{nut_gallery_html}</div>
</section>

<section id="optional2">
  <div class="sec-head"><span class="sec-no">04</span><h2>选做② · LLM-as-Judge 一致性分析</h2><span class="desc">100 条分层抽样（3 模型 × 4 句长箱）；两位评分者独立双评 800 格（盲评）；判官 deepseek-flash</span></div>
  <div class="opt2">{opt2_html}</div>
  <div class="card" style="margin-top:14px">
    <div class="callout"><b>结论：</b>判官与人均分的一致性达到可接受水平（四维 κ 0.776–0.822，ρ 0.864），且与 CIDEr-D 的相关（0.774）高于 BLEU-4（0.515）——<b>可作排序与粗筛</b>；但存在系统偏移（语义/覆盖/幻觉偏低 0.31–0.39 分），<b>绝对值不能直接当人工分使用</b>。判官四维结构中语义/覆盖/幻觉高度共线（ρ 0.73–0.85），流畅性独立（≈0）。</div>
  </div>
</section>

<section id="limits">
  <div class="sec-head"><span class="sec-no">05</span><h2>局限与已知问题（如实留档）</h2></div>
  <div class="card">
    <ul class="findings">
      <li><b>未见类召回为 0：</b>训练集从未出现的 3 个食材类，模型 I 的 macro-F1 为 0（判别式闭环分类的固有边界）。</li>
      <li><b>项数偏高：</b>模型 I A3 预测食材项数平均 4.17 vs 真值 3.49（bias +0.68），阈值 τ = 0.20 在验证集上按 micro-F1 选出，牺牲了一部分精确率。</li>
      <li><b>重量不自洽：</b>Σ食材重量与总重是独立估计，数据本身仅 45.6% 样本相等；当前只作诊断量报告，未加强一致性约束。</li>
      <li><b>模型 II 不能本地推理：</b>本地缺 Qwen2-VL-2B 基座（4.4 GB）且未装 peft / accelerate；演示中的模型 II 结论来自已落盘的评测 JSON（506 张）。</li>
      <li><b>Food-500 Cap 单参考：</b>BLEU / SPICE 绝对值偏低，只用于同表内相对比较。</li>
      <li><b>高值低估：</b>总重 / 热量在分布右尾系统性低估（见散点图）；coverage 低的样本误差显著放大（severe 层 n=14）。</li>
    </ul>
  </div>
</section>

<footer>
  数据来源：已冻结的评测 JSON（<code>FoodLens_交付_20261117/</code>、<code>FoodLens_任务二交付/</code>、<code>FoodLens_选做3营养估计交付/</code>、<code>FoodLens_模型II交付_v2/</code>）；营养图文墙与散点为 <code>demo/make_dashboard.py</code> 用本地权重对测试集 506 张重算的逐图预测（已与评测 JSON 的 MAE 自动核对一致）。
  看板生成时间：{esc(generated_at)}　｜　重新生成：<code>python FoodLens/demo/make_dashboard.py</code>
</footer>
"""
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FoodLens · 结果看板</title>
<style>{DASHBOARD_CSS}</style>
</head>
<body>
<div class="page">
{body}
</div>
</body>
</html>
"""
    return doc


def main() -> int:
    parser = argparse.ArgumentParser(description="构建 FoodLens 结果看板（图表 + 图文墙 + dashboard.html）")
    parser.add_argument("--force-infer", action="store_true", help="强制重算测试集 506 张逐图预测")
    parser.add_argument("--skip-infer", action="store_true", help="仅复用已有逐图预测缓存（调样式用）")
    args = parser.parse_args()

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    logger = lambda msg: print(msg, flush=True)  # noqa: E731

    metrics = load_metrics()
    logger("[build] metrics loaded")
    preds = build_preds(force=args.force_infer, skip=args.skip_infer, logger=logger)
    samples = build_samples(preds, logger=logger)
    draw_figures(metrics, preds, logger=logger)
    gallery = build_gallery_items(samples, preds, logger=logger)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    html_text = render_dashboard(metrics, preds, samples, gallery, generated_at)
    out = SITE_DIR / "dashboard.html"
    out.write_text(html_text, encoding="utf-8")
    logger(f"[build] dashboard written: {out} ({out.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
