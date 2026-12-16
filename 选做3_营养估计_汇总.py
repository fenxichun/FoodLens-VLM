#!/usr/bin/env python
"""选做③ 第一层结果汇总：把臂 S / 臂 M / 模型 I（A1、A3）的测试集指标拼成对照表。

读入（全部是「测试集只评一次」的指标 JSON，506 张同一划分）：

* ``FoodLens/results/evaluate_nutrition_arm/S_test_s42/test_metrics.json``   臂 S
* ``FoodLens/results/evaluate_nutrition_arm/M_test_s42/test_metrics.json``   臂 M
* ``FoodLens_任务二交付/results/evaluate_nutrition/test_M1_A1_s42/test_metrics.json``
* ``FoodLens_任务二交付/results/evaluate_nutrition/test_E8_A3_s42/test_metrics.json``

输出 ``选做3_营养估计_对照表.md``（Markdown，可直接贴进结题报告）。

用法：``python 选做3_营养估计_汇总.py``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent

TARGETS: List[tuple] = [
    ("total_weight_g", "总重 (g)"),
    ("total_calories_kcal", "总热量 (kcal)"),
    ("protein_g", "蛋白质 (g)"),
    ("fat_g", "脂肪 (g)"),
    ("carbohydrate_g", "碳水 (g)"),
]

SOURCES: List[tuple] = [
    ("S", "臂 S（单任务回归）", ROOT / "FoodLens/results/evaluate_nutrition_arm/S_test_s42/test_metrics.json"),
    ("M", "臂 M（食材+营养两头）", ROOT / "FoodLens/results/evaluate_nutrition_arm/M_test_s42/test_metrics.json"),
    ("A1", "模型 I A1（三分支，带类别权重）", ROOT / "FoodLens_任务二交付/results/evaluate_nutrition/test_M1_A1_s42/test_metrics.json"),
    ("A3", "模型 I A3（三分支，主口径）", ROOT / "FoodLens_任务二交付/results/evaluate_nutrition/test_E8_A3_s42/test_metrics.json"),
]


def load(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def pct(new: float, old: float) -> str:
    """相对 old 的变化百分比（正 = new 的误差更小）。"""
    return f"{(old - new) / old * 100:+.1f}%"


def main() -> int:
    data: Dict[str, Dict[str, Any]] = {}
    for key, _, path in SOURCES:
        if not path.is_file():
            raise SystemExit(f"缺少输入: {path}\n先跑 scripts/train_nutrition_arm.py 与 scripts/evaluate_nutrition_arm.py")
        data[key] = load(path)

    lines: List[str] = []
    lines.append("# 选做③ 第一层：单张 RGB 图像的营养估计结果表")
    lines.append("")
    lines.append("> 测试集 506 张（Nutrition5k 学生版，与任务二同一划分），各臂在测试集前已由验证集冻结；")
    lines.append("> 指标全部为原空间（总重 g / 热量 kcal / 三大营养素 g），由 `选做3_营养估计_汇总.py` 从指标 JSON 自动生成。")
    lines.append("> 臂 S = 仅 5 维营养回归；臂 M = 食材（158 类）+ 营养两头；模型 I A1/A3 = 任务二三分支（+逐食材重量头）。")
    lines.append("")

    # -- 表 1：MAE ----------------------------------------------------------- #
    lines.append("## 表 1　5 个目标的测试集 MAE（越小越好）")
    lines.append("")
    lines.append("| 目标 | 常数基线（训练集均值） | 臂 S | 臂 M | 模型 I A1 | 模型 I A3 |")
    lines.append("|---|---|---|---|---|---|")
    for target, label in TARGETS:
        base = data["S"]["regression"][target]["baseline_mean_mae"]
        cells = []
        for key in ("S", "M", "A1", "A3"):
            mae = data[key]["regression"][target]["original_space"]["mae"]
            cells.append(f"{mae:.2f}")
        lines.append(f"| {label} | {base:.2f} | " + " | ".join(cells) + " |")
    lines.append("")

    # -- 表 2：R² ------------------------------------------------------------ #
    lines.append("## 表 2　5 个目标的测试集 R²")
    lines.append("")
    lines.append("| 目标 | 臂 S | 臂 M | 模型 I A1 | 模型 I A3 |")
    lines.append("|---|---|---|---|---|")
    for target, label in TARGETS:
        cells = [f"{data[key]['regression'][target]['original_space']['r2']:.4f}" for key in ("S", "M", "A1", "A3")]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")

    # -- 表 3：相对基线改善 ---------------------------------------------------- #
    lines.append("## 表 3　相对常数基线的 MAE 降低（%，正 = 优于常数基线）")
    lines.append("")
    lines.append("| 目标 | 臂 S | 臂 M | 模型 I A1 | 模型 I A3 |")
    lines.append("|---|---|---|---|---|")
    for target, label in TARGETS:
        base = data["S"]["regression"][target]["baseline_mean_mae"]
        cells = []
        for key in ("S", "M", "A1", "A3"):
            mae = data[key]["regression"][target]["original_space"]["mae"]
            cells.append(pct(mae, base))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")

    # -- 表 4：配对差值 -------------------------------------------------------- #
    lines.append("## 表 4　逐级差值：食材监督、重量分支各带来什么（MAE，正 = 后者更好）")
    lines.append("")
    lines.append("| 目标 | 臂 M vs 臂 S（加食材监督） | 模型 I A3 vs 臂 M（加重量分支） | 模型 I A3 vs 臂 S（全部监督） |")
    lines.append("|---|---|---|---|")
    for target, label in TARGETS:
        mae_s = data["S"]["regression"][target]["original_space"]["mae"]
        mae_m = data["M"]["regression"][target]["original_space"]["mae"]
        mae_a3 = data["A3"]["regression"][target]["original_space"]["mae"]
        lines.append(
            f"| {label} | {mae_s:.2f} → {mae_m:.2f}（{pct(mae_m, mae_s)}） | "
            f"{mae_m:.2f} → {mae_a3:.2f}（{pct(mae_a3, mae_m)}） | "
            f"{mae_s:.2f} → {mae_a3:.2f}（{pct(mae_a3, mae_s)}） |"
        )
    lines.append("")

    # -- 表 5：热量分桶 -------------------------------------------------------- #
    lines.append("## 表 5　总热量分桶 MAE（kcal；按真值分位切 4 桶）")
    lines.append("")
    lines.append("| 桶（kcal） | 桶内样本 | 臂 S | 臂 M | 模型 I A3 |")
    lines.append("|---|---|---|---|---|")
    for bucket in ("bucket_1", "bucket_2", "bucket_3", "bucket_4"):
        s_bucket = data["S"]["regression"]["total_calories_kcal"]["by_calorie_bucket"][bucket]
        cells = [f"{data[key]['regression']['total_calories_kcal']['by_calorie_bucket'][bucket]['mae']:.2f}"
                 for key in ("S", "M", "A3")]
        lines.append(f"| {s_bucket['range']} | {s_bucket['n']} | " + " | ".join(cells) + " |")
    lines.append("")

    # -- 表 6：coverage 分层（总重） ------------------------------------------- #
    lines.append("## 表 6　按可见质量覆盖度分层（总重 MAE，g）")
    lines.append("")
    strata = list(data["S"]["regression"]["total_weight_g"]["by_coverage"].keys())
    lines.append("| coverage 层 | 臂 S | 臂 M | 模型 I A3 |")
    lines.append("|---|---|---|---|")
    for stratum in strata:
        cells = []
        for key in ("S", "M", "A3"):
            n = data[key]["regression"]["total_weight_g"]["by_coverage"][stratum]["n"]
            mae = data[key]["regression"]["total_weight_g"]["by_coverage"][stratum]["mae"]
            cells.append(f"{mae:.2f} (n={n})")
        lines.append(f"| {stratum} | " + " | ".join(cells) + " |")
    lines.append("")

    # -- 诊断：食材 F1 --------------------------------------------------------- #
    lines.append("## 表 7　食材识别 micro-F1（仅诊断用：臂 S 无分类头，臂 M 只算 micro）")
    lines.append("")
    lines.append("| 模型 | 阈值 | micro-F1 | macro-F1 |")
    lines.append("|---|---|---|---|")
    for key, label, _ in SOURCES:
        if "micro_f1" not in data[key]:
            continue
        thr = data[key].get("threshold")
        macro = data[key].get("macro_f1")
        macro_text = "-" if macro is None else f"{float(macro):.4f}"
        lines.append(f"| {label} | {thr} | {data[key]['micro_f1']:.4f} | {macro_text} |")
    lines.append("")

    # -- 元信息 --------------------------------------------------------------- #
    lines.append("## 来源与监控量")
    lines.append("")
    lines.append("| 臂 | 测试指标文件 | nutrition_mae_index |")
    lines.append("|---|---|---|")
    for key, _, path in SOURCES:
        idx = data[key].get("nutrition_mae_index")
        idx_text = "-" if idx is None else f"{float(idx):.4f}"
        lines.append(f"| {key} | `{path.relative_to(ROOT).as_posix()}` | {idx_text} |")
    lines.append("")

    out_path = ROOT / "选做3_营养估计_对照表.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已写入 {out_path}")
    for line in lines[:30]:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
