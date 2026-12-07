# -*- coding: utf-8 -*-
"""任务一 LLM-as-Judge 一致性分析：分层抽样 + 评分表导出（本地前期准备）。

数据来源
--------
<交付目录>/results/evaluate_caption/test_<模型>_s42/test_predictions.jsonl
每行字段：image_id / prediction / references（列表）

> 注：交付包里没有单个 results/test_predictions.jsonl，三个模型各自一份
> （test_A_s42 / test_B1_s42 / test_B2f_s42 各 4,938 条），本脚本按模型合并读取。

分层规则（写死在代码里，保证可复现）
------------------------------------
维度一 = 模型来源：A（ResNet-101+Attn+GRU）、B1（ResNet-101+Transformer）、
         B2-frozen（ViT-B/16+Transformer，冻结编码器）
维度二 = 生成句长度：按**空白切词后的 token 数**分 4 箱
         S  短：1–10 token
         M  中：11–15 token
         L  长：16–20 token
         XL 超长：≥21 token
         （边界取自定义值：测试集平均长度 14–15 token，M 箱是主峰，
          上下各切一刀能保证极短与极长的句子都有代表）

配额：总数 100；先按模型均分（34/33/33），模型内按长度分箱比例分配，
      每个非空分箱至少 2 条（用最大余数法补齐，保证总数恰好 100）。

随机种子：42（每个分箱内先按 image_id 排序再抽样，因此与文件行序无关）。

用法
----
    python 任务一_LLM_Judge_抽样.py
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
WORKSPACE = Path(__file__).resolve().parent
DELIVERY = WORKSPACE / "FoodLens_交付_20261117"
PRED_DIR = DELIVERY / "results" / "evaluate_caption"

MODELS = [
    ("A", "test_A_s42"),
    ("B1", "test_B1_s42"),
    ("B2-frozen", "test_B2f_s42"),
]

SEED = 42
TOTAL = 100
MIN_PER_BIN = 2

LENGTH_BINS = [
    ("S_短", 1, 10),
    ("M_中", 11, 15),
    ("L_长", 16, 20),
    ("XL_超长", 21, 10**9),
]

SCORE_COLUMNS = [
    "沈_语义", "沈_覆盖", "沈_幻觉", "沈_流畅",
    "邓_语义", "邓_覆盖", "邓_幻觉", "邓_流畅",
]
DIMENSIONS = {
    "语义": "语义正确性（句意与图像/参考是否一致，1=完全错误 … 5=完全正确）",
    "覆盖": "内容覆盖（参考句中的关键食材/动作被提到多少，1=几乎未覆盖 … 5=基本全覆盖）",
    "幻觉": "幻觉程度（1=大量编造不存在的内容 … 5=完全没有幻觉；分数越高越可信）",
    "流畅": "语言流畅度（1=不成句 … 5=语法与用词完全自然）",
}
OUT_XLSX = WORKSPACE / "任务一_LLM_Judge_评分表_100条.xlsx"
OUT_CSV = WORKSPACE / "任务一_LLM_Judge_评分表_100条.csv"


# --------------------------------------------------------------------------- #
# 步骤 1：读取三个模型的预测
# --------------------------------------------------------------------------- #
def load_predictions() -> pd.DataFrame:
    rows = []
    for model_name, folder in MODELS:
        path = PRED_DIR / folder / "test_predictions.jsonl"
        if not path.is_file():
            raise SystemExit(f"缺少预测文件：{path}")
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                references = record.get("references") or []
                if isinstance(references, str):
                    references = [references]
                reference = " | ".join(str(item) for item in references if item) or "（缺失）"
                caption = str(record.get("prediction") or "").strip()
                rows.append(
                    {
                        "Image_ID": str(record.get("image_id")),
                        "Model_Name": model_name,
                        "Generated_Caption": caption,
                        "Reference_Caption": reference,
                        "length": len(caption.split()),
                    }
                )
    return pd.DataFrame(rows)


def length_bin(tokens: int) -> str:
    for name, low, high in LENGTH_BINS:
        if low <= tokens <= high:
            return name
    return LENGTH_BINS[-1][0]


# --------------------------------------------------------------------------- #
# 步骤 2：配额分配（模型均分 → 箱内按比例 + 每箱下限）
# --------------------------------------------------------------------------- #
def allocate_bins(bin_counts: dict[str, int], quota: int) -> dict[str, int]:
    """把 quota 条名额分给若干长度箱：按占比取整 + 最大余数，并保证每箱 ≥MIN_PER_BIN。"""
    bins = [name for name, _, _ in LENGTH_BINS if bin_counts.get(name, 0) > 0]
    if not bins:
        return {}
    total = sum(bin_counts[name] for name in bins)
    base = {name: max(MIN_PER_BIN, min(bin_counts[name], int(quota * bin_counts[name] / total))) for name in bins}
    # 名额可能超发（下限抬升）或欠发（向下取整），用余数法校正
    while sum(base.values()) > quota:
        # 从配额最多且高于下限的箱里扣 1
        candidates = [n for n in bins if base[n] > MIN_PER_BIN and base[n] > 1]
        if not candidates:
            break
        victim = max(candidates, key=lambda n: (base[n], -bin_counts[n]))
        base[victim] -= 1
    remainders = sorted(
        bins, key=lambda n: (quota * bin_counts[n] / total) - math.floor(quota * bin_counts[n] / total), reverse=True
    )
    index = 0
    while sum(base.values()) < quota and index < 10 * len(remainders):
        name = remainders[index % len(remainders)]
        if base[name] < bin_counts[name]:
            base[name] += 1
        index += 1
    return base


def build_sample(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    frame = frame.copy()
    frame["bin"] = frame["length"].map(length_bin)

    rng = random.Random(SEED)
    model_names = [name for name, _ in MODELS]
    base_quota, extra = divmod(TOTAL, len(model_names))
    quotas = {name: base_quota + (1 if i < extra else 0) for i, name in enumerate(model_names)}

    picked = []
    plan = {}
    for model in model_names:
        subset = frame[frame["Model_Name"] == model]
        counts = subset["bin"].value_counts().to_dict()
        allocation = allocate_bins(counts, quotas[model])
        plan[model] = {"quota": quotas[model], "available": counts, "allocated": allocation}
        for name, take in allocation.items():
            if take <= 0:
                continue
            pool = subset[subset["bin"] == name].sort_values("Image_ID")
            take = min(take, len(pool))
            chosen = rng.sample(list(pool.index), take) if take < len(pool) else list(pool.index)
            picked.extend(chosen)

    sample = frame.loc[sorted(picked)].copy()
    # 打乱展示顺序，避免评审时被模型/长度分块暗示
    sample = sample.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return sample, plan


# --------------------------------------------------------------------------- #
# 步骤 3：导出 Excel
# --------------------------------------------------------------------------- #
def export_excel(sample: pd.DataFrame, plan: dict, stats: dict) -> Path:
    out = sample[["Image_ID", "Model_Name", "Generated_Caption", "Reference_Caption"]].copy()
    for column in SCORE_COLUMNS:
        out[column] = ""

    try:
        import openpyxl  # noqa: F401
    except ImportError:
        out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
        print(f"[回退] 未安装 openpyxl，已导出 CSV：{OUT_CSV}")
        return OUT_CSV

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        out.to_excel(writer, index=False, sheet_name="评分表")

        # 说明页
        notes = [
            ["抽样说明", ""],
            ["数据来源", str(PRED_DIR.relative_to(WORKSPACE)) + "/test_<模型>_s42/test_predictions.jsonl"],
            ["模型", "A = ResNet-101+Attn+GRU；B1 = ResNet-101+Transformer；B2-frozen = ViT-B/16+Transformer（冻结编码器）"],
            ["样本总数", len(out)],
            ["随机种子", SEED],
            ["分层维度", "模型来源 × 生成句长度（按空白切词 token 数）"],
            ["长度分箱", "；".join(f"{n}: {lo}–{'∞' if hi >= 10**9 else hi} token" for n, lo, hi in LENGTH_BINS)],
            ["", ""],
            ["打分维度定义（1–5 有序整数）", ""],
        ]
        for key, text in DIMENSIONS.items():
            notes.append([key, text])
        notes += [
            ["", ""],
            ["各模型配额与实际抽样", ""],
            ["模型", "配额 / 可用 / 实抽（按长度箱）"],
        ]
        for model, info in plan.items():
            detail = "，".join(f"{k}={v}" for k, v in sorted(info["allocated"].items()))
            actual = int((out["Model_Name"] == model).sum())
            notes.append([model, f"{info['quota']} / {dict(sorted(info['available'].items()))} / 实抽 {actual}（{detail}）"])
        notes += [["", ""], ["分层分布（抽样结果）", ""], ["模型", "S_短 / M_中 / L_长 / XL_超长 / 合计"]]
        for model in plan:
            row = stats["by_model_bin"].get(model, {})
            notes.append([
                model,
                " / ".join(str(row.get(name, 0)) for name, _, _ in LENGTH_BINS) + f" / {stats['by_model'].get(model, 0)}",
            ])
        notes.append(["合计", " / ".join(str(stats["by_bin"].get(n, 0)) for n, _, _ in LENGTH_BINS) + f" / {stats['total']}"])
        pd.DataFrame(notes).to_excel(writer, index=False, sheet_name="抽样说明", header=False)

    # 美化：表头加粗填色、冻结首行、列宽、评分列下拉校验
    workbook = load_workbook(OUT_XLSX)
    sheet = workbook["评分表"]
    header_fill = PatternFill("solid", fgColor="305496")
    score_fill = PatternFill("solid", fgColor="2E75B6")
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for col_index, column in enumerate(sheet[1], start=1):
        column.font = Font(bold=True, color="FFFFFF")
        column.fill = score_fill if column.value in SCORE_COLUMNS else header_fill
        column.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        column.border = border
        width = {"Image_ID": 38, "Model_Name": 12, "Generated_Caption": 60, "Reference_Caption": 60}.get(
            str(column.value), 9
        )
        sheet.column_dimensions[get_column_letter(col_index)].width = width

    sheet.row_dimensions[1].height = 30
    sheet.freeze_panes = "C2"
    sheet.auto_filter.ref = sheet.dimensions

    first_score_col = 5
    last_score_col = 4 + len(SCORE_COLUMNS)
    validation = DataValidation(
        type="whole", operator="between", formula1="1", formula2="5", allow_blank=True,
        showErrorMessage=True, errorTitle="取值 1–5", error="只能填 1、2、3、4、5 的整数",
    )
    sheet.add_data_validation(validation)
    for col in range(first_score_col, last_score_col + 1):
        letter = get_column_letter(col)
        validation.add(f"{letter}2:{letter}{sheet.max_row}")
        for row in range(2, sheet.max_row + 1):
            cell = sheet.cell(row=row, column=col)
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = border
    for col in range(1, 5):
        for row in range(2, sheet.max_row + 1):
            cell = sheet.cell(row=row, column=col)
            cell.alignment = Alignment(vertical="top", wrap_text=(col >= 3))
            cell.border = border

    workbook.save(OUT_XLSX)
    return OUT_XLSX


def main() -> int:
    frame = load_predictions()
    print(f"读入预测：{len(frame)} 条（模型数 {frame['Model_Name'].nunique()}）")
    for model, _ in MODELS:
        subset = frame[frame["Model_Name"] == model]
        print(
            f"  {model:<10} {len(subset):>5} 条 | token 长度 均值 {subset['length'].mean():.2f} "
            f"中位 {subset['length'].median():.0f} | 分箱 {subset['length'].map(length_bin).value_counts().to_dict()}"
        )

    sample, plan = build_sample(frame)
    sample["bin"] = sample["length"].map(length_bin)

    by_model = sample["Model_Name"].value_counts().to_dict()
    by_bin = sample["bin"].value_counts().to_dict()
    by_model_bin = {
        model: sample[sample["Model_Name"] == model]["bin"].value_counts().to_dict() for model, _ in MODELS
    }
    stats = {"total": len(sample), "by_model": by_model, "by_bin": by_bin, "by_model_bin": by_model_bin}

    path = export_excel(sample, plan, stats)

    print("\n=== 抽样结果 ===")
    print(f"样本总数：{len(sample)}")
    print("按模型：", {k: by_model.get(k, 0) for k, _ in MODELS})
    print("按长度箱：", {name: by_bin.get(name, 0) for name, _, _ in LENGTH_BINS})
    print("\n模型 × 长度（行=模型，列=S/M/L/XL）")
    header = "  ".join(f"{name:>6}" for name, _, _ in LENGTH_BINS)
    print(f"{'模型':<12}{header}   合计")
    for model, _ in MODELS:
        row = by_model_bin.get(model, {})
        cells = "  ".join(f"{row.get(name, 0):>6}" for name, _, _ in LENGTH_BINS)
        print(f"{model:<12}{cells}   {by_model.get(model, 0):>4}")
    print(f"{'合计':<12}" + "  ".join(f"{by_bin.get(name, 0):>6}" for name, _, _ in LENGTH_BINS) + f"   {len(sample):>4}")
    print(f"\n评分表：{path}")
    print(f"表头：{list(sample.columns[:4])} + {SCORE_COLUMNS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
