# -*- coding: utf-8 -*-
"""任务一 LLM-as-Judge：双人评分一致性（加权 Cohen's κ）——**填表完成后运行**。

默认读取同目录的 `任务一_LLM_Judge_评分表_100条.xlsx`（没有则回退同名 .csv），
对四个维度分别计算 sklearn 的二次加权 κ：

    cohen_kappa_score(a, b, weights="quadratic")

为什么用二次加权：评分是 1–5 有序离散值，普通 κ 把"差 1 分"和"差 4 分"当同一种不一致，
二次加权 κ 的惩罚与偏差平方成正比，是有序评分表的标准做法（也是论文里常见的 QWK）。

缺失处理：某维度只要有一方空着就整对剔除，并打印实际参与计算的条数。
若某维度只剩一个取值（全打同一个分），κ 无定义，脚本给出提示而不是抛异常。

用法
----
    python 任务一_LLM_Judge_kappa.py                 # 全部 100 条
    python 任务一_LLM_Judge_kappa.py --by-model      # 另附按模型拆分
    python 任务一_LLM_Judge_kappa.py --file 别的表.xlsx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

WORKSPACE = Path(__file__).resolve().parent
DEFAULT_XLSX = WORKSPACE / "任务一_LLM_Judge_评分表_100条.xlsx"
DEFAULT_CSV = WORKSPACE / "任务一_LLM_Judge_评分表_100条.csv"

DIMENSIONS = ["语义", "覆盖", "幻觉", "流畅"]


def load_sheet(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xlsm"}:
        return pd.read_excel(path, sheet_name="评分表")
    return pd.read_csv(path, encoding="utf-8-sig")


def interpret(kappa: float) -> str:
    """Landis & Koch (1977) 的经验分档。"""
    if kappa != kappa:  # NaN
        return "无法计算"
    if kappa < 0:
        return "差于随机"
    if kappa < 0.21:
        return "轻微（slight）"
    if kappa < 0.41:
        return "尚可（fair）"
    if kappa < 0.61:
        return "中等（moderate）"
    if kappa < 0.81:
        return "高度（substantial）"
    return "几乎完全（almost perfect）"


def compute(frame: pd.DataFrame, label: str = "全部") -> pd.DataFrame:
    rows = []
    for dimension in DIMENSIONS:
        left = f"沈_{dimension}"
        right = f"邓_{dimension}"
        if left not in frame.columns or right not in frame.columns:
            rows.append({"范围": label, "维度": dimension, "配对数": 0, "加权κ": None, "一致性": "缺少列"})
            continue

        pair = frame[[left, right]].apply(pd.to_numeric, errors="coerce").dropna()
        n = len(pair)
        if n < 2:
            rows.append({"范围": label, "维度": dimension, "配对数": n, "加权κ": None, "一致性": "样本不足"})
            continue

        a = pair[left].astype(int).to_numpy()
        b = pair[right].astype(int).to_numpy()
        if len(set(a) | set(b)) < 2:
            rows.append({"范围": label, "维度": dimension, "配对数": n, "加权κ": None, "一致性": "单一取值，κ 无定义"})
            continue

        kappa = float(cohen_kappa_score(a, b, weights="quadratic"))
        agreement = float((a == b).mean())
        rows.append(
            {
                "范围": label,
                "维度": dimension,
                "配对数": n,
                "加权κ": round(kappa, 4),
                "完全一致率": round(agreement, 4),
                "一致性": interpret(kappa),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="双人评分加权 κ 计算")
    parser.add_argument("--file", default=None, help="评分表路径（默认自动找 xlsx，其次 csv）")
    parser.add_argument("--by-model", action="store_true", help="额外按 Model_Name 分组计算")
    parser.add_argument("--out", default=None, help="把结果另存为 CSV")
    args = parser.parse_args()

    path = Path(args.file) if args.file else (DEFAULT_XLSX if DEFAULT_XLSX.is_file() else DEFAULT_CSV)
    if not path.is_file():
        raise SystemExit(f"找不到评分表：{path}")

    frame = load_sheet(path)
    print(f"评分表：{path}\n样本行数：{len(frame)}")

    result = compute(frame, "全部")
    if args.by_model and "Model_Name" in frame.columns:
        for model, subset in frame.groupby("Model_Name"):
            result = pd.concat([result, compute(subset, str(model))], ignore_index=True)

    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print("\n" + result.to_string(index=False))

    done = result[result["范围"] == "全部"]
    valid = done.dropna(subset=["加权κ"])
    if valid.empty:
        print("\n还没有可计算的评分（或每列都是同一个分值）。")
    else:
        print(
            "\n四维平均加权 κ：%.4f（%s）" % (valid["加权κ"].mean(), interpret(float(valid["加权κ"].mean())))
        )
        print("判读参考：<0.21 轻微；0.21–0.40 尚可；0.41–0.60 中等；0.61–0.80 高度；>0.80 几乎完全")

    if args.out:
        result.to_csv(args.out, index=False, encoding="utf-8-sig")
        print(f"结果已保存：{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
