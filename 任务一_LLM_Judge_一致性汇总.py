# -*- coding: utf-8 -*-
"""任务一 LLM-as-Judge：一致性汇总（人-人 κ / 判官-人 κ / 判官 vs 传统指标 ρ）。

为什么需要这个脚本
------------------
`任务一_LLM_Judge_kappa.py` 只算「沈 vs 邓」的人-人 QWK，覆盖不到选做②真正要回答的问题。
选做②的研究问题是**判官能不能替代人工**，所以要三组数：

1. **人-人 QWK**（每个维度）——人工金标自身是否可靠。这一组是前提：人-人不稳（<0.4）时，
   判官与人的分歧无法归因，任何「判官不准」的结论都不成立。
2. **判官-人 QWK**——判官与每位评分者、以及两人均分的一致性。这是主结论。
3. **Spearman ρ**——判官分与人工分、判官分与 BLEU-4 / ROUGE-L / CIDEr-D 的相关性。
   有序分且样本量 100，ρ 比 κ 更能看出「单调趋势」，也和开题报告 5.9 的口径一致。

判定规则（中期报告 5.2 表 P0 行）
--------------------------------
* 判官-人均 QWK ≥ 0.60 → 报为主结论，扩样到 300 条
* 0.40 ≤ κ < 0.60 → 报「中等一致」，说明分歧集中在哪个维度，不扩样
* κ < 0.40 → 走预案：放弃「判官替代人工」，改为只报判官分与传统指标的相关性并解释原因

数据来源
--------
* 人工分：`任务一_LLM_Judge_评分表_100条.xlsx` 的 `沈_*` / `邓_*` 八列
* 判官分：`任务一_LLM_Judge_评分表_100条_带LLM分.xlsx` 的 `LLM_*` 四列（由 `_api.py` 产出）
* 逐图预测与参考句：`FoodLens_交付_20261117/results/evaluate_caption/test_{A,B1,B2f}_s42/test_predictions.jsonl`
  → 用来现算 100 条的逐条 BLEU-4 / ROUGE-L / CIDEr-D（复用 `FoodLens/src/evaluation/caption_metrics.py`，
  与报告里的语料级指标同一套实现）

口径说明
--------
* QWK 用 `cohen_kappa_score(weights="quadratic")`：1–5 有序分，偏差平方惩罚。
* 「判官-人均」把两人均分四舍五入回 1–5 整数，才能与判官分算 κ；ρ 用原始均分（不取整）。
* 逐条 BLEU-4 是**句级** BLEU（add-1 平滑）。它与语料级 BLEU-4 不可直接比较，
  只用于「同一批样本内部的排序相关性」，报告里要写明。
* 逐条 CIDEr-D 的 idf 仍取自整个测试集 4,938 条参考句，不是只取这 100 条——
  否则 idf 会因样本变小而漂移，指标就失真了。
* **这 100 条的逐条指标均值不等于报告里的语料级指标**，原因是抽样按句长分层（每箱至少 2 条），
  长短两端被刻意加权。已用全量复算验证实现本身没问题：4,938 条复算得
  A 0.6907 / B1 0.6261 / B2-frozen 0.7302，与中期报告表 2-5 逐位一致。
  所以本脚本的逐条指标**只用于同一批样本内部的排序相关性（ρ）**，任何绝对值都不许直接抄进报告。
* 某维度只剩一个取值（全打同一分）时 κ 无定义，脚本给提示而不是抛异常。

用法
----
    python 任务一_LLM_Judge_一致性汇总.py                  # 全量汇总
    python 任务一_LLM_Judge_一致性汇总.py --by-model        # 另附按模型拆分
    python 任务一_LLM_Judge_一致性汇总.py --out work/judge汇总   # 另存 csv + md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

WORKSPACE = Path(__file__).resolve().parent
CAPTION_METRICS_DIR = WORKSPACE / "FoodLens" / "src" / "evaluation"
PRED_ROOT = WORKSPACE / "FoodLens_交付_20261117" / "results" / "evaluate_caption"

DEFAULT_BASE = WORKSPACE / "任务一_LLM_Judge_评分表_100条.xlsx"
DEFAULT_LLM = WORKSPACE / "任务一_LLM_Judge_评分表_100条_带LLM分.xlsx"

DIMENSIONS = ["语义", "覆盖", "幻觉", "流畅"]
JUDGE_COLUMNS = [f"LLM_{d}" for d in DIMENSIONS]

# 评分表里 Model_Name 的取值 → 交付目录名
MODEL_DIRS = {"A": "test_A_s42", "B1": "test_B1_s42", "B2-frozen": "test_B2f_s42"}


# --------------------------------------------------------------------------- #
# 一致性统计
# --------------------------------------------------------------------------- #
def _pairs(left: pd.Series, right: pd.Series) -> Tuple[List[int], List[int]]:
    """取两侧都非空的配对，统一转成 1–5 整数。"""
    frame = pd.DataFrame({"l": pd.to_numeric(left, errors="coerce"), "r": pd.to_numeric(right, errors="coerce")})
    frame = frame.dropna()
    if frame.empty:
        return [], []
    return frame["l"].astype(int).tolist(), frame["r"].astype(int).tolist()


def qwk(left: pd.Series, right: pd.Series) -> Tuple[Optional[float], int, Optional[float]]:
    """返回 (加权 κ, 配对数, 完全一致率)。无定义时 κ 为 None，不抛异常。"""
    a, b = _pairs(left, right)
    n = len(a)
    if n < 2:
        return None, n, None
    if len(set(a) | set(b)) < 2:
        return None, n, float(sum(x == y for x, y in zip(a, b)) / n)
    return float(cohen_kappa_score(a, b, weights="quadratic")), n, float(sum(x == y for x, y in zip(a, b)) / n)


def rho(left: pd.Series, right: pd.Series) -> Tuple[Optional[float], Optional[float], int]:
    """Spearman ρ 与 p 值。少于 3 对或某一侧为常量时返回 (None, None, n)。"""
    frame = pd.DataFrame({"l": pd.to_numeric(left, errors="coerce"), "r": pd.to_numeric(right, errors="coerce")}).dropna()
    n = len(frame)
    if n < 3 or frame["l"].nunique() < 2 or frame["r"].nunique() < 2:
        return None, None, n
    result = spearmanr(frame["l"], frame["r"])
    return float(result.statistic), float(result.pvalue), n


def interpret(kappa: Optional[float]) -> str:
    """Landis & Koch 分档，与 kappa.py 保持一致。"""
    if kappa is None or kappa != kappa:
        return "无法计算"
    if kappa < 0:
        return "差于随机"
    if kappa < 0.21:
        return "轻微"
    if kappa < 0.41:
        return "尚可"
    if kappa < 0.61:
        return "中等"
    if kappa < 0.81:
        return "高度"
    return "几乎完全"


def fmt(value: Optional[float], digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


# --------------------------------------------------------------------------- #
# 逐条传统指标（复用工程实现，保证与报告同一套口径）
# --------------------------------------------------------------------------- #
def _load_metrics_module() -> Any:
    if not CAPTION_METRICS_DIR.is_dir():
        raise SystemExit(f"找不到工程指标实现：{CAPTION_METRICS_DIR}")
    sys.path.insert(0, str(CAPTION_METRICS_DIR))
    import caption_metrics  # noqa: WPS433  (局部导入，避免无指标需求时也去动 sys.path)

    return caption_metrics


def load_predictions() -> Dict[Tuple[str, str], Dict[str, Any]]:
    """读取三个模型的逐图预测：{(模型, 图像 id): {prediction, references}}。"""
    rows: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for model, sub in MODEL_DIRS.items():
        path = PRED_ROOT / sub / "test_predictions.jsonl"
        if not path.is_file():
            print(f"  [跳过] 缺少 {path}")
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                item = json.loads(line)
                rows[(model, item["image_id"])] = {
                    "prediction": item["prediction"],
                    "references": list(item["references"]),
                }
    return rows


def attach_item_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """给 100 条样本补上逐条 BLEU-4 / ROUGE-L / CIDEr-D。"""
    metrics = _load_metrics_module()
    predictions = load_predictions()
    if not predictions:
        print("  [警告] 没有找到逐图预测，跳过逐条指标与「判官 vs 指标」相关性")
        return frame

    # CIDEr-D 的 document frequency 取整个测试集的参考句（去重按图像），不是只取 100 条
    corpus: Dict[str, Sequence[str]] = {}
    for (_model, image_id), row in predictions.items():
        corpus.setdefault(image_id, row["references"])
    cider = metrics.CiderD()
    flat_refs = [metrics.tokenize_caption(ref) for group in corpus.values() for ref in group]
    dfs = cider._df(flat_refs)
    num_docs = len(flat_refs)

    def item_cider(prediction: str, references: Sequence[str]) -> float:
        tokens = metrics.tokenize_caption(prediction)
        if not tokens or not references:
            return 0.0
        order_scores = []
        for order in range(1, cider.n_orders + 1):
            df = dfs[order - 1]
            pred_vec = cider._vector(metrics._ngrams(tokens, order), df, num_docs)
            best = 0.0
            for reference in references:
                ref_tokens = metrics.tokenize_caption(reference)
                ref_vec = cider._vector(metrics._ngrams(ref_tokens, order), df, num_docs)
                similarity = cider._cosine(pred_vec, ref_vec)
                if len(tokens) <= len(ref_tokens):
                    penalty = 1.0
                else:
                    gap = len(tokens) - len(ref_tokens)
                    penalty = math.exp(-(gap**2) / (2 * cider.sigma**2))
                best = max(best, similarity * penalty)
            order_scores.append(best)
        return sum(order_scores) / len(order_scores) * 10.0

    bleu4: List[Optional[float]] = []
    rouge: List[Optional[float]] = []
    cider_d: List[Optional[float]] = []
    for _, row in frame.iterrows():
        key = (str(row["Model_Name"]), str(row["Image_ID"]))
        item = predictions.get(key)
        if item is None:
            bleu4.append(None)
            rouge.append(None)
            cider_d.append(None)
            continue
        prediction, references = item["prediction"], item["references"]
        bleu4.append(metrics.bleu_n([prediction], [references], max_order=4)["BLEU-4"])
        rouge.append(metrics.rouge_l(prediction, references[0])["ROUGE-L"])
        cider_d.append(item_cider(prediction, references))

    frame["BLEU-4"] = bleu4
    frame["ROUGE-L"] = rouge
    frame["CIDEr-D"] = cider_d
    return frame


# --------------------------------------------------------------------------- #
# 读表与合并
# --------------------------------------------------------------------------- #
def _resolve(value: str) -> Path:
    """相对路径先按当前目录找，找不到再按脚本所在目录（工作区根）找。

    这样在任意目录下 `python <路径>/任务一_LLM_Judge_一致性汇总.py` 都能正常读表。
    """
    path = Path(value)
    if path.is_absolute():
        return path
    if path.is_file() or path.parent.is_dir():
        return path.resolve()
    return (WORKSPACE / path).resolve()


def load_sheets(base_path: Path, llm_path: Optional[Path]) -> pd.DataFrame:
    if not base_path.is_file():
        raise SystemExit(f"找不到人工评分表：{base_path}")
    base = pd.read_excel(base_path, sheet_name="评分表")

    human_columns = [c for c in base.columns if c.startswith(("沈_", "邓_"))]
    filled = int(base[human_columns].apply(pd.to_numeric, errors="coerce").notna().sum().sum()) if human_columns else 0
    print(f"人工评分表：{base_path.name}（{len(base)} 行，已填 {filled} / {len(base) * 8} 格）")

    if llm_path is not None and llm_path.is_file():
        judge = pd.read_excel(llm_path, sheet_name="评分表")
        missing = [c for c in JUDGE_COLUMNS if c not in judge.columns]
        if missing:
            raise SystemExit(f"{llm_path.name} 缺少列：{missing}")
        judge_filled = int(judge[JUDGE_COLUMNS].apply(pd.to_numeric, errors="coerce").notna().sum().sum())
        print(f"判官评分表：{llm_path.name}（{len(judge)} 行，已填 {judge_filled} / {len(judge) * 4} 格）")
        frame = merge_human(base, judge, human_columns)
    else:
        print("判官评分表：未找到（先跑 `任务一_LLM_Judge_api.py` 生成 `_带LLM分.xlsx`）")
        frame = base.copy()
        for column in JUDGE_COLUMNS:
            if column not in frame.columns:
                frame[column] = None
    return frame


def merge_human(base: pd.DataFrame, judge: pd.DataFrame, human_columns: List[str]) -> pd.DataFrame:
    """把人工分并进判官表。

    `_api.py` 是「复制原表 + 追加 LLM 列」，行序不变，所以优先按行对齐（最稳）。
    行序不一致时退回按键合并，键是 **(Model_Name, Image_ID)** ——
    抽样表里同一张图可能被两个模型各抽中一次（实测有 1 例），单独用 Image_ID 会撞键。
    """
    keys = ["Model_Name", "Image_ID"]
    same_rows = (
        len(judge) == len(base)
        and judge[keys].reset_index(drop=True).equals(base[keys].reset_index(drop=True))
    )
    merged = judge.copy()
    if same_rows:
        for column in human_columns:
            if column in merged.columns:
                merged[column] = merged[column].where(merged[column].notna(), base[column].values)
            else:
                merged[column] = base[column].values
        return merged

    lookup = base.drop_duplicates(subset=keys, keep="last").set_index(keys)
    index = pd.MultiIndex.from_arrays([merged["Model_Name"], merged["Image_ID"]])
    for column in human_columns:
        from_base = pd.Series(lookup[column].reindex(index).to_numpy(), index=merged.index)
        if column in merged.columns:
            merged[column] = merged[column].where(merged[column].notna(), from_base)
        else:
            merged[column] = from_base
    return merged


# --------------------------------------------------------------------------- #
# 三张汇总表
# --------------------------------------------------------------------------- #
def table_agreement(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    for dimension in DIMENSIONS:
        left, right = f"沈_{dimension}", f"邓_{dimension}"
        judge = f"LLM_{dimension}"
        if left in frame.columns and right in frame.columns:
            # skipna=False：只有两位评分者都评过的行才算「人均」。
            # 单评方案（只填沈）下人均全为空，主结论改看「判官-沈 κ」。
            frame[f"人均_{dimension}"] = frame[[left, right]].apply(pd.to_numeric, errors="coerce").mean(axis=1, skipna=False)

    rows = []
    for dimension in DIMENSIONS:
        left, right, judge = f"沈_{dimension}", f"邓_{dimension}", f"LLM_{dimension}"
        kappa_hh, n_hh, exact = qwk(frame.get(left, pd.Series(dtype=float)), frame.get(right, pd.Series(dtype=float)))
        kappa_js, n_js, _ = qwk(frame.get(judge, pd.Series(dtype=float)), frame.get(left, pd.Series(dtype=float)))
        kappa_jd, n_jd, _ = qwk(frame.get(judge, pd.Series(dtype=float)), frame.get(right, pd.Series(dtype=float)))
        kappa_ja, n_ja, _ = qwk(frame.get(judge, pd.Series(dtype=float)), frame.get(f"人均_{dimension}", pd.Series(dtype=float)))
        rho_val, p_val, n_rho = rho(frame.get(judge, pd.Series(dtype=float)), frame.get(f"人均_{dimension}", pd.Series(dtype=float)))
        rows.append(
            {
                "范围": label,
                "维度": dimension,
                "配对数": n_ja or n_hh,
                "人-人 κ": kappa_hh,
                "人-人 完全一致率": exact,
                "判官-沈 κ": kappa_js,
                "判官-邓 κ": kappa_jd,
                "判官-人均 κ": kappa_ja,
                "判官-人均 分档": interpret(kappa_ja),
                "ρ(判官,人均)": rho_val,
                "ρ 的 p": p_val,
            }
        )
    result = pd.DataFrame(rows)
    numeric = result[["人-人 κ", "判官-沈 κ", "判官-邓 κ", "判官-人均 κ", "ρ(判官,人均)"]].apply(
        pd.to_numeric, errors="coerce"
    )

    def _mean(column: str) -> Optional[float]:
        return float(numeric[column].mean(skipna=True)) if numeric[column].notna().any() else None

    result.loc[len(result)] = {
        "范围": label,
        "维度": "四维平均",
        "配对数": int(pd.to_numeric(result["配对数"], errors="coerce").max()),
        "人-人 κ": _mean("人-人 κ"),
        "人-人 完全一致率": None,
        "判官-沈 κ": _mean("判官-沈 κ"),
        "判官-邓 κ": _mean("判官-邓 κ"),
        "判官-人均 κ": _mean("判官-人均 κ"),
        "判官-人均 分档": interpret(_mean("判官-人均 κ")) if _mean("判官-人均 κ") is not None else "无法计算",
        "ρ(判官,人均)": _mean("ρ(判官,人均)"),
        "ρ 的 p": None,
    }
    return result


def table_vs_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """判官分 vs 逐条传统指标的 ρ，长表：每个（指标 × 判官维度）一行。"""
    if "BLEU-4" not in frame.columns:
        return pd.DataFrame()
    frame = frame.copy()
    frame["LLM_总分"] = frame[JUDGE_COLUMNS].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    rows = []
    for metric in ["BLEU-4", "ROUGE-L", "CIDEr-D"]:
        for judge in ["LLM_语义", "LLM_覆盖", "LLM_总分"]:
            value, p_value, n = rho(frame.get(judge, pd.Series(dtype=float)), frame[metric])
            rows.append(
                {
                    "传统指标": metric,
                    "判官维度": judge.replace("LLM_", "判官"),
                    "ρ": value,
                    "p": p_value,
                    "n": n,
                }
            )
    return pd.DataFrame(rows)


def render_markdown(tables: Dict[str, pd.DataFrame]) -> str:
    lines = ["# 选做② 一致性汇总（自动生成）", ""]
    for title, table in tables.items():
        if table.empty:
            continue
        lines.append(f"## {title}")
        lines.append("")
        columns = list(table.columns)
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("|" + "|".join(["---"] * len(columns)) + "|")
        for _, row in table.iterrows():
            cells = []
            for column in columns:
                value = row[column]
                if isinstance(value, float):
                    cells.append("—" if value != value else f"{value:.3f}")
                else:
                    cells.append("—" if value is None else str(value))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description="选做② 一致性汇总：人-人 κ / 判官-人 κ / 判官 vs 指标 ρ")
    parser.add_argument("--base", default=str(DEFAULT_BASE), help="人工评分表")
    parser.add_argument("--llm", default=str(DEFAULT_LLM), help="带判官分的评分表")
    parser.add_argument("--by-model", action="store_true", help="额外按 Model_Name 分组")
    parser.add_argument("--no-metrics", action="store_true", help="跳过逐条指标（不读 jsonl，速度快）")
    parser.add_argument("--out", default=None, help="输出前缀，生成 <前缀>.csv 与 <前缀>.md")
    args = parser.parse_args()

    frame = load_sheets(_resolve(args.base), _resolve(args.llm) if args.llm else None)
    if not args.no_metrics:
        print("计算逐条 BLEU-4 / ROUGE-L / CIDEr-D ……")
        frame = attach_item_metrics(frame)

    tables: Dict[str, pd.DataFrame] = {}
    tables["表 1　人-人一致性与判官-人一致性"] = table_agreement(frame, "全部")
    if args.by_model and "Model_Name" in frame.columns:
        pieces = [tables["表 1　人-人一致性与判官-人一致性"]]
        for model, subset in frame.groupby("Model_Name"):
            pieces.append(table_agreement(subset, str(model)))
        tables["表 1b　按模型拆分"] = pd.concat(pieces, ignore_index=True)

    metrics_table = table_vs_metrics(frame)
    if not metrics_table.empty:
        tables["表 2　判官分与逐条传统指标的相关性"] = metrics_table

    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.unicode.east_asian_width", True):
        for title, table in tables.items():
            print(f"\n=== {title} ===")
            if table.empty:
                print("（无数据）")
                continue
            print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # ---- 判定 ----
    first = tables["表 1　人-人一致性与判官-人一致性"]
    overall = first.iloc[-1]
    dims_only = first[first["维度"] != "四维平均"].copy()

    # 主口径按「配对数最大」选；配对数相同则优先用两人均分（信息更多）
    # 三种可能：A 双评 100 → 判官-人均(100)；B 沈100+邓40 → 判官-沈(100)；C 只沈100 → 判官-沈(100)
    def _count(left: str, right: str, dim: str = DIMENSIONS[0]) -> int:
        columns = (f"{left}_{dim}", f"{right}_{dim}")
        if not all(c in frame.columns for c in columns):
            return 0
        return len(_pairs(frame[columns[0]], frame[columns[1]])[0])

    counts = {
        "人-人": _count("沈", "邓"),
        "判官-沈": _count("LLM", "沈"),
        "判官-邓": _count("LLM", "邓"),
        "判官-人均": _count("LLM", "人均"),
    }
    primary_label = None
    if counts["判官-人均"] > 0 and counts["判官-人均"] >= counts["判官-沈"]:
        primary_label = "判官-人均"
    elif counts["判官-沈"] > 0:
        primary_label = "判官-沈"
    elif counts["判官-邓"] > 0:
        primary_label = "判官-邓"
    primary_col = f"{primary_label} κ" if primary_label else None

    human_avg = overall["人-人 κ"]
    single_rater = counts["人-人"] == 0

    print("\n=== 判定 ===")
    print(
        f"· 配对数（{DIMENSIONS[0]}维）：人-人 {counts['人-人']} / 判官-沈 {counts['判官-沈']} / "
        f"判官-邓 {counts['判官-邓']} / 判官-人均 {counts['判官-人均']}"
    )
    if primary_label and primary_label != "判官-人均" and not single_rater:
        print(
            f"· 主结论口径用 {primary_label}（n={counts[primary_label]}，配对数最多）；"
            f"人均口径只有 {counts['判官-人均']} 行（两人重叠部分），仅作参考"
        )

    if human_avg is None or human_avg != human_avg:
        print("· 人-人 κ 尚未算出：两位评分者的重叠评分还不够（单评方案下这一项本来就缺席）")
    else:
        note = "人工金标可用" if human_avg >= 0.60 else ("人工金标勉强可用，需在报告里说明分歧维度" if human_avg >= 0.40 else "人工金标不稳，判官-人的分歧无法归因")
        n_note = "" if counts["人-人"] >= len(frame) else f"，n={counts['人-人']} 仅重叠行"
        print(f"· 人-人 四维平均 κ = {human_avg:.3f}（{interpret(human_avg)}{n_note}）→ {note}")

    if primary_col is None:
        print("· 判官-人 κ 尚未算出：先跑 `任务一_LLM_Judge_api.py` 生成全量判官分")
    else:
        judge_avg = overall[primary_col]
        if judge_avg is None or judge_avg != judge_avg:
            print(f"· {primary_label} κ 无法计算（某一维只有单一取值或配对数不足）")
        elif judge_avg >= 0.60:
            print(f"· {primary_label} κ（四维平均）= {judge_avg:.3f} ≥ 0.60 → 报为主结论，可扩样到 300 条")
        elif judge_avg >= 0.40:
            print(f"· {primary_label} κ（四维平均）= {judge_avg:.3f} 落在 0.40–0.60 → 报「中等一致」，写清分歧集中的维度，不扩样")
        else:
            print(f"· {primary_label} κ（四维平均）= {judge_avg:.3f} < 0.40 → 走预案：只报判官分与传统指标的相关性，并解释判官不适用的原因")

    if single_rater:
        print(
            f"· ⚠️ 当前是单评口径（主结论用 {primary_label}）：没有第二人的重叠评分，"
            "「人-人 κ」这一层可靠性证据缺席，κ 只能读作判官-人一致性的下界；报告须写明这一点"
        )

    disagreement = pd.to_numeric(dims_only[primary_col], errors="coerce") if primary_col else pd.Series(dtype=float)
    if not disagreement.isna().all():
        worst = dims_only.loc[disagreement.idxmin()]
        print(f"· 分歧最大维度：{worst['维度']}（{primary_label} κ = {fmt(worst[primary_col])}）—— 分歧分析优先写这一维")

    if args.out:
        prefix = Path(args.out)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        combined = pd.concat([table.assign(表名=title) for title, table in tables.items() if not table.empty], ignore_index=True)
        combined.to_csv(prefix.with_suffix(".csv"), index=False, encoding="utf-8-sig")
        prefix.with_suffix(".md").write_text(render_markdown(tables), encoding="utf-8")
        print(f"\n结果已保存：{prefix.with_suffix('.csv')}\n　　　　　　{prefix.with_suffix('.md')}")

        # 逐条明细：写报告时挑分歧案例、做错误分析都靠这张表
        item_columns = ["Image_ID", "Model_Name"]
        item_columns += [c for c in frame.columns if c.startswith(("沈_", "邓_", "人均_", "LLM_"))]
        item_columns += [c for c in ["BLEU-4", "ROUGE-L", "CIDEr-D"] if c in frame.columns]
        detail = frame[[c for c in item_columns if c in frame.columns]].copy()
        detail_path = prefix.parent / f"{prefix.stem}_逐条明细.csv"
        detail.to_csv(detail_path, index=False, encoding="utf-8-sig")
        print(f"　　　　　　{detail_path}（逐条明细，{len(detail)} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
