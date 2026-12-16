# -*- coding: utf-8 -*-
"""把「带图中文版」里填好的八列分数，回填到英文原版评分表。

为什么单独写这一步
------------------
两张表结构不同（新版多了图片、译文、序号），不能整表覆盖，只能按列搬分数。
映射靠 **序号 → 行号 + Image_ID 校验**：抽样表里有一张图被 A 与 B1 各抽中一次，
单靠 Image_ID 会撞键，所以先用序号定位，再用 Image_ID + Model_Name 做断言。

安全措施
--------
1. 写之前把原表备份到 `work/_backup/`，文件名带时间戳；
2. 逐行断言 Image_ID 与 Model_Name 一致，任一行不一致立即中止，不写半张表；
3. `--dry-run` 只体检不落盘；
4. 八列里任一列全空时给出警告（多半是某位评分者还没填），但不阻断。

用法
----
    python 任务一_LLM_Judge_分数回填.py --dry-run
    python 任务一_LLM_Judge_分数回填.py
    python 任务一_LLM_Judge_分数回填.py --from 别的表.xlsx
"""

from __future__ import annotations

import argparse
import re
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

WORKSPACE = Path(__file__).resolve().parent
ORIGINAL = WORKSPACE / "任务一_LLM_Judge_评分表_100条.xlsx"
SCORED = WORKSPACE / "任务一_LLM_Judge_评分表_100条_带图中文.xlsx"
BACKUP_DIR = WORKSPACE / "work" / "_backup"

DIMS = ["语义", "覆盖", "幻觉", "流畅"]
SCORE_COLUMNS = [f"沈_{d}" for d in DIMS] + [f"邓_{d}" for d in DIMS]


def read_scored(path: Path) -> pd.DataFrame:
    frame = pd.read_excel(path, sheet_name="评分表")
    # 新版表头为了显示好看用了换行与括号说明（"沈\n语义"、"Image_ID（回填用，勿改）"），
    # 先归一化成机器可读的名字，再做校验。
    mapping = {}
    for column in frame.columns:
        key = str(column).replace("\n", "").replace(" ", "").strip()
        if key.startswith("Image_ID"):
            mapping[column] = "Image_ID"
        elif re.fullmatch(r"(沈|邓)(语义|覆盖|幻觉|流畅)", key):
            mapping[column] = f"{key[0]}_{key[1:]}"
        elif key in {"序号", "图片"}:
            mapping[column] = key
        elif key == "模型":
            mapping[column] = "Model_Name"
    frame = frame.rename(columns=mapping)

    needed = ["序号", "Image_ID", "Model_Name"] + SCORE_COLUMNS
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        raise SystemExit(f"{path.name} 缺少列：{missing}（现有列：{list(frame.columns)[:8]}）")
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description="把中文带图版的分数回填到英文原版")
    parser.add_argument("--from", dest="source", default=str(SCORED), help="填好分的评分表")
    parser.add_argument("--to", dest="target", default=str(ORIGINAL), help="要回填的原表")
    parser.add_argument("--dry-run", action="store_true", help="只体检，不写盘")
    args = parser.parse_args()

    source = Path(args.source)
    target = Path(args.target)
    if not source.is_file():
        raise SystemExit(f"找不到填分表：{source}")
    if not target.is_file():
        raise SystemExit(f"找不到原表：{target}")

    scored = read_scored(source).sort_values("序号").reset_index(drop=True)
    workbook = load_workbook(target)
    sheet = workbook["评分表"]

    header = {sheet.cell(row=1, column=c).value: c for c in range(1, sheet.max_column + 1)}
    for column in ["Image_ID", "Model_Name"] + SCORE_COLUMNS:
        if column not in header:
            raise SystemExit(f"原表缺少列 {column}，表头为 {list(header)}")

    # ---- 体检 ----
    filled = {c: int(pd.to_numeric(scored[c], errors="coerce").notna().sum()) for c in SCORE_COLUMNS}
    print(f"填分表：{source.name}（{len(scored)} 行）")
    for column, count in filled.items():
        flag = "✓" if count == len(scored) else ("空" if count == 0 else "部分")
        print(f"  {column:<8} {count:>3}/{len(scored)}  {flag}")

    empty = [c for c, n in filled.items() if n == 0]
    if empty:
        print(f"\n⚠️  这些列一条都没填：{empty}——确认是不是还有评分者没开始")

    mismatches = []
    for offset, row in scored.iterrows():
        excel_row = int(row["序号"]) + 1
        if excel_row > sheet.max_row:
            mismatches.append((excel_row, "超出原表行数"))
            continue
        origin_id = sheet.cell(row=excel_row, column=header["Image_ID"]).value
        origin_model = sheet.cell(row=excel_row, column=header["Model_Name"]).value
        if str(origin_id) != str(row["Image_ID"]) or str(origin_model) != str(row["Model_Name"]):
            mismatches.append((excel_row, f"{origin_id} / {origin_model} ↔ {row['Image_ID']} / {row['Model_Name']}"))

    if mismatches:
        print("\n✗ 行对齐失败，已中止（没有写任何东西）：")
        for excel_row, detail in mismatches[:10]:
            print(f"    第 {excel_row} 行：{detail}")
        return 1
    print(f"\n行对齐校验：{len(scored)} 行 Image_ID + Model_Name 全部一致 ✓")

    if args.dry_run:
        print("（--dry-run，未写盘）")
        return 0

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = BACKUP_DIR / f"{target.stem}_备份_{stamp}{target.suffix}"
    shutil.copy2(target, backup)
    print(f"原表已备份：{backup}")

    written = 0
    for offset, row in scored.iterrows():
        excel_row = int(row["序号"]) + 1
        for column in SCORE_COLUMNS:
            value = pd.to_numeric(row[column], errors="coerce")
            if pd.isna(value):
                continue
            sheet.cell(row=excel_row, column=header[column], value=int(value))
            written += 1

    workbook.save(target)
    print(f"已回填 {written} 格 → {target}")
    print("\n下一步：python 任务一_LLM_Judge_一致性汇总.py --by-model --out work/选做2_一致性")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
