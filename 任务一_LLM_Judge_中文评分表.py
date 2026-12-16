# -*- coding: utf-8 -*-
"""生成「带图 + 中文对照」的人工评分表（选做② 用）。

为什么要有这个版本
------------------
原表只有 `test/Lentil_soup/Lentil_soup_0091.jpg` 这样的路径和两列英文，评分者要一边开文件管理器
找图、一边读英文，四维打分很容易凭印象。这一版把四件事一次做完：

1. **图片嵌进单元格**：行高与列宽按 150×112 px 固定，图随行滚动，不用另开窗口；
2. **英文描述配中文译文**：中文在前、英文原文在后。中文只是读得快，
   **「流畅」这一维必须看英文原文**，所以英文列不能删；
3. **分数列留空并分组**：沈四列 / 邓四列，浅色分隔，1–5 整数校验；
4. **保留 序号 + Image_ID**：`任务一_LLM_Judge_分数回填.py` 靠它把分数搬回英文原版。

译文走 deepseek（与判官同一端点），带本地缓存 `work/_zh_cache.json`，重跑不会重复计费。

用法
----
    python 任务一_LLM_Judge_中文评分表.py              # 翻译 + 生成表
    python 任务一_LLM_Judge_中文评分表.py --rebuild     # 只重建表，不调接口（缓存已有译文时用）

产物
----
    任务一_LLM_Judge_评分表_100条_带图中文.xlsx
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

WORKSPACE = Path(__file__).resolve().parent
BASE_XLSX = WORKSPACE / "任务一_LLM_Judge_评分表_100条.xlsx"
OUT_XLSX = WORKSPACE / "任务一_LLM_Judge_评分表_100条_带图中文.xlsx"
CACHE_JSON = WORKSPACE / "work" / "_zh_cache.json"
THUMB_DIR = WORKSPACE / ".workbuddy" / "tmp" / "thumbs"
IMAGE_ROOT = WORKSPACE / "FoodLens" / "data" / "raw" / "food500" / "images"

MODEL_NAME = "deepseek-flash"
BATCH = 8
CONCURRENCY = 4
MAX_ATTEMPTS = 3

DIMS = ["语义", "覆盖", "幻觉", "流畅"]
IMG_W, IMG_H = 150, 112
ROW_HEIGHT = 88

SYSTEM_PROMPT = """你是翻译助手。输入是一批英文的食物图像描述（每行一条），请逐条译成简洁、通顺的中文。

要求：
1. 完整保留食材、容器、烹饪方式和数量信息，不增不删，不做润色式改写；
2. 菜名用中文常见叫法，不确定的专有菜名（如 ikan bakar、aebleflaesk）保留原文并加简短说明；
3. 只输出 JSON 数组，形如 [{"id": 0, "zh": "……"}]，不要输出解释、不要用代码块包裹。

注意：译文会与英文原文并排给人工评分者看，准确性比文采重要。"""


# --------------------------------------------------------------------------- #
# 翻译
# --------------------------------------------------------------------------- #
def load_cache() -> Dict[str, str]:
    if CACHE_JSON.is_file():
        return json.loads(CACHE_JSON.read_text(encoding="utf-8"))
    return {}


def save_cache(cache: Dict[str, str]) -> None:
    CACHE_JSON.parent.mkdir(parents=True, exist_ok=True)
    CACHE_JSON.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_array(text: str) -> Optional[List[dict]]:
    if not text:
        return None
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    start, end = cleaned.find("["), cleaned.rfind("]")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, list) else None


async def translate_batch(client, semaphore, items: List[tuple], index: int) -> Dict[str, str]:
    """items = [(key, 英文)]，返回 {key: 中文}。"""
    payload = "\n".join(f'{i}. {english}' for i, (_key, english) in enumerate(items))
    for attempt in range(1, MAX_ATTEMPTS + 1):
        async with semaphore:
            try:
                response = await client.messages.create(
                    model=MODEL_NAME,
                    max_tokens=4096,
                    extra_body={"temperature": 0.0},
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": payload}],
                )
                text = "".join(
                    block.text for block in response.content if getattr(block, "type", "") == "text"
                ).strip()
                parsed = parse_array(text)
                if parsed:
                    out = {}
                    for row in parsed:
                        try:
                            position = int(row.get("id"))
                            chinese = str(row.get("zh", "")).strip()
                        except (TypeError, ValueError):
                            continue
                        if 0 <= position < len(items) and chinese:
                            out[items[position][0]] = chinese
                    if out:
                        print(f"  批 {index:02d}: {len(out)}/{len(items)} 条")
                        return out
                print(f"  批 {index:02d}: 第 {attempt} 次解析失败，长度 {len(text)}")
            except Exception as exc:  # noqa: BLE001
                print(f"  批 {index:02d}: 第 {attempt} 次异常 {type(exc).__name__}: {exc}")
        if attempt < MAX_ATTEMPTS:
            await asyncio.sleep(1.5**attempt)
    return {}


async def translate_all(texts: List[str], cache: Dict[str, str]) -> Dict[str, str]:
    from anthropic import AsyncAnthropic

    todo = [t for t in dict.fromkeys(texts) if t and t not in cache]
    print(f"待译 {len(todo)} 条（已有缓存 {len(cache)} 条）")
    if not todo:
        return cache

    client = AsyncAnthropic()
    semaphore = asyncio.Semaphore(CONCURRENCY)
    batches = [(key, english) for key, english in ((t, t) for t in todo)]
    chunks = [batches[i : i + BATCH] for i in range(0, len(batches), BATCH)]

    results = await asyncio.gather(
        *(translate_batch(client, semaphore, chunk, i + 1) for i, chunk in enumerate(chunks))
    )
    for piece in results:
        cache.update(piece)
    save_cache(cache)
    return cache


# --------------------------------------------------------------------------- #
# 图片
# --------------------------------------------------------------------------- #
def prepare_thumb(image_id: str, index: int) -> Optional[Path]:
    source = IMAGE_ROOT / image_id.replace("/", os.sep)
    if not source.is_file():
        return None
    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    target = THUMB_DIR / f"{index:03d}.jpg"
    if target.is_file():
        return target
    try:
        from PIL import Image as PILImage

        with PILImage.open(source) as handle:
            handle = handle.convert("RGB")
            width, height = handle.size
            scale = max(IMG_W / width, IMG_H / height)
            handle = handle.resize((int(width * scale) + 1, int(height * scale) + 1), PILImage.LANCZOS)
            left = (handle.width - IMG_W) // 2
            top = (handle.height - IMG_H) // 2
            handle = handle.crop((left, top, left + IMG_W, top + IMG_H))
            handle.save(target, "JPEG", quality=82)
        return target
    except ImportError:
        return source


# --------------------------------------------------------------------------- #
# 建表
# --------------------------------------------------------------------------- #
THIN = Side(style="thin", color="D3D1C7")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
HEAD_FILL = PatternFill("solid", fgColor="E6F1FB")
SHEN_FILL = PatternFill("solid", fgColor="FAEEDA")
DENG_FILL = PatternFill("solid", fgColor="E1F5EE")
HEAD_FONT = Font(bold=True, size=11, color="2C2C2A")
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
WRAP = Alignment(horizontal="left", vertical="center", wrap_text=True)


def build(frame: pd.DataFrame, cache: Dict[str, str]) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "评分表"

    headers = [
        ("序号", 6),
        ("图片", 22),
        ("模型", 11),
        ("生成描述（中文）", 40),
        ("生成描述（英文原文）", 44),
        ("参考描述（中文）", 38),
        ("参考描述（英文原文）", 44),
        ("沈\n语义", 7),
        ("沈\n覆盖", 7),
        ("沈\n幻觉", 7),
        ("沈\n流畅", 7),
        ("邓\n语义", 7),
        ("邓\n覆盖", 7),
        ("邓\n幻觉", 7),
        ("邓\n流畅", 7),
        ("Image_ID（回填用，勿改）", 40),
    ]
    for column, (title, width) in enumerate(headers, start=1):
        cell = sheet.cell(row=1, column=column, value=title)
        cell.font = HEAD_FONT
        cell.alignment = CENTER
        cell.border = BORDER
        if 8 <= column <= 11:
            cell.fill = SHEN_FILL
        elif 12 <= column <= 15:
            cell.fill = DENG_FILL
        else:
            cell.fill = HEAD_FILL
        sheet.column_dimensions[get_column_letter(column)].width = width
    sheet.row_dimensions[1].height = 34

    missing: List[str] = []
    for offset, row in frame.reset_index(drop=True).iterrows():
        excel_row = offset + 2
        sheet.row_dimensions[excel_row].height = ROW_HEIGHT
        generated = str(row["Generated_Caption"]).strip()
        reference = str(row["Reference_Caption"]).strip()

        values = [
            offset + 1,
            None,
            str(row["Model_Name"]),
            cache.get(generated, ""),
            generated,
            cache.get(reference, ""),
            reference,
        ]
        for column, value in enumerate(values, start=1):
            cell = sheet.cell(row=excel_row, column=column, value=value)
            cell.border = BORDER
            cell.alignment = CENTER if column in (1, 2, 3) else WRAP
            if column == 1:
                cell.font = Font(size=10, color="5F5E5A")
            elif column in (4, 6):
                cell.font = Font(size=10)
            else:
                cell.font = Font(size=9, color="444441")

        for column in range(8, 16):
            cell = sheet.cell(row=excel_row, column=column)
            cell.border = BORDER
            cell.alignment = CENTER
            cell.font = Font(size=11)
        tail = sheet.cell(row=excel_row, column=16, value=str(row["Image_ID"]))
        tail.border = BORDER
        tail.font = Font(size=8, color="B4B2A9")
        tail.alignment = Alignment(vertical="center")

        thumb = prepare_thumb(str(row["Image_ID"]), offset + 1)
        if thumb is None:
            missing.append(str(row["Image_ID"]))
            sheet.cell(row=excel_row, column=2, value="缺图").font = Font(size=9, color="A32D2D")
        else:
            picture = XLImage(str(thumb))
            picture.width, picture.height = IMG_W, IMG_H
            sheet.add_image(picture, f"B{excel_row}")

    validation = DataValidation(
        type="whole", operator="between", formula1="1", formula2="5", allow_blank=True,
        showErrorMessage=True, errorTitle="只能填 1–5", error="请键入 1、2、3、4、5 的整数",
    )
    sheet.add_data_validation(validation)
    for column in range(8, 16):
        letter = get_column_letter(column)
        validation.add(f"{letter}2:{letter}{len(frame) + 1}")

    sheet.freeze_panes = "D2"
    sheet.auto_filter.ref = f"A1:P{len(frame) + 1}"
    sheet.sheet_view.zoomScale = 90

    add_readme(workbook, len(frame))
    OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(OUT_XLSX)

    print(f"\n已生成：{OUT_XLSX}")
    print(f"  行数 {len(frame)}｜图片缺失 {len(missing)}｜译文缺失 {sum(1 for k in frame['Generated_Caption'] if not cache.get(str(k).strip())) }")
    if missing:
        print("  缺图明细：", missing[:5])


def add_readme(workbook: Workbook, total: int) -> None:
    sheet = workbook.create_sheet("评分说明")
    sheet.column_dimensions["A"].width = 16
    sheet.column_dimensions["B"].width = 92
    sheet.sheet_view.showGridLines = False

    rows = [
        ("选做② LLM-as-Judge · 人工评分表", ""),
        ("", ""),
        ("怎么填", f"共 {total} 行。沈智豪填 H–K 四列，邓梓萱填 L–O 四列，各 1–5 的整数。"),
        ("分工", "两人都要评全部 100 条（每人 400 格），分两晚做：第一晚 1–50 行，第二晚 51–100 行。"),
        ("为什么不能各评 50 条", "加权 κ 只能在两人评过同一批样本时才算得出；没有重叠就没有 κ。"),
        ("盲评", "不要看判官分，也不要中途对答案。表里不含判官分，就是为了避免锚定。"),
        ("", ""),
        ("四维判据", ""),
        ("语义", "生成句与图片/参考句说的事是否一致。1 完全错或无中生有 · 5 完全一致"),
        ("覆盖", "参考句里的关键食材、动作、容器被提到多少。1 几乎没覆盖 · 5 基本全覆盖"),
        ("幻觉", "反向分：内容有多少是编的。1 大面积编造 · 5 全都有依据"),
        ("流畅", "英文原文的语法与搭配。1 不成句 · 5 完全自然。这一维请看英文列，不要看译文"),
        ("", ""),
        ("开头先校准 10 条", "两人各自先评前 10 行，不商量；再对一遍，把差 2 分以上的挑出来讨论依据；对齐后评剩下 90 行。这 10 行不重评，直接计入。"),
        ("注意", "Image_ID 列不要动、不要排序、不要删行——分数回填靠「序号 + Image_ID」对齐。"),
        ("", ""),
        ("填完之后", "告诉沈智豪跑 任务一_LLM_Judge_分数回填.py，把八列分数搬回英文原版，再跑一致性汇总。"),
    ]
    for index, (label, content) in enumerate(rows, start=1):
        left = sheet.cell(row=index, column=1, value=label)
        right = sheet.cell(row=index, column=2, value=content)
        if index == 1:
            left.font = Font(bold=True, size=14)
        else:
            left.font = Font(bold=True, size=10, color="2C2C2A")
            right.font = Font(size=10, color="2C2C2A")
        left.alignment = Alignment(vertical="top", wrap_text=True)
        right.alignment = Alignment(vertical="top", wrap_text=True)
        sheet.row_dimensions[index].height = 30 if content else 12


def main() -> int:
    parser = argparse.ArgumentParser(description="生成带图 + 中文对照的人工评分表")
    parser.add_argument("--rebuild", action="store_true", help="跳过翻译，仅用缓存重建")
    args = parser.parse_args()

    frame = pd.read_excel(BASE_XLSX, sheet_name="评分表")
    cache = load_cache()

    if not args.rebuild:
        texts = [str(v).strip() for v in frame["Generated_Caption"]] + [
            str(v).strip() for v in frame["Reference_Caption"]
        ]
        cache = asyncio.run(translate_all(texts, cache))

    build(frame, cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
