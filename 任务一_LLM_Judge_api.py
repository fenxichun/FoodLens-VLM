# -*- coding: utf-8 -*-
"""任务一 LLM-as-Judge：调用大模型给 100 条生成句打 4 维分（1–5 有序整数）。

客户端
------
`AsyncAnthropic()` 不带参数，自动读取环境变量：
    ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN（二选一）
    ANTHROPIC_BASE_URL（走自建网关时用）
模型名硬编码为 "deepseek-flash"。

四维定义（system prompt 里原文给出，避免判官自由发挥）
------------------------------------------------------
语义 Semantic Correctness：句意与图像/参考句是否一致（1 完全错误 … 5 完全正确）
覆盖 Content Coverage：参考句里的关键食材/动作被提到多少（1 几乎未覆盖 … 5 基本全覆盖）
幻觉 Hallucination：**反向分**，5 = 完全没有幻觉（内容全部有图像/参考句支撑），1 = 严重幻觉
流畅 Fluency：语法与用词的自然程度（1 不成句 … 5 完全自然）

并发与容错
----------
* asyncio.Semaphore 限制在 15 以内（默认 15，可 --concurrency 调小）
* 每条最多重试 3 次（指数退避 1.5^attempt 秒），重试覆盖：网络异常、429、返回非 JSON
* JSON 解析三级：json.loads → 正则截取首个 {...} → 逐字段正则捞 "语义": 4 这类键值
* 分数统一校验为 1–5 的整数，越界则夹紧并计入 repaired 计数

落盘
----
输出到新文件（默认 任务一_LLM_Judge_评分表_100条_带LLM分.xlsx），
**写前断言输出路径与原表不同**，绝不可能覆盖原表。失败明细另存 work/llm_judge_errors.csv。

用法
----
    python 任务一_LLM_Judge_api.py --check              # 只看环境变量是否可见
    python 任务一_LLM_Judge_api.py --limit 2 --out work/冒烟.xlsx   # 冒烟测试
    python 任务一_LLM_Judge_api.py                      # 全量 100 条
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

WORKSPACE = Path(__file__).resolve().parent
DEFAULT_INPUT = WORKSPACE / "任务一_LLM_Judge_评分表_100条.xlsx"
DEFAULT_OUTPUT = WORKSPACE / "任务一_LLM_Judge_评分表_100条_带LLM分.xlsx"
ERROR_LOG = WORKSPACE / "work" / "llm_judge_errors.csv"

MODEL_NAME = "deepseek-flash"
# deepseek-flash 是推理模型：先吐 thinking 再吐正文，思考本身也计入 output_tokens。
# 200 时思考会把预算吃光、正文为空（实测 2/2 失败），故放到 1024。
MAX_TOKENS = 1024
MAX_ATTEMPTS = 3
DIMENSIONS = ["语义", "覆盖", "幻觉", "流畅"]
LLM_COLUMNS = [f"LLM_{name}" for name in DIMENSIONS]

SYSTEM_PROMPT = """你是一位严格的食物图像描述评审专家（LLM-as-Judge）。你会看到一张食物图像的参考描述（Reference Caption，人类标注）和一条模型生成的描述（Generated Caption），请从四个维度各打一个 1–5 的整数分。

评分标准：

1. 语义正确性（Semantic Correctness）
   判断生成句表达的意思是否与图像/参考句一致。
   5 = 完全一致，没有事实性错误
   4 = 基本一致，有轻微不准确
   3 = 大致相关，但有关键细节错误
   2 = 明显偏离，只有个别词对得上
   1 = 完全错误或与图像无关

2. 内容覆盖（Content Coverage）
   参考句中的关键食材、动作、容器、场景被生成句提到了多少。
   5 = 基本全覆盖
   4 = 覆盖大部分关键信息
   3 = 覆盖约一半
   2 = 只覆盖少量
   1 = 几乎未覆盖

3. 幻觉程度（Hallucination）—— 注意这是**反向**评分，分数越高越可信！
   5 = 完全没有幻觉，所有内容都能在图像/参考句中找到依据
   4 = 极轻微臆测
   3 = 有可察觉的编造，但不影响主体
   2 = 多处编造不存在的内容
   1 = 严重幻觉，主体内容凭空捏造
   ⚠️ 请特别注意：不要把这一维和前三维搞成同向。幻觉越少 → 分数越高（5）；幻觉越严重 → 分数越低（1）。

4. 语言流畅度（Fluency）
   5 = 语法与用词完全自然
   4 = 基本通顺，个别别扭
   3 = 可读懂但有明显语法问题
   2 = 结构混乱
   1 = 不成句

输出要求：
只输出一个 JSON 对象，不要任何解释、不要 Markdown 代码围栏、不要多余文字：
{"语义": <1-5 的整数>, "覆盖": <1-5 的整数>, "幻觉": <1-5 的整数>, "流畅": <1-5 的整数>}"""

USER_TEMPLATE = """Reference Caption: {reference}
Generated Caption: {generated}"""


# --------------------------------------------------------------------------- #
# JSON 解析：三级容错
# --------------------------------------------------------------------------- #
def _coerce_score(value: Any) -> tuple[int | None, bool]:
    """把任意输入变成 1–5 的整数；返回 (分数, 是否被修正过)。"""
    try:
        number = int(round(float(value)))
    except (TypeError, ValueError):
        return None, False
    if 1 <= number <= 5:
        return number, False
    return max(1, min(5, number)), True


def parse_scores(text: str) -> tuple[dict[str, int] | None, str, int]:
    """返回 (四个维度分或 None, 解析方式, 被修正的字段数)。"""
    if not text:
        return None, "empty", 0

    candidates: list[tuple[str, Any]] = []
    # 1) 直接 json.loads
    try:
        candidates.append(("json", json.loads(text.strip())))
    except (json.JSONDecodeError, TypeError):
        pass
    # 2) 正则截取第一个 {...}
    if not candidates:
        match = re.search(r"\{[^{}]*\}", text, flags=re.S)
        if match:
            try:
                candidates.append(("regex_block", json.loads(match.group(0))))
            except json.JSONDecodeError:
                pass
    # 3) 逐字段捞数字
    if not candidates:
        loose = {}
        for name in DIMENSIONS:
            found = re.search(rf'"?{name}"?\s*[:：]\s*(-?\d+(?:\.\d+)?)', text)
            if found:
                loose[name] = found.group(1)
        if len(loose) == len(DIMENSIONS):
            candidates.append(("field_regex", loose))

    if not candidates:
        return None, "unparsable", 0

    method, payload = candidates[0]
    if not isinstance(payload, dict):
        return None, "not_dict", 0

    scores, repaired = {}, 0
    for name in DIMENSIONS:
        raw = payload.get(name)
        if raw is None:  # 容忍英文键名
            for alt in {"语义": ["semantic", "semantics"], "覆盖": ["coverage"], "幻觉": ["hallucination"], "流畅": ["fluency"]}[name]:
                if alt in payload:
                    raw = payload[alt]
                    break
        value, fixed = _coerce_score(raw)
        if value is None:
            return None, "missing_field:" + name, 0
        scores[name] = value
        repaired += int(fixed)
    return scores, method, repaired


# --------------------------------------------------------------------------- #
# 单条调用（带重试）
# --------------------------------------------------------------------------- #
async def judge_one(
    client: Any,
    semaphore: asyncio.Semaphore,
    reference: str,
    generated: str,
    index: int,
) -> dict[str, Any]:
    from anthropic import APIStatusError, APIConnectionError, RateLimitError

    user_content = USER_TEMPLATE.format(reference=reference, generated=generated)
    last_error = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        async with semaphore:
            try:
                response = await client.messages.create(
                    model=MODEL_NAME,
                    max_tokens=MAX_TOKENS,
                    # anthropic SDK 2.x 后期版本把 temperature 从签名里去掉了，
                    # 直接传会报 TypeError：create() got an unexpected keyword argument。
                    # 走 extra_body 原样塞进请求 JSON，新旧 SDK 都能用。
                    extra_body={"temperature": 0.0},
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_content}],
                )
                text = "".join(
                    block.text for block in response.content if getattr(block, "type", "") == "text"
                ).strip()
                scores, method, repaired = parse_scores(text)
                if scores is not None:
                    return {
                        "index": index,
                        "ok": True,
                        "scores": scores,
                        "method": method,
                        "repaired": repaired,
                        "attempt": attempt,
                        "raw": text[:400],
                    }
                last_error = f"返回无法解析为 JSON：{text[:120]!r}（stop={getattr(response, 'stop_reason', '?')}, 输出 token={getattr(getattr(response, 'usage', None), 'output_tokens', '?')}）"
            except RateLimitError as exc:
                last_error = f"429 限流：{exc}"
            except APIConnectionError as exc:
                last_error = f"连接错误：{exc}"
            except APIStatusError as exc:
                last_error = f"HTTP {exc.status_code}：{exc.message if hasattr(exc, 'message') else exc}"
            except Exception as exc:  # noqa: BLE001 —— 判官脚本不该因为单条异常整体崩掉
                last_error = f"{type(exc).__name__}：{exc}"

        if attempt < MAX_ATTEMPTS:
            await asyncio.sleep(1.5 ** attempt)

    return {"index": index, "ok": False, "error": last_error, "attempt": MAX_ATTEMPTS}


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
async def run_judge(frame: pd.DataFrame, concurrency: int, verbose: bool, dry_run: bool = False) -> pd.DataFrame:
    from anthropic import AsyncAnthropic

    semaphore = asyncio.Semaphore(concurrency)

    if dry_run:
        # 干跑：不联网，用确定性的假判官验证"读表→并发→解析→落盘"整条链路。
        # 第 2 条故意返回带前缀文字的 JSON，用来走一遍正则兜底分支。
        async def fake(reference: str, generated: str, index: int) -> dict[str, Any]:
            await asyncio.sleep(0)
            scores = {"语义": 3, "覆盖": 4, "幻觉": 5, "流畅": 4}
            payload = '{"语义": 4, "覆盖": 3, "幻觉": 5, "流畅": 5}' if index % 2 else json.dumps(scores, ensure_ascii=False)
            text = payload if index % 2 == 0 else f"评分如下：{payload}"
            parsed, method, repaired = parse_scores(text)
            return {"index": index, "ok": True, "scores": parsed, "method": method,
                    "repaired": repaired, "attempt": 1, "raw": text}

        results = [await fake(str(row.get("Reference_Caption") or ""), str(row.get("Generated_Caption") or ""), idx)
                   for idx, row in frame.iterrows()]
        for name in DIMENSIONS:
            frame[f"LLM_{name}"] = [item["scores"][name] for item in results]
        frame["_llm_method"] = [item["method"] for item in results]
        frame["_llm_error"] = ["" for _ in results]
        return frame

    client = AsyncAnthropic()  # 不传参：自动读 ANTHROPIC_API_KEY / AUTH_TOKEN / BASE_URL
    tasks = [
        judge_one(
            client,
            semaphore,
            str(row.get("Reference_Caption") or "（缺失）"),
            str(row.get("Generated_Caption") or ""),
            index,
        )
        for index, row in frame.iterrows()
    ]

    results: list[dict[str, Any]] = []
    for done, coro in enumerate(asyncio.as_completed(tasks), start=1):
        results.append(await coro)
        if verbose and (done % 10 == 0 or done == len(tasks)):
            print(f"  已完成 {done}/{len(tasks)}", flush=True)

    results.sort(key=lambda item: item["index"])
    for name in DIMENSIONS:
        frame[f"LLM_{name}"] = [item["scores"].get(name) if item["ok"] else pd.NA for item in results]
    frame["_llm_method"] = [item.get("method", "") if item["ok"] else "" for item in results]
    frame["_llm_error"] = [item.get("error", "") for item in results]
    return frame


def describe_environment() -> bool:
    key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    base = os.environ.get("ANTHROPIC_BASE_URL")
    print("ANTHROPIC_API_KEY / AUTH_TOKEN:", "已设置" if key else "未设置 ✗")
    print("ANTHROPIC_BASE_URL:", base if base else "未设置（将走 api.anthropic.com）")
    return bool(key)


def main() -> int:
    parser = argparse.ArgumentParser(description="LLM-as-Judge 打分（Anthropic SDK + deepseek-flash）")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--concurrency", type=int, default=15, help="并发上限（≤15，防限流）")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 条（冒烟测试用）")
    parser.add_argument("--check", action="store_true", help="只检查环境变量，不调用模型")
    parser.add_argument("--dry-run", action="store_true", help="不联网，用假判官验证链路（冒烟用）")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.out)
    if not input_path.is_file():
        raise SystemExit(f"找不到评分表：{input_path}")
    if output_path.resolve() == input_path.resolve():
        raise SystemExit("输出路径与原表相同，脚本拒绝覆盖原表；请换一个 --out")

    if args.check:
        ok = describe_environment()
        print("SDK 版本:", __import__("anthropic").__version__)
        return 0 if ok else 1

    if not args.dry_run and not describe_environment():
        print("\n环境变量里没有 ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN，AsyncAnthropic() 无法发起请求")
        print("（实测报错：TypeError: Could not resolve authentication method）。请先设置：")
        print('  setx ANTHROPIC_API_KEY "sk-..."            # 或 ANTHROPIC_AUTH_TOKEN')
        print('  setx ANTHROPIC_BASE_URL "https://.../v1"   # 若走网关才需要')
        print("设置后需重开终端（setx 只影响新进程）。也可先加 --dry-run 验证链路。")
        return 2

    frame = pd.read_excel(input_path, sheet_name="评分表")
    if args.limit:
        frame = frame.head(args.limit).copy()
    if args.dry_run:
        print("⚠️ 干跑模式：不调用模型，分数为假值，仅验证链路")
    print(f"读入 {len(frame)} 条｜并发 {min(args.concurrency, 15)}｜模型 {MODEL_NAME}")

    frame = asyncio.run(run_judge(frame, min(args.concurrency, 15), not args.quiet, dry_run=args.dry_run))

    ok_count = int(frame[LLM_COLUMNS[0]].notna().sum())
    print(f"成功 {ok_count}/{len(frame)}")
    for name in LLM_COLUMNS:
        filled = frame[name].dropna()
        if not filled.empty:
            print(f"  {name}: 均值 {filled.mean():.2f}｜分布 {filled.astype(int).value_counts().sort_index().to_dict()}")
    methods = frame.loc[frame["_llm_method"] != "", "_llm_method"].value_counts().to_dict()
    if methods:
        print("  解析方式：", methods)

    failures = frame[frame["_llm_error"] != ""]
    if not failures.empty:
        ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
        failures[["Image_ID", "Model_Name", "_llm_error"]].to_csv(ERROR_LOG, index=False, encoding="utf-8-sig")
        print(f"  {len(failures)} 条失败，明细见 {ERROR_LOG}")

    # 落盘：四列分数 + 原表全部列；调试列不进最终表
    export = frame.drop(columns=["_llm_method", "_llm_error"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        export.to_excel(writer, index=False, sheet_name="评分表")
    print(f"已保存：{output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
