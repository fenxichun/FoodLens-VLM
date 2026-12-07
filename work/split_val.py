"""从 train.jsonl 分层切出 val.jsonl（每类轮询取样），保证 val 覆盖全部类别。

官方 Food-500 Cap 没有验证集，原配置把 val 指向 test，会导致每轮在测试集上早停。
这里从 train 切 1,000 条做验证集，test 保持原样、只在最终评测用一次。
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ANN = Path(r"D:\2026-2\神经网络与深度学习\FoodLens\data\raw\food500\annotations")
N_VAL = 1000
SEED = 42


def main() -> int:
    src = ANN / "train.jsonl"
    rows = [json.loads(line) for line in src.open(encoding="utf-8") if line.strip()]

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        # 按小写分组：parquet 的 cat 有 20 个仅大小写不同的变体（514 种写法 / 494 个真实类），
        # 不归一化会让同一个类被拆成两组，分层失效
        by_cat[(r.get("cat") or "unknown").lower()].append(r)

    rng = random.Random(SEED)
    pools = {}
    for cat, items in by_cat.items():
        items = list(items)
        rng.shuffle(items)
        pools[cat] = items

    cats = sorted(pools)
    val: list[dict] = []
    i = 0
    while len(val) < N_VAL and any(pools[c] for c in cats):
        c = cats[i % len(cats)]
        if pools[c]:
            val.append(pools[c].pop())
        i += 1

    kept: list[dict] = []
    for c in cats:
        kept.extend(pools[c])

    # 先写临时文件再替换，避免中途失败留下半截
    tmp_train = ANN / "train.jsonl.tmp"
    with tmp_train.open("w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_val = ANN / "val.jsonl.tmp"
    with tmp_val.open("w", encoding="utf-8") as fh:
        for r in val:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    tmp_train.replace(src)
    tmp_val.replace(ANN / "val.jsonl")

    cats_in_val = {(r["cat"] or "").lower() for r in val}
    report = {
        "train": len(kept),
        "val": len(val),
        "test": sum(1 for _ in (ANN / "test.jsonl").open(encoding="utf-8")),
        "cats_total": len(by_cat),
        "cats_in_val": len(cats_in_val),
        "min_per_cat_train": min(len(v) for v in pools.values()),
        "seed": SEED,
    }
    (ANN.parents[4] / "work" / "split_val.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
