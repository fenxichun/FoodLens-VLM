"""诊断两类隐患：
1) jsonl 里 image 路径在 Windows 大小写不敏感下是否指向同一个文件（会静默覆盖成错图）；
2) cat 字段与磁盘目录名不一致的具体形态（514 个 cat vs 494 个目录）。
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(r"D:\2026-2\神经网络与深度学习\FoodLens\data\raw\food500")
ANN = BASE / "annotations"


def main() -> int:
    rep: dict = {}
    for split in ("train", "test"):
        rows = [json.loads(l) for l in (ANN / f"{split}.jsonl").open(encoding="utf-8") if l.strip()]
        lower = [r["image"].lower() for r in rows]
        cnt = Counter(lower)
        dup = {k: v for k, v in cnt.items() if v > 1}

        # cat 与路径里的目录名
        mism = defaultdict(set)
        with_dir = 0
        for r in rows:
            parts = r["image"].split("/")
            # image 形如 "<split>/<dir>/<name>"
            d = parts[1] if len(parts) >= 3 else ""
            c = r["cat"]
            if d.lower() != c.lower():
                mism[c].add(d)
            if len(parts) >= 3:
                with_dir += 1

        rep[split] = {
            "rows": len(rows),
            "unique_lower_paths": len(cnt),
            "duplicate_path_groups": len(dup),
            "dup_examples": list(dup.items())[:5],
            "cat_dir_mismatch_cats": len(mism),
            "mismatch_detail": {k: sorted(v) for k, v in list(mism.items())[:12]},
            "rows_with_dir": with_dir,
        }
    (BASE.parent.parent.parent.parent / "work" / "path_diag.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
