"""验证"PNG 解码是不是本地任务一的真瓶颈"，以及预处理成小 JPEG 能省多少。

对比三种读图路径（32 张）：
  A) 原 PNG（512², 约 400KB）完整 resize 256 + crop 224
  B) 原 PNG 解码后仅短边缩到 224（省掉二次缩放）
  C) 预先转成 256 短边 JPEG q=90 再读（模拟"离线预缩放缓存"）
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from PIL import Image
import torchvision.transforms as T

ROOT = Path(r"D:\2026-2\神经网络与深度学习")
SRC = ROOT / "images" / "images" / "train"
CACHE = ROOT / "work" / "_jpeg_cache"
N = 32

tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def timed(fn, iters=5):
    fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return sum(ts) / len(ts)


def main() -> int:
    files = sorted(SRC.glob("*.png"))[:N]
    CACHE.mkdir(parents=True, exist_ok=True)
    jpgs = []
    for f in files:
        dst = CACHE / (f.stem + ".jpg")
        if not dst.exists():
            im = Image.open(f).convert("RGB")
            im.thumbnail((256, 256), Image.BICUBIC)
            im.save(dst, "JPEG", quality=90)
        jpgs.append(dst)

    def a():
        for f in files:
            tf(Image.open(f).convert("RGB"))

    def b():
        for f in files:
            im = Image.open(f).convert("RGB")
            im.thumbnail((256, 256), Image.BICUBIC)
            tf(im)

    def c():
        for f in jpgs:
            tf(Image.open(f).convert("RGB"))

    src_px = Image.open(files[0]).size
    out = {
        "n_images": len(files),
        "source_size": list(src_px),
        "source_avg_kb": round(sum(f.stat().st_size for f in files) / len(files) / 1024, 1),
        "cache_avg_kb": round(sum(f.stat().st_size for f in jpgs) / len(jpgs) / 1024, 1),
        "A_png_resize_batch_s": round(timed(a), 4),
        "B_png_thumbnail_batch_s": round(timed(b), 4),
        "C_jpeg_cached_batch_s": round(timed(c), 4),
        "speedup_C_vs_A": round(timed(a) / timed(c), 2),
    }
    dst = ROOT / "work" / "jpeg_probe.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
