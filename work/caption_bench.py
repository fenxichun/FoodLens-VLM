"""任务一（Food-500 Cap）本地 4060 训练耗时实测。

测四件事，拼出"每 epoch 要多久"：
1) 每结构 train step 耗时（batch 32, bf16, 含 backward/optimizer）
2) 每 batch beam=3 生成耗时（每 epoch 验证的大头）
3) 每 batch 读 PNG + 解码 + resize 耗时（num_workers=0 时串行瓶颈）
4) 4940 条语料的 BLEU/ROUGE/CIDEr 计算耗时

不下载任何预训练权重（pretrained=False），输出纯 JSON 到 work/caption_bench.json。
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(r"D:\2026-2\神经网络与深度学习\FoodLens")
sys.path.insert(0, str(ROOT))

from models.caption import CAPTION_MODELS  # noqa: E402
from src.evaluation.caption_metrics import compute_caption_metrics  # noqa: E402
from src.utils.config import load_config  # noqa: E402

# ---- Food-500 Cap 规模（官方仓库发布口径） ----
N_TRAIN = 19760
N_VAL = 4940
BATCH = 32
T_TOKENS = 15  # 句子平均长度（Food-500 Cap 参考描述 ~10-15 词）
VOCAB = 5000

CONFIGS = {
    "A: ResNet101+GRU": "configs/caption/resnet_gru.yaml",
    "B1: ResNet101+Transformer": "configs/caption/resnet_transformer.yaml",
    "B2: ViT-B/16+Transformer": "configs/caption/vit_transformer.yaml",
}


def bench_train_step(model, iters=5, warmup=2):
    x = torch.randn(BATCH, 3, 224, 224, device="cuda")
    y = torch.randint(3, VOCAB, (BATCH, T_TOKENS), device="cuda")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    times = []
    for i in range(iters + warmup):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x, y)
            loss = out["logits"].float().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        if i >= warmup:
            times.append(t1 - t0)
    peak = torch.cuda.max_memory_allocated() / 1024**3
    torch.cuda.reset_peak_memory_stats()
    return sum(times) / len(times), peak


def bench_generate(model, beam=3, max_length=30, bs=BATCH):
    x = torch.randn(bs, 3, 224, 224, device="cuda")
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            model.generate(x[:2], max_length=8, beam_size=1)  # warmup
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            model.generate(x, max_length=max_length, beam_size=beam)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
    return t1 - t0


def bench_image_io(n=BATCH, iters=5):
    from PIL import Image
    import torchvision.transforms as T

    files = sorted((ROOT.parent / "images" / "images" / "train").glob("*.png"))[:n]
    if not files:
        return None, 0
    tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    tf(Image.open(files[0]).convert("RGB"))  # warmup
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        for f in files:
            tf(Image.open(f).convert("RGB"))
        times.append(time.perf_counter() - t0)
    return sum(times) / len(times), len(files)


def bench_metrics(n=N_VAL):
    import random
    random.seed(0)
    words = [f"w{i}" for i in range(800)]
    preds, refs = {}, {}
    for i in range(n):
        preds[str(i)] = " ".join(random.choice(words) for _ in range(random.randint(8, 16)))
        refs[str(i)] = [" ".join(random.choice(words) for _ in range(random.randint(8, 16)))]
    t0 = time.perf_counter()
    compute_caption_metrics(preds, refs, spice=None)
    return time.perf_counter() - t0


def main() -> int:
    torch.cuda.init()
    torch.backends.cudnn.benchmark = True
    out = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "assumptions": {"n_train": N_TRAIN, "n_val": N_VAL, "batch": BATCH,
                        "cap_tokens": T_TOKENS, "vocab": VOCAB,
                        "note": "Food-500 Cap 规模按官方仓库 19,760 / 4,940；实际数据需核实"},
        "structures": {},
    }

    for label, cfg_path in CONFIGS.items():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        cfg = load_config(ROOT / cfg_path, overrides={"model.encoder.pretrained": False})
        cls = CAPTION_MODELS[cfg.get_path("model.name")]
        model = cls.from_config(cfg, vocab_size=VOCAB).cuda()
        model.train()
        step_s, peak = bench_train_step(model)
        model.eval()
        gen_s = bench_generate(model)
        steps_per_epoch = math.ceil(N_TRAIN / BATCH)
        val_batches = math.ceil(N_VAL / BATCH)
        out["structures"][label] = {
            "step_seconds": round(step_s, 4),
            "peak_alloc_GiB": round(peak, 3),
            "img_per_sec_train": round(BATCH / step_s, 1),
            "gen_batch_seconds_beam3": round(gen_s, 3),
            "train_epoch_min": round(steps_per_epoch * step_s / 60, 2),
            "val_generate_min": round(val_batches * gen_s / 60, 2),
        }
        del model
        torch.cuda.empty_cache()

    io_s, n_img = bench_image_io()
    out["image_io"] = {"batch_seconds": round(io_s, 4) if io_s else None,
                       "images": n_img,
                       "bytes_per_img_kb": None}
    out["metrics_seconds"] = round(bench_metrics(), 2)
    out["metrics_n"] = N_VAL

    # 拼每 epoch 与总账
    for label, row in out["structures"].items():
        io = io_s or 0.0
        step_total = row["step_seconds"] + io  # num_workers=0 时 IO 串行叠加
        row["step_seconds_with_io"] = round(step_total, 4)
        epoch = (math.ceil(N_TRAIN / BATCH) * step_total
                 + math.ceil(N_VAL / BATCH) * row["gen_batch_seconds_beam3"]
                 + out["metrics_seconds"]) / 60
        row["epoch_min_with_io"] = round(epoch, 2)
        row["epoch_min_no_io"] = round((math.ceil(N_TRAIN / BATCH) * row["step_seconds"]
                                        + math.ceil(N_VAL / BATCH) * row["gen_batch_seconds_beam3"]
                                        + out["metrics_seconds"]) / 60, 2)
        row["total_20ep_h"] = round(epoch * 20 / 60, 2)

    out["grand_total_20ep_3structures_h"] = round(
        sum(r["total_20ep_h"] for r in out["structures"].values()), 2)

    dst = ROOT.parent / "work" / "caption_bench.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written: {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
