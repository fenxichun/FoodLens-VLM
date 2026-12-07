"""在本地 GPU 上实测 FoodLens 三个结构的显存峰值与每步耗时。

不下载任何预训练权重（pretrained=False），只测"前向 + 反向"的显存与速度。
结果写 work/gpu_probe.json，供判断 4060 Laptop 8GB 是否够用。
"""
from __future__ import annotations

import gc
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(r"D:\2026-2\神经网络与深度学习\FoodLens")
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402


class Cfg:
    """最小的 config 替身，只需支持 get_path。"""

    def __init__(self, d):
        self.d = d

    def get_path(self, path, default=None):
        cur = self.d
        for key in path.split("."):
            if not isinstance(cur, dict) or key not in cur:
                return default
            cur = cur[key]
        return cur


def measure(name, build, forward_loss, batch_sizes, dtype=torch.bfloat16, iters=3):
    """逐档测 batch_size，OOM 就记下来继续下一档。"""
    rows = []
    for bs in batch_sizes:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            model, inputs = build(bs)
            model.train()
            model.cuda()
            inputs = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in inputs.items()}

            # 预热一次
            with torch.autocast("cuda", dtype=dtype):
                loss = forward_loss(model, inputs)
            loss.backward()
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            for _ in range(iters):
                with torch.autocast("cuda", dtype=dtype):
                    loss = forward_loss(model, inputs)
                loss.backward()
                model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            step_s = (time.perf_counter() - t0) / iters

            rows.append({
                "batch_size": bs,
                "status": "ok",
                "peak_alloc_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "peak_reserved_GiB": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                "step_seconds": round(step_s, 3),
                "img_per_sec": round(bs / step_s, 1),
            })
        except torch.cuda.OutOfMemoryError as exc:
            rows.append({"batch_size": bs, "status": "OOM", "detail": str(exc).splitlines()[0]})
        except Exception as exc:  # 结构写错时也要留痕，而不是静默跳过
            rows.append({
                "batch_size": bs,
                "status": "ERROR",
                "detail": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc(limit=3),
            })
        finally:
            for obj in ("model", "inputs", "loss"):
                if obj in locals():
                    del locals()[obj]
            gc.collect()
            torch.cuda.empty_cache()
    return {"structure": name, "rows": rows}


def main():
    report = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device_count": torch.cuda.device_count(),
        "devices": [],
        "measurements": [],
    }
    for i in range(torch.cuda.device_count()):
        prop = torch.cuda.get_device_properties(i)
        free, total = torch.cuda.mem_get_info(i)
        report["devices"].append({
            "index": i,
            "name": prop.name,
            "total_GiB": round(prop.total_memory / 2**30, 2),
            "free_now_GiB": round(free / 2**30, 2),
            "capability": f"{prop.major}.{prop.minor}",
            "bf16_supported": torch.cuda.is_bf16_supported(),
        })

    if not torch.cuda.is_available():
        report["error"] = "CUDA 不可用"
        Path("gpu_probe.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    from models.caption.resnet_gru import ResNetGRUCaptioner
    from models.caption.vit_transformer import ViTTransformerCaptioner
    from models.nutrition.cnn_multitask import CNNMultiTaskNutrition

    vocab = 2000

    def build_gru(bs):
        cfg = Cfg({
            "data": {"image_size": 224},
            "model": {
                "name": "resnet_gru",
                "encoder": {"name": "resnet101", "pretrained": False, "freeze": False},
                "decoder": {"type": "gru", "embed_dim": 512, "hidden_dim": 512,
                            "attention_dim": 512, "dropout": 0.3},
                "vocab_size": vocab,
            },
        })
        model = ResNetGRUCaptioner.from_config(cfg, vocab_size=vocab)
        images = torch.randn(bs, 3, 224, 224)
        caps = torch.randint(3, vocab, (bs, 21))
        return model, {"images": images, "captions": caps}

    def loss_caption(model, batch):
        out = model(batch["images"], batch["captions"])
        return out["logits"].float().mean()

    report["measurements"].append(
        measure("A: ResNet101+GRU @224", build_gru, loss_caption, [16, 32, 48])
    )

    def build_vit(bs):
        cfg = Cfg({
            "data": {"image_size": 224},
            "model": {
                "name": "vit_transformer",
                "encoder": {"name": "vit_b16", "pretrained": False, "freeze": False},
                "decoder": {"type": "transformer", "num_layers": 4, "d_model": 512,
                            "nhead": 8, "dim_feedforward": 2048, "dropout": 0.1},
                "vocab_size": vocab,
            },
        })
        model = ViTTransformerCaptioner.from_config(cfg, vocab_size=vocab)
        images = torch.randn(bs, 3, 224, 224)
        caps = torch.randint(3, vocab, (bs, 21))
        return model, {"images": images, "captions": caps}

    report["measurements"].append(
        measure("B2: ViT-B/16+Transformer @224", build_vit, loss_caption, [16, 32])
    )

    def build_nutrition(bs):
        cfg = Cfg({
            "data": {"image_size": 224, "log_targets": [True, True, False, False, False]},
            "model": {
                "name": "cnn_multitask",
                "num_classes": 158,
                "backbone": {"name": "resnet101", "pretrained": False, "freeze": False, "out_dim": 512},
                "heads": {"attention_hidden_dim": None, "weight_hidden_dim": 512,
                          "nutrition_hidden_dim": 256, "dropout": 0.2},
            },
        })
        model = CNNMultiTaskNutrition.from_config(cfg, class_names=[f"c{i}" for i in range(158)])
        images = torch.randn(bs, 3, 224, 224)
        return model, {"images": images}

    def loss_nutrition(model, batch):
        out = model(batch["images"])
        return (out["cls_logits"].float().mean()
                + out["weight_pred"].float().mean()
                + out["nutrition_pred"].float().mean())

    report["measurements"].append(
        measure("Model I: ResNet101 三分支 @224", build_nutrition, loss_nutrition, [16, 32, 48])
    )

    out = Path(__file__).with_name("gpu_probe.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", out)


if __name__ == "__main__":
    main()
