#!/usr/bin/env bash
# 评测结束后的收尾：打包产物 → 拷到 /mnt 持久盘 → 造轻量权重与本地回传包
set -u
PROJ=/root/foodlens/FoodLens
OUT=/root/pack
cd "$PROJ" || exit 1

rm -rf "$OUT"
mkdir -p "$OUT/logs" "$OUT/results" "$OUT/data/annotations" "$OUT/data/metadata" "$OUT/checkpoints"

cp -r logs/. "$OUT/logs/"
cp -r results/. "$OUT/results/"
cp data/raw/food500/annotations/train.jsonl data/raw/food500/annotations/val.jsonl \
   data/raw/food500/annotations/test.jsonl "$OUT/data/annotations/"
cp data/metadata/food500_vocab.json "$OUT/data/metadata/"

cp checkpoints/caption/resnet_gru/best.pt        "$OUT/checkpoints/A_resnet_gru_best.pt"
cp checkpoints/caption/resnet_transformer/best.pt "$OUT/checkpoints/B1_resnet_transformer_best.pt"
cp checkpoints/caption/vit_frozen/best.pt        "$OUT/checkpoints/B2f_vit_frozen_best.pt"

echo "== pack 大小"
du -sh "$OUT" "$OUT"/*

echo "== 拷到 /mnt 持久盘（只留 best，不带 last.pt 与失败的 B2 原版）"
rm -rf /mnt/foodlens
mkdir -p /mnt/foodlens
cp -r "$OUT"/. /mnt/foodlens/
du -sh /mnt/foodlens
df -h /mnt | tail -1

echo "== 生成轻量权重（只存 model_state，供 E4 迁移与本地回传）"
python3 - <<'PY'
import os
import torch

src = {
    "A_resnet_gru": "/root/pack/checkpoints/A_resnet_gru_best.pt",
    "B1_resnet_transformer": "/root/pack/checkpoints/B1_resnet_transformer_best.pt",
    "B2f_vit_frozen": "/root/pack/checkpoints/B2f_vit_frozen_best.pt",
}
dst_dir = "/root/pack/checkpoints_light"
os.makedirs(dst_dir, exist_ok=True)
for name, path in src.items():
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("model_state", payload) if isinstance(payload, dict) else payload
    out = os.path.join(dst_dir, name + "_model_state.pt")
    torch.save(state, out)
    print(name, "params", len(state), "->", round(os.path.getsize(out) / 1e6, 1), "MB")
PY

echo "== 打一个回传包（日志/结果/标注/轻量权重）"
tar czf /root/foodlens_deliver.tgz -C /root/pack logs results data checkpoints_light
ls -lh /root/foodlens_deliver.tgz

echo "== PACK DONE $(date '+%F %T')"
