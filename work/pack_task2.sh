#!/usr/bin/env bash
# 任务二收尾：结果打包 + /mnt 持久化（只放模型 I 的 best）+ 轻量权重 + 回传包
set -u
PROJ=/root/foodlens/FoodLens
cd "$PROJ" || exit 1
OUT=/root/pack_t2

rm -rf "$OUT"
mkdir -p "$OUT/logs" "$OUT/results" "$OUT/checkpoints" "$OUT/checkpoints_light"

cp -r logs/. "$OUT/logs/"
cp -r results/. "$OUT/results/"

cp checkpoints/nutrition/M1_A1_s42/best.pt "$OUT/checkpoints/M1_A1_s42_best.pt"
cp checkpoints/nutrition/E8_A3_s42/best.pt "$OUT/checkpoints/E8_A3_s42_best.pt"

echo "== 拷到 /mnt（模型 I 的 best.pt）"
mkdir -p /mnt/foodlens/modelI
cp "$OUT/checkpoints/M1_A1_s42_best.pt" /mnt/foodlens/modelI/
cp "$OUT/checkpoints/E8_A3_s42_best.pt" /mnt/foodlens/modelI/
mkdir -p /mnt/foodlens/modelI/logs /mnt/foodlens/modelI/results
cp -r logs/task2_*.log /mnt/foodlens/modelI/logs/ 2>/dev/null
cp -r results/train_nutrition results/evaluate_nutrition results/task2_extras /mnt/foodlens/modelI/results/ 2>/dev/null
df -h /mnt | tail -1
du -sh /mnt/foodlens/modelI

echo "== 轻量权重（只存 model_state）"
python3 - <<'PY'
import os
import torch

src = {
    "M1_A1_s42": "/root/pack_t2/checkpoints/M1_A1_s42_best.pt",
    "E8_A3_s42": "/root/pack_t2/checkpoints/E8_A3_s42_best.pt",
}
dst_dir = "/root/pack_t2/checkpoints_light"
for name, path in src.items():
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("model_state", payload) if isinstance(payload, dict) else payload
    out = os.path.join(dst_dir, name + "_model_state.pt")
    torch.save(state, out)
    print(name, "tensors", len(state), "->", round(os.path.getsize(out) / 1e6, 1), "MB")
PY

echo "== 回传包"
tar czf /root/task2_modelI_deliver.tgz -C "$OUT" logs results checkpoints_light
ls -lh /root/task2_modelI_deliver.tgz
echo "== PACK DONE $(date '+%F %T')"
