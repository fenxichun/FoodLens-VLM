#!/usr/bin/env bash
# 模型 II 收尾：只保存 LoRA adapter（不存 2B 基础权重）+ 日志 + 评测 JSON + M0 报告
set -u
PROJ=/root/foodlens/FoodLens
cd "$PROJ" || exit 1
OUT=/root/pack_t2b

rm -rf "$OUT"
mkdir -p "$OUT/logs" "$OUT/results" "$OUT/adapters"

cp logs/e6_*.log logs/eval_*.log logs/m0_probe.log "$OUT/logs/" 2>/dev/null
cp -r results/train_qwen2vl "$OUT/results/" 2>/dev/null
cp -r results/evaluate_qwen2vl "$OUT/results/" 2>/dev/null
cp -r results/probe_qwen2vl_m0 "$OUT/results/" 2>/dev/null

for name in E6_r16_s42 E6_r32_s42 E6_qlora_s42; do
  mkdir -p "$OUT/adapters/$name"
  cp "checkpoints/vlm/$name/adapter_epoch2/adapter_config.json" "$OUT/adapters/$name/" 2>/dev/null
  cp "checkpoints/vlm/$name/adapter_epoch2/adapter_model.safetensors" "$OUT/adapters/$name/" 2>/dev/null
done

echo "== adapter 大小"
du -sh "$OUT/adapters"/* 2>/dev/null

echo "== 拷到 /mnt/foodlens/modelII（只放 adapter，不放 4.4GB 基座）"
mkdir -p /mnt/foodlens/modelII
rm -rf /mnt/foodlens/modelII/*
cp -r "$OUT"/. /mnt/foodlens/modelII/
df -h /mnt | tail -1

echo "== 回传包"
tar czf /root/task2_modelII_deliver.tgz -C "$OUT" logs results adapters
ls -lh /root/task2_modelII_deliver.tgz
echo "== PACK DONE $(date '+%F %T')"
