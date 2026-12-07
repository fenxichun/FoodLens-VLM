#!/usr/bin/env bash
# 任务二：7 个 run 在验证集上搜阈值（τ 只在 val 上选）
set -u
PROJ=/root/foodlens/FoodLens
cd "$PROJ" || exit 1
export FOODLENS_N5K_ANNOTATIONS="$PROJ/data/raw/nutrition5k/annotations"
export FOODLENS_N5K_IMAGES="$PROJ/data/raw/nutrition5k/images"
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

echo "=== VAL THRESHOLD SEARCH START $(date '+%F %T') ==="
for name in M1_A1_s42 M1_A1_s2026 E8_A0_s42 E8_A2_s42 E8_A3_s42 E7_cov_weighted_s42 E4_transfer_s42; do
  echo "--- $(date '+%F %T') ${name}"
  python3 scripts/evaluate_nutrition.py --config configs/nutrition/cnn_multitask.yaml \
      --checkpoint "checkpoints/nutrition/${name}/best.pt" \
      --split val --search-threshold --name "val_${name}" \
      --set train.num_workers=6 >> logs/task2_eval_val.log 2>&1
  echo "    exit=$?"
done
echo "=== VAL DONE $(date '+%F %T') ==="
