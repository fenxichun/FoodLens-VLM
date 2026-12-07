#!/usr/bin/env bash
# 任务二：测试集一次性评测（τ 全部来自验证集，不在测试集上调参）
set -u
PROJ=/root/foodlens/FoodLens
cd "$PROJ" || exit 1
export FOODLENS_N5K_ANNOTATIONS="$PROJ/data/raw/nutrition5k/annotations"
export FOODLENS_N5K_IMAGES="$PROJ/data/raw/nutrition5k/images"
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
CFG=configs/nutrition/cnn_multitask.yaml

echo "=== TEST EVAL START $(date '+%F %T') ==="
for pair in "M1_A1_s42:0.20" "E8_A3_s42:0.20" "E7_cov_weighted_s42:0.20" "E4_transfer_s42:0.15"; do
  name="${pair%%:*}"
  tau="${pair##*:}"
  echo "--- $(date '+%F %T') test ${name} tau=${tau}"
  python3 scripts/evaluate_nutrition.py --config "$CFG" \
      --checkpoint "checkpoints/nutrition/${name}/best.pt" \
      --split test --threshold "$tau" --name "test_${name}" \
      --set train.num_workers=6 >> logs/task2_eval_test.log 2>&1
  echo "    exit=$?"
done

echo "--- $(date '+%F %T') 表3-1 朴素基线 + JSON 三级校验（主配置）"
python3 scripts/task2_extras.py --config "$CFG" \
    --checkpoint checkpoints/nutrition/M1_A1_s42/best.pt \
    --split test --threshold 0.20 --name extras_test \
    --set train.num_workers=6 >> logs/task2_extras.log 2>&1
echo "    exit=$?"

echo "=== TEST EVAL DONE $(date '+%F %T') ==="
