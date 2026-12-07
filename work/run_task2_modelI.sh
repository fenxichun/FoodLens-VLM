#!/usr/bin/env bash
# 任务二第一阶段：模型 I（ResNet-101 三分支）7 个 Run
#   M1_A1_s42        主配置（兼作 E8-A1 / E7-不加权 / E4-ImageNet 基准）
#   M1_A1_s2026      主配置的第二随机种子
#   E8_A0_s42        A0：全负样本 + 类别权重
#   E8_A2_s42        A2：硬掩码（仅 cov>=0.99 才启用负样本）+ 类别权重
#   E8_A3_s42        A3：软权重 + 无类别权重
#   E7_cov_weighted_s42  E7：总重损失按 coverage 加权
#   E4_transfer_s42  E4：用任务一 A 的 ResNet-101 编码器初始化
set -u
PROJ=/root/foodlens/FoodLens
cd "$PROJ" || exit 1
export FOODLENS_N5K_ANNOTATIONS="$PROJ/data/raw/nutrition5k/annotations"
export FOODLENS_N5K_IMAGES="$PROJ/data/raw/nutrition5k/images"
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

BASE="python3 scripts/train_nutrition.py --config configs/nutrition/cnn_multitask.yaml --set train.num_workers=8"

echo "=== TASK2 MODEL-I START $(date '+%F %T') ==="

run () {
  name="$1"; shift
  echo "--- $(date '+%F %T') ${name}"
  $BASE --name "$name" --set checkpoint.dir="checkpoints/nutrition/${name}" "$@" \
      >> "logs/task2_${name}.log" 2>&1
  echo "    exit=$?"
}

run M1_A1_s42
run M1_A1_s2026 --seed 2026
run E8_A0_s42 --set loss.neg_weight_mode=all_negative
run E8_A2_s42 --set loss.neg_weight_mode=full_only
run E8_A3_s42 --set loss.use_class_weights=false
run E7_cov_weighted_s42 --set loss.coverage_weighted_total=true
run E4_transfer_s42 --set model.backbone.weights_path=/root/foodlens/e4_init/resnet101_from_captionA.pt

echo "=== TASK2 MODEL-I ALL_DONE $(date '+%F %T') ==="
