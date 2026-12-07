#!/usr/bin/env bash
# 最终评测：先 val（带 SPICE，填主表），再 test（每个模型只跑一次）
set -u
PROJ=/root/foodlens/FoodLens
cd "$PROJ" || exit 1
export FOODLENS_FOOD500_ANNOTATIONS="$PROJ/data/raw/food500/annotations"
export FOODLENS_FOOD500_IMAGES="$PROJ/data/raw/food500/images"
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
JAR=/root/foodlens/spice/spice-1.0.jar

declare -A CFG=( [A]=configs/caption/resnet_gru.yaml
                 [B1]=configs/caption/resnet_transformer.yaml
                 [B2f]=configs/caption/vit_transformer.yaml )
declare -A CKPT=( [A]=checkpoints/caption/resnet_gru/best.pt
                  [B1]=checkpoints/caption/resnet_transformer/best.pt
                  [B2f]=checkpoints/caption/vit_frozen/best.pt )

echo "=== FINAL EVAL START $(date '+%F %T') ==="

for key in A B1 B2f; do
  echo "--- $(date '+%F %T') val ${key} (SPICE)"
  python3 scripts/evaluate_caption.py \
      --config "${CFG[$key]}" --checkpoint "${CKPT[$key]}" \
      --split val --beam-size 3 --name "valspice_${key}" \
      --set eval.spice_jar="${JAR}" --set train.num_workers=6 \
      >> logs/final_eval.log 2>&1
  echo "    exit=$?"
done

for key in A B1 B2f; do
  echo "--- $(date '+%F %T') TEST ${key} (SPICE, 只跑这一次)"
  python3 scripts/evaluate_caption.py \
      --config "${CFG[$key]}" --checkpoint "${CKPT[$key]}" \
      --split test --beam-size 3 --name "test_${key}_s42" --save-predictions \
      --set eval.spice_jar="${JAR}" --set train.num_workers=6 \
      >> logs/final_eval.log 2>&1
  echo "    exit=$?"
done

echo "=== FINAL EVAL DONE $(date '+%F %T') ==="
