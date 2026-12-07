#!/usr/bin/env bash
# 5.7 束宽消融：最优权重 × beam ∈ {1,3,5}，验证集
set -u
PROJ=/root/foodlens/FoodLens
cd "$PROJ" || exit 1
export FOODLENS_FOOD500_ANNOTATIONS="$PROJ/data/raw/food500/annotations"
export FOODLENS_FOOD500_IMAGES="$PROJ/data/raw/food500/images"
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

declare -A CFG=( [resnet_gru]=configs/caption/resnet_gru.yaml
                 [resnet_transformer]=configs/caption/resnet_transformer.yaml
                 [vit_frozen]=configs/caption/vit_transformer.yaml )
declare -A CKPT=( [resnet_gru]=checkpoints/caption/resnet_gru/best.pt
                  [resnet_transformer]=checkpoints/caption/resnet_transformer/best.pt
                  [vit_frozen]=checkpoints/caption/vit_frozen/best.pt )

echo "=== BEAM SWEEP START $(date '+%F %T') ==="
for key in resnet_gru resnet_transformer vit_frozen; do
  for b in 1 3 5; do
    name="beam_${key}_b${b}"
    echo "--- $(date '+%F %T') ${name}"
    python3 scripts/evaluate_caption.py \
        --config "${CFG[$key]}" \
        --checkpoint "${CKPT[$key]}" \
        --split val --beam-size "${b}" --name "${name}" \
        --set train.num_workers=6 >> logs/beam_sweep.log 2>&1
    echo "    exit=$?"
  done
done
echo "=== BEAM SWEEP DONE $(date '+%F %T') ==="
