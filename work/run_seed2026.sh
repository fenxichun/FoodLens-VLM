#!/usr/bin/env bash
# 5.11 双随机种子：为最终主配置补 seed=2026
#   A    = ResNet-101 + Attn + GRU，全参微调
#   B1   = ResNet-101 + Transformer，全参微调
#   B2   = ViT-B/16 + Transformer，冻结编码器 + lr 3e-4
set -u
PROJ=/root/foodlens/FoodLens
cd "$PROJ" || exit 1
export FOODLENS_FOOD500_ANNOTATIONS="$PROJ/data/raw/food500/annotations"
export FOODLENS_FOOD500_IMAGES="$PROJ/data/raw/food500/images"
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

echo "=== SEED2026 START $(date '+%F %T') ==="

echo "--- $(date '+%F %T') A resnet_gru"
python3 scripts/train_caption.py --config configs/caption/resnet_gru.yaml \
    --name E1_resnet_gru_s2026 --seed 2026 --set train.num_workers=8 \
    --set checkpoint.dir=checkpoints/caption/seed2026/resnet_gru \
    >> logs/seed2026_A.log 2>&1
echo "    exit=$?"

echo "--- $(date '+%F %T') B1 resnet_transformer"
python3 scripts/train_caption.py --config configs/caption/resnet_transformer.yaml \
    --name E1_resnet_transformer_s2026 --seed 2026 --set train.num_workers=8 \
    --set checkpoint.dir=checkpoints/caption/seed2026/resnet_transformer \
    >> logs/seed2026_B1.log 2>&1
echo "    exit=$?"

echo "--- $(date '+%F %T') B2 vit_frozen"
python3 scripts/train_caption.py --config configs/caption/vit_transformer.yaml \
    --name E2b_vit_frozen_s2026 --seed 2026 --set train.num_workers=8 \
    --set model.encoder.freeze=true --set optimizer.lr=0.0003 \
    --set checkpoint.dir=checkpoints/caption/seed2026/vit_frozen \
    >> logs/seed2026_B2.log 2>&1
echo "    exit=$?"

echo "=== SEED2026 ALL_DONE $(date '+%F %T') ==="
