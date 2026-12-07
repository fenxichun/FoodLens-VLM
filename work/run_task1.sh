#!/usr/bin/env bash
# 任务一（食物图像描述生成）三结构顺序训练
#   A  : ResNet-101 + 加性注意力 + GRU
#   B1 : ResNet-101 + Transformer 解码器
#   B2 : ViT-B/16   + Transformer 解码器
# 严格同数据、同 seed=42、同 batch=32、同 bf16，保证 E1/E2 可归因。
set -u

PROJ=/root/foodlens/FoodLens
cd "$PROJ" || exit 1

export FOODLENS_FOOD500_ANNOTATIONS="$PROJ/data/raw/food500/annotations"
export FOODLENS_FOOD500_IMAGES="$PROJ/data/raw/food500/images"
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
mkdir -p logs results checkpoints

echo "=== [$(date '+%F %T')] TASK1 START on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

for cfg in resnet_gru resnet_transformer vit_transformer; do
  name="E1_${cfg}_s42"
  echo "=== [$(date '+%F %T')] start ${cfg} -> ${name} ==="
  python3 scripts/train_caption.py \
      --config "configs/caption/${cfg}.yaml" \
      --name "${name}" \
      --set train.num_workers=8 \
      >> "logs/task1_${cfg}.log" 2>&1
  rc=$?
  echo "=== [$(date '+%F %T')] ${cfg} exit=${rc} ==="
done

echo "=== [$(date '+%F %T')] TASK1 ALL_DONE ==="
