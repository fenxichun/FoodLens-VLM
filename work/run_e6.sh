#!/usr/bin/env bash
# E6：模型 II 三组配置（BF16 LoRA r=16 / r=32 / 4-bit QLoRA r=16）
# BS / ACC 由 M0 实测结果决定，等效 batch = BS × ACC = 16
set -u
PROJ=/root/foodlens/FoodLens
cd "$PROJ" || exit 1
export FOODLENS_N5K_ANNOTATIONS="$PROJ/data/raw/nutrition5k/annotations"
export FOODLENS_N5K_IMAGES="$PROJ/data/raw/nutrition5k/images"
export FOODLENS_QWEN_PATH=/root/.cache/huggingface/Qwen2-VL-2B-Instruct
export HF_HOME=/root/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

BS=${BS:-2}
ACC=${ACC:-8}
CFG=configs/vlm/qwen2vl_lora.yaml

echo "=== E6 START $(date '+%F %T') BS=${BS} ACC=${ACC} ==="

echo "--- $(date '+%F %T') E6_r16_s42"
python3 scripts/train_qwen2vl.py --config "$CFG" --name E6_r16_s42 \
    --set train.batch_size="$BS" --set train.grad_accum="$ACC" \
    --set checkpoint.dir=checkpoints/vlm/E6_r16_s42 \
    >> logs/e6_r16.log 2>&1
echo "    exit=$?"

echo "--- $(date '+%F %T') E6_r32_s42"
python3 scripts/train_qwen2vl.py --config "$CFG" --name E6_r32_s42 \
    --set train.batch_size="$BS" --set train.grad_accum="$ACC" \
    --set lora.rank=32 --set lora.alpha=64 \
    --set checkpoint.dir=checkpoints/vlm/E6_r32_s42 \
    >> logs/e6_r32.log 2>&1
echo "    exit=$?"

echo "--- $(date '+%F %T') E6_qlora_s42"
python3 scripts/train_qwen2vl.py --config "$CFG" --name E6_qlora_s42 \
    --set train.batch_size="$BS" --set train.grad_accum="$ACC" \
    --set model.load_in_4bit=true \
    --set checkpoint.dir=checkpoints/vlm/E6_qlora_s42 \
    >> logs/e6_qlora.log 2>&1
echo "    exit=$?"

echo "=== E6 ALL_DONE $(date '+%F %T') ==="
