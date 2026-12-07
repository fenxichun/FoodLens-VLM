#!/usr/bin/env bash
# E6 评测：三个 LoRA adapter 在测试集（506 张）上生成 JSON 并做五级校验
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
export PYTHONUNBUFFERED=1
CFG=configs/vlm/qwen2vl_lora.yaml

run_eval () {
  name="$1"; shift
  echo "--- $(date '+%F %T') eval ${name}"
  python3 scripts/evaluate_qwen2vl.py --config "$CFG" \
      --adapter "checkpoints/vlm/${name}/adapter_epoch2" \
      --split test --name "eval_${name}" "$@" >> "logs/eval_${name}.log" 2>&1
  echo "    exit=$?"
}

echo "=== E6 EVAL START $(date '+%F %T') ==="
run_eval E6_r16_s42
run_eval E6_r32_s42
python3 scripts/evaluate_qwen2vl.py --config "$CFG" \
    --adapter checkpoints/vlm/E6_qlora_s42/adapter_epoch2 \
    --split test --name eval_E6_qlora_s42 \
    --set model.load_in_4bit=true >> logs/eval_E6_qlora_s42.log 2>&1
echo "    qlora exit=$?"
echo "=== E6 EVAL DONE $(date '+%F %T') ==="
