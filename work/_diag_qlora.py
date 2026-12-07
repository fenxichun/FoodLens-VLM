# -*- coding: utf-8 -*-
"""诊断：4-bit QLoRA adapter 是否在看图（3 张不同图的输出是否相同）。"""
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from peft import PeftModel  # noqa: E402

import sys  # noqa: E402

sys.path.insert(0, "/root/foodlens/FoodLens")
from models.vlm.qwen_loader import load_model, load_processor  # noqa: E402

P = "/root/.cache/huggingface/Qwen2-VL-2B-Instruct"
import glob  # noqa: E402

imgs = sorted(glob.glob("/root/foodlens/FoodLens/data/raw/nutrition5k/images/images/test/*.png"))[:3]
proc = load_processor(P, min_pixels=200704, max_pixels=200704)
prompt = (
    "You are a nutrition assistant. Given one food image, output a single JSON object following "
    "the schema. Use only ingredient names from the closed set. Only output JSON, no explanation.\n\n"
    'Output JSON schema:\n{"items": [{"name": "...", "weight_g": 0}], "total_weight_g": 0, '
    '"total_calories_kcal": 0, "protein_g": 0, "fat_g": 0, "carbohydrate_g": 0}\n\n'
    "Examples:\nExample 1 output: {\"items\": [{\"name\": \"chicken breast\", \"weight_g\": 150.0}]}\n"
)

for mode in ("4bit", "bf16"):
    model = load_model(P, dtype="bf16", load_in_4bit=(mode == "4bit"),
                       attn_implementation="sdpa", gradient_checkpointing=False)
    model = PeftModel.from_pretrained(model, "/root/foodlens/FoodLens/checkpoints/vlm/E6_qlora_s42/adapter_epoch2")
    model.eval()
    print("=== mode", mode)
    for path in imgs:
        image = Image.open(path).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=[image], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        print(os.path.basename(path), "->", proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0][:160].replace("\n", " "))
    del model
    torch.cuda.empty_cache()
