# -*- coding: utf-8 -*-
"""离线加载自检：processor + model（bf16）+ 一次前向 loss，确认可离线跑通。"""
import os
import torch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from transformers import AutoProcessor, AutoModelForVision2Seq  # noqa: E402

P = "/root/.cache/huggingface/Qwen2-VL-2B-Instruct"
proc = AutoProcessor.from_pretrained(P, min_pixels=200704, max_pixels=200704)
print("processor:", type(proc).__name__)
model = AutoModelForVision2Seq.from_pretrained(
    P, torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True
).to("cuda")
model.eval()
print("model:", type(model).__name__)
print("params: %.2f B" % (sum(p.numel() for p in model.parameters()) / 1e9))
print("dtype:", next(model.parameters()).dtype)
print("vram after load: %.2f GB" % (torch.cuda.memory_allocated() / 1024**3))

from PIL import Image  # noqa: E402

img = Image.open("/root/foodlens/FoodLens/data/raw/nutrition5k/images/images/val/dish_1564167343.png").convert("RGB")
msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe the dish."}]}]
text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
inputs = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
print("input_ids:", inputs["input_ids"].shape, "image tokens:", inputs.get("image_grid_thw"))
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
print("generated:", proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
print("vram peak: %.2f GB" % (torch.cuda.max_memory_allocated() / 1024**3))
