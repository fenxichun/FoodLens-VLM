import torch
p = "/root/.cache/torch/hub/checkpoints/vit_new.pth"
d = torch.load(p, map_location="cpu", weights_only=False)
print("KEYS", len(d))
print("HEAD", list(d)[:2])
