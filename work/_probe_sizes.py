import os, json

root = r"D:\2026-2\神经网络与深度学习"

def dir_size(p):
    total = 0
    n = 0
    for dp, dn, fn in os.walk(p):
        for f in fn:
            fp = os.path.join(dp, f)
            try:
                total += os.path.getsize(fp)
                n += 1
            except OSError:
                pass
    return total, n

out = {}
for name in ["images", "annotations", "FoodLens", "homework", "image_caption_\u4ee3\u7801", "work"]:
    p = os.path.join(root, name)
    if os.path.isdir(p):
        s, n = dir_size(p)
        out[name] = {"MB": round(s / 1024 / 1024, 1), "files": n}

# FoodLens 明细
fl = os.path.join(root, "FoodLens")
out["FoodLens_has_git"] = os.path.isdir(os.path.join(fl, ".git"))
for sub in ["data", "configs", "scripts", "tests", "models", "src", "checkpoints", "results", "logs"]:
    p = os.path.join(fl, sub)
    if os.path.isdir(p):
        s, n = dir_size(p)
        out["FoodLens/" + sub] = {"MB": round(s / 1024 / 1024, 2), "files": n}

# images 子目录
img = os.path.join(root, "images")
if os.path.isdir(img):
    for d in sorted(os.listdir(img))[:6]:
        p = os.path.join(img, d)
        if os.path.isdir(p):
            s, n = dir_size(p)
            out["images/" + d] = {"MB": round(s / 1024 / 1024, 1), "files": n}

# 顶层文件
out["top_files"] = [f for f in sorted(os.listdir(root)) if os.path.isfile(os.path.join(root, f))]

with open(os.path.join(root, "work", "_probe_sizes.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("ok")
