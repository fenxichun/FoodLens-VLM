# -*- coding: utf-8 -*-
"""用 huggingface_hub 并行拉取 SPICE-1.0（jar + lib 依赖）。"""
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

from huggingface_hub import snapshot_download  # noqa: E402

path = snapshot_download(
    repo_id="Gayanukaa/spice-1.0-jar",
    repo_type="dataset",
    local_dir="/root/foodlens/spice",
    max_workers=8,
    allow_patterns=["spice-1.0.jar", "lib/*", "get_stanford_models.sh"],
)
print("OK", path, flush=True)
