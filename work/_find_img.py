"""搜索用户可能粘贴的截图文件。"""
from __future__ import annotations

import os
import time

ROOTS = [
    os.path.expandvars(r"%USERPROFILE%\.workbuddy"),
    os.path.expandvars(r"%TEMP%"),
    os.path.expandvars(r"%USERPROFILE%\Downloads"),
    os.path.expandvars(r"%USERPROFILE%\Pictures"),
    os.path.expandvars(r"%USERPROFILE%\Desktop"),
    r"E:\workbuddy",
]
KEY = "clipboard_screenshot"
hits = []
deadline = time.time() + 60

for root in ROOTS:
    if not os.path.isdir(root):
        continue
    for dirpath, dirnames, filenames in os.walk(root):
        if time.time() > deadline:
            break
        dirnames[:] = [d for d in dirnames if d not in {"node_modules", ".git", "__pycache__"}]
        for name in filenames:
            if KEY in name.lower():
                full = os.path.join(dirpath, name)
                try:
                    st = os.stat(full)
                except OSError:
                    continue
                hits.append((st.st_mtime, st.st_size, full))

hits.sort(reverse=True)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_find_img.txt")
with open(out, "w", encoding="utf-8") as fh:
    if not hits:
        fh.write("NO_HITS\n")
        fh.write("roots checked: " + ", ".join(ROOTS) + "\n")
    for mtime, size, full in hits:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(mtime))}\t{size}\t{full}\n")
print("ok", len(hits))
