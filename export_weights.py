"""Shrinks the Kaggle checkpoint (last.pth, ~145 MB with optimizer state) to the model weights in
half precision (~24 MB), small enough to upload to GitHub.

    python export_weights.py path/to/last.pth
"""
import os
import sys
import torch

src = sys.argv[1] if len(sys.argv) > 1 else "last.pth"
dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "egvmnet_fp16.pth")
ck = torch.load(src, map_location="cpu", weights_only=False)
sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
sd = {k: v.half() if torch.is_floating_point(v) else v for k, v in sd.items()}
os.makedirs(os.path.dirname(dst), exist_ok=True)
torch.save({"model": sd, "epoch": ck.get("epoch") if isinstance(ck, dict) else None}, dst)
print(f"saved {dst} ({os.path.getsize(dst) / 2**20:.1f} MB, {sum(v.numel() for v in sd.values()) / 1e6:.2f} M values)")
