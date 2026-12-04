"""Download one Deform360 object's processed data, without the camera videos.

Usage: .venv/bin/python -I scripts/download.py 163-bear [episode_0 ...]
With no episodes listed, downloads all of them.
"""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "brownu/deform360_processed"
OUT = Path(__file__).resolve().parent.parent / "data"

obj = sys.argv[1]
episodes = sys.argv[2:] or ["*"]
patterns = [f"processed/{obj}/{ep}/*" for ep in episodes] + [f"processed/{obj}/{ep}/**" for ep in episodes]

path = snapshot_download(
    repo_id=REPO,
    repo_type="dataset",
    allow_patterns=patterns,
    ignore_patterns=["*cameras.tar"],
    local_dir=OUT,
    max_workers=8,
)
print("done:", path)
