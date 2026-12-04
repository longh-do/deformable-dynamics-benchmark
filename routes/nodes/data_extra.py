"""Optional extra training data for the pre-training variant (stage 2.3): other Deform360 soft toys.

Downloads only what the node model trains on (tracked points `pcd_clean.tar`, gripper log `robot/`,
`metadata.json`), not camera videos or splats, into routes/nodes/data/<object>/episode_<k>/, and
unpacks `pcd_clean` there (tar members are checked to stay inside the episode folder). The bear
(163-bear) is never downloaded here; it stays worker 1's read-only copy.

Usage: .venv/bin/python -I data_extra.py 187-white-bear 043-dog ...   (or --toys for the default list)
"""
import sys
import tarfile
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "brownu/deform360_processed"
OUT = Path(__file__).resolve().parent / "data"
TOYS = ["187-white-bear", "189-bear-big", "043-dog", "045-cat", "168-cat-big", "164-sheep", "125-rabbit", "171-penguin",
        "092-squirrel", "090-sloth", "146-frog", "131-animal-toy", "186-monster", "044-doll", "100-puppet", "096-octopus",
        "088-snake", "170-spider", "126-jellyfish", "120-bread-plush", "121-croissant-plush"]


def fetch(obj):
    assert obj != "163-bear", "the bear is worker 1's data"
    pats = [f"processed/{obj}/*/pcd_clean.tar", f"processed/{obj}/*/robot/*", f"processed/{obj}/*/metadata.json",
            f"processed/{obj}/*/split.json"]
    snapshot_download(repo_id=REPO, repo_type="dataset", allow_patterns=pats, local_dir=OUT / "hf", max_workers=8)
    for ep in sorted((OUT / "hf" / "processed" / obj).glob("episode_*")):
        t = ep / "pcd_clean.tar"
        if t.exists() and not (ep / "pcd_clean").exists():
            with tarfile.open(t) as tf:
                tf.extractall(ep, filter="data")  # refuses absolute paths and paths outside ep
            t.unlink()  # keep only the unpacked frames
        print("ready", ep, flush=True)


if __name__ == "__main__":
    objs = TOYS if sys.argv[1:] == ["--toys"] else sys.argv[1:]
    for o in objs:
        fetch(o)
