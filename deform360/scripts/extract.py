"""Safely extract episode tar archives next to them (no paths outside the folder).

Usage: extract.py [--only pcd_clean] EPISODE_DIR...
"""
import sys
import tarfile
from pathlib import Path

args = sys.argv[1:]
names = ["pcd_clean", "splatfacto"]
if args[:1] == ["--only"]:
    names, args = [args[1]], args[2:]

for ep in map(Path, args):
    for name in names:
        t = ep / f"{name}.tar"
        if t.exists() and not (ep / name).exists():
            with tarfile.open(t) as tf:
                tf.extractall(ep, filter="data")
            print("extracted", t)
