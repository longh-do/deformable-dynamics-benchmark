"""Export sessions to compact .npz files (float32 points, gripper arrays, events) for cloud runs.
Usage: .venv/bin/python -I cache_export.py <out_dir> [obj,obj,...]   (bear sessions 0-9 + extra toys; skips existing files)"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import s2_extra as X  # noqa: E402


def dump(s, path):
    np.savez(path, points=s.points.astype(np.float32), tips=s.tips, rots=s.rots, openings=s.openings,
             bimanual=np.array(s.bimanual), fps=np.array(s.fps), events=np.array(json.dumps(s.events)), obj=np.array(s.obj), ep=np.array(s.ep))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for e in range(10):
        if not (out / f"163-bear_ep{e}.npz").exists():
            dump(C.load(e), out / f"163-bear_ep{e}.npz")
    objs = sys.argv[2].split(",") if len(sys.argv) > 2 else ["187-white-bear", "043-dog", "045-cat"]
    for obj in objs:
        for e in X.episodes(obj):
            if (out / f"{obj}_ep{e}.npz").exists():
                continue
            s = X.load_extra(obj, e)
            if s is not None:
                dump(s, out / f"{obj}_ep{e}.npz")
    print("exported", len(list(out.glob("*.npz"))), "sessions to", out)
