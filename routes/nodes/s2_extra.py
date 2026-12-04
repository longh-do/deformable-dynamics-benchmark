"""Load other Deform360 objects downloaded by data_extra.py into worker 1's Session format.

Same conventions as d360.load_session (frame alignment SHIFT, fingertip offset TIP, events), which
worker 1 fitted on the bear's rig; the robot setup is shared across Deform360 objects, so they are
reused unchanged. Sessions whose gripper log is too short for the tracked frames are skipped.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

ROOT = HERE / "data" / "hf" / "processed"


def episodes(obj):
    import os
    cache = os.environ.get("NODES_CACHE")
    if cache:
        return sorted(int(p.stem.split("_ep")[1]) for p in Path(cache).glob(f"{obj}_ep*.npz"))
    return sorted(int(p.name.split("_")[1]) for p in (ROOT / obj).glob("episode_*") if (p / "pcd_clean").exists())


def load_extra(obj, ep):
    cached = C.load_cached(obj, ep)
    if cached is not None:
        return cached
    d360 = C.d360
    ep_dir = ROOT / obj / f"episode_{ep}"
    meta = json.loads((ep_dir / "metadata.json").read_text())
    frames = []
    for f in sorted((ep_dir / "pcd_clean").glob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            frames.append(z["pts"])
    P = np.stack(frames).astype(np.float64)
    r = d360.load_robot(ep_dir)
    T, O = np.asarray(r["T_worlds"], dtype=np.float64), np.asarray(r["openings"], dtype=np.float64)
    if not r["bimanual"]:
        T, O = T[:, None], O[:, None]
    n = len(P)
    T, O = T[d360.SHIFT: d360.SHIFT + n], O[d360.SHIFT: d360.SHIFT + n]
    if len(T) != n:
        return None
    rots = T[..., :3, :3]
    tips = np.einsum("tgij,j->tgi", rots, d360.TIP) + T[..., :3, 3]
    return d360.Session(obj, ep, P, tips, rots, O, bool(r["bimanual"]), int(meta["fps"]), d360.events(P, tips))
