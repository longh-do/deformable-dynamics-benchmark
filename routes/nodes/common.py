"""Shared helpers for route 4: paths, session loading (worker 1's loaders, imported read-only) and the
identity metrics this route reports (M1, M7 = most-moved 5% / other 95%, M4), in cm.

M7 follows deform360/PLAN.md section 4: the region is the session's points whose maximum true
displacement from frame 0 over the whole session is at or above the 95th percentile; scores are
averaged over the scoring window [max(0, near - 15), T). It is not in deform360's metrics.py yet.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # Physic_Solver/
DEFORM = ROOT / "deform360"
sys.path.insert(0, str(DEFORM / "scripts"))
import d360  # noqa: E402
import metrics  # noqa: E402

OBJ = "163-bear"
MODES = {"onearm": [0, 1, 2, 3, 4], "twoarm": [5, 6, 7, 8, 9]}
TOP_FRAC = 0.05
OUT = HERE / "out"


def load_cached(obj, ep):
    """Session from a compact cache file (cache_export.py), or None if there is none."""
    import json
    import os
    cache = os.environ.get("NODES_CACHE")
    f = Path(cache) / f"{obj}_ep{ep}.npz" if cache else None
    if not f or not f.exists():
        return None
    z = np.load(f, allow_pickle=False)
    return d360.Session(obj, ep, z["points"].astype(np.float64), z["tips"], z["rots"], z["openings"], bool(z["bimanual"]),
                        int(z["fps"]), json.loads(str(z["events"])))


def load(ep):
    return load_cached(OBJ, ep) or d360.load_session(OBJ, ep)


def window_start(s):
    return metrics.window(s.events, len(s.points))[0]


def top_region(gt):
    """Bool (N,): most-moved 5% of points by maximum true displacement from frame 0 over the session."""
    peak = np.linalg.norm(gt - gt[0], axis=-1).max(0)
    return peak >= np.percentile(peak, 100 * (1 - TOP_FRAC))


def scores(pred, s, top=None):
    """Window-mean errors in cm of an identity prediction (T, N, 3) against session s."""
    gt = s.points
    w0 = window_start(s)
    top = top_region(gt) if top is None else top
    err = np.linalg.norm(pred - gt, axis=-1)  # (T, N)
    ew = err[w0:]
    cm = lambda x: float(x) * 100
    return dict(
        m1=cm(ew.mean()),
        m7_top=cm(ew[:, top].mean()),
        m7_rest=cm(ew[:, ~top].mean()),
        m4=cm(err[-metrics.END_FRAMES :].mean()),
        p95=cm(np.percentile(ew, 95)),
        m1_frames=[round(cm(v), 5) for v in err.mean(1)],
    )
