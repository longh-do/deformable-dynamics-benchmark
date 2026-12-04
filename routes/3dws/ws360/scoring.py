"""Scores of a point cloud without identity against the tracked points of the same frame.

M2 is the shared Chamfer (`metrics.chamfer`: symmetric mean nearest-neighbour distance, not squared). M8 is the mean
distance from each of the true most-moved 5 % of tracked points to the nearest predicted point; the 5 % are chosen as
the judge does (`routes/judge/score.py::grasp_region`). Distances are the same in the grid frame and in the recording
frame (the frame change is a rotation).
"""
import json

import numpy as np
from scipy.spatial import cKDTree

from . import paths
from .points import _atomic_save, load_tracked

import metrics  # shared: deform360/scripts (on the path through ws360.paths)

d360 = paths.d360
TOP_FRAC = 0.05


def most_moved(gt, w0):
    """Bool (N,): the TOP_FRAC of tracked points with the largest peak true displacement inside the scoring window."""
    peak = np.linalg.norm(gt[w0:] - gt[0], axis=-1).max(0)
    return peak >= np.quantile(peak, 1 - TOP_FRAC)


def distances(pred, gt, top):
    """(M2, M8, mean predicted -> true, mean true -> predicted) of one frame, in the unit of the inputs."""
    to_true = cKDTree(gt).query(pred, workers=-1)[0]
    to_pred = cKDTree(pred).query(gt, workers=-1)[0]
    return 0.5 * (to_true.mean() + to_pred.mean()), to_pred[top].mean(), to_true.mean(), to_pred.mean()


def load_events(obj, ep):
    """The session's events (near, moves, peak, release), its frame rate, length and scoring-window start, cached.
    The shared loader reads every frame file for this, which is slow on the Modal volume."""
    path = paths.CACHE / "events" / f"{obj}_ep{ep}_v1.json"
    if not path.exists():
        s = d360.load_session(obj, ep)
        ev = dict(s.events, fps=s.fps, frames=len(s.points), bimanual=s.bimanual, window_start=metrics.window(s.events, len(s.points))[0])
        _atomic_save(path, lambda f: f.write(json.dumps(ev).encode()))
    return json.loads(path.read_text())


def session_truth(obj, ep):
    """(tracked points (T, N, 3) float64 in the grid frame, scoring-window start, most-moved mask) of a session."""
    p = load_tracked(obj, ep).astype(np.float64)
    w0 = load_events(obj, ep)["window_start"]
    return p, w0, most_moved(p, w0)
