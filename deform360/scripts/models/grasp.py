"""Grasp detection shared by the kinematic baselines (rigid-follow, grasp-falloff).

Uses only what a model may see: the gripper trajectory and the frame-0 points.
"""
import numpy as np
from scipy.spatial import cKDTree

import d360
import metrics

GRASP_FRAC = 0.5  # closed = opening nearer the closed level than the open level (two-cluster midpoint)
# release thresholds a model may fit (task 1b.2); None = a grasp ends only when the gripper opens past the
# midpoint. Most conservative first, so that ties keep the plain rule.
RELEASE_FRACS = (None, 0.8, 0.7, 0.6, 0.5, 0.4)


def runs(mask):
    """(start, end) of each run of True values, inclusive."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def grasps(grip, P0, reach=d360.CONTACT_M, release=None):
    """Grasps as (arm, start, end) frames, inclusive, sorted by start.

    A grasp starts at the first frame of a closed run where that arm's fingertip is within `reach`
    of the frame-0 surface, and lasts until the gripper opens (end of the run). With `release` = f it
    also ends at a partial opening: when the arm's opening rises more than f x (open level - closed
    level) above its lowest value since the grasp started, the frame before is the last one held.
    (In two-arm sessions 5 and 7 an arm squeezes below its usual closed level, opens about 0.65 of the
    way, moves away and closes again on nothing, so the plain rule holds on for 0.5-1 s too long.)
    """
    closed = metrics.closed_per_arm(grip.openings, GRASP_FRAC)
    T, A = closed.shape
    d0 = cKDTree(P0).query(grip.tips.reshape(-1, 3))[0].reshape(T, A)
    out = []
    for a in range(A):
        c, o = metrics.opening_levels(grip.openings[:, a])
        for s, e in runs(closed[:, a]):
            hit = np.where(d0[s : e + 1, a] < reach)[0]
            if not len(hit):
                continue
            s = int(s + hit[0])
            if release is not None:
                x = grip.openings[s : e + 1, a]
                r = d360.first(x - np.minimum.accumulate(x) > release * (o - c))
                e = e if r is None else s + r - 1
            out.append((a, s, int(e)))
    return sorted(out, key=lambda g: g[1])


def tip_shift(grip, a, s, e):
    """(T, 3) displacement of arm a's fingertip since frame s: 0 before s, frozen at its frame-e value after e."""
    idx = np.clip(np.arange(len(grip.tips)), s, e)
    return grip.tips[idx, a] - grip.tips[s, a]
