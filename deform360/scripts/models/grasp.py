"""Grasp and release detection shared by the kinematic baselines (rigid-follow, grasp-falloff, pivot + falloff).

At rollout it uses only what a model may see: the gripper trajectory and the frame-0 points. The release
threshold is fit on the training sessions (fit_release), against the moment the fingertip leaves its hold.
"""
import numpy as np
from scipy.spatial import cKDTree

import d360
import metrics

GRASP_FRAC = 0.5  # closed = opening nearer the closed level than the open level (two-cluster midpoint)
# release thresholds tried by fit_release (task 1b.2); None = a grasp ends only when the gripper opens past the
# midpoint. Most conservative first, so that ties keep the plain rule.
RELEASE_FRACS = (None, 0.8, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4)
LEAVE_M, HOLD_MARGIN_M = 0.03, 0.005  # fingertip has left: > 3 cm from the surface; left its hold: > 5 mm beyond its usual distance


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


def departures(s):
    """Ground truth for fitting (training sessions only): for each arm's longest grasp, the frame its fingertip
    starts leaving the hold, i.e. the first frame after the last one, before the fingertip is LEAVE_M from the
    true surface, within HOLD_MARGIN_M of its median distance to the surface during the grasp.
    Returns [(arm, grasp start, departure frame)]."""
    start, grip = d360.model_inputs(s)
    plain = grasps(grip, start.points)
    dist = np.array([cKDTree(s.points[t]).query(grip.tips[t])[0] for t in range(len(s.points))])  # (T, A)
    out = []
    for a in range(grip.tips.shape[1]):
        mine = [g for g in plain if g[0] == a]
        if not mine:
            continue
        _, st, _ = max(mine, key=lambda g: g[2] - g[1])
        leave = d360.first(dist[st:, a] > LEAVE_M)
        if leave is None or leave == 0:
            continue
        held = dist[st : st + leave, a]
        out.append((a, st, st + int(np.flatnonzero(held <= np.median(held) + HOLD_MARGIN_M)[-1]) + 1))
    return out


def fit_release(train):
    """Release threshold from RELEASE_FRACS with the smallest mean |detected release - departure| (frames) over
    the training sessions' arms; ties keep the more conservative threshold. Returns (threshold, loss by threshold).
    Fit to the timing, not to a model's error: fit to the error, the threshold drops to 0.4-0.5 and lets go
    0.3-5.9 s early, because ending the drag early shrinks motion the models over-predict."""
    errs = {f: [] for f in RELEASE_FRACS}
    for s in train:
        start, grip = d360.model_inputs(s)
        for a, st, dep in departures(s):
            for f in RELEASE_FRACS:
                end = next(e for b, s0, e in grasps(grip, start.points, release=f) if b == a and s0 == st)
                errs[f].append(abs(end + 1 - dep))
    loss = {f: float(np.mean(v)) if v else 0.0 for f, v in errs.items()}
    return min(loss, key=loss.get), loss
