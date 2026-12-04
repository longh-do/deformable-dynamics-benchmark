"""Benchmark metrics M1-M5, M7, M8 and M3r (PLAN.md section 4) and closed-gripper detection.

Inputs are metres; score() reports distances in cm and onset errors in ms. M5's closed-gripper frames
follow the 3D World Simulator's deform360/prepare.py (closed_frames); the baselines' own grasp rule
uses closed_per_arm.
pred and gt are (T, N, 3). M1, M4, M5 and M7 need pred to keep point correspondence with gt;
M2 (Chamfer) and M8 (coverage of the most-moved region) do not. Skill scores (routes/SCORING.md)
are in skill.py. Tests: tests/test_metrics.py.
"""
import os

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

import d360

PRE_NEAR = 15  # scoring window starts 15 frames (0.5 s) before the fingertips are near
END_FRAMES = 20  # M4 averages the last 20 frames
CLOSED_FRAC = 0.15  # M5: closed if opening <= closed level + 15% of the way to the open level
# M5 segments as in the 3D World Simulator's deform360/prepare.py (github.com/jwang771/3d-world-simulator):
# runs of every-arm-closed frames, trimmed by 3 frames at both ends, kept if at least 30 frames remain;
# an arm whose two opening levels are less than 1.5 cm apart has no closed frames
MIN_FRAMES, EDGE_FRAMES, MIN_GAP = 30, 3, 0.015
TOP_FRAC = 0.05  # M7 / M8: the session's most-moved 5% of points
# threads for nearest-neighbour queries; -1 = all cores. Set D360_WORKERS in containers that see more cores than they own
WORKERS = int(os.environ.get("D360_WORKERS", -1))


def point_error(pred, gt):
    """M1 per frame: mean over points of |pred_i - gt_i|, shape (T,)."""
    return np.linalg.norm(pred - gt, axis=-1).mean(-1)


def cloud(pred, gt, region=None):
    """Per frame, two (T,) arrays: M2 Chamfer, the symmetric mean nearest-neighbour distance (not
    squared) 0.5 * (mean_i min_j |p_i - g_j| + mean_j min_i |g_j - p_i|), and M8 coverage, the mean over
    the true points in `region` (bool (N,)) of the distance to the nearest predicted point (NaN if no
    region). pred[t] needs no correspondence with gt[t]; rows containing NaN are ignored (padding)."""
    cd, cover = np.empty(len(gt)), np.full(len(gt), np.nan)
    for t in range(len(gt)):
        p = pred[t][~np.isnan(pred[t]).any(-1)]
        d_pg = cKDTree(gt[t]).query(p, workers=WORKERS)[0]
        d_gp = cKDTree(p).query(gt[t], workers=WORKERS)[0]
        cd[t] = 0.5 * (d_pg.mean() + d_gp.mean())
        if region is not None:
            cover[t] = d_gp[region].mean()
    return cd, cover


def chamfer(pred, gt):
    """M2 per frame, shape (T,) (see cloud)."""
    return cloud(pred, gt)[0]


def onset(X, x0, thresh=d360.MOVE_M):
    """First frame where the 95th-percentile point displacement from x0 exceeds thresh, else None
    (same rule as the `moves` event)."""
    p95 = np.percentile(np.linalg.norm(X - x0, axis=-1), 95, axis=-1)
    return d360.first(p95 > thresh)


def top_region(gt, frac=TOP_FRAC):
    """M7 region, bool (N,): points whose largest true displacement from frame 0 over the session is at
    or above the (1 - frac) quantile. Ground truth only, used for scoring like the events. (Taking the
    maximum over the scoring window instead selects the same points in all 10 bear sessions.)"""
    peak = np.linalg.norm(gt - gt[0], axis=-1).max(0)
    return peak >= np.quantile(peak, 1 - frac)


def region_onset(X, x0, region, thresh=d360.MOVE_M):
    """M3r onset: first frame where the region's mean displacement from x0 exceeds thresh, else None."""
    return d360.first(np.linalg.norm(X[:, region] - x0[region], axis=-1).mean(-1) > thresh)


def opening_levels(o):
    """(closed level, open level) of one gripper: exact 1-D two-means of its openings."""
    x = np.sort(np.asarray(o, dtype=np.float64))
    n = len(x)
    s1, s2 = np.cumsum(x), np.cumsum(x**2)
    k = np.arange(1, n)  # left cluster is x[:k]
    sse = (s2[k - 1] - s1[k - 1] ** 2 / k) + ((s2[-1] - s2[k - 1]) - (s1[-1] - s1[k - 1]) ** 2 / (n - k))
    best = int(k[np.argmin(sse)])
    return x[:best].mean(), x[best:].mean()


def median_levels(x):
    """(closed level, open level) of one arm as in the 3D World Simulator's prepare.py: two-cluster medians,
    iterated from the 10th and 90th percentiles; None if a cluster has under 10 frames or the levels are
    less than MIN_GAP apart."""
    x = x[np.isfinite(x)]
    lo, hi = np.percentile(x, [10, 90])
    for _ in range(30):
        low, high = x[x <= (lo + hi) / 2], x[x > (lo + hi) / 2]
        if min(len(low), len(high)) < 10:
            return None
        new = np.array([np.median(low), np.median(high)])
        if np.abs(new - [lo, hi]).max() < 1e-5:
            break
        lo, hi = new
    return None if hi - lo < MIN_GAP else (float(lo), float(hi))


def closed_frames(openings, frac=CLOSED_FRAC):
    """M5 frames, bool (T,): every arm at or below its closed level + frac of the way to open (median levels),
    in runs trimmed by EDGE_FRAMES at both ends that keep at least MIN_FRAMES frames (prepare.py's segments)."""
    ok = np.isfinite(openings).all(1)
    for a in range(openings.shape[1]):
        levels = median_levels(openings[:, a])
        if levels is None:
            return np.zeros(len(openings), dtype=bool)
        x = openings[:, a]
        ok &= (x >= 0) & (x <= levels[0] + frac * (levels[1] - levels[0]))
    keep = binary_erosion(ok, structure=np.ones(2 * EDGE_FRAMES + 1), border_value=0)
    d = np.diff(np.r_[0, keep.astype(int), 0])
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):  # runs [s, e)
        if e - s < MIN_FRAMES:
            keep[s:e] = False
    return keep


def closed_per_arm(openings, frac=CLOSED_FRAC):
    """(T, A) bool: opening <= closed level + frac * (open level - closed level), levels fit per arm."""
    out = np.zeros(openings.shape, dtype=bool)
    for a in range(openings.shape[1]):
        c, o = opening_levels(openings[:, a])
        out[:, a] = openings[:, a] <= c + frac * (o - c)
    return out


def window(ev, T):
    """Scoring window start (window is [start, T)) and phases as half-open frame ranges."""
    w0 = max(0, ev["near"] - PRE_NEAR)
    return w0, dict(approach=(w0, ev["moves"]), held=(ev["moves"], ev["release"]), after_release=(ev["release"], T))


def score(pred, s, identity=True):
    """All metrics for one rollout `pred` against session `s` (a d360.Session).

    identity=True: pred is (T, N, 3) and pred[t, i] predicts tracked point i (every metric).
    identity=False: pred is (T, M, 3), a point set per frame without correspondence, NaN rows allowed
    (M2 and M8 only, overall and per phase)."""
    gt, ev, T = s.points, s.events, len(s.points)
    if identity and pred.shape != gt.shape:
        raise ValueError(f"prediction shape {pred.shape} != ground truth {gt.shape}")
    if pred.ndim != 3 or len(pred) != T or pred.shape[2] != 3:
        raise ValueError(f"prediction shape {pred.shape}: need ({T}, M, 3)")
    w0, phases = window(ev, T)
    top = top_region(gt)
    cd, cover = cloud(pred, gt, top)
    cm = lambda x: float(x) * 100
    out = dict(window=[w0, T], m2_chamfer_cm=cm(cd[w0:].mean()), m8_cover_cm=cm(cover[w0:].mean()))
    for name, (a, b) in phases.items():
        out[f"m2_{name}_cm"] = cm(cd[a:b].mean()) if b > a else None
    if not identity:
        return out
    e_pt = np.linalg.norm(pred - gt, axis=-1)  # (T, N)
    err = e_pt.mean(-1)
    closed = closed_frames(s.openings)
    closed[:w0] = False  # M5 uses closed frames inside the scoring window
    moved = onset(pred, gt[0])
    true_r, pred_r = region_onset(gt, gt[0], top), region_onset(pred, gt[0], top)
    out.update(m1_cm=cm(err[w0:].mean()), m1_max_cm=cm(err[w0:].max()))
    for name, (a, b) in phases.items():
        out[f"m1_{name}_cm"] = cm(err[a:b].mean()) if b > a else None
    out.update(
        m3_onset_ms=None if moved is None else (moved - ev["moves"]) * 1000.0 / s.fps,
        pred_moves=moved,
        m3r_onset_ms=None if pred_r is None or true_r is None else (pred_r - true_r) * 1000.0 / s.fps,
        pred_moves_region=pred_r,
        true_moves_region=true_r,
        m4_end_cm=cm(err[-END_FRAMES:].mean()),
        m5_closed_cm=cm(err[closed].mean()) if closed.any() else None,
        closed_frames=int(closed.sum()),
        m7_top_cm=cm(e_pt[w0:, top].mean()),
        m7_rest_cm=cm(e_pt[w0:, ~top].mean()),
        top_points=int(top.sum()),
        m1_per_frame_cm=[round(cm(v), 6) for v in err],
    )
    return out
