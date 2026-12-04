"""Skill scores of the scoring rubric (../routes/SCORING.md section 2) and the statistics of section 5.

Every skill is the share of the no-motion prediction's error that a model removes:
    skill = 1 - (model's error) / (error of a bear frozen at frame 0)
100% is perfect, 0% no better than a frozen bear, negative worse than not moving. Errors are summed
over points and frames first, then divided (a ratio of sums), over the scoring window
W = [w0, T) of metrics.window. One value per test session; sessions are averaged afterwards.

  identity_skills  need pred[t, i] to predict tracked point i: position, motion (1 s steps), peak
                   frame, end state, grasped region, held / after-release phases, hit rates, ...
  cloud_skills     need no identity (Chamfer-based); pred may hold NaN rows
  score            both (cloud only when identity=False), plus the C1 start-state and C3 drift numbers

The old cm metrics are in metrics.py. Tests: tests/test_skill.py; real-data sanity battery and
cross-check against the planning thread's prototype: scripts/check_scorer.py.
"""
import itertools

import numpy as np
from scipy.spatial import cKDTree

import metrics

STEP_S = 1.0  # motion skill compares motion over 1 s steps
MOVING_M = 0.005  # a point-frame is "moving" when its true displacement from frame 0 exceeds 5 mm
PLOT_MIN_M = 0.001  # per-frame skill is only defined where the mean true displacement exceeds 1 mm


def skill(err, ref):
    return float(1.0 - err / ref)


def identity_skills(pred, s):
    """Scores that need pred[t, i] to be the prediction for tracked point i. pred (T, N, 3), metres."""
    gt, T = s.points, len(s.points)
    if pred.shape != gt.shape:
        raise ValueError(f"prediction shape {pred.shape} != ground truth {gt.shape}")
    w0, phases = metrics.window(s.events, T)
    err = np.linalg.norm(pred - gt, axis=-1)[w0:]  # (T - w0, N)
    disp = np.linalg.norm(gt - gt[0], axis=-1)[w0:]  # error of the no-motion prediction
    pdisp = np.linalg.norm(pred - pred[0], axis=-1)[w0:]
    k = int(round(STEP_S * s.fps))
    dp, dg = pred[w0 + k :] - pred[w0 : T - k], gt[w0 + k :] - gt[w0 : T - k]
    f_err, f_disp = err.sum(1), disp.sum(1)
    peak = int(np.argmax(f_disp))
    top, mov = metrics.top_region(gt), disp > MOVING_M
    out = dict(
        pos_skill=skill(err.sum(), disp.sum()),
        motion_skill=skill(np.linalg.norm(dp - dg, axis=-1).sum(), np.linalg.norm(dg, axis=-1).sum()),
        peak_skill=skill(f_err[peak], f_disp[peak]),
        peak_frame=w0 + peak,
        end_skill=skill(f_err[-metrics.END_FRAMES :].sum(), f_disp[-metrics.END_FRAMES :].sum()),
        grasp_skill=skill(err[:, top].sum(), disp[:, top].sum()),
    )
    for name in ("held", "after_release"):
        a, b = (x - w0 for x in phases[name])
        out[f"{name}_skill"] = skill(f_err[a:b].sum(), f_disp[a:b].sum()) if b > a else None
    n = gt.shape[1]
    out.update(
        hit50=float((err[mov] < 0.5 * disp[mov]).mean()),
        hit25=float((err[mov] < 0.25 * disp[mov]).mean()),
        still_err_mm=float(err[~mov].mean() * 1000),
        motion_amount=float(pdisp[mov].sum() / disp[mov].sum()),
        moving_share=float(mov.mean()),
        pos_skill_per_frame=[None] * w0 + [round(skill(a, b), 4) if b > PLOT_MIN_M * n else None for a, b in zip(f_err, f_disp)],
    )
    return out


def _cd(tree_a, a, tree_b, b):
    """Symmetric mean nearest-neighbour distance (metrics.cloud's M2) between point sets a and b."""
    return 0.5 * (tree_b.query(a, workers=metrics.WORKERS)[0].mean() + tree_a.query(b, workers=metrics.WORKERS)[0].mean())


def cloud_skills(pred, s):
    """Scores that need no point identity. pred (T, M, 3); rows containing NaN are ignored.

    chamfer_skill       1 - sum_t CD(pred(t), g(t)) / sum_t CD(g(0), g(t))
    cloud_motion_skill  1 - sum_t CD(pred(t+k), g(t+k)) / sum_t CD(pred(t), g(t+k)), t in [w0, T-k), k = 1 s:
                        a prediction frozen in any pose scores exactly 0
    grasp_cover_skill   as chamfer_skill, one direction only: true grasped-region points -> nearest predicted
    """
    gt, T = s.points, len(s.points)
    if pred.ndim != 3 or len(pred) != T or pred.shape[2] != 3:
        raise ValueError(f"prediction shape {pred.shape}: need ({T}, M, 3)")
    w0 = metrics.window(s.events, T)[0]
    k = int(round(STEP_S * s.fps))
    top, g0 = metrics.top_region(gt), gt[0]
    tree0 = cKDTree(g0)
    frames = range(w0, T)
    p = {t: pred[t][~np.isnan(pred[t]).any(-1)] for t in frames}
    tp = {t: cKDTree(p[t]) for t in frames}
    tg = {t: cKDTree(gt[t]) for t in frames}
    cd = {}
    cd0 = cov = cov0 = 0.0
    for t in frames:
        to_pred = tp[t].query(gt[t], workers=metrics.WORKERS)[0]  # each true point -> nearest predicted point
        to_g0 = tree0.query(gt[t], workers=metrics.WORKERS)[0]
        cd[t] = 0.5 * (tg[t].query(p[t], workers=metrics.WORKERS)[0].mean() + to_pred.mean())
        cd0 += 0.5 * (tg[t].query(g0, workers=metrics.WORKERS)[0].mean() + to_g0.mean())
        cov += to_pred[top].mean()
        cov0 += to_g0[top].mean()
    mot = sum(cd[t + k] for t in range(w0, T - k))  # = CD(pred(t + k), g(t + k)), already computed
    mot0 = sum(_cd(tp[t], p[t], tg[t + k], gt[t + k]) for t in range(w0, T - k))  # the prediction frozen at its frame t
    return dict(chamfer_skill=skill(sum(cd.values()), cd0), cloud_motion_skill=skill(mot, mot0), grasp_cover_skill=skill(cov, cov0))


def start_and_drift(pred, s, identity=True):
    """C1 start state and C3 drift numbers (SCORING.md section 4).

    C1: identity -> largest |pred(0) - P(0)| in metres (must be 0); no identity -> Chamfer at frame 0.
    C3 (read on a `.idle` rollout, gripper held still): displacement of each predicted point from the
    prediction's frame 0 at the last frame, mean and 95th percentile in mm. Without identity, each
    last-frame point's distance to the nearest frame-0 predicted point."""
    g0 = s.points[0]
    first, last = (x[~np.isnan(x).any(-1)] for x in (pred[0], pred[-1]))
    if identity:
        out = dict(frame0_max_dev_m=float(np.abs(pred[0] - g0).max()))
        d = np.linalg.norm(pred[-1] - pred[0], axis=-1)
    else:
        out = dict(frame0_chamfer_m=float(_cd(cKDTree(first), first, cKDTree(g0), g0)))
        d = cKDTree(first).query(last, workers=metrics.WORKERS)[0]
    out.update(last_disp_mean_mm=float(d.mean() * 1000), last_disp_p95_mm=float(np.percentile(d, 95) * 1000))
    return out


def score(pred, s, identity=True):
    """All rubric scores of one rollout against session `s` (a d360.Session)."""
    out = dict(identity_skills(pred, s)) if identity else {}
    out.update(cloud_skills(pred, s))
    out.update(start_and_drift(pred, s, identity))
    return out


def signflip_p(d):
    """Exact two-sided sign-flip (paired permutation) p-value for mean(d) != 0."""
    d = np.asarray(d, dtype=float)
    signs = np.array(list(itertools.product([1, -1], repeat=len(d))))
    return float((np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def boot_ci(v, n=20000, seed=0):
    """Approximate 95% bootstrap interval of the mean over sessions."""
    v = np.asarray(v, dtype=float)
    m = np.random.default_rng(seed).choice(v, (n, len(v))).mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))
