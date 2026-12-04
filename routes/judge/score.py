"""Judge's scorer for the bear benchmark: skill relative to a bear that never moves.

Definitions are fixed in ../README.md ("Scores"). Every skill is
    1 - (model's error) / (error of the no-motion prediction),
so 100% is perfect, 0% is no better than a frozen bear, and negative is worse than not moving.

  position skill   error = distance between predicted and true point, summed over points and frames
                   of the scoring window; the no-motion error is the true displacement from frame 0.
  motion skill     the same on motion over 1 s steps, x(t + 1 s) - x(t). A prediction frozen in ANY
                   pose scores exactly 0% here, even when it sits in a good average pose.

Usage (from Physic_Solver/, with .venv/bin/python -I):
  routes/judge/score.py --baselines              score static, rigid-follow, grasp-falloff, oracle rigid
  routes/judge/score.py routes/<r>/pred/<v>/*.npz   score prediction files (format in ../README.md)
  routes/judge/score.py --board                  rebuild SCOREBOARD.md from scores/*.json
Checks of the scorer itself: battery.py.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROUTES = HERE.parent
DEFORM = ROUTES.parent / "deform360"
sys.path.insert(0, str(DEFORM / "scripts"))
import d360  # noqa: E402
import metrics  # noqa: E402
from models import MODELS  # noqa: E402

OBJ = "163-bear"
MODES = {"onearm": [0, 1, 2, 3, 4], "twoarm": [5, 6, 7, 8, 9]}
STEP_S = 1.0  # motion skill compares motion over 1 s steps
MOVING_M = 0.005  # a point-frame is "moving" when its true displacement from frame 0 exceeds 5 mm
END_FRAMES = 20  # end state = last 20 frames
TOP_FRAC = 0.05  # grasped region = the 5% of points with the largest peak true displacement
SCORES = HERE / "scores"


def skill(err, ref):
    return float(1.0 - err / ref)


def window_start(s):
    return metrics.window(s.events, len(s.points))[0]


def grasp_region(gt, w0):
    """Bool mask (N,): the TOP_FRAC of tracked points with the largest peak true displacement."""
    peak = np.linalg.norm(gt[w0:] - gt[0], axis=-1).max(0)
    return peak >= np.quantile(peak, 1 - TOP_FRAC)


def identity_scores(pred, gt, w0, fps):
    """Scores that need pred[t, i] to be the prediction for tracked point i. Shapes (T, N, 3), metres."""
    err = np.linalg.norm(pred - gt, axis=-1)[w0:]
    disp = np.linalg.norm(gt - gt[0], axis=-1)[w0:]  # error of the no-motion prediction
    pdisp = np.linalg.norm(pred - pred[0], axis=-1)[w0:]
    k = int(round(STEP_S * fps))
    dp, dg = pred[w0 + k :] - pred[w0:-k], gt[w0 + k :] - gt[w0:-k]
    f_err, f_disp = err.sum(1), disp.sum(1)
    peak = int(np.argmax(f_disp))
    top, mov = grasp_region(gt, w0), disp > MOVING_M
    return dict(
        pos_skill=skill(err.sum(), disp.sum()),
        motion_skill=skill(np.linalg.norm(dp - dg, axis=-1).sum(), np.linalg.norm(dg, axis=-1).sum()),
        peak_skill=skill(f_err[peak], f_disp[peak]),
        end_skill=skill(f_err[-END_FRAMES:].sum(), f_disp[-END_FRAMES:].sum()),
        grasp_skill=skill(err[:, top].sum(), disp[:, top].sum()),
        hit50=float((err[mov] < 0.5 * disp[mov]).mean()),
        hit25=float((err[mov] < 0.25 * disp[mov]).mean()),
        still_err_cm=float(err[~mov].mean() * 100),
        motion_amount=float(pdisp[mov].sum() / disp[mov].sum()),
        m1_cm=float(err.mean() * 100),
        true_motion_cm=float(disp.mean() * 100),
        true_peak_motion_cm=float(disp[peak].mean() * 100),
        pos_skill_per_frame=[round(skill(a, b), 4) if b > 0 else None for a, b in zip(f_err, f_disp)],
    )


def cloud_scores(pred, gt, w0):
    """Scores that need no point identity. pred (T, M, 3) may hold NaN rows (varying point count)."""
    top, g0 = grasp_region(gt, w0), gt[0]
    tree0 = cKDTree(g0)
    cd = cd0 = cov = cov0 = 0.0
    for t in range(w0, len(gt)):
        p = pred[t]
        p = p[~np.isnan(p).any(1)]
        tg = cKDTree(gt[t])
        to_pred = cKDTree(p).query(gt[t], workers=-1)[0]  # true point -> nearest predicted point
        to_g0 = tree0.query(gt[t], workers=-1)[0]
        cd += 0.5 * (tg.query(p, workers=-1)[0].mean() + to_pred.mean())
        cd0 += 0.5 * (tg.query(g0, workers=-1)[0].mean() + to_g0.mean())
        cov += to_pred[top].mean()
        cov0 += to_g0[top].mean()
    return dict(
        chamfer_skill=skill(cd, cd0),
        grasp_cover_skill=skill(cov, cov0),
        m2_chamfer_cm=float(cd / (len(gt) - w0) * 100),
    )


def score(pred, s, identity=True):
    """All scores of one rollout against session `s` (a d360.Session)."""
    w0 = window_start(s)
    out = dict(window=[w0, len(s.points)])
    if identity:
        if pred.shape != s.points.shape:
            raise ValueError(f"prediction shape {pred.shape} != ground truth {s.points.shape}")
        out.update(identity_scores(pred, s.points, w0, s.fps))
        out["frame0_max_dev_m"] = float(np.abs(pred[0] - s.points[0]).max())
    out.update(cloud_scores(pred, s.points, w0))
    return out


def swapped_gripper(s, other):
    """Wrong-action control: the gripper trajectory of session `other`, cut or padded (hold the last
    pose) to the length of session `s`. Workers roll out session s's start state under this."""
    _, g = d360.model_inputs(other)
    idx = np.minimum(np.arange(len(s.points)), len(g.tips) - 1)
    return d360.GripperTrajectory(tips=g.tips[idx], rots=g.rots[idx], openings=g.openings[idx], fps=g.fps)


def swap_partner(mode, k):
    """Session whose gripper trajectory is used for the wrong-action control of test session k."""
    eps = MODES[mode]
    return eps[(eps.index(k) + 1) % len(eps)]


def save(route, variant, mode, k, res):
    SCORES.mkdir(exist_ok=True)
    res = dict(route=route, variant=variant, mode=mode, test_session=k, **res)
    (SCORES / f"{route}__{variant}__{mode}_test{k}.json").write_text(json.dumps(res, indent=1))
    return res


def run_baselines():
    for mode, eps in MODES.items():
        sessions = {e: d360.load_session(OBJ, e) for e in eps}
        for k, name in itertools.product(eps, MODELS):
            saved = json.loads((DEFORM / "results" / name / f"{mode}_test{k}.json").read_text())
            model = MODELS[name](**saved["params"])
            s = sessions[k]
            start, grip = d360.model_inputs(s)
            pred = model.rollout(start, grip, s.points) if model.oracle else model.rollout(start, grip)
            r = save("baseline", name, mode, k, dict(oracle=model.oracle, **score(pred, s)))
            line = f"{name} {mode} test {k}: position {r['pos_skill']:+.0%}, motion {r['motion_skill']:+.0%}"
            if not model.oracle:  # wrong-action control
                o = sessions[swap_partner(mode, k)]
                r2 = save("baseline", name + ".swap", mode, k, dict(oracle=False, **score(model.rollout(start, swapped_gripper(s, o)), s)))
                line += f"; wrong gripper: position {r2['pos_skill']:+.0%}"
            print(line, flush=True)


def run_files(paths):
    cache = {}
    for p in map(Path, paths):
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        mode, k = meta["mode"], int(meta["test_session"])
        if k not in cache:
            cache[k] = d360.load_session(OBJ, k)
        r = score(z["points"].astype(np.float64), cache[k], identity=bool(z["identity"]))
        r = save(meta["route"], p.parent.name, mode, k, dict(oracle=False, meta=meta, **r))
        print(f"{p}: " + ", ".join(f"{c} {r[c]:+.0%}" for c in ("pos_skill", "motion_skill", "chamfer_skill") if c in r))


def signflip_p(d):
    """Exact two-sided sign-flip (paired permutation) p-value for mean(d) != 0."""
    d = np.asarray(d, dtype=float)
    obs = abs(d.mean())
    signs = np.array(list(itertools.product([1, -1], repeat=len(d))))
    return float((np.abs((signs * d).mean(1)) >= obs - 1e-12).mean())


def boot_ci(v, n=20000, seed=0):
    """95% bootstrap interval of the mean over sessions."""
    v = np.asarray(v, dtype=float)
    m = np.random.default_rng(seed).choice(v, (n, len(v))).mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


COLS = [("position", "pos_skill"), ("motion", "motion_skill"), ("peak frame", "peak_skill"), ("end state", "end_skill"),
        ("grasped region", "grasp_skill"), ("hit ≤50%", "hit50"), ("Chamfer skill", "chamfer_skill")]


def board():
    rows = [json.loads(p.read_text()) for p in sorted(SCORES.glob("*.json"))]
    groups = {}
    order = ["static", "rigid_follow", "grasp_falloff", "oracle_rigid"]  # baselines first, weakest to ceiling
    rows.sort(key=lambda r: (r["route"] != "baseline", order.index(r["variant"]) if r["variant"] in order else 99))
    for r in rows:
        groups.setdefault((r["route"], r["variant"]), {})[r["test_session"]] = r
    ref = groups.get(("baseline", "grasp_falloff"), {})
    pct = lambda x: "—" if x is None else f"{x:+.0%}"
    mean = lambda g, c, eps: (np.mean([g[e][c] for e in eps]) if all(e in g and c in g[e] for e in eps) else None)
    all_eps = MODES["onearm"] + MODES["twoarm"]
    out = ["# Scoreboard: 163-bear, leave-one-session-out", "",
           "Generated by `score.py --board`. Skill = share of the no-motion error removed: 100% perfect, 0% = a bear that",
           "never moves, negative = worse than not moving. Definitions and rules: `../README.md`.", ""]
    for title, eps in (("All 10 sessions", all_eps), ("One-arm (sessions 0–4)", MODES["onearm"]), ("Two-arm (sessions 5–9)", MODES["twoarm"])):
        out += [f"## {title}", "", "| Route / variant | " + " | ".join(c for c, _ in COLS) + " | sessions worse than no motion | wrong-gripper position |",
                "|---|" + "---|" * (len(COLS) + 2)]
        for (route, var), g in groups.items():
            if var.endswith(".swap") or not all(e in g for e in eps):
                continue
            worse = sum(1 for e in eps if g[e].get("pos_skill", g[e]["chamfer_skill"]) < -1e-9)
            sw = groups.get((route, var + ".swap"), {})
            tag = " (reads the truth: ceiling)" if g[eps[0]].get("oracle") else ""
            out.append(f"| {route} / {var}{tag} | " + " | ".join(pct(mean(g, c, eps)) for _, c in COLS)
                       + f" | {worse} of {len(eps)} | {pct(mean(sw, 'pos_skill', eps))} |")
        out.append("")
    out += ["## Position skill per session", "", "| Route / variant | " + " | ".join(f"s{e}" for e in all_eps) + " | mean [95% interval] | vs grasp-falloff: wins, p |",
            "|---|" + "---|" * (len(all_eps) + 2)]
    for (route, var), g in groups.items():
        if var.endswith(".swap") or "pos_skill" not in next(iter(g.values())):
            continue
        v = [g[e]["pos_skill"] if e in g else None for e in all_eps]
        cell, cmp_ = "—", "—"
        if None not in v:
            lo, hi = boot_ci(v)
            cell = f"{np.mean(v):+.0%} [{lo:+.0%}, {hi:+.0%}]"
            if all(e in ref for e in all_eps) and (route, var) != ("baseline", "grasp_falloff"):
                d = np.array(v) - np.array([ref[e]["pos_skill"] for e in all_eps])
                cmp_ = f"{int((d > 0).sum())} of {len(d)}, p = {signflip_p(d):.3f}"
        out.append(f"| {route} / {var} | " + " | ".join(pct(x) for x in v) + f" | {cell} | {cmp_} |")
    out += ["", "## Motion skill per session", "", "| Route / variant | " + " | ".join(f"s{e}" for e in all_eps) + " |", "|---|" + "---|" * len(all_eps)]
    for (route, var), g in groups.items():
        if not var.endswith(".swap") and "motion_skill" in next(iter(g.values())):
            out.append(f"| {route} / {var} | " + " | ".join(pct(g[e]["motion_skill"]) if e in g else "—" for e in all_eps) + " |")
    out += ["", "## How far the bear really moves (scoring window)", "", "| | " + " | ".join(f"s{e}" for e in all_eps) + " |", "|---|" + "---|" * len(all_eps)]
    st = groups.get(("baseline", "static"), {})
    if all(e in st for e in all_eps):
        out.append("| mean true displacement, all points and frames (cm) | " + " | ".join(f"{st[e]['true_motion_cm']:.1f}" for e in all_eps) + " |")
        out.append("| mean true displacement at the peak frame (cm) | " + " | ".join(f"{st[e]['true_peak_motion_cm']:.1f}" for e in all_eps) + " |")
    (HERE / "SCOREBOARD.md").write_text("\n".join(out) + "\n")
    print("wrote", HERE / "SCOREBOARD.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="prediction .npz files")
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--board", action="store_true")
    args = ap.parse_args()
    if args.baselines:
        run_baselines()
    if args.files:
        run_files(args.files)
    board()


if __name__ == "__main__":
    main()
