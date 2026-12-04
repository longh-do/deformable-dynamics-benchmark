"""Score this route's prediction files (contract: ../README.md) and write a summary table.

For every pred/<variant>/<mode>_test<k>.npz: M1 (window mean, and per phase: held, after release),
M7 (most-moved 5% / other 95%), M4, M2 Chamfer, M8 (true most-moved 5% -> nearest predicted point),
plus the judge's skill scores (routes/judge/score.py functions, imported read-only; nothing is
written outside this folder). Results: pred/<variant>/scores.json and out/s2_results_<variant>.md.

Usage: .venv/bin/python -I s2_eval.py --variant v1 [--baselines]
  --baselines also scores worker 1's saved baselines (static, grasp-falloff, oracle rigid) the same way.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

sys.path.insert(0, str(HERE.parent / "judge"))
import score as J  # noqa: E402  (the judge's scorer; only its functions are used)


def m8(pred, gt, w0, top):
    """Mean distance from each true most-moved-5% point to the nearest predicted point, window mean, cm."""
    out = []
    for t in range(w0, len(gt)):
        p = pred[t][~np.isnan(pred[t]).any(1)]
        out.append(cKDTree(p).query(gt[t][top], workers=-1)[0].mean())
    return float(np.mean(out) * 100)


def cloud_motion_skill(pred, gt, w0, fps, every=3):
    """SCORING.md 2c: 1 - sum_t CD(pred(t+1s), g(t+1s)) / sum_t CD(pred(t), g(t+1s)), t in [w0, T - 1 s)
    (every `every`-th t, for speed)."""
    k = int(round(fps))
    num = den = 0.0
    for t in range(w0, len(gt) - k, every):
        num += C.metrics.chamfer(pred[t + k][None], gt[t + k][None])[0]
        den += C.metrics.chamfer(pred[t][None], gt[t + k][None])[0]
    return float(1 - num / den)


def m3r_ms(pred, gt, fps, top, thresh=0.003):
    """Onset on the most-moved region (deform360/PLAN.md section 4): first frame where the region's mean
    displacement from frame 0 exceeds 3 mm, predicted minus true, ms (None if one never moves)."""
    on = lambda X: C.d360.first(np.linalg.norm(X[:, top] - X[0, top], axis=-1).mean(1) > thresh)
    a, b = on(pred), on(gt)
    return None if a is None or b is None else (a - b) * 1000.0 / fps


def phase_skill(pred, gt, a, b):
    if b <= a:
        return None
    err = np.linalg.norm(pred[a:b] - gt[a:b], axis=-1).sum()
    ref = np.linalg.norm(gt[a:b] - gt[0], axis=-1).sum()
    return float(1 - err / ref)


def score_one(pred, s):
    gt, ev, T = s.points, s.events, len(s.points)
    w0, phases = C.metrics.window(ev, T)
    top = C.top_region(gt)
    sc = C.scores(pred, s, top)
    err = np.linalg.norm(pred - gt, axis=-1).mean(1)
    for name, (a, b) in phases.items():
        sc[f"m1_{name}"] = float(err[a:b].mean() * 100) if b > a else None
        sc[f"skill_{name}"] = phase_skill(pred, gt, a, b)
    sc["m8"] = m8(pred, gt, w0, top)
    js = J.identity_scores(pred, gt, w0, s.fps)
    sc.update({k: v for k, v in js.items() if k != "pos_skill_per_frame"})
    sc["skill_per_frame"] = js["pos_skill_per_frame"]
    sub = np.r_[0, np.arange(w0, T, 2)]  # Chamfer scores on every 2nd window frame (speed), frame 0 kept for the reference
    cs = J.cloud_scores(pred[sub], gt[sub], 1)
    sc.update(chamfer_skill=cs["chamfer_skill"], grasp_cover_skill=cs["grasp_cover_skill"], m2=cs["m2_chamfer_cm"])
    sc["cloud_motion_skill"] = cloud_motion_skill(pred, gt, w0, s.fps)
    sc["m3r_ms"] = m3r_ms(pred, gt, s.fps, top)
    sc["frame0_max_dev_m"] = float(np.abs(pred[0] - gt[0]).max())
    return sc


SKILLS = [("position", "pos_skill"), ("motion", "motion_skill"), ("peak", "peak_skill"), ("end state", "end_skill"),
          ("grasped region", "grasp_skill"), ("held", "skill_held"), ("after release", "skill_after_release"),
          ("hit50", "hit50"), ("Chamfer skill", "chamfer_skill"), ("cloud motion", "cloud_motion_skill")]
OTHER = [("still error mm", "still_err_cm", 10), ("motion amount", "motion_amount", 1), ("M1 mm", "m1", 10),
         ("top 5% mm", "m7_top", 10), ("M4 mm", "m4", 10), ("M2 mm", "m2", 10), ("M8 mm", "m8", 10)]


def mean_of(rows, k):
    v = [r[k] for r in rows if r.get(k) is not None]
    return np.mean(v) if v else float("nan")


def table(results, title):
    md = [f"## {title}", "", "Skills = share of the no-motion error removed (`../SCORING.md`); mean over sessions. Distances in mm.", ""]
    for scope, eps in (("all 10 sessions", list(range(10))), ("one-arm", C.MODES["onearm"]), ("two-arm", C.MODES["twoarm"])):
        md += [f"### {scope}", "", "| model | " + " | ".join(c for c, _ in SKILLS) + " | " + " | ".join(c for c, _, _ in OTHER) + " |",
               "|---|" + "---|" * (len(SKILLS) + len(OTHER))]
        for name, res in results.items():
            rows = [res[e] for e in eps if e in res]
            if len(rows) < len(eps):
                continue
            md.append(f"| {name} | " + " | ".join(f"{mean_of(rows, k):+.0%}" for _, k in SKILLS) + " | "
                      + " | ".join(f"{mean_of(rows, k) * f:.2f}" for _, k, f in OTHER) + " |")
        md.append("")
    return md


def signflip_p(d):
    import itertools
    d = np.asarray(d, dtype=float)
    signs = np.array(list(itertools.product([1, -1], repeat=len(d))))
    return float((np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def per_session(results, ref="baseline grasp_falloff"):
    md = []
    for title, k in (("Position skill", "pos_skill"), ("Motion skill", "motion_skill")):
        md += [f"## {title} per session", "", "| model | " + " | ".join(f"s{e}" for e in range(10)) + " | mean | vs grasp-falloff: wins, mean diff, p |",
               "|---|" + "---|" * 12]
        for name, res in results.items():
            cells = [f"{res[e][k]:+.0%}" if e in res else "—" for e in range(10)]
            cmp_ = "—"
            if all(e in res for e in range(10)) and ref in results and name != ref:
                d = np.array([res[e][k] - results[ref][e][k] for e in range(10)])
                cmp_ = f"{int((d > 0).sum())} of 10, {d.mean():+.0%}, p = {signflip_p(d):.3f}"
            mean = f"{np.mean([res[e][k] for e in range(10)]):+.0%}" if all(e in res for e in range(10)) else "—"
            md.append(f"| {name} | " + " | ".join(cells) + f" | {mean} | {cmp_} |")
        md.append("")
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", action="append", default=[])
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--root", default="pred", help="pred (contract files) or dev (development runs)")
    a = ap.parse_args()
    sessions = {}
    results = {}
    if a.baselines:
        from models import MODELS
        for name in ("static", "grasp_falloff", "oracle_rigid"):
            res = {}
            for mode, eps in C.MODES.items():
                for k in eps:
                    s = sessions.setdefault(k, C.load(k))
                    saved = json.loads((C.DEFORM / "results" / name / f"{mode}_test{k}.json").read_text())
                    model = MODELS[name](**saved["params"])
                    start, grip = C.d360.model_inputs(s)
                    pred = model.rollout(start, grip, s.points) if model.oracle else model.rollout(start, grip)
                    res[k] = score_one(pred, s)
                    print(name, k, f"M1 {res[k]['m1']:.3f} cm", flush=True)
            results[f"baseline {name}"] = res
        (HERE / "out" / "s2_baselines.json").write_text(json.dumps(results, indent=0, default=float))
    elif (HERE / "out" / "s2_baselines.json").exists():
        results.update({k: {int(e): v for e, v in r.items()} for k, r in json.loads((HERE / "out" / "s2_baselines.json").read_text()).items()})
    for var in a.variant:
        res = {}
        for f in sorted((HERE / a.root / var).glob("*_test*.npz")):
            z = np.load(f, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            k = int(meta["test_session"])
            s = sessions.setdefault(k, C.load(k))
            pred = z["points"].astype(np.float64)
            assert bool(z["identity"]) and pred.shape == s.points.shape and np.abs(pred[0] - s.points[0]).max() < 1e-5, f
            res[k] = score_one(pred, s)
            res[k]["fit_seconds"], res[k]["rollout_seconds"] = meta["fit_seconds"], meta["rollout_seconds"]
            print(var, k, f"M1 {res[k]['m1']:.3f} top5 {res[k]['m7_top']:.3f} cm", flush=True)
        (HERE / a.root / var / "scores.json").write_text(json.dumps(res, indent=0, default=float))
        results[f"nodes {var}"] = res
    # seed groups: <name>_s0, _s1, ... -> "<name> (mean of n seeds)", per session and per score
    groups = {}
    for name in list(results):
        base, _, tail = name.rpartition("_s")
        if name.startswith("nodes ") and tail.isdigit() and "." not in name:
            groups.setdefault(base, []).append(name)
    for base, names in groups.items():
        if len(names) < 2:
            continue
        agg = {}
        for e in range(10):
            rows = [results[n][e] for n in names if e in results[n]]
            if len(rows) == len(names):
                agg[e] = {k: float(np.mean([r[k] for r in rows])) for k, v in rows[0].items()
                          if isinstance(v, (int, float)) and all(r.get(k) is not None for r in rows)}
        results[f"{base} (mean of {len(names)} seeds)"] = agg
    # action gap (control C2): position skill with the right gripper minus with the wrong one
    gap_md = []
    for name in list(results):
        if name.endswith(".swap") and name[:-5] in results:
            right, wrong = results[name[:-5]], results[name]
            d = [right[e]["pos_skill"] - wrong[e]["pos_skill"] for e in range(10) if e in right and e in wrong]
            if d:
                gap_md.append(f"| {name[:-5]} | " + " | ".join(f"{right[e]['pos_skill'] - wrong[e]['pos_skill']:+.0%}" if e in right and e in wrong else "—" for e in range(10))
                              + f" | {np.mean(d):+.0%} | {sum(x > 0 for x in d)} of {len(d)} |")
    md = ["# Stage 2 results", ""] + table(results, "Held-out sessions (leave one session out within each mode)") + per_session(results)
    if gap_md:
        md += ["## Control C2: action gap (position skill, right gripper minus wrong gripper)", "",
               "| model | " + " | ".join(f"s{e}" for e in range(10)) + " | mean | positive |", "|---|" + "---|" * 12] + gap_md + [""]
    tag = "_".join(a.variant) or "baselines"
    (HERE / "out" / f"s2_results_{tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
