"""Phase 1 sanity checks (PLAN.md section 6). Exits non-zero if any check fails.

Usage: .venv/bin/python -I scripts/check_phase1.py
Needs results/ from scripts/evaluate.py for all four models on both modes.
  0. every model has a result for all 10 folds; loader events equal out/<obj>_sessions.md
  1. B1* (oracle rigid) error <= B1 (rigid-follow) error on every fold: window-mean M1, and the
     per-frame RMS error (strict, since Kabsch is the least-squares optimum over rigid transforms)
  2. B0's M1 equals the mean true displacement from frame 0 in the window (recomputed here, no metrics.py)
  3. B1* per-frame M1 matches the `nonrigid` curve of inspect_episodes.py: on its 2000-point subsample
     exactly at equal precision and within 1 µm of the stored curve (which is computed in float32),
     and within 1 mm when B1* is fit on all points
  4. every model's prediction at frame 0 equals P[0]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d360
import inspect_episodes
from evaluate import MODES, OBJ, ORDER, RESULTS, ROOT
from models import OracleRigid, RigidFollow

failures = []


def check(ok, msg):
    print(("PASS  " if ok else "FAIL  ") + msg)
    if not ok:
        failures.append(msg)


def main():
    res = {(r["model"], r["test_session"]): r for r in (json.loads(p.read_text()) for p in RESULTS.glob("*/*.json"))}
    sessions_all = [e for v in MODES.values() for e in v]
    check(all((m, e) in res for m in ORDER for e in sessions_all), f"0. results for {len(ORDER)} models x {len(sessions_all)} folds")
    table = [l.split("|")[1:-1] for l in (ROOT / "out" / f"{OBJ}_sessions.md").read_text().splitlines()[2:]]
    want = {int(r[0]): tuple(int(x) for x in r[3:6]) for r in table}

    worst_rms, worst_sub, worst_full, worst_b0 = -np.inf, 0.0, 0.0, 0.0
    for e in sessions_all:
        s = d360.load_session(OBJ, e)
        P, w0 = s.points, res["static", e]["window"][0]
        check((s.events["near"], s.events["moves"], s.events["release"]) == want[e], f"0. session {e}: loader events = sessions table {want[e]}")

        # 1. oracle rigid is a ceiling for rigid-follow
        b1, b1s = res["rigid_follow", e], res["oracle_rigid", e]
        check(b1s["m1_cm"] <= b1["m1_cm"], f"1. session {e}: B1* M1 {b1s['m1_cm']:.3f} <= B1 M1 {b1['m1_cm']:.3f} cm")
        start, grip = d360.model_inputs(s)
        pred_b1 = RigidFollow(**b1["params"]).rollout(start, grip)
        pred_b1s = OracleRigid().rollout(start, grip, P)
        rms = lambda X: np.sqrt(((X - P) ** 2).sum(-1).mean(-1))
        gap = (rms(pred_b1s) - rms(pred_b1)).max()
        worst_rms = max(worst_rms, gap)
        check(gap <= 1e-12, f"1. session {e}: B1* per-frame RMS <= B1 on all {len(P)} frames (max excess {gap:.1e} m)")

        # 2. static M1 = mean true displacement in the window, computed independently
        disp = np.sqrt(((P - P[0]) ** 2).sum(axis=2)).mean(axis=1)[w0:].mean() * 100
        d2 = abs(disp - res["static", e]["m1_cm"])
        worst_b0 = max(worst_b0, d2)
        check(d2 < 1e-9, f"2. session {e}: B0 M1 {res['static', e]['m1_cm']:.4f} = mean displacement {disp:.4f} cm")

        # 3. oracle per-frame M1 vs inspect_episodes nonrigid curve
        _, curves = inspect_episodes.analyse(OBJ, e)
        sub = np.random.default_rng(0).choice(P.shape[1], 2000, replace=False)  # inspect_episodes' subsample
        st_sub = d360.StartState(P[0, sub], d360.TABLE_Y, start.up)
        on_sub = np.linalg.norm(OracleRigid().rollout(st_sub, grip, P[:, sub]) - P[:, sub], axis=2).mean(1)
        same = np.array([inspect_episodes.kabsch_residual(P[0, sub], P[t, sub]).mean() for t in range(len(P))])
        dsame = np.abs(on_sub - same).max()
        check(dsame < 1e-12, f"3. session {e}: B1* on the 2000-point subsample = inspect_episodes' residual at equal precision ({dsame:.1e} m)")
        dsub = np.abs(on_sub - curves["nonrigid"]).max()
        dfull = np.abs(np.array(b1s["m1_per_frame_cm"]) / 100 - curves["nonrigid"]).max()
        worst_sub, worst_full = max(worst_sub, dsub), max(worst_full, dfull)
        # inspect_episodes works on the files' float32 points, the loader on float64: allow float32 precision
        check(dsub < 1e-6, f"3. session {e}: ... = its stored nonrigid curve to float32 precision ({dsub:.1e} m < 1 µm)")
        check(dfull < 1e-3, f"3. session {e}: B1* on all points vs nonrigid curve, max diff {dfull * 1000:.2f} mm (< 1 mm)")

        # 4. frame 0
        for m in ORDER:
            dev = res[m, e]["frame0_max_dev_m"]
            check(dev <= 1e-12, f"4. session {e}: {m} frame 0 = P[0] (max deviation {dev:.1e} m)")

    print(f"\nworst: B1*-B1 per-frame RMS excess {worst_rms:.1e} m; B0 vs displacement {worst_b0:.1e} cm; "
          f"B1* vs nonrigid {worst_sub:.1e} m (subsample), {worst_full * 1000:.2f} mm (all points)")
    print(f"{len(failures)} failed" if failures else "ALL PHASE 1 CHECKS PASSED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
