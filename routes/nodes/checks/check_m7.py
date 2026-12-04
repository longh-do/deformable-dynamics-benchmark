"""Check: this route's M7 (common.scores) reproduces deform360/PLAN.md section 7b for static and
oracle rigid (mean over the 5 folds of each mode, cm, +-0.01), and K = 1 rotation + translation
equals worker 1's oracle_rigid model point for point (max deviation < 1e-6 m) in every session.
Run from routes/nodes/: .venv/bin/python -I checks/check_m7.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402
import nodes as nd  # noqa: E402
from models.oracle_rigid import OracleRigid  # noqa: E402  (deform360/scripts/models, read-only)

REF = {  # section 7b: (all, top 5%, other 95%)
    ("static", "onearm"): (1.86, 3.54, 1.77), ("static", "twoarm"): (2.36, 4.07, 2.27),
    ("oracle_rigid", "onearm"): (0.49, 1.25, 0.45), ("oracle_rigid", "twoarm"): (0.83, 1.93, 0.77),
}
ok = True
res = {}
for mode, eps in C.MODES.items():
    for ep in eps:
        s = C.load(ep)
        start, grip = C.d360.model_inputs(s)
        static = np.repeat(s.points[:1], len(s.points), 0)
        orc = OracleRigid().rollout(start, grip, s.points)
        m = nd.NodeModel(s.points[0], 1)
        S, _ = m.fit_sequence(s.points)
        dev = np.abs(m.points(S) - orc).max()
        print(f"session {ep}: K=1 rotation+translation vs oracle_rigid max deviation {dev:.2e} m")
        ok &= dev < 1e-6
        for name, pred in (("static", static), ("oracle_rigid", orc)):
            sc = C.scores(pred, s)
            res.setdefault((name, mode), []).append((sc["m1"], sc["m7_top"], sc["m7_rest"]))
for key, ref in REF.items():
    mine = np.mean(res[key], 0)
    good = np.all(np.abs(np.round(mine, 2) - ref) <= 0.01 + 1e-9)
    ok &= bool(good)
    print(f"{key[0]:13s} {key[1]}: mine {np.round(mine, 3)}  section 7b {ref}  {'OK' if good else 'MISMATCH'}")
    print("   per session (all, top5, rest):", [tuple(np.round(r, 2)) for r in res[key]])
print("ALL CHECKS PASS" if ok else "CHECK FAILED")
sys.exit(0 if ok else 1)
