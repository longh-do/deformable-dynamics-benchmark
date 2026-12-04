"""Release timing check for task 1b.2 (PLAN.md): detected release vs the ground truth, per arm and session.

Usage: .venv/bin/python -I scripts/check_release.py   (needs results/ for rigid_follow and grasp_falloff)
For each session and arm (its longest grasp), the frame after the last held frame is compared with two
ground-truth frames, both diagnostic only (they read the true points):
  leave   the fingertip is more than 3 cm from the current true surface (the PLAN's definition)
  depart  the fingertip starts leaving its hold: the first frame after the last one, before `leave`,
          within 5 mm of its median distance to the surface during the grasp
before = the plain rule (grasp ends when the opening passes the midpoint); after = the release threshold
each model fitted on the training sessions of that fold (results/<model>/<mode>_test<k>.json).
Writes out/release.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d360
from evaluate import MODES, OBJ, RESULTS, ROOT
from models.grasp import grasps

MODELS = ("rigid_follow", "grasp_falloff")


def main():
    rows = []
    for k in [e for v in MODES.values() for e in v]:
        mode = next(m for m, v in MODES.items() if k in v)
        s = d360.load_session(OBJ, k)
        start, g = d360.model_inputs(s)
        fitted = {m: json.loads((RESULTS / m / f"{mode}_test{k}.json").read_text())["params"]["release"] for m in MODELS}
        dist = np.array([cKDTree(s.points[t]).query(g.tips[t])[0] for t in range(len(s.points))])  # (T, A)
        plain = grasps(g, start.points)
        for a in range(g.tips.shape[1]):
            mine = [x for x in plain if x[0] == a]
            if not mine:
                continue
            _, st, en = max(mine, key=lambda x: x[2] - x[1])
            leave = st + d360.first(dist[st:, a] > 0.03)
            near = np.flatnonzero(dist[st:leave, a] <= np.median(dist[st:leave, a]) + 0.005)
            depart = st + near[-1] + 1
            ends = {"before": en}
            for m in MODELS:
                ends[m] = next(e for b, s0, e in grasps(g, start.points, release=fitted[m]) if b == a and s0 == st)
            rows.append(dict(session=k, arm=a, start=st, leave=leave, depart=depart, fitted=fitted,
                             err_leave={c: e + 1 - leave for c, e in ends.items()},
                             err_depart={c: e + 1 - depart for c, e in ends.items()}))
    ms = lambda f: f"{f * 1000 / 30:+.0f}"
    out = ["# Release timing (task 1b.2, `scripts/check_release.py`)", "",
           "Detected release (frame after the last held frame) minus the ground truth, in ms (+ = late). *leave*: fingertip",
           "more than 3 cm from the true surface; *depart*: fingertip starts leaving its hold (the first frame after the last",
           "one within 5 mm of its median grasp distance). Both read the truth and are diagnostics only. *before*: grasp ends",
           "when the opening passes the midpoint; B1, B2: with the release threshold each model fitted on the fold's",
           "training sessions (in brackets).", "",
           "| session | arm | vs leave: before | B1 | B2 | vs depart: before | B1 | B2 |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        el, ed, f = r["err_leave"], r["err_depart"], r["fitted"]
        tag = lambda m: f"{'off' if f[m] is None else f[m]}"
        out.append(f"| {r['session']} | {r['arm']} | {ms(el['before'])} | {ms(el['rigid_follow'])} ({tag('rigid_follow')}) | "
                   f"{ms(el['grasp_falloff'])} ({tag('grasp_falloff')}) | {ms(ed['before'])} | {ms(ed['rigid_follow'])} | {ms(ed['grasp_falloff'])} |")
    out += [""]
    for ref in ("err_leave", "err_depart"):
        for c in ("before",) + MODELS:
            e = np.array([r[ref][c] for r in rows]) * 1000 / 30
            out.append(f"- {ref[4:]}, {c}: mean |error| {np.abs(e).mean():.0f} ms, worst {np.abs(e).max():.0f} ms")
    for c in MODELS:
        worse = max(abs(r["err_leave"][c]) - abs(r["err_leave"]["before"]) for r in rows) * 1000 / 30
        late = [(r["session"], r["arm"], round(r["err_leave"][c] * 1000 / 30)) for r in rows if r["session"] in (5, 7) and r["err_leave"]["before"] > 6]
        out.append(f"- {c}: sessions 5 and 7, arms that were late (vs leave): {late}; largest worsening vs leave on any arm: {worse:+.0f} ms")
    (ROOT / "out" / "release.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
