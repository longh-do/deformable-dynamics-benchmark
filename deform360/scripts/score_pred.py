"""Shared scorer for the routes: scores prediction files (format: ../routes/README.md; rubric:
../routes/SCORING.md).

Usage (from deform360/): .venv/bin/python -I scripts/score_pred.py ../routes/<route>/pred/<variant>/<mode>_test<k>.npz [...]

Each file holds
  points    float32 (T, N, 3)  recording's world frame (y-up, metres); frame t = pcd_clean frame t of the test
                               session; NaN rows allowed as padding when identity is False
  identity  bool               True if points[t, i] predicts tracked point i (then N = the session's point count)
  meta      str (JSON)         route, variant, mode, test_session, train_sessions, extra_data, hardware,
                               fit_seconds, rollout_seconds, notes
and gets a JSON next to it (<mode>_test<k>.score.json; routes may keep their own <mode>_test<k>.json) with the keys of evaluate.py's result files: the cm metrics
(metrics.score) and the skill scores (skill.score), plus the C1 start-state and C3 drift numbers. Without
identity, only what needs no identity: M2, M8, per-phase M2, Chamfer skill, cloud motion skill, grasp cover.
The variant is the folder name; `<variant>.swap` and `<variant>.idle` folders hold the C2 (wrong gripper,
d360.swapped_gripper) and C3 (idle gripper, d360.idle_gripper) rollouts, scored the same way.

A file is rejected (no JSON written, exit code 1) if: a key or meta field is missing; the file name does not
match meta's mode and test session; the test session is also a training session; the number of frames is
not the session's; an identity prediction has the wrong number of points or any NaN; a frame has no
finite point; a value is infinite. Run compare_routes.py afterwards for the tables.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d360
import metrics
import skill

OBJ = "163-bear"
META_KEYS = ("route", "variant", "mode", "test_session", "train_sessions", "extra_data", "hardware",
             "fit_seconds", "rollout_seconds", "notes")
NAME = re.compile(r"(onearm|twoarm)_test(\d+)\.npz")


def score_path(path):
    """Where the scores of prediction file `path` go: <mode>_test<k>.score.json next to it."""
    return Path(path).with_suffix(".score.json")


def load_pred(path):
    """(points, identity, meta) from a prediction file, without unpickling anything."""
    with np.load(path, allow_pickle=False) as z:
        missing = {"points", "identity", "meta"} - set(z.files)
        if missing:
            raise ValueError(f"missing arrays {sorted(missing)}")
        return z["points"], bool(z["identity"]), json.loads(str(z["meta"]))


def check(path, points, identity, meta, s):
    """Raise ValueError if the file breaks the format or a checkable protocol rule."""
    m = NAME.fullmatch(path.name)
    if not m:
        raise ValueError(f"file name {path.name!r} is not <onearm|twoarm>_test<k>.npz")
    mode, k = m.group(1), int(m.group(2))
    missing = [key for key in META_KEYS if key not in meta]
    if missing:
        raise ValueError(f"meta lacks {missing}")
    if meta["mode"] != mode or int(meta["test_session"]) != k:
        raise ValueError(f"meta says {meta['mode']} test {meta['test_session']}, file name says {mode} test {k}")
    if k not in d360.MODES[mode]:
        raise ValueError(f"session {k} is not a {mode} session {d360.MODES[mode]}")
    if k in [int(e) for e in meta["train_sessions"]]:
        raise ValueError(f"test session {k} is also a training session {meta['train_sessions']} (rule 1)")
    T, N = s.points.shape[:2]
    if points.ndim != 3 or points.shape[0] != T or points.shape[2] != 3:
        raise ValueError(f"points shape {points.shape}: need ({T}, N, 3) for session {k}")
    if np.isinf(points).any():
        raise ValueError("points contain inf")
    if identity:
        if points.shape[1] != N:
            raise ValueError(f"identity prediction has {points.shape[1]} points, session {k} has {N}")
        if np.isnan(points).any():
            raise ValueError("identity prediction contains NaN (every tracked point is scored at every frame, rule 3)")
    elif not (~np.isnan(points).any(-1)).any(-1).all():
        raise ValueError("a frame has no finite point")
    return mode, k


def score_file(path, session=None):
    """Score one prediction file and write its JSON; returns the result dict. `session` overrides the
    d360.Session the file is scored against (tests)."""
    path = Path(path)
    points, identity, meta = load_pred(path)
    m = NAME.fullmatch(path.name)
    s = session or d360.load_session(OBJ, int(m.group(2)) if m else -1)
    mode, k = check(path, points, identity, meta, s)
    pred = points.astype(np.float64)
    t0 = time.perf_counter()
    res = dict(
        model=f"{meta['route']}/{path.parent.name}",
        label=meta.get("label", f"{meta['route']} / {path.parent.name}"),
        oracle=bool(meta.get("oracle", False)),
        route=meta["route"],
        variant=path.parent.name,
        identity=identity,
        mode=mode,
        test_session=k,
        train_sessions=[int(e) for e in meta["train_sessions"]],
        extra_data=meta["extra_data"],
        params=meta.get("params", {}),
        m6_runtime_s=meta["rollout_seconds"],
        fit_s=meta["fit_seconds"],
        hardware=meta["hardware"],
        n_frames=len(pred),
        n_points=pred.shape[1],
        events=s.events,
        meta=meta,
        source=str(path),
    )
    res.update(metrics.score(pred, s, identity))
    res.update(skill.score(pred, s, identity))
    res["score_s"] = time.perf_counter() - t0
    score_path(path).write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="prediction .npz files")
    args = ap.parse_args()
    failed = 0
    for f in args.files:
        try:
            r = score_file(f)
        except ValueError as e:
            failed += 1
            print(f"REJECTED {f}: {e}")
            continue
        keys = ("pos_skill", "motion_skill", "chamfer_skill", "cloud_motion_skill") if r["identity"] else ("chamfer_skill", "cloud_motion_skill", "grasp_cover_skill")
        print(f"{f}: " + ", ".join(f"{k} {r[k]:+.1%}" for k in keys) + f" -> {score_path(Path(f)).name}")
    if failed:
        print(f"{failed} file(s) rejected")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
