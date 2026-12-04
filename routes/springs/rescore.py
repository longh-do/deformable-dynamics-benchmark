"""Score every prediction file of this route with the shared scorer (deform360 metrics.score and
skill.score, the rubric of ../SCORING.md), and the deform360 baselines the same way.

Usage: .venv/bin/python -I rescore.py [--force]   (also scores pred_ceiling/, the in-sample ceiling)
Writes scores_shared/<variant>/<mode>_test<k>.json (one per pred file; skipped if newer than the
pred file unless --force) and scores_shared/_baselines/<name>__<mode>_test<k>.json.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFORM = HERE.parent.parent / "deform360"
sys.path.insert(0, str(DEFORM / "scripts"))
OUT = HERE / "scores_shared"
BASELINES = ["static", "rigid_follow", "grasp_falloff", "pivot_falloff", "oracle_mean_pose", "oracle_shift", "oracle_rigid",
             "truth_noise1mm"]  # those with deform360/results files are scored
_S = {}


def session(k):
    import d360
    if k not in _S:
        _S[k] = d360.load_session("163-bear", k)
    return _S[k]


def score_points(pred, s):
    import metrics
    import skill
    sh = metrics.score(pred, s)
    sh.pop("m1_per_frame_cm", None)
    return dict(shared=sh, skills=skill.score(pred, s, identity=True))


def score_file(path):
    path = Path(path)
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    k = int(meta["test_session"])
    out = OUT / path.parent.name / path.name.replace(".npz", ".json")
    res = dict(meta=meta, **score_points(z["points"].astype(np.float64), session(k)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    return str(out)


def score_baseline(args):
    name, mode, k = args
    import d360
    from models import MODELS
    saved = json.loads((DEFORM / "results" / name / f"{mode}_test{k}.json").read_text())
    m = MODELS[name](**saved["params"])
    s = session(k)
    start, grip = d360.model_inputs(s)
    roll = (lambda g: m.rollout(start, g, s.points)) if m.oracle else (lambda g: m.rollout(start, g))
    res = dict(meta=dict(variant=f"baseline: {name}", mode=mode, test_session=k), params=saved["params"],
               **score_points(roll(grip), s))
    if not m.oracle:  # controls C2 and C3 for the baselines too
        sw = score_points(roll(d360.swapped_gripper(s, session(d360.swap_partner(k)))), s)
        res["swap"] = dict(pos_skill=sw["skills"]["pos_skill"], motion_skill=sw["skills"]["motion_skill"])
        import skill
        res["idle"] = skill.start_and_drift(roll(d360.idle_gripper(s)), s)
    f = OUT / "_baselines" / f"{name}__{mode}_test{k}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res, indent=1))
    return str(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    todo = []
    for p in sorted((HERE / "pred").glob("*/*.npz")) + sorted((HERE / "pred_ceiling").glob("*/*.npz")):
        out = OUT / p.parent.name / p.name.replace(".npz", ".json")
        if args.force or not out.exists() or out.stat().st_mtime < p.stat().st_mtime:
            todo.append(str(p))
    base = [(n, m, k) for m, eps in (("onearm", range(5)), ("twoarm", range(5, 10))) for n in BASELINES for k in eps
            if (DEFORM / "results" / n / f"{m}_test{k}.json").exists()
            and (args.force or not (OUT / "_baselines" / f"{n}__{m}_test{k}.json").exists()
                 or (OUT / "_baselines" / f"{n}__{m}_test{k}.json").stat().st_mtime
                 < (DEFORM / "results" / n / f"{m}_test{k}.json").stat().st_mtime)]
    with ProcessPoolExecutor(args.workers) as ex:
        for f in ex.map(score_file, todo):
            print("scored", f, flush=True)
        for f in ex.map(score_baseline, base):
            print("scored", f, flush=True)


if __name__ == "__main__":
    main()
