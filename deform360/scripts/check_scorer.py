"""Checks of the shared scorer on the real bear data (../routes/SCORING.md rule 7). Exits non-zero on failure.

Usage: .venv/bin/python -I scripts/check_scorer.py   (needs results/ from evaluate.py; about 10 min)
  1. Sanity battery, on all 10 sessions: the truth scores 100% on every skill; a bear frozen at frame 0
     scores 0% on every skill; a bear frozen in any other pose scores 0% motion and cloud-motion skill;
     half and 1.5x the true motion score 50% position and motion skill; a wrong gripper lowers
     grasp-falloff's mean position skill. Writes out/battery.md with every prediction's mean scores.
  2. The skills stored in results/ match the planning thread's prototype scorer (../routes/judge/score.py)
     run on the same rollouts, within half a percentage point (SCORING.md section 8); same C2 trajectories.
  3. score_pred.py: B2's session-4 rollout written as a prediction file reproduces results/grasp_falloff/
     onearm_test4.json (to float32 precision); the same points shuffled with identity = False give the
     same M2, M8 and Chamfer-based skills; NaN padding changes nothing.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d360
import metrics
import score_pred
import skill
from evaluate import MODES, OBJ, RESULTS, ROOT
from models import MODELS

JUDGE = ROOT.parent / "routes" / "judge"
SKILLS = ("pos_skill", "motion_skill", "peak_skill", "end_skill", "grasp_skill", "held_skill", "after_release_skill")
CLOUD = ("chamfer_skill", "cloud_motion_skill", "grasp_cover_skill")
failures = []


def check(ok, msg):
    print(("PASS  " if ok else "FAIL  ") + msg, flush=True)
    if not ok:
        failures.append(msg)


def saved_model(name, mode, k):
    r = json.loads((RESULTS / name / f"{mode}_test{k}.json").read_text())
    return MODELS[name](**r["params"]), r


def rollout(name, mode, k, s, grip=None):
    m, _ = saved_model(name, mode, k)
    start, g = d360.model_inputs(s)
    return m.rollout(start, grip or g, s.points) if m.oracle else m.rollout(start, grip or g)


def battery(mode, k, sessions):
    """Predictions of known quality for test session k: (name, prediction, score the cloud skills too)."""
    s = sessions[k]
    gt, T = s.points, len(s.points)
    w0 = metrics.window(s.events, T)[0]

    def frozen(pose):
        p = np.repeat(pose[None], T, 0)
        p[0] = gt[0]
        return p

    yield "truth", gt.copy(), True
    yield "frozen at frame 0 (no motion)", frozen(gt[0]), True
    yield "frozen at the time-average true pose", frozen(gt[w0:].mean(0)), True
    yield "frozen at the final true pose", frozen(gt[-1]), True
    for d in (3, 10, 30):
        yield f"truth, {d * 1000 // 30} ms late", gt[np.maximum(np.arange(T) - d, 0)], False
    yield "truth with half the motion", gt[0] + 0.5 * (gt - gt[0]), False
    yield "truth with 1.5x the motion", gt[0] + 1.5 * (gt - gt[0]), False
    yield "truth + 5 mm noise", gt + np.random.default_rng(1).normal(0, 0.005, gt.shape), False
    for name in ("truth_noise1mm", "oracle_shift", "oracle_rigid", "rigid_follow", "grasp_falloff"):
        yield MODELS[name].label, rollout(name, mode, k, s), False
    other = sessions[d360.swap_partner(k)]
    yield "B2 grasp-falloff, wrong session's gripper (C2)", rollout("grasp_falloff", mode, k, s, d360.swapped_gripper(s, other)), False


def run_battery():
    res = {}
    for mode, eps in MODES.items():
        sessions = {e: d360.load_session(OBJ, e) for e in eps}
        for k in eps:
            for name, pred, cloud in battery(mode, k, sessions):
                r = skill.identity_skills(pred, sessions[k])
                if cloud:
                    r.update(skill.cloud_skills(pred, sessions[k]))
                w0 = metrics.window(sessions[k].events, len(pred))[0]
                r["m1_cm"] = float(metrics.point_error(pred, sessions[k].points)[w0:].mean() * 100)
                res.setdefault(name, []).append(r)
            print(f"battery {mode} test {k} scored", flush=True)
    n10 = f"on all {len(res['truth'])} sessions"
    check(all(r[c] == 1.0 for r in res["truth"] for c in SKILLS + CLOUD + ("hit50",)), f"1. truth scores 100% on every skill {n10}")
    check(all(r[c] == 0.0 for r in res["frozen at frame 0 (no motion)"] for c in SKILLS + CLOUD + ("hit50",)), f"1. no motion scores 0% on every skill {n10}")
    for n in ("frozen at the time-average true pose", "frozen at the final true pose"):
        pos = [r["pos_skill"] for r in res[n]]
        check(all(r["motion_skill"] == 0.0 and r["cloud_motion_skill"] == 0.0 for r in res[n]),
              f"1. {n}: 0% motion and cloud-motion skill {n10} (position skill {100 * min(pos):+.0f}% to {100 * max(pos):+.0f}%)")
    for n in ("truth with half the motion", "truth with 1.5x the motion"):
        check(all(abs(r["pos_skill"] - 0.5) < 1e-9 and abs(r["motion_skill"] - 0.5) < 1e-9 for r in res[n]), f"1. {n}: 50% position and motion skill {n10}")
    wrong = np.mean([r["pos_skill"] for r in res["B2 grasp-falloff, wrong session's gripper (C2)"]])
    right = np.mean([r["pos_skill"] for r in res[MODELS["grasp_falloff"].label]])
    check(wrong < right, f"1. wrong gripper lowers grasp-falloff's position skill ({right:+.1%} -> {wrong:+.1%})")
    cols = [("position", "pos_skill"), ("motion", "motion_skill"), ("end state", "end_skill"), ("hit ≤50%", "hit50"),
            ("Chamfer skill", "chamfer_skill"), ("cloud motion", "cloud_motion_skill"), ("old M1 (cm)", "m1_cm")]
    out = ["# Scorer sanity battery (`scripts/check_scorer.py`)", "",
           "Mean over the 10 bear sessions. Each row is a prediction of known quality, most built from the truth, so we",
           "know where a trustworthy score must put it. Chamfer-based skills are computed for the first four rows only",
           "(the rows the assertions need; they take about 8 s per prediction).", "",
           "| Prediction | " + " | ".join(c for c, _ in cols) + " | position skill, worst–best session |", "|---|" + "---|" * (len(cols) + 1)]
    for n, rs in res.items():
        cells = []
        for _, c in cols:
            v = [r.get(c) for r in rs]
            cells.append("—" if None in v else (f"{np.mean(v):.2f}" if c == "m1_cm" else f"{100 * np.mean(v):+.0f}%"))
        p = [r["pos_skill"] for r in rs]
        out.append(f"| {n} | " + " | ".join(cells) + f" | {100 * min(p):+.0f}% to {100 * max(p):+.0f}% |")
    out += ["", "Asserted on every session: the truth scores 100% on every skill; no motion 0% on every skill; a bear frozen in",
            "another pose 0% motion and cloud-motion skill; half (or 1.5x) the motion 50% position and motion skill; a wrong",
            "gripper lowers grasp-falloff's mean position skill."]
    (ROOT / "out" / "battery.md").write_text("\n".join(out) + "\n")


def cross_check_judge():
    """Score the same rollouts with the planning thread's prototype (../routes/judge/score.py) and compare."""
    sys.path.insert(0, str(JUDGE))
    import score as judge  # noqa: E402  (the prototype; it imports this folder's d360, metrics and models)

    keys = ("pos_skill", "motion_skill", "peak_skill", "end_skill", "grasp_skill", "hit50", "hit25", "motion_amount",
            "chamfer_skill", "grasp_cover_skill")
    worst = {}
    for mode, eps in MODES.items():
        sessions = {e: d360.load_session(OBJ, e) for e in eps}
        for k in eps:
            s = sessions[k]
            w0 = metrics.window(s.events, len(s.points))[0]
            for name in ("static", "rigid_follow", "grasp_falloff", "oracle_rigid"):
                mine = json.loads((RESULTS / name / f"{mode}_test{k}.json").read_text())
                pred = rollout(name, mode, k, s)
                theirs = dict(judge.identity_scores(pred, s.points, w0, s.fps), **judge.cloud_scores(pred, s.points, w0))
                pairs = [(c, mine[c], theirs[c]) for c in keys] + [("still_err_mm", mine["still_err_mm"] / 1000, theirs["still_err_cm"] / 100)]
                if "swap" in mine:
                    gw = d360.swapped_gripper(s, sessions[d360.swap_partner(k)])
                    gj = judge.swapped_gripper(s, sessions[judge.swap_partner(mode, k)])
                    same = all(np.array_equal(getattr(gw, f), getattr(gj, f)) for f in ("tips", "rots", "openings"))
                    worst["C2 gripper trajectory differs"] = max(worst.get("C2 gripper trajectory differs", 0.0), 0.0 if same else 1.0)
                    wrong = judge.identity_scores(rollout(name, mode, k, s, gj), s.points, w0, s.fps)
                    pairs += [(f"C2 {c}", mine["swap"][c], wrong[c]) for c in ("pos_skill", "motion_skill")]
                for c, a, b in pairs:
                    worst[c] = max(worst.get(c, 0.0), abs(a - b))
            print(f"judge cross-check {mode} test {k} done", flush=True)
    for c, d in worst.items():
        check(d < 0.005, f"2. {c}: this scorer vs the judge prototype on the same rollouts, 40 folds (max |diff| {d:.1e})")


def round_trip():
    s = d360.load_session(OBJ, 4)
    want = json.loads((RESULTS / "grasp_falloff" / "onearm_test4.json").read_text())
    pred = rollout("grasp_falloff", "onearm", 4, s).astype(np.float32)
    meta = dict(route="check", variant="b2", mode="onearm", test_session=4, train_sessions=want["train_sessions"], extra_data=[],
                hardware="-", fit_seconds=0, rollout_seconds=0, notes="")
    with tempfile.TemporaryDirectory() as d:
        res = {}
        for variant, pts, ident in (("b2", pred, True), ("b2_shuffled", pred[:, np.random.default_rng(0).permutation(pred.shape[1])], False),
                                    ("b2_padded", np.concatenate([pred, np.full((len(pred), 77, 3), np.nan, np.float32)], 1), False)):
            (Path(d) / variant).mkdir()
            p = Path(d) / variant / "onearm_test4.npz"
            np.savez(p, points=pts, identity=np.bool_(ident), meta=json.dumps(meta))
            res[variant] = score_pred.score_file(p, s)
    r = res["b2"]
    num = [k for k, v in want.items() if isinstance(v, float) and k in r and k not in ("m6_runtime_s", "fit_s")]
    dev = max(abs(r[k] - want[k]) for k in num)
    check(dev < 1e-5, f"3. B2 rollout as a prediction file reproduces its results JSON on {len(num)} numbers (max |diff| {dev:.1e}, float32 file)")
    check(r["m1_per_frame_cm"] == r["m1_per_frame_cm"] and np.allclose(r["m1_per_frame_cm"], want["m1_per_frame_cm"], atol=1e-5), "3. ... and its per-frame M1")
    cl = ("m2_chamfer_cm", "m8_cover_cm", "m2_held_cm", "m2_after_release_cm") + CLOUD
    dev = max(abs(res["b2_shuffled"][k] - r[k]) for k in cl)
    check(dev < 1e-9, f"3. shuffled without identity: same M2, M8 and Chamfer-based skills (max |diff| {dev:.1e})")
    dev = max(abs(res["b2_padded"][k] - res["b2_shuffled"][k]) for k in cl)
    check(dev < 1e-9, f"3. NaN padding changes nothing (max |diff| {dev:.1e})")


def main():
    cross_check_judge()
    round_trip()
    run_battery()
    print(f"{len(failures)} failed" if failures else "ALL SCORER CHECKS PASSED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
