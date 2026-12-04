"""Leave-one-session-out evaluation of one model on the bear (PLAN.md section 4).

For each fold: fit on the other sessions of the mode, then roll out open loop on the held-out
session from its frame-0 points and gripper trajectory only (d360.model_inputs), and score it with
the cm metrics (metrics.py) and the skill scores (skill.py, ../routes/SCORING.md). Real models are
also rolled out under the controls of SCORING.md section 4: C2 another session's gripper
(`swap`) and C3 a gripper held still (`idle`).

Usage: .venv/bin/python -I scripts/evaluate.py --model grasp_falloff --mode onearm [--fold 4]
  --fold k: only test session k (default: every session of the mode)
Writes results/<model>/<mode>_test<k>.json and regenerates out/results.md from all result files.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d360
import metrics
import skill
from models import MODELS

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OBJ = "163-bear"
MODES = d360.MODES
# the reference ladder of ../routes/SCORING.md section 3, from no motion to the measurement ceiling
ORDER = ["static", "oracle_mean_pose", "rigid_follow", "grasp_falloff", "pivot_falloff", "oracle_shift", "oracle_rigid", "truth_noise1mm"]
MAIN_COLS = [  # same columns as PLAN.md section 7
    ("M1 tracked", "m1_cm"),
    ("M1 held", "m1_held_cm"),
    ("M1 after release", "m1_after_release_cm"),
    ("M2 Chamfer", "m2_chamfer_cm"),
    ("M3 onset (ms)", "m3_onset_ms"),
    ("M4 end state", "m4_end_cm"),
    ("M5 closed", "m5_closed_cm"),
    ("M6 runtime (s)", "m6_runtime_s"),
]
EXTRA_COLS = [("M1 approach", "m1_approach_cm"), ("M1 max", "m1_max_cm"), ("fit (s)", "fit_s")]
REGION_COLS = [  # task 1b.1: the most-moved 5% of points (M7), coverage of it (M8) and its onset (M3r)
    ("M7 top 5%", "m7_top_cm"),
    ("M1 other 95%", "m7_rest_cm"),
    ("M8 top-5% coverage", "m8_cover_cm"),
    ("M3r region onset (ms)", "m3r_onset_ms"),
]
ONSET_KEYS = ("m3_onset_ms", "m3r_onset_ms")
SKILL_COLS = [  # ../routes/SCORING.md sections 2 and 4; "swap." and "idle." read the C2 and C3 control rollouts
    ("position", "pos_skill"),
    ("motion", "motion_skill"),
    ("peak frame", "peak_skill"),
    ("end state", "end_skill"),
    ("grasped region", "grasp_skill"),
    ("held", "held_skill"),
    ("after release", "after_release_skill"),
    ("hit ≤50%", "hit50"),
    ("Chamfer skill", "chamfer_skill"),
    ("cloud motion", "cloud_motion_skill"),
    ("grasp cover", "grasp_cover_skill"),
    ("C2 wrong gripper: position", "swap.pos_skill"),
    ("C3 idle drift (mm)", "idle.last_disp_mean_mm"),
]
PCT_KEYS = {k for _, k in SKILL_COLS if not k.endswith("_mm")}


def hardware():
    if os.environ.get("D360_HARDWARE"):  # set by modal_eval.py for its cloud containers
        return f"{os.environ['D360_HARDWARE']} (NumPy {np.__version__}, single process)"
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except OSError:  # not macOS
        cpu = ""
    return f"{cpu or platform.processor()} CPU (NumPy {np.__version__}, single process)"


def run_fold(name, mode, k, sessions):
    model = MODELS[name]()
    train = [sessions[e] for e in MODES[mode] if e != k]
    t0 = time.perf_counter()
    params = model.fit(train)
    fit_s = time.perf_counter() - t0
    test = sessions[k]
    start, grip = d360.model_inputs(test)
    t0 = time.perf_counter()
    pred = model.rollout(start, grip, test.points) if model.oracle else model.rollout(start, grip)
    run_s = time.perf_counter() - t0
    res = dict(
        model=name,
        label=model.label,
        oracle=model.oracle,
        mode=mode,
        test_session=k,
        train_sessions=[s.ep for s in train],
        params=params,
        fit_info=getattr(model, "fit_info", {}),
        m6_runtime_s=run_s,
        fit_s=fit_s,
        hardware=hardware(),
        frame0_max_dev_m=float(np.abs(pred[0] - start.points).max()),
        n_frames=len(test.points),
        n_points=test.points.shape[1],
        events=test.events,
        **metrics.score(pred, test),
    )
    res.update(skill.score(pred, test))
    if not model.oracle:  # controls C2 (wrong gripper) and C3 (idle gripper)
        partner = d360.swap_partner(k)
        wrong = model.rollout(start, d360.swapped_gripper(test, sessions[partner]))
        res["swap"] = dict(partner=partner, m1_cm=float(metrics.point_error(wrong, test.points)[res["window"][0]:].mean() * 100),
                           **skill.score(wrong, test))
        res["swap"].pop("pos_skill_per_frame")
        idle = model.rollout(start, d360.idle_gripper(test))
        res["idle"] = dict(pos_skill=skill.identity_skills(idle, test)["pos_skill"], **skill.start_and_drift(idle, test))
    path = RESULTS / name / f"{mode}_test{k}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return res


def get(r, key):
    """r[key], where "a.b" reads r["a"]["b"]; None if missing (e.g. result files from before a metric existed)."""
    for part in key.split("."):
        r = r.get(part) if isinstance(r, dict) else None
    return r


def cell(folds, key):
    vals = [get(f, key) for f in folds]
    got = [v for v in vals if v is not None]
    if not got:
        return "never" if key in ONSET_KEYS else "—"
    m, sd = np.mean(got), (np.std(got, ddof=1) if len(got) > 1 else 0.0)
    if key in ONSET_KEYS:
        s = f"{m:+.0f} ± {sd:.0f}"
    elif key in PCT_KEYS:
        s = f"{100 * m:+.0f}% ± {100 * sd:.0f}"
    elif key in ("m6_runtime_s", "fit_s"):
        s = f"{m:.2g} ± {sd:.1g}"
    else:
        s = f"{m:.2f} ± {sd:.2f}"
    return s + (f" ({len(vals) - len(got)} never)" if len(got) < len(vals) else "")


def summarize():
    rows = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*/*.json"))]
    groups = {(m, mode): sorted((r for r in rows if r["model"] == m and r["mode"] == mode), key=lambda r: r["test_session"])
              for mode in MODES for m in ORDER}
    groups = {k: v for k, v in groups.items() if v}
    label = {r["model"]: r["label"] for r in rows}
    out = [
        f"# Results: {OBJ}, leave-one-session-out",
        "",
        "Generated by `scripts/evaluate.py` from `results/*/*.json`. Mean ± sample std over folds,",
        "separately for one-arm (test sessions 0–4) and two-arm (5–9). Distances in cm; M3 in ms",
        "(predicted minus true onset; \"never\" = the prediction never moves 3 mm); M6 is one rollout's",
        "wall-clock time. B1\\* reads the ground truth: it is a ceiling for rigid models, not a predictor.",
        f"Hardware: {rows[0]['hardware'] if rows else '—'}.",
        "",
        "## Skill scores (headline since 2026-12-04, `../routes/SCORING.md`)",
        "",
        "Skill = share of the no-motion error removed: 100% perfect, 0% = a bear frozen at frame 0, negative = worse",
        "than not moving. Mean ± sample std over sessions; the headline is the mean over all 10 sessions (one-arm and",
        "two-arm means are description only). Rows that read the truth are controls and ceilings, not predictors.",
        "C2 = the same model driven by the next session's gripper; C3 = gripper held at its frame-0 pose (mean",
        "displacement at the last frame).",
        "",
        "| Model | Sessions | " + " | ".join(c for c, _ in SKILL_COLS) + " |",
        "|---|---|" + "---|" * len(SKILL_COLS),
    ]
    all_eps = [e for v in MODES.values() for e in v]
    for m in ORDER:
        for title, eps in (("all 10", all_eps), ("one-arm", MODES["onearm"]), ("two-arm", MODES["twoarm"])):
            folds = [r for e in eps for r in rows if r["model"] == m and r["test_session"] == e]
            if len(folds) == len(eps):
                out.append(f"| {label[m]} | {title} | " + " | ".join(cell(folds, k) for _, k in SKILL_COLS) + " |")
    for name, key in (("Position", "pos_skill"), ("Motion", "motion_skill")):
        out += ["", f"{name} skill per test session:", "", "| Model | " + " | ".join(f"s{e}" for e in all_eps) + " | mean |",
                "|---|" + "---|" * (len(all_eps) + 1)]
        for m in ORDER:
            by = {r["test_session"]: get(r, key) for r in rows if r["model"] == m}
            if any(v is not None for v in by.values()):
                v = [by.get(e) for e in all_eps]
                mean = f"{100 * np.mean(v):+.0f}%" if None not in v else "—"
                out.append(f"| {label[m]} | " + " | ".join("—" if x is None else f"{100 * x:+.0f}%" for x in v) + f" | {mean} |")
    out += [
        "",
        "## cm metrics (secondary; PLAN.md section 7)",
        "",
        "| Model | Mode | folds | " + " | ".join(c for c, _ in MAIN_COLS) + " |",
        "|---|---|---|" + "---|" * len(MAIN_COLS),
    ]
    for (m, mode), folds in groups.items():
        out.append(f"| {label[m]} | {mode} | {len(folds)} | " + " | ".join(cell(folds, k) for _, k in MAIN_COLS) + " |")
    for title, cols, note in (
        ("Most-moved region and timing", REGION_COLS,
         "M7 = M1 on each session's most-moved 5% of points (largest true displacement from frame 0), next to M1 on the\n"
         "other 95%; M8 = mean distance from each true most-moved point to the nearest predicted point (needs no point\n"
         "identity); M3r = onset of the most-moved region (its mean displacement from frame 0 exceeds 3 mm), predicted\n"
         "minus true, in ms. All over the scoring window."),
        ("More metrics", EXTRA_COLS, None),
    ):
        out += ["", f"## {title}", ""] + ([note, ""] if note else [])
        out += ["| Model | Mode | " + " | ".join(c for c, _ in cols) + " |", "|---|---|" + "---|" * len(cols)]
        for (m, mode), folds in groups.items():
            out.append(f"| {label[m]} | {mode} | " + " | ".join(cell(folds, k) for _, k in cols) + " |")
    out += ["", "## M1 tracked (cm) per test session", "", "| Model | " + " | ".join(f"s{e}" for v in MODES.values() for e in v) + " |",
            "|---|" + "---|" * 10]
    for m in ORDER:
        by = {r["test_session"]: r for r in rows if r["model"] == m}
        if by:
            out.append(f"| {label[m]} | " + " | ".join(f"{by[e]['m1_cm']:.2f}" if e in by else "—" for v in MODES.values() for e in v) + " |")
    out += ["", "## Fitted parameters per fold", ""]
    for (m, mode), folds in groups.items():
        if folds[0]["params"]:
            out.append(f"- {label[m]}, {mode}: " + "; ".join(
                f"test {f['test_session']}: " + ", ".join(f"{k}={'off' if v is None else f'{v:.3g}'}" for k, v in f["params"].items()) for f in folds))
    (ROOT / "out" / "results.md").write_text("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--mode", required=True, choices=sorted(MODES))
    ap.add_argument("--fold", type=int, help="test session id (default: all sessions of the mode)")
    args = ap.parse_args()
    if args.fold is not None and args.fold not in MODES[args.mode]:
        ap.error(f"--fold must be one of {MODES[args.mode]} for {args.mode}")
    sessions = {e: d360.load_session(OBJ, e) for e in MODES[args.mode]}
    for k in [args.fold] if args.fold is not None else MODES[args.mode]:
        r = run_fold(args.model, args.mode, k, sessions)
        print(f"{args.model} {args.mode} test {k}: M1 {r['m1_cm']:.2f} cm, M2 {r['m2_chamfer_cm']:.2f} cm, "
              f"M4 {r['m4_end_cm']:.2f} cm, params {r['params']}, rollout {r['m6_runtime_s']:.2f} s, fit {r['fit_s']:.1f} s")
    summarize()


if __name__ == "__main__":
    main()
