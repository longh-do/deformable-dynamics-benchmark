"""Leave-one-session-out runs of the spring model: fit on the other sessions of the mode, roll out
the held-out session open loop from its frame 0 and gripper trajectory only, save the prediction
files (README contract) with the SCORING.md controls, and score them.

Usage (from routes/springs):
  .venv/bin/python -I run.py --variant full --mode onearm --test 4 [--maxiter 40 --popsize 16 --seed 1]
  .venv/bin/python -I run.py --variant full --mode all            # all 10 folds
Per fold writes
  fits/<variant>/<mode>_test<k>.json         fitted numbers, CMA-ES history, timings
  pred/<variant>/<mode>_test<k>.npz          the prediction (right gripper)
  pred/<variant>.swap/<mode>_test<k>.npz     C2: same start state, next session's gripper
  pred/<variant>.idle/<mode>_test<k>.npz     C3: gripper held at its frame-0 pose
  scores/<variant>/<mode>_test<k>.json       shared metrics (deform360 metrics.score), the rubric's
                                             skills (judge prototype, routes/judge/score.py) and controls
and regenerates out/results.md.
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "judge"))
import model as M  # noqa: E402
import d360  # noqa: E402
import metrics  # noqa: E402
import score as J  # noqa: E402  (judge prototype scorer: skills, wrong-gripper trajectory)

OBJ = "163-bear"
MODES = {"onearm": [0, 1, 2, 3, 4], "twoarm": [5, 6, 7, 8, 9]}

VARIANTS = {  # name -> (Config kwargs, description)
    "full": (dict(creep=True, push=True), "demo force law + pins + fitted release + creep + push (HEADLINE)"),
    "elastic": (dict(creep=False, push=False), "demo force law, pins, fitted release; no creep, no push"),
    "nocreep": (dict(creep=False, push=True), "full without creep (elastic-only ablation)"),
    "nopush": (dict(creep=True, push=False), "full without the open-fingertip push"),
    "full_K100": (dict(creep=True, push=True, K=100), "full, 100 anchors"),
    "full_K400": (dict(creep=True, push=True, K=400), "full, 400 anchors"),
    # post-hoc (designed after the headline's first test results, see PLAN.md): fitted gravity scale so
    # a soft body can hold its shape without buckling, wider box where the headline's fits hit bounds,
    # release threshold kept above the opening's hold noise
    "v2": (dict(creep=True, push=True, fit_names=("k", "compression", "hardening", "drag", "mu", "attach_r", "yield", "rate",
                                                  "push_r", "release", "gscale"),
                space=dict(mu=(0.0, 6.0, "lin"), drag=(-1.0, 3.0, "log"), hardening=(0.0, 20.0, "lin"),
                           release=(0.2, 0.6, "lin"))),
           "POST-HOC: full + fitted gravity scale, wider box (mu, drag, hardening), release >= 0.2"),
    # the brief: use worker 1's release detector when it lands (deform360 models/grasp.py, 2026-12-04)
    "w1rel": (dict(creep=True, push=True, release_rule="w1", space=dict(release=(0.1, 1.0, "lin"))),
              "full with worker 1's shared release detector (threshold fitted, 0.1-1.0)"),
    # post-hoc (after seeing that held-out fits over-rotate the whole bear): spring stiffness scales with the
    # local body thickness, k * (thickness / median)^beta_k, beta_k fitted, so thin limbs and necks can bend
    "thick": (dict(creep=True, push=True, thick=True, fit_names=("k", "compression", "hardening", "drag", "mu", "attach_r",
                                                                  "yield", "rate", "push_r", "release", "beta_k")),
              "POST-HOC: full + thickness-scaled spring stiffness (beta_k fitted)"),
}


def hardware():
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except OSError:
        cpu = platform.processor()
    return f"{cpu} CPU, numba; rollout single-threaded, fit on a process pool"


def idle_gripper(grip):
    """C3: the gripper held at its frame-0 pose for the whole session."""
    T = len(grip.tips)
    rep = lambda x: np.repeat(x[:1], T, axis=0)
    return d360.GripperTrajectory(tips=rep(grip.tips), rots=rep(grip.rots), openings=rep(grip.openings), fps=grip.fps)


def phase_skills(pred, s):
    """Position skill (rubric §2b formula) restricted to the held and after-release phases."""
    gt = s.points
    out = {}
    for name, (a, b) in metrics.window(s.events, len(gt))[1].items():
        if b <= a:
            out[f"pos_skill_{name}"] = None
            continue
        err = np.linalg.norm(pred[a:b] - gt[a:b], axis=-1).sum()
        disp = np.linalg.norm(gt[a:b] - gt[0], axis=-1).sum()
        out[f"pos_skill_{name}"] = float(1 - err / disp)
    return out


def score_all(pred, s):
    shared = metrics.score(pred, s)
    shared.pop("m1_per_frame_cm", None)
    skills = J.score(pred, s, identity=True)
    skills.update(phase_skills(pred, s))
    return dict(shared=shared, skills=skills, c1_frame0_max_dev_m=float(np.abs(pred[0] - s.points[0]).max()))


def save_pred(variant, mode, k, pred, meta):
    d = HERE / "pred" / variant
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{mode}_test{k}.npz", points=pred.astype(np.float32), identity=np.array(True),
                        meta=np.array(json.dumps(meta)))


def run_fold(variant, mode, k, sessions, popsize, maxiter, seed, log, tag=""):
    kw, desc = VARIANTS[variant]
    cfg = M.Config(**kw)
    name = variant + tag
    train = [sessions[e] for e in MODES[mode] if e != k]
    model = M.SpringModel(cfg)
    t0 = time.perf_counter()
    model.fit(train, popsize=popsize, maxiter=maxiter, seed=seed, log=log)
    fit_s = time.perf_counter() - t0
    test = sessions[k]
    start, grip = d360.model_inputs(test)
    t0 = time.perf_counter()
    pred = model.rollout(start, grip)
    roll_s = time.perf_counter() - t0
    ok, ns = bool(model.last["ok"]), int(model.last["substeps"])
    meta = dict(route="springs", variant=name, mode=mode, test_session=k, train_sessions=[s.ep for s in train],
                extra_data="none", hardware=hardware(), fit_seconds=fit_s, rollout_seconds=roll_s, cloud_cost_usd=0,
                notes=f"{desc}; K={cfg.K}; CMA-ES seed {seed}, popsize {popsize}, {model.fit_info['iters']} generations; "
                      f"substeps/frame {ns}; fitted: " + ", ".join(f"{n}={model.params[n]:.4g}" for n in cfg.names()))
    save_pred(name, mode, k, pred, meta)
    # controls C2 (wrong gripper) and C3 (idle gripper), same fitted model
    other = sessions[J.swap_partner(mode, k)]
    pred_swap = model.rollout(start, J.swapped_gripper(test, other))
    save_pred(name + ".swap", mode, k, pred_swap, dict(meta, variant=name + ".swap", notes="C2 wrong gripper: session "
                                                       f"{other.ep}'s trajectory. " + meta["notes"]))
    pred_idle = model.rollout(start, idle_gripper(grip))
    save_pred(name + ".idle", mode, k, pred_idle, dict(meta, variant=name + ".idle", notes="C3 idle gripper. " + meta["notes"]))
    f32 = lambda x: x.astype(np.float32).astype(np.float64)  # score exactly what the files hold
    res = dict(meta=meta, params=model.params, rollout_ok=ok, substeps=ns, **score_all(f32(pred), test))
    sw = J.score(f32(pred_swap), test, identity=True)
    idle_disp = np.linalg.norm(f32(pred_idle)[-1] - test.points[0], axis=-1)
    res["controls"] = dict(
        c2_swap_session=other.ep, c2_swap_pos_skill=sw["pos_skill"], c2_swap_motion_skill=sw["motion_skill"],
        c2_action_gap=res["skills"]["pos_skill"] - sw["pos_skill"],
        c3_idle_mean_mm=float(idle_disp.mean() * 1000), c3_idle_p95_mm=float(np.percentile(idle_disp, 95) * 1000))
    fit = dict(params=model.params, config=asdict(cfg), fit_info=model.fit_info, meta=meta, rollout_ok=ok, substeps=ns)
    for sub, obj in (("fits", fit), ("scores", res)):
        (HERE / sub / name).mkdir(parents=True, exist_ok=True)
        (HERE / sub / name / f"{mode}_test{k}.json").write_text(json.dumps(obj, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--mode", required=True, choices=["onearm", "twoarm", "all"])
    ap.add_argument("--test", type=int)
    ap.add_argument("--popsize", type=int, default=16)
    ap.add_argument("--maxiter", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="", help="suffix for the variant name, e.g. .seed2")
    args = ap.parse_args()
    modes = ["onearm", "twoarm"] if args.mode == "all" else [args.mode]
    for mode in modes:
        sessions = {e: d360.load_session(OBJ, e) for e in MODES[mode]}
        for k in [args.test] if args.test is not None else MODES[mode]:
            print(f"== {args.variant}{args.tag} {mode} test {k}", flush=True)
            r = run_fold(args.variant, mode, k, sessions, args.popsize, args.maxiter, args.seed,
                         log=lambda m: print(m, flush=True), tag=args.tag)
            sk, sh, c = r["skills"], r["shared"], r["controls"]
            print(f"{args.variant}{args.tag} {mode} test {k}: position {sk['pos_skill']:+.0%}, motion {sk['motion_skill']:+.0%}, "
                  f"end {sk['end_skill']:+.0%}, grasped {sk['grasp_skill']:+.0%} | M1 {sh['m1_cm']:.2f} cm, top5 "
                  f"{sh['m7_top_cm']:.2f}, M4 {sh['m4_end_cm']:.2f} | gap {c['c2_action_gap']:+.0%}, idle "
                  f"{c['c3_idle_mean_mm']:.2f} mm | fit {r['meta']['fit_seconds']:.0f} s, rollout "
                  f"{r['meta']['rollout_seconds']:.1f} s", flush=True)
    import report
    report.write()


if __name__ == "__main__":
    main()
