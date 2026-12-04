"""The brief's checks before trusting any number (HANDOFF.md "Checks before trusting any number").

  rest      no gripper, 10 s, every session: max anchor and point drift (< 0.5 mm)
  halve_h   the same fitted model with the step halved: change of the rollout (< 1 mm)
  rigid     huge k, no friction, no gravity: the body follows the gripper's rigid motion exactly
            while held; with gravity and table, compared with rigid-follow (alpha = 1)
  pins      every anchor pinned to its floor-fit trajectory reproduces the skinning floor
  recover   synthetic rollouts from known numbers on sessions 0-3, CMA-ES from the usual start:
            recovered numbers and loss

Usage: .venv/bin/python -I checks.py rest halve_h rigid pins recover [recover120]   (writes out/checks.md)
"""
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import body as B  # noqa: E402
import model as M  # noqa: E402
import sim  # noqa: E402
import d360  # noqa: E402
import metrics  # noqa: E402

OBJ = "163-bear"
LINES = []


def say(s):
    print(s, flush=True)
    LINES.append(s)


def fitted(variant="full", mode="onearm", k=4):
    f = HERE / "fits" / variant / f"{mode}_test{k}.json"
    return json.loads(f.read_text())["params"] if f.exists() else M.full_params(M.START, M.Config())


def check_rest():
    say("## rest: no gripper, 10 s (300 frames), fitted numbers of the onearm test-4 fold (full)")
    p = fitted()
    cfg = M.Config()
    for ep in range(10):
        s = d360.load_session(OBJ, ep)
        start, grip = d360.model_inputs(s)
        T = 301
        idle = d360.GripperTrajectory(tips=np.repeat(grip.tips[:1], T, 0) + [0, 1.0, 0], rots=np.repeat(grip.rots[:1], T, 0),
                                      openings=np.repeat(grip.openings[:1], T, 0), fps=30)
        prep = M.prepare(start, idle, cfg)
        q, pts, ok, ns = M.simulate(prep, p, cfg)
        da = np.linalg.norm(q - q[0], axis=-1).max()
        dp = np.linalg.norm(pts - pts[0], axis=-1)
        say(f"- s{ep}: max anchor drift {da * 1000:.4f} mm, points max {dp.max() * 1000:.4f} mm / mean "
            f"{dp[-1].mean() * 1000:.4f} mm at 10 s (k = {p['k']:.0f}, {ns} substeps) {'PASS' if dp.max() < 5e-4 else 'FAIL'}")


def check_recover120():
    check_recover(120)


def check_halve_h():
    say("## halve_h: fitted model, step capped at 1/512 s vs 1/1024 s (and the stability bound halved)")
    cfg = M.Config()
    for mode, k in (("onearm", 4), ("twoarm", 7)):
        p = fitted("full", mode, k)
        s = d360.load_session(OBJ, k)
        start, grip = d360.model_inputs(s)
        prep = M.prepare(start, grip, cfg)
        q1, x1, ok1, n1 = M.simulate(prep, p, cfg)
        prep2 = replace(prep, lam=prep.lam * 4)  # halves the stability-limited step too
        q2, x2, ok2, n2 = M.simulate(prep2, p, cfg, h_cap=M.DEMO_H / 2)
        d = np.linalg.norm(x1 - x2, axis=-1)
        say(f"- {mode} test {k}: substeps {n1} vs {n2}: point difference max {d.max() * 1000:.3f} mm, mean over all "
            f"frames {d.mean() * 1000:.3f} mm, at the last frame {d[-1].mean() * 1000:.3f} mm "
            f"{'PASS' if d.max() < 1e-3 else 'FAIL'} (criterion: < 1 mm)")


def check_rigid():
    say("## rigid: k = 1e6, mu = 0; (a) no gravity, table out of the way: body vs the gripper's rigid motion while held;"
        " (b) gravity and table: vs rigid-follow with alpha = 1")
    from models.rigid_follow import RigidFollow
    cfg = M.Config(creep=False, push=False)
    for ep in (4, 7):
        s = d360.load_session(OBJ, ep)
        start, grip = d360.model_inputs(s)
        prep = M.prepare(start, grip, cfg)
        p = M.full_params(dict(k=1e6, compression=1.0, hardening=0.0, drag=5.0, mu=0.0, attach_r=0.03, release=0.6), cfg)
        b0 = prep.body
        prep_a = replace(prep, body=replace(b0, gravity=0.0, table_y=-1.0, tension=np.zeros_like(b0.tension)))
        q, pts, ok, ns = M.simulate(prep_a, p, cfg)
        gid, _ = M.schedule(prep, p["release"])
        # first grasp of the session: rigid transform of the gripper since the grasp started
        a, s0, e0 = prep.grasps[0]
        held = np.where(gid[:, a] == 0)[0]
        R0, t0 = grip.rots[s0, a], grip.tips[s0, a]
        errs = []
        for t in held:
            if (gid[t] >= 0).sum() != 1:  # only frames where this single grasp holds
                continue
            R = grip.rots[t, a] @ R0.T
            want = (pts[s0] - t0) @ R.T + grip.tips[t, a]
            errs.append(np.linalg.norm(pts[t] - want, axis=-1).mean())
        say(f"- s{ep} (a): {len(errs)} frames held by one arm, mean point distance from the gripper's rigid motion "
            f"{np.mean(errs) * 1000:.3f} mm, max {np.max(errs) * 1000:.3f} mm ({ns} substeps)")
        q, pts, ok, ns = M.simulate(prep, p, cfg)
        rf = RigidFollow(alpha=1.0).rollout(start, grip)
        d = np.linalg.norm(pts - rf, axis=-1).mean(1)
        w0 = metrics.window(s.events, len(s.points))[0]
        say(f"- s{ep} (b): mean distance to rigid-follow (alpha = 1, translation only) over the window "
            f"{d[w0:].mean() * 100:.2f} cm (max frame {d.max() * 100:.2f} cm); centroid paths: spring "
            f"{np.linalg.norm(pts.mean(1)[-1] - pts.mean(1)[0]) * 100:.1f} cm, rigid-follow "
            f"{np.linalg.norm(rf.mean(1)[-1] - rf.mean(1)[0]) * 100:.1f} cm net")


def check_pins():
    say("## pins: every anchor pinned to the floor-fit anchor trajectory (through sim.integrate) gives the floor points")
    cfg = M.Config()
    s = d360.load_session(OBJ, 4)
    start, grip = d360.model_inputs(s)
    prep = M.prepare(start, grip, cfg)
    qf, floor_pts = B.floor_fit(prep.S, prep.c, s.points)
    b = prep.body
    n = len(b.X)
    q, v, a = qf[0].copy(), np.zeros((n, 3)), np.zeros((n, 3))
    L, e0 = b.rest_lengths(3e4)
    pinned = np.ones(n, dtype=np.bool_)
    out = np.zeros_like(qf)
    out[0] = q
    for t in range(len(qf) - 1):
        for sstep in range(1, 19):
            tgt = qf[t] + (qf[t + 1] - qf[t]) * sstep / 18
            sim.spring_forces(q, b.edges, L, 3e4, 1.0, 0.0, a)
            sim.integrate(q, v, a, 1 / 540, 2.0, 0.5, 9.81, b.table_y, B.UP, pinned, tgt)
        out[t + 1] = q
    pts = M.skin_points(prep.S, prep.c, out)
    w0 = metrics.window(s.events, len(s.points))[0]
    say(f"- s4: |pinned rollout - floor points| max {np.abs(pts - floor_pts).max():.2e} m; floor M1 over the window "
        f"{np.linalg.norm(pts[w0:] - s.points[w0:], axis=-1).mean() * 100:.3f} cm")


def check_recover(maxiter=40):
    say("## recover: synthetic truth from known numbers (gripper trajectories and start states of sessions 0-3), "
        f"CMA-ES from the usual start (popsize 16, {maxiter} generations)")
    cfg = M.Config()
    true = M.full_params(dict(k=4.5e4, compression=1.6, hardening=1.5, drag=4.0, mu=0.8, attach_r=0.035, rate=1.5,
                              push_r=0.012, release=0.3), cfg)
    true["yield"] = 0.08
    fake = []
    for ep in (0, 1, 2, 3):
        s = d360.load_session(OBJ, ep)
        start, grip = d360.model_inputs(s)
        prep = M.prepare(start, grip, cfg)
        _, pts, ok, _ = M.simulate(prep, true, cfg)
        pts[0] = s.points[0]  # exact frame 0: the body is rebuilt from it, and farthest-point sampling on the
        # voxel lattice breaks distance ties differently for a 1e-16 m change (different anchors, other dynamics)
        ev = d360.events(pts, s.tips)
        fake.append(replace(s, points=pts, events=ev))
    model = M.SpringModel(cfg)
    t0 = time.time()
    model.fit(fake, popsize=16, maxiter=maxiter, workers=6, log=None)
    got = model.params
    say(f"- fit {time.time() - t0:.0f} s, final loss {model.fit_info['loss_cm']:.4f} cm (0 = exact)")
    for n in cfg.names():
        lo, hi, sc = M.SPACE[n]
        rel = (math.log10(got[n]) - math.log10(true[n])) / (hi - lo) if sc == "log" else (got[n] - true[n]) / (hi - lo)
        say(f"  - {n}: true {true[n]:.4g}, recovered {got[n]:.4g} ({rel:+.1%} of the search range)")


if __name__ == "__main__":
    names = sys.argv[1:] or ["rest", "halve_h", "rigid", "pins", "recover"]
    for n in names:
        globals()[f"check_{n}"]()
    f = HERE / "out" / "checks.md"
    old = f.read_text() if f.exists() else ""
    f.write_text(old + "\n".join(LINES) + "\n\n")
