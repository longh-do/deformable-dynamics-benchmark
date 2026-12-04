"""Synthetic checks for scripts/skill.py (the rubric of ../routes/SCORING.md).

Usage: .venv/bin/python -I tests/test_skill.py   (also runs under pytest)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import d360
import metrics
import skill

T, FPS = 80, 30  # 1 s motion step = 30 frames
EV = dict(near=20, moves=30, peak=50, release=60)  # window [5, 80); held [30, 60); after release [60, 80)
N = 216


def grid():
    g = np.arange(6) * 0.01 + 1.0  # 1 cm grid, away from the origin
    return np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)


def profile():
    """Time course: 0 until 25, creeps to 0.005 at 30 (mean motion under 1 mm), ramps to 1 at 50, holds to 60,
    springs back to 0.5 by 70, then rests."""
    t = np.arange(T, dtype=float)
    return np.interp(t, [0, 25, 30, 50, 60, 70, T - 1], [0, 0, 0.005, 1, 1, 0.5, 0.5])


def truth():
    """Point i moves (i + 1) mm along x times the profile (and a little along z, so motion is 2-D)."""
    amp = 0.001 * (np.arange(N) + 1)
    d = np.stack([amp, np.zeros(N), 0.3 * amp[::-1]], -1)
    return grid()[None] + profile()[:, None, None] * d[None]


def session(P):
    tips = np.zeros((T, 1, 3))
    rots = np.broadcast_to(np.eye(3), (T, 1, 3, 3)).copy()
    return d360.Session("synthetic", 0, P, tips, rots, np.full((T, 1), 0.1), False, FPS, dict(EV))


def frozen(P, pose):
    out = np.repeat(pose[None], T, 0)
    out[0] = P[0]
    return out


SKILLS = ("pos_skill", "motion_skill", "peak_skill", "end_skill", "grasp_skill", "held_skill", "after_release_skill")
CLOUD = ("chamfer_skill", "cloud_motion_skill", "grasp_cover_skill")


def test_truth_scores_100():
    P = truth()
    r = skill.score(P.copy(), session(P))
    for k in SKILLS + CLOUD:
        assert r[k] == 1.0, (k, r[k])
    assert r["hit50"] == r["hit25"] == 1.0 and r["still_err_mm"] == 0.0 and r["motion_amount"] == 1.0
    assert r["frame0_max_dev_m"] == 0.0


def test_no_motion_scores_0():
    P = truth()
    r = skill.score(frozen(P, P[0]), session(P))
    for k in SKILLS + CLOUD:
        assert r[k] == 0.0, (k, r[k])
    assert r["hit50"] == 0.0 and r["motion_amount"] == 0.0


def test_any_frozen_pose_has_no_motion_skill():
    P = truth()
    res = [skill.score(frozen(P, pose), session(P)) for pose in (P[-1], P[5:].mean(0), P[55])]
    for r in res:
        assert r["motion_skill"] == 0.0 and r["cloud_motion_skill"] == 0.0, (r["motion_skill"], r["cloud_motion_skill"])
    # ... although a well-chosen pose collects position skill: frozen at the final pose (profile 0.5) has error
    # |0.5 - f(t)| against true motion f(t) in every frame, so its skill is 1 - sum|0.5 - f| / sum f
    f = profile()
    assert np.isclose(res[0]["pos_skill"], 1 - np.abs(0.5 - f[5:]).sum() / f[5:].sum()) and res[0]["pos_skill"] > 0.2
    assert np.isclose(res[0]["end_skill"], 1 - np.abs(0.5 - f[-20:]).sum() / f[-20:].sum())
    assert res[1]["pos_skill"] > 0.15 and res[2]["pos_skill"] < 0  # frozen at the time-average pose / at the peak


def test_half_and_one_and_a_half_motion_score_50():
    P = truth()
    for f in (0.5, 1.5):
        r = skill.score(P[0] + f * (P - P[0]), session(P))
        for k in SKILLS:
            assert np.isclose(r[k], 0.5), (f, k, r[k])
        assert np.isclose(r["motion_amount"], f)


def test_hit_rates_relative_to_own_motion():
    P = truth()
    pred = P.copy()
    frac = np.array([0.2, 0.27, 0.4, 0.52])[np.arange(N) % 4]  # each point's error as a share of its own motion
    pred = P[0] + (1 - frac)[None, :, None] * (P - P[0])
    r = skill.score(pred, session(P))
    mov = np.linalg.norm(P - P[0], axis=-1)[5:] > 0.005  # moving point-frames: more than 5 mm from frame 0
    share = lambda keep: mov[:, keep].sum() / mov.sum()
    assert np.isclose(r["hit25"], share(frac < 0.25)) and np.isclose(r["hit50"], share(frac < 0.5)), (r["hit25"], r["hit50"])


def test_still_error_in_mm():
    P = truth()
    disp = np.linalg.norm(P - P[0], axis=-1)
    pred = P.copy()
    pred[..., 1] += np.where(disp <= 0.005, 0.002, 0.007)  # 2 mm off where still (<= 5 mm moved), 7 mm elsewhere
    r = skill.score(pred, session(P))
    assert np.isclose(r["still_err_mm"], 2.0), r["still_err_mm"]  # in mm, not normalised by the (small) true motion
    assert np.isclose(r["moving_share"], (disp[5:] > 0.005).mean())


def test_grasped_region_and_phases():
    P = truth()
    top = metrics.top_region(P)
    pred = P.copy()
    pred[:, ~top] = P[0, ~top]  # only the most-moved 5% is predicted, the rest frozen
    r = skill.score(pred, session(P))
    disp = np.linalg.norm(P - P[0], axis=-1)[5:]
    assert r["grasp_skill"] == 1.0 and np.isclose(r["pos_skill"], disp[:, top].sum() / disp.sum())
    pred = P.copy()
    pred[60:] = P[0]  # exact while held, frozen at frame 0 after release
    r = skill.score(pred, session(P))
    assert r["held_skill"] == 1.0 and r["after_release_skill"] == 0.0 and r["end_skill"] == 0.0


def test_peak_frame_and_per_frame_skill():
    P = truth()
    pred = P.copy()
    pred[50] = P[0]  # frozen only at frame 50, the first frame of largest total motion
    r = skill.score(pred, session(P))
    assert r["peak_frame"] == 50 and r["peak_skill"] == 0.0
    f = r["pos_skill_per_frame"]
    assert len(f) == T and all(v is None for v in f[:31])  # before the window, or mean motion <= 1 mm (26-30)
    assert f[50] == 0.0 and f[49] == 1.0 and f[79] == 1.0


def test_motion_skill_matches_explicit_loop():
    P = truth()
    rng = np.random.default_rng(0)
    pred = P + rng.normal(0, 0.002, P.shape) + 0.3 * (np.roll(P, 7, axis=0) - P)
    num = den = 0.0
    for t in range(5, T - FPS):  # motion over 1 s steps inside the window
        for i in range(N):
            num += np.linalg.norm((pred[t + FPS, i] - pred[t, i]) - (P[t + FPS, i] - P[t, i]))
            den += np.linalg.norm(P[t + FPS, i] - P[t, i])
    assert np.isclose(skill.score(pred, session(P))["motion_skill"], 1 - num / den)


def test_cloud_skills_match_brute_force():
    P = truth()
    rng = np.random.default_rng(1)
    pred = P[:, rng.permutation(N)[:150]] + rng.normal(0, 0.003, (T, 150, 3))  # fewer points, no identity
    top = metrics.top_region(P)

    def cd(a, b):
        D = cdist(a, b)
        return 0.5 * (D.min(1).mean() + D.min(0).mean())

    W = range(5, T)
    chamfer = 1 - sum(cd(pred[t], P[t]) for t in W) / sum(cd(P[0], P[t]) for t in W)
    cover = 1 - sum(cdist(P[t, top], pred[t]).min(1).mean() for t in W) / sum(cdist(P[t, top], P[0]).min(1).mean() for t in W)
    M = range(5, T - FPS)
    motion = 1 - sum(cd(pred[t + FPS], P[t + FPS]) for t in M) / sum(cd(pred[t], P[t + FPS]) for t in M)
    r = skill.score(pred, session(P), identity=False)
    assert np.isclose(r["chamfer_skill"], chamfer) and np.isclose(r["grasp_cover_skill"], cover)
    assert np.isclose(r["cloud_motion_skill"], motion), (r["cloud_motion_skill"], motion)
    assert "pos_skill" not in r and "frame0_chamfer_m" in r


def test_cloud_skills_ignore_identity_and_nan_padding():
    P = truth()
    shuffled = P[:, np.random.default_rng(2).permutation(N)]
    r = skill.score(shuffled, session(P), identity=False)
    assert all(r[k] == 1.0 for k in CLOUD), r
    pred = P[0] + 0.5 * (P - P[0])
    a = skill.score(pred, session(P), identity=False)
    b = skill.score(np.concatenate([pred, np.full((T, 30, 3), np.nan)], 1), session(P), identity=False)
    assert all(a[k] == b[k] for k in CLOUD)


def test_start_state_and_drift():
    P = truth()
    pred = frozen(P, P[0])
    pred[0, 3] += [0.0, 0.004, 0.0]  # C1: frame 0 is off by 4 mm on one point
    pred[-1, :] += [0.0, 0.001, 0.0]  # C3: drifted 1 mm at the last frame ...
    pred[-1, :10] += [0.0, 0.019, 0.0]  # ... and 20 mm on 10 points
    r = skill.start_and_drift(pred, session(P))
    assert np.isclose(r["frame0_max_dev_m"], 0.004)
    d = np.linalg.norm(pred[-1] - pred[0], axis=-1) * 1000
    assert np.isclose(r["last_disp_mean_mm"], d.mean()) and np.isclose(r["last_disp_p95_mm"], np.percentile(d, 95))


def test_signflip_and_bootstrap():
    assert np.isclose(skill.signflip_p(np.ones(10)), 2 / 1024)  # all 10 sessions the same sign: smallest p
    assert np.isclose(skill.signflip_p(np.ones(5)), 2 / 32)  # 5 sessions can never reach p < 0.05
    assert skill.signflip_p([1, -1, 1, -1]) == 1.0
    d = np.array([0.3, 0.1, -0.05, 0.2, 0.25, 0.15, -0.1, 0.4, 0.05, 0.2])
    signs = np.array(np.meshgrid(*[[1, -1]] * 10)).reshape(10, -1).T  # independent enumeration
    assert np.isclose(skill.signflip_p(d), (np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())
    lo, hi = skill.boot_ci(d)
    assert lo < d.mean() < hi and np.allclose(skill.boot_ci(np.full(10, 0.2)), 0.2)


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} tests passed")
