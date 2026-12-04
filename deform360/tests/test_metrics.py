"""Synthetic checks for scripts/metrics.py.

Usage: .venv/bin/python -I tests/test_metrics.py   (also runs under pytest)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import d360
import metrics

T = 80
EV = dict(near=20, moves=30, peak=50, release=60)  # window starts at 20 - 15 = 5


def grid(n=6, spacing=0.01):
    """n^3 points on a cubic grid, 1 cm apart."""
    g = np.arange(n) * spacing
    return np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)


def session(P, openings=None, ev=EV):
    openings = np.full((len(P), 1), 0.1) if openings is None else openings
    A = openings.shape[1]
    tips = np.zeros((len(P), A, 3))
    rots = np.broadcast_to(np.eye(3), (len(P), A, 3, 3)).copy()
    return d360.Session("synthetic", 0, P, tips, rots, openings, A == 2, 30, dict(ev))


def moving_grid(start=EV["moves"], step=0.0012):
    """Still until `start`, then translates `step` m per frame along x."""
    shift = np.clip(np.arange(T) - start, 0, None) * step
    return grid()[None] + shift[:, None, None] * np.array([1.0, 0.0, 0.0])


def grip_openings():
    """One arm: open (0.10) until 25, closed (0.05) 25-64, open again; slight noise."""
    o = np.full(T, 0.10)
    o[25:65] = 0.05
    return (o + np.random.default_rng(0).normal(0, 1e-4, T))[:, None]


def test_identical_is_zero():
    P = moving_grid()  # crosses 3 mm at frame 33 (see test_onset_on_ramp)
    r = metrics.score(P.copy(), session(P, grip_openings(), ev=dict(EV, moves=33)))
    for k in ("m1_cm", "m1_max_cm", "m1_approach_cm", "m1_held_cm", "m1_after_release_cm", "m2_chamfer_cm", "m4_end_cm", "m5_closed_cm"):
        assert r[k] == 0.0, (k, r[k])
    assert r["m3_onset_ms"] == 0.0


def test_known_translation():
    P = moving_grid()
    pred = P + np.array([0.0, 0.002, 0.0])  # 2 mm offset, smaller than half the 1 cm grid spacing
    r = metrics.score(pred, session(P, grip_openings()))
    for k in ("m1_cm", "m1_max_cm", "m1_approach_cm", "m1_held_cm", "m1_after_release_cm", "m4_end_cm", "m5_closed_cm"):
        assert np.isclose(r[k], 0.2), (k, r[k])
    assert np.isclose(r["m2_chamfer_cm"], 0.2), r["m2_chamfer_cm"]  # nearest neighbour is the point's own copy


def test_chamfer_of_shuffled_copy_is_zero():
    P = moving_grid()
    pred = P[:, np.random.default_rng(1).permutation(P.shape[1])]
    r = metrics.score(pred, session(P, grip_openings()))
    assert r["m2_chamfer_cm"] == 0.0
    assert r["m1_cm"] > 0.5  # correspondence lost, so M1 is large: the two metrics really differ


def test_chamfer_is_symmetric_mean():
    P = moving_grid()
    pred = np.repeat(P[:, :1], P.shape[1], axis=1)  # every predicted point on one true point
    one_way = np.linalg.norm(P - P[:, :1], axis=-1).mean(-1)  # true points -> that single point
    r = metrics.score(pred, session(P, grip_openings()))
    assert np.isclose(r["m2_chamfer_cm"], 100 * 0.5 * one_way[5:].mean())  # other direction is 0


def test_m1_is_mean_not_rms():
    P = moving_grid()
    pred = P.copy()
    pred[:, ::2] += [0.01, 0, 0]  # half the points off by 1 cm, the rest exact
    r = metrics.score(pred, session(P, grip_openings()))
    assert np.isclose(r["m1_cm"], 0.5) and np.isclose(r["m4_end_cm"], 0.5)  # RMS would give 0.71


def test_onset_on_ramp():
    P = moving_grid(start=30, step=0.0012)  # displacement 1.2, 2.4, 3.6 mm at frames 31, 32, 33
    assert metrics.onset(P, P[0]) == 33
    assert d360.events(P, np.full((T, 1, 3), 10.0))["moves"] == 33  # loader's event uses the same rule
    ev = dict(EV, moves=33)
    late = moving_grid(start=36, step=0.0012)  # same ramp 6 frames later
    r = metrics.score(late, session(P, ev=ev))
    assert r["pred_moves"] == 39 and np.isclose(r["m3_onset_ms"], 200.0), r["m3_onset_ms"]  # 6 frames at 30 fps
    early = moving_grid(start=27, step=0.0012)
    assert np.isclose(metrics.score(early, session(P, ev=ev))["m3_onset_ms"], -100.0)
    static = np.repeat(P[:1], T, axis=0)
    assert metrics.score(static, session(P, ev=ev))["m3_onset_ms"] is None  # never moves


def test_opening_levels_exact_two_means():
    rng = np.random.default_rng(2)
    for _ in range(20):
        x = np.concatenate([rng.normal(0.05, 0.004, rng.integers(5, 200)), rng.normal(0.11, 0.01, rng.integers(5, 200))])
        c, o = metrics.opening_levels(x)
        xs = np.sort(x)  # brute force over every split point
        sse = [((xs[:k] - xs[:k].mean()) ** 2).sum() + ((xs[k:] - xs[k:].mean()) ** 2).sum() for k in range(1, len(xs))]
        k = 1 + int(np.argmin(sse))
        assert np.isclose(c, xs[:k].mean()) and np.isclose(o, xs[k:].mean())


def test_closed_threshold():
    o = np.full(T, 0.10)
    o[25:65] = 0.05
    o[40] = 0.06  # partly open: 20% of the way to open
    c, op = metrics.opening_levels(o)
    closed15 = metrics.closed_per_arm(o[:, None], 0.15)[:, 0]
    closed50 = metrics.closed_per_arm(o[:, None], 0.5)[:, 0]
    want = np.zeros(T, bool)
    want[25:65] = True
    assert closed50.tolist() == want.tolist()
    want[40] = False  # above closed level + 15% of the way to open
    assert closed15.tolist() == want.tolist(), (c, op)


def test_m5_needs_every_arm_closed():
    P = moving_grid()
    o = np.full((T, 2), 0.10)
    o[10:75, 0] = 0.05  # arm 0 closed 10-74
    o[30:80, 1] = 0.05  # arm 1 closed 30-79 -> both closed 30-74, trimmed by 3 frames each end: 33-71 (39 frames)
    pred = P.copy()
    pred[10:33] += [0.01, 0, 0]  # error while only arm 0 is closed, or in the trimmed edge
    r = metrics.score(pred, session(P, o))
    assert r["closed_frames"] == 39 and r["m5_closed_cm"] == 0.0, (r["closed_frames"], r["m5_closed_cm"])
    pred[50] += [0.01, 0, 0]  # 1 cm error on one of the 39 frames
    assert np.isclose(metrics.score(pred, session(P, o))["m5_closed_cm"], 1.0 / 39)


def test_m5_closed_rule_of_the_3d_world_simulator():
    # closed = at most 15% of the way from the closed to the open median level; runs trimmed by 3 frames at
    # both ends; at least 30 frames must remain (deform360/prepare.py)
    o = np.full(T, 0.10)
    o[10:80] = 0.05  # closed 10-79 (up to the last frame)
    o[20:25] = 0.057  # 14% of the way to open: closed
    o[70:75] = 0.06  # 20%: not closed
    want = np.zeros(T, bool)
    want[13:67] = True  # run 10-69 trimmed to 13-66; run 75-79 is too short
    assert metrics.median_levels(o) == (0.05, 0.10)
    assert metrics.closed_frames(o[:, None]).tolist() == want.tolist()
    tight = o.copy()
    tight[40:45] = 0.02  # a few very tight frames move the mean, not the median
    assert metrics.median_levels(tight) == (0.05, 0.10) and metrics.opening_levels(tight)[0] < 0.0495
    assert metrics.closed_frames(tight[:, None])[20:25].all()  # with two-means levels 0.057 would count as open
    for n, kept in ((36, 30), (35, 0)):  # a closed run of 36 frames keeps 30; of 35, none
        x = np.full(T, 0.10)
        x[20 : 20 + n] = 0.05
        assert metrics.closed_frames(x[:, None]).sum() == kept
    x = np.full(T, 0.06)
    x[20:60] = 0.05  # open and closed levels only 1 cm apart: no distinct closed gripper
    assert metrics.median_levels(x) is None and not metrics.closed_frames(x[:, None]).any()
    P = moving_grid()
    pred = P.copy()
    pred[67:] += [0.01, 0, 0]  # error only outside the kept frames
    r = metrics.score(pred, session(P, o[:, None]))
    assert r["closed_frames"] == 54 and r["m5_closed_cm"] == 0.0


def test_window_phases_and_end_state():
    P = moving_grid()
    pred = P.copy()
    pred[:5] += [0.05, 0, 0]  # before the window (starts at near - 15 = 5): ignored
    pred[10:30] += [0.01, 0, 0]  # approach [5, 30): 20 of 25 frames off by 1 cm
    end = 0.001 * np.arange(1, 21)  # last 20 frames (= after release [60, 80)): 1, 2, ... 20 mm
    pred[T - 20 :] += end[:, None, None] * np.array([1.0, 0, 0])
    r = metrics.score(pred, session(P))
    assert r["window"] == [5, T]
    assert np.isclose(r["m1_approach_cm"], 20 / 25 * 1.0)
    assert r["m1_held_cm"] == 0.0
    assert np.isclose(r["m1_after_release_cm"], 1.05) and np.isclose(r["m4_end_cm"], 1.05)  # mean of 1..20 mm
    assert np.isclose(r["m1_cm"], (20 * 1.0 + 100 * end.sum()) / (T - 5)) and np.isclose(r["m1_max_cm"], 2.0)
    assert len(r["m1_per_frame_cm"]) == T and np.isclose(r["m1_per_frame_cm"][0], 5.0)


def graded_motion():
    """216 grid points; point i drifts along +x up to i mm (reached at frame 50, then held), so each
    point's peak displacement is unique and the most-moved 5% is known: points 205..215."""
    ramp = np.clip((np.arange(T) - 30) / 20, 0, 1)  # 0 until frame 30, 1 from frame 50
    peak = 0.001 * np.arange(216)
    return grid()[None] + (ramp[:, None] * peak[None])[..., None] * np.array([1.0, 0, 0])


def test_top_region_selection():
    P = graded_motion()
    top = metrics.top_region(P)
    # quantile 0.95 of peaks 0..215 mm = 204.25 mm -> points 205..215 (11 of 216, about 5%)
    assert np.flatnonzero(top).tolist() == list(range(205, 216)), np.flatnonzero(top)
    assert metrics.top_region(P, 0.5).sum() == 108
    P[35:45, 0] += [1.0, 0, 0]  # point 0 jumps 1 m out and comes back: ranked by its peak, not its end
    assert np.flatnonzero(metrics.top_region(P)).tolist() == [0] + list(range(206, 216))


def test_m7_exact_on_region_wrong_elsewhere():
    P = graded_motion()
    top = metrics.top_region(P)
    pred = P.copy()
    pred[:, ~top] += [0.0, 0.01, 0.0]  # 1 cm off everywhere except the most-moved region
    pred[:5] += [0.05, 0, 0]  # before the scoring window (starts at frame 5): ignored
    r = metrics.score(pred, session(P))
    assert r["m7_top_cm"] == 0.0 and np.isclose(r["m7_rest_cm"], 1.0), (r["m7_top_cm"], r["m7_rest_cm"])
    assert np.isclose(r["m1_cm"], 205 / 216) and r["top_points"] == 11
    pred = P.copy()
    pred[:, top] += [0.0, 0.01, 0.0]  # and the reverse
    r = metrics.score(pred, session(P))
    assert np.isclose(r["m7_top_cm"], 1.0) and r["m7_rest_cm"] == 0.0


def test_m3r_onset_on_region_ramp():
    top_idx = np.arange(205, 216)

    def region_ramp(start):  # only 11 of 216 points move: 1.2 mm per frame along x from `start`
        P = np.repeat(grid()[None], T, 0)
        shift = np.clip(np.arange(T) - start, 0, None) * 0.0012
        P[:, top_idx] += shift[:, None, None] * np.array([1.0, 0, 0])
        return P

    P = region_ramp(30)  # displacement 1.2, 2.4, 3.6 mm at frames 31, 32, 33
    top = metrics.top_region(P)
    assert np.flatnonzero(top).tolist() == top_idx.tolist()
    assert metrics.region_onset(P, P[0], top) == 33
    assert metrics.onset(P, P[0]) > 33  # the all-point 95th-percentile onset (M3) misses a 5% region's start
    r = metrics.score(region_ramp(36), session(P))
    assert r["true_moves_region"] == 33 and r["pred_moves_region"] == 39 and np.isclose(r["m3r_onset_ms"], 200.0)
    assert np.isclose(metrics.score(region_ramp(27), session(P))["m3r_onset_ms"], -100.0)
    assert metrics.score(np.repeat(P[:1], T, 0), session(P))["m3r_onset_ms"] is None  # never moves


def test_m8_coverage_and_no_identity():
    P = graded_motion() + 1.0  # away from the origin, so stray (0, 0, 0) points would not hide
    top = metrics.top_region(P)
    r = metrics.score(P[:, np.random.default_rng(3).permutation(216)], session(P), identity=False)
    assert r["m8_cover_cm"] == 0.0 and r["m2_chamfer_cm"] == 0.0 and "m1_cm" not in r
    pred = P[:, ~top]  # the most-moved region is missing from the prediction
    d = np.array([cKDTree(pred[t]).query(P[t, top])[0].mean() for t in range(T)])  # brute-force M8
    r = metrics.score(pred, session(P), identity=False)
    assert np.isclose(r["m8_cover_cm"], 100 * d[5:].mean()) and r["m8_cover_cm"] > 0.5
    padded = np.concatenate([pred, np.full((T, 40, 3), np.nan)], axis=1)  # NaN padding is ignored
    r2 = metrics.score(padded, session(P), identity=False)
    assert all(r2[k] == r[k] for k in ("m2_chamfer_cm", "m8_cover_cm", "m2_held_cm", "m2_after_release_cm"))
    held = P.copy()
    held[30:60] += [0.0, 0.002, 0.0]  # 2 mm offset during the held phase [moves, release) = [30, 60) only
    r = metrics.score(held, session(P), identity=False)
    assert r["m2_approach_cm"] == 0.0 and np.isclose(r["m2_held_cm"], 0.2) and r["m2_after_release_cm"] == 0.0
    for bad in (pred[:-1], pred[..., :2]):  # wrong frame count, not 3-D points
        try:
            metrics.score(bad, session(P), identity=False)
        except ValueError:
            continue
        raise AssertionError(f"shape {bad.shape} was accepted")


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} tests passed")
