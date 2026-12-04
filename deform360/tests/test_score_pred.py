"""Synthetic checks for scripts/score_pred.py (the shared scorer for the routes).

Usage: .venv/bin/python -I tests/test_score_pred.py   (also runs under pytest)
The same checks on real bear data (B2's rollout written as a file reproduces its results JSON) are in
scripts/check_scorer.py.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics
import score_pred
import skill
import test_skill  # synthetic truth and session (80 frames, 216 points)

META = dict(route="testroute", variant="v1", mode="onearm", test_session=4, train_sessions=[0, 1, 2, 3], extra_data=[],
            hardware="test", fit_seconds=1.0, rollout_seconds=0.5, notes="")


def write(dirpath, points, identity, meta=META, name="onearm_test4.npz", variant="v1"):
    d = Path(dirpath) / variant
    d.mkdir(exist_ok=True)
    p = d / name
    np.savez(p, points=points.astype(np.float32), identity=np.bool_(identity), meta=json.dumps(meta))
    return p


def prediction():
    P = test_skill.truth()
    rng = np.random.default_rng(0)
    pred = P[0] + 0.7 * (P - P[0]) + rng.normal(0, 0.001, P.shape)
    pred[0] = P[0]
    return P, pred


def test_identity_file_reproduces_direct_scoring():
    P, pred = prediction()
    s = test_skill.session(P)
    with tempfile.TemporaryDirectory() as d:
        p = write(d, pred, True)
        r = score_pred.score_file(p, s)
        saved = json.loads(score_pred.score_path(p).read_text())
    pred32 = pred.astype(np.float32).astype(np.float64)  # the file format stores float32
    want = dict(metrics.score(pred32, s), **skill.score(pred32, s))
    for k, v in want.items():
        assert r[k] == v and saved[k] == v, k  # exactly what scoring the array directly gives
    assert r["model"] == "testroute/v1" and r["identity"] and r["n_points"] == P.shape[1]
    direct = dict(metrics.score(pred, s), **skill.score(pred, s))  # float64 rollout: equal to float32 precision
    assert all(np.isclose(r[k], direct[k], atol=1e-5) for k in ("m1_cm", "m7_top_cm", "m2_chamfer_cm", "m8_cover_cm", "pos_skill", "motion_skill", "chamfer_skill"))


def test_shuffled_without_identity_gives_same_cloud_scores():
    P, pred = prediction()
    s = test_skill.session(P)
    with tempfile.TemporaryDirectory() as d:
        a = score_pred.score_file(write(d, pred, True), s)
        shuffled = pred[:, np.random.default_rng(1).permutation(pred.shape[1])]
        b = score_pred.score_file(write(d, shuffled, False, variant="v2"), s)
    for k in ("m2_chamfer_cm", "m8_cover_cm", "m2_held_cm", "m2_after_release_cm", "chamfer_skill", "cloud_motion_skill", "grasp_cover_skill"):
        assert np.isclose(a[k], b[k], rtol=0, atol=1e-12), (k, a[k], b[k])
    assert "m1_cm" not in b and "pos_skill" not in b and "frame0_chamfer_m" in b


def test_nan_padding_is_ignored():
    P, pred = prediction()
    s = test_skill.session(P)
    T, n = len(pred), pred.shape[1]
    partial = np.full((T, 10, 3), 5.0)
    partial[:, :, 1] = np.nan  # rows with one NaN coordinate are dropped whole, not read as (5, ?, 5)
    variants = dict(
        plain=pred,
        padded=np.concatenate([pred, np.full((T, 50, 3), np.nan)], axis=1),
        interleaved=np.concatenate([np.full((T, 7, 3), np.nan), pred[:, ::-1], partial], axis=1),
    )
    with tempfile.TemporaryDirectory() as d:
        res = {k: score_pred.score_file(write(d, v, False, variant=k), s) for k, v in variants.items()}
    for k in ("m2_chamfer_cm", "m8_cover_cm", "chamfer_skill", "cloud_motion_skill", "grasp_cover_skill"):
        assert res["plain"][k] == res["padded"][k] == res["interleaved"][k], k


def rejected(points, identity, **kw):
    P = test_skill.truth()
    with tempfile.TemporaryDirectory() as d:
        try:
            score_pred.score_file(write(d, points, identity, **kw), test_skill.session(P))
        except ValueError as e:
            assert not any(Path(d).rglob("*.json"))  # nothing written
            return str(e)
    raise AssertionError("accepted")


def test_rejections():
    P, pred = prediction()
    assert "need (80, N, 3)" in rejected(pred[:-1], True)  # wrong frame count
    assert "need (80, N, 3)" in rejected(pred[:-1], False)
    assert "has 215 points" in rejected(pred[:, :-1], True)  # identity with the wrong point count
    nan = pred.copy()
    nan[30, 5] = np.nan
    assert "NaN" in rejected(nan, True)  # NaN only allowed without identity
    empty = pred.copy()
    empty[30] = np.nan
    assert "no finite point" in rejected(empty, False)
    inf = pred.copy()
    inf[3, 3, 0] = np.inf
    assert "inf" in rejected(inf, False)
    assert "also a training session" in rejected(pred, True, meta=dict(META, train_sessions=[0, 1, 2, 3, 4]))
    assert "file name says" in rejected(pred, True, meta=dict(META, test_session=3, train_sessions=[0, 1, 2, 4]))
    assert "meta lacks" in rejected(pred, True, meta={k: v for k, v in META.items() if k != "hardware"})
    assert "not <onearm|twoarm>" in rejected(pred, True, name="test4.npz")
    assert "not a twoarm session" in rejected(pred, True, name="twoarm_test4.npz", meta=dict(META, mode="twoarm"))


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} tests passed")
