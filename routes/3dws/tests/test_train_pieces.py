"""The CPU parts of the autoencoder training: augmentation, scores, learning-rate schedule."""
import numpy as np
import torch

from ws360 import grid, scoring
from ws360.augment import rotate_shift
from ws360.points import SessionPoints, load_tracked
from ws360.train_vae import DEFAULTS, lr_at

import metrics  # shared, on the path through ws360.paths

BEAR = "163-bear"
d360 = scoring.d360


def test_rotate_shift_is_a_rigid_turn_about_the_vertical_that_stays_in_the_grid():
    xyz = torch.from_numpy(SessionPoints.load(BEAR, 3).frame(120))
    gen = torch.Generator().manual_seed(0)
    lo, hi = torch.tensor(grid.LO[:2]) + 0.02, torch.tensor(grid.HI[:2]) - 0.02
    pick = torch.randperm(len(xyz), generator=gen)[:300]
    angles, moves = [], []
    for _ in range(20):
        new, angle, move = rotate_shift(xyz, generator=gen)
        assert new.shape == xyz.shape and new.dtype == xyz.dtype
        assert torch.equal(new[:, 2], xyz[:, 2])  # heights untouched: table and gravity keep their meaning
        pairwise = lambda p: (p[pick].double()[:, None] - p[pick].double()[None]).norm(dim=-1)
        assert torch.allclose(pairwise(new), pairwise(xyz), atol=1e-6)  # distances kept to a micrometre
        assert (new[:, :2] >= lo - 1e-6).all() and (new[:, :2] <= hi + 1e-6).all()
        # the turn has the reported angle and sense (z up, counter-clockwise seen from above)
        a, b = xyz[pick[0], :2] - xyz[:, :2].mean(0), new[pick[0], :2] - new[:, :2].mean(0)
        assert abs(np.angle(np.exp(1j * (np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0]) - angle)))) < 1e-3
        assert torch.allclose(new[:, :2].mean(0) - xyz[:, :2].mean(0), move.to(new.dtype), atol=1e-5)
        angles.append(angle), moves.append(move)
    assert np.ptp(angles) > 3 and torch.stack(moves).std(0).min() > 0.02  # it does vary


def test_distances_are_the_shared_m2_and_the_judges_m8():
    gt = load_tracked(BEAR, 4).astype(np.float64)
    s = d360.load_session(BEAR, 4)
    w0 = metrics.window(s.events, len(s.points))[0]
    ev = scoring.load_events(BEAR, 4)
    assert ev["window_start"] == w0 and ev["frames"] == len(gt) and all(ev[k] == s.events[k] for k in s.events)
    truth, w0b, top = scoring.session_truth(BEAR, 4)
    assert w0b == w0 and np.array_equal(truth, gt)
    assert abs(top.mean() - scoring.TOP_FRAC) < 1e-3
    peak = np.linalg.norm(gt[w0:] - gt[0], axis=-1).max(0)
    assert peak[top].min() >= peak[~top].max()
    # a cloud without identity: the static frame-0 points, at three frames
    frames = [w0, ev["peak"], len(gt) - 1]
    shared = metrics.chamfer(np.repeat(gt[:1], len(gt), 0)[frames], gt[frames])
    for t, m2_shared in zip(frames, shared):
        m2, m8, p2t, t2p = scoring.distances(gt[0], gt[t], top)
        assert np.isclose(m2, m2_shared, rtol=1e-9) and np.isclose(m2, 0.5 * (p2t + t2p))
        nearest = np.linalg.norm(gt[t][top][:, None] - gt[0][None], axis=-1).min(1)  # brute force
        assert np.isclose(m8, nearest.mean(), rtol=1e-9)
    # a perfect cloud scores zero
    assert scoring.distances(gt[ev["peak"]], gt[ev["peak"]], top)[:2] == (0.0, 0.0)


def test_learning_rate_warms_up_then_follows_a_cosine_to_the_floor():
    lr, lo, warm, total = 2e-4, 1e-5, 500, 20000
    v = np.array([lr_at(i, total, warm, lr, lo) for i in range(total)])
    assert np.isclose(v[0], lr / warm) and np.isclose(v[warm - 1], lr) and np.isclose(v[warm], lr)
    assert (np.diff(v[:warm]) > 0).all() and (np.diff(v[warm:]) <= 0).all()
    assert np.isclose(v[-1], lo, rtol=1e-3) and np.isclose(v[(warm + total) // 2], 0.5 * (lr + lo), rtol=1e-3)


def test_the_default_split_keeps_the_headline_test_session_out():
    assert 4 not in DEFAULTS["train"] and DEFAULTS["val"] != 4 and DEFAULTS["val"] not in DEFAULTS["train"]
