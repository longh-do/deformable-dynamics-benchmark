"""The denser cloud is a fixed mix of tracked points: identity, weights, where the added points lie, and what it buys."""
import numpy as np
import pytest
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

from ws360 import densify, grid
from ws360.densify import Densifier
from ws360.points import load_densifier, load_tracked

BEAR = "163-bear"


def ball(n, radius, centre=(0, 0, 0), seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    return np.asarray(centre) + radius * x / np.linalg.norm(x, axis=1, keepdims=True) * rng.random((n, 1)) ** (1 / 3)


@pytest.fixture(scope="module")
def blob():
    p0 = ball(3000, 0.04)  # about 4.5 mm between points, like the bear
    return p0, Densifier.fit(p0)


def test_weights_are_convex_and_rows_keep_identity(blob):
    p0, d = blob
    assert d.bary.shape == (len(d.tet), 4) and (d.bary >= 0).all()
    assert np.allclose(d.bary.sum(1), 1, atol=1e-6)
    dense = d.apply(p0)
    assert dense.shape == (d.n_dense, 3)
    assert np.array_equal(dense[: len(p0)], p0)  # rows [0, N) are the tracked points themselves
    assert len(d.tet) > 5 * len(p0)  # and it is in fact denser


def test_weight_matrix_reproduces_apply(blob):
    p0, d = blob
    rows, cols, vals = d.weights()
    w = sparse.csr_matrix((vals, (rows, cols)), shape=(d.n_dense, d.n_tracked))
    assert np.allclose(w.sum(1), 1, atol=1e-6)
    assert np.allclose(w @ p0, d.apply(p0), atol=1e-7)


def test_added_points_move_with_their_corners(blob):
    """Fixed barycentric weights commute with any affine motion: dense(A p + b) = A dense(p) + b."""
    p0, d = blob
    rng = np.random.default_rng(1)
    a, b = np.eye(3) + 0.3 * rng.normal(size=(3, 3)), rng.normal(size=3)
    move = lambda p: np.einsum("ij,nj->ni", a, p) + b
    assert np.allclose(d.apply(move(p0)), move(d.apply(p0)), atol=1e-9)


def test_frame0_added_points_are_inside_and_near_tracked_points(blob):
    p0, d = blob
    added = d.apply(p0)[len(p0) :]
    assert np.linalg.norm(added, axis=1).max() <= 0.04  # inside the ball the points were drawn from
    assert cKDTree(p0).query(added)[0].max() <= densify.R_MAX  # the guarantee the circumradius limit gives
    # an evenly filled ball: the added points hold about volume / spacing^3 points (less a rim that the limit trims)
    expected = 4 / 3 * np.pi * 0.04**3 / densify.SPACING**3
    assert 0.8 * expected < len(added) < 1.02 * expected


def test_deterministic_and_saved_weights_round_trip(blob, tmp_path):
    p0, d = blob
    again = Densifier.fit(p0)
    assert np.array_equal(again.tets, d.tets) and np.array_equal(again.bary, d.bary)
    with open(tmp_path / "d.npz", "wb") as f:
        d.save(f)
    back = Densifier.load(tmp_path / "d.npz")
    assert np.array_equal(back.apply(p0), d.apply(p0)) and back.n_tracked == d.n_tracked


def test_nothing_is_added_across_a_gap():
    """Two bodies 3 cm apart: no added point in the empty space between them."""
    p0 = np.concatenate([ball(1500, 0.03, (-0.045, 0, 0), 0), ball(1500, 0.03, (0.045, 0, 0), 1)])
    added = Densifier.fit(p0).apply(p0)[len(p0) :]
    assert (np.abs(added[:, 0]) < 0.014).sum() == 0
    assert len(added) > 20000


def test_points_bridging_two_touching_bodies_are_dropped_when_they_separate():
    left, right = ball(1500, 0.03, (-0.03, 0, 0), 0), ball(1500, 0.03, (0.03, 0, 0), 1)  # touching at the origin
    p0 = np.concatenate([left, right])
    d = Densifier.fit(p0)
    assert d.alive(p0).all()
    apart = np.concatenate([left - [0.05, 0, 0], right + [0.05, 0, 0]])  # a 10 cm gap opens
    dense, alive = d.apply(apart), d.alive(apart)
    assert alive[: len(p0)].all()  # tracked points are never dropped
    in_gap = np.abs(dense[:, 0]) < 0.04
    assert in_gap.sum() > 0 and not alive[in_gap].any()  # bridging points exist and all of them are dropped
    assert alive.mean() > 0.97  # the two bodies themselves keep their points


def test_bear_fine_levels_have_no_holes_and_several_points_per_cell():
    """What S1 asks for, on the session and frames with the largest motion (session 4)."""
    p = load_tracked(BEAR, 4)
    d, ref = load_densifier(BEAR, 4), Densifier.fit(p[0], spacing=0.00125)  # reference: 4 x the points
    six = ndimage.generate_binary_structure(3, 1)
    for t in (0, 200, len(p) - 1):
        dense, full = d.apply(p[t])[d.alive(p[t])], ref.apply(p[t])[ref.alive(p[t])]
        for n, max_holes in ((128, 0.01), (64, 0.002)):
            interior = ndimage.binary_erosion(grid.occupancy(full, n), six)  # cells with all six neighbours occupied
            holes = lambda pts: (interior & ~grid.occupancy(pts, n)).sum() / interior.sum()
            assert holes(dense) < max_holes
            assert holes(p[t]) > 10 * max_holes  # the tracked points alone leave many of those cells empty
        assert grid.cell_counts(dense, 128).mean() > 4
        assert grid.inside(dense).all()


@pytest.mark.parametrize("ep", range(10))
def test_bear_added_points_stay_with_the_object(ep):
    """In every session and at every 10th frame, added points stay close to tracked points and few are dropped."""
    p, d = load_tracked(BEAR, ep), load_densifier(BEAR, ep)
    assert d.n_tracked == p.shape[1]
    for t in range(0, len(p), 10):
        dense, alive = d.apply(p[t]), d.alive(p[t])
        assert np.array_equal(dense[: d.n_tracked], p[t])
        dist = cKDTree(p[t]).query(dense[d.n_tracked :][alive[d.n_tracked :]])[0]
        assert dist.max() < 0.02 and (dist > densify.R_MAX).mean() < 0.005
        assert alive.mean() > 0.98
