"""The grid frame and bounds match the vendor code, and every bear point is inside the grid."""
import numpy as np
import pytest
import torch

from ws360 import grid, paths
from ws360.points import load_tracked

BEAR = "163-bear"


def test_constants_match_vendor():
    from deform360 import model, prepare  # vendor/3d-world-simulator/deform360

    assert np.array_equal(grid.Y_UP_TO_Z_UP, prepare.Y_UP_TO_Z_UP)
    assert grid.BOUNDS == model.BOUNDS
    assert grid.LATENT == model.GRID


def test_frame_change_is_the_vendor_rotation_and_inverts_exactly():
    p = np.random.default_rng(0).normal(size=(1000, 3)).astype(np.float32)
    assert np.array_equal(grid.to_grid(p), p @ grid.Y_UP_TO_Z_UP.T)
    assert np.array_equal(grid.to_recording(grid.to_grid(p)), p)
    assert grid.to_grid(np.array([0.0, 1.0, 0.0]))[2] == 1.0  # the recording's up (+y) is the grid's +z


def test_cells_match_the_vendor_occupancy_targets():
    """Same cell for every point as vendor models/losses.py::compute_occupancy_targets, which builds the training targets."""
    from models.losses import compute_occupancy_targets

    p = load_tracked(BEAR, 4)[100]
    lo, hi = torch.tensor(grid.BOUNDS[0]), torch.tensor(grid.BOUNDS[1])
    shapes = [(32, 32, 32), (64, 64, 64), (128, 128, 128)]
    for (n, _, _), target in zip(shapes, compute_occupancy_targets(torch.from_numpy(p)[None], lo, hi, shapes)):
        assert np.array_equal(target[0, 0].numpy() > 0.5, grid.occupancy(p, n))


def test_cell_size():
    assert np.allclose(grid.cell_size(32) * 1000, [16.09, 16.41, 11.88], atol=0.01)
    assert np.allclose(grid.cell_size(128) * 1000, [4.02, 4.10, 2.97], atol=0.01)


@pytest.mark.parametrize("ep", range(10))
def test_all_bear_points_inside_the_grid(ep):
    p = load_tracked(BEAR, ep)
    assert p.dtype == np.float32 and p.ndim == 3 and p.shape[2] == 3
    assert grid.inside(p).all()
    margin = np.minimum(p.reshape(-1, 3).min(0) - grid.LO, grid.HI - p.reshape(-1, 3).max(0))
    assert margin.min() > 0.03  # at least 3 cm from every face of the grid


def test_tracked_cache_is_the_recorded_points():
    """Cached grid-frame points, rotated back, are bit-identical to the recording's float32 `pts`."""
    for t in (0, 57, 200):
        with np.load(paths.d360.episode_dir(BEAR, 4) / "pcd_clean" / f"{t:06d}.npz") as z:
            assert np.array_equal(grid.to_recording(load_tracked(BEAR, 4)[t]), z["pts"])
