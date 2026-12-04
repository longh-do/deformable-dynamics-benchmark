"""The dataset returns what vendor scripts/train_vae.py::step reads."""
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from ws360 import grid
from ws360.dataset import OBJECT_RGB, TrackedPointsDataset
from ws360.points import load_tracked

BEAR = "163-bear"


@pytest.fixture(scope="module")
def ds():
    return TrackedPointsDataset([(BEAR, 3), (BEAR, 4)])


def test_item_has_the_fields_the_trainer_reads(ds):
    i = len(ds.sessions[0]) + 120  # frame 120 of the second session
    item = ds[i]
    n = len(item["xyz"])
    assert item["xyz"].shape == (n, 3) and item["xyz"].dtype == torch.float32
    assert item["rgb"].shape == (n, 3) and item["rgb"].dtype == torch.float32
    assert torch.allclose(item["rgb"], torch.tensor(OBJECT_RGB).expand(n, 3)) and item["rgb"].abs().max() <= 1
    assert item["is_rope"].shape == (n,) and item["is_rope"].dtype == torch.bool and item["is_rope"].all()
    assert (item["file_idx"], item["frame_idx"], item["ep_idx"]) == (1, 120, 4)
    assert ds.files == [f"{BEAR}/episode_3", f"{BEAR}/episode_4"]
    assert len(ds) == len(load_tracked(BEAR, 3)) + len(load_tracked(BEAR, 4))


def test_tracked_points_come_first_and_keep_identity(ds):
    i = len(ds.sessions[0]) + 120
    item, tracked = ds[i], load_tracked(BEAR, 4)[120]
    assert item["n_tracked"] == len(tracked)
    assert np.array_equal(item["xyz"][: len(tracked)].numpy(), tracked)  # no normalisation set: metres, grid frame
    assert len(item["xyz"]) > 10 * len(tracked)
    assert grid.inside(item["xyz"].numpy()).all()


def test_normalisation_round_trips(ds):
    mean, std = ds.compute_norm_params()
    assert mean.shape == (3,) and (std > 0.01).all() and np.isfinite(mean).all()
    normed = TrackedPointsDataset([(BEAR, 4)], pos_mean=mean, pos_std=std)
    item = normed[120]
    world = item["xyz"].numpy() * std + mean  # what the model does with pos_mean / pos_std
    assert np.allclose(world, normed.points(120), atol=1e-6)
    assert abs(float(item["xyz"].mean())) < 1.5 and 0.3 < float(item["xyz"].std()) < 3


def test_world_bounds_are_the_grid(ds):
    lo, extent = ds.world_bounds()
    assert np.allclose(lo, grid.BOUNDS[0]) and np.allclose(lo + extent, grid.BOUNDS[1])


def test_subsampling_and_tracked_only():
    few = TrackedPointsDataset([(BEAR, 4)], n_points=50000)
    a, b = few[10], few[10]
    assert a["xyz"].shape == (50000, 3) and a["n_tracked"] == 0 and torch.equal(a["xyz"], b["xyz"])
    raw = TrackedPointsDataset([(BEAR, 4)], dense=False)
    assert np.array_equal(raw[10]["xyz"].numpy(), load_tracked(BEAR, 4)[10]) and raw[10]["n_tracked"] == len(raw[10]["xyz"])


def test_batches_of_one_through_a_loader_and_the_vendor_targets(ds):
    """A loader batch has the (1, n, 3) shapes the trainer indexes, and the vendor's own target code accepts it."""
    from models.losses import compute_occupancy_targets, compute_rgb_target, rasterize_object_voxel_masks_multi

    batch = next(iter(DataLoader(ds, batch_size=1, shuffle=True, num_workers=0)))
    xyz, rgb, obj = batch["xyz"], batch["rgb"], batch["is_rope"]
    assert xyz.ndim == 3 and xyz.shape[0] == 1 and rgb.shape == xyz.shape and obj.shape == xyz.shape[:2]
    int(batch["frame_idx"][0]), int(batch["file_idx"][0])  # how the trainer reads them
    lo, hi = torch.tensor(grid.BOUNDS[0]), torch.tensor(grid.BOUNDS[1])
    shapes = [(32, 32, 32), (64, 64, 64), (128, 128, 128)]
    occ = compute_occupancy_targets(xyz, lo, hi, shapes)
    assert [tuple(o.shape) for o in occ] == [(1, 1, n, n, n) for n, _, _ in shapes]
    assert 500 < occ[0].sum() < 2000 and occ[2].sum() > 20000  # the bear: about 850 latent cells, over 20,000 finest cells
    colour = compute_rgb_target(xyz, rgb, lo, hi, 128, 128, 128)
    assert torch.allclose(colour[0, :, occ[2][0, 0] > 0.5].T, torch.tensor(OBJECT_RGB).expand(int(occ[2].sum()), 3), atol=1e-5)
    bmin, extent = (torch.from_numpy(v) for v in ds.world_bounds())
    masks = rasterize_object_voxel_masks_multi(xyz, obj, bmin, extent, [(n, n, n) for n, _, _ in shapes])
    assert all(torch.equal(m, o > 0.5) for m, o in zip(masks, occ))  # all points are object: object mask = occupancy
