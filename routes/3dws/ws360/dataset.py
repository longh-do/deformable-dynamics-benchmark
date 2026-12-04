"""Point clouds of Deform360 sessions in the form the autoencoder trainer reads.

Stands in for vendor `datasets/aloha_packed.py::AlohaPackedPCDataset` (which lifts points from the authors' depth
cameras). One item is one frame of one session and has what vendor `scripts/train_vae.py::step` uses:

    xyz        (n, 3) float32   object points in the grid frame, normalised with pos_mean / pos_std when those are set
    rgb        (n, 3) float32   colour in [-1, 1]; one constant colour for now
    is_rope    (n,) bool        object mask (the vendor's name for it); every point is object here
    obj_label  (n,) int64       1 everywhere
    frame_idx  int              tracked-point frame of the session
    file_idx   int              index into `dataset.files`
    ep_idx     int              the session's episode number
    n_tracked  int              rows [0, n_tracked) of xyz are the session's tracked points, in their own order
                                (0 when n_points subsampling is on, which shuffles the rows)

Deform360 has only the object (no robot, table or background points), as in the paper's Deform360 setting.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from . import densify, grid
from .points import SessionPoints

# Mean colour of the bear's visual-hull points (`visual_hull_simple_full.ply`, all 10 sessions): RGB (120, 80, 93) of 255.
# `pcd_clean` colours are all zero for the bear, so a constant stands in until splat colours are wired up.
OBJECT_RGB = (-0.06, -0.37, -0.27)


class TrackedPointsDataset(Dataset):
    def __init__(self, sessions, *, dense=True, spacing=densify.SPACING, r_max=densify.R_MAX, n_points=None, pos_mean=None, pos_std=None, rgb=OBJECT_RGB):
        """sessions: list of (object, episode), e.g. [("163-bear", 0), ("163-bear", 1)].
        dense: add the interpolated points of ws360.densify. n_points: draw exactly this many points per item
        (without replacement when there are enough), like the vendor loader; None returns every point."""
        self.sessions = [SessionPoints.load(obj, ep, dense=dense, spacing=spacing, r_max=r_max) for obj, ep in sessions]
        self.files = [f"{s.obj}/episode_{s.ep}" for s in self.sessions]
        self.index = [(si, t) for si, s in enumerate(self.sessions) for t in range(len(s))]
        self.n_points = n_points
        self.pos_mean = None if pos_mean is None else np.asarray(pos_mean, np.float32)
        self.pos_std = None if pos_std is None else np.asarray(pos_std, np.float32)
        self.rgb = np.asarray(rgb, np.float32)

    def __len__(self):
        return len(self.index)

    def world_bounds(self):
        """(minimum corner, extent) of the grid, float32, as the vendor loader returns them."""
        return grid.LO.astype(np.float32), (grid.HI - grid.LO).astype(np.float32)

    def compute_norm_params(self, n_sample=200):
        """Mean and standard deviation of the point positions over a fixed sample of frames (the vendor's recipe)."""
        rng = np.random.default_rng(0)
        acc = []
        for j in rng.choice(len(self.index), min(n_sample, len(self.index)), replace=False):
            xyz = self.points(int(j))
            acc.append(xyz[rng.choice(len(xyz), min(4000, len(xyz)), replace=False)])
        pts = np.concatenate(acc, 0)
        return pts.mean(0).astype(np.float32), (pts.std(0) + 1e-06).astype(np.float32)

    def points(self, i):
        """Item i's points in metres in the grid frame, (n, 3) float32, tracked points first."""
        si, t = self.index[i]
        return self.sessions[si].frame(t)

    def __getitem__(self, i):
        si, t = self.index[i]
        s = self.sessions[si]
        xyz, n_tracked = s.frame(t), s.n_tracked
        if self.n_points is not None:
            rng = np.random.default_rng(i)
            n = len(xyz)
            pick = rng.choice(n, self.n_points, replace=False) if n >= self.n_points else np.concatenate([np.arange(n), rng.choice(n, self.n_points - n, replace=True)])
            xyz, n_tracked = xyz[pick], 0
        if self.pos_mean is not None:
            xyz = (xyz - self.pos_mean) / self.pos_std
        n = len(xyz)
        return dict(
            xyz=torch.from_numpy(np.ascontiguousarray(xyz, np.float32)),
            rgb=torch.from_numpy(np.broadcast_to(self.rgb, (n, 3)).copy()),
            is_rope=torch.ones(n, dtype=torch.bool),
            obj_label=torch.ones(n, dtype=torch.int64),
            frame_idx=int(t),
            file_idx=int(si),
            ep_idx=int(s.ep),
            n_tracked=int(n_tracked),
        )
